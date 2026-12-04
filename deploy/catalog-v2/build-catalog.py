#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Build and sign the catalog v2 site tree (``v2/catalog.json`` + ``.sig``).

Usage:
  build-catalog.py --input offers.in.json --output DIR --sequence N \\
      --gnupg-home HOME --signer FPR [--origin URL] [--now TS] [--valid-days D]
  build-catalog.py make-test-key HOME

The input is ``{"offers": [...], "revoked": [...]}`` in the catalog v2 offer
format, except that each file is either pinned (``role``, ``name``,
``bytes``, ``sha256`` and an ``upstream`` URL that the site redirects to, as
v1 does) or local (``role``, ``path`` and an optional ``name``). Local files
are hashed and copied to ``DIR/v2/models/<id>/<name>``. Every file gets its URL
under ``--origin``. Keys starting with ``_`` are notes and are dropped.
Placeholder digests are refused; ``--allow-incomplete`` drops those offers
instead, for staging. The output directory must not exist. Besides
``DIR/v2/catalog.json`` and ``.sig`` it writes ``DIR/v2-redirects.caddy`` with
one 302 per upstream file, for the ai.enzim.dev site block.

The signature is a detached OpenPGP signature from ``--signer`` in
``--gnupg-home``; the result is checked with gpgv against that key alone.
Only disposable or the reviewed v2 catalog key may sign: the archive key is
refused, and agents never use production keys. ``make-test-key`` creates a
disposable Ed25519 key valid for 7 days and writes its public keyring to
``HOME/test-keyring.gpg``.
"""
import argparse
import datetime
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile

# Keys that must never sign catalog v2: the package archive key (v1 trust).
REFUSED_SIGNERS = {"66CEB56F3018F39D2491A3B24C558611AFC55399"}
COMPONENT = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")
HEX64 = re.compile(r"^[0-9a-f]{64}$")
MAX_VALID_DAYS = 120


def fail(message):
    print(f"build-catalog: {message}", file=sys.stderr)
    sys.exit(1)


def gpg(home, *args, **kwargs):
    return subprocess.run(["gpg", "--homedir", str(home), "--batch", *args],
                          check=True, **kwargs)


def make_test_key(home):
    home = Path(home)
    home.mkdir(mode=0o700, parents=True, exist_ok=True)
    gpg(home, "--pinentry-mode", "loopback", "--passphrase", "", "--quick-generate-key",
        "enzimOS catalog v2 TEST KEY (disposable)", "ed25519", "sign", "7d")
    listing = gpg(home, "--with-colons", "--list-keys", capture_output=True, text=True).stdout
    fpr = [row.split(":")[9] for row in listing.splitlines() if row.startswith("fpr:")][-1]
    gpg(home, "--output", str(home / "test-keyring.gpg"), "--export", fpr)
    print(fpr)


def sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def utc(moment):
    return moment.strftime("%Y-%m-%dT%H:%M:%SZ")


def build(args):
    signer = args.signer.upper()
    if signer in REFUSED_SIGNERS:
        fail("refusing to sign catalog v2 with the package archive key")
    if not re.fullmatch(r"[0-9A-F]{40}", signer):
        fail("--signer must be a full fingerprint")
    if not 1 <= args.valid_days <= MAX_VALID_DAYS:
        fail(f"--valid-days must be 1..{MAX_VALID_DAYS}")
    if args.sequence < 1:
        fail("--sequence must be positive")
    origin = args.origin.rstrip("/")
    if not origin.startswith("https://"):
        fail("--origin must be https")
    output = Path(args.output)
    if output.exists():
        fail(f"{output} exists; use a fresh output directory")
    source = json.loads(Path(args.input).read_text())
    now = (datetime.datetime.strptime(args.now, "%Y-%m-%dT%H:%M:%SZ")
           if args.now else datetime.datetime.now(datetime.UTC).replace(tzinfo=None, microsecond=0))
    staged = []
    redirects = []
    offers = []
    for offer in source.get("offers", []):
        offer = {k: v for k, v in offer.items() if not k.startswith("_")}
        oid = offer.get("id", "")
        if not COMPONENT.match(oid) or oid != oid.lower() or len(oid) > 64:
            fail(f"invalid offer id {oid!r}")
        if args.allow_incomplete and not all(
                HEX64.match(str(f.get("sha256", ""))) or "path" in f
                for f in offer.get("files", [])):
            print(f"build-catalog: skipping incomplete offer {oid}", file=sys.stderr)
            continue
        files = []
        for entry in offer.get("files", []):
            entry = {k: v for k, v in entry.items() if not k.startswith("_")}
            upstream = entry.pop("upstream", None)
            if upstream is not None:
                if not str(upstream).startswith("https://") or any(c.isspace() for c in upstream):
                    fail(f"{oid}: upstream URL must be https")
                name = entry.pop("name", "")
                if not COMPONENT.match(name):
                    fail(f"{oid}: {entry.get('role')}: invalid name")
                entry["url"] = f"{origin}/v2/models/{oid}/{name}"
                redirects.append((f"/v2/models/{oid}/{name}", upstream))
            elif "path" in entry:
                path = Path(entry.pop("path"))
                name = entry.pop("name", path.name)
                if not path.is_file():
                    fail(f"{oid}: {path} is not a file")
                entry["url"] = f"{origin}/v2/models/{oid}/{name}"
                size = path.stat().st_size
                digest = sha256(path)
                if entry.get("bytes", size) != size or entry.get("sha256", digest) != digest:
                    fail(f"{oid}: {path} does not match the pinned size and hash")
                entry["bytes"] = size
                entry["sha256"] = digest
                staged.append((path, Path("v2/models") / oid / name))
            name = entry.get("url", "").rpartition("/")[2]
            if not entry.get("url", "").startswith(f"{origin}/v2/models/{oid}/") \
                    or not COMPONENT.match(name):
                fail(f"{oid}: file URL must be {origin}/v2/models/{oid}/<name>")
            if not HEX64.match(str(entry.get("sha256", ""))):
                fail(f"{oid}: {entry.get('role')}: missing or placeholder sha256")
            if not isinstance(entry.get("bytes"), int) or entry["bytes"] < 1:
                fail(f"{oid}: {entry.get('role')}: missing size")
            files.append(entry)
        if not files:
            fail(f"{oid}: no files")
        offer["files"] = files
        offers.append(offer)
    catalog = {
        "schema": 2,
        "sequence": args.sequence,
        "generated": utc(now),
        "expires": utc(now + datetime.timedelta(days=args.valid_days)),
        "offers": offers,
        "revoked": source.get("revoked", []),
    }
    document = (json.dumps(catalog, indent=2, ensure_ascii=False) + "\n").encode()
    if len(document) > 512 * 1024:
        fail("catalog exceeds 512 KiB")

    output.mkdir(parents=True)
    site = output / "v2"
    site.mkdir()
    for path, relative in staged:
        target = output / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path, target)
    (site / "catalog.json").write_bytes(document)
    (output / "v2-redirects.caddy").write_text(
        "".join(f"\tredir {path} {target} 302\n" for path, target in redirects))
    gpg(args.gnupg_home, "--pinentry-mode", "loopback", "--passphrase", "",
        "--digest-algo", "SHA256", "--local-user", signer, "--detach-sign",
        "--output", str(site / "catalog.json.sig"), str(site / "catalog.json"))

    with tempfile.TemporaryDirectory() as scratch:
        keyring = Path(scratch) / "signer.gpg"
        gpg(args.gnupg_home, "--output", str(keyring), "--export", signer)
        result = subprocess.run(
            ["gpgv", "--status-fd", "1", "--keyring", str(keyring), "--",
             str(site / "catalog.json.sig"), str(site / "catalog.json")],
            capture_output=True, text=True)
    valid = [line.split() for line in result.stdout.splitlines()
             if line.startswith("[GNUPG:] VALIDSIG ")]
    if result.returncode != 0 or len(valid) != 1 or valid[0][-1] != signer:
        fail("the signature does not verify")
    print(json.dumps({"sequence": args.sequence, "expires": catalog["expires"],
                      "offers": [o["id"] for o in offers],
                      "sha256": hashlib.sha256(document).hexdigest(), "signer": signer}))


def main():
    if len(sys.argv) == 3 and sys.argv[1] == "make-test-key":
        return make_test_key(sys.argv[2])
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--sequence", type=int, required=True)
    parser.add_argument("--gnupg-home", required=True)
    parser.add_argument("--signer", required=True)
    parser.add_argument("--origin", default="https://ai.enzim.dev")
    parser.add_argument("--now", help="generation time, YYYY-MM-DDTHH:MM:SSZ (default: now)")
    parser.add_argument("--valid-days", type=int, default=30)
    parser.add_argument("--allow-incomplete", action="store_true",
                        help="drop offers with placeholder digests instead of failing")
    args = parser.parse_args()
    if Path(args.gnupg_home).resolve() == Path(os.path.expanduser("~/.gnupg")).resolve():
        fail("use a dedicated --gnupg-home, not the default keyring")
    build(args)


if __name__ == "__main__":
    main()
