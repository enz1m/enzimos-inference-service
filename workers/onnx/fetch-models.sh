#!/bin/sh
# SPDX-License-Identifier: MIT
# Fetches the pinned model files listed in models.tsv into
# ${ENZIMOS_AI_MODELS:-/build/enzimos-ai-models}/<model>/<file> and verifies
# their SHA-256. Files already present with the right hash are kept.
# Usage: fetch-models.sh [model-id...]   (default: all models)
set -eu
here=$(cd "$(dirname "$0")" && pwd)
dest=${ENZIMOS_AI_MODELS:-/build/enzimos-ai-models}
want=" $* "
status=0
while IFS="$(printf '\t')" read -r profile model role file bytes sha url; do
    [ -n "$model" ] || continue
    if [ "$want" != "  " ] && [ "${want#* "$model" }" = "$want" ]; then
        continue
    fi
    dir="$dest/$model"
    out="$dir/$file"
    mkdir -p "$dir"
    if [ -f "$out" ] && echo "$sha  $out" | sha256sum -c --status; then
        echo "ok      $model/$file"
        continue
    fi
    tmp="$out.part"
    curl -sSfL --retry 3 -o "$tmp" "$url"
    if ! echo "$sha  $tmp" | sha256sum -c --status; then
        echo "MISMATCH $model/$file ($profile/$role)" >&2
        rm -f "$tmp"
        status=1
        continue
    fi
    size=$(stat -c %s "$tmp")
    [ "$size" = "$bytes" ] || { echo "SIZE $model/$file: $size != $bytes" >&2; rm -f "$tmp"; status=1; continue; }
    chmod 0444 "$tmp"
    mv -f "$tmp" "$out"
    echo "fetched $model/$file"
done <<LIST
$(grep -v '^#' "$here/models.tsv")
LIST
exit $status
