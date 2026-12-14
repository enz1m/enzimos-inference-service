#!/usr/bin/env bash
set -euo pipefail
exec ffmpeg -v error -re -i "$(dirname "$0")/test-12s.wav" -f s16le -acodec pcm_s16le -ar 16000 -ac 1 -
