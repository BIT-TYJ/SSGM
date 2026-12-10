#!/bin/bash
# Download the authors' SceneNet scene-209 bag (645 MB, public Google Drive) into ${1:-/data}.
set -e
DEST=${1:-/data}
mkdir -p "$DEST"
[ -s "$DEST/scenenet0_209.bag" ] && { echo "[fetch] bag already present"; exit 0; }
cd "$DEST" && gdown 1TMKp0iFraOTDhiLa-xvTD_-svpn5nyM8 -O scenenet0_209.bag
