#!/bin/bash
# Recreates src/ (not kept in git): a copy of the flash_attn 2.7.4 kernel sources plus trace.diff (clock64 marks, off unless -DTGTRACE).
#   FLASH_SRC = folder with the original sources (flash-attention/csrc/flash_attn/src)
cd "$(dirname "$0")"
FLASH_SRC=${FLASH_SRC:-/opt/pytorch/pytorch/third_party/flash-attention/csrc/flash_attn/src}
rm -rf src && cp -r "$FLASH_SRC" src && patch -s -d src -p0 < trace.diff || { echo "patch failed"; exit 1; }
echo "src created from $FLASH_SRC"
