#!/bin/bash
# Recreates src_a/ and src_b/ (not kept in git): a copy of the flash_attn 2.7.4 kernel sources plus changes_a.diff / changes_b.diff.
#   FLASH_SRC = folder with the original sources (flash-attention/csrc/flash_attn/src)
cd "$(dirname "$0")"
FLASH_SRC=${FLASH_SRC:-/opt/pytorch/pytorch/third_party/flash-attention/csrc/flash_attn/src}
for v in a b; do
  rm -rf src_$v && cp -r "$FLASH_SRC" src_$v && patch -s -d src_$v -p0 < changes_$v.diff || { echo "patch failed for src_$v"; exit 1; }
done
echo "src_a, src_b created from $FLASH_SRC"
