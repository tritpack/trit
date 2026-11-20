#!/usr/bin/env bash
set -euo pipefail

dest=${1:-${XDG_CACHE_HOME:-$HOME/.cache}/trit-bench/canterbury}
mkdir -p "$dest"
dest=$(cd "$dest" && pwd)
work=$(mktemp -d "${dest}.fetch.XXXXXX")
trap 'rm -rf "$work"' EXIT

hash() {
    if command -v sha256sum >/dev/null 2>&1; then
        sha256sum "$1" | cut -d ' ' -f 1
    else
        shasum -a 256 "$1" | cut -d ' ' -f 1
    fi
}
verify_files() {
    local root=$1 expected name
    while read -r expected name; do
        [ -f "$root/$name" ] && [ ! -L "$root/$name" ] || return 1
        [ "$(hash "$root/$name")" = "$expected" ] || return 1
    done <<'HASHES'
7467306ee0feed4971260f3c87421154a05be571d944e9cb021a5713700c38f0 alice29.txt
eaa3526fe53859f34ecdf255712f9ecf0b2c903451d4755b2edaa2e2599cb0fc asyoulik.txt
e0cd21cef5b6c4069461e949be100080c3ce887de6f1dd8626c480528efaaf61 cp.html
85d73e354cc50cec76cb5a50537cf8dc035f8cbb8480f9e1cbe2f7d6c23393c7 fields.c
1b0805dfc0ae706b35aac2bb4e15f02485efd24dda5dbd29de7b2f84d1a88c15 grammar.lsp
9af47239ca29dfe20e633f80bbbb9a4cc9783d0803d7b2b5626f42e4c3790420 kennedy.xls
5314ba1dbb03f471df88bec6cd120a938ef60d0fd3511c5c1dce61bf7463245f lcet10.txt
07e2e0b461af78c7c647cb53dab39de560198e16f799b4516eccf0fbd69f764c plrabn12.txt
0ec3a75089bb52342813496b17e51377bc9eba3cb519a444d67025354841d650 ptt5
ee5733cd76ecc2f9d8ff156adc3c02a7a851051dcf43a2d56ff4ee4ff606bdb3 sum
c58aeb5d2d1e12751d47e7412b45784405fc30a5671b03d480fa05776e183619 xargs.1
HASHES
}

if verify_files "$dest"; then
    echo "Verified cached Canterbury corpus: $dest"
    exit 0
fi
curl --fail --location --silent --show-error --retry 3 \
    https://corpus.canterbury.ac.nz/resources/cantrbry.tar.gz -o "$work/archive.tar.gz"
[ "$(hash "$work/archive.tar.gz")" = f140e8a5b73d3f53198555a63bfb827889394a42f20825df33c810c3d5e3f8fb ] || {
    echo 'Canterbury archive SHA-256 mismatch' >&2; exit 1;
}
mkdir "$work/files"
tar -xzf "$work/archive.tar.gz" -C "$work/files"
verify_files "$work/files" || { echo 'Canterbury file SHA-256 mismatch' >&2; exit 1; }
cp "$work/files/"* "$dest/"
echo "Verified Canterbury archive and 11 files: $dest"
