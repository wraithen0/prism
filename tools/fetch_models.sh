#!/bin/sh
set -eu

usage() {
    printf 'Usage: sh tools/fetch_models.sh [15|42|110|all|smollm2] [DIR]\n' >&2
    exit 2
}

[ "$#" -le 2 ] || usage
size=${1-15}
case "$size" in
    15|42|110|all|smollm2) ;;
    *) usage ;;
esac

dir=${2-.}
mkdir -p -- "$dir"
CDPATH= cd -- "$dir"

check_sha256() {
    [ -f "$1" ] && printf '%s  %s\n' "$2" "$1" | sha256sum --check --status
}

fetch_asset() (
    name=$1 url=$2 bytes=$3 digest=$4
    if [ -e "$name" ] || [ -L "$name" ]; then
        if ! check_sha256 "$name" "$digest"; then
            printf '%s: existing file does not match the pinned SHA-256; move it aside or choose another directory\n' "$name" >&2
            exit 1
        fi
        printf '%s: already verified\n' "$name"
        exit 0
    fi

    tmp=$(mktemp .fetch-models.XXXXXX)
    trap 'rm -f -- "$tmp"' EXIT
    trap 'exit 1' HUP INT TERM
    printf '%s: downloading (%s bytes)\n' "$name" "$bytes"
    # Bound writes even on curl versions that only check the advertised length.
    if ! (
        ulimit -f "$(((bytes + 511) / 512))" || exit 1
        curl -q --fail --silent --show-error --location --proto '=https' --proto-redir '=https' \
            --connect-timeout 15 --max-time 1800 --max-filesize "$bytes" --output "$tmp" "$url"
    ); then
        printf '%s: download failed\n' "$name" >&2
        exit 1
    fi
    if ! check_sha256 "$tmp" "$digest"; then
        printf '%s: download does not match the pinned SHA-256\n' "$name" >&2
        exit 1
    fi
    # Publish only complete files, without replacing a file installed concurrently.
    if ! ln -T -- "$tmp" "$name"; then
        check_sha256 "$name" "$digest" || exit 1
    fi
    printf '%s: verified\n' "$name"
)

if [ "$size" = smollm2 ]; then
    repo=https://huggingface.co/bartowski/SmolLM2-135M-Instruct-GGUF/resolve/09816acd5d99df7be770d85ea30822623dab342c
    name=SmolLM2-135M-Instruct-Q4_0.gguf
    fetch_asset "$name" "$repo/$name" 91893088 bcc3af2849ad6095af57e9b5cd43775256efdc66e306acb529172f92d0c04b03
    exit 0
fi

tokenizer=https://raw.githubusercontent.com/karpathy/llama2.c/350e04fe35433e6d2941dce5a1f53308f87058eb/tokenizer.bin
models=https://huggingface.co/karpathy/tinyllamas/resolve/0bd21da7698eaf29a0d7de3992de8a46ef624add
fetch_asset tokenizer.bin "$tokenizer" 433869 50a52ef822ee9e83de5ce9d0be0a025a773d019437f58b5ff9dcafb063ece361

for checkpoint in 15 42 110; do
    [ "$size" = all ] || [ "$size" = "$checkpoint" ] || continue
    case "$checkpoint" in
        15) bytes=60816028 digest=cd590644d963867a2b6e5a1107f51fad663c41d79c149fbecbbb1f95fa81f49a ;;
        42) bytes=167020572 digest=9f65a1000e17d0bc167dd6332e0ce5119a0222a3d920cead5bce413bfab2ee7b ;;
        110) bytes=438381596 digest=515267168726a1ed1317a64a408492e6af3b67c1f71c5bd98c01d9d721803a24 ;;
    esac
    name=stories${checkpoint}M.bin
    fetch_asset "$name" "$models/$name" "$bytes" "$digest"
done
