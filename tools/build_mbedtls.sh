#!/bin/sh
# Build the release plugin's static dependency outside build/ (make dist cleans it).
set -eu
prefix=$(realpath -m "${1:?usage: sh tools/build_mbedtls.sh NEW_PREFIX}")
license=$(realpath "$(dirname "$0")/../LICENSE.mbedtls")
if [ -e "$prefix" ]; then
    echo "Choose a new install directory: $prefix" >&2
    exit 1
fi
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
cd "$work"
version=mbedtls-3.6.8
curl -fsSL --retry 3 -o source.tar.bz2 \
    "https://github.com/Mbed-TLS/mbedtls/releases/download/$version/$version.tar.bz2"
echo 'bc54b818e87f49c0b3281dd85d24adaede0e63b4e822e3fbd49c005a38b9595b  source.tar.bz2' | sha256sum -c -
tar -xjf source.tar.bz2 --strip-components=1
cmp LICENSE "$license"
python3 scripts/config.py set MBEDTLS_THREADING_C
python3 scripts/config.py set MBEDTLS_THREADING_PTHREAD
cmake -S . -B out -DCMAKE_BUILD_TYPE=Release -DCMAKE_POSITION_INDEPENDENT_CODE=ON \
    -DCMAKE_INSTALL_PREFIX="$prefix" -DCMAKE_INSTALL_LIBDIR=lib \
    -DENABLE_TESTING=OFF -DENABLE_PROGRAMS=OFF
cmake --build out --parallel 2 --target install
