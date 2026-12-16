#!/usr/bin/env bash

DIR=$(pwd)

mkdir -p tmp
cd tmp

git clone https://github.com/chimera-linux/chimerautils.git
cd chimerautils

mkdir build && cd build
meson .. \
    --prefix=/opt/bsd \
    --bindir=bin \
    --sbindir=sbin \
    --libdir=lib
ninja all
sudo meson install

cd $DIR
rm -rf tmp/chimerautils