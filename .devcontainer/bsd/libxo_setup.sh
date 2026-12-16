#!/usr/bin/env bash

RELEASE="2.3.0"
DIR=$(pwd)

mkdir -p tmp
cd tmp

wget https://github.com/Juniper/libxo/releases/download/$RELEASE/libxo-$RELEASE.tar.gz
tar -zxf libxo-$RELEASE.tar.gz
rm libxo-$RELEASE.tar.gz
cd libxo-$RELEASE

sh bin/setup.sh
cd build
../configure
make
make test
sudo make install

cd $DIR
rm -rf tmp/libxo-$RELEASE
