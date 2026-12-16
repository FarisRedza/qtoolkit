#!/usr/bin/env bash

SCRIPTS_DIR=.devcontainer/bsd

echo "Setting up libxo"
./$SCRIPTS_DIR/libxo_setup.sh
echo "Setting up chimerautils"
./$SCRIPTS_DIR/chimerautils_setup.sh
echo "Setting up venv"
./$SCRIPTS_DIR/venv_setup.sh
