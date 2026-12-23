#!/bin/sh
# Set up everything the operators need on a new Linux machine. See install.py.
PATH="$PATH:$HOME/.pixi/bin"
if ! command -v pixi >/dev/null; then
    echo "pixi, which installs the environments, was not found."
    echo "Install it as described on https://pixi.sh and run this again."
    exit 1
fi
exec pixi exec --spec "python=3.12" python "$(cd "$(dirname "$0")" && pwd)/install.py" "$@"
