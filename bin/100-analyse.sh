#!/bin/sh -x


TEST=$1

python3 src/cli.py analyze -o ${TEST}-batch ${TEST}.cfile

python3 src/cli.py analyze-edges -o ${TEST}-stream ${TEST}.cfile
