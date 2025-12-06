#!/bin/sh -x

for test in test1-mimo test2-no-mimo test3-fts test4-p250-j250 ; do
	python3 src/cli.py analyze -o data/${test}-batch data/${test}.cfile
	python3 src/cli.py analyze-edges -o data/${test}-stream data/${test}.cfile
done
