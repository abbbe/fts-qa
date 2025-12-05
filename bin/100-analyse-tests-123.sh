#!/bin/sh -x

for test in test1-mimo test2-no-mimo test3-fts ; do
	#python3 src/cli.py analyze -o results/${test}-batch data/${test}.cfile
	python3 src/cli.py analyze-edges -o results/${test}-stream data/${test}.cfile
done
