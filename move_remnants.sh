#! /bin/bash
mkdir -p Remnants
for d in output/output_*/; do
    dirname=$(basename "$d")
    mkdir -p "Remnants/$dirname"
    cp $d"remnants.dat" "Remnants/$dirname/"
done
