#! /bin/bash

for f in integrated_mag_*; do
  if [ "$(wc -l < "$f")" -le 1 ]; then
    n="${f#integrated_mag_}"
    rm -v "$f"
    [ -f "mags_$n" ] && rm -v "mags_$n"
  fi
done



