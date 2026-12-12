#!/usr/bin/env bash
# One case: CASE's inputs, BIN's wrf.exe and tables, the run in WORK, its reduced output in OUT.
set -uo pipefail
C=$(realpath "$1"); B=$(realpath "$2"); W=$(realpath -m "$3"); O=$(realpath -m "$4"); T=$(dirname "$(realpath "$0")")
mkdir -p "$W" "$O"
cp "$B"/run/* "$W"/
for f in "$C"/*; do
  case "$f" in *.gz) gunzip -c "$f" > "$W/$(basename "${f%.gz}")" ;; *) cp "$f" "$W/" ;; esac
done
sed -i 's/^\(  RSURF_EXP = \)5.0 /\13.5 /' "$W/MPTABLE.TBL"
grep -q "^  RSURF_EXP = 3.5 " "$W/MPTABLE.TBL" || { echo "table not set"; exit 1; }
cp "$B/wrf.exe" "$W/"
cp "$W/namelist.input" "$O/"
cd "$W"
ulimit -s unlimited
export OMP_NUM_THREADS=$(nproc) OMP_STACKSIZE=512M
: > rsl.out.0000; ln -f rsl.out.0000 rsl.error.0000
t0=$(date +%s)
( ./wrf.exe >> rsl.out.0000 2>&1; e=$?; grep -q "SUCCESS COMPLETE WRF" rsl.out.0000 || echo "FATAL CALLED (exit $e)" >> rsl.out.0000 ) &
wp=$!
python "$T/reduce.py" follow "$W" "$O/reduced.npz" --domain d02 --delete --done "$W/rsl.out.0000" > "$O/reduce.log" 2>&1 &
rp=$!
while kill -0 $wp 2>/dev/null; do
  sleep 300
  echo "$(( ($(date +%s) - t0) / 60 )) min: $(ls wrfout_d02_* 2>/dev/null | tail -1) $(ls reduced 2>/dev/null | wc -l) cut; $(df -h . | tail -1 | awk '{print $4}') free"
done
wait $wp
wait $rp; r=$?
echo "wrf $(( ($(date +%s) - t0) / 60 )) min; reducer exit $r"
tail -5 rsl.out.0000; tail -5 "$O/reduce.log"
cp rsl.out.0000 "$O/rsl.out"; cp namelist.output "$O/" 2>/dev/null
[ -s "$O/reduced.npz" ] || { mkdir -p "$O/pieces"; cp -r reduced/* "$O/pieces/" 2>/dev/null; }
mkdir -p "$O/hours"; for f in wrf3d_d02_*:00:00; do [ -e "$f" ] && gzip -1 -c "$f" > "$O/hours/$(echo "$f" | tr : -).gz"; done
du -sh "$O"/*
grep -q "SUCCESS COMPLETE WRF" rsl.out.0000 && [ $r = 0 ]
