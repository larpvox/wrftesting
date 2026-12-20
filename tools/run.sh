#!/usr/bin/env bash
# One leg of a case: CASE's inputs, BIN's wrf.exe and tables, the run in WORK, what it keeps in OUT; from STATE (the
# leg before's restart, cut frames and station series) when there is one, and stopped at LIMIT minutes, its newest
# restart then saved to NEXT for the next leg (as NEXT/state.tar beside leg.json: an artifact refuses the colons in
# WRF's file names).
set -uo pipefail
# A case written CASE+NAME runs the variant NAME of CASE (tools/variants.json).
VAR=""; case "$1" in *+*) VAR=${1##*+} ;; esac
C=$(realpath "${1%%+*}"); B=$(realpath "$2"); W=$(realpath -m "$3"); O=$(realpath -m "$4")
LEG=$5; STATE=${6:-}; NEXT=$(realpath -m "${7:-next}"); LIMIT=${8:-300}
T=$(dirname "$(realpath "$0")")
# A case with a file named wave keeps w at 3, 4 and 5 km in its frames.
WAVE=""; [ -f "$C/wave" ] && WAVE="--wave"
if [ -n "$STATE" ] && [ -f "$STATE/state.tar" ]; then tar -xf "$STATE/state.tar" -C "$STATE" && rm -f "$STATE/state.tar" || exit 1; fi
if [ "$LEG" -gt 1 ] && [ ! -f "$STATE/leg.json" ]; then echo "nothing to continue"; exit 0; fi
mkdir -p "$W" "$O"
cp "$B"/run/* "$W"/
for f in "$C"/*; do
  case "$f" in
    *.gz) gunzip -c "$f" > "$W/$(basename "${f%.gz}")" ;;
    *.gz.aa) cat "${f%.aa}".?? | gunzip -c > "$W/$(basename "${f%.gz.aa}")" ;;
    *.gz.??) ;;
    *) cp -r "$f" "$W/" ;;
  esac
done
cp "$B/wrf.exe" "$W/"
RUN0=$(python "$T/leg.py" start "$C")
python "$T/leg.py" prep "$W" "$STATE" 30 || exit 1
# A case's file land: its ground's settings (CGH_K, RSURF_EXP) by season; a variant's own override them.
if [ -f "$C/land" ]; then set -a; . "$C/land"; set +a; echo "land: CGH_K=${CGH_K:-0.22} RSURF_EXP=${RSURF_EXP:-3.5}"; fi
if [ -n "$VAR" ]; then eval "$(python "$T/leg.py" variant "$W" "$T/variants.json" "$VAR")" || exit 1; echo "variant $VAR: CGH_K=${CGH_K:-0.22} RSURF_EXP=${RSURF_EXP:-3.5}"; fi
RX=${RSURF_EXP:-3.5}
sed -i "s/^\(  RSURF_EXP = \)5.0 /\1$RX /" "$W/MPTABLE.TBL"
grep -q "^  RSURF_EXP = $RX " "$W/MPTABLE.TBL" || { echo "table not set"; exit 1; }
# A case with da/da.json: its warm-up cycled by WRFDA's 3D-Var on leg 1 (tools/cycle.py: an analysis every hour, an
# hour of wrf.exe between), the forecast then from the last analysis; DABIN: WRFDA's build (tools/buildda.sh).
if [ -f "$W/da/da.json" ] && [ "$LEG" -eq 1 ]; then
  [ -x "${DABIN:-}/da_wrfvar.exe" ] || { echo "no WRFDA in DABIN"; exit 1; }
  tc=$(date +%s)
  WAVE="$WAVE" python "$T/cycle.py" run "$W" "$DABIN" "$(nproc)" || { tail -60 "$W/da/cycle.log"; cp "$W/da/cycle.log" "$O/" 2>/dev/null; exit 1; }
  cp "$W/da/cycle.json" "$W/da/cycle.log" "$O/" 2>/dev/null
  LIMIT=$(( LIMIT - ($(date +%s) - tc) / 60 ))
  echo "cycled in $(( ($(date +%s) - tc) / 60 )) min; $LIMIT min left"
fi
# A case with sky_d0N.npz and sky.py (the clouds at the start of its forecast, after its warm-up): run to that time
# first, the sky put into the restart there (sky.py apply), then on from it.
SKY=""; [ -f "$W/sky.py" ] && SKY=$(cd "$W" && python sky.py when "$W")
[ -n "$SKY" ] && python "$T/leg.py" until "$W" "$SKY"
cp "$W/namelist.input" "$O/namelist.input.leg$LEG"
cd "$W"
ulimit -s unlimited
export OMP_NUM_THREADS=1
t0=$(date +%s)
run_wrf() {
  timeout "${1}m" mpirun --oversubscribe -np "$(nproc)" ./wrf.exe > mpirun.log 2>&1 &
  wp=$!
  while kill -0 $wp 2>/dev/null; do
    sleep 120
    python "$T/reduce.py" cut "$W" --domain d02 $WAVE --delete >> "$O/reduce.log" 2>&1
    ls -t wrfrst_d01_* 2>/dev/null | tail -n +3 | while read -r f; do rm -f "$f" "${f/d01/d02}"; done
    echo "$(( ($(date +%s) - t0) / 60 )) min: $(ls wrfout_d02_* 2>/dev/null | tail -1) $(ls reduced 2>/dev/null | wc -l) cut; $(df -h . | tail -1 | awk '{print $4}') free"
  done
  wait $wp; e=$?
}
run_wrf "$LIMIT"
if [ -n "$SKY" ] && [ $e = 0 ] && grep -q "SUCCESS COMPLETE WRF" rsl.out.0000; then
  echo "leg $LEG: at $SKY after $(( ($(date +%s) - t0) / 60 )) min"
  python sky.py apply "$W" "$SKY" | tee -a "$O/sky.log" || exit 1
  mv rsl.out.0000 "$O/rsl.out.leg${LEG}.to-sky"
  python "$T/leg.py" resume "$W" "$SKY" "$RUN0" || exit 1
  cp namelist.input "$O/namelist.input.leg${LEG}.from-sky"
  left=$(( LIMIT - ($(date +%s) - t0) / 60 ))
  if [ $left -gt 10 ]; then run_wrf "$left"; else e=124; fi
fi
echo "leg $LEG: wrf exit $e after $(( ($(date +%s) - t0) / 60 )) min"
touch rsl.out.0000; tail -3 rsl.out.0000
cp rsl.out.0000 "$O/rsl.out.leg$LEG"
mkdir -p "$O/hours"
for f in wrf3d_d02_*:00:00; do [ -e "$f" ] && [ ! -e "$O/hours/$(echo "$f" | tr : -).gz" ] && gzip -1 -c "$f" > "$O/hours/$(echo "$f" | tr : -).gz"; done
if grep -q "SUCCESS COMPLETE WRF" rsl.out.0000; then
  python "$T/leg.py" ts "$W"
  python "$T/reduce.py" reduce "$W" "$O/reduced.npz" --domain d02 $WAVE --delete >> "$O/reduce.log" 2>&1; r=$?
  tail -3 "$O/reduce.log"; du -sh "$O"/*
  [ $r = 0 ] && [ -s "$O/reduced.npz" ]
  exit $?
fi
if [ $e = 124 ]; then
  mkdir -p "$NEXT"
  python "$T/leg.py" save "$W" "$NEXT" "$RUN0" || exit 1
  python "$T/reduce.py" cut "$W" --domain d02 $WAVE --all >> "$O/reduce.log" 2>&1
  cp -r reduced "$NEXT/"
  (cd "$NEXT" && find . -mindepth 1 -maxdepth 1 ! -name leg.json -printf '%P\n' | tar -cf state.tar --remove-files -T -) || exit 1
  du -sh "$NEXT" "$O"/*
  exit 0
fi
echo "wrf failed"; tail -40 rsl.error.0000; tail -5 mpirun.log; exit 1
