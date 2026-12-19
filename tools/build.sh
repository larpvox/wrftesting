#!/usr/bin/env bash
# WRF 4.7.1's wrf.exe (GNU, MPI, basic nesting) with tools/lsm.patch and tools/lhn.patch, and its run/ tables, into $1.
set -euo pipefail
P=$(realpath -m "$1"); J=$(nproc); W=$(mktemp -d); PATCH=$(realpath "$(dirname "$0")/lsm.patch"); LHN=$(realpath "$(dirname "$0")/lhn.patch")
sudo apt-get update -q
sudo DEBIAN_FRONTEND=noninteractive apt-get install -y -q gfortran gcc g++ make m4 csh perl file libopenmpi-dev openmpi-bin libnetcdf-dev libnetcdff-dev libpng-dev zlib1g-dev
NC="$W/netcdf"; mkdir -p "$NC/include" "$NC/lib"
for f in /usr/include/netcdf*.h /usr/include/netcdf*.inc /usr/include/netcdf*.mod /usr/include/typesizes.mod; do [ -e "$f" ] && ln -sf "$f" "$NC/include/"; done
for f in /usr/lib/x86_64-linux-gnu/libnetcdf*; do ln -sf "$f" "$NC/lib/"; done
export NETCDF="$NC" NETCDF_classic=0 WRFIO_NCD_LARGE_FILE_SUPPORT=1 J="-j $J"
cd "$W"
curl -fsSL -o wrf.tar.gz https://github.com/wrf-model/WRF/releases/download/v4.7.1/v4.7.1.tar.gz
mkdir WRF && tar -xzf wrf.tar.gz -C WRF --strip-components=1
cd WRF
patch -p1 < "$PATCH"
patch -p1 < "$LHN"
grep -c "SUBROUTINE lhn_prepare" dyn_em/module_big_step_utilities_em.F
grep -c "CGH = CGH \* CGHK" phys/noahmp/src/module_sf_noahmplsm.F
menu=$(echo -1 | ./configure 2>/dev/null || true)
opt=$(echo "$menu" | awk '/GNU \(gfortran\/gcc\)/ && match($0, /[0-9]+\. \(dmpar\)/) {print substr($0, RSTART, RLENGTH)+0; exit}')
[ -n "$opt" ] || { echo "$menu" | tail -20; exit 1; }
echo "configure option $opt"
printf '%s\n1\n' "$opt" | timeout 300 ./configure > configure.log
./compile em_real > compile.log 2>&1 || true
[ -x main/wrf.exe ] || { grep -i -B2 -A5 "error" compile.log | tail -60; exit 1; }
mkdir -p "$P/run"
cp main/wrf.exe "$P/"
cp -L run/* "$P/run/" 2>/dev/null || true
rm -f "$P/run/"*.exe "$P/run/namelist.input"
ls "$P" "$P/run" | head -5; du -sh "$P"
