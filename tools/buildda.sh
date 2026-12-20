#!/usr/bin/env bash
# WRFDA 4.7.1 (3D-Var; GNU, MPI): da_wrfvar.exe, da_update_bc.exe and obsproc.exe, with WRFDA's run/ files
# (be.dat.cv3, VARBC.in, the radiance tables), into $1.
set -euo pipefail
P=$(realpath -m "$1"); J=$(nproc); W=$(mktemp -d)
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
menu=$(echo -1 | ./configure wrfda 2>/dev/null || true)
opt=$(echo "$menu" | awk '/GNU \(gfortran\/gcc\)/ && match($0, /[0-9]+\. \(dmpar\)/) {print substr($0, RSTART, RLENGTH)+0; exit}')
[ -n "$opt" ] || { echo "$menu" | tail -20; exit 1; }
echo "configure option $opt"
printf '%s\n' "$opt" | timeout 300 ./configure wrfda > configure.log
./compile all_wrfvar > compile.log 2>&1 || true
for e in var/build/da_wrfvar.exe var/build/da_update_bc.exe; do
  [ -x "$e" ] || { grep -i -B2 -A5 " error" compile.log | tail -80; exit 1; }
done
mkdir -p "$P/run"
cp var/build/da_wrfvar.exe var/build/da_update_bc.exe "$P/"
[ -x var/obsproc/obsproc.exe ] && cp var/obsproc/obsproc.exe var/obsproc/obserr.txt "$P/"
cp -L var/run/* "$P/run/" 2>/dev/null || true
ls -la "$P" "$P/run" | head -30; du -sh "$P"
