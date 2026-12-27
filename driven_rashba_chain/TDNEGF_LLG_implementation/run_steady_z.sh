#!/usr/bin/env bash
# run_steady_z.sh -- raw TDNEGF+LLG with the driver precessing around z, without anisotropy (K = 0),
# to the steady state (run_steady.jl, same procedure as run_steady.sh for the y driver): segments of
# 30 periods until convergence, +1 segment, or the limit MAX_PER.
#   48 runs: 8 parameter sets (the same numbers as in run_all.sh) x 6 configurations,
#   FDF (Fm1-1, Fm3-3, Fm4-4) first and then DFF (F1-2, F3-6, F5-9)
#   MAX_PER: same total time for all the runs, 500 periods for Omega = 0.005 and 2000 for Omega = 0.02
#
# Output:  z_precession/output/<LAYOUT>/<separation>/<param_tag>/
# Logs:    z_precession/output/logs/<LAYOUT>/<separation>/<param_tag>.log
# Launched again, it skips the finished runs and resumes the others from their last checkpoint.
# Do not launch it twice at the same time (two programs would write in the same folders).
#
# Usage (in tmux, from TDNEGF_LLG_implementation):
#   REPLACE_OLD=1 bash run_steady_z.sh         # the 48 runs; deletes the old runs without segments
#   bash run_steady_z.sh 1 4                   # only those sets
#   LAYOUT=FDF bash run_steady_z.sh            # only FDF (or DFF)
#   LAYOUT=FDF SEPS="Fm1-1" MAX_PER=3000 bash run_steady_z.sh 4      # one separation, other limit
set -u
cd "$(dirname "$0")"

MAXJOBS=${MAXJOBS:-24}
BLAS=${BLAS:-5}
JULIA=${JULIA:-julia}
LAYOUT=${LAYOUT:-FDF DFF}
AX=z
OUT=${AX}_precession/output
export REPLACE_OLD=${REPLACE_OLD:-0}

#      GSO                JSD  THETA OMEGA MAX_PER
SETS=("0.1                0.2  10    0.005  500"
      "0.1                0.2  30    0.005  500"
      "0.5                0.2  10    0.005  500"
      "0.1                0.2  10    0.02  2000"
      "0.5                0.2  30    0.02  2000"
      "0.2588190451025208 0.2  10    0.005  500"
      "0.1950903220161283 0.2  10    0.005  500"
      "0.1                0.5  10    0.005  500")

# same param_tag as common.jl (round(x; digits = 4), '.' -> 'p'; buf4, adyn0p0)
tag() {
  python3 -c "import sys
f=lambda x: str(round(float(x),4)).replace('.','p').replace('-','m')
g,j,th,om=sys.argv[1:]
print(f'gso{f(g)}_jsd{f(j)}_th{round(float(th))}deg_Om{f(om)}_buf4_adyn0p0')" "$@"
}
# Fm1-1 -> -1,1    F3-6 -> 3,6
fpos() { local s=${1#F}; s=${s/-/,}; echo "${s//m/-}"; }

if [ $# -gt 0 ]; then idx=("$@"); else idx=(1 2 3 4 5 6 7 8); fi

echo "z driver   layout: $LAYOUT   sets: ${idx[*]}   jobs at a time: $MAXJOBS   BLAS threads: $BLAS"
n=0
for lay in $LAYOUT; do
  case "$lay" in
    FDF) read -r -a CONF <<< "${SEPS:-Fm1-1 Fm3-3 Fm4-4}" ;;
    DFF) read -r -a CONF <<< "${SEPS:-F1-2 F3-6 F5-9}" ;;
    *)   echo "LAYOUT=$lay: use FDF, DFF or \"FDF DFF\""; exit 1 ;;
  esac
  for k in "${idx[@]}"; do
    read -r g j th om mp <<< "${SETS[$((k-1))]}"
    mp=${MAX_PER:-$mp}
    t=$(tag "$g" "$j" "$th" "$om")
    for c in "${CONF[@]}"; do
      while [ "$(jobs -rp | wc -l)" -ge "$MAXJOBS" ]; do wait -n; done
      mkdir -p "$OUT/logs/$lay/$c"
      log="$OUT/logs/$lay/$c/$t.log"
      echo "  launching $lay/$c/$t  (limit $mp periods, $(date +%H:%M))"
      ( GSO=$g JSD=$j THETA=$th OMEGA=$om MAX_PER=$mp OPENBLAS_NUM_THREADS=$BLAS \
          "$JULIA" run_steady.jl "$AX" "$(fpos "$c")" >> "$log" 2>&1 \
        && echo "  finished: $lay/$c/$t ($(tail -n 1 "$OUT/$lay/$c/$t/estado.txt" 2>/dev/null))" \
        || echo "  FAILED: $lay/$c/$t (see $log)" ) &
      n=$((n + 1))
    done
  done
done
wait
echo "done ($n launched)"
