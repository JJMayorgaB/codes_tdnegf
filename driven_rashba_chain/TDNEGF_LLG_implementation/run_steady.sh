#!/usr/bin/env bash
# run_steady.sh -- TDNEGF+LLG without anisotropy (K = 0), y precession, to the steady state
# (run_steady.jl: segments of 30 periods until convergence, +1 segment, or MAX_PER = 150 periods).
#   parameter sets: 1..8, the same numbers as in run_all.sh; default 1 2 4 5 8
#                   (3, 6 and 7 are set 1 up to the SOC gauge, exact at K = 0)
#   configurations: LAYOUT=FDF (default): Fm1-1, Fm3-3, Fm4-4;  LAYOUT=DFF: F1-2, F3-6, F5-9
#
# Output:  y_precession/output/<LAYOUT>/<separation>/<param_tag>/
# Logs:    y_precession/output/logs/<LAYOUT>/<separation>/<param_tag>.log
# An interrupted run resumes from its last checkpoint when this script is launched again.
#
# Usage (in tmux, from TDNEGF_LLG_implementation):
#   REPLACE_OLD=1 bash run_steady.sh           # default sets; deletes the old runs without segments
#   bash run_steady.sh 1 4                     # only those sets
#   SEPS="Fm1-1" MAX_PER=300 bash run_steady.sh 2       # one separation, larger limit
#   MAXJOBS=12 BLAS=8 bash run_steady.sh
set -u
cd "$(dirname "$0")"

MAXJOBS=${MAXJOBS:-16}
BLAS=${BLAS:-8}
JULIA=${JULIA:-julia}
LAYOUT=${LAYOUT:-FDF}
AX=y
OUT=${AX}_precession/output
export REPLACE_OLD=${REPLACE_OLD:-0}

#      GSO                JSD  THETA OMEGA      (same list as run_all.sh)
SETS=("0.1                0.2  10    0.005"
      "0.1                0.2  30    0.005"
      "0.5                0.2  10    0.005"
      "0.1                0.2  10    0.02"
      "0.5                0.2  30    0.02"
      "0.2588190451025208 0.2  10    0.005"
      "0.1950903220161283 0.2  10    0.005"
      "0.1                0.5  10    0.005")

case "$LAYOUT" in
  FDF) read -r -a CONF <<< "${SEPS:-Fm1-1 Fm3-3 Fm4-4}" ;;
  DFF) read -r -a CONF <<< "${SEPS:-F1-2 F3-6 F5-9}" ;;
  *)   echo "LAYOUT=$LAYOUT: use FDF or DFF"; exit 1 ;;
esac

# same param_tag as common.jl (round(x; digits = 4), '.' -> 'p'; buf4, adyn0p0)
tag() {
  python3 -c "import sys
f=lambda x: str(round(float(x),4)).replace('.','p').replace('-','m')
g,j,th,om=sys.argv[1:]
print(f'gso{f(g)}_jsd{f(j)}_th{round(float(th))}deg_Om{f(om)}_buf4_adyn0p0')" "$@"
}
# Fm1-1 -> -1,1    F3-6 -> 3,6
fpos() { local s=${1#F}; s=${s/-/,}; echo "${s//m/-}"; }

if [ $# -gt 0 ]; then idx=("$@"); else idx=(1 2 4 5 8); fi

echo "layout: $LAYOUT (${CONF[*]})   sets: ${idx[*]}   jobs at a time: $MAXJOBS   BLAS threads: $BLAS"
n=0
for k in "${idx[@]}"; do
  read -r g j th om <<< "${SETS[$((k-1))]}"
  t=$(tag "$g" "$j" "$th" "$om")
  for c in "${CONF[@]}"; do
    while [ "$(jobs -rp | wc -l)" -ge "$MAXJOBS" ]; do wait -n; done
    mkdir -p "$OUT/logs/$LAYOUT/$c"
    log="$OUT/logs/$LAYOUT/$c/$t.log"
    echo "  launching $LAYOUT/$c/$t  ($(date +%H:%M))"
    ( GSO=$g JSD=$j THETA=$th OMEGA=$om OPENBLAS_NUM_THREADS=$BLAS \
        "$JULIA" run_steady.jl "$AX" "$(fpos "$c")" >> "$log" 2>&1 \
      && echo "  finished: $LAYOUT/$c/$t ($(tail -n 1 "$OUT/$LAYOUT/$c/$t/estado.txt" 2>/dev/null))" \
      || echo "  FAILED: $LAYOUT/$c/$t (see $log)" ) &
    n=$((n + 1))
  done
done
wait
echo "done ($n launched)"
