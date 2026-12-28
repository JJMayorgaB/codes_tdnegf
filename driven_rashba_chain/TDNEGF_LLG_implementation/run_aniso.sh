#!/usr/bin/env bash
# run_aniso.sh -- TDNEGF+LLG with anisotropy H_K = -K Σ (û·M)^2, active from t = 0 (run_aniso.jl):
#   cases (driver axis, anisotropy axis): (y,z), (z,z), (z,y)
#   separations: DFF F1-2, F3-6, F5-9;  FDF Fm1-1, Fm3-3, Fm4-4
#   K ∈ {±1e-4, ±5e-4, ±1e-3, ±5e-3, ±1e-2, ±5e-2}
#   parameter sets: 1..8, the same numbers as in run_all.sh, and 0 = set 1 with γso = 0;
#                   default 0 1 3 (γso = 0, 0.1, 0.5), and 0..8 for (y,z) in DFF
# = 5 x 3 x 3 x 12 + 3 x 9 x 12 = 864 runs.
#   T0_ONLY=1 (default): only up to t0 = t_on + t_rise, the initial state of the eLLG
#   T0_ONLY=0: to the steady state (segments of 30 periods until convergence, +1 segment, or
#              MAX_PER = 150 periods); a run that stopped at t0 continues from its checkpoint
#
# Output:  <driver>_precession/<anisotropy>_anisotropy_output/<DFF|FDF>/<separation>/<param_tag>/K_<K>/
# Logs:    <driver>_precession/<anisotropy>_anisotropy_output/logs/<DFF|FDF>/<separation>/<param_tag>/K_<K>.log
# Launched again, it skips the finished runs and resumes the others from their last checkpoint.
# Do not launch it twice at the same time (two programs would write in the same folders).
#
# Usage (in tmux, from TDNEGF_LLG_implementation):
#   bash run_aniso.sh                          # the 864 runs up to t0
#   CASES="z,z z,y" SEPS="F1-2 Fm1-1" KS_LIST="1e-2 -1e-2" T0_ONLY=0 bash run_aniso.sh 1 3
#                                              # only those runs (sets 1 and 3), to the steady state
set -u
cd "$(dirname "$0")"

MAXJOBS=${MAXJOBS:-24}
BLAS=${BLAS:-5}
JULIA=${JULIA:-julia}
export T0_ONLY=${T0_ONLY:-1}
read -r -a CASE <<< "${CASES:-y,z z,z z,y}"
read -r -a SEP <<< "${SEPS:-F1-2 F3-6 F5-9 Fm1-1 Fm3-3 Fm4-4}"
read -r -a KS <<< "${KS_LIST:-1e-4 -1e-4 5e-4 -5e-4 1e-3 -1e-3 5e-3 -5e-3 1e-2 -1e-2 5e-2 -5e-2}"

#      GSO                JSD  THETA OMEGA      (index = number of the set)
SETS=("0                  0.2  10    0.005"
      "0.1                0.2  10    0.005"
      "0.1                0.2  30    0.005"
      "0.5                0.2  10    0.005"
      "0.1                0.2  10    0.02"
      "0.5                0.2  30    0.02"
      "0.2588190451025208 0.2  10    0.005"
      "0.1950903220161283 0.2  10    0.005"
      "0.1                0.5  10    0.005")

# same param_tag as common.jl (round(x; digits = 4), '.' -> 'p'; buf4, adyn0p0)
tag() {
  python3 -c "import sys
f=lambda x: str(round(float(x),4)).replace('.','p').replace('-','m')
g,j,th,om=sys.argv[1:]
print(f'gso{f(g)}_jsd{f(j)}_th{round(float(th))}deg_Om{f(om)}_buf4_adyn0p0')" "$@"
}
klab() { case "$1" in -*) echo "$1" ;; *) echo "+$1" ;; esac; }
# Fm1-1 -> -1,1    F3-6 -> 3,6
fpos() { local s=${1#F}; s=${s/-/,}; echo "${s//m/-}"; }

echo "cases: ${CASE[*]}   separations: ${SEP[*]}   sets: ${*:-default}   K: ${KS[*]}"
echo "T0_ONLY=$T0_ONLY   jobs at a time: $MAXJOBS   BLAS threads: $BLAS"
n=0
for cs in "${CASE[@]}"; do
  ax=${cs%,*}; kax=${cs#*,}
  OUT=${ax}_precession/${kax}_anisotropy_output
  for c in "${SEP[@]}"; do
    case "$c" in Fm*) lay=FDF ;; *) lay=DFF ;; esac
    if [ $# -gt 0 ]; then idx=("$@")
    elif [ "$cs/$lay" = y,z/DFF ]; then idx=(0 1 2 3 4 5 6 7 8)
    else idx=(0 1 3); fi
    for k in "${idx[@]}"; do
      read -r g j th om <<< "${SETS[$k]}"
      t=$(tag "$g" "$j" "$th" "$om")
      mkdir -p "$OUT/logs/$lay/$c/$t"
      for K in "${KS[@]}"; do
        while [ "$(jobs -rp | wc -l)" -ge "$MAXJOBS" ]; do wait -n; done
        d=$lay/$c/$t/K_$(klab "$K")
        log="$OUT/logs/$d.log"
        echo "  launching $OUT/$d  ($(date +%H:%M))"
        ( KANIS=$K KAXIS=$kax GSO=$g JSD=$j THETA=$th OMEGA=$om OPENBLAS_NUM_THREADS=$BLAS \
            "$JULIA" run_aniso.jl "$ax" "$(fpos "$c")" >> "$log" 2>&1 \
          && echo "  finished: $OUT/$d ($(tail -n 1 "$OUT/$d/estado.txt" 2>/dev/null))" \
          || echo "  FAILED: $OUT/$d (see $log)" ) &
        n=$((n + 1))
      done
    done
  done
done
wait
echo "done ($n launched)"
