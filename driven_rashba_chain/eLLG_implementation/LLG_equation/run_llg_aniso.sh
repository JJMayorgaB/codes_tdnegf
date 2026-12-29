#!/usr/bin/env bash
# run_llg_aniso.sh -- eLLG (llg_two_moments.jl) with anisotropy H_K = -K Σ (û·M)^2 of the F, for the
# same 864 cases as run_aniso.sh (TDNEGF_LLG_implementation), with the same selection:
#   cases (driver axis, anisotropy axis): (y,z), (z,z), (z,y)
#   separations: DFF F1-2, F3-6, F5-9;  FDF Fm1-1, Fm3-3, Fm4-4
#   K ∈ {±1e-4, ±5e-4, ±1e-3, ±5e-3, ±1e-2, ±5e-2}
#   parameter sets: 1..8, the same numbers as in run_all.sh, and 0 = set 1 with γso = 0;
#                   default 0 1 3 (γso = 0, 0.1, 0.5), and 0..8 for (y,z) in DFF
#
# Initial state: always the one of the TDNEGF+LLG run with the same K at t0 = t_on + t_rise
# (run_aniso.sh; state "t0", "convergido" or "tope"). A case without that run is reported and skipped.
# PERIODS = 3000 periods from t0, no cutoff in the coefficients; the CSVs keep the last SAVE_LAST = 40
# periods (the integration and the diagnostics use the whole evolution).
# UNTIL_TD=1: up to the t_final of the TDNEGF+LLG run instead of PERIODS, to compare both at equal
# times (only needed for quasi-periodic states; it replaces the result of the scan).
#
# Output:  ../<driver>_precession/<anisotropy>_anisotropy_output/<DFF|FDF>/<separation>/<tag>/K_<K>/
# Logs:    ../<driver>_precession/<anisotropy>_anisotropy_output/logs/<DFF|FDF>/<separation>/<tag>/K_<K>.log
# Launched again, it skips the finished cases: those that started from the TDNEGF+LLG run with the same K
# and have at least PERIODS periods. Any other result in the folder is replaced. OVERWRITE=1 repeats all.
#
# Usage (in tmux, from LLG_equation):
#   bash run_llg_aniso.sh                      # the 864 cases
#   CASES="z,z z,y" SEPS="F1-2 Fm1-1" KS_LIST="1e-2 -1e-2" bash run_llg_aniso.sh 1 3     # only those
set -u
cd "$(dirname "$0")"

PAR=${PAR:-24}
JULIA=${JULIA:-julia}
PERIODS=${PERIODS:-3000}
SAVE_LAST=${SAVE_LAST:-40}
UNTIL_TD=${UNTIL_TD:-0}
OVERWRITE=${OVERWRITE:-0}
export CUTOFF_COEF=false OPENBLAS_NUM_THREADS=1
read -r -a CASE <<< "${CASES:-y,z z,z z,y}"
read -r -a SEP <<< "${SEPS:-F1-2 F3-6 F5-9 Fm1-1 Fm3-3 Fm4-4}"
read -r -a KS <<< "${KS_LIST:-1e-4 -1e-4 5e-4 -5e-4 1e-3 -1e-3 5e-3 -5e-3 1e-2 -1e-2 5e-2 -5e-2}"

# tags of the sets of run_aniso.sh (index = number of the set)
TAGS=(gso0p0_jsd0p2_th10deg_Om0p005
      gso0p1_jsd0p2_th10deg_Om0p005
      gso0p1_jsd0p2_th30deg_Om0p005
      gso0p5_jsd0p2_th10deg_Om0p005
      gso0p1_jsd0p2_th10deg_Om0p02
      gso0p5_jsd0p2_th30deg_Om0p02
      gso0p2588_jsd0p2_th10deg_Om0p005
      gso0p1951_jsd0p2_th10deg_Om0p005
      gso0p1_jsd0p5_th10deg_Om0p005)

klab() { case "$1" in -*) echo "$1" ;; *) echo "+$1" ;; esac; }
# Fm1-1 -> -1,1    F3-6 -> 3,6
fpos() { local s=${1#F}; s=${s/-/,}; echo "${s//m/-}"; }
# finished = initial state of a TDNEGF+LLG run with anisotropy and at least PERIODS periods
# (llg_two_moments.jl writes params_llg.txt at the end)
finished() {
  grep -q '^tdnegf = .*_anisotropy_output/' "$1" 2>/dev/null &&
    awk -v n="$PERIODS" '/^t_on = /{ok = ($9 - $6) / $12 > n - 1} END{exit !ok}' "$1"
}

echo "cases: ${CASE[*]}   separations: ${SEP[*]}   sets: ${*:-default}   K: ${KS[*]}"
echo "jobs at a time: $PAR   periods: $([ "$UNTIL_TD" = 1 ] && echo "up to t_final of TDNEGF+LLG" || echo "$PERIODS")"
n=0; ndone=0; nmiss=0
for cs in "${CASE[@]}"; do
  ax=${cs%,*}; kax=${cs#*,}
  OUT=../${ax}_precession/${kax}_anisotropy_output
  TD=$(cd ../../TDNEGF_LLG_implementation && pwd)/${ax}_precession/${kax}_anisotropy_output
  for c in "${SEP[@]}"; do
    case "$c" in Fm*) lay=FDF ;; *) lay=DFF ;; esac
    if [ $# -gt 0 ]; then idx=("$@")
    elif [ "$cs/$lay" = y,z/DFF ]; then idx=(0 1 2 3 4 5 6 7 8)
    else idx=(0 1 3); fi
    for k in "${idx[@]}"; do
      t=${TAGS[$k]}
      mkdir -p "$OUT/logs/$lay/$c/$t"
      for K in "${KS[@]}"; do
        d=$lay/$c/$t/K_$(klab "$K")
        td=$TD/$lay/$c/${t}_buf4_adyn0p0/K_$(klab "$K")
        case "$(cat "$td/estado.txt" 2>/dev/null)" in
          t0) [ "$UNTIL_TD" = 1 ] && { echo "  NO STEADY STATE in TDNEGF+LLG, skipped: $ax,$kax $d"; nmiss=$((nmiss + 1)); continue; } ;;
          convergido|tope) ;;
          *) echo "  NO TDNEGF+LLG RUN, skipped: $ax,$kax $d"; nmiss=$((nmiss + 1)); continue ;;
        esac
        if [ "$UNTIL_TD" = 1 ]; then
          len=(--tfinal "$(grep -oP 't_final = \K[0-9.eE+-]+' "$td/params.txt" | head -n 1)")
        else
          len=(--periods "$PERIODS")
          if [ "$OVERWRITE" != 1 ] && finished "$OUT/$d/params_llg.txt"; then ndone=$((ndone + 1)); continue; fi
        fi
        while [ "$(jobs -rp | wc -l)" -ge "$PAR" ]; do wait -n; done
        log="$OUT/logs/$d.log"
        ( "$JULIA" llg_two_moments.jl --axis "$ax" --Kaxis "$kax" --tag "$t" --sites "$(fpos "$c")" --K "$K" \
              --tdnegf "$td" "${len[@]}" --save-last "$SAVE_LAST" --overwrite > "$log" 2>&1 \
            || echo "  FAILED: $ax,$kax $d (see $log)" ) &
        n=$((n + 1))
      done
    done
  done
done
wait
echo "done ($n launched, $ndone already finished, $nmiss without TDNEGF+LLG run)"
