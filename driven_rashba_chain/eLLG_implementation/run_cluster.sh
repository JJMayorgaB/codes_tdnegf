#!/usr/bin/env bash
# run_cluster.sh -- calcula TODOS los datos (sin figuras) de los 8 conjuntos de
# parametros en paralelo, uno por proceso de Julia:
#
#   1. armonicos de G, solo el par (1,1)            -> kernel_elements_1-1.csv
#   2. χ̌(0), i∂χ̌(0) de los 100 pares + LLG         -> kernel_chi0_sites1-10.csv, llg_elements_*.csv
#   3. kernel en ω (ventanas γ̃ y Ω), 100 pares      -> kernel_chi_m{i}n{j}.csv
#   4. kernel en τ, 100 pares                        -> kernel_tau_m{i}n{j}.csv
#
# Todo queda en kernels/<tag>/data/ y el registro de cada conjunto en kernels/logs/<tag>.log.
# Las figuras se hacen despues en el computador local con plot_kernel_elements.py y
# plot_llg_elements.py (--tag <tag>), a partir de los CSV traidos con scp.
#
# Uso (desde eLLG_implementation):
#   bash run_cluster.sh                 # 8 conjuntos en paralelo, 16 hilos cada uno
#   THREADS=12 SITES=10 bash run_cluster.sh
#   bash run_cluster.sh 1 6 7           # solo esos conjuntos
#
#   RUN=values bash run_cluster.sh 0    # chi(0), i d_omega chi(0), LLG elements and sbar only (what the eLLG
#                                       # needs), sites 1..SITES; logs in kernels/logs/sites1-10_values_<tag>.log
# Set 0 = set 1 with gamma_SO = 0 (same number as in run_aniso.sh); it is only run when asked for.
#
# Signed sites (left lead m <= -1, right lead m >= 1, without 0), step 1 is not repeated:
#   SITES=-10,10 RUN=values bash run_cluster.sh   # chi(0), i d_omega chi(0), LLG elements and sbar, 400 pairs
#   SITES=-10,10 RUN=curves bash run_cluster.sh   # kernel in omega and tau, the 300 pairs that are not in DFF
# Output: *_sites-10-10.csv and kernel_{chi,tau}_m{m}n{n}.csv in kernels/<tag>/data/ (the DFF files are not
# overwritten); logs in kernels/logs/sites-10-10_<RUN>_<tag>.log.
set -u
cd "$(dirname "$0")"

THREADS=${THREADS:-16}
SITES=${SITES:-10}
JULIA=${JULIA:-julia}
RUN=${RUN:-}
case "$SITES" in
  *,*) SIGNED=1; LABEL="sites${SITES/,/-}"
       [ "$RUN" = values ] || [ "$RUN" = curves ] || { echo "signed SITES=$SITES needs RUN=values or RUN=curves"; exit 1; } ;;
  *)   SIGNED=0; LABEL="sites1-${SITES}"
       [ -z "$RUN" ] || [ "$RUN" = values ] || { echo "RUN=$RUN is only for signed sites (SITES=-10,10)"; exit 1; } ;;
esac
mkdir -p kernels/logs

# tag | γ_SO | γ = sqrt(1-γ_SO²) (γ̃ = 1) | J_sd | θ (grados) | Ω      (index = number of the set)
SETS=(
  "gso0p0_jsd0p2_th10deg_Om0p005   0                  1                0.2 10 0.005"
  "gso0p1_jsd0p2_th10deg_Om0p005   0.1                0.99498743710662   0.2 10 0.005"
  "gso0p1_jsd0p2_th30deg_Om0p005   0.1                0.99498743710662   0.2 30 0.005"
  "gso0p5_jsd0p2_th10deg_Om0p005   0.5                0.8660254037844386 0.2 10 0.005"
  "gso0p1_jsd0p2_th10deg_Om0p02    0.1                0.99498743710662   0.2 10 0.02"
  "gso0p5_jsd0p2_th30deg_Om0p02    0.5                0.8660254037844386 0.2 30 0.02"
  "gso0p2588_jsd0p2_th10deg_Om0p005 0.2588190451025208 0.9659258262890683 0.2 10 0.005"
  "gso0p1951_jsd0p2_th10deg_Om0p005 0.1950903220161283 0.9807852804032304 0.2 10 0.005"
  "gso0p1_jsd0p5_th10deg_Om0p005   0.1                0.99498743710662   0.5 10 0.005"
)

run_set () {
  local tag=$1 gso=$2 gam=$3 jsd=$4 th=$5 om=$6
  local log="kernels/logs/${tag}.log"
  local P=(--params none --tag "$tag" --gso "$gso" --gamma "$gam" --jsd "$jsd" --theta "$th" --Omega "$om")
  [ -n "$RUN" ] && log="kernels/logs/${LABEL}_${RUN}_${tag}.log"
  (
    echo "=== $tag   (inicio $(date))"
    if [ -n "$RUN" ]; then
      if [ "$RUN" = values ]; then
        "$JULIA" -t "$THREADS" kernel_elements.jl "${P[@]}" --chi0 --sites "$SITES"       || exit 1
        "$JULIA" llg_elements.jl "kernels/${tag}/data/kernel_chi0_${LABEL}.csv" \
                 --configs "$([ "$SIGNED" -eq 1 ] && echo "-1,1;-3,3;-4,4" || echo "1,2;3,6;5,9")" || exit 1
        "$JULIA" -t "$THREADS" kernel_elements.jl "${P[@]}" --sbar --sites "$SITES"       || exit 1
      else
        "$JULIA" -t "$THREADS" kernel_elements.jl "${P[@]}" --kernel --sites "$SITES" --skip-right || exit 1
        "$JULIA" -t "$THREADS" kernel_elements.jl "${P[@]}" --tau --sites "$SITES" --skip-right    || exit 1
      fi
      echo "=== $tag   (fin $(date))"
      exit 0
    fi
    "$JULIA" -t "$THREADS" kernel_elements.jl "${P[@]}" --pairs "1,1"                   || exit 1
    "$JULIA" -t "$THREADS" kernel_elements.jl "${P[@]}" --chi0 --sites "$SITES"         || exit 1
    "$JULIA" llg_elements.jl "kernels/${tag}/data/kernel_chi0_sites1-${SITES}.csv"        || exit 1
    "$JULIA" -t "$THREADS" kernel_elements.jl "${P[@]}" --kernel --sites "$SITES"       || exit 1
    "$JULIA" -t "$THREADS" kernel_elements.jl "${P[@]}" --tau --sites "$SITES"          || exit 1
    echo "=== $tag   (fin $(date))"
  ) > "$log" 2>&1
  local rc=$?
  echo "  $tag: $( [ $rc -eq 0 ] && echo terminado || echo FALLO ) (ver $log)"
}

# conjuntos pedidos (por defecto los 8)
if [ $# -gt 0 ]; then idx=("$@"); else idx=(1 2 3 4 5 6 7 8); fi

echo "conjuntos: ${idx[*]}   hilos por conjunto: $THREADS   $LABEL $RUN"
for k in "${idx[@]}"; do
  read -r tag gso gam jsd th om <<< "${SETS[$k]}"
  echo "  lanzando $k: $tag"
  run_set "$tag" "$gso" "$gam" "$jsd" "$th" "$om" &
done
wait
echo "listo. Datos en kernels/<tag>/data/  (traer con scp -r ... kernels/<tag>/data)"
