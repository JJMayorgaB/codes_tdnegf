#!/usr/bin/env bash
# run_llg_all.sh -- llg_two_moments.jl para todos los conjuntos con sbar calculado
# (../kernels/gso*/data/sbar_sites1-10.csv) y las configuraciones DFF F1-2, F3-6, F5-9.
# LAYOUT=FDF: configurations Fm1-1, Fm3-3, Fm4-4, with the kernels of signed sites (*_sites-10-10.csv).
# AXIS=z: z driver (K = 0), results and logs in ../z_precession; the kernels are the same.
# Las corridas que ya tienen spins_t_llg.csv se saltan (llg_two_moments.jl lo revisa).
#
# Uso (desde LLG_equation):
#   bash run_llg_all.sh                        # todo, 4 a la vez
#   bash run_llg_all.sh gso0p1_jsd0p2_th10deg_Om0p005      # solo ese conjunto
#   PAR=8 EXTRA="--overwrite" bash run_llg_all.sh                 # recalcular todo
#   LAYOUT=FDF bash run_llg_all.sh             # FDF (default: LAYOUT=DFF)
#   AXIS=z LAYOUT=FDF bash run_llg_all.sh      # z driver (default: AXIS=y)
set -u
cd "$(dirname "$0")"

PAR=${PAR:-4}
JULIA=${JULIA:-julia}
EXTRA=${EXTRA:-}
LAYOUT=${LAYOUT:-DFF}
AXIS=${AXIS:-y}
case "$LAYOUT" in
  DFF) SITES=("1,2" "3,6" "5,9");    SLAB=sites1-10 ;;
  FDF) SITES=("-1,1" "-3,3" "-4,4"); SLAB=sites-10-10 ;;
  *)   echo "LAYOUT=$LAYOUT: use DFF or FDF"; exit 1 ;;
esac
LOGS=../${AXIS}_precession/output/logs/$LAYOUT

if [ $# -gt 0 ]; then tags=("$@"); else
  tags=(); for d in ../kernels/gso*/data/sbar_$SLAB.csv; do tags+=("$(basename "$(dirname "$(dirname "$d")")")"); done
fi

for t in "${tags[@]}"; do
  for s in "${SITES[@]}"; do
    while [ "$(jobs -rp | wc -l)" -ge "$PAR" ]; do wait -n; done
    lab="F${s//-/m}"; lab="${lab/,/-}"; mkdir -p "$LOGS/$lab"
    ( "$JULIA" llg_two_moments.jl --axis "$AXIS" --tag "$t" --sites "$s" $EXTRA > "$LOGS/$lab/$t.log" 2>&1 \
        && echo "  $t $lab: listo" || echo "  $t $lab: FALLO (ver $LOGS/$lab/$t.log)" ) &
  done
done
wait
