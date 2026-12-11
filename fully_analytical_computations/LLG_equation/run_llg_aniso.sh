#!/usr/bin/env bash
# run_llg_aniso.sh -- llg_two_moments.jl con anisotropia -K Σ (M^z)^2 de los F, para los conjuntos
# dados (por defecto los dos de la prueba del SOC), las configuraciones DFF F1-2, F3-6, F5-9 y
# K ∈ {0, ±1e-4, ±5e-4, ±1e-3, ±5e-3, ±1e-2, ±5e-2}.
#
# Sin corte en los coeficientes (CUTOFF_COEF=false), 1000 periodos (F5-9 necesita ~1000 para
# converger), y en los CSV solo los ultimos 40 periodos (la integracion y los diagnosticos de
# convergencia usan toda la evolucion; quedan en params_llg.txt).
#
# Salida: anisotropy_output/F<a>-<b>/<tag>/K_<±me±n>/  (K = 0 -> K_0, la referencia sin anisotropia)
# Logs:   anisotropy_output/logs/F<a>-<b>/<tag>/K_<±me±n>.log
#
# Uso (desde LLG_equation):
#   bash run_llg_aniso.sh                                        # los dos conjuntos, 8 a la vez
#   PAR=16 bash run_llg_aniso.sh setup2_gso0p1_jsd0p2_th10deg_Om0p005
#   EXTRA="--overwrite" bash run_llg_aniso.sh                     # recalcular lo que ya exista
#   SITES_LIST="5,9" KS_LIST="0 1e-4 -1e-4" PERIODS=5000 EXTRA="--overwrite" bash run_llg_aniso.sh
#                                                                # solo esas configuraciones y esos K
set -u
cd "$(dirname "$0")"

PAR=${PAR:-8}
JULIA=${JULIA:-julia}
PERIODS=${PERIODS:-1000}
SAVE_LAST=${SAVE_LAST:-40}
EXTRA=${EXTRA:-}
export CUTOFF_COEF=false
# SITES_LIST y KS_LIST (opcionales, separados por espacios) restringen las configuraciones y los K
read -r -a SITES <<< "${SITES_LIST:-1,2 3,6 5,9}"
read -r -a KS <<< "${KS_LIST:-0 1e-4 -1e-4 5e-4 -5e-4 1e-3 -1e-3 5e-3 -5e-3 1e-2 -1e-2 5e-2 -5e-2}"

if [ $# -gt 0 ]; then tags=("$@"); else
  tags=(setup2_gso0p1_jsd0p2_th10deg_Om0p005 setup2_gso0p5_jsd0p2_th10deg_Om0p005)
fi

# etiqueta de la carpeta, igual que klabel de llg_two_moments.jl: 1e-3 -> +1e-3, -0.05 -> -5e-2, 0 -> 0
klab() { python3 -c "import sys,math
K=float(sys.argv[1])
if K==0: print('0'); sys.exit()
e=math.floor(math.log10(abs(K))+1e-9); m=abs(K)/10**e
print(('+' if K>0 else '-')+(str(round(m)) if abs(m-round(m))<1e-9 else '%g'%m)+'e'+str(e))" "$1"; }

n=0
for t in "${tags[@]}"; do
  for s in "${SITES[@]}"; do
    lab="F${s/,/-}"
    mkdir -p "anisotropy_output/logs/$lab/$t"
    for K in "${KS[@]}"; do
      while [ "$(jobs -rp | wc -l)" -ge "$PAR" ]; do wait -n; done
      log="anisotropy_output/logs/$lab/$t/K_$(klab "$K").log"
      ( "$JULIA" llg_two_moments.jl --tag "$t" --sites "$s" --K "$K" --aniso-out \
            --periods "$PERIODS" --save-last "$SAVE_LAST" $EXTRA > "$log" 2>&1 \
          && echo "  $lab $t K=$K: listo" || echo "  $lab $t K=$K: FALLO (ver $log)" ) &
      n=$((n + 1))
    done
  done
done
wait
echo "corridas lanzadas: $n"
