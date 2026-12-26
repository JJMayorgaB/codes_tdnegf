#!/usr/bin/env bash
# run_llg_aniso.sh -- llg_two_moments.jl con anisotropia -K Σ (M^z)^2 de los F, para los conjuntos
# dados (por defecto los dos de la prueba del SOC), las configuraciones DFF F1-2, F3-6, F5-9 y
# K ∈ {0, ±1e-4, ±5e-4, ±1e-3, ±5e-3, ±1e-2, ±5e-2}.
#
# Sin corte en los coeficientes (CUTOFF_COEF=false), 1000 periodos (F5-9 necesita ~1000 para
# converger), y en los CSV solo los ultimos 40 periodos (la integracion y los diagnosticos de
# convergencia usan toda la evolucion; quedan en params_llg.txt).
#
# Salida: ../y_precession/<KAXIS>_anisotropy_output/DFF/F<a>-<b>/<tag>/K_<±me±n>/  (K = 0 -> K_0, la referencia sin anisotropia)
# Logs:   ../y_precession/<KAXIS>_anisotropy_output/logs/DFF/F<a>-<b>/<tag>/K_<±me±n>.log
#
# Uso (desde LLG_equation):
#   bash run_llg_aniso.sh                                        # los dos conjuntos, 8 a la vez
#   PAR=16 bash run_llg_aniso.sh gso0p1_jsd0p2_th10deg_Om0p005
#   EXTRA="--overwrite" bash run_llg_aniso.sh                     # recalcular lo que ya exista
#   SITES_LIST="5,9" KS_LIST="0 1e-4 -1e-4" PERIODS=5000 EXTRA="--overwrite" bash run_llg_aniso.sh
#                                                                # solo esas configuraciones y esos K
#   TD_ANISO=1 SITES_LIST="1,2" KS_LIST="5e-3 -5e-3 1e-2 -1e-2" bash run_llg_aniso.sh
#       estado inicial = el de TDNEGF con la misma K (y_precession/<KAXIS>_anisotropy_output de run_aniso.jl,
#       solo corridas terminadas), hasta el t_final de esa corrida; reemplaza la carpeta K_<K>
#   KAXIS=y bash run_llg_aniso.sh                                # anisotropy axis: z (default) or y
set -u
cd "$(dirname "$0")"

PAR=${PAR:-8}
JULIA=${JULIA:-julia}
PERIODS=${PERIODS:-1000}
SAVE_LAST=${SAVE_LAST:-40}
EXTRA=${EXTRA:-}
export CUTOFF_COEF=false
KAXIS=${KAXIS:-z}
# TD_ANISO=1: estado inicial desde las corridas de TDNEGF con anisotropia (run_aniso.jl), no desde K = 0
TDA="$(cd ../../TDNEGF_LLG_implementation/y_precession && pwd)/${KAXIS}_anisotropy_output/DFF"
LOGS=../y_precession/${KAXIS}_anisotropy_output/logs/DFF
# SITES_LIST y KS_LIST (opcionales, separados por espacios) restringen las configuraciones y los K
read -r -a SITES <<< "${SITES_LIST:-1,2 3,6 5,9}"
read -r -a KS <<< "${KS_LIST:-0 1e-4 -1e-4 5e-4 -5e-4 1e-3 -1e-3 5e-3 -5e-3 1e-2 -1e-2 5e-2 -5e-2}"

if [ $# -gt 0 ]; then tags=("$@"); else
  tags=(gso0p1_jsd0p2_th10deg_Om0p005 gso0p5_jsd0p2_th10deg_Om0p005)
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
    mkdir -p "$LOGS/$lab/$t"
    for K in "${KS[@]}"; do
      while [ "$(jobs -rp | wc -l)" -ge "$PAR" ]; do wait -n; done
      kl=$(klab "$K")
      log="$LOGS/$lab/$t/K_$kl.log"
      if [ "${TD_ANISO:-0}" = 1 ]; then
        # estado inicial y ventana de la corrida de TDNEGF con la misma K (run_aniso.jl):
        # la eLLG arranca de su estado en t_on + t_rise y termina en su t_final
        tdir="$TDA/$lab/${t}_buf4_adyn0p0/K_$kl"
        est=$(cat "$tdir/estado.txt" 2>/dev/null)
        if [ "$est" != convergido ] && [ "$est" != tope ]; then
          echo "  $lab $t K=$K: TDNEGF sin terminar (${est:-sin estado.txt}), se salta"; continue
        fi
        tf=$(grep -oP 't_final = \K[0-9.eE+-]+' "$tdir/params.txt" | head -n 1)
        targs=(--tdnegf "$tdir" --tfinal "$tf" --overwrite)
      else
        targs=(--periods "$PERIODS")
      fi
      ( "$JULIA" llg_two_moments.jl --tag "$t" --sites "$s" --K "$K" --Kaxis "$KAXIS" --aniso-out \
            "${targs[@]}" --save-last "$SAVE_LAST" $EXTRA > "$log" 2>&1 \
          && echo "  $lab $t K=$K: listo" || echo "  $lab $t K=$K: FALLO (ver $log)" ) &
      n=$((n + 1))
    done
  done
done
wait
echo "corridas lanzadas: $n"
