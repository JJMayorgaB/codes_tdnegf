#!/usr/bin/env bash
# run_aniso.sh -- TDNEGF+LLG con anisotropia H_K = -K Σ (M^z)^2 (activa desde t = 0), precesion en y.
#   conjuntos: (γso, J_sd, θ, Ω) = (0.1, 0.2, 10°, 0.005) y (0.5, 0.2, 10°, 0.005)
#   configuracion: DFF F1-2
#   K ∈ {+5e-3, -5e-3, +1e-2, -1e-2}
# = 8 corridas a la vez, por tramos de 30 periodos hasta converger (+1 tramo) o 150 periodos.
#
# Salida:  y_precession/<KAXIS>_anisotropy_output/DFF/F1-2/<param_tag>/K_<K>/
# Logs:    y_precession/<KAXIS>_anisotropy_output/logs/DFF/F1-2/<param_tag>/K_<K>.log
# Una corrida interrumpida se retoma sola desde su ultimo checkpoint al volver a lanzar.
#
# Uso (en tmux, desde TDNEGF_LLG_implementation):
#   bash run_aniso.sh
#   BLAS=8 KS_LIST="5e-3 -5e-3" bash run_aniso.sh
#   KAXIS=y bash run_aniso.sh            # anisotropy axis: z (default) or y
set -u
cd "$(dirname "$0")"

BLAS=${BLAS:-8}
JULIA=${JULIA:-julia}
AX=y
export KAXIS=${KAXIS:-z}
OUT=${AX}_precession/${KAXIS}_anisotropy_output

#      GSO  JSD  THETA OMEGA
SETS=("0.1  0.2  10    0.005"
      "0.5  0.2  10    0.005")
DIR=DFF/F1-2
FPOS=1,2
read -r -a KS <<< "${KS_LIST:-5e-3 -5e-3 1e-2 -1e-2}"

# mismo param_tag que common.jl (round(x; digits = 4), '.' -> 'p'; buf4, adyn0p0)
tag() {
  python3 -c "import sys
f=lambda x: str(round(float(x),4)).replace('.','p').replace('-','m')
g,j,th,om=sys.argv[1:]
print(f'gso{f(g)}_jsd{f(j)}_th{round(float(th))}deg_Om{f(om)}_buf4_adyn0p0')" "$@"
}
klab() { case "$1" in -*) echo "$1" ;; *) echo "+$1" ;; esac; }

n=0
for s in "${SETS[@]}"; do
  read -r g j th om <<< "$s"
  t=$(tag "$g" "$j" "$th" "$om")
  mkdir -p "$OUT/logs/$DIR/$t"
  for K in "${KS[@]}"; do
    kl=$(klab "$K")
    log="$OUT/logs/$DIR/$t/K_$kl.log"
    echo "  lanzando $DIR/$t/K_$kl  ($(date +%H:%M))"
    ( KANIS=$K GSO=$g JSD=$j THETA=$th OMEGA=$om OPENBLAS_NUM_THREADS=$BLAS \
        "$JULIA" run_aniso.jl "$AX" "$FPOS" >> "$log" 2>&1 \
      && echo "  terminado: $DIR/$t/K_$kl ($(tail -n 1 "$OUT/$DIR/$t/K_$kl/estado.txt" 2>/dev/null))" \
      || echo "  FALLO: $DIR/$t/K_$kl (ver $log)" ) &
    n=$((n + 1))
  done
done
wait
echo "corridas listas ($n lanzadas)"
