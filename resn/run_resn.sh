#!/usr/bin/env bash
# Experimentos ReSN para dejar corriendo toda la noche en el Mac (MPS) o en la GPU.
# Reanudable: si el JSON ya existe, se salta.
# Uso:  bash run_resn.sh [ruta_a_ReSN/data (default ../../ReSN/data)] [device]
#   device: auto (default) | mps | cuda | cpu
set -u
HERE="$(cd "$(dirname "$0")" && pwd)"
DATA="$(cd "${1:-$HERE/../../ReSN/data}" && pwd)"
DEV="${2:-auto}"
cd "$HERE"
mkdir -p results logs

run () {  # dataset protocol reg variant seed
  local ds=$1 pr=$2 reg=$3 var=$4 seed=$5
  local name="MF"; [ "$reg" != "0" ] && name="ReSN-$var"
  local f="results/${ds}_${pr}_${name}_reg${reg}_seed${seed}.json"
  if [ -f "$f" ]; then echo "[skip] $f"; return; fi
  echo "[$(date '+%H:%M:%S')] $ds $pr $name reg=$reg seed=$seed"
  python resn.py --data_dir "$DATA" --dataset "$ds" --protocol "$pr" --reg "$reg" --reg_variant "$var" \
      --seed "$seed" --device "$DEV" > "logs/${ds}_${pr}_${name}_reg${reg}_seed${seed}.log" 2>&1 \
      || echo "   ERROR (ver logs/)"
  tail -3 "logs/${ds}_${pr}_${name}_reg${reg}_seed${seed}.log" | head -1
}

if [ -z "${ONLY_SAMESPLIT:-}" ]; then
# 1) Datasets chicos (minutos): Coat y Yahoo!R3 con test de exposición uniforme  (SKIP_SMALL=1 las salta)
for ds in ${SMALL_DS-coat yahooR3}; do
  [ -n "${SKIP_SMALL:-}" ] && break
  for seed in 0 1 2; do run $ds uniform 0 code $seed; run $ds uniform 0.01 code $seed; done
  for reg in 0.001 0.1; do run $ds uniform $reg code 0; done
  run $ds uniform 0.01 paper 0
done
# 2) ML-1M, paradigma Common y Debiased (lo principal de la Tabla 3)
for pr in common debiased; do
  run ml-1m $pr 0 code 0
  run ml-1m $pr 0.01 code 0
done
# (ML1M_CORE=1: antes de los barridos, las semillas 1 y 2 de MF y ReSN-0,01, que dan el test de significancia)
if [ -n "${ML1M_CORE:-}" ]; then
  for seed in 1 2; do for pr in common debiased; do run ml-1m $pr 0 code $seed; run ml-1m $pr 0.01 code $seed; done; done
fi
for pr in common debiased; do
  for reg in 0.001 0.1; do run ml-1m $pr $reg code 0; done
  run ml-1m $pr 0.01 paper 0
done
# 3) semillas extra para el test de significancia
for seed in 1 2; do for pr in debiased common; do run ml-1m $pr 0 code $seed; run ml-1m $pr 0.01 code $seed; done; done
fi

# 4) Mismo split que CausalEPP (train/val/test exportados con causalepp/export_split_to_resn.py).
#    Uso:  SAMESPLIT="MovieLens-1M_cepp" bash run_resn.sh ../../ReSN/data cuda
#    (con ONLY_SAMESPLIT=1 se saltan las tandas 1 a 3 y solo corre esta)
#    Otras opciones: SKIP_SMALL=1 (salta Coat y Yahoo!R3, ya hechos), ML1M_CORE=1 (primero las semillas 1 y 2 de ML-1M)
#    (la carpeta MovieLens-1M_cepp debe estar dentro de ReSN/data). Cada dataset: MF y ReSN con 3 semillas,
#    más el barrido de regularización (0,001 y 0,1) y la variante del paper, con una semilla.
for ds in ${SAMESPLIT:-}; do
  for seed in 0 1 2; do run $ds common 0 code $seed; run $ds common 0.01 code $seed; done
  for reg in 0.001 0.1; do run $ds common $reg code 0; done
  run $ds common 0.01 paper 0
done
echo "Listo."
