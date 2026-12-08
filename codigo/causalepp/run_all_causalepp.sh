#!/usr/bin/env bash
# Corre CausalEPP y sus baselines (base, IPS, PD, PDA, DICE, TIDE) sobre MF y LightGCN.
# Pensado para dejarlo corriendo toda la noche en la RTX 3060 (Linux o WSL2).
# Es reanudable: si un resultado ya existe en results/, se salta esa corrida.
#
# Uso:   bash run_all_causalepp.sh [ruta_repo_CausalEPP] [datasets...]
# Ej.:   bash run_all_causalepp.sh ../CausalEPP Ciao Amazon-Music
#        bash run_all_causalepp.sh ../CausalEPP MovieLens-1M
set -u
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
REPO="${1:-../CausalEPP}"; shift || true
DATASETS=("$@"); [ ${#DATASETS[@]} -eq 0 ] && DATASETS=(Ciao Amazon-Music)
cd "$REPO" || exit 1
mkdir -p results logs_runs

# run dataset backbone method seed [variante] [VAR=valor ...]
#   variante: sufijo para el nombre del resultado (p. ej. "orig" -> CausalEPP-orig)
run () {
  local ds=$1 bb=$2 m=$3 seed=$4; shift 4
  local variant=""; if [ $# -gt 0 ] && [[ "$1" != *=* ]]; then variant=$1; shift; fi
  local mname="$m"; [ -n "$variant" ] && mname="${m}-${variant}"
  local final="results/${ds}_${bb}_${mname}_seed${seed}.json"
  [ "$m" = "TIDE" ] && final="results/${ds}_${bb}_TIDE-int_seed${seed}.json"
  if [ -f "$final" ]; then echo "[skip] $final"; return; fi
  local hp="" pop="0"
  case "$ds" in Ciao|Amazon-Music|Douban-movie|gowalla) ;; *) hp="Ciao"; pop="1";; esac
  local tag="${ds}_${bb}_${mname}_seed${seed}"
  echo "[$(date '+%H:%M:%S')] start $tag $*"
  local t0=$(date +%s)
  env CEPP_DATASET="$ds" CEPP_BACKBONE="$bb" CEPP_METHOD="$m" CEPP_SEED="$seed" CEPP_HP_LIKE="$hp" \
      CEPP_LOAD_POP="$pop" "$@" timeout "${RUN_TIMEOUT:-2h}" python main.py > "logs_runs/${tag}.log" 2>&1
  local ec=$?
  if [ -n "$variant" ] && [ -f "results/${ds}_${bb}_${m}_seed${seed}.json" ]; then
    mv "results/${ds}_${bb}_${m}_seed${seed}.json" "$final"
  fi
  echo "[$(date '+%H:%M:%S')] end   $tag exit=$ec ($(( ($(date +%s)-t0)/60 )) min) :: $(grep -E '^recall=' logs_runs/${tag}.log | tail -1)"
}

# MovieLens-1M es grande (~1 h por corrida): solo LightGCN con base, PDA y CausalEPP, 3 semillas.
# Orden: primero CausalEPP y base (lo que responde la pregunta de replicabilidad).
if [ "${DATASETS[0]}" = "MovieLens-1M" ]; then
  # SEEDS="21 22" permite repartir las semillas entre varios procesos (p. ej. en Colab).
  SEEDS_ML="${SEEDS:-20 21 22}"
  for seed in $SEEDS_ML; do for m in CausalEPP base; do run MovieLens-1M LightGCN "$m" $seed; done; done
  case " $SEEDS_ML " in *" 20 "*) run MovieLens-1M LightGCN PDA 20;; esac
  echo "Listo (MovieLens-1M). Resume con:  python $SCRIPT_DIR/../collect_results.py --causalepp_repo $(pwd)"
  exit 0
fi

# 1) Lo central del paper: LightGCN con base, los mejores baselines (PDA, TIDE) y CausalEPP
for ds in "${DATASETS[@]}"; do for m in base PDA TIDE CausalEPP; do run "$ds" LightGCN "$m" 20; done; done
# 2) MF, todos los métodos
for ds in "${DATASETS[@]}"; do for m in base IPS PD PDA DICE TIDE CausalEPP; do run "$ds" MF "$m" 20; done; done
# 3) Resto de baselines con LightGCN
for ds in "${DATASETS[@]}"; do for m in IPS PD DICE; do run "$ds" LightGCN "$m" 20; done; done
# 4) Semillas extra para el test de significancia (base vs CausalEPP)
for seed in 21 22; do for ds in "${DATASETS[@]}"; do for m in base CausalEPP; do run "$ds" LightGCN "$m" $seed; done; done; done
# 5) Ablaciones de los hallazgos:
for ds in "${DATASETS[@]}"; do
  # 5a) Ciao: con la popularidad temporal cargada (en el original queda en 0 para Ciao)
  [ "$ds" = "Ciao" ] && run "$ds" LightGCN CausalEPP 20 pop CEPP_LOAD_POP=1
  # 5b) indexación ORIGINAL (bug B x B): no termina (21 h sin acabar en nuestra prueba). Solo con RUN_ORIG=1.
  [ "${RUN_ORIG:-0}" = "1" ] && run "$ds" MF CausalEPP 20 orig CEPP_FIX_INDEXING=0
done
echo "Listo. Resume con:  python $SCRIPT_DIR/../collect_results.py --causalepp_repo $(pwd)"
