#!/usr/bin/env bash
# Experimentos adicionales del estudio de reproducibilidad (después del informe intermedio).
# Reanudable: si el JSON de resultado ya existe, la corrida se salta.
#
# Uso:  bash run_extra.sh <ruta_repo_CausalEPP> <grupo>
#   grupos:
#     cepp    CausalEPP en ML-1M (LightGCN), semillas 20-22 (repite las que compartieron checkpoint)
#     tide    TIDE en ML-1M (LightGCN), semillas 21 y 22            -> CausalEPP vs TIDE con 3 semillas
#     inv     CausalEPP-Inv en ML-1M (LightGCN), semillas 20-22     -> variante principal del paper (Ec. 14-15)
#     mf      ML-1M con backbone MF: base, TIDE, CausalEPP, 20-22   -> mismo backbone que ReSN
#     alpha   CausalEPP en ML-1M con alpha en {0; 0,1; 2; 5}, s. 20 -> análisis de sensibilidad
#     ciao    Ciao: base, PDA, TIDE, CausalEPP, -pop, -inv, 20-22   -> reproducción en datos originales
#     amazon  Amazon-Music: base, PDA, TIDE, CausalEPP, -inv, 20-22 -> reproducción en datos originales
# SEEDS="20" o ALPHAS="2" limitan un grupo para repartirlo entre varios procesos en paralelo.
# Requiere patch_causalepp.py, patch_bias_metrics.py y patch_extra.py aplicados al repositorio.
set -u
REPO="${1:?falta la ruta del repositorio de CausalEPP}"
GRUPO="${2:?falta el grupo}"
cd "$REPO" || exit 1
mkdir -p results logs_runs

# run dataset backbone metodo semilla [variante] [VAR=valor ...]
#   La variante solo cambia el nombre del resultado (p. ej. "inv" -> CausalEPP-inv).
run () {
  local ds=$1 bb=$2 m=$3 seed=$4; shift 4
  local variant=""; if [ $# -gt 0 ] && [[ "$1" != *=* ]]; then variant=$1; shift; fi
  local mname="$m"; [ -n "$variant" ] && mname="${m}-${variant}"
  local final="results/${ds}_${bb}_${mname}_seed${seed}.json"
  if [ -f "$final" ]; then echo "[skip] $final"; return; fi
  # Datasets nativos del paper: sus hiperparámetros. ML-1M: los de Ciao y popularidad temporal cargada.
  local hp="" pop="0"
  case "$ds" in Ciao|Amazon-Music|Douban-movie) ;; *) hp="Ciao"; pop="1";; esac
  local tag="${ds}_${bb}_${mname}_seed${seed}"
  echo "[$(date '+%H:%M:%S')] start $tag $*"
  local t0=$(date +%s)
  # CEPP_VARIANT hace que main.py escriba results/<ds>_<bb>_<método>-<variante>_seed<k>.json (patch_extra.py),
  # así una variante nunca pisa el resultado del método base, aunque corran en paralelo.
  env CEPP_DATASET="$ds" CEPP_BACKBONE="$bb" CEPP_METHOD="$m" CEPP_SEED="$seed" CEPP_HP_LIKE="$hp" \
      CEPP_LOAD_POP="$pop" CEPP_VARIANT="$variant" "$@" timeout "${RUN_TIMEOUT:-6h}" python main.py > "logs_runs/${tag}.log" 2>&1
  local ec=$?
  echo "[$(date '+%H:%M:%S')] end   $tag exit=$ec ($(( ($(date +%s)-t0)/60 )) min) :: $(grep -E '^recall=' logs_runs/${tag}.log | tail -1)"
}

case "$GRUPO" in
  cepp)
    # Repite CausalEPP en ML-1M: las semillas 20 y 21 originales compartieron el checkpoint (ver patch_extra.py).
    for s in ${SEEDS:-20 21 22}; do run MovieLens-1M LightGCN CausalEPP $s; done ;;
  tide)
    for s in ${SEEDS:-21 22}; do run MovieLens-1M LightGCN TIDE $s; done ;;
  inv)
    for s in ${SEEDS:-20 21 22}; do run MovieLens-1M LightGCN CausalEPP $s inv CEPP_INV=1; done ;;
  mf)
    for s in ${SEEDS:-20 21 22}; do for m in base TIDE CausalEPP; do run MovieLens-1M MF "$m" $s; done; done ;;
  alpha)
    for a in ${ALPHAS:-0 0.1 2 5}; do run MovieLens-1M LightGCN CausalEPP 20 "alpha$a" CEPP_ALPHA=$a; done ;;
  ciao)
    for s in 20 21 22; do
      for m in base PDA TIDE CausalEPP; do run Ciao LightGCN "$m" $s; done
      run Ciao LightGCN CausalEPP $s pop CEPP_LOAD_POP=1
      run Ciao LightGCN CausalEPP $s inv CEPP_INV=1
    done ;;
  amazon)
    for s in 20 21 22; do
      for m in base PDA TIDE CausalEPP; do run Amazon-Music LightGCN "$m" $s; done
      run Amazon-Music LightGCN CausalEPP $s inv CEPP_INV=1
    done ;;
  *) echo "grupo desconocido: $GRUPO"; exit 1 ;;
esac
echo "Listo ($GRUPO)."
