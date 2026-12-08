#!/usr/bin/env bash
# Prepara el entorno y los repos oficiales (en commits fijos) al lado de esta carpeta.
#   Linux / WSL2 con GPU NVIDIA:  bash setup.sh gpu
#   Mac (Apple Silicon):          bash setup.sh mac
set -e
MODE="${1:-gpu}"
HERE="$(cd "$(dirname "$0")" && pwd)"
PARENT="$(dirname "$HERE")"
PY="${PYTHON:-python3}"

echo "== entorno virtual en $HERE/.venv"
$PY -m venv "$HERE/.venv"
source "$HERE/.venv/bin/activate"
pip install -q --upgrade pip
# Versiones compatibles con el código de CausalEPP (NumPy 1.x; Python 3.10-3.12)
pip install -q "numpy<2" "pandas>=2.0,<2.2" "scikit-learn<1.4" "scipy<1.12" cppimport pybind11 \
               zstandard duckdb pyarrow matplotlib tabulate requests fastf1
if [ "$MODE" = "gpu" ]; then
  pip install -q torch --index-url https://download.pytorch.org/whl/cu121
else
  pip install -q torch
fi
python -c "import torch; print('torch', torch.__version__, '| cuda:', torch.cuda.is_available(), '| mps:', torch.backends.mps.is_available())"

echo "== repos oficiales"
if [ ! -d "$PARENT/CausalEPP" ]; then
  git clone https://github.com/ShiyinTan/CausalEPP "$PARENT/CausalEPP"
  git -C "$PARENT/CausalEPP" checkout -q df5be0cd65e397130f8aa97c2618a727e3260763
fi
python "$HERE/causalepp/patch_causalepp.py" "$PARENT/CausalEPP"
python "$HERE/causalepp/patch_bias_metrics.py" "$PARENT/CausalEPP"
if [ ! -d "$PARENT/ReSN" ]; then
  git clone https://github.com/LIN452/ReSN "$PARENT/ReSN"
  git -C "$PARENT/ReSN" checkout -q a190a0737a4b0a5975dcf26e2308c049a3569bc1
fi
echo "== listo. Activa el entorno con:  source $HERE/.venv/bin/activate"
