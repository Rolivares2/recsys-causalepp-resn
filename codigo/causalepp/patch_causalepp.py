"""
Aplica parches mínimos al repo oficial de CausalEPP (https://github.com/ShiyinTan/CausalEPP) para:
  1. Elegir dataset / método / backbone / semilla por variables de entorno (el original los tiene fijos en config.py).
  2. Soportar datasets nuevos (p. ej. F1Reddit) sin tocar cada if/elif: el módulo C++ se busca como pybind_<dataset>.
  3. Evaluación final en TEST: el original selecciona la mejor época en validación pero luego
     test_after_training() vuelve a evaluar en VALIDACIÓN (opt.val = True). Aquí se evalúa en test.
  4. Guardar los resultados finales en results/<dataset>_<backbone>_<method>_seed<k>.json.

Uso:  python patch_causalepp.py ../CausalEPP
Es idempotente: si ya está parcheado, no hace nada.
"""
import sys
from pathlib import Path

MARK = "# [patched-by-proyecto-f1]"


def sub(text, old, new, fname, count=1):
    n = text.count(old)
    if n < count:
        raise SystemExit(f"[patch] No encontré el fragmento esperado en {fname}:\n{old}")
    return text.replace(old, new)


def main(repo):
    repo = Path(repo)
    cfg = repo / "config.py"
    t = cfg.read_text()
    if MARK in t:
        print("[patch] ya estaba parcheado")
        return

    # ---- config.py
    t = sub(t, "        self.data_process = False\n",
            "        self.data_process = False\n"
            f"        {MARK}\n"
            "        import os as _os\n"
            "        self.dataset = _os.environ.get('CEPP_DATASET', self.dataset)\n"
            "        self.method = _os.environ.get('CEPP_METHOD', self.method)\n"
            "        self.backbone = _os.environ.get('CEPP_BACKBONE', self.backbone)\n"
            "        self.val = _os.environ.get('CEPP_VAL', '1') == '1'\n"
            "        self.hp_like = _os.environ.get('CEPP_HP_LIKE', '')\n"
            "        self.seed = int(_os.environ.get('CEPP_SEED', '20'))\n"
            "        if _os.environ.get('CEPP_DT_I'): self.dt_i = int(_os.environ['CEPP_DT_I'])\n"
            "        if _os.environ.get('CEPP_DT_U'): self.dt_u = int(_os.environ['CEPP_DT_U'])\n", "config.py")
    t = sub(t, "    def get_para(self):\n        self.get_data_process_para()\n",
            "    def get_para(self):\n"
            f"        {MARK} hiperparámetros de otro dataset para datasets nuevos (CEPP_HP_LIKE)\n"
            "        _real = self.dataset\n"
            "        if getattr(self, 'hp_like', ''):\n"
            "            self.dataset = self.hp_like\n"
            "        self._get_para_inner()\n"
            "        self.dataset = _real\n"
            "        import os as _os\n"
            "        if _os.environ.get('CEPP_EPOCHS'):\n"
            "            self.epochs = int(_os.environ['CEPP_EPOCHS'])\n\n"
            "    def _get_para_inner(self):\n"
            "        self.get_data_process_para()\n", "config.py")
    cfg.write_text(t)

    generic = '"pybind_" + opt.dataset.lower().replace("-", "_")'
    # ---- models.py / evaluate.py
    for fn in ["models.py", "evaluate.py"]:
        p = repo / fn
        t = p.read_text()
        t = sub(t, "        elif opt.dataset == 'gowalla':\n            self.pbd = cppimport.imp(\"pybind_gowalla\")\n",
                "        elif opt.dataset == 'gowalla':\n            self.pbd = cppimport.imp(\"pybind_gowalla\")\n"
                f"        else:  {MARK}\n            self.pbd = cppimport.imp({generic})\n", fn)
        p.write_text(t)

    # ---- data/dataset.py
    p = repo / "data" / "dataset.py"
    t = p.read_text()
    t = sub(t, "elif opt.dataset == 'gowalla':\n    pbd = cppimport.imp(\"pybind_gowalla\")\n",
            "elif opt.dataset == 'gowalla':\n    pbd = cppimport.imp(\"pybind_gowalla\")\n"
            f"else:  {MARK}\n    pbd = cppimport.imp({generic})\n", "data/dataset.py")
    p.write_text(t)

    # ---- main.py
    p = repo / "main.py"
    t = p.read_text()
    t = sub(t, "    elif opt.dataset == 'gowalla':\n        pbd = cppimport.imp(\"pybind_gowalla\")\n",
            "    elif opt.dataset == 'gowalla':\n        pbd = cppimport.imp(\"pybind_gowalla\")\n"
            f"    else:  {MARK}\n        pbd = cppimport.imp({generic})\n", "main.py")
    t = sub(t, "    setup_seed(20)\n", "    setup_seed(opt.seed)\n", "main.py")
    t = sub(t,
            "    opt.val = True # False\n    opt.get_input_path()\n    print('---------testing----------')\n    main()\n",
            f"    {MARK} evaluación final en TEST (el original volvía a evaluar en validación)\n"
            "    opt.val = os.environ.get('CEPP_FINAL_EVAL', 'test') == 'val'\n"
            "    opt.get_input_path()\n"
            "    print('---------testing (%s)----------' % ('val' if opt.val else 'test'))\n"
            "    _dump_results(main())\n", "main.py")
    t = sub(t, "        opt.method = 'TIDE-int'\n        print('---------testing TIDE-int----------')\n        main()\n",
            "        opt.method = 'TIDE-int'\n        print('---------testing TIDE-int----------')\n        _dump_results(main())\n",
            "main.py")
    t = sub(t, "def test_after_training():\n",
            "def _dump_results(perf):\n"
            f"    {MARK}\n"
            "    import json\n"
            "    os.makedirs('results', exist_ok=True)\n"
            "    out = {k: (v.tolist() if hasattr(v, 'tolist') else v) for k, v in perf.items()}\n"
            "    out.update({'dataset': opt.dataset, 'backbone': opt.backbone, 'method': opt.method,\n"
            "                'seed': opt.seed, 'eval_split': 'val' if opt.val else 'test', 'topk': opt.topk,\n"
            "                'model_path': opt.model_path})\n"
            "    fn = 'results/%s_%s_%s_seed%d.json' % (opt.dataset, opt.backbone, opt.method, opt.seed)\n"
            "    with open(fn, 'w') as f:\n"
            "        json.dump(out, f, indent=1)\n"
            "    print('resultados guardados en', fn)\n\n\n"
            "def test_after_training():\n", "main.py")
    p.write_text(t)

    # ---- models.py: BUG de indexación en CausalEPP.forward
    # df.iloc[filas, columnas] con dos arreglos hace indexación EXTERIOR (B x B), no elemento a elemento.
    # Con batch 8192 crea matrices de 8192x8192 por lookup (memoria enorme) y mezcla la sensibilidad de un
    # usuario con el bloque temporal de otras interacciones. CEPP_FIX_INDEXING=1 (default) usa el indexado
    # elemento a elemento que pretende el paper; CEPP_FIX_INDEXING=0 conserva el comportamiento original.
    p = repo / "models.py"
    t = p.read_text()
    for frame, rows in [("self.user_sensitivity_all_times", "user_u_np"),
                        ("self.item_frequency_all_times_norm", "item_i_np"),
                        ("self.item_frequency_all_times_norm", "item_j_np")]:
        old_expr = f"torch.from_numpy({frame}.iloc[{rows}, time_block].values)"
        new_expr = (f"torch.from_numpy({frame}.values[{rows}, time_block] "
                    f"if os.environ.get('CEPP_FIX_INDEXING', '1') == '1' else {frame}.iloc[{rows}, time_block].values)")
        t = sub(t, old_expr, new_expr, "models.py")
    p.write_text(t)

    # ---- models.py: CausalEPP solo carga la popularidad temporal (módulo C++) para Amazon/CDs/Douban.
    # Para cualquier otro dataset (Ciao incluido) pbd.popularity() devuelve 0 y el término de conformidad se
    # anula. CEPP_LOAD_POP=1 fuerza la carga (lo usamos para F1Reddit y como ablación en Ciao).
    p = repo / "models.py"
    t = p.read_text()
    t = sub(t, "            if opt.dataset in ['Amazon-Music', 'Amazon-CDs_and_Vinyl', 'Douban-movie']:\n",
            "            if opt.dataset in ['Amazon-Music', 'Amazon-CDs_and_Vinyl', 'Douban-movie'] "
            "or os.environ.get('CEPP_LOAD_POP', '0') == '1':  " + MARK + "\n", "models.py")
    p.write_text(t)

    # ---- evaluate.py: np.mat no existe en NumPy 2
    p = repo / "evaluate.py"
    t = p.read_text().replace("np.mat(", "np.asmatrix(")
    p.write_text(t)
    print("[patch] OK")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "../CausalEPP")
