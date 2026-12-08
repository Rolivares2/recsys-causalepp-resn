#!/usr/bin/env python3
"""
Parche adicional sobre el repositorio de CausalEPP (después de patch_causalepp.py y patch_bias_metrics.py).

1) CausalEPP-Inv (Ec. 14-15 del paper). El código público calcula los gradientes de la media móvil de la
   sensibilidad del usuario y de la popularidad del ítem (models.py), pero evaluate.py nunca los usa: la
   inferencia toma el valor del último instante y los parámetros dt_u/dt_i no se leen. Con CEPP_INV=1 la
   inferencia usa los valores pronosticados
        s*_u = s_u^T + dMA/dt(s_u^T) * dt_u        p*_i = p_i^T + dMA/dt(p_i^T) * dt_i
   en el término de alineación exp(-alpha |s*_u - p*_i|). (La popularidad local que multiplica a la
   conformidad no se pronostica, porque el código no calcula su gradiente.)

2) Hiperparámetros por variable de entorno, para el análisis de sensibilidad:
        CEPP_ALPHA     -> smooth_parm_alpha (alpha de la Ec. 7/17; por defecto 0,5)
        CEPP_QUANTILE  -> high_popularity_quantile (define los ítems populares; por defecto 0,8 = top 20 %)
   (CEPP_DT_U y CEPP_DT_I ya los agrega patch_causalepp.py.)

Uso:  python patch_extra.py ../../CausalEPP        (idempotente)
"""
import sys
from pathlib import Path

MARK = "# [extra-patch]"


def sub(text, old, new, fname):
    if text.count(old) != 1:
        raise SystemExit(f"[extra-patch] fragmento no encontrado (o repetido) en {fname}:\n{old}")
    return text.replace(old, new)


def main(repo):
    repo = Path(repo)

    # ---- config.py: alpha y cuantil desde el entorno (al final de get_para, para que nada los pise)
    p = repo / "config.py"
    t = p.read_text()
    if MARK not in t:
        t = sub(t,
                "        if _os.environ.get('CEPP_EPOCHS'):\n            self.epochs = int(_os.environ['CEPP_EPOCHS'])\n",
                "        if _os.environ.get('CEPP_EPOCHS'):\n            self.epochs = int(_os.environ['CEPP_EPOCHS'])\n"
                f"        {MARK}\n"
                "        if _os.environ.get('CEPP_ALPHA'): self.smooth_parm_alpha = float(_os.environ['CEPP_ALPHA'])\n"
                "        if _os.environ.get('CEPP_QUANTILE'): self.high_popularity_quantile = float(_os.environ['CEPP_QUANTILE'])\n",
                "config.py")
        p.write_text(t)

    # ---- evaluate.py: inferencia con intervención temporal (CausalEPP-Inv)
    p = repo / "evaluate.py"
    t = p.read_text()
    if MARK not in t:
        old = ("                sensitivity_u = (self.model.user_sensitivity_all_times.iloc[user_batch.cpu().numpy(), 100].values).reshape(-1,1) # [#u, 1]\n"
               "                short_term_popularity_norm_i = (self.model.item_frequency_all_times_norm.iloc[item_batch.cpu().numpy(), 100].values).reshape(1,-1) # [1, #i]\n")
        new = old + (
            f"                import os as _os  {MARK} CausalEPP-Inv: Ec. 14-15 (pronóstico con el gradiente de la media móvil)\n"
            "                if _os.environ.get('CEPP_INV', '0') == '1':\n"
            "                    _u = user_batch.cpu().numpy(); _i = np.asarray(item_batch.cpu().numpy())\n"
            "                    _gu = self.model.user_sensitivity_gradients_all_times.iloc[_u, 100].values.reshape(-1, 1)\n"
            "                    _gi = self.model.item_frequency_gradients_all_times.iloc[_i, 100].values.reshape(1, -1)\n"
            "                    sensitivity_u = np.clip(sensitivity_u + _gu * opt.dt_u, 1e-3, 1.0)\n"
            "                    short_term_popularity_norm_i = np.clip(short_term_popularity_norm_i + _gi * opt.dt_i, 0.0, 1.0)\n")
        t = sub(t, old, new, "evaluate.py")
        p.write_text(t)
    # ---- config.py: nombre del checkpoint único por proceso. Con el original (fecha con resolución de
    #      segundos + backbone + método), dos corridas lanzadas en el mismo segundo comparten el archivo
    #      y cada una puede terminar evaluando el modelo de la otra.
    p = repo / "config.py"
    t = p.read_text()
    if "[extra-patch-ckpt]" not in t:
        original = ("        model_path = model_dir + '/' + str_time + '_' + \\\n"
                    "            self.backbone + \"_\" + self.method + '.pth'\n")
        t = sub(t, original,
                original
                + "        import os as _os2  # [extra-patch-ckpt] checkpoint único por proceso\n"
                + "        model_path = model_path[:-4] + '_pid%d.pth' % _os2.getpid()\n",
                "config.py")
        p.write_text(t)

    # ---- main.py: las variantes (CEPP_VARIANT) escriben su propio JSON y no pisan el del método base
    p = repo / "main.py"
    t = p.read_text()
    if MARK not in t:
        t = sub(t,
                "    fn = 'results/%s_%s_%s_seed%d.json' % (opt.dataset, opt.backbone, opt.method, opt.seed)\n",
                f"    import os as _os  {MARK} variantes con nombre propio\n"
                "    _var = _os.environ.get('CEPP_VARIANT', '')\n"
                "    _mname = opt.method + ('-' + _var if _var else '')\n"
                "    out['method'] = _mname\n"
                "    out['variant_env'] = {k: v for k, v in _os.environ.items() if k in ('CEPP_INV', 'CEPP_ALPHA', 'CEPP_QUANTILE', 'CEPP_LOAD_POP', 'CEPP_DT_U', 'CEPP_DT_I')}\n"
                "    fn = 'results/%s_%s_%s_seed%d.json' % (opt.dataset, opt.backbone, _mname, opt.seed)\n",
                "main.py")
        p.write_text(t)
    print("[extra-patch] OK")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "../../CausalEPP")
