#!/usr/bin/env python3
"""
Parche para guardar las listas top-K que produce el evaluador de CausalEPP en la evaluación final en TEST,
para mostrar ejemplos concretos de recomendación (comentario del profesor en la sesión de pósters).

Con CEPP_DUMP_TOPK=<ruta.npz>, cada llamada a Evaluator.test() con opt.val == False (la evaluación final
en test) guarda:
    users : (n,)   ids de los usuarios de test
    items : (n, K) ítems recomendados, ordenados de mayor a menor puntaje (ya sin los ítems de train)
    scores: (n, K) puntaje de cada ítem recomendado
Son exactamente las listas con que se calculan recall, NDCG y las métricas de sesgo.
Sin la variable de entorno, el código no cambia su comportamiento.

Uso:  python patch_dump_topk.py ../../CausalEPP        (idempotente; aplicar después de patch_causalepp.py)
"""
import sys
from pathlib import Path

MARK = "# [dump-topk]"


def sub(text, old, new, fname):
    if text.count(old) != 1:
        raise SystemExit(f"[dump-topk] fragmento no encontrado (o repetido) en {fname}:\n{old}")
    return text.replace(old, new)


def main(repo):
    p = Path(repo) / "evaluate.py"
    t = p.read_text()
    if MARK in t:
        print("[dump-topk] ya estaba parcheado")
        return
    t = sub(t, "        all_result = []\n",
            "        all_result = []\n"
            f"        _dump_u, _dump_i, _dump_s = [], [], []  {MARK}\n", "evaluate.py")
    t = sub(t, "            batch_result = self.evaluate(\n",
            f"            if not opt.val:  {MARK} top-K ordenado de este lote\n"
            "                _rb = np.asarray(rate_batch)\n"
            "                _idx = np.argpartition(_rb, -max_top, axis=1)[:, -max_top:]\n"
            "                _sc = np.take_along_axis(_rb, _idx, axis=1)\n"
            "                _ord = np.argsort(-_sc, axis=1)\n"
            "                _dump_u.append(np.asarray(user_batch))\n"
            "                _dump_i.append(np.take_along_axis(_idx, _ord, axis=1))\n"
            "                _dump_s.append(np.take_along_axis(_sc, _ord, axis=1))\n"
            "            batch_result = self.evaluate(\n", "evaluate.py")
    t = sub(t, "        all_result = np.concatenate(all_result, axis=0)\n",
            "        all_result = np.concatenate(all_result, axis=0)\n"
            f"        import os as _os  {MARK}\n"
            "        if _os.environ.get('CEPP_DUMP_TOPK') and not opt.val and _dump_u:\n"
            "            np.savez(_os.environ['CEPP_DUMP_TOPK'], users=np.concatenate(_dump_u),\n"
            "                     items=np.concatenate(_dump_i), scores=np.concatenate(_dump_s))\n"
            "            print('[dump-topk] listas top-K guardadas en', _os.environ['CEPP_DUMP_TOPK'])\n",
            "evaluate.py")
    p.write_text(t)
    print("[dump-topk] OK")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "../../CausalEPP")
