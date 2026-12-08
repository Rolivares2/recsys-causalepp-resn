"""
Parche adicional para CausalEPP: además de recall/precision/NDCG, calcula en la evaluación las métricas de
sesgo que usamos con ReSN, sobre las mismas listas top-K del evaluador:
  - pop_share : fracción de lo recomendado que cae en el grupo de ítems más popular
                (5 grupos con igual popularidad agregada en train; igual definición que resn/resn.py)
  - novelty   : autoinformación media -log2 p(i) de lo recomendado, con p(i) = (freq+1)/(sum+N)
  - coverage  : fracción del catálogo que aparece en alguna lista top-K
Se guardan en el JSON de resultados junto con las demás métricas.

Uso:  python patch_bias_metrics.py ../../CausalEPP
Es idempotente.
"""
import sys
from pathlib import Path

MARK = "# [bias-metrics]"


def sub(text, old, new, fname):
    if text.count(old) != 1:
        raise SystemExit(f"[bias-patch] fragmento no encontrado (o repetido) en {fname}:\n{old}")
    return text.replace(old, new)


METHOD = '''    def _bias_metrics(self, rec):  # [bias-metrics]
        """rec: (n_usuarios, K) con los ítems recomendados (top-K sin ordenar)."""
        freq = np.zeros(self.item_num)
        for items in self.train_items.values():
            np.add.at(freq, np.asarray(items, dtype=int), 1)
        order = np.argsort(-freq)
        cum = np.cumsum(freq[order]) / max(freq.sum(), 1)
        group = np.zeros(self.item_num, dtype=np.int64)
        group[order] = np.minimum((cum * 5).astype(int), 4)
        p = (freq + 1) / (freq.sum() + self.item_num)
        selfinfo = -np.log2(p)
        return {'pop_share': np.array([np.mean(group[rec] == 0)]),
                'novelty': np.array([np.mean(selfinfo[rec])]),
                'coverage': np.array([len(np.unique(rec)) / self.item_num])}

    def run_test(self, epoch):
'''


def main(repo):
    p = Path(repo) / "evaluate.py"
    t = p.read_text()
    if MARK in t:
        print("[bias-patch] ya estaba parcheado")
        return
    t = sub(t, "        all_result = []\n",
            "        all_result = []\n        rec_acc = []  " + MARK + "\n", "evaluate.py")
    t = sub(t, "            batch_result = self.evaluate(\n",
            "            rec_acc.append(np.argpartition(rate_batch, -max_top)[:, -max_top:])  " + MARK + "\n"
            "            batch_result = self.evaluate(\n", "evaluate.py")
    t = sub(t, "        result['mrr'] += final_result[6]\n        return result\n",
            "        result['mrr'] += final_result[6]\n"
            "        result.update(self._bias_metrics(np.concatenate(rec_acc, axis=0)))  " + MARK + "\n"
            "        return result\n", "evaluate.py")
    t = sub(t, "    def run_test(self, epoch):\n", METHOD, "evaluate.py")
    t = sub(t, "        self.best_perf['mrr'] = ret['mrr']\n",
            "        self.best_perf['mrr'] = ret['mrr']\n"
            "        for _k in ('pop_share', 'novelty', 'coverage'):  " + MARK + "\n"
            "            self.best_perf[_k] = ret[_k]\n", "evaluate.py")
    p.write_text(t)
    print("[bias-patch] OK")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "../../CausalEPP")
