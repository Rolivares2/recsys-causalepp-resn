"""
Baselines no personalizados del Hito 1 (Random y MostPop) + estadísticas descriptivas,
con EXACTAMENTE el mismo split, protocolo y métricas que resn.py (para que la tabla sea comparable con MF).

  python baselines_simple.py --data_dir ../../ReSN/data --datasets coat yahooR3 ml-1m --out results_baselines.json
  python baselines_simple.py --data_dir ../f1/out/resn --datasets f1reddit --out results_baselines_f1.json
  # splits de CausalEPP (Ciao, Amazon-Music, F1Reddit ya preparados con prepare_dataset.py):
  python baselines_simple.py --causalepp_repo ../../CausalEPP --datasets Ciao Amazon-Music --out results_baselines_cepp.json
"""
import os
import pandas as pd
import argparse
import json

import numpy as np
import torch

from resn import load_txt, make_debiased, split_validation, to_pairs, popularity_groups, evaluate


class FixedScores(torch.nn.Module):
    """Scores = U @ V.T sin materializar la matriz completa (F1Reddit puede ser grande)."""
    def __init__(self, U, V):
        super().__init__()
        self.U, self.V = U, V


def random_model(n_users, n_items, seed=0):
    g = torch.Generator().manual_seed(seed)
    return FixedScores(torch.randn(n_users, 32, generator=g), torch.randn(n_items, 32, generator=g))


def mostpop_model(n_users, item_freq):
    return FixedScores(torch.ones(n_users, 1), torch.tensor(item_freq, dtype=torch.float32).view(-1, 1))


def gini(x):
    x = np.sort(np.asarray(x, dtype=float))
    n = len(x)
    return float((2 * np.arange(1, n + 1) - n - 1).dot(x) / (n * x.sum()))


def run(data_dir, ds, protocol, seed=0):
    train_full = load_txt(f"{data_dir}/{ds}/train.txt")
    test = load_txt(f"{data_dir}/{ds}/test.txt")
    n_users = max(max(train_full), max(test)) + 1
    n_items = max(max((max(v) for v in train_full.values() if v), default=0),
                  max((max(v) for v in test.values() if v), default=0)) + 1
    if protocol == "debiased":
        train_full, test = make_debiased(train_full, test, n_users, n_items, seed=seed)
    test = {u: v for u, v in test.items() if v}
    ks = [5] if protocol == "uniform" else [20]
    train, _ = split_validation(train_full, 0.1, seed=seed)
    tr_u, tr_i = to_pairs(train)
    item_freq = np.bincount(tr_i, minlength=n_items).astype(np.float64)
    pop_group = popularity_groups(item_freq)
    mask = {u: v for u, v in train_full.items() if v}

    # estadísticas descriptivas (sobre todo el train publicado + test)
    all_u, all_i = to_pairs(train_full)
    te_u, te_i = to_pairs(test)
    freq_all = np.bincount(np.r_[all_i, te_i], minlength=n_items)
    used = freq_all[freq_all > 0]
    top20 = np.sort(used)[::-1][: max(1, int(0.2 * len(used)))].sum() / used.sum()
    stats = {"users": int(len(set(all_u) | set(te_u))), "items": int((freq_all > 0).sum()),
             "train_interactions": int(len(all_u)), "test_interactions": int(len(te_u)),
             "density": float((len(all_u) + len(te_u)) / (len(set(all_u) | set(te_u)) * (freq_all > 0).sum())),
             "gini_items": gini(used), "share_top20pct_items": float(top20),
             "median_interactions_per_user": float(np.median(np.bincount(all_u)[np.bincount(all_u) > 0]))}

    torch.manual_seed(seed)
    out = {"stats": stats, "protocol": protocol, "K": ks[0]}
    out["Random"] = evaluate(random_model(n_users, n_items, seed), mask, test, ks, item_freq, pop_group, torch.device("cpu"))
    out["MostPop"] = evaluate(mostpop_model(n_users, item_freq), mask, test, ks, item_freq, pop_group, torch.device("cpu"))
    return out


def run_causalepp(repo, ds, seed=0):
    """Random y MostPop sobre el split de CausalEPP (test_data.csv), K=20, excluyendo train+val."""
    d = os.path.join(repo, "data", ds)
    tr = pd.read_csv(os.path.join(d, "train_data.csv"), sep="\t")
    va = pd.read_csv(os.path.join(d, "val_data.csv"), sep="\t")
    te = pd.read_csv(os.path.join(d, "test_data.csv"), sep="\t")
    n_users = int(max(tr.user.max(), va.user.max(), te.user.max()) + 1)
    n_items = int(max(tr.item.max(), va.item.max(), te.item.max()) + 1)
    item_freq = np.bincount(tr.item.values, minlength=n_items).astype(np.float64)
    pop_group = popularity_groups(item_freq)
    mask = pd.concat([tr, va]).groupby("user")["item"].apply(list).to_dict()
    test = te.groupby("user")["item"].apply(list).to_dict()
    allf = np.bincount(np.r_[tr.item.values, va.item.values, te.item.values], minlength=n_items)
    used = allf[allf > 0]
    n_inter = len(tr) + len(va) + len(te)
    stats = {"users": n_users, "items": n_items, "interactions": int(n_inter),
             "density": float(n_inter / (n_users * n_items)), "gini_items": gini(used),
             "share_top20pct_items": float(np.sort(used)[::-1][: max(1, int(0.2 * len(used)))].sum() / used.sum())}
    torch.manual_seed(seed)
    out = {"stats": stats, "protocol": "temporal", "K": 20}
    out["Random"] = evaluate(random_model(n_users, n_items, seed), mask, test, [20], item_freq, pop_group, torch.device("cpu"))
    out["MostPop"] = evaluate(mostpop_model(n_users, item_freq), mask, test, [20], item_freq, pop_group, torch.device("cpu"))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", default="../../ReSN/data")
    ap.add_argument("--datasets", nargs="+", default=["coat", "yahooR3", "ml-1m"])
    ap.add_argument("--out", default="results_baselines.json")
    ap.add_argument("--causalepp_repo", default="", help="si se da, usa los splits de CausalEPP de estos datasets")
    a = ap.parse_args()
    res = {}
    if a.causalepp_repo:
        for ds in a.datasets:
            r = res[f"{ds}/temporal"] = run_causalepp(a.causalepp_repo, ds)
            print(ds, {m: round(r[m]["ndcg@20"], 4) for m in ["Random", "MostPop"]}, r["stats"], flush=True)
        json.dump(res, open(a.out, "w"), indent=1)
        return
    for ds in a.datasets:
        protos = ["uniform"] if ds in ("coat", "yahooR3") else ["common", "debiased"]
        for pr in protos:
            res[f"{ds}/{pr}"] = run(a.data_dir, ds, pr)
            r = res[f"{ds}/{pr}"]
            k = r["K"]
            print(ds, pr, {m: round(r[m][f"ndcg@{k}"], 4) for m in ["Random", "MostPop"]}, r["stats"], flush=True)
    json.dump(res, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
