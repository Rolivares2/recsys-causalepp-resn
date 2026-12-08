"""
Junta los resultados de la noche en tablas (CSV + Markdown) listas para el informe.

  python collect_results.py --causalepp_repo ../CausalEPP --resn_dir resn/results --out tablas
"""
import argparse
import glob
import json
import os

import numpy as np
import pandas as pd


def fmt(mean, std, n):
    return f"{mean:.4f}" if n < 2 or np.isnan(std) else f"{mean:.4f} ± {std:.4f}"


def causalepp_table(repo):
    rows = []
    for fn in glob.glob(os.path.join(repo, "results", "*.json")):
        r = json.load(open(fn))
        stem = os.path.basename(fn)[:-5].rsplit("_seed", 1)[0]
        method = stem.split("_", 2)[2]          # incluye variantes: CausalEPP-orig, CausalEPP-pop, TIDE-int
        rows.append({"dataset": r["dataset"], "backbone": r["backbone"], "method": method, "seed": r["seed"],
                     "split": r.get("eval_split"), "recall@20": r["recall"][0], "precision@20": r["precision"][0],
                     "ndcg@20": r["ndcg"][0], "mrr": r["mrr"][0], "best_epoch": r.get("best_epoch"),
                     "pop_share@20": r["pop_share"][0] if "pop_share" in r else np.nan,
                     "novelty@20": r["novelty"][0] if "novelty" in r else np.nan,
                     "coverage@20": r["coverage"][0] if "coverage" in r else np.nan})
    df = pd.DataFrame(rows)
    if df.empty:
        return df, None
    g = df.groupby(["dataset", "backbone", "method"])
    MET = ["recall@20", "precision@20", "ndcg@20", "mrr", "pop_share@20", "novelty@20", "coverage@20"]
    agg = g[MET].agg(["mean", "std", "count"])
    out = []
    for key, row in agg.iterrows():
        d = dict(zip(["dataset", "backbone", "method"], key))
        for m in MET:
            d[m] = fmt(row[(m, "mean")], row[(m, "std")], row[(m, "count")])
        d["seeds"] = int(row[("ndcg@20", "count")])
        out.append(d)
    tab = pd.DataFrame(out)
    # test pareado entre semillas: base vs CausalEPP (indicativo; con 3 semillas tiene poca potencia)
    tests = []
    try:
        from scipy.stats import ttest_rel
        for (ds, bb), sub in df.groupby(["dataset", "backbone"]):
            a = sub[sub.method == "base"].set_index("seed")["ndcg@20"]
            b = sub[sub.method == "CausalEPP"].set_index("seed")["ndcg@20"]
            common = a.index.intersection(b.index)
            if len(common) >= 2:
                t, p = ttest_rel(b[common], a[common])
                tests.append({"dataset": ds, "backbone": bb, "n_seeds": len(common),
                              "delta_ndcg": float((b[common] - a[common]).mean()), "t": t, "p": p})
    except ImportError:
        pass
    return tab, pd.DataFrame(tests)


def resn_table(resn_dir):
    rows = []
    for fn in glob.glob(os.path.join(resn_dir, "*.json")):
        r = json.load(open(fn))
        sel = r["selected_by_val"]["test"]
        k = [m for m in sel if m.startswith("ndcg@")][0].split("@")[1]
        rows.append({"dataset": r["args"]["dataset"], "protocol": r["protocol"], "model": r["model"],
                     "reg": r["args"]["reg"], "seed": r["args"]["seed"], "K": int(k),
                     "ndcg": sel[f"ndcg@{k}"], "recall": sel[f"recall@{k}"], "pop_share": sel[f"pop_share@{k}"],
                     "novelty": sel[f"novelty@{k}"], "coverage": sel[f"coverage@{k}"],
                     "ndcg_best_on_test": r["best_on_test_(protocolo_original)"]["test"][f"ndcg@{k}"],
                     "cos_q1_pop": r["spectral"]["cos_q1_popularity"],
                     "s1_over_s2": r["spectral"]["sigma1_over_sigma2"],
                     "sn2_true": r["spectral"]["spectral_norm2_true"],
                     "sn2_est": r["spectral"]["spectral_norm2_resn_estimate"],
                     "epoch": r["selected_by_val"]["epoch"]})
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    cols = ["ndcg", "recall", "pop_share", "novelty", "coverage", "ndcg_best_on_test", "cos_q1_pop", "s1_over_s2"]
    g = df.groupby(["dataset", "protocol", "model", "reg", "K"])[cols].agg(["mean", "std", "count"])
    out = []
    for key, row in g.iterrows():
        d = dict(zip(["dataset", "protocol", "model", "reg", "K"], key))
        for c in cols:
            d[c] = fmt(row[(c, "mean")], row[(c, "std")], row[(c, "count")])
        d["seeds"] = int(row[("ndcg", "count")])
        out.append(d)
    return pd.DataFrame(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--causalepp_repo", default="../CausalEPP")
    ap.add_argument("--resn_dir", default="resn/results")
    ap.add_argument("--out", default="tablas")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    md = []
    tab, tests = causalepp_table(a.causalepp_repo)
    if not tab.empty:
        tab.to_csv(os.path.join(a.out, "causalepp.csv"), index=False)
        md += ["## CausalEPP y baselines (test, @20)", tab.to_markdown(index=False), ""]
        if tests is not None and not tests.empty:
            tests.to_csv(os.path.join(a.out, "causalepp_ttest.csv"), index=False)
            md += ["### Test t pareado por semilla (CausalEPP vs base, NDCG@20)", tests.to_markdown(index=False), ""]
    rt = resn_table(a.resn_dir)
    if not rt.empty:
        rt.to_csv(os.path.join(a.out, "resn.csv"), index=False)
        md += ["## ReSN vs MF (época elegida en validación)", rt.to_markdown(index=False), ""]
    open(os.path.join(a.out, "tablas.md"), "w").write("\n".join(md))
    print("\n".join(md) if md else "No hay resultados todavía.")


if __name__ == "__main__":
    main()
