"""
Reimplementación en PyTorch de ReSN (Lin et al., WSDM 2025):
"How Do Recommendation Models Amplify Popularity Bias? An Analysis from the Spectral Perspective".

El código oficial (https://github.com/LIN452/ReSN) está en TensorFlow 1.15 y no es ejecutable tal cual
(importa módulos que no están en el repositorio). Esta versión replica el entrenamiento del código oficial:

  * Backbone MF, embeddings de dimensión 256, inicialización Xavier.
  * Pérdida puntual MSE sobre scores sigmoidales: sum (1 - s(pos))^2 + sum s(neg)^2, 4 negativos por positivo.
  * Batches por usuario (2^11 usuarios por batch), Adam.
  * Regularizador espectral en dos variantes:
      - "code":  la del repositorio oficial. S = sigmoid(U_b V^T) para los usuarios del batch,
                 q = stopgrad(colsum(S) / ||colsum(S)||), reg = ||S q||^2.
      - "paper": la Ec. (5) del paper, sobre la matriz pre-activación completa:
                 reg = ||U V^T V U^T e||^2 / ||V U^T e||^2.
  * Protocolos de test: "common" (split original), "debiased" (test con ítems ~uniformes, según
    generate_unbias.ipynb del repo oficial) y "uniform" (Coat / Yahoo!R3, test de exposición aleatoria).

Diferencia deliberada respecto al repo oficial: el repo oficial elige la mejor época mirando el TEST.
Aquí se separa un 10% del train como validación, se elige la época por NDCG en validación y se reporta
el test en esa época. También se guarda el "mejor en test" para poder comparar con el protocolo original.

Uso:
  python resn.py --data_dir ../../ReSN/data --dataset ml-1m --reg 0        # MF
  python resn.py --data_dir ../../ReSN/data --dataset ml-1m --reg 0.01     # MF + ReSN
"""
import argparse
import json
import os
import time

import numpy as np
import torch
import torch.nn as nn


# ----------------------------------------------------------------------------- datos
def load_txt(path):
    data = {}
    with open(path) as f:
        for line in f:
            t = line.split()
            if not t:
                continue
            data[int(t[0])] = [int(x) for x in t[1:]]
    return data


def make_debiased(train, test, num_users, num_items, seed=0):
    """Réplica de src/data/generate_unbias.ipynb: cada ítem aparece ~aver_iter veces en el test."""
    rng = np.random.RandomState(seed)
    train = {u: list(v) for u, v in train.items()}
    target_i = [[] for _ in range(num_items)]
    pos_i = [[] for _ in range(num_items)]
    for u, items in test.items():
        for i in items:
            target_i[i].append(u)
    for u, items in train.items():
        for i in items:
            pos_i[i].append(u)
    used_items = sum(1 for i in range(num_items) if target_i[i] or pos_i[i])
    aver = sum(len(v) for v in test.values()) // max(used_items, 1)
    new_test = {u: [] for u in range(num_users)}
    for i in range(num_items):
        if len(target_i[i]) >= aver:
            keep = set(rng.choice(target_i[i], size=aver, replace=False).tolist())
            for u in target_i[i]:
                if u in keep:
                    new_test[u].append(i)
                else:
                    train.setdefault(u, []).append(i)
        else:
            for u in target_i[i]:
                new_test[u].append(i)
            left = min(aver - len(target_i[i]), len(pos_i[i]))
            if left > 0:
                extra = rng.choice(pos_i[i], size=left, replace=False)
                for u in extra:
                    new_test[u].append(i)
                    train[u].remove(i)
    new_test = {u: v for u, v in new_test.items() if v}
    return train, new_test


def split_validation(train, frac=0.1, seed=0):
    rng = np.random.RandomState(seed)
    tr, va = {}, {}
    for u, items in train.items():
        items = list(items)
        rng.shuffle(items)
        n_val = int(round(len(items) * frac)) if len(items) >= 5 else 0
        va[u] = items[:n_val]
        tr[u] = items[n_val:]
    return tr, {u: v for u, v in va.items() if v}


def to_pairs(d):
    us, its = [], []
    for u, items in d.items():
        us.extend([u] * len(items))
        its.extend(items)
    return np.array(us, dtype=np.int64), np.array(its, dtype=np.int64)


# ----------------------------------------------------------------------------- modelo
class MF(nn.Module):
    def __init__(self, n_users, n_items, dim):
        super().__init__()
        self.U = nn.Parameter(torch.empty(n_users, dim))
        self.V = nn.Parameter(torch.empty(n_items, dim))
        nn.init.xavier_uniform_(self.U)
        nn.init.xavier_uniform_(self.V)


def spectral_reg(model, users_b, variant):
    U, V = model.U, model.V
    if variant == "code":
        S = torch.sigmoid(U[users_b] @ V.T)                 # B x I
        col = S.sum(0)
        q = (col / col.norm()).detach()
        return (S @ q).pow(2).sum()
    elif variant == "paper":
        b = V @ U.sum(0)                                    # V U^T e   (I)
        d = U @ (V.T @ b)                                   # U V^T V U^T e (N)
        return d.pow(2).sum() / b.pow(2).sum()
    raise ValueError(variant)


# ----------------------------------------------------------------------------- evaluación
def popularity_groups(item_freq, n_groups=5):
    """Divide los ítems en n grupos con la misma popularidad agregada (como en el paper)."""
    order = np.argsort(-item_freq)
    cum = np.cumsum(item_freq[order]) / item_freq.sum()
    group = np.zeros(len(item_freq), dtype=np.int64)
    group[order] = np.minimum((cum * n_groups).astype(int), n_groups - 1)
    return group  # 0 = grupo más popular


@torch.no_grad()
def evaluate(model, train_mask_rows, test, ks, item_freq, pop_group, device, chunk=2048):
    users = np.array(sorted(test.keys()))
    kmax = max(ks)
    res = {f"recall@{k}": 0.0 for k in ks}
    res.update({f"ndcg@{k}": 0.0 for k in ks})
    pop_share = {k: 0.0 for k in ks}
    novelty = {k: 0.0 for k in ks}
    rec_items = {k: set() for k in ks}
    n_items = model.V.shape[0]
    p = (item_freq + 1) / (item_freq.sum() + n_items)
    selfinfo = -np.log2(p)
    discounts = 1.0 / np.log2(np.arange(2, kmax + 2))
    for s in range(0, len(users), chunk):
        ub = users[s:s + chunk]
        scores = (model.U[torch.as_tensor(ub, device=device)] @ model.V.T).float()
        for r, u in enumerate(ub):
            seen = train_mask_rows.get(int(u))
            if seen:
                scores[r, torch.as_tensor(seen, device=device)] = -1e9
        top = torch.topk(scores, kmax, dim=1).indices.cpu().numpy()
        for r, u in enumerate(ub):
            gt = set(test[int(u)])
            hits = np.array([1.0 if i in gt else 0.0 for i in top[r]])
            for k in ks:
                h = hits[:k]
                res[f"recall@{k}"] += h.sum() / len(gt)
                idcg = discounts[:min(len(gt), k)].sum()
                res[f"ndcg@{k}"] += (h * discounts[:k]).sum() / idcg
                pop_share[k] += np.mean(pop_group[top[r, :k]] == 0)
                novelty[k] += selfinfo[top[r, :k]].mean()
                rec_items[k].update(top[r, :k].tolist())
    n = len(users)
    out = {m: v / n for m, v in res.items()}
    for k in ks:
        out[f"pop_share@{k}"] = pop_share[k] / n      # fracción de recomendados en el grupo más popular
        out[f"novelty@{k}"] = novelty[k] / n          # self-information media (clase s3_c1)
        out[f"coverage@{k}"] = len(rec_items[k]) / n_items
    return out


@torch.no_grad()
def dump_topk(model, train_mask_rows, test, k, device, path):
    """Guarda el top-k de cada usuario de test, ordenado, con los mismos ítems excluidos que evaluate()."""
    users = np.array(sorted(test.keys()))
    scores = (model.U[torch.as_tensor(users, device=device)] @ model.V.T).float()
    for r, u in enumerate(users):
        seen = train_mask_rows.get(int(u))
        if seen:
            scores[r, torch.as_tensor(seen, device=device)] = -1e9
    top = torch.topk(scores, k, dim=1)
    np.savez(path, users=users, items=top.indices.cpu().numpy(), scores=top.values.cpu().numpy())
    print("[dump-topk] listas top-K guardadas en", path)


@torch.no_grad()
def spectral_analysis(model, item_freq, n_sv=10):
    """Observación 1 / Tabla 1 del paper: alineación entre el vector singular principal
    de la matriz de scores y el vector de popularidad, y la dominancia de sigma_1."""
    U, V = model.U.float().cpu(), model.V.float().cpu()
    Y = torch.sigmoid(U @ V.T)
    _, S, Vh = torch.svd_lowrank(Y, q=n_sv + 5, niter=6)
    q1 = Vh[:, 0].numpy()
    r = item_freq.astype(np.float64)
    cos_pop = abs(float(np.dot(q1, r) / (np.linalg.norm(q1) * np.linalg.norm(r))))
    col = Y.sum(0).numpy()
    cos_colsum = abs(float(np.dot(q1, col) / (np.linalg.norm(q1) * np.linalg.norm(col))))
    S = S.numpy()
    # Tabla 2: norma espectral real de U V^T vs. estimación de ReSN
    X = U @ V.T
    true_sn2 = float(torch.linalg.matrix_norm(X, ord=2) ** 2)
    b = V @ U.sum(0)
    est_sn2 = float((U @ (V.T @ b)).pow(2).sum() / b.pow(2).sum())
    return {"cos_q1_popularity": cos_pop, "cos_q1_colsum": cos_colsum,
            "sigma": S[:n_sv].tolist(), "sigma1_over_sigma2": float(S[0] / S[1]),
            "spectral_norm2_true": true_sn2, "spectral_norm2_resn_estimate": est_sn2}


# ----------------------------------------------------------------------------- main
def pick_device(name):
    if name != "auto":
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", default="../../ReSN/data")
    ap.add_argument("--dataset", default="ml-1m")
    ap.add_argument("--protocol", default="auto", choices=["auto", "common", "debiased", "uniform"],
                    help="auto: uniform para coat/yahooR3, common para el resto")
    ap.add_argument("--reg", type=float, default=0.0, help="peso del regularizador espectral (0 = MF)")
    ap.add_argument("--reg_variant", default="code", choices=["code", "paper"])
    ap.add_argument("--dim", type=int, default=256)
    ap.add_argument("--lr", type=float, default=0.002)
    ap.add_argument("--l2", type=float, default=1e-5)
    ap.add_argument("--epochs", type=int, default=221)
    ap.add_argument("--user_batch", type=int, default=2048)
    ap.add_argument("--neg", type=int, default=4)
    ap.add_argument("--eval_every", type=int, default=5)
    ap.add_argument("--patience", type=int, default=100, help="épocas sin mejora en validación")
    ap.add_argument("--k", type=int, nargs="+", default=None)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--out_dir", default="results")
    ap.add_argument("--tag", default="")
    ap.add_argument("--dump_topk", default="", help="si se indica (.npz), guarda el top-K en test del modelo "
                    "elegido por validación (usuarios, ítems ordenados, puntajes), para ejemplos cualitativos")
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = pick_device(args.device)

    ddir = os.path.join(args.data_dir, args.dataset)
    train_full = load_txt(os.path.join(ddir, "train.txt"))
    test = load_txt(os.path.join(ddir, "test.txt"))
    # val.txt es opcional: si existe (p. ej. el split de CausalEPP exportado con export_split_to_resn.py),
    # se usa para elegir la época en vez de apartar un 10% aleatorio del entrenamiento.
    val_path = os.path.join(ddir, "val.txt")
    val_ext = load_txt(val_path) if os.path.exists(val_path) else None
    _all = [train_full, test] + ([val_ext] if val_ext else [])
    n_users = max(max(d) for d in _all) + 1
    n_items = max(max((max(v) for v in d.values() if v), default=0) for d in _all) + 1

    protocol = args.protocol
    if protocol == "auto":
        protocol = "uniform" if args.dataset in ("coat", "yahooR3") else "common"
    if protocol == "debiased":
        train_full, test = make_debiased(train_full, test, n_users, n_items, seed=args.seed)
    ks = args.k or ([5] if protocol == "uniform" else [20])
    test = {u: v for u, v in test.items() if v}

    if val_ext is not None:
        assert protocol != "debiased", "val.txt externo no es compatible con el protocolo debiased"
        train, val = train_full, {u: v for u, v in val_ext.items() if v}
    else:
        train, val = split_validation(train_full, 0.1, seed=args.seed)
    tr_u, tr_i = to_pairs(train)
    item_freq = np.bincount(tr_i, minlength=n_items).astype(np.float64)
    pop_group = popularity_groups(item_freq)

    print(f"[{args.dataset}/{protocol}] users={n_users} items={n_items} train={len(tr_u)} "
          f"val={sum(map(len, val.values()))} test={sum(map(len, test.values()))} device={device}")

    model = MF(n_users, n_items, args.dim).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)

    # índices por usuario para armar batches por usuario como el repo oficial
    order = np.argsort(tr_u, kind="stable")
    tr_u, tr_i = tr_u[order], tr_i[order]
    starts = np.searchsorted(tr_u, np.arange(n_users))
    ends = np.searchsorted(tr_u, np.arange(n_users), side="right")
    pos_keys = torch.as_tensor(np.unique(tr_u * n_items + tr_i), device=device)
    mask_val = {u: v for u, v in train.items() if v}                 # para evaluar en validación
    mask_test = {u: v for u, v in train_full.items() if v}           # para evaluar en test

    best = {"val_ndcg": -1, "epoch": -1}
    best_on_test = {"test_ndcg": -1, "epoch": -1}
    history = []
    t0 = time.time()
    key = f"ndcg@{ks[0]}"
    for ep in range(args.epochs):
        model.train()
        perm = np.random.permutation(n_users)
        tot = 0.0
        for s in range(0, n_users, args.user_batch):
            ub = perm[s:s + args.user_batch]
            idx = np.concatenate([np.arange(starts[u], ends[u]) for u in ub]) if len(ub) else np.array([], int)
            if len(idx) == 0:
                continue
            pu = torch.as_tensor(tr_u[idx], device=device)
            pi = torch.as_tensor(tr_i[idx], device=device)
            nu = pu.repeat_interleave(args.neg)
            ni = torch.randint(0, n_items, (len(nu),), device=device)
            # como en sample.ipynb: los negativos se muestrean fuera de los positivos del usuario
            for _ in range(3):
                keys = nu * n_items + ni
                pos_idx = torch.searchsorted(pos_keys, keys).clamp(max=len(pos_keys) - 1)
                bad = pos_keys[pos_idx] == keys
                if not bool(bad.any()):
                    break
                ni[bad] = torch.randint(0, n_items, (int(bad.sum()),), device=device)
            pos = torch.sigmoid((model.U[pu] * model.V[pi]).sum(1))
            neg = torch.sigmoid((model.U[nu] * model.V[ni]).sum(1))
            loss = (1 - pos).pow(2).sum() + neg.pow(2).sum()
            loss = loss + args.l2 * 0.5 * (model.U.pow(2).sum() + model.V.pow(2).sum())
            if args.reg > 0:
                ub_t = torch.as_tensor(ub, device=device)
                loss = loss + args.reg * spectral_reg(model, ub_t, args.reg_variant)
            opt.zero_grad()
            loss.backward()
            opt.step()
            tot += float(loss)
        if (ep + 1) % args.eval_every == 0 or ep == args.epochs - 1:
            model.eval()
            rv = evaluate(model, mask_val, val, ks, item_freq, pop_group, device)
            rt = evaluate(model, mask_test, test, ks, item_freq, pop_group, device)
            history.append({"epoch": ep + 1, "loss": tot, "val": rv, "test": rt})
            if rv[key] > best["val_ndcg"]:
                best = {"val_ndcg": rv[key], "epoch": ep + 1, "val": rv, "test": rt}
                torch.save(model.state_dict(), os.path.join("/tmp", f"resn_best_{os.getpid()}.pt"))
            if rt[key] > best_on_test["test_ndcg"]:
                best_on_test = {"test_ndcg": rt[key], "epoch": ep + 1, "test": rt}
            print(f"ep {ep + 1:4d} loss {tot:12.1f} | val {key} {rv[key]:.4f} | test {key} {rt[key]:.4f} "
                  f"pop_share {rt[f'pop_share@{ks[0]}']:.3f} | {time.time() - t0:.0f}s", flush=True)
            if ep + 1 - best["epoch"] > args.patience:
                print("early stop")
                break

    model.load_state_dict(torch.load(os.path.join("/tmp", f"resn_best_{os.getpid()}.pt")))
    spec = spectral_analysis(model, item_freq)
    if args.dump_topk:
        dump_topk(model, mask_test, test, max(ks), device, args.dump_topk)
    name = "MF" if args.reg == 0 else f"ReSN-{args.reg_variant}"
    out = {"model": name, "args": vars(args), "protocol": protocol, "n_users": n_users, "n_items": n_items,
           "selected_by_val": best, "best_on_test_(protocolo_original)": best_on_test,
           "spectral": spec, "history": history, "train_time_s": time.time() - t0}
    os.makedirs(args.out_dir, exist_ok=True)
    fn = f"{args.dataset}_{protocol}_{name}_reg{args.reg}_seed{args.seed}{args.tag}.json"
    with open(os.path.join(args.out_dir, fn), "w") as f:
        json.dump(out, f, indent=1)
    print("== seleccionado por validación (época %d):" % best["epoch"], json.dumps(best["test"], indent=None))
    print("== espectral:", json.dumps({k: v for k, v in spec.items() if k != "sigma"}))
    print("guardado en", os.path.join(args.out_dir, fn))


if __name__ == "__main__":
    main()
