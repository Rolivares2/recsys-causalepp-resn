"""
Prepara un dataset para el repo de CausalEPP (ya parcheado con patch_causalepp.py).

Genera, dentro de <repo>/data/<name>/ :
  ratings.csv, train/val/test_data.csv, *_list.txt, item_interactions.csv, PDA/DICE popularity   (data/data_process.py original)
  train_list_t.txt          (lo lee el módulo C++ en modo test y NO lo genera ningún script del repo original)
  item_frequency*.csv, user_frequency*.csv, all_times.npy   (lógica de Preprocessing.ipynb, con ventana configurable)
y el módulo C++ <repo>/cppcode/pybind_<name>.cpp con el número correcto de usuarios/ítems.

Fuentes soportadas (--source):
  ciao_mat     rating_with_timestamp.mat del dataset Ciao (Tang et al.)  [userid, productid, categoryid, rating, helpfulness, time]
  amazon_json  reviews_Digital_Music_5.json.gz (Amazon 2014, 5-core)
  ratings_csv  CSV user,item,rating,timestamp sin encabezado (lo produce f1/build_f1_dataset.py)

Ejemplos:
  python prepare_dataset.py --repo ../CausalEPP --name Ciao --source ciao_mat --input ~/Downloads/rating_with_timestamp.mat
  python prepare_dataset.py --repo ../CausalEPP --name Amazon-Music --source amazon_json --input ~/Downloads/reviews_Digital_Music_5.json.gz
  python prepare_dataset.py --repo ../CausalEPP --name F1Reddit --source ratings_csv --input ../f1/out/ratings_causalepp.csv \
         --window_days 7 --hp_like Ciao
"""
import argparse
import gzip
import json
import os
import re
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd

EXPECTED = {"Ciao": (5868, 10724), "Amazon-Music": (5541, 3568)}   # (users, items) que usan los autores


def convert(source, inp, out_csv):
    if source == "ciao_mat":
        from scipy.io import loadmat
        m = loadmat(inp)
        arr = None
        for k, v in m.items():
            if not k.startswith("__") and hasattr(v, "shape") and v.ndim == 2 and v.shape[1] >= 6:
                arr = v
                break
        if arr is None:
            raise SystemExit("No encontré la matriz de ratings dentro del .mat")
        df = pd.DataFrame({"user": arr[:, 0].astype(np.int64), "item": arr[:, 1].astype(np.int64),
                           "rating": arr[:, 3].astype(np.int64), "timestamp": arr[:, 5].astype(np.int64)})
    elif source == "amazon_json":
        rows = []
        op = gzip.open if str(inp).endswith(".gz") else open
        with op(inp, "rt") as f:
            for line in f:
                try:
                    r = json.loads(line)
                except json.JSONDecodeError:
                    import ast
                    r = ast.literal_eval(line)
                rows.append((r["reviewerID"], r["asin"], int(r["overall"]), int(r["unixReviewTime"])))
        df = pd.DataFrame(rows, columns=["user", "item", "rating", "timestamp"])
    elif source == "ratings_csv":
        df = pd.read_csv(inp, header=None, names=["user", "item", "rating", "timestamp"])
    else:
        raise SystemExit(source)
    df = df.drop_duplicates(["user", "item"], keep="first")
    df.to_csv(out_csv, header=False, index=False)
    print(f"[prep] ratings.csv: {len(df)} interacciones, {df.user.nunique()} usuarios, {df.item.nunique()} ítems")


def write_list(df, path):
    """Formato train_list.txt: user \\t n \\t i1 \\t i2 ... (sin salto de línea final, como el original)."""
    df = df.sort_values(["user"]).reset_index(drop=True)
    lines = []
    for u, g in df.groupby("user", sort=True):
        items = g["item"].tolist()
        lines.append("\t".join([str(u), str(len(items))] + [str(i) for i in items]))
    Path(path).write_text("\n".join(lines))


def popularity_files(ddir, window_s, n_points=101, quantile=0.8):
    """Lógica de Preprocessing.ipynb del repo oficial; la ventana era fija en medio año."""
    train = pd.read_csv(ddir / "train_data.csv", sep="\t")
    val = pd.read_csv(ddir / "val_data.csv", sep="\t")
    test = pd.read_csv(ddir / "test_data.csv", sep="\t")
    item_num = int(max(train.item.max(), val.item.max(), test.item.max()) + 1)
    user_frequency = train["user"].value_counts()
    item_frequency = train["item"].value_counts()

    tmin, tmax = train.timestamp.min(), train.timestamp.max()
    ts_step = (tmax - tmin - window_s) // (n_points - 1)
    if ts_step <= 0:
        raise SystemExit("La ventana es más larga que el periodo de entrenamiento: baja --window_days")
    all_times = tmin + window_s + np.arange(0, n_points) * ts_step

    item_f, user_f, user_f_hp = {}, {}, {}
    for t in range(len(all_times)):
        if t == len(all_times) - 1:
            cur, nxt = all_times[t] - window_s, tmax
        elif t == 0:
            cur, nxt = tmin, all_times[t]
        else:
            cur, nxt = all_times[t] - window_s, all_times[t]
        d = train[(train.timestamp >= cur) & (train.timestamp <= nxt)]
        ifq = d["item"].value_counts()
        item_f[t] = ifq
        user_f[t] = d["user"].value_counts()
        thr = ifq.quantile(quantile) if len(ifq) else 0
        hp_items = ifq[ifq > thr].index
        user_f_hp[t] = d[d["item"].isin(hp_items)]["user"].value_counts()

    # OJO: models.py indexa estas tablas con .iloc[id]. El notebook original solo incluye ítems/usuarios
    # presentes en train, así que si falta alguno las filas quedan desalineadas (o IndexError).
    # Aquí se reindexa a TODOS los ids 0..n-1.
    user_num = int(max(train.user.max(), val.user.max(), test.user.max()) + 1)
    item_f = pd.DataFrame(item_f).reindex(np.arange(item_num))
    user_f = pd.DataFrame(user_f).reindex(np.arange(user_num))
    user_f_hp = pd.DataFrame(user_f_hp).reindex(np.arange(user_num))
    n_missing_items = int((item_frequency.reindex(np.arange(item_num)).isna()).sum())
    if n_missing_items:
        print(f"[prep] aviso: {n_missing_items} ítems no aparecen en train (con el notebook original quedarían desalineados)")
    for df, name in [(item_f, "item"), (user_f, "user"), (user_f_hp, "user")]:
        df.index.name = name
    item_f.to_csv(ddir / "item_frequency_all_times.csv")
    user_f.to_csv(ddir / "user_frequency_all_times.csv")
    user_f_hp.to_csv(ddir / "user_frequency_high_popularity_all_times.csv")
    np.save(ddir / "all_times.npy", all_times)

    # item_frequency.csv: una columna 'count' indexada implícitamente por id de ítem
    cnt = item_frequency.reindex(np.arange(item_num)).fillna(0).astype(int)
    pd.DataFrame({"count": cnt.values}).to_csv(ddir / "item_frequency.csv", index=False)
    return item_num


def make_cpp(repo, name, n_users, n_items):
    cpp_dir = repo / "cppcode"
    slug = name.lower().replace("-", "_")
    tpl = (cpp_dir / "pybind_ciao.cpp").read_text()
    tpl = re.sub(r"#define item_num \d+", f"#define item_num {n_items}", tpl)
    tpl = re.sub(r"#define user_num \d+", f"#define user_num {n_users}", tpl)
    tpl = tpl.replace("./data/Ciao/", f"./data/{name}/")
    tpl = tpl.replace("PYBIND11_MODULE(pybind_ciao", f"PYBIND11_MODULE(pybind_{slug}")
    # búferes de lectura más grandes y estáticos: un hilo de Reddit puede tener >10k usuarios distintos
    tpl = tpl.replace("char buffer[8192*16] = { 0 };", "static char buffer[1 << 24];")
    tpl = tpl.replace("char buffer[8192 * 128] = { 0 };", "static char buffer[1 << 24];")
    out = cpp_dir / f"pybind_{slug}.cpp"
    if out.exists() and not (cpp_dir / f"pybind_{slug}.cpp.orig").exists():
        shutil.copy(out, cpp_dir / f"pybind_{slug}.cpp.orig")
    out.write_text(tpl)
    # borrar binarios viejos para forzar recompilación
    for so in cpp_dir.glob(f"pybind_{slug}*.so"):
        so.unlink()
    for so in cpp_dir.glob(f".rendered.pybind_{slug}*"):
        so.unlink()
    print(f"[prep] {out.name}: user_num={n_users} item_num={n_items}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", default="../CausalEPP")
    ap.add_argument("--name", required=True)
    ap.add_argument("--source", required=True, choices=["ciao_mat", "amazon_json", "ratings_csv"])
    ap.add_argument("--input", required=True)
    ap.add_argument("--window_days", type=float, default=365 // 2, help="ventana de popularidad local (182 días en el paper)")
    ap.add_argument("--hp_like", default="", help="para datasets nuevos: usar hiperparámetros de este dataset")
    ap.add_argument("--split", default="temporal", choices=["temporal", "random"],
                    help="temporal = protocolo del paper; random = 80/20 aleatorio (recomendado para datasets con ítems nuevos en test)")
    ap.add_argument("--seed", type=int, default=2020, help="semilla para el split val/test (el original no fija semilla)")
    args = ap.parse_args()

    repo = Path(args.repo).resolve()
    ddir = repo / "data" / args.name
    ddir.mkdir(parents=True, exist_ok=True)
    convert(args.source, os.path.expanduser(args.input), ddir / "ratings.csv")

    # data_process.py usa rutas relativas y 'from config import opt'
    os.chdir(repo)
    sys.path.insert(0, str(repo))
    os.environ["CEPP_DATASET"] = args.name
    if args.hp_like:
        os.environ["CEPP_HP_LIKE"] = args.hp_like
    np.random.seed(args.seed)
    if args.split == "temporal":
        from data.data_process import process          # split original: último 10% del tiempo -> val/test
    else:
        # split aleatorio 80/20 de interacciones (los timestamps se mantienen para la popularidad local).
        # Necesario en F1Reddit: con el split temporal casi todos los hilos de test son nuevos (cold-start).
        src = (repo / "data" / "data_process.py").read_text()
        old_split = ("    train_data = all_data[all_data['timestamp'] < train_time_max]\n"
                     "    rest_data = all_data[all_data['timestamp'] >= train_time_max].reset_index(drop=True)\n")
        assert old_split in src, "no encontré el split temporal en data_process.py"
        src = src.replace(old_split,
                          "    _m = np.random.RandomState(%d).rand(len(all_data)) < 0.8\n"
                          "    train_data = all_data[_m]\n"
                          "    rest_data = all_data[~_m].reset_index(drop=True)\n" % args.seed)
        src = src.replace("sys.path.append('../')", "sys.path.append('../')\nsys.path.insert(0, '.')")
        ns = {"__name__": "data_process_random"}
        exec(compile(src, "data_process_random", "exec"), ns)
        process = ns["process"]
    process(args.name)

    train = pd.read_csv(ddir / "train_data.csv", sep="\t")
    val = pd.read_csv(ddir / "val_data.csv", sep="\t")
    test = pd.read_csv(ddir / "test_data.csv", sep="\t")
    # train_list_t.txt: interacciones conocidas en modo test (train + val) para el muestreo de negativos
    write_list(pd.concat([train, val])[["user", "item"]], ddir / "train_list_t.txt")

    item_num = popularity_files(ddir, int(args.window_days * 86400))
    user_num = int(max(train.user.max(), val.user.max(), test.user.max()) + 1)
    item_num = max(item_num, int(max(train.item.max(), val.item.max(), test.item.max()) + 1))
    make_cpp(repo, args.name, user_num, item_num)

    if args.name in EXPECTED:
        eu, ei = EXPECTED[args.name]
        ok = (eu, ei) == (user_num, item_num)
        print(f"[prep] chequeo vs. autores: usuarios {user_num} (esperado {eu}), ítems {item_num} (esperado {ei}) -> "
              + ("OK, los datos coinciden" if ok else "DISTINTO: los datos crudos no son la misma versión que usaron los autores"))
    stats = {"split": args.split, "users": user_num, "items": item_num, "train": len(train), "val": len(val), "test": len(test),
             "window_days": args.window_days}
    (ddir / "stats.json").write_text(json.dumps(stats, indent=1))
    print("[prep] listo:", stats)


if __name__ == "__main__":
    main()
