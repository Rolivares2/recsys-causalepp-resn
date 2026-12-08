"""
Exporta el split de CausalEPP (train_list / val_list / test_list) al formato de ReSN
(una línea por usuario: "u i1 i2 ..."), para que ambos métodos usen EXACTAMENTE el mismo
train / val / test. Escribe train.txt, val.txt y test.txt en --out.

  python export_split_to_resn.py --repo ../../CausalEPP --name MovieLens-1M \
         --out ../../ReSN/data/MovieLens-1M_cepp
  # luego:
  python ../resn/resn.py --data_dir ../../ReSN/data --dataset MovieLens-1M_cepp --protocol common ...

Formato de CausalEPP: train_list.txt = "uid<TAB>n<TAB>i1<TAB>i2..." (se ignora la 2.ª columna),
val_list.txt y test_list.txt = "uid<TAB>i1<TAB>i2...".
"""
import argparse
import os


def read(path, skip):
    out = {}
    with open(path) as f:
        for line in f:
            t = line.strip().split("\t")
            if len(t) <= skip:
                continue
            out[int(t[0])] = [int(x) for x in t[skip:]]
    return out


def write(path, d):
    with open(path, "w") as f:
        for u in sorted(d):
            if d[u]:
                f.write(str(u) + " " + " ".join(map(str, d[u])) + "\n")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", default="../../CausalEPP")
    ap.add_argument("--name", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    src = os.path.join(a.repo, "data", a.name)
    os.makedirs(a.out, exist_ok=True)
    sets = {"train": read(os.path.join(src, "train_list.txt"), 2),
            "val": read(os.path.join(src, "val_list.txt"), 1),
            "test": read(os.path.join(src, "test_list.txt"), 1)}
    for k, d in sets.items():
        write(os.path.join(a.out, k + ".txt"), d)
        print(f"[export] {k}: {len(d)} usuarios, {sum(map(len, d.values()))} interacciones")
    print("[export] listo ->", a.out)
