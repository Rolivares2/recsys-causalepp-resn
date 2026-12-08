#!/usr/bin/env python3
"""Convierte MovieLens-1M (ratings.dat, separador '::') al CSV que espera prepare_dataset.py
(--source ratings_csv): user,item,rating,timestamp SIN encabezado.

Los ids de usuario y de ítem se remapean a 0..N-1 (contiguos) en orden de aparición ordenada,
para que el número de usuarios/ítems del módulo C++ sea exacto.

Uso:
  python convert_movielens.py --input ~/Descargas/ml-1m/ratings.dat --out ../data_movielens/ratings.csv
  # luego:
  python prepare_dataset.py --repo ../../CausalEPP --name MovieLens-1M --source ratings_csv \
         --input ../data_movielens/ratings.csv --window_days 182 --hp_like Ciao

Descarga: https://files.grouplens.org/datasets/movielens/ml-1m.zip  (descomprime; usa ml-1m/ratings.dat)
"""
import argparse
import os

import pandas as pd


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True, help="ratings.dat de ML-1M (o la carpeta ml-1m/)")
    ap.add_argument("--out", required=True, help="CSV de salida, sin encabezado")
    a = ap.parse_args()

    path = os.path.join(a.input, "ratings.dat") if os.path.isdir(a.input) else a.input
    df = pd.read_csv(path, sep="::", engine="python", header=None,
                     names=["user", "item", "rating", "timestamp"])
    n0 = len(df)
    df = df.drop_duplicates(["user", "item"], keep="first")
    df["user"] = pd.factorize(df["user"], sort=True)[0]
    df["item"] = pd.factorize(df["item"], sort=True)[0]
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    df[["user", "item", "rating", "timestamp"]].to_csv(a.out, header=False, index=False)
    print(f"[ml1m] leídas {n0:,} calificaciones; guardadas {len(df):,}")
    print(f"[ml1m] usuarios {df.user.nunique():,} | ítems {df.item.nunique():,} "
          f"(MovieLens-1M estándar: 6.040 y 3.706) | rango de tiempo: "
          f"{pd.to_datetime(df.timestamp.min(), unit='s'):%Y-%m-%d} a {pd.to_datetime(df.timestamp.max(), unit='s'):%Y-%m-%d}")


if __name__ == "__main__":
    main()
