#!/usr/bin/env python3
"""
Genera TODAS las figuras, tablas y cifras del póster a partir de los resultados de los experimentos.

Entradas (por defecto en ../resultados y ../datos):
  resultados/final_1dic/results_cepp/*.json  CausalEPP, TIDE, baselines, alpha, Inv, MF, Ciao y Amazon (test, 1 dic.)
  resultados/final_1dic/logs_runs_cepp/, cola_*.log   logs finales (épocas y tiempos del setup)
  resultados/results_resn/*.json          MF y ReSN en ML-1M Common, Debiased y split de CausalEPP (Colab)
  resultados/results_baselines_cepp.json  Random y MostPop en el split temporal (evaluador de ReSN)
  datos/resn_coat_yahoo.csv               ReSN en Coat y Yahoo!R3 (informe intermedio)
  datos/resn_mostpop_ml1m.csv             MostPop con el evaluador de ReSN en ML-1M
  datos/estadisticas_splits.csv           tamaño de cada split
  datos/resultados_paper.csv              NDCG reportado por los autores (Tabla 1 de CausalEPP, Tabla 3 de ReSN)
  datos/inv_paper.csv                     mejora de CausalEPP-Inv reportada por los autores (Tabla 1)
  resultados/logs/logs_runs_cepp/*.log     logs de cada corrida de CausalEPP (hiperparámetros, épocas)
  resultados/logs/cola_*.log               colas de Colab (duración de cada corrida de CausalEPP)

Salidas:
  figs/*.pdf      figuras vectoriales que el póster incluye con \\includegraphics
  tablas/*.tex    cuerpos de tabla (tabular) que el póster incluye con \\input
  tablas/cifras.tex  macros \\newcommand con cada número citado en el texto del póster

Uso:
  python scripts/generar_figuras_y_tablas.py
  python scripts/generar_figuras_y_tablas.py --resultados /ruta/a/iic3633 --cepp_orig_dir ~/CausalEPP/results
"""
import argparse
import csv
import glob
import json
import os
import re
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import FuncFormatter
from scipy import stats

# --------------------------------------------------------------------------------------
# Rutas
# --------------------------------------------------------------------------------------
RAIZ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--resultados", default=os.path.join(RAIZ, "resultados"),
                help="carpeta con results_cepp/, results_resn/ y results_baselines_cepp.json")
ap.add_argument("--datos", default=os.path.join(RAIZ, "datos"), help="carpeta con los CSV transcritos")
ap.add_argument("--cepp_orig_dir", default="",
                help="(opcional) JSON de CausalEPP en Ciao/Amazon-Music; si se da, reemplaza al CSV")
ap.add_argument("--salida", default=RAIZ, help="se escriben <salida>/figs y <salida>/tablas")
args = ap.parse_args()
FIGS = os.path.join(args.salida, "figs")
TABS = os.path.join(args.salida, "tablas")
os.makedirs(FIGS, exist_ok=True)
os.makedirs(TABS, exist_ok=True)

# --------------------------------------------------------------------------------------
# Estilo de las figuras (paleta validada para daltonismo; texto grande para impresión A0)
# --------------------------------------------------------------------------------------
AZUL, NARANJA, AQUA, GRIS = "#2a78d6", "#eb6834", "#1baf7a", "#8a8984"
TINTA, TINTA2 = "#0b0b0b", "#52514e"
plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 17,
    "axes.edgecolor": "#b9b8b2", "axes.labelcolor": TINTA2, "axes.titlesize": 19, "axes.titlecolor": TINTA,
    "xtick.color": TINTA2, "ytick.color": TINTA2,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": "#e6e5e0", "grid.linewidth": 0.8, "axes.axisbelow": True,
    "legend.frameon": False, "savefig.bbox": "tight",
})
COMA = FuncFormatter(lambda v, _: f"{v:g}".replace(".", ","))


def con_coma(*ejes):
    """Usa coma decimal en el eje y (y en x si es numérico) de cada eje."""
    for ax in ejes:
        ax.yaxis.set_major_formatter(COMA)


# --------------------------------------------------------------------------------------
# Utilidades
# --------------------------------------------------------------------------------------
def leer_csv(ruta):
    """Lee un CSV ignorando las líneas de comentario que empiezan con '#'."""
    with open(ruta, encoding="utf-8") as f:
        return list(csv.DictReader(l for l in f if not l.startswith("#")))


def fmt(x, d=3):
    """Número con coma decimal (estilo español) y d decimales."""
    return f"{x:.{d}f}".replace(".", ",")


def pct(x, d=1, signo=True):
    """Variación relativa en porcentaje, con signo y coma decimal."""
    s = f"{x:+.{d}f}" if signo else f"{x:.{d}f}"
    return s.replace(".", ",").replace("-", "−") + r"\,\%"


def media_de(valores):
    v = np.asarray(valores, dtype=float)
    return v.mean(), (v.std(ddof=1) if len(v) > 1 else 0.0), len(v)


def celda(valores, d=3, negrita=False, con_de=True):
    """Celda de tabla: media (y ± d.e. si hay más de una semilla y con_de=True)."""
    m, s, n = media_de(valores)
    txt = fmt(m, d) + (r"\,{\scriptsize$\pm$" + fmt(s, d) + "}" if (n > 1 and con_de) else "")
    return r"\textbf{" + txt + "}" if negrita else txt


def escribir(nombre, texto):
    with open(os.path.join(TABS, nombre), "w", encoding="utf-8") as f:
        f.write("% Archivo generado por scripts/generar_figuras_y_tablas.py: no editar a mano.\n" + texto)


CIFRAS = {}  # nombre de macro -> texto (se escribe al final en tablas/cifras.tex)


def cifra(nombre, valor):
    """Registra una macro de LaTeX. La coma decimal se escribe {,} para que funcione también en modo
    matemático (en texto normal se ve igual)."""
    assert re.fullmatch(r"[A-Za-z]+", nombre), nombre
    CIFRAS[nombre] = re.sub(r"(?<![\\{]),(?!})", "{,}", valor)


# ======================================================================================
# 1) CausalEPP y baselines en MovieLens-1M (split temporal, LightGCN)
# ======================================================================================
cepp = defaultdict(lambda: defaultdict(dict))  # metodo -> semilla -> métricas
# Resultados finales (1 de diciembre): todas las corridas en test. CausalEPP semillas 20 y 21 se repitieron con
# checkpoint único por proceso (las primeras compartieron archivo .pth y quedan en results_cepp_descartados/,
# que ya no se usa). Las pruebas son de Welch (no pareadas) entre métodos.
FINAL = os.path.join(args.resultados, "final_1dic", "results_cepp")
todos = [json.load(open(fn)) for fn in glob.glob(os.path.join(FINAL, "*.json"))]
for r in todos:
    m = r["method"]
    if r["dataset"] != "MovieLens-1M" or r["backbone"] != "LightGCN" or m == "TIDE-int":
        continue  # TIDE-int: variante interna de TIDE (sin popularidad en inferencia)
    cepp[m][r["seed"]] = {k: float(r[k][0]) for k in ("recall", "ndcg", "pop_share", "novelty", "coverage")}


def serie(metodo, metrica):
    return [cepp[metodo][s][metrica] for s in sorted(cepp[metodo])]


bl = json.load(open(os.path.join(args.resultados, "results_baselines_cepp.json")))["MovieLens-1M/temporal"]

ORDEN = ["base", "CausalEPP", "TIDE", "PDA", "PD", "IPS", "DICE"]
NOMBRE = {"base": "LightGCN", "CausalEPP": r"\textbf{CausalEPP}"}
METRICAS = [("recall", "max"), ("ndcg", "max"), ("pop_share", "min"), ("novelty", "max"), ("coverage", "max")]
mejor = {m: (max if c == "max" else min)(ORDEN, key=lambda x: np.mean(serie(x, m))) for m, c in METRICAS}

filas = []
for met in ORDEN:
    celdas = [celda(serie(met, m), 2 if m == "novelty" else 3, negrita=(mejor[m] == met)) for m, _ in METRICAS]
    filas.append(" & ".join([NOMBRE.get(met, met)] + celdas + [str(len(cepp[met]))]) + r" \\")
filas.append(r"\midrule")
for nombre in ("MostPop", "Random"):
    b = bl[nombre]
    filas.append(" & ".join([nombre, fmt(b["recall@20"]), r"$\dagger$", fmt(b["pop_share@20"]),
                             fmt(b["novelty@20"], 2), fmt(b["coverage@20"]), "--"]) + r" \\")
escribir("tab_cepp_ml1m.tex",
         r"\begin{tabular}{lcccccc}" "\n\\toprule\n"
         r"Método & Recall & NDCG & Cuota pop.\,$\downarrow$ & Novedad & Cobertura & Sem.\\" "\n\\midrule\n"
         + "\n".join(filas) + "\n\\bottomrule\n\\end{tabular}\n")

# Test t de Welch (no pareado): CausalEPP vs LightGCN y vs TIDE
def welch(m1, m2, metrica):
    a, b = np.array(serie(m1, metrica)), np.array(serie(m2, metrica))
    t, p = stats.ttest_ind(a, b, equal_var=False)
    return a.mean() - b.mean(), t, p, a.mean() / b.mean() - 1


ttest = {m: welch("CausalEPP", "base", m) for m in ("recall", "ndcg", "pop_share", "novelty", "coverage")}
ttide = {m: welch("CausalEPP", "TIDE", m) for m in ("recall", "ndcg", "pop_share")}
cifra("nSemillasCEPP", str(len(cepp["CausalEPP"])))
cifra("nSemillasTIDE", str(len(cepp["TIDE"])))
cifra("pNdcgTIDE", fmt(ttide["ndcg"][2], 2))
cifra("pRecallTIDE", fmt(ttide["recall"][2], 2))
cifra("pPopTIDE", fmt(ttide["pop_share"][2], 2))
cifra("relNdcgTIDE", pct(100 * ttide["ndcg"][3], 1))
cifra("relPopVsTIDE", pct(100 * ttide["pop_share"][3], 0))
cifra("deltaNdcgCEPP", fmt(ttest["ndcg"][0], 4).replace("-", "−"))
cifra("pNdcgCEPP", fmt(ttest["ndcg"][2], 2))
cifra("tNdcgCEPP", fmt(ttest["ndcg"][1], 2).replace("-", "−"))
cifra("pPopCEPP", ("<\\,0{,}001" if ttest["pop_share"][2] < 0.001 else fmt(ttest["pop_share"][2], 3)))
cifra("relPopCEPP", pct(100 * ttest["pop_share"][3], 0))
cifra("relRecallCEPP", pct(100 * ttest["recall"][3], 0))
cifra("relCovCEPP", pct(100 * ttest["coverage"][3], 0))
cifra("popBase", fmt(np.mean(serie("base", "pop_share")), 2))
cifra("popCEPP", fmt(np.mean(serie("CausalEPP", "pop_share")), 2))
cifra("novBase", fmt(np.mean(serie("base", "novelty")), 2))
cifra("novCEPP", fmt(np.mean(serie("CausalEPP", "novelty")), 2))
cifra("ndcgCEPP", fmt(np.mean(serie("CausalEPP", "ndcg")), 3))
cifra("ndcgBase", fmt(np.mean(serie("base", "ndcg")), 3))
cifra("ndcgTIDE", fmt(np.mean(serie("TIDE", "ndcg")), 3))
cifra("recallTIDE", fmt(np.mean(serie("TIDE", "recall")), 3))
cifra("recallCEPP", fmt(np.mean(serie("CausalEPP", "recall")), 3))
cifra("popTIDE", fmt(np.mean(serie("TIDE", "pop_share")), 2))

# Figura: precisión (Recall) vs. sesgo (cuota popular)
fig, ax = plt.subplots(figsize=(8, 6))
desplaz = {"base": (-0.02, 0.0, "right"), "PD": (0.012, -0.0035, "left"), "PDA": (0.012, 0.0028, "left"),
           "TIDE": (0.012, 0.0018, "left"), "CausalEPP": (0.012, -0.0032, "left")}
for met in ORDEN:
    px, pe, _ = media_de(serie(met, "pop_share"))
    ry, re_, _ = media_de(serie(met, "recall"))
    es_cepp = met == "CausalEPP"
    ax.errorbar(px, ry, xerr=pe or None, yerr=re_ or None, fmt="o", ms=14 if es_cepp else 11,
                color=AZUL if es_cepp else GRIS, mec="white", mew=2, capsize=4, zorder=3)
    dx, dy, ha = desplaz.get(met, (0.012, 0.0, "left"))
    ax.text(px + dx, ry + dy, "LightGCN" if met == "base" else met, ha=ha, va="center", fontsize=17,
            color=TINTA, fontweight="bold" if es_cepp else "normal")
mp = bl["MostPop"]
ax.plot(mp["pop_share@20"], mp["recall@20"], "D", ms=11, mfc="white", mec=TINTA2, mew=2.2, zorder=3)
ax.text(mp["pop_share@20"] - 0.015, mp["recall@20"], "MostPop", ha="right", va="center", fontsize=17, color=TINTA2)
ax.set_xlabel("cuota de ítems populares @20  (← menos sesgo)")
ax.set_ylabel("Recall@20")
ax.set_xlim(0.28, 0.98)
con_coma(ax)
ax.xaxis.set_major_formatter(COMA)
fig.savefig(os.path.join(FIGS, "fig_cepp_ml1m_tradeoff.pdf"))
plt.close(fig)

# ======================================================================================
# 1b) Análisis de sensibilidad (alpha), CausalEPP-Inv y backbone MF (todo en TEST)
# ======================================================================================
def met(ds, bb, metodo, metrica="ndcg"):
    """Métrica por semilla (ordenada por semilla) de un dataset/backbone/método."""
    rr = sorted((r for r in todos if r["dataset"] == ds and r["backbone"] == bb and r["method"] == metodo),
                key=lambda r: r["seed"])
    return np.array([float(r[metrica][0]) for r in rr]), [r["seed"] for r in rr]


def rel(a, b):  # cambio relativo de las medias, en %
    return 100 * (np.mean(a) / np.mean(b) - 1)


# --- Sensibilidad de alpha (semilla 20; alpha=0,5 es el valor del paper = CausalEPP)
ALFAS = [("0", "CausalEPP-alpha0"), ("0,1", "CausalEPP-alpha0.1"), ("0,5", "CausalEPP"),
         ("2", "CausalEPP-alpha2"), ("5", "CausalEPP-alpha5")]
def alfa(metodo, metrica):
    v, s = met("MovieLens-1M", "LightGCN", metodo, metrica)
    return float(v[s.index(20)])
cambio_alfa = {m: [100 * (alfa(k, m) / alfa("CausalEPP", m) - 1) for _, k in ALFAS]
               for m in ("ndcg", "recall", "pop_share")}
cifra("relAlphaCero", pct(cambio_alfa["ndcg"][0], 1))
cifra("popAlphaCero", fmt(alfa("CausalEPP-alpha0", "pop_share"), 2))
cifra("popAlphaPaper", fmt(alfa("CausalEPP", "pop_share"), 2))
cifra("relRecallAlphaDos", pct(cambio_alfa["recall"][3], 0))
cifra("relAlphaCinco", pct(cambio_alfa["ndcg"][4], 0))

# --- CausalEPP-Inv vs CausalEPP: mismas semillas, test t pareado
for ds, sig in (("MovieLens-1M", "ML"), ("Amazon-Music", "Amz"), ("Ciao", "Ciao")):
    a_, sa = met(ds, "LightGCN", "CausalEPP-inv"); b_, sb = met(ds, "LightGCN", "CausalEPP")
    assert sa == sb
    cifra(f"relInv{sig}", pct(rel(a_, b_), 1))
    if np.any(a_ != b_):
        cifra(f"pInv{sig}", fmt(stats.ttest_rel(a_, b_)[1], 2))
inv_paper = [100 * (float(f["ndcg_inv"]) / float(f["ndcg_causalepp"]) - 1)
             for f in leer_csv(os.path.join(args.datos, "inv_paper.csv"))]
cifra("relInvPaperMin", pct(min(inv_paper), 1))
cifra("relInvPaperMax", pct(max(inv_paper), 1))

# --- Backbone: cambio de TIDE y CausalEPP respecto de su propio backbone (LightGCN o MF), 3 semillas
bbrel = {}
for bb in ("LightGCN", "MF"):
    for m in ("TIDE", "CausalEPP"):
        for k in ("ndcg", "pop_share", "coverage"):
            v, _ = met("MovieLens-1M", bb, m, k); b0, _ = met("MovieLens-1M", bb, "base", k)
            bbrel[(bb, m, k)] = (rel(v, b0), 100 * np.std(v, ddof=1) / np.mean(b0),
                                 stats.ttest_ind(v, b0, equal_var=False)[1])
cifra("relNdcgMF", pct(bbrel[("MF", "CausalEPP", "ndcg")][0], 1))
cifra("pNdcgMF", fmt(bbrel[("MF", "CausalEPP", "ndcg")][2], 3))
cifra("relPopMF", pct(bbrel[("MF", "CausalEPP", "pop_share")][0], 0))
cifra("pPopMF", fmt(bbrel[("MF", "CausalEPP", "pop_share")][2], 3))
cifra("relCovMF", pct(bbrel[("MF", "CausalEPP", "coverage")][0], 0))
a_, _ = met("MovieLens-1M", "MF", "CausalEPP"); b_, _ = met("MovieLens-1M", "MF", "TIDE")
cifra("relNdcgMFTIDE", pct(rel(a_, b_), 1))
cifra("pNdcgMFTIDE", fmt(stats.ttest_ind(a_, b_, equal_var=False)[1], 2))

fig, axes = plt.subplots(2, 1, figsize=(8, 8.2))
ax = axes[0]
x = np.arange(len(ALFAS))
for k, etiqueta, color, mk in [("ndcg", "NDCG", AZUL, "o"), ("recall", "Recall", AQUA, "s"),
                               ("pop_share", "Cuota popular", NARANJA, "D")]:
    ax.plot(x, cambio_alfa[k], color=color, lw=2.6, marker=mk, ms=10, mec="white", mew=1.5, label=etiqueta)
ax.axhline(0, color=TINTA2, lw=1.2, ls="--")
ax.set_xticks(x); ax.set_xticklabels([a for a, _ in ALFAS])
ax.set_xlabel("α (0,5 = valor del paper)")
ax.set_ylabel("cambio vs. α = 0,5 (%)")
ax.set_title("Sensibilidad a α (semilla 20)", loc="left")
ax.legend(fontsize=15, loc="lower left")
ax = axes[1]
grupos = [("NDCG", "LightGCN", "ndcg"), ("NDCG", "MF", "ndcg"),
          ("Cuota pop.", "LightGCN", "pop_share"), ("Cuota pop.", "MF", "pop_share")]
x = np.arange(len(grupos))
for dx, m, color in ((-0.2, "TIDE", GRIS), (0.2, "CausalEPP", AZUL)):
    val = [bbrel[(bb, m, k)][0] for _, bb, k in grupos]
    err = [bbrel[(bb, m, k)][1] for _, bb, k in grupos]
    ax.bar(x + dx, val, 0.38, yerr=err, color=color, label=m, error_kw={"lw": 1.6, "capsize": 4})
ax.axhline(0, color=TINTA2, lw=1.2)
ax.set_xticks(x); ax.set_xticklabels([f"{g}\n{bb}" for g, bb, _ in grupos], fontsize=15)
ax.set_ylabel("cambio vs. su backbone (%)")
ax.set_title("Backbone: LightGCN vs. MF (3 semillas)", loc="left")
ax.legend(fontsize=15, loc="upper left")
ax.grid(axis="x", visible=False)
con_coma(*axes)
fig.tight_layout()
fig.savefig(os.path.join(FIGS, "fig_cepp_alpha_backbone.pdf"))
plt.close(fig)

# ======================================================================================
# 2) CausalEPP en sus datasets originales (Ciao y Amazon-Music)
# ======================================================================================
orig = defaultdict(lambda: defaultdict(list))  # (dataset, metodo) -> métrica -> [valores por semilla]
for r in todos:  # 3 semillas por método (CausalEPP-pop: carga la popularidad temporal, que el código no carga en Ciao)
    if r["dataset"] in ("Ciao", "Amazon-Music") and r["backbone"] == "LightGCN":
        for k in ("ndcg", "recall", "pop_share"):
            orig[(r["dataset"], r["method"])][k].append(float(r[k][0]))

METS_ORIG = ["base", "PDA", "TIDE", "CausalEPP", "CausalEPP-pop"]
COLOR_ORIG = {"CausalEPP": AZUL, "CausalEPP-pop": AQUA}
fig, axes = plt.subplots(1, 2, figsize=(11, 4.4), gridspec_kw={"width_ratios": [5, 4]})
for ax, ds in zip(axes, ["Ciao", "Amazon-Music"]):
    mets = [m for m in METS_ORIG if (ds, m) in orig]
    for i, m in enumerate(mets):
        v = orig[(ds, m)]["ndcg"]
        ax.bar(i, np.mean(v), 0.7, color=COLOR_ORIG.get(m, GRIS))
        ax.scatter([i] * len(v), v, s=40, color="white", edgecolor=TINTA, linewidth=1.2, zorder=3)
        ax.text(i, max(v) * 1.03, fmt(np.mean(v), 4), ha="center", va="bottom", fontsize=14, color=TINTA)
    ax.set_xticks(range(len(mets)))
    etiquetas = {"base": "Light-\nGCN", "CausalEPP": "Causal-\nEPP", "CausalEPP-pop": "+ pop.\ntemporal"}
    ax.set_xticklabels([etiquetas.get(m, m) for m in mets], fontsize=15)
    ax.set_title(ds, loc="left")
    ax.set_ylim(0, max(max(orig[(ds, m)]["ndcg"]) for m in mets) * 1.2)
    con_coma(ax)
axes[0].set_ylabel("NDCG@20")
fig.tight_layout()
fig.savefig(os.path.join(FIGS, "fig_cepp_originales.pdf"))
plt.close(fig)

c = {m: np.mean(orig[("Ciao", m)]["ndcg"]) for m in METS_ORIG if ("Ciao", m) in orig}
a = {m: np.mean(orig[("Amazon-Music", m)]["ndcg"]) for m in METS_ORIG if ("Amazon-Music", m) in orig}
cifra("ciaoNdcgCEPP", fmt(c["CausalEPP"], 4))
cifra("ciaoNdcgPop", fmt(c["CausalEPP-pop"], 4))
cifra("ciaoNdcgPDA", fmt(c["PDA"], 4))
cifra("ciaoRelPop", pct(100 * (c["CausalEPP-pop"] / c["CausalEPP"] - 1), 0))
cifra("amzRelCEPP", pct(100 * (a["CausalEPP"] / a["base"] - 1), 0))

# ======================================================================================
# 3) ReSN: barrido de lambda en ML-1M (Common, Debiased) y en el split de CausalEPP
# ======================================================================================
patron = re.compile(r"(?P<ds>.+)_(?P<pr>common|debiased|uniform)_(?P<mod>MF|ReSN-code|ReSN-paper)"
                    r"_reg(?P<reg>[0-9.]+)_seed(?P<seed>\d+)\.json$")
resn = defaultdict(dict)  # (ds, pr, modelo, reg) -> semilla -> registro
for fn in glob.glob(os.path.join(args.resultados, "results_resn", "*.json")):
    mt = patron.match(os.path.basename(fn))
    if not mt:
        continue
    r = json.load(open(fn))
    t = r["selected_by_val"]["test"]
    sp = r["spectral"]
    resn[(mt["ds"], mt["pr"], mt["mod"], float(mt["reg"]))][int(mt["seed"])] = {
        "ndcg": t["ndcg@20"], "recall": t["recall@20"], "pop_share": t["pop_share@20"],
        "novelty": t["novelty@20"], "coverage": t["coverage@20"],
        "ndcg_test_sel": r["best_on_test_(protocolo_original)"]["test_ndcg"],
        "cos": sp["cos_q1_popularity"], "s12": sp["sigma1_over_sigma2"], "sigma": sp["sigma"],
        "sn_true": sp["spectral_norm2_true"], "sn_est": sp["spectral_norm2_resn_estimate"],
    }


def rs(ds, pr, mod, reg, k):
    reg_ = resn[(ds, pr, mod, reg)]
    return [reg_[s][k] for s in sorted(reg_)]


PROTOS = [("ml-1m", "debiased", "ML-1M Debiased", AZUL, "o"),
          ("ml-1m", "common", "ML-1M Common", NARANJA, "s"),
          ("MovieLens-1M_cepp", "common", "Split temporal (CausalEPP)", AQUA, "^")]
LAMS = [0.0, 0.001, 0.01, 0.1]


def config(ds, pr, lam):
    return (ds, pr, "MF", 0.0) if lam == 0 else (ds, pr, "ReSN-code", lam)


fig, axes = plt.subplots(1, 3, figsize=(17, 3.9))
for ds, pr, etiqueta, color, marca in PROTOS:
    ndcg_mf = np.mean(rs(*config(ds, pr, 0), "ndcg"))
    for ax, k, relativo in [(axes[0], "s12", False), (axes[1], "pop_share", False), (axes[2], "ndcg", True)]:
        m = [np.mean(rs(*config(ds, pr, l), k)) for l in LAMS]
        e = [np.std(rs(*config(ds, pr, l), k), ddof=1) for l in LAMS]
        if relativo:
            m, e = [x / ndcg_mf for x in m], [x / ndcg_mf for x in e]
        ax.errorbar(range(4), m, yerr=e, color=color, marker=marca, ms=9, lw=2.6, capsize=4, label=etiqueta)
axes[0].set_title(r"$\sigma_1/\sigma_2$ de la matriz de scores", loc="left")
axes[1].set_title("Cuota de ítems populares @20", loc="left")
axes[2].set_title("NDCG@20 relativo a MF", loc="left")
axes[2].axhline(1.0, color=GRIS, lw=1.3, ls="--")
for ax in axes:
    ax.set_xticks(range(4))
    ax.set_xticklabels(["0\n(MF)", "0,001", "0,01", "0,1"])
    ax.set_xlabel(r"$\lambda$ (peso del regularizador)")
axes[0].legend(fontsize=15, loc="lower left")
con_coma(*axes)
fig.tight_layout()
fig.savefig(os.path.join(FIGS, "fig_resn_lambda.pdf"))
plt.close(fig)

# Espectro: 10 primeros valores singulares (media de 3 semillas), MF vs ReSN lambda=0,1, ML-1M Debiased
s_mf = np.mean(rs("ml-1m", "debiased", "MF", 0.0, "sigma"), axis=0)
s_rs = np.mean(rs("ml-1m", "debiased", "ReSN-code", 0.1, "sigma"), axis=0)
cos_mf = np.mean(rs("ml-1m", "debiased", "MF", 0.0, "cos"))
cos_rs = np.mean(rs("ml-1m", "debiased", "ReSN-code", 0.1, "cos"))
fig, ax = plt.subplots(figsize=(8, 4.3))
k = np.arange(1, 11)
ax.bar(k - 0.2, s_mf, 0.38, color=GRIS, label=f"MF  (cos(q₁, pop.) = {fmt(cos_mf)})")
ax.bar(k + 0.2, s_rs, 0.38, color=AZUL, label=f"ReSN λ=0,1  (cos = {fmt(cos_rs)})")
cambio = f"{100 * (s_rs[0] / s_mf[0] - 1):+.0f} %".replace("-", "−")
ax.annotate(f"σ₁: {s_mf[0]:.0f} → {s_rs[0]:.0f}  ({cambio})",
            xy=(1.25, s_rs[0]), xytext=(2.0, s_rs[0] * 0.72), fontsize=17, color=TINTA,
            arrowprops=dict(arrowstyle="->", color=TINTA2))
ax.set_xticks(k)
ax.set_xlabel("índice del valor singular")
ax.set_ylabel("valor singular de σ(UVᵀ)")
ax.legend(fontsize=15, loc="upper right")
fig.savefig(os.path.join(FIGS, "fig_resn_espectro.pdf"))
plt.close(fig)

# Tabla de ReSN: NDCG, cuota popular, sigma1/sigma2 y coseno, por protocolo
COLS = [("ml-1m", "common", "Common"), ("ml-1m", "debiased", "Debiased"), ("MovieLens-1M_cepp", "common", "Temporal")]
FILAS = [("MF", ("MF", 0.0)), (r"ReSN $\lambda$=0,01", ("ReSN-code", 0.01)),
         (r"ReSN $\lambda$=0,1", ("ReSN-code", 0.1)), ("Ec.\\ (5) literal", ("ReSN-paper", 0.01))]
lineas = []
# (sigma1/sigma2 y el coseno q1-popularidad van en las figuras y en el texto, no en la tabla)
for metrica, titulo, d, mejor_fn in [("ndcg", "NDCG@20 (media ± d.e., 3 semillas)", 3, max),
                                       ("pop_share", r"Cuota de ítems populares\,$\downarrow$", 2, min)]:
    lineas.append(r"\multicolumn{4}{l}{\textit{" + titulo + r"}}\\")
    for nombre, (mod, reg) in FILAS:
        celdas = []
        for ds, pr, _ in COLS:
            v = rs(ds, pr, mod, reg, metrica)
            es_mejor = mejor_fn is not None and np.mean(v) == mejor_fn(
                np.mean(rs(ds, pr, mo, re2, metrica)) for _, (mo, re2) in FILAS)
            celdas.append(celda(v, d, negrita=es_mejor, con_de=(metrica == "ndcg")))
        lineas.append(r"\quad " + nombre + " & " + " & ".join(celdas) + r" \\")
    lineas.append(r"\midrule")
lineas[-1] = r"\bottomrule"
escribir("tab_resn_ml1m.tex",
         r"\begin{tabular}{lccc}" "\n\\toprule\n & Common & Debiased & Temporal\\\\\n\\midrule\n"
         + "\n".join(lineas) + "\n\\end{tabular}\n")

# Test t pareado (por semilla) de ReSN lambda=0,1 vs MF, y cifras del texto
for ds, pr, clave in [("ml-1m", "debiased", "Deb"), ("ml-1m", "common", "Com"), ("MovieLens-1M_cepp", "common", "Tmp")]:
    mf = resn[(ds, pr, "MF", 0.0)]
    for lam, sufijo in [(0.1, "A"), (0.01, "B")]:
        r_ = resn[(ds, pr, "ReSN-code", lam)]
        sem = sorted(set(mf) & set(r_))
        a_ = np.array([r_[s]["ndcg"] for s in sem])
        b_ = np.array([mf[s]["ndcg"] for s in sem])
        cifra(f"relNdcg{clave}{sufijo}", pct(100 * (a_.mean() / b_.mean() - 1), 1))
        cifra(f"pNdcg{clave}{sufijo}", fmt(stats.ttest_rel(a_, b_)[1], 3))
    cifra(f"pop{clave}MF", fmt(np.mean(rs(ds, pr, "MF", 0.0, "pop_share")), 2))
    cifra(f"pop{clave}A", fmt(np.mean(rs(ds, pr, "ReSN-code", 0.1, "pop_share")), 2))
    cifra(f"relPaper{clave}", pct(100 * (np.mean(rs(ds, pr, "ReSN-paper", 0.01, "ndcg"))
                                         / np.mean(rs(ds, pr, "MF", 0.0, "ndcg")) - 1), 0))

todos_cos_mf = [x for (ds, pr, mod, reg), v in resn.items() if mod == "MF" for x in [s["cos"] for s in v.values()]]
cifra("cosMFmin", fmt(min(todos_cos_mf), 2))
cifra("cosMFmax", fmt(max(todos_cos_mf), 2))
cifra("cosMF", fmt(cos_mf))
cifra("cosReSN", fmt(cos_rs))
cifra("relSigmaUno", pct(100 * (s_rs[0] / s_mf[0] - 1), 0))
cifra("relSigmaDos", pct(100 * (s_rs[1] / s_mf[1] - 1), 0))
# Estimación de la norma espectral de ReSN vs. la real (Tabla 2 del paper).
err_code = max(abs(s["sn_est"] / s["sn_true"] - 1) for (_, _, mod, _), v in resn.items() if mod != "ReSN-paper"
               for s in v.values())
err_paper = np.median([abs(s["sn_est"] / s["sn_true"] - 1) for (ds, _, mod, _), v in resn.items()
                       if mod == "ReSN-paper" and ds == "ml-1m" for s in v.values()])
cifra("errNormaEspectral", ("<\\,0{,}01" if err_code < 1e-4 else fmt(100 * err_code, 3)) + r"\,\%")
cifra("sDocePaperCom", fmt(np.mean(rs("ml-1m", "common", "ReSN-paper", 0.01, "s12")), 1))
cifra("sDoceMFCom", fmt(np.mean(rs("ml-1m", "common", "MF", 0.0, "s12")), 1))
cifra("errNormaPaper", fmt(100 * err_paper, 1) + r"\,\%")

# Selección de época en test (protocolo original) vs en validación (nuestro protocolo)
def inflacion(dataset):
    return [s["ndcg_test_sel"] / s["ndcg"] - 1 for (ds, _, _, _), v in resn.items() if ds == dataset
            for s in v.values()]


cifra("inflMLmax", pct(100 * max(inflacion("ml-1m")), 1))
cifra("inflTmpMax", pct(100 * max(inflacion("MovieLens-1M_cepp")), 0, signo=False))
v_deb = resn[("ml-1m", "debiased", "ReSN-code", 0.1)]
cifra("ndcgDebValSel", fmt(np.mean([s["ndcg"] for s in v_deb.values()]), 4))
cifra("ndcgDebTestSel", fmt(np.mean([s["ndcg_test_sel"] for s in v_deb.values()]), 4))

# ======================================================================================
# 4) ReSN con exposición uniforme (Coat, Yahoo!R3) y MostPop en ML-1M
# ======================================================================================
cy = leer_csv(os.path.join(args.datos, "resn_coat_yahoo.csv"))
lin = []
for f in cy:
    sd = float(f["ndcg_sd"])
    nd = fmt(float(f["ndcg"]), 4) + (r"\,{\scriptsize$\pm$" + fmt(sd, 4) + "}" if sd > 0 else "")
    lin.append(" & ".join([f["dataset"] if f["modelo"] == "MostPop" else "", f["modelo"], nd,
                           fmt(float(f["pop_share"]), 2), fmt(float(f["coverage"]), 2)]) + r" \\")
    if f["dataset"] == "Coat" and f["modelo"] == "ReSN":
        lin.append(r"\midrule")
escribir("tab_resn_uniforme.tex",
         r"\begin{tabular}{llccc}" "\n\\toprule\n"
         r"Dataset & Modelo & NDCG@5 & Cuota pop. & Cobertura\\" "\n\\midrule\n" + "\n".join(lin)
         + "\n\\bottomrule\n\\end{tabular}\n")
cyd = {(f["dataset"], f["modelo"]): f for f in cy}
cifra("yahooCovMF", fmt(float(cyd[("Yahoo!R3", "MF")]["coverage"]), 2))
cifra("yahooCovReSN", fmt(float(cyd[("Yahoo!R3", "ReSN")]["coverage"]), 2))

# ======================================================================================
# 5) Tabla de datos y protocolos
# ======================================================================================
est = bl["stats"]
filas_d = []
for f in leer_csv(os.path.join(args.datos, "estadisticas_splits.csv")):
    miles = lambda x: f"{int(x):,}".replace(",", ".")
    filas_d.append(" & ".join([f["protocolo"], f["usado_por"], miles(f["items"]), miles(f["train"]),
                               miles(f["test"])]) + r" \\")
escribir("tab_datos.tex",
         r"\begin{tabular}{llccc}" "\n\\toprule\n"
         r"Split & Usado por & Ítems & Train & Test\\" "\n\\midrule\n" + "\n".join(filas_d)
         + "\n\\bottomrule\n\\end{tabular}\n")
# Estas estadísticas son del ML-1M filtrado por el preprocesamiento de CausalEPP (train+val+test).
cifra("giniItems", fmt(est["gini_items"], 2))
cifra("itemsFiltrado", f"{est['items']:,}".replace(",", "."))
cifra("interaccionesFiltrado", f"{est['interactions']:,}".replace(",", "."))
cifra("topVeinte", fmt(100 * est["share_top20pct_items"], 1) + r"\,\%")

# ======================================================================================
# 5b) Reproducción: lo que reportan los autores vs. lo que obtuvimos (mejora sobre el baseline)
# ======================================================================================
# Los NDCG absolutos no son comparables (otro preprocesamiento, época elegida en validación y no en test,
# ranking sobre todo el catálogo); por eso se compara la mejora relativa sobre el baseline de cada paper.
def lambda_por_validacion(ds, pr):
    """lambda de ReSN con mejor NDCG medio en VALIDACIÓN (no se mira el test)."""
    candidatos = [l for l in LAMS[1:] if resn[(ds, pr, "ReSN-code", l)]]
    return max(candidatos, key=lambda l: np.mean([json_val[(ds, pr, l, s_)] for s_ in resn[(ds, pr, "ReSN-code", l)]]))


json_val = {}
for fn in glob.glob(os.path.join(args.resultados, "results_resn", "*ReSN-code*.json")):
    mt = patron.match(os.path.basename(fn))
    json_val[(mt["ds"], mt["pr"], float(mt["reg"]), int(mt["seed"]))] = json.load(open(fn))["selected_by_val"]["val_ndcg"]

nuestro = {}  # (metodo, dataset, protocolo) -> (ndcg base, ndcg método, nota)
nuestro[("CausalEPP", "Ciao", "temporal")] = (np.mean(orig[("Ciao", "base")]["ndcg"]), np.mean(orig[("Ciao", "CausalEPP")]["ndcg"]), "")
nuestro[("CausalEPP", "Amazon-Music", "temporal")] = (np.mean(orig[("Amazon-Music", "base")]["ndcg"]),
                                                      np.mean(orig[("Amazon-Music", "CausalEPP")]["ndcg"]), "")
for pr in ("common", "debiased"):
    l = lambda_por_validacion("ml-1m", pr)
    nuestro[("ReSN", "ML-1M", pr)] = (np.mean(rs("ml-1m", pr, "MF", 0.0, "ndcg")), np.mean(rs("ml-1m", pr, "ReSN-code", l, "ndcg")),
                                      f"λ={fmt(l, 2 if l >= 0.01 else 3)}")
for ds in ("Coat", "Yahoo!R3"):
    nuestro[("ReSN", ds, "uniform")] = (float(cyd[(ds, "MF")]["ndcg"]), float(cyd[(ds, "ReSN")]["ndcg"]), "λ=0,01")

paper = leer_csv(os.path.join(args.datos, "resultados_paper.csv"))
ETIQ = {"temporal": "", "common": " Common", "debiased": " Debiased", "uniform": ""}
filas_p, etiquetas, d_paper, d_nuestro = [], [], [], []
for f in paper:
    clave = (f["metodo"], f["dataset"], f["protocolo"])
    bp, mp_ = float(f["ndcg_base_paper"]), float(f["ndcg_metodo_paper"])
    bn, mn, nota = nuestro[clave]
    etiqueta = f"{f['metodo']} – {f['dataset']}{ETIQ[f['protocolo']]}"
    etiquetas.append(etiqueta)
    d_paper.append(100 * (mp_ / bp - 1))
    d_nuestro.append(100 * (mn / bn - 1))
    dec = 4
    filas_p.append(" & ".join([
        f"{f['metodo']}, {f['dataset']}{ETIQ[f['protocolo']]} (@{f['k']})",
        f"{fmt(bp, dec)} → {fmt(mp_, dec)}", f"{fmt(bn, dec)} → {fmt(mn, dec)}"]) + r" \\")
escribir("tab_paper_vs_nuestro.tex",
         r"\begin{tabular}{lcc}" "\n\\toprule\n"
         r"NDCG: base → método & Paper & Nuestro\\" "\n\\midrule\n" + "\n".join(filas_p)
         + "\n\\bottomrule\n\\end{tabular}\n")

fig, ax = plt.subplots(figsize=(8.5, 5.4))
y = np.arange(len(etiquetas))[::-1]
ax.barh(y + 0.2, d_paper, 0.38, color=GRIS, label="Reportado por los autores")
ax.barh(y - 0.2, d_nuestro, 0.38, color=AZUL, label="Nuestra reproducción")
for yy, a_, b_ in zip(y, d_paper, d_nuestro):
    for val, dy in ((a_, 0.2), (b_, -0.2)):
        texto = "0 %" if abs(val) < 0.5 else f"{val:+.0f} %".replace("-", "−")
        ax.text(max(val, 0) + 1.5, yy + dy, texto, va="center", ha="left", fontsize=14, color=TINTA)
# CausalEPP en Ciao cargando la popularidad temporal (3 semillas)
d_pop = 100 * (np.mean(orig[("Ciao", "CausalEPP-pop")]["ndcg"]) / np.mean(orig[("Ciao", "base")]["ndcg"]) - 1)
ax.plot([d_pop], [y[0] - 0.2], "D", ms=11, color=AQUA, mec="white", mew=1.5, zorder=4,
        label="Ciao con popularidad temporal")
ax.text(d_pop + 2.5, y[0] - 0.2, f"{d_pop:+.0f} %", va="center", ha="left", fontsize=14, color=TINTA)
ax.axvline(0, color=TINTA2, lw=1)
ax.set_yticks(y)
ax.set_yticklabels([e.replace(" – ", "\n") for e in etiquetas], fontsize=15)
ax.set_xlabel("mejora del NDCG sobre el baseline (%)")
ax.set_xlim(min(0, min(d_nuestro)) - 8, max(d_paper + d_nuestro + [d_pop]) + 16)
ax.legend(fontsize=14, loc="lower right")
ax.grid(axis="y", visible=False)
fig.savefig(os.path.join(FIGS, "fig_paper_vs_nuestro.pdf"))
plt.close(fig)
cifra("relPopCiaoBase", pct(d_pop, 0))
cifra("lambdaValCom", fmt(lambda_por_validacion("ml-1m", "common"), 2))
cifra("lambdaValDeb", fmt(lambda_por_validacion("ml-1m", "debiased"), 2))

# ======================================================================================
# 6) Setup experimental: hiperparámetros, épocas y tiempos de cada familia de modelos
# ======================================================================================
LOGS = os.path.join(args.resultados, "logs")
LOGS_FIN = os.path.join(args.resultados, "final_1dic")
hp = {}
for fn in sorted(glob.glob(os.path.join(LOGS, "logs_runs_cepp", "MovieLens-1M_*.log"))):
    texto = open(fn, errors="ignore").read()
    for clave, rx in [("lr", r"lr = ([\d.]+)"), ("batch", r"batch_size = (\d+)"),
                      ("capas", r"n_layers = (\d+)"), ("dim", r"emb_dim = (\d+)")]:
        m_ = re.search(rx, texto)
        if m_:
            hp[clave] = m_.group(1)

# Épocas y minutos de entrenamiento por corrida, desde los logs finales (suma de los tiempos por época).
# Las corridas de CausalEPP con MF no tienen log en la descarga: su duración sale del log de la cola.
corridas = {}  # nombre -> (épocas, minutos)
for fn in glob.glob(os.path.join(LOGS_FIN, "logs_runs_cepp", "*.log")):
    tiempos = re.findall(r"time elapse of epoch \d+ is: (\d+): (\d+): (\d+)", open(fn, errors="ignore").read())
    corridas[os.path.basename(fn)[:-4]] = (len(tiempos), sum(int(h) * 60 + int(m) + int(s) / 60 for h, m, s in tiempos))
for fn in glob.glob(os.path.join(LOGS_FIN, "cola_*.log")):
    for m_ in re.finditer(r"end +(\S+) exit=0 \((\d+) min\)", open(fn).read()):
        corridas.setdefault(m_.group(1), (None, int(m_.group(2))))
args_resn = json.load(open(glob.glob(os.path.join(args.resultados, "results_resn", "*.json"))[0]))["args"]
t_resn = [json.load(open(f))["train_time_s"] / 60 for f in glob.glob(os.path.join(args.resultados, "results_resn", "*.json"))]


def rango(v, sufijo=""):
    v = [int(round(x)) for x in v if x is not None]
    return (f"{min(v)}" if min(v) == max(v) else f"{min(v)}--{max(v)}") + sufijo


def grupo(patron):
    sel = [v for k, v in corridas.items() if re.fullmatch(patron, k)]
    return rango([e for e, _ in sel]), rango([m for _, m in sel], " min"), len(sel)


GRUPOS = [("LightGCN, CausalEPP, Inv, TIDE", "20--22", r"MovieLens-1M_LightGCN_(base|CausalEPP|CausalEPP-inv|TIDE)_seed\d+"),
          (r"CausalEPP, $\alpha\in\{0;0{,}1;2;5\}$", "20", r"MovieLens-1M_LightGCN_CausalEPP-alpha[\d.]+_seed\d+"),
          ("IPS, PD, PDA, DICE", "20", r"MovieLens-1M_LightGCN_(IPS|PD|PDA|DICE)_seed\d+"),
          ("MF, TIDE y CausalEPP (MF)", "20--22", r"MovieLens-1M_MF_\w+_seed\d+"),
          ("Ciao y Amazon (6 métodos)", "20--22", r"(Ciao|Amazon-Music)_LightGCN_[\w-]+_seed\d+")]
filas_s, n_cepp = [], 0
for nombre, sem, patron in GRUPOS:
    ep, mins, n = grupo(patron)
    n_cepp += n
    filas_s.append((nombre, sem, ep, mins))
filas_s.append(("MF y ReSN (45 corridas)", "0--2", rf"$\leq${args_resn['epochs']}", rango(t_resn, " min")))
escribir("tab_setup.tex",
         r"\begin{tabular}{lccc}" "\n\\toprule\n"
         r"Modelos & Semillas & Épocas & Tiempo/corrida\\" "\n\\midrule\n"
         + "\n".join(" & ".join(f) + r" \\" for f in filas_s) + "\n\\bottomrule\n\\end{tabular}\n")
cifra("hpLr", fmt(float(hp["lr"]), 2))
cifra("hpBatch", f"{int(hp['batch']):,}".replace(",", "."))
cifra("hpCapas", hp["capas"])
cifra("hpDim", hp["dim"])
cifra("hpResnDim", str(args_resn["dim"]))
cifra("hpResnLr", fmt(args_resn["lr"], 3))
cifra("hpResnNeg", str(args_resn["neg"]))
cifra("hpResnBatch", f"{args_resn['user_batch']:,}".replace(",", "."))
cifra("hpResnPaciencia", str(args_resn["patience"]))
cifra("hpResnEval", str(args_resn["eval_every"]))
horas = (sum(m for _, m in corridas.values()) + sum(t_resn)) / 60
cifra("horasGPU", fmt(horas, 0))
cifra("nCorridas", str(len(corridas) + len(t_resn)))

# ======================================================================================
# Cifras citadas en el texto
# ======================================================================================
with open(os.path.join(TABS, "cifras.tex"), "w", encoding="utf-8") as f:
    f.write("% Archivo generado por scripts/generar_figuras_y_tablas.py: no editar a mano.\n")
    for k_, v_ in sorted(CIFRAS.items()):
        f.write(f"\\newcommand{{\\{k_}}}{{{v_}}}\n")

print(f"figuras en {FIGS}: {sorted(os.listdir(FIGS))}")
print(f"tablas en {TABS}: {sorted(os.listdir(TABS))}")
for k_, v_ in sorted(CIFRAS.items()):
    print(f"  \\{k_} = {v_}")
