# Menos sesgo no siempre es más precisión: reproducibilidad de CausalEPP y ReSN

Proyecto final de **IIC3633 Sistemas Recomendadores (2026-2)**, Pontificia Universidad Católica de Chile.
Autor: Ramiro Olivares. Tipo de proyecto: replicabilidad y reproducibilidad.

Reproducimos **CausalEPP** (Tan et al., KDD 2025; repo oficial `ShiyinTan/CausalEPP`, commit `df5be0c`) y
**ReSN** (Lin et al., WSDM 2025; repo oficial `LIN452/ReSN`, commit `a190a07`) en sus datos originales y los
replicamos en **MovieLens-1M** con un split temporal común, selección de época en validación, tres semillas,
métricas de sesgo y pruebas de significancia (107 entrenamientos, ~52 h de GPU L4 en Google Colab).

## Estructura

```
README.md                         este archivo
paper/                            informe final (plantilla ICML 2025)
  informe.tex, referencias.bib    fuente; compila con pdflatex + bibtex (o subiendo la carpeta a Overleaf)
  figs/, tablas/                  GENERADOS por los scripts (no editar a mano; ver más abajo)
poster/                           póster (A0 y A1) y el script que genera TODAS las figuras y tablas
  main.tex, poster_a1.tex         póster
  analisis_resultados.ipynb       ejecuta el script de abajo y muestra resultados agregados y figuras (ejecutado)
  scripts/generar_figuras_y_tablas.py
  resultados/                     JSON y logs de todas las corridas (copiados de Drive/Colab)
  datos/                          CSV con valores que solo quedaron en logs o se transcriben de los papers
codigo/                           todo el código experimental
  setup.sh                        entorno local + clona los repos oficiales en el commit fijo y los parcha
  causalepp/
    patch_causalepp.py            dataset/método/semilla por entorno; evaluación final en TEST; arreglo de
                                  indexación; carga opcional de popularidad temporal (CEPP_LOAD_POP)
    patch_bias_metrics.py         cuota popular, novedad y cobertura en el evaluador oficial
    patch_extra.py                CausalEPP-Inv (CEPP_INV), alpha (CEPP_ALPHA), checkpoint único por proceso
    convert_movielens.py          ML-1M -> CSV con ids contiguos
    prepare_dataset.py            split temporal y tablas de popularidad en el formato de CausalEPP
    export_split_to_resn.py       exporta ese mismo split al formato de ReSN
    run_all_causalepp.sh, run_extra.sh   colas de corridas (reanudables)
  resn/
    resn.py                       reimplementación de ReSN en PyTorch (variantes code y paper de la Ec. 5)
    run_resn.sh                   colas de corridas de MF y ReSN
    baselines_simple.py           Random y MostPop con el evaluador de ReSN
  colab_ml1m.ipynb                corridas principales de ML-1M (CausalEPP, baselines, ReSN)
  colab_estudio_final.ipynb       corridas finales: semillas, alpha, Inv, backbone MF, Ciao, Amazon
  collect_results.py              tablas resumen de ReSN que imprime colab_ml1m.ipynb (celdas 11 y 16)
  HALLAZGOS.md                    problemas de reproducibilidad encontrados en los códigos oficiales
```

## Cómo se generó cada resultado del paper

| En el paper | Lo genera | A partir de |
|---|---|---|
| Tablas 1–3, Figs. 1–4, todas las cifras del texto (`tablas/cifras.tex`) | `poster/scripts/generar_figuras_y_tablas.py --salida paper` | `poster/resultados/`, `poster/datos/` |
| Resultados de CausalEPP y baselines (JSON) | `codigo/causalepp/run_extra.sh` y `run_all_causalepp.sh` en Colab | repo oficial parchado |
| Resultados de MF y ReSN (JSON) | `codigo/resn/run_resn.sh` | splits de los autores y split temporal exportado |

Cada número del texto es una macro de `tablas/cifras.tex` (p. ej. `\relPopCEPP`), calculada por el script
a partir de los JSON; ninguno está escrito a mano.

## Datos

- **Resultados (incluidos):** `poster/resultados/` tiene el JSON de cada corrida (métricas de test, semilla,
  variante, época) y sus logs; `poster/datos/` tiene los CSV con valores que solo quedaron en logs o que se
  transcriben de los papers originales (cada archivo indica su fuente en el encabezado).
- **Datos crudos (no incluidos):** MovieLens-1M, Ciao y Amazon tienen licencias que no permiten
  redistribuirlos. Se descargan de las fuentes oficiales (abajo) y los scripts reconstruyen exactamente los
  splits del paper (los tamaños esperados están en `poster/datos/estadisticas_splits.csv`).

## Notebooks

Todos se ejecutaron en Google Colab (GPU L4) y se guardan con sus salidas:

| Notebook | Qué hace |
|---|---|
| `codigo/colab_ml1m.ipynb` | prepara ML-1M (split temporal), corre CausalEPP y baselines, exporta el split a ReSN y corre las 45 corridas de MF/ReSN |
| `codigo/colab_estudio_final.ipynb` | semillas finales, barrido de alpha, CausalEPP-Inv, backbone MF, Ciao y Amazon-Music |
| `poster/analisis_resultados.ipynb` | genera todas las tablas, figuras y cifras del paper (solo CPU) |

## Cómo replicar

1. **Datos.** MovieLens-1M: <https://files.grouplens.org/datasets/movielens/ml-1m.zip>.
   Ciao (con fechas): `rating_with_timestamp.mat`, dentro de <https://www.cse.msu.edu/~tangjili/datasetcode/ciao_with_rating_timestamp.zip>.
   Amazon Digital Music 2014, 5-core: `reviews_Digital_Music_5.json.gz`. Los splits Common de ML-1M, Coat y
   Yahoo!R3 vienen en la carpeta `data/` del repositorio oficial de ReSN.
2. **Entorno.** Python 3.10, `numpy<2`, PyTorch 2.5. En Colab, la celda 2 de cualquiera de los notebooks lo
   instala; en local, `bash codigo/setup.sh gpu` (clona ambos repos oficiales en el commit fijo y aplica los
   parches).
3. **Corridas.** Copia `codigo/` a una carpeta llamada `proyecto_f1_popbias`, comprímela como
   `proyecto_f1_popbias.zip` (los notebooks esperan esa carpeta dentro del zip), súbela a `Mi unidad/iic3633/` y ejecuta
   `colab_ml1m.ipynb` y luego `colab_estudio_final.ipynb` (GPU L4). Los JSON quedan en Drive.
   Para ReSN: `bash codigo/resn/run_resn.sh <ruta a ReSN/data> cuda`.
5. **Tablas, figuras y paper.**
   ```bash
   pip install numpy scipy matplotlib pandas
   cd poster && python scripts/generar_figuras_y_tablas.py --salida ../paper
   cd ../paper && pdflatex informe && bibtex informe && pdflatex informe && pdflatex informe
   ```

## Semillas y selección de modelo

CausalEPP y sus baselines: semillas 20, 21 y 22 (`CEPP_SEED`); MF y ReSN: 0, 1 y 2 (`--seed`). La época se
elige siempre en validación; los JSON de ReSN guardan además la época que elegiría mirando el test (protocolo
de los autores) para medir cuánto infla los resultados.

## Uso de IA

Se usó Claude Sonnet (Anthropic) para escribir y depurar el código. Enlace a la conversación: [COMPLETAR]
