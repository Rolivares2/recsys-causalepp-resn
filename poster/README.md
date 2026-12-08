# Póster — IIC3633 Sistemas Recomendadores (2026-2)

**Reducción del sesgo de popularidad con CausalEPP y ReSN: un estudio de reproducibilidad en MovieLens-1M**
Ramiro Olivares · Pontificia Universidad Católica de Chile

Póster A0 horizontal (1189 × 841 mm) hecho con la plantilla *Jacobs Landscape Poster* (beamerposter + confposter).

## Estructura

```
main.tex                         texto del póster (no contiene números escritos a mano)
beamerposter.sty                 de la plantilla
beamerthemeconfposter.sty        de la plantilla (sin cambios; colores y cabecera se ajustan en main.tex)
img/logo_uc.png                  logo de la universidad
scripts/generar_figuras_y_tablas.py   genera figs/, tablas/ y tablas/cifras.tex
resultados/                      salidas de los experimentos (copiadas de Drive / Colab)
  final_1dic/                    resultados finales en test (1 dic.): results_cepp/*.json, logs_runs_cepp/, cola_*.log
  results_cepp/*.json            resultados anteriores (histórico; el script ya no los usa)
  results_resn/*.json            MF y ReSN: ML-1M Common, Debiased y split temporal de CausalEPP (3 semillas)
  results_baselines_cepp.json    Random y MostPop en el split temporal
  results_cepp_descartados/      CausalEPP semillas 20 y 21 antiguas: compartieron checkpoint (histórico, no se usa)
  logs/parciales/                corridas interrumpidas de la noche (histórico, no se usa)
  logs/                          logs de Colab (hiperparámetros, épocas y duración de cada corrida)
datos/                           resultados que solo quedaron en logs o en el informe intermedio
  causalepp_datos_originales.csv CausalEPP en Ciao y Amazon-Music (los JSON se perdieron con la corrupción de WSL)
  resn_coat_yahoo.csv            ReSN en Coat y Yahoo!R3 (protocolo Uniform)
  resn_mostpop_ml1m.csv          MostPop con el evaluador de ReSN
  estadisticas_splits.csv        tamaño de cada split (de las salidas de preparación y de los logs de ReSN)
  resultados_paper.csv           NDCG reportado por los autores (Tabla 1 de CausalEPP, Tabla 3 de ReSN)
figs/                            figuras PDF generadas por el script
tablas/                          tablas .tex y cifras.tex generadas por el script
```

## Cómo regenerar el póster

```bash
pip install numpy scipy matplotlib
python scripts/generar_figuras_y_tablas.py          # escribe figs/ y tablas/
pdflatex main.tex && pdflatex main.tex   # póster A0 (main.pdf)
pdflatex poster_a1.tex                     # misma versión escalada a A1 (poster_a1.pdf)
```

Opciones del script:

- `--resultados RUTA`: carpeta con `results_cepp/`, `results_resn/` y `results_baselines_cepp.json`
  (por ejemplo, la carpeta `iic3633` de Google Drive).
- `--cepp_orig_dir RUTA`: JSON de CausalEPP en Ciao y Amazon-Music (`~/CausalEPP/results`). Si se da,
  reemplaza a `datos/causalepp_datos_originales.csv`.

Cada número que aparece en el texto del póster es una macro de `tablas/cifras.tex` (por ejemplo
`\relPopCEPP`), calculada por el script a partir de los resultados.

## Logo

`img/logo_uc.png` es el logo de la UC que entregó el autor.

## Repositorio

Cuando exista el repositorio público, escribe su dirección en `main.tex`
(`\def\repo{github.com/usuario/repositorio}`) y aparecerá al pie de la tercera columna.
