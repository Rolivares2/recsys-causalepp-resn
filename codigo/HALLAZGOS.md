# Hallazgos de reproducibilidad (para la sección "Problemas identificados" del informe)

Todo lo que sigue se verificó leyendo y ejecutando el código oficial el 5/11/2026.
Commits: CausalEPP `df5be0c`, ReSN `a190a07`.

## CausalEPP (Tan et al., KDD 2025), https://github.com/ShiyinTan/CausalEPP

1. **Bug de indexación en el entrenamiento (el más grave).** En `models.py`, `forward()` de CausalEPP hace
   `df.iloc[user_ids, time_blocks]`. Con dos arreglos, pandas indexa de forma *exterior*: devuelve una matriz
   B×B en lugar de un vector de B valores. Con el batch de 8192 eso da matrices de 8192×8192 por lookup, y la
   sensibilidad de cada usuario se combina con el bloque temporal de *todas* las interacciones del batch. En
   nuestras pruebas, el proceso se queda sin memoria (7 GB de RAM) incluso con un dataset de juguete.
   Lo corregimos a indexación elemento a elemento (`.values[u, t]`). La versión original sigue disponible con
   `CEPP_FIX_INDEXING=0`.
2. **La evaluación "final" se hace sobre validación.** `test_after_training()` y `test_all_log_file*()`
   fijan `opt.val = True` antes de evaluar. La época se elige en validación y luego se vuelve a medir en
   validación. Nosotros evaluamos en test.
3. **Falta un archivo que el código necesita.** El módulo C++ lee `train_list_t.txt` en modo test, pero
   ningún script del repositorio lo genera. Lo construimos como train+val (las interacciones conocidas que
   no deben salir como negativos).
4. **Las tablas de popularidad pueden quedar desalineadas.** `Preprocessing.ipynb` solo guarda los
   ítems y usuarios que aparecen en train, pero `models.py` las indexa por posición (`.iloc[id]`). Si un id
   no aparece en train, todas las filas siguientes quedan corridas (error silencioso), o se produce un
   `IndexError` si falta el último. Con los datos reales, `prepare_dataset.py` avisa que 137 ítems de Ciao y 229 de Amazon-Music
   no aparecen en train, así que con el notebook original las tablas quedarían corridas (no ejecutamos el
   notebook original; es el aviso de nuestro script). Una versión anterior de esta nota decía que en Ciao y
   Amazon-Music no pasaba: era incorrecto.
5. **Configuración fija en el código.** Dataset, método y backbone están escritos en `config.py`, y el
   tamaño del dataset está escrito a mano en cada archivo C++ (`#define item_num`). Añadir un dataset
   obliga a tocar 6 archivos. Lo resolvimos con variables de entorno y generando el C++ automáticamente.
6. **El split val/test no tiene semilla.** `data_process.py` usa `np.random.choice` sin semilla, así que
   cada ejecución produce particiones distintas. Fijamos la semilla en 2020.
7. **Compatibilidad.** El código no funciona con NumPy 2 (`np.mat`, `np.sum(generator)`); hay que usar
   NumPy 1.x.
8. **El término de conformidad vale 0 en Ciao (confirmado).** El módulo C++ solo carga la popularidad
   temporal (`load_popularity`) para Amazon y Douban. En cualquier otro dataset, Ciao incluido,
   `pbd.popularity()` devuelve 0, de modo que el componente de "popularidad que evoluciona" desaparece
   tanto en el entrenamiento como en la inferencia (lo verificamos: popularidad media 0,0 sin cargar vs.
   10,4 cargándola). La ablación `CausalEPP-pop` (`CEPP_LOAD_POP=1`) mide su efecto en Ciao; en F1Reddit
   la cargamos siempre.
9. **Selección de época mirando el test (protocolo original).** Si se ejecuta con `val=False` (que es
   como se generan los números "de test"), el evaluador elige la mejor época directamente sobre test.

## ReSN (Lin et al., WSDM 2025), https://github.com/LIN452/ReSN

1. **El código no corre tal como está.** `main.py` y `trainer.py` importan `data.preprocessor`,
   `visualize`, `models.expomf` y `models.dibmf`, que no están en el repositorio (de `preprocessor` solo
   está el `.pyc`). Además usa TensorFlow 1.15, que exige Python ≤ 3.7. Lo reimplementamos en PyTorch.
2. **El código y el paper calculan regularizadores distintos.** La Ec. (5) penaliza la norma espectral
   de la matriz *pre-activación completa*, ‖UVᵀVUᵀe‖²/‖VUᵀe‖². El código, en cambio, la calcula sobre los
   scores **sigmoidales de un batch** de usuarios, con un q que no propaga gradiente. Implementamos ambas
   variantes (`--reg_variant code|paper`).
3. **Se selecciona la época mirando el test.** El trainer elige la mejor iteración por NDCG@20 en test.
   Nosotros separamos un 10% de train como validación y reportamos ambos números.
4. **K fijo en 20.** En el código, `at_k = [20]` está fijo, aunque el paper dice K=5 para Coat y Yahoo.
5. **Los valores absolutos de Coat y Yahoo no son reproducibles con los archivos publicados.** El paper
   reporta NDCG@5 de 0,55–0,67. Con un ranking sobre todo el catálogo (como hace el código) obtenemos ~0,03.
   El `test.txt` publicado solo trae los ítems positivos, así que no se puede rankear dentro de los ítems
   expuestos al azar. Esto hay que confirmarlo con las corridas completas.
6. **Lo que sí se confirma:** la estimación de la norma espectral de ReSN coincide con la real casi
   exactamente (Tabla 2 del paper). Y en MF, cos(q₁, popularidad) es alto (Observación 1).

## Dataset nuevo F1Reddit (r/formula1, 2022–2024)

- **Ítems efímeros.** La mayoría de las interacciones con un hilo ocurre en sus primeras 24 h.
  `eda_f1.py` calcula el porcentaje exacto.
- **El split temporal de CausalEPP no sirve tal cual.** Si val/test es el último 10% del periodo,
  prácticamente todos los hilos de test son nuevos (cold-start puro) y un modelo de filtrado colaborativo
  no los puede recomendar. Con datos sintéticos obtuvimos 99,9%; `eda_f1.py` lo mide en los datos reales.
  - **Para el midterm:** usar el split aleatorio 80/20 (`--split random`), que es el paradigma "Common"
    de ReSN.
  - **Para el paper final:** diseñar un protocolo de "señal temprana", en que las primeras horas de cada
    hilo van a train y se predice quién más va a comentar. Este protocolo es una contribución propia.
