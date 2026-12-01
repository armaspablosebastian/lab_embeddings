# Healthcheck del pipeline — 2026-11-24

Revisión de código + muestra de datos (3 archivos `part-*.json.gz` al azar, 19.964 personas, y el
`company_specialties.jl.gz` completo). No se corrió ningún script del pipeline.

Estado: `[ ]` pendiente · `[x]` resuelto

## 🔴 Problemas que afectan los resultados

- [x] **1. El tokenizer descarta términos clave** (`tokenizer.py`)
  Resuelto: se mantienen las stopwords de todos los idiomas de NLTK (decisión: no sabemos el impacto
  de sacar idiomas) y se agregó `STOPWORD_WHITELIST` con 16 términos del dominio que se rescatan:
  `it`, `ai`, `ia`, `ti`, `sem`, `sea`, `care`, `new`, `sap`, `hotel`, `people`, `drug`, `pet`, `sme`,
  `bi`, `ar` (elegidos midiendo peso en specialties, valores con n ≥ 1000).
  Si aparecen otros términos borrados (p. ej. en job titles), se suman a la lista blanca.
  **Falta regenerar las collocations** (las que existan en S3 se hicieron con el tokenizer viejo).
  Une las stopwords de **todos** los idiomas de NLTK (10.238 palabras). Desaparecen por completo:
  `AI`, `IT`, `SAP`, `Hotel`, `Care`, `IA`, `TI`.
  `AI` (peso 15,4 M) e `IT` (9,8 M) son la 2.ª y 3.ª specialty con más peso; también afecta job titles
  ("IT Manager", "Head of AI").
  *Propuesta:* stopwords solo de los idiomas relevantes + lista blanca de términos del dominio.
  Requiere regenerar collocations.

- [ ] **2. `followers`/`connections` en 0: ¿valor real o "sin dato"?** (`build_quantiles.py`) — *sin confirmar*
  En la muestra, 32 % de las personas tiene **ambos en 0 a la vez**, y otro 6 % no trae `connections`.
  Esos ceros arrastran la mediana a 2.
  Análisis (muestra de 19.964 personas), no concluyente:
  - A favor de que el 0 es real: la fuente usa nulo en 6 % de los casos (distingue nulo de 0); la
    distribución baja pareja desde 0 (0 → 6.867, 1 → 2.495, 2 → 920), sin pico anómalo; casi nunca
    hay `followers` = 0 con `connections` > 0 (2 casos).
  - A favor de perfiles incompletos: los "ambos en 0" tienen 0,76 experiencias/persona (vs 2,68),
    0,27 educaciones (vs 1,07) y solo 30 % de puestos con fecha (vs 91 %).
  Consulta en Databricks (2026-11-24, `TABLESAMPLE (1 PERCENT)`, 8,7 M personas):
  - "ambos en 0" = **32,4 %** de la tabla (igual que la muestra local); perfiles muy pobres:
    0,74 exp/persona (vs 2,24), 96,8 % sin `about`, 5,4 % con skills (vs 41,5 %).
  - No hay metadato que los distinga: `last_full_extraction_date` es nula en ~100 % de todos los
    grupos; `update_log.extracted` no tiene sección de cabecera; `extraction_info.extraction_source` /
    `queue_process_group_name` tienen la misma mezcla en ambos grupos (mayoría null o `Lite`).
  *Pendiente:* preguntar a quien mantiene la extracción: "cuando un perfil se extrae sin la cabecera,
  ¿`followers`/`connections` quedan en 0 o en NULL?". Mientras tanto, opción que no depende de la
  respuesta: dejar los cuantiles como están y agregar un indicador de "perfil incompleto". No se
  cambió código.

- [x] **3. Las collocations iteran ~7.000 millones de frases** (`03_collocations.py`, `tokenizer.py`)
  Resuelto en la rama `weighted-phrases`: `Tokenizer.from_weighted_sents` + `weighted_phrases` cuentan
  cada frase única una vez sumando `n` y cargan los conteos en `Phrases`; falla (en vez de podar) si el
  vocab supera `max_vocab_size`. Verificado **idéntico** a `from_sents` (muestra de 20.003 specialties,
  suma n = 10 M): vocab, corpus_word_count, phrasegrams de los 3 niveles y tokenización.
  Tiempo en la muestra: 53,7 s → 0,4 s.
  `WeightedSentences` repite cada frase `n` veces y `Phrases` hace 3 pasadas
  (specialties: 13 M frases únicas, suma de `n` = 7.061 M).
  *Propuesta:* contar n-gramas una vez por frase única multiplicando por `n` y cargar esos conteos en
  el vocabulario de `Phrases`. Mismo resultado, de horas a minutos.

- [ ] **4. `job_titles.jl.gz` pesa 2,7 GB comprimido**
  Con `collocations_in_memory=true` (default), `03_collocations.py` lo descomprime entero y crea un
  `dict` por línea → muy probable falta de memoria. El punto 3 elimina el costo de las repeticiones,
  pero la carga en memoria sigue: si falta RAM, usar `collocations_in_memory=false` (streaming, ahora
  también ponderado).

## 🟠 Bugs que pueden colgar o romper scripts

- [ ] **5. `02_report_experiences.py:451`** usa `tasks_queue.join()`: se cuelga si falla un worker.
  La lógica de procesos está copiada en 4 archivos → moverla a un módulo común
  (`list_experience_files`, `get_chunks`, `wait_for_workers` / `collect_results`).
- [ ] **6. `fetcher.py:201-206`**: si la query no devuelve filas, `rows` no existe → `UnboundLocalError`.
  `get_jobtitles` usa `get_jobtitles_query`, que no existe.
- [ ] **7. `paths.py`**: `get_epoch_out_path` usa `model` (no definido, debería ser `model_path`) →
  `NameError`. Quedan los patrones viejos `work_experiences_*.jl.gz` (`FILENAME_RE`, `SMALL_FILENAME_RE`).
- [ ] **8. `paths.py`**: si falta `version` en `.env`, las rutas quedan `vNone/...` sin error.
- [ ] **9. `cloud_storage.cloud_path_exists`** usa `list_objects` (máx. 1.000 resultados) → puede dar
  falso negativo. Usar `head_object`.
- [ ] **10. `tokenizer.py:311-328`** (`tokenize_w_all_bigrams`) corta por subcadena, no por palabra
  (`"a"` coincide dentro de `"data"`), y el bucle interno recalcula siempre lo mismo. Hoy no se usa,
  pero `Tokenizer.tokenize()` depende de esta función.

## 🟡 Decisiones de datos a revisar

- [ ] **11.** Los cuantiles de empresa (`company_followers`, `company_employees`, `company_founded`)
  incluyen entradas de `education` → se mezclan universidades con empresas.
- [ ] **12. `admin_area_1_name`**: el filtro del percentil 99 sobre valores distintos es muy agresivo
  (quedarían decenas de regiones). Contar por `(country_name, admin_area_1_name)` y usar un umbral
  menor o un mínimo de apariciones.
- [ ] **13. `01_copy_experiences.py:278`** copia desde `.../inbound/vprueba/experiences`, fijo en el
  código. Confirmar que `vprueba` es la versión correcta.

## ⚪ Higiene del repo

- [x] **14.** El repo no tenía commits ni `.gitignore`, y `.env` tiene el token de Databricks.
  Resuelto: `.gitignore` (`.env`, `.venv/`, `__pycache__/`, `data/`, `*_partials/`, `*.log`, `.vscode/`)
  y primer commit `dbd2d19`, pusheado a `origin/main`.
- [ ] **15.** A `requirements.txt` le falta `pandas` (lo usan `build_quantiles.py` y `05_stats.py`).
- [ ] **16.** `report_experiences_partials/` ocupa 2,3 GB (134.524 archivos) de una corrida de `02`
  interrumpida el 18/11. Se puede borrar (`02` lo borra al arrancar).
- [ ] **17.** `tokenizer.py` llama a `nltk.download('stopwords')` en cada import (consulta a internet
  y mensajes `[nltk_data]`).

## Orden sugerido

~~14~~ → 1 + 3 (ambos obligan a regenerar collocations) → 2 → 5 a 10.

## Ya resuelto antes de este healthcheck

- `build_metadata.py`: `assert` de tipo en `clean_list`; se detiene todo si falla un worker
  (`wait_for_workers`); `clean_text` quita `&` inicial y descarta valores sin letras; barras de
  progreso con el nombre del field.
- `build_quantiles.py`: usaba el patrón viejo de archivos (0 archivos → `stats` vacío); ahora usa
  `part-*.json.gz`, falla si no encuentra archivos y se detiene si falla un worker (`collect_results`).
- `05_stats.py`: muestra la tabla de cuantiles completa al terminar.
