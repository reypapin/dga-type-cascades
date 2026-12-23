# Preregistro v3: test nuevo con familias nunca usadas

Fecha: 2026-12-11. Se congela con SHA-256 en `test_v3/protocol/FREEZE_V3.sha256` antes de correr cualquier detector sobre el conjunto completo de test v3.

## Motivo

Los revisores de IEEE LATAM (envío 11332) piden una evaluación sobre familias DGA nunca usadas, con el protocolo fijado antes de ver resultados. El test final de v2 ya se usó en CACIC y sus errores guiaron el diseño de C3 y de C5 a C10, por eso el paper lo presenta como reevaluación. Test v3 es la prueba independiente. Los dos tests se informan por separado y nunca se juntan.

## Qué se sabe de test v3 antes de correrlo

- Ningún detector ni sistema se corrió sobre test v3 antes de este protocolo.
- Para describir las familias se calculó, por grupo, la parte de dominios donde la regla de diccionario de C6 da cobertura ≥ 0,40 (`test_v3/checks/verify_test_v3_domains.txt`). La regla no usa modelos ni etiquetas de detección, pero esta cifra anticipa a qué experto manda C6 los dominios dudosos.
- Prueba de código (2026-12-11): los tres cuadernos corrieron dos veces, en dos sesiones nuevas, sobre las primeras 64 filas de test v3 en una T4, con salidas idénticas. Esas salidas se revisaron solo por formato, latencia y rango de las probabilidades (`test_v3/colab_smoke/`). Jev respondió 5 de esos dominios para comprobar la API (`test_v3/checks/jev_smoke/`). El análisis de este protocolo no se corrió sobre esas salidas.

## Datos

Construidos con `test_v3/scripts/build_test_v3_domains.py` y verificados con `test_v3/checks/verify_test_v3_domains.py`. Archivo `test_v3/data/test_v3_domains.csv`, SHA-256 `651727a826df938ab00ab5aec97965acdf029b084c6a00c211d1bed4a7b032ff`: 105 683 dominios, 4261 WL en 3 grupos, 51 422 NW en 31 grupos y 50 000 benignos.

**Fuentes.** DRIFT (Lee et al., DSN 2026; DGArchive 2017–2025, CC BY-NC-SA 3.0) y la API de DGArchive (2026-12-11) para MetaStealer v2 y v3, que no están en DRIFT. Se revisó la lista completa de DGArchive (164 familias, 2026-12-11) y el catálogo de Malpedia (`test_v3/checks/alias_check_malpedia.csv`).

**Grupos.** La unidad es el grupo: los nombres de un mismo linaje forman un grupo. Así se juntan g01 y recjs (un solo generador: comparten 390 etiquetas), m0yv y m0yvtdd, orchard y orchardgenesis, alien y errorfather (los dos derivan del código de Cerberus, según Malpedia), y metastealerv2 y metastealerv3 (misma malware, mismo estilo de palabras). MetaStealer v1 usa letras al azar y queda como grupo NW aparte.

- WL (3): chaes (261); g01_recjs (2000); metastealer_wl (2000).
- NW (31): abcbot (648); alien_errorfather (2000); allasenha (2000); amadey (336); carnavalheist (2000); coffeeloader (487); coper (2000); copperstealer (2000); darkshell (898); darkwatchman (2000); flashback (2000); flubot (2000); ftcode (2000); gazavat (2000); ghostweaver (2000); grandoreiro (2000); gspy (245); kingminer (2000); lechiket (300); m0yv (2000); mekotio (2000); metastealer_nw (2000); mintsloader (2000); n3cr0m0rph (2000); orchard (2000); phorpiex (1048); prometei (2000); pseudomanuscrypt (2000); tinyfluff (2000); vo1d (2000); zeroaccess (1460).

**Familias excluidas.** Alias o variantes de familias ya usadas: runforestrun, ud5, vobfus, sinowal, shadowpad, mydoomtid, mirainomi y ares. Datos no aptos: teleru (DGA benigna), toxicpanda (13 etiquetas), feodo (linaje dudoso), slotsoftrobot (software de apuestas), ud7 (DGA señuelo) y ud9 (basada en Mirai). Menos de 200 dominios: misfox, kfos, vipersoftx, xagent, chir, hesperbot y otras. No se descargaron runster, tuxbot, botking ni mltbackdoor (NW, 2025–2026). Las listas de DGA registradas (VexTrio, Double Helix) no son malware y no entran.

**Filtros** (coincidencia exacta, minúsculas, sin `www.`). Se quita todo dominio presente en `train_1M.csv`, en `train_wl.csv` (entrenamiento del modelo de [15]), en `legit.gz`, en gate1, en router_train o en el test final de v2. Se quitan los dominios DGA presentes en Tranco 8PNVV o JZ2VY, y los que aparecen en más de un grupo (fueron 0).

**Muestreo** (semilla 7). En cada grupo se toma un dominio al azar por etiqueta de la izquierda, porque varias familias repiten la misma etiqueta con distintos TLD. Luego se toman hasta 2000 etiquetas. Un grupo entra si tiene al menos 200.

**Benignos.** 50 000 dominios al azar (semilla 7) de la lista Tranco 8PNVV (creada 2026-12-10, 30 días, top 1M), sin los dominios excluidos.

**Advertencia.** En chaes y g01_recjs la etiqueta DGA es un subdominio de un servicio de DNS dinámico (por ejemplo `howqct.servebbs.com`). La regla de diccionario mira la etiqueta más larga, que a menudo es el nombre del servicio. La regla está congelada y no se cambia, pero el paper debe decirlo al leer esos grupos.

## Sistemas

Los 13 sistemas del paper, con la misma configuración congelada (`extension/config/frozen_v2.json` y `extension/config/posthoc_jev.json`); nada se elige sobre test v3.

| Paper | Sistema | Nombre interno en v2 |
|---|---|---|
| Logit, ModernBERT, DomURLs_BERT | detectores únicos, umbral 0,5 | Always* |
| C1 | promedio de los tres puntajes | EnsembleMean |
| C2 | cascada Logit → DomURLs-BERT, t = 0,80 | CascadeLogitDomURLs_t0.80 |
| C3 | cascada Logit → ModernBERT, t = 0,80 | Diag_CascadeLogitModernBERT_t0.80 |
| C4 | enrutador de CACIC, 5 semillas | Router |
| C5 | enrutador con costo por falso positivo (fp_weight = 2), 5 semillas | C1_fpr_router |
| C6 | cascada por tipo con regla de diccionario, τ = 0,40 | C2_type_cascade_rule |
| C7 | cascada por tipo con d1-3B, τ_dm = 0,35 | C3_type_cascade_dm |
| C8 | cascada por tipo con Jev, τ_jev = 0,25 | C3_type_cascade_jev |
| C9 | juez d1-3B de los dudosos, θ = 0,10 | C4_judge_dm |
| C10 | juez Jev de los dudosos, θ_jev = 0,30 | C4_judge_jev |

- Los enrutadores se reentrenan con `router_train` y las semillas 7, 17, 29, 43 y 61, con el mismo código de v2; con la semilla 7 dan en gate1 las mismas rutas que los archivos guardados que usa el cuaderno 3 (`test_v3/checks/router_joblib_vs_retrain.py`).
- Modelos de Hugging Face fijados por commit: Reynier/dga-logit `c028283`, Reynier/modernbert-dga-detector `d7e99db`, Reynier/dga-domurlsbert `e3069ab` (base bert-base-uncased `86b5e09`), LiquidAI/d1-3B `051bcc4` en float16. Jev: `typesafe/jev-1.14` por OpenRouter. Las mismas preguntas tipadas y el mismo orden de opciones que en v2.
- C8 y C10 se agregaron después de ver el test de v2; aquí se evalúan con valores fijados antes de test v3.
- **Extra:** el ModernBERT especializado en WL de [15] (Reynier/moe-wordlist-dga-models, `models/modernbert-wordlist-expert`, commit `8ac9589`), umbral 0,5, como detector único fuera de toda cascada. Es descriptivo y responde al revisor 1.
- Controles aleatorios emparejados por ruta para C2, C5, C6 y C7 (5 semillas), con las proporciones de ruta medidas en test v3, como en CACIC y v2.

**Reproducción comprobada (2026-12-11).** En la T4 de Colab de hoy, 1000 dominios de gate1 dan las mismas salidas que en julio: Logit idéntico, ModernBERT y DomURLs-BERT con diferencia máxima 1,3e-5 y ningún cambio de decisión. En 150 dominios dudosos, d1-3B difiere como máximo 0,008 y cambia 1 decisión con θ = 0,10 (`test_v3/checks/repro_gate1_colab_2026-12-11.txt`).

## Métricas

- F1, precisión, recall y FPR en global; recall en WL y en NW; recall por grupo; recall macro (media de los grupos: todos, WL y NW); latencia media por dominio, con el tiempo de lote como en v2; precisión ajustada a 1:100.
- Recall a FPR 0,1% y 1% con umbrales elegidos en gate1 (umbral más bajo cuya FPR en gate1 no pasa el objetivo). El puntaje es el p_DGA del experto elegido (C2 a C8) o la media de los tres (C1). C5 usa sus umbrales congelados por semilla. C9, C10 y el modelo de [15] no tienen un puntaje único con valores de desarrollo y no se informan aquí.
- C4 y C5 se informan como media de sus 5 semillas.

## Comparaciones preregistradas

Bootstrap pareado, 1000 réplicas, semilla 7, intervalo percentil del 95%. Una diferencia es clara si su intervalo no contiene el 0. No hay márgenes.

| Id | Comparación | Remuestreo |
|---|---|---|
| P1 | F1 de C6 menos C3 | dos etapas: grupos DGA y dominios benignos |
| P2 | FPR de C6 menos C3 | dominios benignos |
| P3 | recall macro NW de C6 menos C3 | los 31 grupos NW |
| P4 | recall de C6 menos C3 en cada grupo WL (3 intervalos) | dominios del grupo |
| P5 | F1 de C6 menos C2 | dos etapas |
| P6 | F1 de C6 menos cada detector único | dos etapas |
| P7 | F1 de C6 y de C7 menos cada semilla de su control aleatorio | dos etapas |

Descriptivo: todos los pares de los 13 sistemas y el modelo de [15] en F1; los dominios dudosos donde ModernBERT y DomURLs-BERT no coinciden; la frontera de Pareto de los 13 sistemas (F1 mayor, FPR menor, latencia menor).

## Cómo se leen los resultados

- El paper dice que C6 supera a C3 en F1 solo si P1 es claro y positivo. Si P1 no es claro, informa la diferencia con su intervalo, sin afirmar una mejora.
- P2 decide si la FPR de C6 difiere de la de C3.
- Con 3 grupos WL no se hace una afirmación general sobre familias WL. Cada resultado WL se lee grupo por grupo (P4).
- La ruta de C6 o de C7 aporta más que el azar solo si los 5 intervalos de P7 son claros y positivos.
- Si ninguna comparación es clara, el paper informa la frontera sin afirmar mejoras.
- La comparación entre el test de v2 y test v3 es descriptiva.

## Latencia de extremo a extremo

Cuaderno 3, descriptivo, sin pruebas: 1000 dominios al azar de test v3 (semilla 7), lotes de 1, 16 y 128, tres lotes de calentamiento y 5 repeticiones, en una T4. Se mide el camino completo de cada sistema: Logit, regla de diccionario (C6), rasgos y enrutador (C4 y C5, semilla 7), d1-3B (C7 y C9) y los expertos sobre los dominios enrutados. Se informan la media y el desvío entre repeticiones, y el tiempo por etapa. Jev (C8 y C10) es una API y su latencia, medida en la corrida de Jev, no se compara con la T4.

## Ejecución

1. Cuaderno 1 (expertos y modelo de [15]) en Colab T4. Escribe también la lista de dominios dudosos (confianza de Logit < 0,80).
2. Cuaderno 2 (d1-3B sobre los dudosos) en Colab T4, y Jev desde la PC con `test_v3/scripts/run_jev_v3.py`.
3. Cuaderno 3 (latencia) en Colab T4.
4. `test_v3/scripts/run_test_v3.py` corre una sola vez: antes verifica los SHA-256 de `FREEZE_V3.sha256` y el SHA-256 de los datos, y se niega a correr si ya existe su resumen.

El análisis se probó antes sobre gate1 (`--dry-run`): reproduce exactamente las 156 filas de métricas del ensayo de v2 y los valores de desarrollo de C8 y C10. También se probó con predicciones falsas sobre los dominios de test v3 (`--fake`). Todo cambio posterior a este protocolo se informa en el paper como desvío.
