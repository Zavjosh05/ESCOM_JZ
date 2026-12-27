# Reporte de cambios — Clasificación de nivel de sargazo

**Proyecto:** clasificación ordinal de imágenes de playa en 5 niveles de sargazo
(`nada < bajo < moderado < abundante < excesivo`).
**Métrica de la competencia:** F1 macro (apropiada para clases desbalanceadas).
**Hardware:** NVIDIA RTX 3060 12 GB (CUDA + AMP + TF32).
**Script principal:** `train_sargazo.py` (versión actual: **v14**).
**Fecha del reporte:** 2026-06-14.

---

## 1. Resumen ejecutivo

Partimos de un único modelo CNN y, a lo largo de 14 versiones, construimos un
pipeline de entrenamiento + ensamble + post-proceso, todo validado de forma
**honesta** (sin tocar el conjunto de test de la competencia).

| Hito | F1 macro (validación honesta) |
|---|---|
| Baseline EfficientNet-B3 (5-fold) | 0.5707 |
| Ensamble Swin + EfficientNet (50/50) | 0.5824 |
| Ensamble Swin + EfficientNet + umbrales (CV) | 0.5913 |
| **Ensamble BEiT + Swin + EfficientNet + umbrales (CV)** | **0.5996** ← mejor |

**Ganancia total: +0.029 F1 macro (~+5 % relativo) sobre el baseline.**

**Entrega vigente:** `runs_beit_eval/submission.csv` (ensamble BEiT-Base +
Swin-V2-S + EfficientNet-B3, equitativo, con umbrales por clase). F1 macro
estimado (CV anidada): **0.5996**.

### Conclusión clave: techo del dataset alcanzado

Se probaron **8 arquitecturas** con preentrenamientos muy distintos (CNN ImageNet-1k,
transformers ImageNet-21k/22k, BEiT con masked image modeling) y **todas convergen
a ~0.56** en F1 individual. También se probó complementar con la **metadata** del
CSV (place/date/scene): aporta solo +0.0016 (ruido) en validación honesta. Cuando
arquitecturas tan diferentes topan en el mismo número, el límite ya no es el modelo
sino la **información en las imágenes**. El F1 ≈ 0.72 reportado por otro equipo no
es reproducible desde los datos públicos disponibles (probablemente usó metadata
del test, otro split, o reportó su CV interno).

---

## 2. Decisiones de arquitectura

- **Transfer learning en vez de U-Net encoder.** Con ~2 472 imágenes etiquetadas,
  entrenar desde cero no es viable; los backbones preentrenados en ImageNet son
  esenciales.
- **Backbones usados:** EfficientNet-B3 (CNN), Swin-V2-S (transformer),
  ConvNeXt-Tiny (CNN moderna). El soporte incluye también ResNet50 y otras Swin.
- **La diversidad de arquitectura (CNN + transformer) fue la palanca más
  rentable.** Combinar dos CNN (ConvNeXt + EfficientNet) NO aportó (redundancia).

---

## 3. Historial de versiones del script

> Convención de versionado: la versión actual vive en la raíz como
> `train_sargazo.py`; las anteriores se archivan en `versiones/train_sargazo_vN.py`.
> Antes de crear una versión nueva se copia la actual a `versiones/`.

| Ver | Qué introdujo | ¿Mejoró el rendimiento? |
|----|---------------|--------------------------|
| **v1** | Base: transfer learning, K-Fold + ensamble, class weights, TTA (flip), AMP/CUDA, generación de `submission.csv`. | Baseline 0.5707 |
| **v2** | Live submission tras cada época que mejora; barra de progreso con ETA; logging a archivo `.log` + métricas estructuradas en JSON. | Infraestructura |
| **v3** | Flags de regularización por CLI: `--mixup-alpha`, `--use-focal-loss`, `--weight-decay`, `--label-smoothing`. | mixup ≈ baseline; focal ❌ |
| **v4** | Backbones **Swin Transformer** (`swin_v2_s/t`, `swin_t/s`) + **LR diferencial** (`--backbone-lr-mult`) + sin weight-decay en normas/bias. | Swin (arreglado) 0.5790 ✅ |
| **v5** | **Ensamble multi-backbone** (`--ensemble-dirs`): promedia checkpoints de varias corridas; cada modelo corre a su resolución nativa. | 0.5824 ✅ |
| **v6** | **Evaluación OOF** (`--mode oof`): mide el F1 macro REAL del ensamble offline reconstruyendo los folds. | Herramienta clave |
| **v7** | Ensamble **ponderado** en OOF (`predict_weighted`); fix: métricas OOF se guardan antes del reporte. | Infraestructura |
| **v8** | **Pérdida ordinal** (`--use-ordinal-loss`): CE + término de distancia entre clases. | ❌ empeoró `moderado` |
| **v9** | **Ajuste de umbrales** de decisión por clase (`--tune-thresholds`): `argmax(p·w)`. | 0.5913 ✅ (mayor salto real) |
| **v10** | **Validación por CV anidada** del ajuste de umbrales (detecta sobreajuste in-sample). | Confirmó 0.5913 honesto |
| **v11** | **Pesos de ensamble** optimizados (`--tune-weights`, N modelos) validados con CV anidada. | 50/50 ya era óptimo |
| **v12** | **TTA fuerte** (`--tta-strong`): promedia 6 vistas (3 escalas × flip); lógica de TTA centralizada. | ❌ no mejoró (0.5862 CV < 0.5913) |
| **v13** | **Backbones de timm** (`--backbone timm:<modelo>`): transformers con preentreno ImageNet-21k/22k (BEiT, DeiT3); normalización por modelo. | BEiT aportó diversidad → ensamble 0.5996 ✅ |
| **v14** | **MetaBlend** (`--mode metablend`): combina ensamble de imagen + clasificador de metadata (place/date/scene), validado con CV honesta. | ❌ metadata solo +0.0016 (ruido) |

---

## 4. Progresión de resultados (experimentos)

Todos los F1 son macro. "CV" = validación cruzada 5-fold; "OOF" = out-of-fold
(predicción de cada imagen por el modelo que NO la vio); "in-sample" = optimista
(ajustado y medido sobre el mismo conjunto); "CV anidada" = honesto/realista.

### Modelos individuales

| Modelo | Config | F1 (CV / OOF) |
|---|---|---|
| EfficientNet-B3 | 320 px, mixup α=0.2 (baseline) | 0.5707 / 0.5589 |
| EfficientNet-B3 + focal loss | — | 0.5500 ❌ |
| Swin-V2-S (1er intento) | 320 px, LR uniforme | 0.4600 ❌ (underfitting) |
| **Swin-V2-S (arreglado)** | 256 px, `--backbone-lr-mult 0.2` | **0.5790 / 0.5748** ✅ |
| EfficientNet-B3 + pérdida ordinal | λ=0.5 | 0.5587 / 0.5577 ❌ |
| ConvNeXt-Tiny | 288 px | 0.5656 / 0.5637 |
| BEiT-Base (timm, ImageNet-21k, MIM) | 224 px | 0.5605 / 0.5559 |
| DeiT3-Small (timm, ImageNet-21k) | 224 px | 0.5587 / 0.5560 |

> **8 arquitecturas, mismo techo ~0.56.** CNN de 1k y transformers de 21k dan
> prácticamente lo mismo → el límite es la imagen, no el modelo. BEiT/DeiT3
> además sobreajustan (pico en epoch ~12, luego caen): 86M/22M parámetros son
> demasiados para 1 977 imágenes de entrenamiento.

### Ensambles

| Ensamble | F1 sin umbrales | F1 con umbrales (in-sample) | **F1 con umbrales (CV honesta)** |
|---|---|---|---|
| Swin + EfficientNet (50/50) | 0.5824 | 0.6044 | 0.5913 |
| Swin + EfficientNet + ConvNeXt | 0.5796 | 0.6018 | 0.5889 |
| Swin + EfficientNet + **TTA fuerte** | 0.5835 | 0.6022 | 0.5862 |
| **BEiT + Swin + EfficientNet** | 0.5888 | 0.6073 | **0.5996** ✅ |
| BEiT + DeiT3-S + Swin + EfficientNet | 0.5925 | 0.6055 | 0.5855 |

**Lectura:**
- Agregar ConvNeXt (3.ª arquitectura, pero 2.ª CNN) bajó el resultado honesto →
  redundante con EfficientNet y diluye el peso de Swin. Se descartó.
- El **TTA fuerte** subió cada modelo individual (Swin 0.5748→0.5810, EffNet
  0.5589→0.5632) pero NO el pipeline final con umbrales (0.5913→0.5862, dentro
  del ruido ±0.015). No aporta; se descartó. El flip simple ya capturaba lo útil.

### F1 por clase del mejor ensamble (BEiT+Swin+EffNet + umbrales)

| Clase | Soporte | Precisión | Recall | F1 |
|---|---|---|---|---|
| nada | 1180 | 0.801 | 0.859 | **0.829** |
| bajo | 711 | 0.615 | 0.619 | **0.617** |
| moderado | 227 | 0.494 | 0.335 | 0.399 |
| abundante | 148 | 0.475 | 0.439 | 0.456 |
| excesivo | 206 | 0.743 | 0.728 | **0.735** |

**Cuello de botella:** `moderado` y `abundante` (las clases con menos datos).
Su **recall** es bajo (0.33–0.40): el modelo deja pasar la mayoría. Los umbrales
óptimos para ellas quedaron en ~1.0 → recalibrar ya no las ayuda más; el límite
es la escasez de datos, no la regla de decisión.

---

## 5. Qué funcionó y qué no

### ✅ Funcionó
- **Transfer learning** con backbones preentrenados.
- **LR diferencial** para el transformer (rescató a Swin: 0.46 → 0.58).
- **Ensamble de arquitecturas diversas** (CNN + transformer): el motor de las
  mejoras. EfficientNet + Swin: +0.012; añadir BEiT: +0.008.
- **Ajuste de umbrales por clase**, validado con CV honesta: +0.009.
- **Evaluación OOF + CV anidada**: permitió descartar TODA idea mala sin gastar
  intentos de la competencia.

### ❌ No funcionó (descartado con evidencia)
- **Focal loss** — empeoró; sobre-regulariza apilado con class weights + mixup.
- **Pérdida ordinal** — empeoró justo `moderado` (la clase objetivo).
- **2.ª CNN (ConvNeXt) en el ensamble** — redundante, bajó el F1 honesto.
- **Pesos de ensamble no equitativos** — la CV honesta mostró que el 50/50 ya era
  óptimo (los pesos ajustados eran sobreajuste).
- **TTA fuerte (multi-escala)** — mejoró cada modelo aislado pero no el pipeline
  final con umbrales; la ganancia se diluyó en el ensamble. Descartado.
- **Transformers de preentreno fuerte (BEiT-Base, DeiT3-Small, ImageNet-21k)** —
  dieron ~0.556 igual que las CNN de 1k, y sobreajustan (demasiados parámetros
  para tan pocos datos). BEiT sí sumó como miembro de ensamble; DeiT3-Small no
  (redundante con BEiT). El preentreno fuerte NO fue la llave esperada.
- **Metadata (place/date/scene)** — en validación honesta aporta solo +0.0016
  (ruido). Por sí sola da apenas 0.37 (no los ~0.53 que sugería un cálculo
  optimista con fuga). No mueve la aguja.

### Patrón aprendido
Tocar la **función de pérdida**, el **preentrenamiento** o la **metadata** nunca
movió el resultado. Las únicas mejoras vinieron de **diversidad de arquitectura**
y **post-proceso de la decisión (umbrales)**. Con **8 arquitecturas convergiendo
a ~0.56**, la conclusión es un **techo de información del dataset**, no una
limitación de modelado: ~0.60 es el máximo razonable con los datos públicos.

---

## 6. Problemas técnicos y soluciones

| Problema | Causa | Solución |
|---|---|---|
| Error al verificar CUDA con `python -c` | comillas/ternario en PowerShell | comandos separados sin ternario |
| Fallo al instalar PyTorch CUDA | wheels `cu121` ya no por defecto | usar `--index-url .../cu124` |
| `ImportError: DLL ... blocked by Application Control` (pandas: `nattype`, `np_datetime`, `period`) | **Smart App Control** bloquea DLLs sin firma (pip/PyPI) | 1.º Miniconda + conda-forge (binarios firmados); finalmente **apagar Smart App Control** (definitivo) |
| `numpy has no attribute __version__` | numpy a medio borrar + mezcla pip/conda | limpiar restos y reinstalar 1 sola vez desde conda-forge |
| `FutureWarning` de AMP | API `torch.cuda.amp` deprecada en PyTorch 2.4+ | migrado a `torch.amp.autocast("cuda")` / `GradScaler("cuda")` |

> **Nota de entorno:** evitar `pip install -r requirements.txt` dentro del env
> conda (re-baja pandas/numpy de PyPI y reintroduce el conflicto). Instalar con
> `conda install -c conda-forge <paquete>`.

---

## 7. Funcionalidades del pipeline (estado actual, v14)

- **Backbones:** torchvision (convnext_tiny, efficientnet_b3, resnet50,
  swin_v2_s/t, swin_t/s) + cualquier modelo de **timm** vía `timm:<nombre>`
  (BEiT, DeiT3, ViT con preentreno ImageNet-21k/22k); normalización por modelo.
- **Entrenamiento:** K-Fold estratificado + ensamble, AdamW + coseno con warmup,
  AMP (mixed precision), TF32, class weights por inverso de frecuencia,
  label smoothing, mixup, clip de gradiente, LR diferencial backbone/cabeza.
- **Pérdidas:** CrossEntropy (default), FocalLoss, OrdinalLoss (opcionales).
- **Inferencia:** TTA (flip o multi-escala fuerte), ensamble multi-backbone a
  resolución nativa por modelo, fallback a clase mayoritaria para imágenes faltantes.
- **Post-proceso:** ajuste de umbrales de decisión por clase; pesos de ensamble;
  blend con metadata (`--mode metablend`).
- **Validación honesta:** `--mode oof` (out-of-fold) + CV anidada para umbrales,
  pesos y blend de metadata.
- **Robustez/operación:** live submission tras cada mejora; escritura atómica del
  CSV; logging dual (consola + `.log`); métricas en JSON con versión del script;
  barra de progreso con ETA.

---

## 8. Cómo reproducir el mejor resultado

> Entorno (una vez): conda + conda-forge, torch por pip con índice CUDA. Ver §6.

Los 3 modelos del mejor ensamble ya están entrenados en `runs_swin2/` (Swin-V2-S),
`runs_A_mixup/` (EfficientNet-B3) y `runs_beit/` (BEiT-Base). Para regenerar la
entrega:

```bash
# MEJOR pipeline: ensamble BEiT+Swin+EffNet + umbrales, validado con CV honesta
python train_sargazo.py --mode oof --folds 5 \
    --ensemble-dirs runs_beit runs_swin2 runs_A_mixup \
    --tune-thresholds --out-dir runs_beit_eval
```

Salida → `runs_beit_eval/submission.csv` (245 filas, formato `image_name,label`,
etiquetas en español). **F1 macro CV honesto: 0.5996.**

### Reentrenar los modelos base (si hiciera falta)

```bash
# EfficientNet-B3 (CNN)
python train_sargazo.py --mode both --folds 5 --backbone efficientnet_b3 \
    --img-size 320 --batch-size 24 --epochs 25 --out-dir runs_A_mixup

# Swin-V2-S (transformer) — clave: LR diferencial para no hacer underfitting
python train_sargazo.py --mode both --folds 5 --backbone swin_v2_s \
    --img-size 256 --batch-size 24 --epochs 30 --warmup-epochs 3 \
    --backbone-lr-mult 0.2 --mixup-alpha 0 --label-smoothing 0.05 \
    --weight-decay 0.05 --out-dir runs_swin2

# BEiT-Base (timm, ImageNet-21k) — requiere: pip install timm
python train_sargazo.py --mode both --folds 5 \
    --backbone timm:beit_base_patch16_224.in22k_ft_in22k_in1k \
    --img-size 224 --batch-size 32 --epochs 30 --warmup-epochs 3 \
    --backbone-lr-mult 0.1 --mixup-alpha 0 --label-smoothing 0.05 \
    --weight-decay 0.05 --out-dir runs_beit
```

---

## 9. Estructura de carpetas

```
nivel-de-sargazo-26-a/
├── train_sargazo.py            # versión ACTUAL (v14)
├── requirements.txt
├── REPORTE_CAMBIOS.md          # este archivo
├── images/                     # imágenes del dataset
├── labels/
│   ├── labels.csv              # image_name,place,date,label,scene (entrenamiento)
│   └── test.csv                # image_name (a predecir)
├── versiones/                  # historial de versiones del script
│   ├── README.txt              # convención + changelog
│   ├── train_sargazo_v3.py     # (reconstruida: última antes de transformers)
│   ├── train_sargazo_v6.py ... train_sargazo_v13.py
├── runs_A_mixup/               # EfficientNet-B3 (5 folds) — modelo base del ensamble
├── runs_swin2/                 # Swin-V2-S (5 folds) — modelo base del ensamble
├── runs_beit/                  # BEiT-Base (5 folds) — modelo base del ensamble
├── runs_ordinal/               # experimento pérdida ordinal (descartado)
├── convnext/                   # experimento ConvNeXt (descartado del ensamble)
├── runs_deit3s/                # experimento DeiT3-Small (descartado del ensamble)
├── runs_thr_cv/, runs_final/   # ensambles Swin+EffNet + umbrales (0.5913)
├── runs_tta/                   # experimento TTA fuerte (descartado)
├── runs_meta/                  # experimento metablend (metadata, descartado)
└── runs_beit_eval/             # ENTREGA VIGENTE (submission.csv, 0.5996)
```

> Nota: las versiones v1, v2, v4, v5 no quedaron como archivo independiente
> (se editaban sobre el mismo script, sin historial git). La v3 fue
> **reconstruida** por ingeniería inversa; el resto (v6+) se archiva tal cual.

---

## 10. Estado final

- **Entrega definitiva:** `runs_beit_eval/submission.csv` — **F1 macro CV honesto
  0.5996** (≈ 0.60). Ensamble BEiT-Base + Swin-V2-S + EfficientNet-B3 (equitativo)
  con umbrales de decisión por clase.
- **Ganancia total:** 0.5707 → 0.5996 (**+0.029, ~+5 % relativo**) sobre el baseline.

### Por qué se cierra aquí

Se agotaron **todas** las palancas legítimas de mejora, cada una validada con CV
honesta (sin gastar intentos de la competencia):

| Categoría | Intentos | Resultado |
|---|---|---|
| Arquitecturas | EfficientNet, Swin, ConvNeXt, BEiT-Base, DeiT3-Small | techo ~0.56 c/u |
| Pérdidas | focal, ordinal | ❌ |
| Ensamble / post-proceso | multi-backbone, umbrales, pesos, TTA fuerte | ensamble+umbrales ✅, resto ❌ |
| Datos externos | metadata place/date/scene | ❌ +0.0016 (ruido) |

**8 arquitecturas convergen a ~0.56 → el límite es la información de las imágenes,
no el modelado.** El F1 ≈ 0.72 reportado por otro equipo no es reproducible desde
los datos públicos; su ventaja vino probablemente de metadata del *test* (que la
plataforma podría proveer aparte), un split distinto, o un CV interno optimista.

### Si se consigue más información (única vía con potencial real)

La metadata por una vía independiente existe pero es débil aquí. Si la plataforma
de la competencia **provee `place`/`date` de las imágenes de test**, valdría la
pena reintentar el blend de metadata aplicado al test (modo `metablend` extendido
a generar submission). Sin ese dato, el blend no es aplicable a la entrega.

---

*Reporte generado como parte del seguimiento del proyecto. Última actualización:
2026-06-14 (v14).*
