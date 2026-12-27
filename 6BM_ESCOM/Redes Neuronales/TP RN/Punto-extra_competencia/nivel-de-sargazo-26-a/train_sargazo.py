"""
Clasificacion de nivel de sargazo (5 clases: nada, bajo, moderado, abundante, excesivo).

Pipeline pensado para una NVIDIA RTX 3060 12 GB (CUDA + AMP + TF32):
  - Backbone preentrenado en ImageNet (ConvNeXt-Tiny por defecto, 288 px).
  - Split estratificado train/val, o K-Fold con ensemble si --folds > 1.
  - CrossEntropy con class weights + label smoothing (fuerte desbalance).
  - Augmentations fuertes: RandAugment, RandomErasing, ColorJitter, HFlip.
  - AdamW + scheduler coseno con warmup.
  - Mixed precision (AMP) y TF32 para Ampere.
  - Selecciona el mejor checkpoint por F1 macro en validacion.
  - Inferencia con TTA (horizontal flip) y ensemble entre folds si aplica.
  - Genera SIEMPRE submission.csv con el mismo orden y todas las filas de test.csv.

Defaults dimensionados para RTX 3060 12 GB:
  ConvNeXt-Tiny @ 288, batch 48 -> ~7-8 GB VRAM, queda margen para otros procesos.

Uso tipico (desde la carpeta del dataset):
    # Una pasada rapida (single model, ~20-30 min):
    python train_sargazo.py --mode both

    # Mejor desempeño: ensemble 5-fold (~2 h, suele subir varios puntos):
    python train_sargazo.py --mode both --folds 5 --epochs 25

    # Maximo desempeño (mas lento, ~3-4 h, usa ~10 GB VRAM):
    python train_sargazo.py --mode both --folds 5 --backbone efficientnet_b3 --img-size 320 --batch-size 24 --epochs 25

    # Solo predecir con los checkpoints ya entrenados:
    python train_sargazo.py --mode predict

================================  VERSION  ================================
VERSION ACTUAL: v16  (2026-06-14)

Las versiones anteriores se archivan en la carpeta ./versiones/ ; la actual
vive siempre aqui (en la raiz) hasta que se cree una nueva.
    v1  Base: transfer learning (ConvNeXt/EfficientNet/ResNet), K-Fold +
        ensemble, class weights, TTA, AMP/CUDA, submission CSV.
    v2  Live submission tras cada epoch que mejora, barra de progreso con
        ETA, logging a archivo (.log) + metricas estructuradas (JSON).
    v3  Flags de regularizacion: mixup, focal loss, weight-decay y
        label-smoothing configurables por CLI.
    v4  Backbones Swin Transformer (swin_v2_s/t, swin_t/s) + LR diferencial
        (--backbone-lr-mult) + sin weight-decay en normas/bias.
    v5  Ensamble multi-backbone (--ensemble-dirs): promedia checkpoints de
        varias corridas; cada modelo corre a su resolucion nativa.
    v6  Evaluacion OOF (--mode oof): mide el F1 macro REAL del ensamble
        offline reconstruyendo los folds, y busca el mejor peso entre 2 modelos.
    v7  Ensamble PONDERADO: --mode oof ahora genera submission.csv con el peso
        optimo hallado (predict_weighted). Fix: las metricas OOF se guardan antes
        del classification_report (en v6 un fallo del reporte borraba el peso).
    v8  Perdida ORDINAL (--use-ordinal-loss): CE + termino de distancia que
        penaliza mas los errores entre clases lejanas en el orden; apunta a
        mejorar moderado/abundante. Compatible con mixup, class weights y K-Fold.
    v9  Ajuste de UMBRALES de decision por clase (--tune-thresholds, con
        --mode oof): optimiza multiplicadores argmax(p*w) sobre las probabilidades
        OOF para maximizar F1 macro y los aplica al submission. No reentrena;
        ataca el desbalance subiendo recall de clases minoritarias.
    v10 Validacion del ajuste de umbrales por CV ANIDADA: ademas del F1 in-sample,
        reporta un F1 macro REALISTA (umbrales ajustados en K-1 folds, medidos en
        el fold held-out) para detectar si la ganancia es real o sobreajuste.
    v11 Pesos de ENSAMBLE optimizados (--tune-weights, N modelos por ascenso de
        coordenadas) y validados con CV anidada: solo se adoptan si mejoran en CV
        honesta sobre el equitativo. Combina con --tune-thresholds.
    v12 TTA FUERTE (--tta-strong): promedia 6 vistas (3 escalas x flip) en vez de 2.
        Logica de TTA centralizada en predict_probs_tta(). No reentrena; se valida
        con --mode oof. Mas lento (~3x inferencia).
    v13 Backbones de TIMM (--backbone timm:<modelo>): acceso a transformers con
        preentrenamiento ImageNet-21k/22k (BEiT, DeiT3, ViT...), muy superior al
        1k de torchvision en datasets chicos. Normalizacion correcta por modelo
        (resolve_norm). Motivado por el F1=0.72 reportado con BEiT-Small.
    v14 MetaBlend (--mode metablend): combina el ensamble de imagen con un
        clasificador de METADATA (place/date/scene del CSV) y mide con CV honesta
        si la senal tabular -independiente de la imagen- supera a la imagen sola.
        Motivado por que 8 arquitecturas convergen a ~0.56 (techo de la imagen).
    v15 Stochastic depth (--drop-path, solo timm): regularizador clave para
        transformers en datasets chicos. Ataca el sobreajuste de BEiT/DeiT3
        (pico en epoch ~12 + caida). Para barrido sistematico de hiperparametros.
    v16 Entrenamiento FULL-DATA (--full-data): entrena sobre el 100%% de las
        imagenes (sin reservar validacion) para los checkpoints de inferencia
        final; con --folds N genera N modelos con semillas distintas. Aprovecha
        el ~20%% que cada fold no ve. Validar aparte con --mode oof.
==========================================================================
"""

from __future__ import annotations

import argparse
import json
import math
import random
import re
import sys
import time
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from sklearn.metrics import classification_report, f1_score
from sklearn.model_selection import StratifiedKFold, train_test_split
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms
from torchvision.transforms import InterpolationMode
from tqdm import tqdm


# ----------------------------- Logging ------------------------------------- #

class Tee:
    """Escribe a varios streams a la vez (consola + archivo)."""
    def __init__(self, *streams):
        self.streams = streams

    def write(self, data):
        for s in self.streams:
            try:
                s.write(data)
                s.flush()
            except Exception:
                pass

    def flush(self):
        for s in self.streams:
            try:
                s.flush()
            except Exception:
                pass


def save_json(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False, default=str)


# Diccionario global donde acumulamos todas las metricas para guardarlas al final.
METRICS: dict = {"folds": []}

# ----------------------------- Config -------------------------------------- #

__version__ = "16"  # ver historial en el docstring / carpeta ./versiones/

CLASS_NAMES = ["nada", "bajo", "moderado", "abundante", "excesivo"]
NUM_CLASSES = len(CLASS_NAMES)
CLASS_TO_IDX = {c: i for i, c in enumerate(CLASS_NAMES)}
IDX_TO_CLASS = {i: c for c, i in CLASS_TO_IDX.items()}

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


def resolve_norm(backbone: str) -> tuple[list, list]:
    """mean/std de normalizacion segun el backbone (v13).

    Los modelos de timm declaran su propia normalizacion (ej. BEiT usa 0.5/0.5);
    usar la equivocada degrada el fine-tuning. Para torchvision, ImageNet estandar.
    """
    if backbone and backbone.lower().startswith("timm:"):
        try:
            import timm
            cfg = timm.get_pretrained_cfg(backbone.split(":", 1)[1])
            return list(cfg.mean), list(cfg.std)
        except Exception:
            pass  # si timm no esta o el nombre falla, cae a ImageNet estandar
    return IMAGENET_MEAN, IMAGENET_STD


@dataclass
class Config:
    data_root: Path
    images_dir: Path
    labels_csv: Path
    test_csv: Path
    out_dir: Path
    backbone: str = "convnext_tiny"
    img_size: int = 288
    batch_size: int = 48
    epochs: int = 30
    lr: float = 3e-4
    weight_decay: float = 0.1            # subido de 0.05 (combatir overfitting)
    warmup_epochs: int = 2
    label_smoothing: float = 0.15        # subido de 0.1 (mas regularizacion)
    val_ratio: float = 0.15
    seed: int = 42
    num_workers: int = 2
    tta: bool = True
    tta_strong: bool = False             # TTA fuerte: multi-escala x flip (v12)
    folds: int = 1                       # 1 = train/val simple; >=2 = K-Fold + ensemble
    live_submission: bool = True         # Regenerar submission.csv cuando un fold mejora
    mixup_alpha: float = 0.2             # 0 = sin mixup; 0.2 = recomendado
    drop_path: float = 0.0               # stochastic depth (solo timm); 0.1-0.3 regulariza transformers
    full_data: bool = False              # entrena sobre el 100% de los datos (sin val), para inferencia final
    use_focal_loss: bool = False         # False = CrossEntropy; True = FocalLoss
    focal_gamma: float = 2.0             # gamma de focal loss (si use_focal_loss=True)
    use_ordinal_loss: bool = False       # True = CE + distancia ordinal (v8)
    ordinal_lambda: float = 0.5          # peso del termino ordinal (si use_ordinal_loss)
    backbone_lr_mult: float = 1.0        # LR del backbone = lr * este factor.
                                         # 1.0 = CNN (convnext/efficientnet).
                                         # ~0.1-0.25 = transformers (swin/vit).


# ----------------------------- Reproducibilidad ---------------------------- #

def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def setup_cuda() -> torch.device:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True
        # TF32 acelera Ampere (RTX 30xx) sin perdida visible
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        print(f"[INFO] GPU: {torch.cuda.get_device_name(0)} "
              f"({torch.cuda.get_device_properties(0).total_memory / 1024**3:.1f} GB)")
    else:
        print("[WARN] No se detecto CUDA, entrenando en CPU (sera muy lento).")
    return device


# ----------------------------- Dataset ------------------------------------- #

class SargazoDataset(Dataset):
    def __init__(self, df: pd.DataFrame, images_dir: Path, transform, has_labels: bool = True):
        self.df = df.reset_index(drop=True)
        self.images_dir = images_dir
        self.transform = transform
        self.has_labels = has_labels

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int):
        row = self.df.iloc[idx]
        path = self.images_dir / row["image_name"]
        img = Image.open(path).convert("RGB")
        img = self.transform(img)
        if self.has_labels:
            return img, int(row["label_idx"])
        return img, row["image_name"]


def build_transforms(img_size: int, mean: list | None = None, std: list | None = None):
    mean = mean or IMAGENET_MEAN
    std = std or IMAGENET_STD
    train_tf = transforms.Compose([
        transforms.Resize(int(img_size * 1.15), interpolation=InterpolationMode.BICUBIC),
        transforms.RandomResizedCrop(img_size, scale=(0.7, 1.0), ratio=(0.85, 1.18),
                                     interpolation=InterpolationMode.BICUBIC),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.ColorJitter(brightness=0.25, contrast=0.25, saturation=0.25, hue=0.05),
        transforms.RandAugment(num_ops=2, magnitude=9),
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
        transforms.RandomErasing(p=0.25, scale=(0.02, 0.2)),
    ])
    eval_tf = transforms.Compose([
        transforms.Resize(int(img_size * 1.15), interpolation=InterpolationMode.BICUBIC),
        transforms.CenterCrop(img_size),
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
    ])
    tta_flip_tf = transforms.Compose([
        transforms.Resize(int(img_size * 1.15), interpolation=InterpolationMode.BICUBIC),
        transforms.CenterCrop(img_size),
        transforms.RandomHorizontalFlip(p=1.0),
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
    ])
    return train_tf, eval_tf, tta_flip_tf


def _eval_view(resize_to: int, crop: int, flip: bool,
               mean: list | None = None, std: list | None = None):
    """Una vista deterministica de evaluacion (resize -> center-crop -> opcional flip)."""
    ops = [
        transforms.Resize(resize_to, interpolation=InterpolationMode.BICUBIC),
        transforms.CenterCrop(crop),
    ]
    if flip:
        ops.append(transforms.RandomHorizontalFlip(p=1.0))
    ops += [transforms.ToTensor(),
            transforms.Normalize(mean or IMAGENET_MEAN, std or IMAGENET_STD)]
    return transforms.Compose(ops)


def build_tta_transforms(img_size: int, strong: bool = False,
                         mean: list | None = None, std: list | None = None) -> list:
    """Lista de transforms de TTA cuyas predicciones se promedian (v12).

    - normal (cfg.tta): 2 vistas -> center-crop + su flip horizontal.
    - strong (cfg.tta_strong): 6 vistas -> 3 escalas x {original, flip}.
      Las escalas usan distinto margen de resize antes del center-crop, asi el
      modelo "ve" el objeto a 3 zooms; promediar vistas reduce varianza y suele
      subir un poco el F1 sin reentrenar. Mas lento (~3x la inferencia).
    """
    if not strong:
        return [_eval_view(int(img_size * 1.15), img_size, False, mean, std),
                _eval_view(int(img_size * 1.15), img_size, True, mean, std)]
    views = []
    for margin in (1.05, 1.15, 1.30):           # 3 escalas (zoom in -> zoom out)
        for flip in (False, True):              # x2 (original + flip)
            views.append(_eval_view(int(img_size * margin), img_size, flip, mean, std))
    return views


def predict_probs_tta(model: nn.Module, df: pd.DataFrame, cfg: Config,
                      device: torch.device, img_size: int,
                      backbone: str = "") -> np.ndarray:
    """Predice promediando sobre las vistas de TTA segun la config.

    Sin TTA: 1 vista (center-crop). Con cfg.tta: flip. Con cfg.tta_strong: multi-escala.
    Centraliza la logica que antes estaba duplicada en predict()/OOF/predict_weighted.
    backbone: para resolver la normalizacion correcta (timm trae la suya).
    """
    mean, std = resolve_norm(backbone or cfg.backbone)
    _, eval_tf, _ = build_transforms(img_size, mean, std)
    if not cfg.tta:
        return predict_probs(model, df, cfg, device, eval_tf)
    views = build_tta_transforms(img_size, strong=cfg.tta_strong, mean=mean, std=std)
    acc = None
    for tf in views:
        p = predict_probs(model, df, cfg, device, tf)
        acc = p if acc is None else acc + p
    return acc / len(views)


# ----------------------------- Modelo -------------------------------------- #

def build_model(backbone: str, num_classes: int, drop_path: float = 0.0) -> nn.Module:
    backbone = backbone.lower()
    # --- Backbones de timm (v13): "timm:<nombre>" ---
    # Acceso a modelos con preentrenamiento FUERTE (ImageNet-21k/22k, BEiT con
    # masked image modeling, DeiT3, etc.). En datasets chicos, la calidad del
    # preentrenamiento domina: estos suelen superar a los de torchvision (1k).
    if backbone.startswith("timm:"):
        try:
            import timm
        except ImportError as e:
            raise ImportError(
                "Los backbones 'timm:*' requieren la libreria timm. "
                "Instalala con:  pip install timm") from e
        # drop_path (stochastic depth): regularizador clave para transformers en
        # datasets chicos. 0.1-0.3 reduce el sobreajuste que vimos en BEiT/DeiT3.
        kw = {}
        if drop_path > 0:
            kw["drop_path_rate"] = drop_path
        m = timm.create_model(backbone.split(":", 1)[1], pretrained=True,
                              num_classes=num_classes, **kw)
        return m
    if backbone == "convnext_tiny":
        m = models.convnext_tiny(weights=models.ConvNeXt_Tiny_Weights.IMAGENET1K_V1)
        in_features = m.classifier[2].in_features
        m.classifier[2] = nn.Linear(in_features, num_classes)
        return m
    if backbone == "efficientnet_b3":
        m = models.efficientnet_b3(weights=models.EfficientNet_B3_Weights.IMAGENET1K_V1)
        in_features = m.classifier[1].in_features
        m.classifier[1] = nn.Linear(in_features, num_classes)
        return m
    if backbone == "resnet50":
        m = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V2)
        m.fc = nn.Linear(m.fc.in_features, num_classes)
        return m
    # --- Vision Transformers (Swin) ---
    # La cabeza de clasificacion en torchvision Swin es m.head (un nn.Linear).
    # Swin usa atencion por ventanas y hace padding interno, asi que acepta
    # cualquier img-size multiplo de 32 (320, 384, etc.). Los pesos V2 fueron
    # preentrenados a 256; fine-tunear a 320/384 funciona bien.
    if backbone == "swin_v2_s":
        m = models.swin_v2_s(weights=models.Swin_V2_S_Weights.IMAGENET1K_V1)
        m.head = nn.Linear(m.head.in_features, num_classes)
        return m
    if backbone == "swin_v2_t":
        m = models.swin_v2_t(weights=models.Swin_V2_T_Weights.IMAGENET1K_V1)
        m.head = nn.Linear(m.head.in_features, num_classes)
        return m
    if backbone == "swin_t":
        m = models.swin_t(weights=models.Swin_T_Weights.IMAGENET1K_V1)
        m.head = nn.Linear(m.head.in_features, num_classes)
        return m
    if backbone == "swin_s":
        m = models.swin_s(weights=models.Swin_S_Weights.IMAGENET1K_V1)
        m.head = nn.Linear(m.head.in_features, num_classes)
        return m
    raise ValueError(f"Backbone no soportado: {backbone}")


def build_param_groups(model: nn.Module, base_wd: float, backbone_lr_mult: float) -> list[dict]:
    """Crea grupos de parametros para el optimizer (receta de fine-tuning):

    1. Separa la CABEZA (recien inicializada: classifier/fc/head) del BACKBONE
       preentrenado, dando al backbone un LR menor via 'lr_mult'. Esto es clave
       para transformers (swin/vit), que se desestabilizan con LR alto en el cuerpo.
    2. No aplica weight decay a parametros 1-D (normas y bias), practica estandar
       que mejora la generalizacion.

    Cada grupo lleva 'lr_mult'; el loop de entrenamiento hace lr_grupo = lr * lr_mult,
    asi el scheduler coseno sigue controlando el LR global.
    """
    head_keys = ("classifier", "fc", "head")
    groups = {
        "bb_decay":   {"params": [], "weight_decay": base_wd, "lr_mult": backbone_lr_mult},
        "bb_nodecay": {"params": [], "weight_decay": 0.0,     "lr_mult": backbone_lr_mult},
        "hd_decay":   {"params": [], "weight_decay": base_wd, "lr_mult": 1.0},
        "hd_nodecay": {"params": [], "weight_decay": 0.0,     "lr_mult": 1.0},
    }
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        is_head = any(k in name for k in head_keys)
        no_decay = p.ndim <= 1 or name.endswith(".bias")  # normas y bias
        key = ("hd" if is_head else "bb") + ("_nodecay" if no_decay else "_decay")
        groups[key]["params"].append(p)
    return [g for g in groups.values() if g["params"]]


# ----------------------------- Scheduler ----------------------------------- #

def cosine_warmup_lr(step: int, total_steps: int, warmup_steps: int, base_lr: float,
                     min_lr: float = 1e-6) -> float:
    if step < warmup_steps:
        return base_lr * (step + 1) / max(1, warmup_steps)
    progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
    return min_lr + 0.5 * (base_lr - min_lr) * (1 + math.cos(math.pi * progress))


# ----------------------------- Loss / Mixup -------------------------------- #

class FocalLoss(nn.Module):
    """Focal Loss con soporte para class weights y label smoothing.

    Igual interfaz que nn.CrossEntropyLoss: forward(logits, target_int).
    Util para clases dificiles (moderado/abundante en este problema).
    Referencia: Lin et al., "Focal Loss for Dense Object Detection" (2017).
    """

    def __init__(self, gamma: float = 2.0, weight: torch.Tensor | None = None,
                 label_smoothing: float = 0.0):
        super().__init__()
        self.gamma = gamma
        self.weight = weight
        self.label_smoothing = label_smoothing

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        n_classes = logits.size(-1)
        log_probs = F.log_softmax(logits, dim=-1)            # [B, C]
        probs = log_probs.exp()

        # Target con label smoothing (soft one-hot)
        with torch.no_grad():
            target_oh = torch.zeros_like(log_probs).scatter_(1, target.unsqueeze(1), 1.0)
            if self.label_smoothing > 0:
                target_oh = target_oh * (1.0 - self.label_smoothing) \
                            + self.label_smoothing / n_classes

        # Modulador focal: (1 - p_t)^gamma
        focal = (1.0 - probs).clamp(min=1e-7) ** self.gamma   # [B, C]

        loss = -target_oh * focal * log_probs                # [B, C]
        if self.weight is not None:
            loss = loss * self.weight.unsqueeze(0)            # broadcast [1, C]
        loss = loss.sum(dim=-1)                               # [B]
        return loss.mean()


class OrdinalLoss(nn.Module):
    """CrossEntropy + termino de distancia ORDINAL (v8).

    Las clases tienen orden natural: nada < bajo < moderado < abundante < excesivo.
    Una CrossEntropy normal trata todos los errores igual (confundir nada con
    excesivo "cuesta" lo mismo que confundir moderado con abundante). Esta perdida
    añade un termino que penaliza el error segun la DISTANCIA en el orden:

        loss = CE(logits, target)  +  lambda * E_p[(i - target)^2] / (C-1)^2

    donde E_p[(i-target)^2] = sum_i softmax(logits)_i * (i - target)^2 es la
    distancia esperada al cuadrado entre la prediccion (en probabilidad) y la
    clase real. Al minimizarla, la masa de probabilidad se concentra CERCA de la
    clase verdadera -> ayuda a las clases intermedias (moderado/abundante), que
    son el cuello de botella, sin desarmar lo que ya funciona en las extremas.

    Mantiene la interfaz de nn.CrossEntropyLoss: forward(logits, target_int),
    asi que es compatible con mixup_criterion() y con evaluate().
    Soporta class weights y label_smoothing (van dentro de la parte CE).
    """

    def __init__(self, num_classes: int, weight: torch.Tensor | None = None,
                 label_smoothing: float = 0.0, ordinal_lambda: float = 0.5):
        super().__init__()
        self.ce = nn.CrossEntropyLoss(weight=weight, label_smoothing=label_smoothing)
        self.num_classes = num_classes
        self.ordinal_lambda = ordinal_lambda

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        ce = self.ce(logits, target)
        probs = F.softmax(logits, dim=-1)                              # [B, C]
        idx = torch.arange(self.num_classes, device=logits.device, dtype=probs.dtype)
        diff2 = (idx.unsqueeze(0) - target.unsqueeze(1).to(probs.dtype)) ** 2  # [B, C]
        dist = (probs * diff2).sum(dim=-1)                             # [B]
        denom = max(1, (self.num_classes - 1) ** 2)                   # normaliza a ~[0,1]
        return ce + self.ordinal_lambda * (dist / denom).mean()


def mixup_data(x: torch.Tensor, y: torch.Tensor, alpha: float, device: torch.device):
    """Genera un par mezclado para mixup. Devuelve (x_mix, y_a, y_b, lam).

    Si alpha <= 0, no mezcla y devuelve los datos originales.
    """
    if alpha <= 0:
        return x, y, y, 1.0
    lam = float(np.random.beta(alpha, alpha))
    lam = max(lam, 1.0 - lam)  # estabiliza: usa siempre el lado mayoritario
    idx = torch.randperm(x.size(0), device=device)
    mixed_x = lam * x + (1.0 - lam) * x[idx]
    y_a, y_b = y, y[idx]
    return mixed_x, y_a, y_b, lam


def mixup_criterion(criterion: nn.Module, logits: torch.Tensor,
                    y_a: torch.Tensor, y_b: torch.Tensor, lam: float) -> torch.Tensor:
    """Combina dos perdidas con coeficientes mixup. Funciona con CE y FocalLoss."""
    if lam >= 1.0:
        return criterion(logits, y_a)
    return lam * criterion(logits, y_a) + (1.0 - lam) * criterion(logits, y_b)


# ----------------------------- Datos --------------------------------------- #

def load_labels(cfg: Config) -> pd.DataFrame:
    df = pd.read_csv(cfg.labels_csv)
    df = df[df["label"].isin(CLASS_NAMES)].copy()
    df["label_idx"] = df["label"].map(CLASS_TO_IDX)
    df = df[df["image_name"].apply(lambda n: (cfg.images_dir / n).exists())].reset_index(drop=True)
    return df


def make_class_weights(labels: np.ndarray, num_classes: int) -> torch.Tensor:
    counts = np.bincount(labels, minlength=num_classes).astype(np.float32)
    counts[counts == 0] = 1.0
    weights = counts.sum() / (num_classes * counts)
    weights = weights / weights.mean()
    return torch.tensor(weights, dtype=torch.float32)


# ----------------------------- Entrenamiento ------------------------------- #

def evaluate(model: nn.Module, loader: DataLoader, device: torch.device,
             criterion: nn.Module):
    model.eval()
    loss_sum, n = 0.0, 0
    all_preds, all_targets = [], []
    with torch.no_grad():
        for imgs, targets in loader:
            imgs = imgs.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)
            with torch.amp.autocast("cuda", enabled=device.type == "cuda"):
                logits = model(imgs)
                loss = criterion(logits, targets)
            loss_sum += loss.item() * imgs.size(0)
            n += imgs.size(0)
            all_preds.append(logits.argmax(dim=1).cpu().numpy())
            all_targets.append(targets.cpu().numpy())
    all_preds = np.concatenate(all_preds)
    all_targets = np.concatenate(all_targets)
    acc = float((all_preds == all_targets).mean())
    f1m = f1_score(all_targets, all_preds, average="macro", zero_division=0)
    return loss_sum / max(1, n), acc, f1m, all_preds, all_targets


def train_one_fold(cfg: Config, train_df: pd.DataFrame, val_df: pd.DataFrame,
                   device: torch.device, ckpt_path: Path, fold_id: str = "single",
                   completed_ckpts: list[Path] | None = None) -> dict:
    """Entrena un fold y devuelve un dict con todas las metricas relevantes.

    completed_ckpts: checkpoints de folds ya terminados; se usan junto al checkpoint
    actual cuando un epoch mejora para regenerar submission.csv (live submission).
    """
    completed_ckpts = list(completed_ckpts or [])
    # full_data (v16): val_df=None -> entrena sobre TODOS los datos, sin validacion.
    # Util para los checkpoints de inferencia FINAL: aprovechan el ~20% que cada
    # fold normalmente no ve. No hay seleccion por mejor epoch (no hay val): se
    # guarda el modelo de la ULTIMA epoca.
    full_data = val_df is None
    norm_mean, norm_std = resolve_norm(cfg.backbone)
    train_tf, eval_tf, _ = build_transforms(cfg.img_size, norm_mean, norm_std)
    train_ds = SargazoDataset(train_df, cfg.images_dir, train_tf, has_labels=True)

    pin = device.type == "cuda"
    train_loader = DataLoader(train_ds, batch_size=cfg.batch_size, shuffle=True,
                              num_workers=cfg.num_workers, pin_memory=pin, drop_last=True,
                              persistent_workers=cfg.num_workers > 0)
    val_loader = None
    if not full_data:
        val_ds = SargazoDataset(val_df, cfg.images_dir, eval_tf, has_labels=True)
        val_loader = DataLoader(val_ds, batch_size=cfg.batch_size, shuffle=False,
                                num_workers=cfg.num_workers, pin_memory=pin,
                                persistent_workers=cfg.num_workers > 0)

    model = build_model(cfg.backbone, NUM_CLASSES, drop_path=cfg.drop_path).to(device)
    class_weights = make_class_weights(train_df["label_idx"].to_numpy(), NUM_CLASSES).to(device)
    cw_list = class_weights.cpu().numpy().round(4).tolist()
    print(f"  pesos por clase: {cw_list}")

    # Eleccion de la perdida segun el flag (prioridad: ordinal > focal > CE)
    if cfg.use_ordinal_loss:
        criterion = OrdinalLoss(num_classes=NUM_CLASSES, weight=class_weights,
                                label_smoothing=cfg.label_smoothing,
                                ordinal_lambda=cfg.ordinal_lambda)
        loss_name = f"OrdinalLoss(lambda={cfg.ordinal_lambda})"
    elif cfg.use_focal_loss:
        criterion = FocalLoss(gamma=cfg.focal_gamma, weight=class_weights,
                              label_smoothing=cfg.label_smoothing)
        loss_name = f"FocalLoss(gamma={cfg.focal_gamma})"
    else:
        criterion = nn.CrossEntropyLoss(weight=class_weights,
                                        label_smoothing=cfg.label_smoothing)
        loss_name = "CrossEntropyLoss"
    print(f"  loss={loss_name}  label_smoothing={cfg.label_smoothing}  "
          f"weight_decay={cfg.weight_decay}  mixup_alpha={cfg.mixup_alpha}")

    param_groups = build_param_groups(model, cfg.weight_decay, cfg.backbone_lr_mult)
    optimizer = torch.optim.AdamW(param_groups, lr=cfg.lr, weight_decay=cfg.weight_decay)
    if cfg.backbone_lr_mult != 1.0:
        print(f"  LR diferencial: backbone x{cfg.backbone_lr_mult} | cabeza x1.0  "
              f"(no weight-decay en normas/bias)")
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")

    steps_per_epoch = max(1, len(train_loader))
    total_steps = steps_per_epoch * cfg.epochs
    warmup_steps = steps_per_epoch * cfg.warmup_epochs
    best_f1, best_epoch, global_step = -1.0, 0, 0
    epoch_history: list[dict] = []
    fold_start = time.time()

    for epoch in range(1, cfg.epochs + 1):
        model.train()
        running_loss, seen = 0.0, 0
        epoch_start = time.time()

        # Barra de progreso con ETA por epoch (sale solo a la consola real,
        # no al log file, asi el .log queda limpio).
        pbar = tqdm(
            train_loader,
            desc=f"  [Fold {fold_id} Ep {epoch:02d}/{cfg.epochs}]",
            leave=False,
            file=sys.__stdout__,
            dynamic_ncols=True,
            unit="batch",
        )

        for imgs, targets in pbar:
            lr = cosine_warmup_lr(global_step, total_steps, warmup_steps, cfg.lr)
            for g in optimizer.param_groups:
                g["lr"] = lr * g.get("lr_mult", 1.0)

            imgs = imgs.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)

            # Mixup: mezcla pares de imagenes y labels (no-op si alpha <= 0)
            mixed_imgs, y_a, y_b, lam = mixup_data(imgs, targets, cfg.mixup_alpha, device)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=device.type == "cuda"):
                logits = model(mixed_imgs)
                loss = mixup_criterion(criterion, logits, y_a, y_b, lam)

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            scaler.step(optimizer)
            scaler.update()

            running_loss += loss.item() * imgs.size(0)
            seen += imgs.size(0)
            global_step += 1

            # Actualizar metricas live en la barra cada 5 batches
            if global_step % 5 == 0:
                pbar.set_postfix(loss=f"{running_loss / max(1, seen):.4f}",
                                 lr=f"{lr:.2e}")

        pbar.close()

        train_loss = running_loss / max(1, seen)
        cur_lr = max(g["lr"] for g in optimizer.param_groups)  # LR base (cabeza)
        if full_data:
            val_loss, val_acc, val_f1 = float("nan"), float("nan"), float("nan")
        else:
            val_loss, val_acc, val_f1, _, _ = evaluate(model, val_loader, device, criterion)

        # Tiempos: cuanto tardo esta epoch + ETA del fold
        epoch_secs = time.time() - epoch_start
        fold_elapsed = time.time() - fold_start
        avg_epoch = fold_elapsed / epoch
        eta_fold_secs = avg_epoch * (cfg.epochs - epoch)

        vtxt = "val=N/A (full-data)" if full_data else \
               f"val_loss={val_loss:.4f}  val_acc={val_acc:.4f}  val_f1m={val_f1:.4f}"
        print(f"  [Epoch {epoch:02d}/{cfg.epochs}] lr={cur_lr:.2e}  "
              f"train_loss={train_loss:.4f}  {vtxt}  "
              f"t_epoch={epoch_secs:.0f}s  ETA_fold={eta_fold_secs/60:.1f}m")

        epoch_history.append({
            "epoch": epoch, "lr": cur_lr, "train_loss": float(train_loss),
            "val_loss": float(val_loss), "val_acc": float(val_acc),
            "val_f1_macro": float(val_f1), "epoch_secs": float(epoch_secs),
        })

        # full_data: sin validacion -> guarda SIEMPRE (el de la ultima epoca queda).
        # con validacion: guarda solo cuando mejora el F1 macro.
        if full_data or val_f1 > best_f1:
            best_f1 = val_f1 if not full_data else float("nan")
            best_epoch = epoch
            torch.save({
                "model_state": model.state_dict(),
                "backbone": cfg.backbone,
                "img_size": cfg.img_size,
                "class_names": CLASS_NAMES,
                "val_f1_macro": best_f1,
                "epoch": epoch,
            }, ckpt_path)
            if full_data:
                print(f"    -> checkpoint epoca {epoch} guardado en {ckpt_path.name}")
            else:
                print(f"    -> mejor F1 macro={best_f1:.4f}  guardado en {ckpt_path.name}")

            # LIVE SUBMISSION: regenerar submission.csv usando los folds completados
            # + el checkpoint que acaba de mejorar. Si matas el proceso ahora,
            # ya tienes una entrega valida.
            if cfg.live_submission:
                t0 = time.time()
                try:
                    predict(cfg, device, completed_ckpts + [ckpt_path],
                            verbose=False, write_probs=False, update_metrics=False)
                    print(f"    -> submission.csv actualizado (live, "
                          f"{len(completed_ckpts) + 1} ckpts, "
                          f"{time.time() - t0:.1f}s)")
                except Exception as e:
                    print(f"    [WARN] live submission fallo: {e}")

    # full_data: no hay validacion -> no hay reporte; devolvemos lo minimo.
    if full_data:
        print(f"  [full-data] entrenado sobre {len(train_df)} imagenes (sin validacion). "
              f"Checkpoint = ultima epoca ({cfg.epochs}).")
        return {
            "fold_id": fold_id,
            "best_epoch": cfg.epochs,
            "best_val_f1_macro": float("nan"),
            "best_val_acc": float("nan"),
            "class_weights": cw_list,
            "epoch_history": epoch_history,
            "classification_report": None,
            "checkpoint": ckpt_path.name,
            "full_data": True,
        }

    # Reporte con el mejor checkpoint
    ckpt = torch.load(ckpt_path, map_location=device)
    model.load_state_dict(ckpt["model_state"])
    _, val_acc, val_f1, preds, targets = evaluate(model, val_loader, device, criterion)
    report_txt = classification_report(targets, preds, target_names=CLASS_NAMES,
                                       zero_division=0, digits=4)
    report_dict = classification_report(targets, preds, target_names=CLASS_NAMES,
                                        zero_division=0, output_dict=True)
    print("  Reporte (val, mejor checkpoint):")
    print(report_txt)

    # Tambien guardamos el reporte como archivo de texto independiente
    report_path = cfg.out_dir / f"classification_report_{fold_id}.txt"
    with report_path.open("w", encoding="utf-8") as f:
        f.write(f"Fold: {fold_id}\n")
        f.write(f"Best epoch: {best_epoch}\n")
        f.write(f"Best F1 macro: {best_f1:.4f}\n")
        f.write(f"Val accuracy: {val_acc:.4f}\n\n")
        f.write(report_txt)

    return {
        "fold_id": fold_id,
        "best_epoch": best_epoch,
        "best_val_f1_macro": float(best_f1),
        "best_val_acc": float(val_acc),
        "class_weights": cw_list,
        "epoch_history": epoch_history,
        "classification_report": report_dict,
        "checkpoint": ckpt_path.name,
    }


def train(cfg: Config, device: torch.device) -> list[Path]:
    df = load_labels(cfg)
    print(f"[INFO] Total etiquetas validas: {len(df)}")
    print("[INFO] Distribucion de clases:")
    print(df["label"].value_counts().reindex(CLASS_NAMES).to_string())

    # Guarda info global para el JSON final
    METRICS["dataset"] = {
        "total_labeled": int(len(df)),
        "class_distribution": {c: int(v) for c, v in
                               df["label"].value_counts().reindex(CLASS_NAMES).fillna(0).items()},
    }

    cfg.out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_paths: list[Path] = []

    # full_data (v16): entrena N modelos sobre TODAS las imagenes (sin reservar
    # validacion), cada uno con semilla distinta para dar diversidad al ensamble.
    # Pensado para los checkpoints de inferencia FINAL. La validacion honesta
    # debe hacerse aparte con --mode oof sobre una corrida normal con folds.
    if cfg.full_data:
        n = max(1, cfg.folds)
        print(f"\n[FULL-DATA] Entrenando {n} modelo(s) sobre las {len(df)} imagenes "
              f"completas (sin validacion).")
        for i in range(1, n + 1):
            print(f"\n========== FULL-DATA modelo {i}/{n} (seed {cfg.seed + i - 1}) ==========")
            set_seed(cfg.seed + i - 1)  # semilla distinta -> diversidad
            ckpt = cfg.out_dir / (f"best_model_fold{i}.pt" if n > 1 else "best_model.pt")
            fm = train_one_fold(cfg, df.reset_index(drop=True), None, device, ckpt,
                                fold_id=f"full{i}", completed_ckpts=list(ckpt_paths))
            fm["train_size"] = int(len(df))
            fm["val_size"] = 0
            METRICS["folds"].append(fm)
            ckpt_paths.append(ckpt)
        print(f"\n[INFO] {len(ckpt_paths)} checkpoint(s) full-data generados. "
              f"Valida en Kaggle (no hay F1 local; usa --mode oof aparte para CV).")
        return ckpt_paths

    if cfg.folds <= 1:
        train_df, val_df = train_test_split(
            df, test_size=cfg.val_ratio, random_state=cfg.seed, stratify=df["label_idx"]
        )
        print(f"\n[FOLD single] Train: {len(train_df)}  Val: {len(val_df)}")
        ckpt = cfg.out_dir / "best_model.pt"
        fold_metrics = train_one_fold(cfg, train_df, val_df, device, ckpt,
                                      fold_id="single", completed_ckpts=[])
        fold_metrics["train_size"] = int(len(train_df))
        fold_metrics["val_size"] = int(len(val_df))
        METRICS["folds"].append(fold_metrics)
        print(f"[INFO] F1 macro (val): {fold_metrics['best_val_f1_macro']:.4f}")
        ckpt_paths.append(ckpt)
    else:
        skf = StratifiedKFold(n_splits=cfg.folds, shuffle=True, random_state=cfg.seed)
        fold_scores = []
        for fold, (tr_idx, va_idx) in enumerate(skf.split(df, df["label_idx"]), start=1):
            print(f"\n========== FOLD {fold}/{cfg.folds} ==========")
            train_df = df.iloc[tr_idx].reset_index(drop=True)
            val_df = df.iloc[va_idx].reset_index(drop=True)
            print(f"  Train: {len(train_df)}  Val: {len(val_df)}")
            ckpt = cfg.out_dir / f"best_model_fold{fold}.pt"
            # ckpt_paths ya contiene los checkpoints de folds previos completados
            fold_metrics = train_one_fold(cfg, train_df, val_df, device, ckpt,
                                          fold_id=f"fold{fold}",
                                          completed_ckpts=list(ckpt_paths))
            fold_metrics["train_size"] = int(len(train_df))
            fold_metrics["val_size"] = int(len(val_df))
            METRICS["folds"].append(fold_metrics)
            fold_scores.append(fold_metrics["best_val_f1_macro"])
            ckpt_paths.append(ckpt)
        mean_f1 = float(np.mean(fold_scores))
        std_f1 = float(np.std(fold_scores))
        print(f"\n[INFO] F1 macro por fold: {[round(s, 4) for s in fold_scores]}")
        print(f"[INFO] F1 macro promedio: {mean_f1:.4f}  (std={std_f1:.4f})")
        METRICS["cv_summary"] = {
            "f1_macro_per_fold": [float(s) for s in fold_scores],
            "f1_macro_mean": mean_f1,
            "f1_macro_std": std_f1,
        }

    return ckpt_paths


# ----------------------------- Inferencia ---------------------------------- #

def predict_probs(model: nn.Module, df: pd.DataFrame, cfg: Config, device: torch.device,
                  transform) -> np.ndarray:
    ds = SargazoDataset(df, cfg.images_dir, transform, has_labels=False)
    loader = DataLoader(ds, batch_size=cfg.batch_size, shuffle=False,
                        num_workers=cfg.num_workers, pin_memory=device.type == "cuda")
    probs = []
    with torch.no_grad():
        for imgs, _ in loader:
            imgs = imgs.to(device, non_blocking=True)
            with torch.amp.autocast("cuda", enabled=device.type == "cuda"):
                logits = model(imgs)
            probs.append(F.softmax(logits, dim=1).cpu().numpy())
    return np.concatenate(probs, axis=0)


def predict(cfg: Config, device: torch.device, ckpt_paths: list[Path],
            verbose: bool = True, write_probs: bool = True,
            update_metrics: bool = True) -> Path:
    """Genera submission.csv usando ensemble de checkpoints + TTA.

    verbose=False suprime prints (para llamadas 'live' durante entrenamiento).
    write_probs=False salta predictions_probs.csv (mas rapido en live updates).
    update_metrics=False evita sobreescribir METRICS['prediction'].
    """
    if not ckpt_paths:
        raise FileNotFoundError("No hay checkpoints para inferencia.")

    def vprint(*a, **kw):
        if verbose:
            print(*a, **kw)

    test_df = pd.read_csv(cfg.test_csv)
    vprint(f"[INFO] Imagenes en test.csv: {len(test_df)}")

    exists_mask = test_df["image_name"].apply(lambda n: (cfg.images_dir / n).exists())
    missing = test_df.loc[~exists_mask, "image_name"].tolist()
    if missing:
        vprint(f"[WARN] {len(missing)} imagenes de test no se encontraron en disco "
               f"(ej: {missing[:3]}); se rellenaran con la clase mayoritaria.")
    pred_df = test_df.loc[exists_mask].copy().reset_index(drop=True)

    # Ensemble entre checkpoints + TTA (flip horizontal)
    accum_probs = np.zeros((len(pred_df), NUM_CLASSES), dtype=np.float32)
    for ck in ckpt_paths:
        vprint(f"[INFO] Cargando checkpoint: {ck.name}")
        ckpt = torch.load(ck, map_location=device)
        backbone = ckpt.get("backbone", cfg.backbone)
        img_size = ckpt.get("img_size", cfg.img_size)
        model = build_model(backbone, NUM_CLASSES).to(device)
        model.load_state_dict(ckpt["model_state"])
        model.eval()

        p = predict_probs_tta(model, pred_df, cfg, device, img_size, backbone)
        accum_probs += p
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()

    accum_probs /= len(ckpt_paths)
    pred_idx = accum_probs.argmax(axis=1)
    pred_labels = [IDX_TO_CLASS[int(i)] for i in pred_idx]
    pred_df["label"] = pred_labels

    labels_train = load_labels(cfg)["label"]
    fallback_label = labels_train.value_counts().idxmax() if len(labels_train) else "nada"

    pred_map = dict(zip(pred_df["image_name"], pred_df["label"]))
    submission = pd.DataFrame({
        "image_name": test_df["image_name"].values,
        "label": [pred_map.get(n, fallback_label) for n in test_df["image_name"].values],
    })

    # Escribir submission.csv de forma "atomica" (escribe a .tmp y renombra)
    # asi nunca queda corrupto si matas el proceso a mitad de la escritura.
    out_path = cfg.out_dir / "submission.csv"
    tmp_path = out_path.with_suffix(".csv.tmp")
    submission.to_csv(tmp_path, index=False)
    tmp_path.replace(out_path)

    rows_ok = len(submission) == len(test_df)
    pred_dist = submission["label"].value_counts().reindex(CLASS_NAMES).fillna(0).astype(int)

    vprint(f"\n[INFO] Submission guardado en: {out_path}")
    vprint(f"[INFO] Filas en submission: {len(submission)} "
           f"(esperadas: {len(test_df)})  -> {'OK' if rows_ok else 'MISMATCH'}")
    vprint("[INFO] Distribucion de predicciones:")
    vprint(pred_dist.to_string())

    if write_probs:
        probs_df = pd.DataFrame(accum_probs, columns=[f"prob_{c}" for c in CLASS_NAMES])
        probs_df.insert(0, "image_name", pred_df["image_name"].values)
        probs_df["pred_label"] = pred_labels
        probs_path = cfg.out_dir / "predictions_probs.csv"
        probs_df.to_csv(probs_path, index=False)
        vprint(f"[INFO] Probabilidades por imagen guardadas en: {probs_path}")

    if update_metrics:
        METRICS["prediction"] = {
            "checkpoints_used": [c.name for c in ckpt_paths],
            "tta": cfg.tta,
            "n_test_rows": int(len(test_df)),
            "n_predicted": int(len(pred_df)),
            "n_filled_with_fallback": int(len(missing)),
            "fallback_label": fallback_label,
            "submission_rows_ok": bool(rows_ok),
            "prediction_distribution": {c: int(v) for c, v in pred_dist.items()},
        }
    return out_path


def find_existing_checkpoints(out_dir: Path) -> list[Path]:
    fold_ckpts = sorted(out_dir.glob("best_model_fold*.pt"))
    if fold_ckpts:
        return fold_ckpts
    single = out_dir / "best_model.pt"
    return [single] if single.exists() else []


def collect_checkpoints_from_dirs(dirs: list[Path]) -> list[Path]:
    """Junta checkpoints de varias carpetas para un ensamble multi-backbone.

    De cada carpeta toma best_model_fold*.pt (o best_model.pt si no hay folds).
    predict() lee el backbone y img_size de cada checkpoint, asi que mezclar
    Swin (256px) + EfficientNet (320px) funciona: cada modelo corre a su
    resolucion nativa.
    """
    ckpts: list[Path] = []
    for d in dirs:
        found = sorted(d.glob("best_model_fold*.pt"))
        if not found:
            single = d / "best_model.pt"
            found = [single] if single.exists() else []
        if not found:
            print(f"[WARN] No se hallaron checkpoints (.pt) en {d}")
        else:
            print(f"[INFO]   {d.name}: {len(found)} checkpoint(s)")
        ckpts.extend(found)
    return ckpts


def compute_oof_probs(cfg: Config, device: torch.device, run_dir: Path,
                      df: pd.DataFrame, folds_idx: list) -> np.ndarray | None:
    """Probabilidades out-of-fold de UN modelo (una carpeta de corrida).

    Para cada fold f, carga best_model_fold{f}.pt de run_dir, predice sobre el
    set de validacion de ESE fold (a la resolucion nativa del checkpoint, con TTA
    si cfg.tta) y coloca las probabilidades en su lugar. Como cada imagen cae en
    exactamente un fold de validacion, el array final cubre todo el dataset sin
    fuga de datos (cada prediccion viene de un modelo que NO vio esa imagen).
    Devuelve None si falta algun checkpoint de fold.
    """
    oof = np.zeros((len(df), NUM_CLASSES), dtype=np.float32)
    for fold, (_, va_idx) in enumerate(folds_idx, start=1):
        ck = run_dir / f"best_model_fold{fold}.pt"
        if not ck.exists():
            print(f"[WARN] {run_dir.name}: falta {ck.name}; no se puede evaluar OOF.")
            return None
        ckpt = torch.load(ck, map_location=device)
        backbone = ckpt.get("backbone", cfg.backbone)
        img_size = ckpt.get("img_size", cfg.img_size)
        model = build_model(backbone, NUM_CLASSES).to(device)
        model.load_state_dict(ckpt["model_state"])
        model.eval()

        df_va = df.iloc[va_idx].reset_index(drop=True)
        oof[va_idx] = predict_probs_tta(model, df_va, cfg, device, img_size, backbone)
        print(f"  {run_dir.name} fold{fold}: {backbone}@{img_size}px  "
              f"({len(va_idx)} val)")
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()
    return oof


def tune_decision_weights(probs: np.ndarray, y_true: np.ndarray,
                          grid: np.ndarray | None = None,
                          rounds: int = 4) -> tuple[np.ndarray, float]:
    """Ajusta multiplicadores de decision por clase para maximizar F1 macro (v9).

    Cambia la regla de decision de argmax(p) a argmax(p * w), con w un vector de
    NUM_CLASSES multiplicadores > 0. Sube el recall de clases minoritarias
    (moderado/abundante), que el argmax plano tiende a ignorar por el desbalance.

    Optimizacion por ASCENSO POR COORDENADAS (greedy, varias rondas): en cada
    ronda recorre clase por clase probando un grid de multiplicadores y se queda
    con el que sube el F1 macro. Se calcula SOLO con probabilidades OOF (nunca
    con el test), asi no hay fuga de datos: el vector w se valida fuera de muestra.
    Devuelve (w, f1_macro_con_w).
    """
    if grid is None:
        grid = np.round(np.concatenate([np.arange(0.5, 1.0, 0.1),
                                        np.arange(1.0, 3.01, 0.1)]), 2)
    w = np.ones(NUM_CLASSES, dtype=np.float64)

    def f1_of(weights: np.ndarray) -> float:
        return f1_score(y_true, (probs * weights).argmax(1),
                        average="macro", zero_division=0)

    best = f1_of(w)
    for _ in range(rounds):
        improved = False
        for c in range(NUM_CLASSES):
            cur = w[c]
            for g in grid:
                w[c] = g
                s = f1_of(w)
                if s > best:
                    best, cur, improved = s, float(g), True
            w[c] = cur  # fija el mejor multiplicador hallado para esta clase
        if not improved:
            break
    return w, float(best)


def tune_ensemble_weights(model_probs: dict, names: list[str], y_true: np.ndarray,
                          step: float = 0.05) -> tuple[np.ndarray, float]:
    """Busca pesos de ENSAMBLE por modelo que maximicen F1 macro (v11).

    Generaliza el viejo barrido de 2 modelos a N modelos: ascenso por coordenadas
    sobre un simplex (los pesos se normalizan a suma 1). En cada ronda prueba, para
    cada modelo, varios pesos y se queda con la mejor combinacion. Arranca de pesos
    iguales. Solo usa probabilidades OOF -> sin fuga de datos.

    Devuelve (pesos_normalizados, f1_macro). Pesos alineados al orden de 'names'.
    """
    P = [model_probs[n] for n in names]
    k = len(names)
    w = np.ones(k, dtype=np.float64) / k

    def f1_of(weights: np.ndarray) -> float:
        weights = np.clip(weights, 0.0, None)
        s = weights.sum()
        if s <= 0:
            return 0.0
        weights = weights / s
        mix = sum(wi * Pi for wi, Pi in zip(weights, P))
        return f1_score(y_true, mix.argmax(1), average="macro", zero_division=0)

    best = f1_of(w)
    grid = np.round(np.arange(0.0, 2.0001, step), 3)
    for _ in range(6):
        improved = False
        for c in range(k):
            cur = w[c]
            for g in grid:
                w[c] = g
                s = f1_of(w)
                if s > best + 1e-9:
                    best, cur, improved = s, float(g), True
            w[c] = cur
        if not improved:
            break
    w = np.clip(w, 0.0, None)
    w = w / w.sum() if w.sum() > 0 else np.ones(k) / k
    return w, float(best)


def tune_thresholds_cv(probs: np.ndarray, y_true: np.ndarray, n_splits: int = 5,
                       seed: int = 42) -> tuple[float, float, np.ndarray]:
    """Estimacion HONESTA del ajuste de umbrales por validacion cruzada anidada (v10).

    El riesgo de tune_decision_weights() es que ajusta NUM_CLASSES multiplicadores
    sobre los MISMOS datos donde luego se mide el F1 -> sobreestima (sobreajuste a
    esas muestras, sobre todo en clases pequeñas). Aqui evitamos eso:

      Para cada fold k:
        - se ajustan los umbrales SOLO con los datos de los otros K-1 folds (train),
        - se mide el F1 macro en el fold k (held-out, no visto por el tuning).
      El F1 CV es el promedio de esos K F1 held-out -> estimacion sin fuga.

    Devuelve (f1_cv_medio, f1_cv_std, umbrales_finales). Los umbrales finales se
    ajustan sobre TODO el conjunto (para el submission), pero el numero que se
    REPORTA como esperado es el CV, mas realista que el del ajuste in-sample.
    """
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    fold_f1s = []
    for tr_idx, te_idx in skf.split(probs, y_true):
        w, _ = tune_decision_weights(probs[tr_idx], y_true[tr_idx])
        pred_te = (probs[te_idx] * w).argmax(1)
        fold_f1s.append(f1_score(y_true[te_idx], pred_te, average="macro", zero_division=0))
    f1_cv = float(np.mean(fold_f1s))
    f1_std = float(np.std(fold_f1s))
    # Umbrales finales: ajustados sobre todo el conjunto (se aplicaran al test)
    w_full, _ = tune_decision_weights(probs, y_true)
    return f1_cv, f1_std, w_full


def predict_weighted(cfg: Config, device: torch.device, dirs: list[Path],
                     weights: list[float], out_name: str = "submission.csv",
                     class_mult: np.ndarray | None = None) -> Path:
    """Genera submission con ensamble PONDERADO por carpeta (modelo).

    Cada carpeta promedia sus folds (con TTA y resolucion nativa); luego las
    carpetas se combinan segun 'weights' (se normalizan a suma 1). Pesos iguales
    => identico al ensamble equitativo de predict().

    class_mult: multiplicadores de decision por clase (v9). Si se pasan, la
    prediccion final usa argmax(probs * class_mult) en vez de argmax(probs).
    """
    wsum = float(sum(weights)) or 1.0
    weights = [w / wsum for w in weights]

    test_df = pd.read_csv(cfg.test_csv)
    exists_mask = test_df["image_name"].apply(lambda n: (cfg.images_dir / n).exists())
    pred_df = test_df.loc[exists_mask].copy().reset_index(drop=True)

    final = np.zeros((len(pred_df), NUM_CLASSES), dtype=np.float32)
    for d, wt in zip(dirs, weights):
        cks = sorted(d.glob("best_model_fold*.pt"))
        if not cks:
            single = d / "best_model.pt"
            cks = [single] if single.exists() else []
        if not cks:
            print(f"[WARN] sin checkpoints en {d}; se omite del ensamble ponderado")
            continue
        dir_probs = np.zeros((len(pred_df), NUM_CLASSES), dtype=np.float32)
        for ck in cks:
            ckpt = torch.load(ck, map_location=device)
            backbone = ckpt.get("backbone", cfg.backbone)
            img_size = ckpt.get("img_size", cfg.img_size)
            model = build_model(backbone, NUM_CLASSES).to(device)
            model.load_state_dict(ckpt["model_state"])
            model.eval()
            p = predict_probs_tta(model, pred_df, cfg, device, img_size, backbone)
            dir_probs += p
            del model
            if device.type == "cuda":
                torch.cuda.empty_cache()
        dir_probs /= len(cks)
        final += wt * dir_probs
        print(f"[INFO]   {d.name}: peso {wt:.2f} ({len(cks)} folds)")

    if class_mult is not None:
        cm = np.asarray(class_mult, dtype=np.float32)
        print(f"[INFO]   multiplicadores de decision por clase: "
              f"{ {CLASS_NAMES[i]: round(float(cm[i]),2) for i in range(NUM_CLASSES)} }")
        decided = (final * cm).argmax(1)
    else:
        decided = final.argmax(1)
    pred_df["label"] = [IDX_TO_CLASS[int(i)] for i in decided]
    labels_train = load_labels(cfg)["label"]
    fallback = labels_train.value_counts().idxmax() if len(labels_train) else "nada"
    pred_map = dict(zip(pred_df["image_name"], pred_df["label"]))
    submission = pd.DataFrame({
        "image_name": test_df["image_name"].values,
        "label": [pred_map.get(n, fallback) for n in test_df["image_name"].values],
    })
    out_path = cfg.out_dir / out_name
    tmp = out_path.with_suffix(".csv.tmp")
    submission.to_csv(tmp, index=False)
    tmp.replace(out_path)
    print(f"[INFO] Submission ponderado guardado en: {out_path}  "
          f"({len(submission)} filas)")
    return out_path


def build_meta_features(df: pd.DataFrame) -> tuple[np.ndarray, list[str]]:
    """Features tabulares a partir de la metadata del CSV (place/date/scene) (v14).

    Codifica senales que la IMAGEN no ve directamente y que se correlacionan con
    el nivel de sargazo: el lugar (algunas playas acumulan mas), el mes/anio
    (estacionalidad del sargazo) y el tipo de escena (aerea/playa/mar). Devuelve
    (X, nombres_columnas). Todo categorico -> one-hot disperso pero pequeno.
    """
    feats = {}
    place = df.get("place", pd.Series(["?"] * len(df))).fillna("?").astype(str).str.strip().str.lower()
    scene = df.get("scene", pd.Series(["?"] * len(df))).fillna("?").astype(str).str.strip().str.lower()
    date = df.get("date", pd.Series(["?"] * len(df))).fillna("?").astype(str)

    # place: agrupa los raros en "_otro" para no explotar dimensiones (453 lugares)
    top_places = place.value_counts()
    keep = set(top_places[top_places >= 10].index)
    place = place.where(place.isin(keep), "_otro")

    # date -> mes y anio (estacionalidad). Formatos d/m/Y o "desconocido".
    def parse_month(s):
        m = re.match(r"\d{1,2}/(\d{1,2})/\d{2,4}", s)
        return int(m.group(1)) if m else 0
    def parse_year(s):
        m = re.match(r"\d{1,2}/\d{1,2}/(\d{2,4})", s)
        return m.group(1) if m else "?"
    month = date.apply(parse_month).astype(str)
    year = date.apply(parse_year).astype(str)

    cols = []
    for name, series in [("place", place), ("scene", scene),
                         ("month", month), ("year", year)]:
        dummies = pd.get_dummies(series, prefix=name)
        for c in dummies.columns:
            feats[c] = dummies[c].to_numpy(dtype=np.float32)
            cols.append(c)
    X = np.stack([feats[c] for c in cols], axis=1) if cols else np.zeros((len(df), 0), np.float32)
    return X, cols


def evaluate_metablend(cfg: Config, device: torch.device, ensemble_dirs: list[Path],
                       tune_thresholds: bool = False) -> None:
    """Combina el ENSAMBLE de imagen con un clasificador de METADATA (v14).

    Motivacion: 8 arquitecturas de imagen convergen a ~0.56 (techo de la imagen).
    La metadata (place/date/scene) aporta senal INDEPENDIENTE (~0.53 por si sola).
    Aqui se mide, con CV honesta, si combinar ambas supera a la imagen sola.

    Procedimiento sin fuga:
      1. OOF de imagen: probabilidades del ensamble equitativo (cada img predicha
         por modelos que NO la vieron).
      2. OOF de metadata: en CADA fold se entrena un clasificador (LogReg) solo con
         los OTROS folds y se predice el held-out -> probabilidades meta OOF.
      3. Blend: p = (1-a)*img + a*meta. Se elige 'a' por CV anidada (no in-sample).
      4. Se reporta F1 honesto del blend y se compara con la imagen sola.
    """
    from sklearn.linear_model import LogisticRegression

    df = load_labels(cfg)
    y_true = df["label_idx"].to_numpy()
    skf = StratifiedKFold(n_splits=cfg.folds, shuffle=True, random_state=cfg.seed)
    folds_idx = list(skf.split(df, df["label_idx"]))
    print(f"[INFO] MetaBlend: {len(df)} imgs | {cfg.folds} folds | seed {cfg.seed}")

    # --- 1. OOF de imagen (ensamble equitativo) ---
    model_probs = []
    for d in ensemble_dirs:
        print(f"[INFO] OOF imagen de '{d.name}' ...")
        oof = compute_oof_probs(cfg, device, d, df, folds_idx)
        if oof is not None:
            model_probs.append(oof)
    if not model_probs:
        print("[ERROR] sin checkpoints de imagen.")
        return
    img_oof = np.mean(model_probs, axis=0)
    f1_img = f1_score(y_true, img_oof.argmax(1), average="macro", zero_division=0)
    print(f"[RESULT] Imagen sola (ensamble): F1 macro OOF = {f1_img:.4f}")

    # --- 2. OOF de metadata (LogReg entrenado fuera de fold) ---
    X, cols = build_meta_features(df)
    print(f"[INFO] Metadata: {X.shape[1]} features (place/scene/month/year)")
    meta_oof = np.zeros((len(df), NUM_CLASSES), dtype=np.float32)
    for tr_i, te_i in folds_idx:
        clf = LogisticRegression(max_iter=2000, C=1.0, class_weight="balanced")
        clf.fit(X[tr_i], y_true[tr_i])
        proba = clf.predict_proba(X[te_i])
        # alinear columnas a las 5 clases (por si un fold no vio alguna)
        full = np.zeros((len(te_i), NUM_CLASSES), dtype=np.float32)
        for j, c in enumerate(clf.classes_):
            full[:, c] = proba[:, j]
        meta_oof[te_i] = full
    f1_meta = f1_score(y_true, meta_oof.argmax(1), average="macro", zero_division=0)
    print(f"[RESULT] Metadata sola (LogReg): F1 macro OOF = {f1_meta:.4f}")

    # --- 3. Blend: elegir alpha por CV anidada ---
    def blend_f1(idx, a):
        p = (1 - a) * img_oof[idx] + a * meta_oof[idx]
        return f1_score(y_true[idx], p.argmax(1), average="macro", zero_division=0)

    alphas = np.round(np.arange(0.0, 0.901, 0.05), 2)
    # in-sample (referencia optimista)
    f1_in = [(a, blend_f1(np.arange(len(df)), a)) for a in alphas]
    best_a_in, best_f1_in = max(f1_in, key=lambda t: t[1])
    # CV anidada (realista): elegir alpha en train-folds, medir en held-out
    cv_blend, cv_img = [], []
    for tr_i, te_i in folds_idx:
        a_best = max(alphas, key=lambda a: blend_f1(tr_i, a))
        p_te = (1 - a_best) * img_oof[te_i] + a_best * meta_oof[te_i]
        cv_blend.append(f1_score(y_true[te_i], p_te.argmax(1), average="macro", zero_division=0))
        cv_img.append(f1_score(y_true[te_i], img_oof[te_i].argmax(1), average="macro", zero_division=0))
    f1_blend_cv, f1_img_cv = float(np.mean(cv_blend)), float(np.mean(cv_img))

    print(f"\n[RESULT] Blend in-sample: alpha={best_a_in:.2f} -> F1 = {best_f1_in:.4f}")
    print(f"[RESULT] Blend CV (realista) = {f1_blend_cv:.4f}  vs  imagen sola CV = {f1_img_cv:.4f}")
    if f1_blend_cv > f1_img_cv + 1e-6:
        print(f"[OK] La metadata AYUDA: +{f1_blend_cv - f1_img_cv:.4f} en CV honesta.")
    else:
        print(f"[WARN] La metadata NO ayuda en CV honesta (delta {f1_blend_cv - f1_img_cv:+.4f}).")

    METRICS["metablend"] = {
        "dirs": [str(d) for d in ensemble_dirs],
        "f1_img_oof": float(f1_img), "f1_meta_oof": float(f1_meta),
        "best_alpha_insample": float(best_a_in), "f1_blend_insample": float(best_f1_in),
        "f1_blend_cv": f1_blend_cv, "f1_img_cv": f1_img_cv,
        "n_meta_features": int(X.shape[1]),
    }
    print("\n[INFO] (metablend es diagnostico: NO genera submission todavia; "
          "si la metadata ayuda, el siguiente paso es aplicarla al test)")


def evaluate_oof(cfg: Config, device: torch.device, ensemble_dirs: list[Path],
                 tune_thresholds: bool = False, tune_weights: bool = False) -> None:
    """Mide el F1 macro REAL (cross-validado) del ensamble, sin tocar el test.

    Reconstruye los MISMOS folds que el entrenamiento (mismo seed) y promedia las
    probabilidades OOF de cada modelo. Reporta el F1 de cada modelo por separado
    y el del ensamble equitativo.
    Requiere que todas las carpetas se hayan entrenado con --folds y --seed iguales.

    tune_weights (v11): si True, busca pesos de ensamble por modelo (N modelos) y
    solo los adopta si mejoran en CV anidada (no in-sample).
    tune_thresholds (v9): si True, ajusta multiplicadores de decision por clase
    sobre las probabilidades OOF para maximizar el F1 macro, y genera el
    submission aplicando esos multiplicadores.
    """
    df = load_labels(cfg)
    y_true = df["label_idx"].to_numpy()
    skf = StratifiedKFold(n_splits=cfg.folds, shuffle=True, random_state=cfg.seed)
    folds_idx = list(skf.split(df, df["label_idx"]))
    print(f"[INFO] OOF eval: {len(df)} imagenes | {cfg.folds} folds | seed {cfg.seed} | TTA={cfg.tta}")

    model_probs: dict[str, np.ndarray] = {}
    for d in ensemble_dirs:
        print(f"\n[INFO] Calculando OOF de '{d.name}' ...")
        oof = compute_oof_probs(cfg, device, d, df, folds_idx)
        if oof is None:
            continue
        f1 = f1_score(y_true, oof.argmax(1), average="macro", zero_division=0)
        model_probs[d.name] = oof
        print(f"[RESULT] {d.name}: F1 macro OOF = {f1:.4f}")

    if not model_probs:
        print("[ERROR] No se pudo calcular OOF de ningun modelo (faltan checkpoints).")
        return

    names = list(model_probs.keys())
    ens_eq = np.stack([model_probs[n] for n in names], axis=0).mean(axis=0)
    f1_eq = f1_score(y_true, ens_eq.argmax(1), average="macro", zero_division=0)
    print(f"\n[RESULT] Ensamble equitativo ({' + '.join(names)}): F1 macro OOF = {f1_eq:.4f}")

    # Pesos por defecto: equitativos. best_probs es la mezcla que decide todo.
    used_dirs = [d for d in ensemble_dirs if d.name in model_probs]
    weights = [1.0 / len(names)] * len(names)
    best_f1, best_probs = f1_eq, ens_eq

    # v11: busqueda de pesos del ensamble (N modelos) validada con CV HONESTA.
    # Solo se adoptan los pesos no-equitativos si MEJORAN en CV anidada (no in-sample),
    # evitando el sobreajuste de elegir pesos sobre el mismo conjunto de evaluacion.
    if tune_weights and len(names) >= 2:
        print("\n[INFO] Buscando pesos de ensamble optimos (ascenso por coordenadas)...")
        w_opt, f1_w_insample = tune_ensemble_weights(model_probs, names, y_true)
        wstr = {names[i]: round(float(w_opt[i]), 3) for i in range(len(names))}
        print(f"[RESULT] Pesos in-sample: {wstr}  -> F1 = {f1_w_insample:.4f} "
              f"(equitativo = {f1_eq:.4f})")
        # CV anidada de los PESOS: ajusta en K-1 folds, mide en el held-out
        skf_w = StratifiedKFold(n_splits=cfg.folds, shuffle=True, random_state=cfg.seed)
        cv_w, cv_eq = [], []
        for tr_i, te_i in skf_w.split(ens_eq, y_true):
            mp_tr = {n: model_probs[n][tr_i] for n in names}
            wk, _ = tune_ensemble_weights(mp_tr, names, y_true[tr_i])
            mix_te = sum(wk[i] * model_probs[names[i]][te_i] for i in range(len(names)))
            cv_w.append(f1_score(y_true[te_i], mix_te.argmax(1), average="macro", zero_division=0))
            eq_te = np.stack([model_probs[n][te_i] for n in names], 0).mean(0)
            cv_eq.append(f1_score(y_true[te_i], eq_te.argmax(1), average="macro", zero_division=0))
        f1_w_cv, f1_eq_cv = float(np.mean(cv_w)), float(np.mean(cv_eq))
        print(f"[RESULT] Pesos CV (realista) = {f1_w_cv:.4f}  vs  equitativo CV = {f1_eq_cv:.4f}")
        if f1_w_cv > f1_eq_cv + 1e-6:
            print(f"[OK] Pesos optimos generalizan (+{f1_w_cv - f1_eq_cv:.4f} CV). Se adoptan.")
            weights = [float(x) for x in w_opt]
            best_probs = sum(w_opt[i] * model_probs[names[i]] for i in range(len(names)))
            best_f1 = f1_w_insample
        else:
            print("[WARN] Pesos optimos NO mejoran en CV; se mantiene el equitativo.")

    # v9: ajuste opcional de umbrales (multiplicadores de decision por clase)
    # sobre las probabilidades OOF del mejor ensamble. Decide la regla final.
    class_mult = None
    f1_tuned = None
    decided_probs_argmax = best_probs.argmax(1)
    f1_cv = f1_cv_std = None
    if tune_thresholds:
        print("\n[INFO] Ajustando umbrales de decision por clase (sobre OOF)...")
        class_mult, f1_tuned = tune_decision_weights(best_probs, y_true)
        mult_str = {CLASS_NAMES[i]: round(float(class_mult[i]), 2) for i in range(NUM_CLASSES)}
        print(f"[RESULT] Multiplicadores: {mult_str}")
        print(f"[RESULT] F1 macro OOF con umbrales (in-sample) = {f1_tuned:.4f}  "
              f"(sin umbrales = {best_f1:.4f}, delta = {f1_tuned - best_f1:+.4f})")
        # v10: estimacion honesta por CV anidada (cuanto de la ganancia generaliza)
        f1_cv, f1_cv_std, _ = tune_thresholds_cv(best_probs, y_true,
                                                 n_splits=cfg.folds, seed=cfg.seed)
        print(f"[RESULT] F1 macro con umbrales (CV anidada, REALISTA) = {f1_cv:.4f} "
              f"+/- {f1_cv_std:.4f}")
        if f1_cv < best_f1:
            print(f"[WARN] La CV ({f1_cv:.4f}) NO supera al ensamble sin umbrales "
                  f"({best_f1:.4f}): la ganancia in-sample era sobreajuste. "
                  f"Considera NO usar umbrales.")
        else:
            print(f"[OK] La ganancia generaliza: +{f1_cv - best_f1:.4f} en CV honesta.")
        decided_probs_argmax = (best_probs * class_mult).argmax(1)

    # Guardar metricas ANTES de imprimir el reporte: asi el peso optimo nunca se
    # pierde aunque el render del classification_report falle (bug de v6).
    METRICS["oof_eval"] = {
        "dirs": [str(d) for d in ensemble_dirs],
        "folds": cfg.folds, "seed": cfg.seed, "tta": cfg.tta,
        "per_model_f1_macro": {n: float(f1_score(y_true, model_probs[n].argmax(1),
                                                 average="macro", zero_division=0))
                               for n in names},
        "ensemble_equal_f1_macro": float(f1_eq),
        "weight_tuning": bool(tune_weights),
        "best_weighted_f1_macro": float(best_f1),
        "submission_weights": {d.name: float(w) for d, w in zip(used_dirs, weights)},
        "threshold_tuning": bool(tune_thresholds),
        "class_multipliers": (None if class_mult is None
                              else {CLASS_NAMES[i]: float(class_mult[i])
                                    for i in range(NUM_CLASSES)}),
        "f1_macro_with_thresholds_insample": f1_tuned,
        "f1_macro_with_thresholds_cv": f1_cv,
        "f1_macro_with_thresholds_cv_std": f1_cv_std,
    }

    print("\n[INFO] F1 por clase del mejor ensamble OOF "
          f"({'con' if tune_thresholds else 'sin'} umbrales):")
    try:
        print(classification_report(y_true, decided_probs_argmax, target_names=CLASS_NAMES,
                                    zero_division=0, digits=4))
    except Exception as e:
        print(f"[WARN] no se pudo imprimir el reporte por clase: {e}")

    # Generar submission.csv con los pesos (y umbrales, si aplica) sobre el test.
    print("\n[INFO] Generando submission.csv ...")
    try:
        predict_weighted(cfg, device, used_dirs, weights, out_name="submission.csv",
                         class_mult=class_mult)
    except Exception as e:
        print(f"[WARN] no se pudo generar el submission ponderado: {e}")


# ----------------------------- Main ---------------------------------------- #

def parse_args() -> argparse.Namespace:
    here = Path(__file__).resolve().parent
    p = argparse.ArgumentParser(description="Entrenamiento/inferencia para nivel de sargazo (RTX 3060)")
    p.add_argument("--data-root", type=Path, default=here)
    p.add_argument("--out-dir", type=Path, default=here / "runs")
    p.add_argument("--mode", choices=["train", "predict", "both", "oof", "metablend"],
                   default="both",
                   help="oof = evalua el F1 REAL del ensamble offline (usa --ensemble-dirs). "
                        "metablend = mide si combinar imagen + metadata (place/date/scene) "
                        "supera a la imagen sola, con CV honesta (v14).")
    p.add_argument("--backbone", default="convnext_tiny",
                   help="torchvision: convnext_tiny | efficientnet_b3 | resnet50 | "
                        "swin_v2_s | swin_v2_t | swin_t | swin_s.  "
                        "O timm:<modelo> para preentrenos fuertes ImageNet-21k/22k "
                        "(requiere 'pip install timm'). Ej: "
                        "timm:beit_base_patch16_224.in22k_ft_in22k_in1k, "
                        "timm:deit3_small_patch16_224.fb_in22k_ft_in1k")
    p.add_argument("--img-size", type=int, default=288)
    p.add_argument("--batch-size", type=int, default=48)
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--weight-decay", type=float, default=0.1,
                   help="Default subido de 0.05 -> 0.1 (combate overfitting).")
    p.add_argument("--warmup-epochs", type=int, default=2)
    p.add_argument("--label-smoothing", type=float, default=0.15,
                   help="Default subido de 0.1 -> 0.15 (mas regularizacion).")
    # ---- Nuevas opciones de regularizacion / loss ----
    p.add_argument("--drop-path", type=float, default=0.0,
                   help="Stochastic depth (solo backbones timm:). 0.1-0.3 regulariza "
                        "transformers en datasets chicos; ataca el sobreajuste de "
                        "BEiT/DeiT3 (pico temprano + caida).")
    p.add_argument("--full-data", action="store_true",
                   help="Entrena sobre el 100%% de las imagenes (sin reservar validacion), "
                        "guardando el modelo de la ultima epoca. Con --folds N genera N "
                        "modelos con semillas distintas (diversidad de ensamble). Para los "
                        "checkpoints de inferencia FINAL; valida aparte con --mode oof.")
    p.add_argument("--mixup-alpha", type=float, default=0.2,
                   help="Alpha de mixup. 0 = desactivado. 0.2 = recomendado.")
    p.add_argument("--use-focal-loss", action="store_true",
                   help="Usar FocalLoss en vez de CrossEntropy. Ayuda a clases dificiles "
                        "(moderado/abundante). Riesgo: puede empeorar nada/bajo.")
    p.add_argument("--focal-gamma", type=float, default=2.0,
                   help="Gamma de FocalLoss (solo aplica con --use-focal-loss).")
    p.add_argument("--use-ordinal-loss", action="store_true",
                   help="Usar OrdinalLoss (CE + distancia ordinal). Penaliza mas los "
                        "errores entre clases lejanas en el orden; ayuda a moderado/"
                        "abundante. Tiene prioridad sobre --use-focal-loss.")
    p.add_argument("--ordinal-lambda", type=float, default=0.5,
                   help="Peso del termino ordinal (solo con --use-ordinal-loss). "
                        "0.3-1.0 razonable; mas alto = mas peso a la cercania ordinal.")
    p.add_argument("--backbone-lr-mult", type=float, default=1.0,
                   help="LR del backbone = lr * este factor. 1.0 para CNNs "
                        "(convnext/efficientnet). 0.1-0.25 recomendado para "
                        "transformers (swin/vit) para evitar underfitting.")
    p.add_argument("--val-ratio", type=float, default=0.15)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--num-workers", type=int, default=2)
    p.add_argument("--no-tta", action="store_true", help="Desactivar Test-Time Augmentation")
    p.add_argument("--tta-strong", action="store_true",
                   help="TTA fuerte: promedia 6 vistas (3 escalas x flip) en vez de 2. "
                        "Mas lento (~3x inferencia) pero suele subir un poco el F1. "
                        "Aplica en --mode predict y --mode oof.")
    p.add_argument("--folds", type=int, default=1,
                   help="1 = train/val simple. >=2 = K-Fold estratificado + ensemble.")
    p.add_argument("--no-live-submission", action="store_true",
                   help="No regenerar submission.csv durante el entrenamiento "
                        "(solo al final). Ahorra ~5-15 min en una corrida 5-fold.")
    p.add_argument("--ensemble-dirs", type=Path, nargs="*", default=[],
                   help="Carpetas de corridas previas para ENSAMBLE multi-backbone. "
                        "Usar con --mode predict. Promedia las probabilidades de TODOS "
                        "los checkpoints (best_model_fold*.pt) de cada carpeta. Cada "
                        "modelo corre a su propia resolucion (guardada en el checkpoint). "
                        "Ej: --mode predict --ensemble-dirs runs_swin2 runs_A_mixup "
                        "--out-dir runs_ensemble")
    p.add_argument("--tune-thresholds", action="store_true",
                   help="(Solo --mode oof) Ajusta multiplicadores de decision por clase "
                        "sobre las probabilidades OOF para maximizar F1 macro, y aplica "
                        "esos umbrales al submission. No reentrena; ataca el desbalance.")
    p.add_argument("--tune-weights", action="store_true",
                   help="(Solo --mode oof) Busca pesos de ensamble por modelo (N modelos) "
                        "y solo los adopta si mejoran en CV anidada (no in-sample). "
                        "Util cuando un modelo es mejor que otro (ej. dar mas peso a Swin).")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    cfg = Config(
        data_root=args.data_root,
        images_dir=args.data_root / "images",
        labels_csv=args.data_root / "labels" / "labels.csv",
        test_csv=args.data_root / "labels" / "test.csv",
        out_dir=args.out_dir,
        backbone=args.backbone,
        img_size=args.img_size,
        batch_size=args.batch_size,
        epochs=args.epochs,
        lr=args.lr,
        weight_decay=args.weight_decay,
        warmup_epochs=args.warmup_epochs,
        label_smoothing=args.label_smoothing,
        val_ratio=args.val_ratio,
        seed=args.seed,
        num_workers=args.num_workers,
        tta=not args.no_tta,
        tta_strong=args.tta_strong,
        folds=args.folds,
        live_submission=not args.no_live_submission,
        mixup_alpha=args.mixup_alpha,
        drop_path=args.drop_path,
        full_data=args.full_data,
        use_focal_loss=args.use_focal_loss,
        focal_gamma=args.focal_gamma,
        use_ordinal_loss=args.use_ordinal_loss,
        ordinal_lambda=args.ordinal_lambda,
        backbone_lr_mult=args.backbone_lr_mult,
    )

    # ----- Logging a archivo (consola + archivo) -----
    cfg.out_dir.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_path = cfg.out_dir / f"training_{timestamp}.log"
    log_file = open(log_path, "w", encoding="utf-8")
    sys.stdout = Tee(sys.__stdout__, log_file)
    sys.stderr = Tee(sys.__stderr__, log_file)
    print(f"[INFO] Log de esta corrida -> {log_path}")
    print(f"[INFO] Timestamp: {timestamp}")

    METRICS["run"] = {
        "script_version": __version__,
        "timestamp": timestamp,
        "mode": args.mode,
        "config": {
            k: (str(v) if isinstance(v, Path) else v) for k, v in asdict(cfg).items()
        },
        "log_file": str(log_path),
    }

    print(f"[INFO] train_sargazo.py  version: v{__version__}")
    print(f"[INFO] PyTorch {torch.__version__}  CUDA disponible: {torch.cuda.is_available()}")
    device = setup_cuda()
    set_seed(cfg.seed)

    try:
        if args.mode == "oof":
            if not args.ensemble_dirs:
                raise SystemExit("--mode oof requiere --ensemble-dirs DIR1 DIR2 ...")
            evaluate_oof(cfg, device, args.ensemble_dirs,
                         tune_thresholds=args.tune_thresholds,
                         tune_weights=args.tune_weights)
            return

        if args.mode == "metablend":
            if not args.ensemble_dirs:
                raise SystemExit("--mode metablend requiere --ensemble-dirs DIR1 DIR2 ...")
            evaluate_metablend(cfg, device, args.ensemble_dirs,
                               tune_thresholds=args.tune_thresholds)
            return

        ckpt_paths: list[Path] = []
        if args.mode in ("train", "both"):
            ckpt_paths = train(cfg, device)
        if args.mode in ("predict", "both"):
            # Ensamble multi-backbone: si se pasan carpetas, son la fuente de checkpoints
            if args.ensemble_dirs:
                print(f"[INFO] Ensamble multi-backbone desde {len(args.ensemble_dirs)} carpeta(s):")
                ckpt_paths = collect_checkpoints_from_dirs(args.ensemble_dirs)
                print(f"[INFO] Total de checkpoints en el ensamble: {len(ckpt_paths)}")
            elif not ckpt_paths:
                ckpt_paths = find_existing_checkpoints(cfg.out_dir)
            if not ckpt_paths:
                raise FileNotFoundError(
                    f"No se encontraron checkpoints en {cfg.out_dir}. Entrena primero."
                )
            predict(cfg, device, ckpt_paths)
    finally:
        # Guardar SIEMPRE el JSON con lo que se haya alcanzado (aunque haya un error)
        metrics_path = cfg.out_dir / f"metrics_{timestamp}.json"
        save_json(metrics_path, METRICS)
        # Tambien un alias estable (sin timestamp) para acceso rapido
        save_json(cfg.out_dir / "metrics_last.json", METRICS)
        print(f"\n[INFO] Metricas estructuradas guardadas en: {metrics_path}")
        print(f"[INFO] Alias rapido: {cfg.out_dir / 'metrics_last.json'}")

        # Restaurar stdout/stderr y cerrar el log
        sys.stdout = sys.__stdout__
        sys.stderr = sys.__stderr__
        log_file.close()


if __name__ == "__main__":
    main()
