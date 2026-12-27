#!/usr/bin/env python3
"""
Anotador de Video con Enfoque Dinamico — VERSIÓN PC
====================================================
Mejoras sobre la versión original:
  • Ventana de inicio (launcher) con historial de videos recientes
  • Menú «Recientes» en Archivo para retomar sesiones
  • Clic izquierdo CON foco  → arrastra para mover el foco (no pinta)
  • Clic derecho CON foco    → actualiza el punto/mancha a la nueva posición
  • Clic izquierdo SIN foco  → establece nuevo punto de foco (comportamiento original)
  • Al eliminar un registro  → se elimina también su mancha verde del historial
  • Autoguardado periódico (60 s) + ante cierre accidental
  • Datos del formulario sin confirmar → se guardan en archivo temporal (≠ nombre del video)
  • Al reabrir el mismo video se ofrece restaurar el formulario temporal
  • «Guardar TXT» (manual / Ctrl+S) siempre muestra diálogo de ubicación

Dependencias:
    pip install PyQt5 opencv-python pillow openai

Uso:
    python "Anotador_Video_PC.py"
"""

import sys
import os
import time
import json
import signal
import hashlib
import datetime
import base64
import re
import unicodedata
import tempfile
import traceback

import cv2
import numpy as np

# IMPORTANTE: precargar torch ANTES de PyQt5.
# En Windows con Python 3.14 + torch 2.12, importar torch DESPUES de Qt provoca
# "WinError 1114" al inicializar c10.dll (conflicto de DLLs). Cargarlo primero lo
# evita. Es opcional: si torch no esta instalado, la app funciona igual (el
# tracking YOLO se desactiva con un aviso al usarlo).
try:
    import torch  # noqa: F401
except Exception:
    pass

from PyQt5.QtCore import Qt, QTimer, QThread, QObject, pyqtSignal
from PyQt5.QtGui import QImage, QPixmap, QKeySequence, QFont
from PyQt5.QtWidgets import (
    QApplication, QMainWindow, QWidget, QLabel, QPushButton, QSlider,
    QVBoxLayout, QHBoxLayout, QFormLayout, QFileDialog, QAction,
    QSplitter, QLineEdit, QTextEdit, QSpinBox, QTableWidget, QTableWidgetItem,
    QHeaderView, QGroupBox, QMessageBox, QShortcut, QAbstractItemView, QMenu,
    QDialog, QListWidget, QListWidgetItem, QFrame, QCheckBox, QComboBox,
    QScrollArea, QProgressBar,
)

# ─────────────────────────────────────────────────────────────────────────────
# CONSTANTES
# ─────────────────────────────────────────────────────────────────────────────

HISTORY_FILE = os.path.join(os.path.expanduser("~"), ".video_annotator_history.json")
TEMP_DIR     = os.path.join(os.path.expanduser("~"), ".video_annotator_temp")
AI_EXAMPLES_PATHS_FILE = os.path.join(TEMP_DIR, "ai_example_paths.json")
AI_FIELD_PATTERNS_FILE = os.path.join(TEMP_DIR, "ai_field_patterns.json")


def _resource_dir() -> str:
    """Carpeta de recursos: _MEIPASS (PyInstaller) o la del script .py."""
    if getattr(sys, "frozen", False):
        return getattr(sys, "_MEIPASS", os.path.dirname(sys.executable))
    return os.path.dirname(os.path.abspath(__file__)) if "__file__" in globals() else os.getcwd()


def _exe_dir() -> str:
    """Carpeta del ejecutable (para archivos editables junto al .exe: API key, etc.)."""
    if getattr(sys, "frozen", False):
        return os.path.dirname(sys.executable)
    return _resource_dir()


_THIS_DIR = _resource_dir()   # recursos empaquetados (yolov8s.pt, botsort_reid.yaml)
_EXE_DIR = _exe_dir()         # junto al .exe (p. ej. openai_api_key.txt editable)
MAX_RECENTS  = 10

COLUMNAS_TXT = [
    "bbx",
    "id",
    "descripcion",
    "atributos fisicos",
    "Estado psicologico/actitud",
    "Accion atomica",
    "Inferencia contextual",
    "tiempo etiquetado (hh:mm:ss)",
]

AI_FIELD_PATTERNS = [
    ("descripcion", "descripcion", "Descripcion"),
    ("atributos_fisicos", "atributos fisicos", "Atributos fisicos"),
    ("estado_psicologico_actitud", "Estado psicologico/actitud", "Estado psicologico/actitud"),
    ("accion_atomica", "Accion atomica", "Accion atomica"),
    ("inferencia_contextual", "Inferencia contextual", "Inferencia contextual"),
]

AI_TEXT_OUTPUT_COLUMNS = [col for _key, col, _label in AI_FIELD_PATTERNS]

def limpiar_texto_ia_sin_especiales(valor) -> str:
    """Deja el texto IA solo con letras ASCII, numeros y espacios."""
    texto = str(valor if valor is not None else "").strip().replace(";", " ")
    texto = unicodedata.normalize("NFKD", texto)
    texto = texto.encode("ascii", "ignore").decode("ascii")
    texto = re.sub(r"[^A-Za-z0-9\s]", " ", texto)
    texto = re.sub(r"\s+", " ", texto).strip()
    return texto

def limpiar_registro_ia_sin_especiales(registro: dict) -> dict:
    for col in AI_TEXT_OUTPUT_COLUMNS:
        registro[col] = limpiar_texto_ia_sin_especiales(registro.get(col, ""))
    return registro

AI_MODEL = os.getenv("OPENAI_MODEL", "gpt-4.1")
# ============================================================================
#  >>> PEGUE AQUI SU API KEY DE OPENAI (entre las comillas) <<<
#  Ej: OPENAI_API_KEY_INYECTADA = "sk-..."
#  Si la deja vacia, el tracking de YOLO funciona igual, pero la IA no
#  completara campos. La variable de entorno OPENAI_API_KEY tiene prioridad.
#  No suba este archivo con su key a un repositorio publico.
# ============================================================================
OPENAI_API_KEY_INYECTADA = ""
AI_MAX_ITEMS = 20
# Limite de tokens por minuto (TPM) de la cuenta OpenAI. La app divide el envio en
# lotes para no superarlo. Ajustalo a tu tier (ver platform.openai.com -> limits).
AI_TPM_LIMIT = int(os.getenv("AI_TPM_LIMIT", "30000"))
# Presupuesto de tokens por peticion (margen bajo el limite TPM).
AI_TOKEN_BUDGET = int(os.getenv("AI_TOKEN_BUDGET", str(int(AI_TPM_LIMIT * 0.75))))
AI_MAX_EXAMPLE_CHARS = 12000
AI_MAX_FRAME_WIDTH = 1280
AI_CROP_SIZE = 460
AI_JPEG_QUALITY = 82

# Seguimiento temporal enviado a OpenAI:
# El video original se recorre completo con tracking y se muestrean imagenes
# aproximadamente a 3 fps por persona para describir comportamiento.
AI_TRACK_SAMPLE_FPS = float(os.getenv("AI_TRACK_SAMPLE_FPS", "3"))
AI_TRACK_MAX_IMAGES_PER_PERSON = int(os.getenv("AI_TRACK_MAX_IMAGES_PER_PERSON", "40"))
AI_TRACK_BOX_WIDTH = int(os.getenv("AI_TRACK_BOX_WIDTH", "120"))
AI_TRACK_BOX_HEIGHT = int(os.getenv("AI_TRACK_BOX_HEIGHT", "220"))
AI_TRACK_PANEL_FRAME_WIDTH = int(os.getenv("AI_TRACK_PANEL_FRAME_WIDTH", "760"))
AI_TRACK_PANEL_CROP_WIDTH = int(os.getenv("AI_TRACK_PANEL_CROP_WIDTH", "320"))
_bundled_yolo = os.path.join(_THIS_DIR, "yolov8s.pt")
AI_YOLO_MODEL = os.getenv(
    "AI_YOLO_MODEL", _bundled_yolo if os.path.exists(_bundled_yolo) else "yolov8s.pt"
)
AI_YOLO_CONF = float(os.getenv("AI_YOLO_CONF", "0.35"))
# --- Tracker: BoT-SORT + ReID (apariencia) en lugar de ByteTrack (solo movimiento) ---
# ByteTrack no usa apariencia: por eso, al perder a alguien, el ID puede saltar a
# otra persona. BoT-SORT con ReID asocia tambien por apariencia y reduce ese salto.
# (_THIS_DIR / _EXE_DIR ya se definieron arriba, con soporte para .exe de PyInstaller.)

# Config embebida de respaldo (se usa si no se halla botsort_reid.yaml, p. ej. .exe).
_BOTSORT_REID_YAML_EMBED = """\
tracker_type: botsort
track_high_thresh: 0.25
track_low_thresh: 0.1
new_track_thresh: 0.25
track_buffer: 90
match_thresh: 0.8
fuse_score: True
gmc_method: none
proximity_thresh: 0.5
appearance_thresh: 0.8
with_reid: True
model: auto
"""


def _resolver_tracker_cfg():
    """Ruta del tracker a usar (prioridad: env > botsort_reid.yaml local > embebido)."""
    env = os.getenv("AI_YOLO_TRACKER")
    if env:
        return env
    local = os.path.join(_THIS_DIR, "botsort_reid.yaml")
    if os.path.exists(local):
        return local
    try:
        tmp = os.path.join(tempfile.gettempdir(), "anotador_botsort_reid.yaml")
        if not os.path.exists(tmp):
            with open(tmp, "w", encoding="utf-8") as fh:
                fh.write(_BOTSORT_REID_YAML_EMBED)
        return tmp
    except Exception:
        return "botsort.yaml"  # ultimo recurso (BoT-SORT sin ReID)


def _resolver_device():
    """Usa GPU (CUDA) automaticamente si esta disponible; si no, CPU."""
    forced = os.getenv("AI_YOLO_DEVICE")
    if forced:
        return forced
    try:
        import torch
        if torch.cuda.is_available():
            return "0"
    except Exception:
        pass
    return "cpu"


AI_YOLO_TRACKER = _resolver_tracker_cfg()
AI_YOLO_DEVICE = _resolver_device()
AI_YOLO_HALF = (str(AI_YOLO_DEVICE).lower() != "cpu")  # half-precision solo en GPU
# Resolucion de entrada de YOLO: mayor = detecta mejor personas pequenas/lejanas
# (mas lento). GPU -> 1280, CPU -> 960. Ajustable con AI_YOLO_IMGSZ.
AI_YOLO_IMGSZ = int(os.getenv("AI_YOLO_IMGSZ", "1280" if AI_YOLO_HALF else "960"))

# Si el sujeto deja de detectarse (sale del cuadro u oclusion total), NO reasociar
# el seguimiento a otra persona distinta: se marca como PERDIDO y se registra su
# tiempo de salida. Pon "1" para permitir la reasociacion por apariencia
# (no recomendado aqui: puede saltar a alguien que no es).
AI_TRACK_ALLOW_REASSOCIATION = os.getenv(
    "AI_TRACK_ALLOW_REASSOCIATION", "0"
).strip().lower() in ("1", "true", "yes", "si", "sí")


def obtener_api_key() -> str:
    """API key de OpenAI: variable de entorno > key inyectada > archivo local."""
    key = (os.getenv("OPENAI_API_KEY") or OPENAI_API_KEY_INYECTADA).strip()
    if key:
        return key
    for base in (_EXE_DIR, _THIS_DIR):
        for nombre in ("openai_api_key.txt", "openai.key", ".openai_key"):
            ruta = os.path.join(base, nombre)
            try:
                if os.path.exists(ruta):
                    with open(ruta, "r", encoding="utf-8") as fh:
                        k = fh.read().strip()
                    if k:
                        return k
            except OSError:
                pass
    return ""
AI_TRACK_LOST_SECONDS = float(os.getenv("AI_TRACK_LOST_SECONDS", "1.3"))
AI_TRACK_REASSOCIATE_DELAY_SECONDS = float(os.getenv("AI_TRACK_REASSOCIATE_DELAY_SECONDS", "0.4"))
AI_TRACK_REID_MIN_SIMILARITY = float(os.getenv("AI_TRACK_REID_MIN_SIMILARITY", "0.72"))
AI_TRACK_SAME_ID_MIN_SIMILARITY = float(os.getenv("AI_TRACK_SAME_ID_MIN_SIMILARITY", "0.45"))
AI_TRACK_APPEARANCE_ALPHA = float(os.getenv("AI_TRACK_APPEARANCE_ALPHA", "0.08"))
# Tolerancia extra (segundos) cuando la persona esta bajo otra (oclusion)
AI_TRACK_OCCLUSION_EXTRA_SECONDS = float(os.getenv("AI_TRACK_OCCLUSION_EXTRA_SECONDS", "0.6"))
# Segundos adicionales de busqueda activa despues de marcar la persona como PERDIDA.
# Durante este periodo el sistema sigue buscando en el area donde desaparecio.
AI_TRACK_RECOVERY_SECONDS = float(os.getenv("AI_TRACK_RECOVERY_SECONDS", "3.0"))

# ─────────────────────────────────────────────────────────────────────────────
# HISTORIAL DE VIDEOS RECIENTES
# ─────────────────────────────────────────────────────────────────────────────

def load_history() -> list:
    try:
        with open(HISTORY_FILE, "r", encoding="utf-8") as f:
            return json.load(f).get("recents", [])
    except (OSError, json.JSONDecodeError, ValueError):
        return []

def save_history(recents: list) -> None:
    try:
        with open(HISTORY_FILE, "w", encoding="utf-8") as f:
            json.dump({"recents": recents}, f, ensure_ascii=False, indent=2)
    except OSError:
        pass

def load_ai_example_paths() -> list:
    """Devuelve las rutas de ejemplos IA guardadas localmente y existentes."""
    try:
        with open(AI_EXAMPLES_PATHS_FILE, "r", encoding="utf-8") as f:
            data = json.load(f)
        paths = data.get("paths", [])
        return [p for p in paths if isinstance(p, str) and os.path.exists(p)]
    except (OSError, json.JSONDecodeError, ValueError):
        return []

def save_ai_example_paths(paths: list) -> None:
    """Guarda localmente las rutas de ejemplos IA para reutilizarlas en futuras ejecuciones."""
    try:
        os.makedirs(TEMP_DIR, exist_ok=True)
        clean_paths = []
        for path in paths:
            if path and os.path.exists(path) and path not in clean_paths:
                clean_paths.append(path)
        with open(AI_EXAMPLES_PATHS_FILE, "w", encoding="utf-8") as f:
            json.dump({"paths": clean_paths}, f, ensure_ascii=False, indent=2)
    except OSError:
        pass

def load_ai_field_patterns() -> dict:
    """Carga los patrones de inicio para los campos generados por IA."""
    defaults = {key: "" for key, _col, _label in AI_FIELD_PATTERNS}
    try:
        with open(AI_FIELD_PATTERNS_FILE, "r", encoding="utf-8") as f:
            data = json.load(f)
        raw = data.get("patterns", data) if isinstance(data, dict) else {}
        if not isinstance(raw, dict):
            return defaults
        for key in defaults:
            value = raw.get(key, "")
            defaults[key] = str(value if value is not None else "").strip().replace(";", ",")
        return defaults
    except (OSError, json.JSONDecodeError, ValueError):
        return defaults

def save_ai_field_patterns(patterns: dict) -> None:
    """Guarda localmente los patrones de inicio para futuras consultas IA."""
    try:
        os.makedirs(TEMP_DIR, exist_ok=True)
        clean = {}
        for key, _col, _label in AI_FIELD_PATTERNS:
            value = patterns.get(key, "") if isinstance(patterns, dict) else ""
            clean[key] = str(value if value is not None else "").strip().replace(";", ",")
        with open(AI_FIELD_PATTERNS_FILE, "w", encoding="utf-8") as f:
            json.dump({"patterns": clean}, f, ensure_ascii=False, indent=2)
    except OSError:
        pass

def add_to_history(path: str) -> None:
    recents = load_history()
    recents = [r for r in recents if r.get("path") != path]
    recents.insert(0, {
        "path": path,
        "last_opened": datetime.datetime.now().strftime("%Y-%m-%d %H:%M"),
    })
    save_history(recents[:MAX_RECENTS])

# ─────────────────────────────────────────────────────────────────────────────
# TEMA NOCTURNO
# ─────────────────────────────────────────────────────────────────────────────

_DARK_TEMPLATE = """
QWidget {
    background-color: #1e1f26;
    color: #e6e6e6;
    font-size: __FS__px;
}
QMainWindow, QSplitter::handle {
    background-color: #16171d;
}
QGroupBox {
    border: 1px solid #3a3d4a;
    border-radius: 6px;
    margin-top: 10px;
    padding-top: 6px;
    font-weight: bold;
}
QGroupBox::title {
    subcontrol-origin: margin;
    left: 10px;
    padding: 0 4px;
    color: #8ab4f8;
}
QLineEdit, QTextEdit, QSpinBox {
    background-color: #2a2c36;
    border: 1px solid #3a3d4a;
    border-radius: 4px;
    padding: 4px;
    color: #f0f0f0;
    selection-background-color: #4a78c8;
}
QLineEdit:focus, QTextEdit:focus, QSpinBox:focus {
    border: 1px solid #5a8de8;
}
QPushButton {
    background-color: #353845;
    border: 1px solid #454a5c;
    border-radius: 5px;
    padding: 6px 10px;
}
QPushButton:hover { background-color: #424657; }
QPushButton:pressed { background-color: #2c2f3a; }
QPushButton:disabled {
    background-color: #25272f;
    color: #6a6d78;
    border: 1px solid #2f323c;
}
QTableWidget {
    background-color: #23252e;
    alternate-background-color: #282a34;
    gridline-color: #3a3d4a;
    border: 1px solid #3a3d4a;
    selection-background-color: #3a5a9a;
    selection-color: #ffffff;
}
QHeaderView::section {
    background-color: #2f323d;
    color: #cfd3dc;
    padding: 4px;
    border: 1px solid #3a3d4a;
    font-weight: bold;
}
QTableWidget QTableCornerButton::section {
    background-color: #2f323d;
    border: 1px solid #3a3d4a;
}
QMenuBar { background-color: #16171d; color: #e6e6e6; }
QMenuBar::item:selected { background-color: #353845; }
QMenu { background-color: #23252e; border: 1px solid #3a3d4a; }
QMenu::item:selected { background-color: #3a5a9a; }
QSlider::groove:horizontal {
    height: 6px; background: #3a3d4a; border-radius: 3px;
}
QSlider::handle:horizontal {
    background: #8ab4f8; width: 14px; margin: -5px 0; border-radius: 7px;
}
QScrollBar:vertical, QScrollBar:horizontal {
    background: #23252e; border: none;
}
QScrollBar::handle { background: #454a5c; border-radius: 5px; }
QScrollBar::handle:hover { background: #555a6c; }
QScrollBar::add-line, QScrollBar::sub-line { background: none; border: none; }
QToolTip {
    background-color: #2a2c36; color: #f0f0f0;
    border: 1px solid #5a8de8;
}
QListWidget {
    background-color: #23252e;
    border: 1px solid #3a3d4a;
    alternate-background-color: #282a34;
}
QListWidget::item { padding: 6px; }
QListWidget::item:selected { background-color: #3a5a9a; }
QListWidget::item:hover { background-color: #2a3040; }
"""

def build_dark_style(fs: int = 16) -> str:
    return _DARK_TEMPLATE.replace("__FS__", str(int(fs)))

# ─────────────────────────────────────────────────────────────────────────────
# VENTANA DE INICIO
# ─────────────────────────────────────────────────────────────────────────────

class VentanaInicio(QDialog):
    """Launcher que muestra el historial de videos recientes."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Anotador de Video — Inicio")
        self.setMinimumSize(680, 480)
        self.setWindowFlags(self.windowFlags() & ~Qt.WindowContextHelpButtonHint)
        self.selected_path: str | None = None
        self._build_ui()
        self._load_recents()

    def _build_ui(self):
        layout = QVBoxLayout(self)
        layout.setSpacing(12)
        layout.setContentsMargins(24, 22, 24, 18)

        # Título
        title = QLabel("🎬  Anotador de Video")
        title.setFont(QFont("Arial", 22, QFont.Bold))
        title.setStyleSheet("color: #8ab4f8;")
        title.setAlignment(Qt.AlignCenter)
        layout.addWidget(title)

        sub = QLabel("Selecciona un video reciente o abre uno nuevo")
        sub.setAlignment(Qt.AlignCenter)
        sub.setStyleSheet("color: #9aa0ad; font-size: 13px;")
        layout.addWidget(sub)

        line = QFrame()
        line.setFrameShape(QFrame.HLine)
        line.setStyleSheet("color: #3a3d4a;")
        layout.addWidget(line)

        lbl = QLabel("📋  Videos recientes")
        lbl.setStyleSheet("color: #cfd3dc; font-weight: bold; font-size: 14px;")
        layout.addWidget(lbl)

        self.lista = QListWidget()
        self.lista.setAlternatingRowColors(True)
        self.lista.itemDoubleClicked.connect(self._abrir_reciente)
        layout.addWidget(self.lista, stretch=1)

        self.lbl_vacio = QLabel("No hay videos recientes.\nAbre uno nuevo para empezar.")
        self.lbl_vacio.setAlignment(Qt.AlignCenter)
        self.lbl_vacio.setStyleSheet("color: #6a6d78; font-size: 13px;")
        self.lbl_vacio.hide()
        layout.addWidget(self.lbl_vacio)

        btn_row = QHBoxLayout()

        btn_nuevo = QPushButton("📂  Abrir Video Nuevo...")
        btn_nuevo.setStyleSheet(
            "background-color: #1f6feb; color: #fff; font-weight: bold;"
            " border: 1px solid #3b82f6; padding: 9px 18px;"
        )
        btn_nuevo.clicked.connect(self._abrir_nuevo)
        btn_row.addWidget(btn_nuevo)

        btn_row.addSpacing(8)

        btn_cont = QPushButton("▶  Abrir Seleccionado")
        btn_cont.setStyleSheet("padding: 9px 18px;")
        btn_cont.clicked.connect(self._abrir_seleccionado)
        btn_row.addWidget(btn_cont)

        layout.addLayout(btn_row)

        hint = QLabel("Doble clic en un video de la lista para abrirlo directamente")
        hint.setAlignment(Qt.AlignCenter)
        hint.setStyleSheet("color: #6a6d78; font-size: 11px;")
        layout.addWidget(hint)

    def _load_recents(self):
        recents = load_history()
        self.lista.clear()
        if not recents:
            self.lista.hide()
            self.lbl_vacio.show()
            return
        self.lista.show()
        self.lbl_vacio.hide()
        for entry in recents:
            path = entry.get("path", "")
            last = entry.get("last_opened", "")
            name = os.path.basename(path)
            exists = os.path.exists(path)
            text = f"  📹  {name}\n      {os.path.dirname(path)}\n      Último acceso: {last}"
            if not exists:
                text += "  ⚠ (no encontrado)"
            item = QListWidgetItem(text)
            item.setData(Qt.UserRole, path)
            if not exists:
                item.setForeground(Qt.gray)
            self.lista.addItem(item)

    def _abrir_reciente(self, item: QListWidgetItem):
        path = item.data(Qt.UserRole)
        if not os.path.exists(path):
            QMessageBox.warning(self, "Archivo no encontrado",
                                f"El archivo ya no existe:\n{path}\n\nSe quitará del historial.")
            recents = [r for r in load_history() if r.get("path") != path]
            save_history(recents)
            self._load_recents()
            return
        self.selected_path = path
        self.accept()

    def _abrir_seleccionado(self):
        item = self.lista.currentItem()
        if item:
            self._abrir_reciente(item)
        else:
            QMessageBox.information(self, "Sin selección",
                                    "Selecciona un video de la lista\no usa «Abrir Video Nuevo».")

    def _abrir_nuevo(self):
        path, _ = QFileDialog.getOpenFileName(
            self, "Abrir video", "",
            "Videos (*.mp4 *.avi *.mkv *.mov);;Todos (*.*)"
        )
        if path:
            self.selected_path = path
            self.accept()


# ─────────────────────────────────────────────────────────────────────────────
# DIÁLOGO: IMPORTAR REGISTROS DE OTRO VIDEO
# ─────────────────────────────────────────────────────────────────────────────

class ImportarRegistrosDialog(QDialog):
    """
    Ventana flotante para importar registros desde otro video etiquetado.

    Flujo:
      1. Navega entre videos con registros usando  ◀  ▶
      2. Ve el primer frame con los IDs dibujados
      3. Selecciona registros de la tabla (manual o con el spinbox)
      4. Elige «Crear nuevos» (con IDs frescos) o «Pegar en existente»
      5. Confirma → la ventana se cierra y los cambios quedan en el anotador
    """

    def __init__(self, annotator: "VideoAnnotator", parent=None):
        super().__init__(parent)
        self.annotator = annotator
        self.setWindowTitle("Importar Registros de Otro Video")
        self.setMinimumSize(1180, 740)
        self.setWindowFlags(self.windowFlags() & ~Qt.WindowContextHelpButtonHint)

        self.videos_con_txt: list = []   # [{"path", "name", "registros"}]
        self.video_idx: int = 0
        self.registros_fuente: list = []
        self._bloquear_spin: bool = False

        self._escanear_videos()
        self._build_ui()
        if self.videos_con_txt:
            self._mostrar_video_actual()

    # ── Escaneo de videos disponibles ─────────────────────────────────────

    def _escanear_videos(self):
        recents = load_history()
        self.videos_con_txt = []
        for entry in recents:
            path = entry.get("path", "")
            if not os.path.exists(path):
                continue
            base, _ = os.path.splitext(path)
            txt = base + ".txt"
            if not os.path.exists(txt):
                continue
            regs = self._leer_txt(txt)
            if regs:
                self.videos_con_txt.append({
                    "path": path,
                    "name": os.path.basename(path),
                    "registros": regs,
                })

    @staticmethod
    def _leer_txt(path: str) -> list:
        try:
            with open(path, "r", encoding="utf-8") as f:
                lineas = [ln.rstrip("\n") for ln in f]
        except (OSError, UnicodeDecodeError):
            return []
        registros = []
        if lineas:
            es_header = lineas[0].lower().lstrip().startswith("bbx")
            for ln in (lineas[1:] if es_header else lineas):
                if not ln.strip():
                    continue
                partes = [p.strip() for p in ln.split(";")]
                if len(partes) < 2:
                    continue
                while len(partes) < len(COLUMNAS_TXT):
                    partes.append("")
                reg = {col: partes[i] for i, col in enumerate(COLUMNAS_TXT)}
                try:
                    reg["id"] = int(reg["id"])
                except (TypeError, ValueError):
                    pass
                registros.append(reg)
        return registros

    # ── Construcción de la UI ──────────────────────────────────────────────

    def _build_ui(self):
        main = QVBoxLayout(self)
        main.setSpacing(8)
        main.setContentsMargins(14, 12, 14, 12)

        # ── Sin videos ──
        if not self.videos_con_txt:
            lbl = QLabel(
                "⚠   No se encontraron videos con registros en el historial.\n\n"
                "Abre y etiqueta al menos un video para poder importar sus registros."
            )
            lbl.setAlignment(Qt.AlignCenter)
            lbl.setStyleSheet("font-size: 15px; color: #9aa0ad; padding: 30px;")
            main.addWidget(lbl)
            hrow = QHBoxLayout()
            hrow.addStretch()
            btn_c = QPushButton("Cerrar")
            btn_c.setFixedWidth(110)
            btn_c.clicked.connect(self.reject)
            hrow.addWidget(btn_c)
            hrow.addStretch()
            main.addLayout(hrow)
            return

        # ── Barra de navegación ───────────────────────────────────────────
        nav = QHBoxLayout()

        self.btn_prev = QPushButton("◀")
        self.btn_prev.setFixedWidth(42)
        self.btn_prev.setToolTip("Video anterior")
        self.btn_prev.clicked.connect(self._prev_video)
        nav.addWidget(self.btn_prev)

        self.lbl_nombre = QLabel("")
        self.lbl_nombre.setAlignment(Qt.AlignCenter)
        self.lbl_nombre.setStyleSheet(
            "font-weight: bold; font-size: 15px; color: #8ab4f8;"
        )
        nav.addWidget(self.lbl_nombre, stretch=1)

        self.lbl_idx = QLabel("")
        self.lbl_idx.setFixedWidth(90)
        self.lbl_idx.setAlignment(Qt.AlignCenter)
        self.lbl_idx.setStyleSheet("color: #9aa0ad;")
        nav.addWidget(self.lbl_idx)

        self.btn_next = QPushButton("▶")
        self.btn_next.setFixedWidth(42)
        self.btn_next.setToolTip("Video siguiente")
        self.btn_next.clicked.connect(self._next_video)
        nav.addWidget(self.btn_next)

        main.addLayout(nav)

        sep = QFrame()
        sep.setFrameShape(QFrame.HLine)
        sep.setStyleSheet("color: #3a3d4a;")
        main.addWidget(sep)

        # ── Cuerpo: frame + panel derecho ─────────────────────────────────
        body = QHBoxLayout()
        body.setSpacing(10)

        # Primer frame con IDs
        self.frame_label = QLabel()
        self.frame_label.setAlignment(Qt.AlignCenter)
        self.frame_label.setStyleSheet(
            "background: #0a0a0a; border: 1px solid #3a3d4a; border-radius: 4px;"
        )
        self.frame_label.setMinimumSize(600, 390)
        body.addWidget(self.frame_label, stretch=3)

        # Panel derecho ─────────────────────────────────────────────────
        right = QVBoxLayout()
        right.setSpacing(6)

        lbl_t = QLabel("📋  Registros del video:")
        lbl_t.setStyleSheet("font-weight: bold;")
        right.addWidget(lbl_t)

        self.tabla_regs = QTableWidget()
        self.tabla_regs.setColumnCount(len(COLUMNAS_TXT))
        self.tabla_regs.setHorizontalHeaderLabels(COLUMNAS_TXT)
        self.tabla_regs.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.tabla_regs.setSelectionMode(QAbstractItemView.MultiSelection)
        self.tabla_regs.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.tabla_regs.setAlternatingRowColors(True)
        hdr = self.tabla_regs.horizontalHeader()
        hdr.setSectionResizeMode(QHeaderView.Interactive)
        hdr.setStretchLastSection(True)
        for j, w in enumerate([70, 50]):
            self.tabla_regs.setColumnWidth(j, w)
        for j in range(2, len(COLUMNAS_TXT) - 1):
            self.tabla_regs.setColumnWidth(j, 150)
        self.tabla_regs.itemSelectionChanged.connect(self._on_tabla_seleccion)
        right.addWidget(self.tabla_regs, stretch=1)

        # Spinbox de cantidad + botón «Todos»
        spin_row = QHBoxLayout()
        spin_row.addWidget(QLabel("Cantidad a importar:"))
        self.spin_cant = QSpinBox()
        self.spin_cant.setRange(1, 1)
        self.spin_cant.setValue(1)
        self.spin_cant.setFixedWidth(70)
        self.spin_cant.valueChanged.connect(self._on_spin_changed)
        spin_row.addWidget(self.spin_cant)
        btn_todos = QPushButton("Todos")
        btn_todos.setFixedWidth(72)
        btn_todos.clicked.connect(self._seleccionar_todos)
        spin_row.addWidget(btn_todos)
        spin_row.addStretch()
        right.addLayout(spin_row)

        body.addLayout(right, stretch=2)
        main.addLayout(body, stretch=1)

        # ── Botones de acción ─────────────────────────────────────────────
        sep2 = QFrame()
        sep2.setFrameShape(QFrame.HLine)
        sep2.setStyleSheet("color: #3a3d4a;")
        main.addWidget(sep2)

        btn_row = QHBoxLayout()
        btn_row.setSpacing(8)

        btn_nuevo = QPushButton("✚  Crear nuevo(s) registro(s) copiando selección")
        btn_nuevo.setStyleSheet(
            "background-color: #2e7d4f; color: #fff; padding: 9px;"
            " font-weight: bold; border: 1px solid #3a9d63; border-radius: 5px;"
        )
        btn_nuevo.clicked.connect(self._importar_como_nuevo)
        btn_row.addWidget(btn_nuevo)

        btn_pegar = QPushButton("📋  Pegar en registro existente…")
        btn_pegar.setStyleSheet(
            "background-color: #1a3a5c; color: #8ab4f8; padding: 9px;"
            " font-weight: bold; border: 1px solid #3b6ea8; border-radius: 5px;"
        )
        btn_pegar.clicked.connect(self._pegar_en_existente)
        btn_row.addWidget(btn_pegar)

        btn_cancel = QPushButton("✖  Cancelar")
        btn_cancel.setStyleSheet(
            "color: #ff6b6b; padding: 9px;"
            " border: 1px solid #803030; border-radius: 5px;"
        )
        btn_cancel.clicked.connect(self.reject)
        btn_row.addWidget(btn_cancel)

        main.addLayout(btn_row)

    # ── Navegación entre videos ───────────────────────────────────────────

    def _prev_video(self):
        if self.video_idx > 0:
            self.video_idx -= 1
            self._mostrar_video_actual()

    def _next_video(self):
        if self.video_idx < len(self.videos_con_txt) - 1:
            self.video_idx += 1
            self._mostrar_video_actual()

    def _mostrar_video_actual(self):
        entry = self.videos_con_txt[self.video_idx]
        total = len(self.videos_con_txt)

        self.lbl_nombre.setText(entry["name"])
        self.lbl_idx.setText(f"{self.video_idx + 1} / {total}")
        self.btn_prev.setEnabled(self.video_idx > 0)
        self.btn_next.setEnabled(self.video_idx < total - 1)

        self.registros_fuente = entry["registros"]
        self._llenar_tabla()
        self._cargar_primer_frame(entry["path"])

    # ── Tabla de registros ────────────────────────────────────────────────

    def _llenar_tabla(self):
        self.tabla_regs.clearContents()
        self.tabla_regs.setRowCount(len(self.registros_fuente))
        for i, reg in enumerate(self.registros_fuente):
            for j, col in enumerate(COLUMNAS_TXT):
                val = str(reg.get(col, ""))
                item = QTableWidgetItem(val)
                item.setToolTip(val)
                self.tabla_regs.setItem(i, j, item)
        n = max(1, len(self.registros_fuente))
        self._bloquear_spin = True
        self.spin_cant.setRange(1, n)
        self.spin_cant.setValue(1)
        self._bloquear_spin = False
        if self.registros_fuente:
            self.tabla_regs.selectRow(0)

    def _on_spin_changed(self, n: int):
        if self._bloquear_spin:
            return
        self.tabla_regs.clearSelection()
        for i in range(min(n, self.tabla_regs.rowCount())):
            self.tabla_regs.selectRow(i)

    def _on_tabla_seleccion(self):
        n = len(set(idx.row() for idx in self.tabla_regs.selectedIndexes()))
        if n > 0:
            self._bloquear_spin = True
            self.spin_cant.setValue(n)
            self._bloquear_spin = False

    def _seleccionar_todos(self):
        self.tabla_regs.selectAll()

    def _get_seleccionados(self) -> list:
        rows = sorted(set(idx.row() for idx in self.tabla_regs.selectedIndexes()))
        return [self.registros_fuente[r] for r in rows if r < len(self.registros_fuente)]

    # ── Primer frame con IDs ──────────────────────────────────────────────

    def _cargar_primer_frame(self, video_path: str):
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            self.frame_label.setText("⚠  No se pudo abrir el video.")
            return
        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
        ret, frame = cap.read()
        cap.release()
        if not ret:
            self.frame_label.setText("⚠  No se pudo leer el frame.")
            return

        frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        fh, fw = frame.shape[:2]

        for reg in self.registros_fuente:
            try:
                bx, by = [int(float(v.strip()))
                          for v in str(reg.get("bbx", "")).split(",")[:2]]
                bx = max(0, min(bx, fw - 1))
                by = max(0, min(by, fh - 1))
                cv2.circle(frame, (bx, by), 10, (255, 215, 0), 2)
                cv2.putText(
                    frame,
                    f"ID {reg.get('id', '?')}",
                    (bx + 13, by - 8),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 215, 0), 2,
                )
            except (ValueError, TypeError):
                pass

        lw = max(1, self.frame_label.width())
        lh = max(1, self.frame_label.height())
        ratio = min(lw / fw, lh / fh)
        nw, nh = max(1, int(fw * ratio)), max(1, int(fh * ratio))
        resized = cv2.resize(frame, (nw, nh))
        qimg = QImage(resized.data, nw, nh, 3 * nw, QImage.Format_RGB888).copy()
        self.frame_label.setPixmap(QPixmap.fromImage(qimg))

    def showEvent(self, event):
        """Re-renderiza el frame una vez que la ventana ya tiene su tamaño final."""
        super().showEvent(event)
        if self.videos_con_txt:
            self._cargar_primer_frame(self.videos_con_txt[self.video_idx]["path"])

    def resizeEvent(self, event):
        super().resizeEvent(event)
        if self.videos_con_txt:
            self._cargar_primer_frame(self.videos_con_txt[self.video_idx]["path"])

    # ── Acciones ──────────────────────────────────────────────────────────

    def _importar_como_nuevo(self):
        seleccionados = self._get_seleccionados()
        if not seleccionados:
            QMessageBox.warning(self, "Sin selección",
                                "Seleccione al menos un registro de la tabla.")
            return

        dlg = ElegirCamposDialog(len(seleccionados), parent=self)
        if dlg.exec_() != QDialog.Accepted:
            return

        next_id = self.annotator._siguiente_id_disponible()
        nuevos = []
        for reg in seleccionados:
            nuevo = {}
            for col in COLUMNAS_TXT:
                if col == "id":
                    nuevo[col] = next_id
                elif col == "bbx":
                    nuevo[col] = reg.get("bbx", "") if dlg.incluir_bbx else ""
                elif col in dlg.campos_seleccionados:
                    nuevo[col] = reg.get(col, "")
                else:
                    nuevo[col] = ""
            nuevos.append(nuevo)
            next_id += 1

        self.annotator.registros.extend(nuevos)
        self.annotator._refrescar_tabla()
        self.annotator._autosave()
        self.annotator.status_label.setText(
            f"✔ {len(nuevos)} registro(s) importado(s) con nuevos IDs. 💾 Autoguardado."
        )
        self.accept()

    def _pegar_en_existente(self):
        if not self.annotator.registros:
            QMessageBox.warning(
                self, "Sin registros destino",
                "El video actual no tiene registros.\n"
                "Use «Crear nuevo(s)» para importar."
            )
            return

        seleccionados = self._get_seleccionados()
        if not seleccionados:
            QMessageBox.warning(self, "Sin selección",
                                "Seleccione al menos un registro de la tabla.")
            return

        if len(seleccionados) > 1:
            QMessageBox.information(
                self, "Un registro a la vez",
                "Para pegar en un registro existente seleccione\n"
                "un único registro fuente.\n\n"
                "Para importar varios, use «Crear nuevo(s)»."
            )
            return

        dlg = PegarEnExistenteDialog(
            seleccionados[0],
            self.annotator.registros,
            parent=self,
        )
        if dlg.exec_() != QDialog.Accepted:
            return

        idx = dlg.idx_destino_seleccionado
        destino = self.annotator.registros[idx]
        for campo in dlg.campos_seleccionados:
            if campo != "id":
                destino[campo] = seleccionados[0].get(campo, "")

        self.annotator._refrescar_tabla()
        self.annotator._autosave()
        self.annotator.status_label.setText(
            f"✔ Datos pegados en registro #{idx + 1}. 💾 Autoguardado."
        )
        self.accept()


# ─────────────────────────────────────────────────────────────────────────────
# DIÁLOGO: ELEGIR QUÉ CAMPOS COPIAR   (usado al «Crear nuevo»)
# ─────────────────────────────────────────────────────────────────────────────

class ElegirCamposDialog(QDialog):
    """Permite al usuario elegir qué campos del registro fuente copiar."""

    def __init__(self, n_registros: int, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Elegir datos a copiar")
        self.setMinimumSize(440, 380)
        self.setWindowFlags(self.windowFlags() & ~Qt.WindowContextHelpButtonHint)
        self.campos_seleccionados: list = []
        self.incluir_bbx: bool = False
        self._build_ui(n_registros)

    def _build_ui(self, n: int):
        layout = QVBoxLayout(self)
        layout.setSpacing(8)
        layout.setContentsMargins(20, 16, 20, 14)

        lbl = QLabel(
            f"Selecciona qué campos deseas copiar\n"
            f"({n} registro(s) se crearán con nuevos IDs.)"
        )
        lbl.setStyleSheet("font-weight: bold; margin-bottom: 4px;")
        layout.addWidget(lbl)

        sep = QFrame()
        sep.setFrameShape(QFrame.HLine)
        sep.setStyleSheet("color: #3a3d4a;")
        layout.addWidget(sep)

        self.checks: dict = {}

        # BBX es opcional (puede que el usuario quiera posición diferente)
        chk_bbx = QCheckBox("bbx  (posición / coordenadas en el video)")
        chk_bbx.setChecked(False)
        layout.addWidget(chk_bbx)
        self.checks["bbx"] = chk_bbx

        # Campos de datos (excepto bbx, id y tiempo — estos son casos especiales)
        for col in COLUMNAS_TXT:
            if col in ("bbx", "id", "tiempo etiquetado (hh:mm:ss)"):
                continue
            chk = QCheckBox(col)
            chk.setChecked(True)
            layout.addWidget(chk)
            self.checks[col] = chk

        chk_tiempo = QCheckBox("tiempo etiquetado (hh:mm:ss)")
        chk_tiempo.setChecked(False)
        layout.addWidget(chk_tiempo)
        self.checks["tiempo etiquetado (hh:mm:ss)"] = chk_tiempo

        layout.addStretch()

        sep2 = QFrame()
        sep2.setFrameShape(QFrame.HLine)
        sep2.setStyleSheet("color: #3a3d4a;")
        layout.addWidget(sep2)

        btn_row = QHBoxLayout()
        btn_ok = QPushButton("✔  Importar")
        btn_ok.setStyleSheet(
            "background-color: #2e7d4f; color: #fff; padding: 8px;"
            " font-weight: bold; border: 1px solid #3a9d63; border-radius: 5px;"
        )
        btn_ok.clicked.connect(self._confirmar)
        btn_row.addWidget(btn_ok)

        btn_cancel = QPushButton("✖  Cancelar")
        btn_cancel.setStyleSheet(
            "color: #ff6b6b; padding: 8px;"
            " border: 1px solid #803030; border-radius: 5px;"
        )
        btn_cancel.clicked.connect(self.reject)
        btn_row.addWidget(btn_cancel)
        layout.addLayout(btn_row)

    def _confirmar(self):
        self.campos_seleccionados = [
            col for col, chk in self.checks.items()
            if chk.isChecked() and col != "bbx"
        ]
        self.incluir_bbx = self.checks["bbx"].isChecked()
        if not self.campos_seleccionados and not self.incluir_bbx:
            QMessageBox.warning(self, "Sin campos",
                                "Seleccione al menos un campo para copiar.")
            return
        self.accept()


# ─────────────────────────────────────────────────────────────────────────────
# DIÁLOGO: PEGAR EN REGISTRO EXISTENTE
# ─────────────────────────────────────────────────────────────────────────────

class PegarEnExistenteDialog(QDialog):
    """El usuario elige el registro destino y los campos a sobrescribir."""

    def __init__(self, reg_fuente: dict, registros_destino: list, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Pegar en registro existente")
        self.setMinimumSize(540, 480)
        self.setWindowFlags(self.windowFlags() & ~Qt.WindowContextHelpButtonHint)
        self.reg_fuente = reg_fuente
        self.registros_destino = registros_destino
        self.idx_destino_seleccionado: int = 0
        self.campos_seleccionados: list = []
        self._build_ui()

    def _build_ui(self):
        layout = QVBoxLayout(self)
        layout.setSpacing(8)
        layout.setContentsMargins(20, 16, 20, 14)

        lbl_src = QLabel(
            f"Origen:  ID {self.reg_fuente.get('id', '?')}"
            f"  |  bbx: {self.reg_fuente.get('bbx', '')}"
        )
        lbl_src.setStyleSheet("color: #8ab4f8; font-weight: bold;")
        layout.addWidget(lbl_src)

        sep = QFrame()
        sep.setFrameShape(QFrame.HLine)
        sep.setStyleSheet("color: #3a3d4a;")
        layout.addWidget(sep)

        # Combo para elegir el registro destino
        dest_row = QHBoxLayout()
        dest_row.addWidget(QLabel("Pegar en registro:"))
        self.combo_destino = QComboBox()
        for reg in self.registros_destino:
            bbx  = reg.get("bbx", "")
            desc = str(reg.get("descripcion", ""))[:35]
            self.combo_destino.addItem(
                f"ID {reg.get('id', '?')}  |  bbx: {bbx}  |  {desc}"
            )
        dest_row.addWidget(self.combo_destino, stretch=1)
        layout.addLayout(dest_row)

        sep2 = QFrame()
        sep2.setFrameShape(QFrame.HLine)
        sep2.setStyleSheet("color: #3a3d4a;")
        layout.addWidget(sep2)

        lbl_c = QLabel("Campos a sobrescribir en el destino:")
        lbl_c.setStyleSheet("font-weight: bold;")
        layout.addWidget(lbl_c)

        self.checks: dict = {}
        for col in COLUMNAS_TXT:
            if col in ("id", "bbx"):
                continue
            val = str(self.reg_fuente.get(col, ""))[:55]
            chk = QCheckBox(f'{col}   ←   "{val}"')
            chk.setChecked(True)
            layout.addWidget(chk)
            self.checks[col] = chk

        layout.addStretch()

        sep3 = QFrame()
        sep3.setFrameShape(QFrame.HLine)
        sep3.setStyleSheet("color: #3a3d4a;")
        layout.addWidget(sep3)

        btn_row = QHBoxLayout()
        btn_ok = QPushButton("✔  Pegar campos")
        btn_ok.setStyleSheet(
            "background-color: #1a3a5c; color: #8ab4f8; padding: 8px;"
            " font-weight: bold; border: 1px solid #3b6ea8; border-radius: 5px;"
        )
        btn_ok.clicked.connect(self._confirmar)
        btn_row.addWidget(btn_ok)

        btn_cancel = QPushButton("✖  Cancelar")
        btn_cancel.setStyleSheet(
            "color: #ff6b6b; padding: 8px;"
            " border: 1px solid #803030; border-radius: 5px;"
        )
        btn_cancel.clicked.connect(self.reject)
        btn_row.addWidget(btn_cancel)
        layout.addLayout(btn_row)

    def _confirmar(self):
        self.idx_destino_seleccionado = self.combo_destino.currentIndex()
        self.campos_seleccionados = [
            col for col, chk in self.checks.items() if chk.isChecked()
        ]
        if not self.campos_seleccionados:
            QMessageBox.warning(self, "Sin campos",
                                "Seleccione al menos un campo para sobrescribir.")
            return
        self.accept()


# ─────────────────────────────────────────────────────────────────────────────
# DIÁLOGO: PATRONES DE INICIO PARA CAMPOS IA
# ─────────────────────────────────────────────────────────────────────────────

# ─────────────────────────────────────────────────────────────────────────────
# IA: ANALISIS Y REVISION DE REGISTROS
# ─────────────────────────────────────────────────────────────────────────────

def _log_ia(msg: str):
    """Imprime en consola el avance/errores de la IA (visible si se corre desde terminal)."""
    try:
        print(f"[IA {datetime.datetime.now():%H:%M:%S}] {msg}", flush=True)
    except Exception:
        pass


class AIAnalysisWorker(QObject):
    """Consulta OpenAI sin bloquear la interfaz."""

    resultado = pyqtSignal(dict)
    progreso = pyqtSignal(str)
    error = pyqtSignal(str)
    terminado = pyqtSignal()

    def __init__(self, video_path: str, puntos: list, ejemplos_texto: str = "", tracking_data: dict | None = None):
        super().__init__()
        self.video_path = video_path
        self.puntos = puntos
        self.ejemplos_texto = ejemplos_texto
        self.tracking_data = tracking_data or {}
        self.model = os.getenv("OPENAI_MODEL", AI_MODEL)
        self._cancelado = False

    def cancelar(self):
        self._cancelado = True

    def _prompt_sin_caracteres_especiales(self) -> str:
        return (
            "\n\nRESTRICCION DE CARACTERES:\n"
            "- En los campos descripcion, atributos_fisicos, estado_psicologico_actitud, "
            "accion_atomica e inferencia_contextual usa solo letras sin acentos, numeros y espacios.\n"
            "- No uses n con tilde, letras con acento, signos de puntuacion ni caracteres especiales.\n"
            "- Ejemplos prohibidos en esos campos: ñ, á, é, í, ó, ú, ¿, ?, ¡, !, ., ,, :, ;, -, /, comillas y parentesis.\n"
            "- Si necesitas escribir ñ, usa n. Si necesitas una vocal acentuada, escribela sin acento.\n"
        )

    def _prompt_estructura_campos(self) -> str:
        return (
            "\n\nESTRUCTURA OBLIGATORIA DE LOS CAMPOS:\n"
            "- La informacion entre corchetes ya se proporciona y no debes reescribir explicaciones sobre ella.\n"
            "- La informacion entre parentesis son precisiones para redactar cada campo.\n"
            "- Las partes con guion bajo son la parte que debes completar.\n"
            "- Las llaves indican opciones de arranque; elige una de esas opciones segun convenga.\n"
            "- Respeta esta estructura semantica en cada campo:\n"
            "  descripcion -> El sujeto ___ algo de descripcion fisica del primer frame de donde se encontraba y algo mas ambiguo e incompleto que la hipotesis\n"
            "  atributos_fisicos -> Se identifica ___ sexo aparente de la persona si es visible o persona no identificable si no es claro de unos ___ descripcion de edad aparente viste o su vestimenta es ___ describe la vestimenta de la persona\n"
            "  estado_psicologico_actitud -> Elige una entrada entre Se encuentra Muestra un comportamiento Se nota y luego describe el comportamiento observado durante el video\n"
            "  accion_atomica -> Elige una entrada entre La persona refiriendote a su sexo aparente El sujeto La persona y luego describe la accion atomica observada durante el video\n"
            "  inferencia_contextual -> Elige una entrada entre Se puede decir Se puede inferir Probablemente la persona Su comportamiento sugiere La combinacion de sus actitudes y circunstancias sugieren y luego redacta una prediccion detallada y cautelosa basada en el video\n"
            "- Objetivo final por registro siguiendo el orden del TXT:\n"
            "  [Ubicacion Pixel];[ID];El sujeto ___;Se identifica ___ de unos ___ viste ___;{Se encuentra o Muestra un comportamiento o Se nota} ___;{La persona o El sujeto} ___;{Se puede decir o Se puede inferir o Probablemente la persona o Su comportamiento sugiere o La combinacion de sus actitudes y circunstancias sugieren} ___\n"
            "- No uses punto y coma dentro de los campos.\n"
            "- Mantente prudente: descripcion debe quedar mas ambigua e incompleta que la inferencia.\n"
            "- La descripcion y atributos fisicos se basan en el primer frame; estado, accion e inferencia se basan en el video completo.\n"
        )

    def _aplicar_estructura_obligatoria(self, registro: dict) -> dict:
        registro = limpiar_registro_ia_sin_especiales(registro)

        def asegurar_prefijo(texto: str, prefijo: str) -> str:
            texto = limpiar_texto_ia_sin_especiales(texto)
            prefijo_limpio = limpiar_texto_ia_sin_especiales(prefijo)
            if texto.lower().startswith(prefijo_limpio.lower()):
                return texto
            return limpiar_texto_ia_sin_especiales(f"{prefijo_limpio} {texto}")

        def inicia_con_alguna(texto: str, opciones: list[str]) -> str | None:
            limpio = limpiar_texto_ia_sin_especiales(texto).lower()
            for opcion in opciones:
                opcion_limpia = limpiar_texto_ia_sin_especiales(opcion)
                if limpio.startswith(opcion_limpia.lower()):
                    return opcion_limpia
            return None

        registro["descripcion"] = asegurar_prefijo(
            registro.get("descripcion", ""),
            "El sujeto",
        )

        atributos = limpiar_texto_ia_sin_especiales(registro.get("atributos fisicos", ""))
        atributos_lower = f" {atributos.lower()} "
        sexo_terms = [
            " hombre ", " mujer ", " masculino ", " femenina ",
            " persona ", " sujeto ", " no identificable ",
        ]
        if not atributos.lower().startswith("se identifica"):
            atributos = f"Se identifica persona no identificable de unos edad no evidente viste {atributos}".strip()
        elif not any(term in atributos_lower for term in sexo_terms):
            resto = atributos[len("Se identifica"):].strip()
            atributos = f"Se identifica persona no identificable {resto}".strip()

        atributos_lower = atributos.lower()
        if " de unos " not in atributos_lower:
            atributos = f"{atributos} de unos edad no evidente"
        atributos_lower = atributos.lower()
        if " viste " not in atributos_lower and " su vestimenta es " not in atributos_lower:
            atributos = f"{atributos} viste vestimenta no evidente"
        registro["atributos fisicos"] = limpiar_texto_ia_sin_especiales(atributos)

        opciones_estado = ["Se encuentra", "Muestra un comportamiento", "Se nota"]
        estado = limpiar_texto_ia_sin_especiales(registro.get("Estado psicologico/actitud", ""))
        if not inicia_con_alguna(estado, opciones_estado):
            estado = f"Se nota {estado}"
        registro["Estado psicologico/actitud"] = limpiar_texto_ia_sin_especiales(estado)

        opciones_accion = ["La persona", "El sujeto"]
        accion = limpiar_texto_ia_sin_especiales(registro.get("Accion atomica", ""))
        if not inicia_con_alguna(accion, opciones_accion):
            accion = f"El sujeto {accion}"
        registro["Accion atomica"] = limpiar_texto_ia_sin_especiales(accion)

        opciones_inferencia = [
            "Se puede decir",
            "Se puede inferir",
            "Probablemente la persona",
            "Su comportamiento sugiere",
            "La combinacion de sus actitudes y circunstancias sugieren",
        ]
        inferencia = limpiar_texto_ia_sin_especiales(registro.get("Inferencia contextual", ""))
        if not inicia_con_alguna(inferencia, opciones_inferencia):
            inferencia = f"Se puede inferir {inferencia}"
        registro["Inferencia contextual"] = limpiar_texto_ia_sin_especiales(inferencia)

        return registro

    def run(self):
        try:
            try:
                from openai import OpenAI
            except ImportError as exc:
                raise RuntimeError(
                    "Falta instalar el paquete de OpenAI. Ejecute: pip install openai"
                ) from exc

            api_key = obtener_api_key()
            if not api_key:
                raise RuntimeError(
                    "No se encontro la API key de OpenAI. Defina la variable de entorno "
                    "OPENAI_API_KEY, o cree un archivo 'openai_api_key.txt' junto al "
                    "programa con la key dentro, o rellene OPENAI_API_KEY_INYECTADA."
                )

            if not self.puntos:
                raise RuntimeError("No hay puntos para analizar.")

            timeout_s = float(os.getenv("AI_OPENAI_TIMEOUT", "180"))
            client = OpenAI(api_key=api_key, timeout=timeout_s, max_retries=2)
            _log_ia(
                f"API key OK. Cliente listo (modelo={self.model}, timeout={timeout_s:.0f}s). "
                f"Analizando {len(self.puntos)} punto(s)..."
            )
            self.progreso.emit(
                f"Preparando lote IA con {len(self.puntos)} punto(s)..."
            )

            if self._cancelado:
                return

            registros = self._analizar_lote(client)

            if self._cancelado:
                return

            self.progreso.emit(
                f"Respuesta recibida. Cargando {len(registros)} registro(s)..."
            )

            for registro in registros:
                self.resultado.emit(registro)

        except Exception as exc:
            _log_ia("EXCEPCION en el worker de IA:\n" + traceback.format_exc())
            self.error.emit(str(exc))
        finally:
            self.terminado.emit()


    def _estimar_tokens_punto(self, imagenes, resumen):
        """Estimacion aproximada de tokens de un punto (imagenes + texto)."""
        img_tok = sum(85 if im.get("detail") == "low" else 1000 for im in imagenes)
        txt = len(resumen or "") + sum(len(im.get("label", "")) for im in imagenes) + 300
        return img_tok + txt // 4

    def _ajustar_imagenes_a_presupuesto(self, imagenes, presupuesto):
        """Si un punto por si solo excede el presupuesto, recorta sus imagenes de tracking."""
        tope = max(2000, presupuesto - 1500)

        def costo(imgs):
            return sum(85 if im.get("detail") == "low" else 1000 for im in imgs)

        if len(imagenes) <= 2 or costo(imagenes) <= tope:
            return imagenes
        fijas = imagenes[:2]            # general (low) + recorte del primer frame (high)
        track = imagenes[2:]           # imagenes de tracking (low)
        libre = max(85, tope - costo(fijas))
        n = max(1, int(libre // 85))
        if n >= len(track):
            return imagenes
        if n == 1:
            sel = [0]
        else:
            sel = sorted({int(round(i * (len(track) - 1) / (n - 1))) for i in range(n)})
        _log_ia(f"Punto pesado: recorto tracking de {len(track)} a {len(sel)} imagen(es).")
        return fijas + [track[i] for i in sel]

    def _esperar_tpm(self, tokens, limite):
        """Espera lo necesario para no superar el limite de tokens por minuto (TPM)."""
        if not hasattr(self, "_tpm_log"):
            self._tpm_log = []
        while not self._cancelado:
            ahora = time.time()
            self._tpm_log = [(t, n) for (t, n) in self._tpm_log if ahora - t < 60.0]
            usados = sum(n for _, n in self._tpm_log)
            if not self._tpm_log or usados + tokens <= limite:
                return
            espera = max(1.0, 60.0 - (ahora - self._tpm_log[0][0]) + 0.5)
            self.progreso.emit(
                f"Limite de tokens/min; esperando {int(espera)}s antes del siguiente lote..."
            )
            _log_ia(f"TPM throttle: {usados}+{tokens}>{limite}; espero {espera:.0f}s.")
            fin = time.time() + espera
            while time.time() < fin and not self._cancelado:
                time.sleep(0.2)

    def _analizar_lote(self, client) -> list:
        """Divide los puntos en lotes que respeten el limite de tokens (TPM) y envia
        cada lote en una peticion separada, esperando entre ellas si hace falta."""
        # 1) Preparar imagenes y estimar tokens de cada punto (una sola vez)
        datos = []  # (punto, imagenes, resumen, tokens)
        total = len(self.puntos)
        for idx, punto in enumerate(self.puntos, start=1):
            if self._cancelado:
                return []
            self.progreso.emit(
                f"Preparando imagenes del ID {punto.get('id')} ({idx}/{total})..."
            )
            imagenes, resumen = self._imagenes_del_punto(punto)
            imagenes = self._ajustar_imagenes_a_presupuesto(imagenes, AI_TOKEN_BUDGET)
            datos.append(
                (punto, imagenes, resumen, self._estimar_tokens_punto(imagenes, resumen))
            )

        # 2) Agrupar en lotes cuyo total (entrada + salida + prompt) <= presupuesto
        overhead_prompt = 600 + len(self.ejemplos_texto or "") // 4
        salida_por_punto = 950
        lotes, actual, suma = [], [], 0
        for d in datos:
            costo = d[3] + salida_por_punto
            if actual and (suma + costo + overhead_prompt) > AI_TOKEN_BUDGET:
                lotes.append(actual)
                actual, suma = [], 0
            actual.append(d)
            suma += costo
        if actual:
            lotes.append(actual)

        _log_ia(
            f"{total} punto(s) divididos en {len(lotes)} peticion(es) "
            f"(presupuesto {AI_TOKEN_BUDGET} tok, limite TPM {AI_TPM_LIMIT})."
        )

        # 3) Enviar cada lote respetando el TPM
        self._tpm_log = []
        todos = []
        for i, lote in enumerate(lotes, start=1):
            if self._cancelado:
                break
            est = sum(d[3] + salida_por_punto for d in lote) + overhead_prompt
            self._esperar_tpm(est, AI_TPM_LIMIT)
            todos.extend(self._analizar_chunk(client, lote, i, len(lotes)))
            self._tpm_log.append((time.time(), est))

        todos.sort(key=lambda r: int(r.get("_queue_index", 0)))
        usados_qi = {int(r.get("_queue_index", -1)) for r in todos}
        faltantes = [
            str(p.get("id")) for p in self.puntos
            if p.get("queue_index") not in usados_qi
        ]
        if faltantes:
            self.error.emit(
                "OpenAI no devolvio resultado para los ID: " + ", ".join(faltantes)
            )
        if not todos:
            raise RuntimeError("OpenAI no devolvio ningun registro usable.")
        return todos

    def _analizar_chunk(self, client, lote, idx_lote=1, total_lotes=1) -> list:
        """Envia un subconjunto de puntos (con imagenes ya preparadas) en una peticion."""
        lookup_puntos = {
            int(p.get("queue_index")): p
            for (p, _img, _res, _tok) in lote
            if p.get("queue_index") is not None
        }

        content = [
            {
                "type": "input_text",
                "text": self._prompt_para_lote([d[0] for d in lote]),
            }
        ]

        for idx, (punto, imagenes, resumen_tracking, _tok) in enumerate(lote, start=1):
            if self._cancelado:
                return []
            content.append({
                "type": "input_text",
                "text": (
                    f"PUNTO {idx}\n"
                    f"queue_index={punto.get('queue_index')}\n"
                    f"id={punto.get('id')}\n"
                    f"coordenadas={punto.get('bbx')}\n"
                    f"tiempo={punto.get('tiempo')}\n"
                    f"{resumen_tracking}\n"
                    "A continuacion se envian imagenes del primer frame para describir la apariencia fisica "
                    "y una secuencia de tracking del mismo sujeto tomada del video original a razon aproximada "
                    f"de {AI_TRACK_SAMPLE_FPS:g} fps para inferir comportamiento, accion atomica e inferencia contextual."
                ),
            })
            for img in imagenes:
                label = img.get("label", "")
                if label:
                    content.append({"type": "input_text", "text": label})
                content.append({
                    "type": "input_image",
                    "image_url": img["data_url"],
                    "detail": img["detail"],
                })

        schema = {
            "type": "json_schema",
            "name": "registros_etiquetado_ia_lote",
            "strict": True,
            "schema": {
                "type": "object",
                "additionalProperties": False,
                "properties": {
                    "registros": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "additionalProperties": False,
                            "properties": {
                                "queue_index": {"type": "integer"},
                                "coordenadas": {"type": "string"},
                                "id": {"type": "integer"},
                                "descripcion": {"type": "string"},
                                "atributos_fisicos": {"type": "string"},
                                "estado_psicologico_actitud": {"type": "string"},
                                "accion_atomica": {"type": "string"},
                                "inferencia_contextual": {"type": "string"},
                                "tiempo_etiquetado": {"type": "string"},
                            },
                            "required": [
                                "queue_index",
                                "coordenadas",
                                "id",
                                "descripcion",
                                "atributos_fisicos",
                                "estado_psicologico_actitud",
                                "accion_atomica",
                                "inferencia_contextual",
                                "tiempo_etiquetado",
                            ],
                        },
                    }
                },
                "required": ["registros"],
            },
        }

        n_imgs = sum(1 for c in content if c.get("type") == "input_image")
        payload_mb = sum(
            len(c.get("image_url", "")) for c in content if c.get("type") == "input_image"
        ) / 1_000_000.0
        self.progreso.emit(
            f"Enviando lote {idx_lote}/{total_lotes} ({len(lote)} punto(s), "
            f"{n_imgs} imagen(es)) a OpenAI. Esperando respuesta..."
        )
        _log_ia(
            f"Lote {idx_lote}/{total_lotes}: {len(lote)} punto(s), {n_imgs} imagen(es), "
            f"~{payload_mb:.1f} MB. Esperando respuesta de OpenAI..."
        )
        _t0 = time.time()
        try:
            response = client.responses.create(
                model=self.model,
                input=[{"role": "user", "content": content}],
                text={"format": schema},
                max_output_tokens=min(16000, max(2200, 950 * len(lote))),
            )
        except Exception as exc:
            _log_ia(
                f"FALLO lote {idx_lote}/{total_lotes} tras {time.time() - _t0:.1f}s: "
                f"{type(exc).__name__}: {exc}"
            )
            raise
        _log_ia(f"Lote {idx_lote}/{total_lotes}: respuesta en {time.time() - _t0:.1f}s.")

        data = self._json_desde_respuesta(response)
        items = data.get("registros", [])
        if not isinstance(items, list):
            raise RuntimeError("OpenAI no devolvio una lista valida de registros.")

        registros = []
        queue_indices_usados = set()

        for item in items:
            try:
                queue_index = int(item.get("queue_index"))
            except (TypeError, ValueError):
                continue

            punto = lookup_puntos.get(queue_index)
            if not punto:
                continue

            registro = self._registro_desde_json(item, punto)
            registro["_source_index"] = punto.get("source_index")
            registro["_queue_index"] = queue_index
            registro["_linea_txt"] = ";".join(
                str(registro.get(col, "")) for col in COLUMNAS_TXT
            )

            registros.append(registro)
            queue_indices_usados.add(queue_index)

        return registros

    def _prompt_para_lote(self, lote_puntos=None) -> str:
        puntos_lote = lote_puntos if lote_puntos is not None else self.puntos
        ejemplos = self.ejemplos_texto.strip()
        if ejemplos:
            ejemplos = (
                "\n\nEJEMPLOS DE ESTILO PROPORCIONADOS POR EL USUARIO:\n"
                f"{ejemplos}\n"
                "Usa estos ejemplos solo como referencia de redaccion, nivel de detalle y tono. "
                "No copies frases si no corresponden al video actual."
            )

        puntos_txt = []
        for punto in puntos_lote:
            puntos_txt.append(
                f"- queue_index={punto.get('queue_index')}; "
                f"id={punto.get('id')}; "
                f"coordenadas={punto.get('bbx')}; "
                f"tiempo={punto.get('tiempo')}"
            )

        return (
            "Eres un asistente para etiquetado de video de vigilancia observacion.\n"
            "Recibiras varios puntos de un mismo video. Para cada punto recibiras dos cosas: \n"
            "1. Imagenes del primer frame con el sujeto marcado para descripcion y atributos fisicos.\n"
            f"2. Una secuencia ordenada de imagenes de tracking del mismo sujeto extraidas del video original a razon aproximada de {AI_TRACK_SAMPLE_FPS:g} fps. Cada imagen de tracking combina un frame marcado y un recorte del mismo sujeto.\n\n"
            "Debes analizar TODOS los puntos y devolver exactamente un registro por cada punto.\n"
            "Es obligatorio conservar el mismo queue_index de cada punto para poder relacionar la respuesta con la tabla del programa.\n\n"
            "Regla clave de interpretacion visual:\n"
            "- La descripcion y los atributos fisicos se redactan SOLO con base en el primer frame.\n"
            "- Estado psicologico actitud, accion atomica e inferencia contextual se redactan con base en la secuencia de tracking del video original.\n"
            "- No cambies de persona. Todas las imagenes de tracking de un punto corresponden al mismo sujeto seguido desde el primer frame.\n"
            "- Si el seguimiento se pierde o la persona deja de verse con claridad, no inventes: usa una redaccion cautelosa y marca lo no evidente.\n\n"
            "Formato conceptual de cada registro:\n"
            "Coordenadas; id; descripcion; atributos fisicos; Estado psicologico actitud; Accion atomica; Inferencia contextual; tiempo etiquetado hh mm ss.\n\n"
            "Reglas de redaccion:\n"
            "- La descripcion debe incluir algo de descripcion fisica visible, ubicacion aproximada en la escena y una observacion prudente y ambigua.\n"
            "- Atributos fisicos: incluye sexo aparente si es visible, edad aproximada aparente y vestimenta. Si no es visible, dilo de forma prudente.\n"
            "- Estado psicologico actitud: describe solo actitud observable o aparente durante el video. Si no hay evidencia, escribe no evidente.\n"
            "- Accion atomica: una accion corta y concreta observada en la secuencia de tracking.\n"
            "- Inferencia contextual: hipotesis breve y cautelosa basada en la accion del video.\n"
            "- No uses punto y coma dentro de los campos.\n"
            "- No dejes puntos sin analizar.\n"
            + self._prompt_estructura_campos()
            + self._prompt_sin_caracteres_especiales()
            + "\n\nPuntos a analizar:\n"
            + "\n".join(puntos_txt)
            + "\n\nDevuelve solo el JSON solicitado por el esquema."
            + ejemplos
        )

    def _analizar_punto(self, client, punto: dict) -> dict:
        imagenes = self._imagenes_del_punto(punto)
        prompt = self._prompt_para_punto(punto)
        content = [{"type": "input_text", "text": prompt}]

        for img in self._imagenes_contexto_video_general():
            label = img.get("label", "")
            if label:
                content.append({"type": "input_text", "text": label})
            content.append({
                "type": "input_image",
                "image_url": img["data_url"],
                "detail": img["detail"],
            })

        for img in imagenes:
            label = img.get("label", "")
            if label:
                content.append({"type": "input_text", "text": label})
            content.append({
                "type": "input_image",
                "image_url": img["data_url"],
                "detail": img["detail"],
            })

        schema = {
            "type": "json_schema",
            "name": "registro_etiquetado_ia",
            "strict": True,
            "schema": {
                "type": "object",
                "additionalProperties": False,
                "properties": {
                    "coordenadas": {"type": "string"},
                    "id": {"type": "integer"},
                    "descripcion": {"type": "string"},
                    "atributos_fisicos": {"type": "string"},
                    "estado_psicologico_actitud": {"type": "string"},
                    "accion_atomica": {"type": "string"},
                    "inferencia_contextual": {"type": "string"},
                    "tiempo_etiquetado": {"type": "string"},
                },
                "required": [
                    "coordenadas",
                    "id",
                    "descripcion",
                    "atributos_fisicos",
                    "estado_psicologico_actitud",
                    "accion_atomica",
                    "inferencia_contextual",
                    "tiempo_etiquetado",
                ],
            },
        }

        response = client.responses.create(
            model=self.model,
            input=[{"role": "user", "content": content}],
            text={"format": schema},
            max_output_tokens=900,
        )
        data = self._json_desde_respuesta(response)
        registro = self._registro_desde_json(data, punto)
        registro["_source_index"] = punto.get("source_index")
        registro["_queue_index"] = punto.get("queue_index")
        registro["_linea_txt"] = ";".join(str(registro.get(col, "")) for col in COLUMNAS_TXT)
        return registro

    def _prompt_para_punto(self, punto: dict) -> str:
        ejemplos = self.ejemplos_texto.strip()
        if ejemplos:
            ejemplos = (
                "\n\nEJEMPLOS DE ESTILO PROPORCIONADOS POR EL USUARIO:\n"
                f"{ejemplos}\n"
                "Usa estos ejemplos solo como referencia de redaccion, nivel de detalle y tono. "
                "No copies frases si no corresponden al video actual."
            )

        return (
            "Eres un asistente para etiquetado de video de vigilancia observacion. "
            "El pixel seleccionado marca la posicion inicial de una persona en el primer frame. "
            "Recibiras imagenes del primer frame y una secuencia de tracking del mismo sujeto obtenida del video original. "
            "Redacta un registro breve, especifico y prudente para el punto indicado.\n\n"
            "Usa el primer frame solo para descripcion y atributos fisicos. "
            "Usa la secuencia de tracking para estado psicologico actitud, accion atomica e inferencia contextual. "
            "No cambies de persona y si el seguimiento se pierde se cauteloso.\n\n"
            "Formato conceptual requerido: "
            "Coordenadas; id; descripcion; atributos fisicos; Estado psicologico actitud; Accion atomica; Inferencia contextual; tiempo etiquetado hh mm ss.\n\n"
            "Reglas de redaccion:\n"
            "- La descripcion debe incluir algo de descripcion fisica visible, ubicacion aproximada en la escena y una observacion algo ambigua o incompleta.\n"
            "- Atributos fisicos: ropa, colores, complexion aproximada, postura, sexo aparente si es visible y edad aproximada aparente.\n"
            "- Estado psicologico actitud: describe solo actitud observable o aparente durante el video.\n"
            "- Accion atomica: una accion corta y concreta en verbo presente.\n"
            "- Inferencia contextual: hipotesis breve y cautelosa sobre lo que podria estar haciendo.\n"
            "- No uses punto y coma dentro de los campos.\n"
            + self._prompt_estructura_campos()
            + self._prompt_sin_caracteres_especiales()
            + "\n\n"
            f"Datos del punto: coordenadas={punto.get('bbx')}; id={punto.get('id')}; "
            f"tiempo={punto.get('tiempo')}. "
            "Devuelve solo el JSON solicitado por el esquema."
            f"{ejemplos}"
        )

    def _leer_frame_cap(self, cap, frame_idx: int):
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if total_frames > 0:
            frame_idx = max(0, min(int(frame_idx), total_frames - 1))
        else:
            frame_idx = max(0, int(frame_idx))
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
        ok, frame = cap.read()
        if not ok:
            return None
        return frame

    def _crear_tracker(self):
        creators = []
        legacy = getattr(cv2, "legacy", None)
        if legacy is not None:
            for name in ("TrackerCSRT_create", "TrackerKCF_create", "TrackerMIL_create"):
                if hasattr(legacy, name):
                    creators.append(getattr(legacy, name))
        for name in ("TrackerCSRT_create", "TrackerKCF_create", "TrackerMIL_create"):
            if hasattr(cv2, name):
                creators.append(getattr(cv2, name))
        for creator in creators:
            try:
                return creator()
            except Exception:
                continue
        raise RuntimeError(
            "OpenCV no tiene disponible un tracker compatible. Instale opencv-contrib-python para usar CSRT o KCF."
        )

    def _clamp_bbox(self, bbox, frame_shape):
        h, w = frame_shape[:2]
        x, y, bw, bh = [float(v) for v in bbox]
        bw = max(20.0, min(bw, float(w)))
        bh = max(20.0, min(bh, float(h)))
        x = max(0.0, min(x, float(w) - bw))
        y = max(0.0, min(y, float(h) - bh))
        return (x, y, bw, bh)

    def _bbox_inicial_desde_punto(self, frame, x: int, y: int):
        h, w = frame.shape[:2]
        bw = float(max(48, min(w, AI_TRACK_BOX_WIDTH)))
        bh = float(max(72, min(h, AI_TRACK_BOX_HEIGHT)))
        return self._clamp_bbox((x - bw / 2.0, y - bh / 2.0, bw, bh), frame.shape)

    def _extraer_crop_bbox(self, frame, bbox, pad_ratio: float = 0.18):
        h, w = frame.shape[:2]
        x, y, bw, bh = self._clamp_bbox(bbox, frame.shape)
        x1 = max(0, int(round(x - bw * pad_ratio)))
        y1 = max(0, int(round(y - bh * pad_ratio)))
        x2 = min(w, int(round(x + bw * (1.0 + pad_ratio))))
        y2 = min(h, int(round(y + bh * (1.0 + pad_ratio))))
        if x2 <= x1 or y2 <= y1:
            return frame.copy()
        return frame[y1:y2, x1:x2].copy()

    def _indices_tracking_muestreo(self, total_frames: int, fps: float) -> list:
        try:
            total_frames = int(total_frames)
        except (TypeError, ValueError):
            return []
        if total_frames <= 1:
            return []

        fps = float(fps or 30.0)
        sample_fps = max(0.1, float(AI_TRACK_SAMPLE_FPS))
        step = max(1, int(round(fps / sample_fps)))
        indices = list(range(step, total_frames, step))
        if total_frames - 1 not in indices:
            indices.append(total_frames - 1)
        indices = sorted(set(i for i in indices if i > 0))

        max_imgs = max(0, int(AI_TRACK_MAX_IMAGES_PER_PERSON))
        if max_imgs and len(indices) > max_imgs:
            if max_imgs == 1:
                indices = [indices[-1]]
            else:
                idx2 = [
                    indices[int(round(i * (len(indices) - 1) / float(max_imgs - 1)))]
                    for i in range(max_imgs)
                ]
                indices = sorted(set(idx2))
        return indices

    def _construir_panel_tracking(self, frame, bbox, crop, punto_id: int, orden: int, total: int, sec: float):
        frame_marked = frame.copy()
        x, y, bw, bh = self._clamp_bbox(bbox, frame.shape)
        x1, y1 = int(round(x)), int(round(y))
        x2, y2 = int(round(x + bw)), int(round(y + bh))
        cv2.rectangle(frame_marked, (x1, y1), (x2, y2), (0, 255, 0), 2)
        cv2.putText(
            frame_marked,
            f"ID {punto_id}  t={sec:.2f}s  {orden}/{total}",
            (18, 34),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.82,
            (0, 255, 255),
            2,
        )
        left = self._resize_max(frame_marked, AI_TRACK_PANEL_FRAME_WIDTH)
        left_h, left_w = left.shape[:2]

        if crop is None or crop.size == 0:
            crop = np.zeros((left_h, max(60, AI_TRACK_PANEL_CROP_WIDTH // 2), 3), dtype=np.uint8)
        crop_h, crop_w = crop.shape[:2]
        target_h = left_h
        ratio = target_h / float(max(1, crop_h))
        new_w = max(1, int(crop_w * ratio))
        if new_w > AI_TRACK_PANEL_CROP_WIDTH:
            new_w = AI_TRACK_PANEL_CROP_WIDTH
            target_h = max(1, int(crop_h * (new_w / float(max(1, crop_w)))))
        crop_resized = cv2.resize(crop, (new_w, target_h))

        panel = np.zeros((left_h, left_w + crop_resized.shape[1], 3), dtype=np.uint8)
        panel[:, :left_w] = left
        offset_y = max(0, (left_h - crop_resized.shape[0]) // 2)
        panel[offset_y:offset_y + crop_resized.shape[0], left_w:left_w + crop_resized.shape[1]] = crop_resized
        cv2.putText(
            panel,
            "crop seguimiento",
            (left_w + 12, max(28, offset_y + 26)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.68,
            (0, 255, 255),
            2,
        )
        return panel

    def _bbox_trace_para_frame(self, trace: dict, frame_idx: int):
        bboxes = trace.get("bboxes", {}) if isinstance(trace, dict) else {}
        if not bboxes:
            return None
        if frame_idx in bboxes:
            return bboxes[frame_idx]
        try:
            frame_idx = int(frame_idx)
        except (TypeError, ValueError):
            frame_idx = 0
        anteriores = [int(k) for k in bboxes.keys() if int(k) <= frame_idx]
        if not anteriores:
            return None
        return bboxes[max(anteriores)]

    def _imagenes_del_punto(self, punto: dict):
        """
        Devuelve imagenes especificas del sujeto usando el tracking YOLO preprocesado.

        La descripcion fisica y los atributos fisicos se basan en el primer frame.
        El comportamiento, accion atomica e inferencia se basan en una secuencia
        de tracking del mismo sujeto a lo largo del video original.
        """
        queue_index = punto.get("queue_index")
        trace = self.tracking_data.get(queue_index)
        if trace is None:
            try:
                trace = self.tracking_data.get(int(queue_index))
            except (TypeError, ValueError):
                trace = None
        if not trace:
            trace = {
                "error": f"No hay tracking YOLO preprocesado para ID {punto.get('id')}.",
                "bboxes": {},
                "sample_indices": [],
                "lost": True,
                "first_seen_sec": 0.0,
                "last_seen_sec": 0.0,
            }

        cap = cv2.VideoCapture(self.video_path)
        if not cap.isOpened():
            raise RuntimeError("No se pudo abrir el video para IA.")

        try:
            first_frame = self._leer_frame_cap(cap, 0)
            if first_frame is None:
                raise RuntimeError("No se pudo leer el primer frame del video.")

            coords = self._parse_bbx(punto.get("bbx", ""))
            if not coords:
                raise RuntimeError("Coordenadas bbx no validas.")
            x, y = coords

            fps = float(trace.get("fps") or cap.get(cv2.CAP_PROP_FPS) or 30.0)
            sample_indices = list(trace.get("sample_indices") or [])
            if not sample_indices:
                sample_indices = sorted(
                    int(k) for k in trace.get("bboxes", {}).keys() if int(k) > 0
                )[:max(1, int(AI_TRACK_MAX_IMAGES_PER_PERSON))]

            imagenes = []
            primer_general = first_frame.copy()
            self._dibujar_punto(primer_general, x, y, f"ID {punto.get('id')}")
            imagenes.append({
                "label": (
                    f"PUNTO queue_index={punto.get('queue_index')} ID={punto.get('id')} "
                    "primer frame general con el pixel marcado. Usa esta imagen solamente "
                    "para la descripcion fisica, ubicacion inicial y atributos fisicos."
                ),
                "data_url": self._frame_a_data_url(
                    self._resize_max(primer_general, AI_MAX_FRAME_WIDTH)
                ),
                "detail": "low",
            })

            crop0, x1, y1 = self._crop_centrado(first_frame, x, y)
            self._dibujar_punto(crop0, int(x - x1), int(y - y1), "centro")
            imagenes.append({
                "label": (
                    f"PUNTO queue_index={punto.get('queue_index')} ID={punto.get('id')} "
                    "recorte del primer frame. Usa este recorte para ropa, sexo aparente "
                    "si es visible, edad aproximada aparente y rasgos fisicos visibles."
                ),
                "data_url": self._frame_a_data_url(self._resize_max(crop0, 720)),
                "detail": "high",
            })

            total_samples = len(sample_indices)
            for orden, frame_idx in enumerate(sample_indices, start=1):
                if self._cancelado:
                    break
                frame = self._leer_frame_cap(cap, int(frame_idx))
                if frame is None:
                    continue
                bbox = self._bbox_trace_para_frame(trace, int(frame_idx))
                if bbox is None:
                    continue
                sec = int(frame_idx) / float(fps or 30.0)
                crop = self._extraer_crop_bbox(frame, bbox)
                panel = self._construir_panel_tracking(
                    frame, bbox, crop, int(punto.get("id", 0)),
                    orden, total_samples, sec
                )
                imagenes.append({
                    "label": (
                        f"SEGUIMIENTO YOLO queue_index={punto.get('queue_index')} ID={punto.get('id')} "
                        f"muestra {orden}/{total_samples} en t={sec:.2f}s. "
                        "Esta imagen combina un frame del video original con el recorte del mismo sujeto seguido por YOLO BoT-SORT. "
                        "Usala para comportamiento, accion atomica e inferencia contextual."
                    ),
                    "data_url": self._frame_a_data_url(panel),
                    "detail": "low",
                })

            first_seen = float(trace.get("first_seen_sec", 0.0))
            last_seen = float(trace.get("last_seen_sec", 0.0))
            duration = max(0.0, last_seen - first_seen)
            resumen = (
                f"Resumen del tracking YOLO: seguimiento del mismo sujeto desde {first_seen:.2f}s "
                f"hasta {last_seen:.2f}s, duracion visible {duration:.2f}s, "
                f"muestreo objetivo de {AI_TRACK_SAMPLE_FPS:g} fps, "
                f"muestras enviadas={max(0, len(imagenes) - 2)}."
            )
            reacquired_count = int(trace.get("reacquired_count", 0) or 0)
            reject_count = int(trace.get("appearance_reject_count", 0) or 0)
            if reacquired_count:
                resumen += f" El sistema busco y reasocio al sujeto {reacquired_count} vez o veces usando similitud visual de ropa y color antes de enviarlo a analisis."
            if reject_count:
                resumen += f" Durante el tracking se rechazaron {reject_count} cajas por baja similitud visual con el sujeto original."
            if trace.get("error"):
                resumen += f" Error de tracking: {trace.get('error')}. No inventes comportamiento si no hay secuencia suficiente."
            elif trace.get("lost"):
                # Calcular si hubo recuperacion despues del marcado como perdido
                was_recovered = reacquired_count > 0 and trace.get("last_seen_frame", 0) > int(
                    trace.get("lost_at_frame") or 0
                )
                resumen += (
                    f" El sujeto fue marcado como PERDIDO tras {AI_TRACK_LOST_SECONDS:.1f}s sin deteccion"
                    f" (ultimo visto: {last_seen:.2f}s). "
                )
                if was_recovered:
                    resumen += "Fue reencontrado durante la ventana de recuperacion pero despues se perdio definitivamente."
                else:
                    resumen += "No fue reencontrado durante la ventana de recuperacion."
            else:
                resumen += " El sujeto se mantuvo detectado hasta el final del recorrido disponible."

            return imagenes, resumen
        finally:
            cap.release()

    def _registro_desde_json(self, data: dict, punto: dict) -> dict:
        def limpio(valor):
            return str(valor if valor is not None else "").strip().replace(";", ",")

        try:
            id_val = int(data.get("id", punto.get("id", 1)))
        except (TypeError, ValueError):
            id_val = int(punto.get("id", 1))

        registro = {
            "bbx": limpio(data.get("coordenadas") or punto.get("bbx")),
            "id": id_val,
            "descripcion": limpio(data.get("descripcion")),
            "atributos fisicos": limpio(data.get("atributos_fisicos")),
            "Estado psicologico/actitud": limpio(data.get("estado_psicologico_actitud")),
            "Accion atomica": limpio(data.get("accion_atomica")),
            "Inferencia contextual": limpio(data.get("inferencia_contextual")),
            "tiempo etiquetado (hh:mm:ss)": limpio(
                # El tiempo de salida lo marca el tracking (cuando el sujeto sale del
                # cuadro o deja de detectarse); tiene prioridad sobre lo que diga la IA.
                punto.get("tiempo") or data.get("tiempo_etiquetado")
            ),
        }
        return self._aplicar_estructura_obligatoria(registro)

    def _json_desde_respuesta(self, response) -> dict:
        text = getattr(response, "output_text", "") or ""
        if not text:
            partes = []
            for item in getattr(response, "output", []) or []:
                for content in getattr(item, "content", []) or []:
                    if getattr(content, "type", "") == "output_text":
                        partes.append(getattr(content, "text", ""))
            text = "".join(partes)
        text = text.strip()
        if not text:
            raise RuntimeError("OpenAI no devolvio texto.")
        if not text.startswith("{"):
            start = text.find("{")
            end = text.rfind("}")
            if start >= 0 and end > start:
                text = text[start:end + 1]
        return json.loads(text)

    def _frame_a_data_url(self, frame) -> str:
        ok, buf = cv2.imencode(
            ".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), AI_JPEG_QUALITY]
        )
        if not ok:
            raise RuntimeError("No se pudo codificar el frame para OpenAI.")
        b64 = base64.b64encode(buf.tobytes()).decode("ascii")
        return f"data:image/jpeg;base64,{b64}"

    def _resize_max(self, frame, max_width: int):
        h, w = frame.shape[:2]
        if w <= max_width:
            return frame
        ratio = max_width / float(w)
        return cv2.resize(frame, (max_width, max(1, int(h * ratio))))

    def _crop_centrado(self, frame, x: int, y: int):
        h, w = frame.shape[:2]
        half = AI_CROP_SIZE // 2
        x1 = max(0, min(x - half, max(0, w - AI_CROP_SIZE)))
        y1 = max(0, min(y - half, max(0, h - AI_CROP_SIZE)))
        x2 = min(w, x1 + AI_CROP_SIZE)
        y2 = min(h, y1 + AI_CROP_SIZE)
        return frame[y1:y2, x1:x2].copy(), x1, y1

    def _dibujar_punto(self, frame, x: int, y: int, label: str):
        cv2.circle(frame, (x, y), 16, (0, 255, 0), 3)
        cv2.rectangle(frame, (x - 14, y - 14), (x + 14, y + 14), (0, 255, 0), 2)
        cv2.putText(
            frame, label, (x + 18, max(24, y - 12)),
            cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 255, 0), 2,
        )

    def _parse_bbx(self, text):
        try:
            x, y = [int(float(v.strip())) for v in str(text).split(",")[:2]]
            return x, y
        except (TypeError, ValueError):
            return None




class YOLOTrackingBatchWorker(QObject):
    """Procesa el tracking YOLO en un hilo para no bloquear la interfaz."""

    progreso = pyqtSignal(int, str)
    error = pyqtSignal(str)
    terminado = pyqtSignal(dict)

    def __init__(self, video_path: str, puntos: list):
        super().__init__()
        self.video_path = video_path
        self.puntos = puntos
        self._cancelado = False

    def cancelar(self):
        self._cancelado = True

    def _parse_bbx(self, text):
        try:
            x, y = [int(float(v.strip())) for v in str(text).split(",")[:2]]
            return x, y
        except (TypeError, ValueError):
            return None

    def _xyxy_to_xywh(self, xyxy, frame_shape):
        h, w = frame_shape[:2]
        x1, y1, x2, y2 = [float(v) for v in xyxy]
        x1 = max(0.0, min(x1, float(w - 1)))
        y1 = max(0.0, min(y1, float(h - 1)))
        x2 = max(x1 + 1.0, min(x2, float(w)))
        y2 = max(y1 + 1.0, min(y2, float(h)))
        return (x1, y1, x2 - x1, y2 - y1)

    def _bbox_contains(self, bbox, x, y):
        bx, by, bw, bh = bbox
        return bx <= x <= bx + bw and by <= y <= by + bh

    def _center_dist2(self, bbox, x, y):
        bx, by, bw, bh = bbox
        cx = bx + bw / 2.0
        cy = by + bh / 2.0
        return (cx - x) ** 2 + (cy - y) ** 2

    def _bbox_center(self, bbox):
        bx, by, bw, bh = bbox
        return bx + bw / 2.0, by + bh / 2.0

    def _bbox_area(self, bbox):
        _bx, _by, bw, bh = bbox
        return max(1.0, float(bw) * float(bh))

    def _bbox_iou(self, a, b):
        ax, ay, aw, ah = a
        bx, by, bw, bh = b
        ax2, ay2 = ax + aw, ay + ah
        bx2, by2 = bx + bw, by + bh

        ix1 = max(ax, bx)
        iy1 = max(ay, by)
        ix2 = min(ax2, bx2)
        iy2 = min(ay2, by2)

        iw = max(0.0, ix2 - ix1)
        ih = max(0.0, iy2 - iy1)
        inter = iw * ih
        union = self._bbox_area(a) + self._bbox_area(b) - inter
        return inter / union if union > 0 else 0.0

    def _crop_bbox_for_reid(self, frame, bbox, pad_ratio: float = 0.08):
        h, w = frame.shape[:2]
        x, y, bw, bh = bbox
        x1 = max(0, int(round(x - bw * pad_ratio)))
        y1 = max(0, int(round(y - bh * pad_ratio)))
        x2 = min(w, int(round(x + bw * (1.0 + pad_ratio))))
        y2 = min(h, int(round(y + bh * (1.0 + pad_ratio))))
        if x2 <= x1 or y2 <= y1:
            return None
        crop = frame[y1:y2, x1:x2]
        if crop.size == 0:
            return None
        return crop

    def _appearance_feature(self, frame, bbox):
        """
        Firma visual mejorada para ReID basada en color/ropa.

        Usa 5 bandas horizontales del cuerpo (cabeza, torso sup, torso inf,
        cadera, piernas) + histograma de gradientes para capturar textura de
        ropa. Mas robusto que la version de 3 bandas ante cambios de pose.
        """
        crop = self._crop_bbox_for_reid(frame, bbox)
        if crop is None:
            return None

        try:
            crop = cv2.resize(crop, (64, 160))
            hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
            lab = cv2.cvtColor(crop, cv2.COLOR_BGR2LAB)

            # 5 bandas verticales del cuerpo (cortes en pixeles)
            cuts = [0, 24, 56, 96, 128, 160]
            feats = []
            for i in range(len(cuts) - 1):
                part = hsv[cuts[i]:cuts[i + 1], :, :]
                if part.size == 0:
                    feats.append(np.zeros(24 * 12, dtype="float32"))
                    continue
                hist_hs = cv2.calcHist(
                    [part], [0, 1], None, [24, 12], [0, 180, 0, 256]
                ).astype("float32").flatten()
                norm = np.linalg.norm(hist_hs)
                feats.append(hist_hs / (norm + 1e-6))

            # Histograma HS del cuerpo completo (contexto global de color)
            hist_full = cv2.calcHist(
                [hsv], [0, 1], None, [24, 16], [0, 180, 0, 256]
            ).astype("float32").flatten()
            norm = np.linalg.norm(hist_full)
            feats.append(hist_full / (norm + 1e-6))

            # Estadisticas LAB para iluminacion/color global
            lab_flat = lab.reshape(-1, 3).astype("float32")
            lab_mean = lab_flat.mean(axis=0) / 255.0
            lab_std  = lab_flat.std(axis=0)  / 255.0
            feats.extend([lab_mean, lab_std])

            # Histograma de magnitud de gradiente (textura de ropa)
            gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY).astype("float32")
            gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
            gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
            mag = np.sqrt(gx ** 2 + gy ** 2)
            grad_hist, _ = np.histogram(mag, bins=16, range=(0.0, 200.0))
            grad_hist = grad_hist.astype("float32")
            norm = np.linalg.norm(grad_hist)
            feats.append(grad_hist / (norm + 1e-6))

            feat = np.concatenate(feats).astype("float32")
            norm = np.linalg.norm(feat)
            if not np.isfinite(norm) or norm <= 1e-6:
                return None
            return feat / norm
        except Exception:
            return None

    def _appearance_similarity(self, a, b):
        if a is None or b is None:
            return None
        try:
            a = np.asarray(a, dtype="float32")
            b = np.asarray(b, dtype="float32")
            denom = (np.linalg.norm(a) * np.linalg.norm(b)) + 1e-6
            return float(np.dot(a, b) / denom)
        except Exception:
            return None

    def _bbox_feet(self, bbox):
        """Centro del borde inferior del bbox (posicion aproximada de los pies)."""
        bx, by, bw, bh = bbox
        return bx + bw / 2.0, by + bh

    def _ground_plane_dist(self, bbox_a, bbox_b):
        """
        Distancia normalizada entre dos detecciones con correccion de perspectiva.

        Por el angulo de la camara, dos personas que en pixeles parecen cercanas
        pueden estar muy lejos en el mundo real si estan a diferente profundidad
        (una en el fondo, pequena; otra en primer plano, grande).

        Este metodo usa la posicion de los pies (bottom-center del bbox) como
        ancla al plano del suelo, y normaliza la distancia por la escala promedio
        de ambos bboxes (su altura es un proxy de la distancia real a la camara).

        Resultado: ~1.0 equivale aproximadamente a una "altura de persona" de
        separacion en el suelo. Dos personas a diferente profundidad que en pixeles
        parecen juntas tendran un valor grande aqui.
        """
        ax, ay, aw, ah = bbox_a
        bx, by, bw, bh = bbox_b
        feet_ax, feet_ay = ax + aw / 2.0, ay + ah
        feet_bx, feet_by = bx + bw / 2.0, by + bh
        scale_ref = max(1.0, (ah + bh) / 2.0)
        px_dist = ((feet_ax - feet_bx) ** 2 + (feet_ay - feet_by) ** 2) ** 0.5
        return px_dist / scale_ref

    def _update_appearance_trace(self, trace, feature):
        if feature is None:
            return
        ref = trace.get("appearance_ref")
        if ref is None:
            trace["appearance_ref"]        = feature
            trace["appearance_last"]       = feature
            trace["appearance_stable_ref"] = feature   # referencia pre-oclusion
            return

        alpha = max(0.0, min(1.0, float(AI_TRACK_APPEARANCE_ALPHA)))
        updated = ((1.0 - alpha) * np.asarray(ref, dtype="float32")) + (alpha * feature)
        norm = np.linalg.norm(updated)
        if np.isfinite(norm) and norm > 1e-6:
            trace["appearance_ref"] = (updated / norm).astype("float32")
        trace["appearance_last"] = feature
        # Solo actualizar la referencia estable cuando la persona es visible y
        # no esta bajo otra (oclusion). Esto preserva la firma original para
        # re-identificacion post-oclusion.
        if not trace.get("occluded") and not trace.get("searching"):
            trace["appearance_stable_ref"] = trace["appearance_ref"]

    def _candidate_appearance_score(self, frame, trace, bbox):
        feature = self._appearance_feature(frame, bbox)
        ref    = trace.get("appearance_ref")
        last   = trace.get("appearance_last")
        stable = trace.get("appearance_stable_ref")   # referencia pre-oclusion
        sims = [
            s for s in (
                self._appearance_similarity(feature, ref),
                self._appearance_similarity(feature, last),
                self._appearance_similarity(feature, stable),
            ) if s is not None
        ]
        sim = max(sims) if sims else None
        return feature, sim

    def _buscar_reaparicion(self, detections, trace, frame, occupied_track_ids=None):
        """
        Busca una deteccion compatible con la persona original.
        Usa movimiento/cercania, tamano y una firma visual de ropa/color para
        evitar que el recuadro salte a otra persona.
        """
        occupied_track_ids = occupied_track_ids or set()
        if not detections:
            return None

        bboxes = trace.get("bboxes", {})
        if not bboxes:
            return None

        try:
            last_frame = int(trace.get("last_seen_frame", max(bboxes.keys())))
            last_bbox = bboxes.get(last_frame) or bboxes[max(bboxes.keys())]
        except Exception:
            return None

        last_cx, last_cy = self._bbox_center(last_bbox)
        last_area = self._bbox_area(last_bbox)
        last_diag = max(1.0, (last_bbox[2] ** 2 + last_bbox[3] ** 2) ** 0.5)

        best = None
        best_score = -1e9
        best_feature = None
        best_sim = None

        for det in detections:
            track_id = det.get("track_id")
            if track_id in occupied_track_ids:
                continue

            bbox = det.get("bbox")
            if not bbox:
                continue

            area = self._bbox_area(bbox)
            area_ratio = area / last_area
            if area_ratio < 0.25 or area_ratio > 4.00:
                continue

            feature, appearance_sim = self._candidate_appearance_score(frame, trace, bbox)
            if appearance_sim is None:
                appearance_sim = 0.0

            # ReID fuerte: si no se parece en ropa/color, no reasociar aunque este cerca.
            if appearance_sim < float(AI_TRACK_REID_MIN_SIMILARITY):
                continue

            cx, cy = self._bbox_center(bbox)
            dist = ((cx - last_cx) ** 2 + (cy - last_cy) ** 2) ** 0.5
            norm_dist = dist / last_diag
            iou = self._bbox_iou(last_bbox, bbox)

            # Como ahora hay apariencia, permitimos un poco mas de movimiento,
            # pero no saltos extremos.
            if iou < 0.02 and norm_dist > 2.20:
                continue

            center_score = max(0.0, 2.20 - norm_dist)
            area_score = max(0.0, 1.0 - abs(1.0 - area_ratio))
            conf_score = float(det.get("conf", 0.0))

            score = (
                appearance_sim * 5.0
                + iou * 3.0
                + center_score * 1.6
                + area_score
                + conf_score
            )
            if score > best_score:
                best_score = score
                best = det
                best_feature = feature
                best_sim = appearance_sim

        if best is not None:
            best["_appearance_feature"] = best_feature
            best["_appearance_similarity"] = best_sim
        return best

    # ------------------------------------------------------------------
    # Velocidad, oclusion y busqueda mejorada
    # ------------------------------------------------------------------

    def _velocidad_media(self, trace, n_recientes: int = 8):
        """
        Calcula la velocidad promedio en pixels/frame usando el historial
        de posiciones recientes. Devuelve (vx, vy).
        """
        historia = trace.get("position_history", [])
        if len(historia) < 2:
            return (0.0, 0.0)
        n = min(n_recientes, len(historia))
        recent = historia[-n:]
        f0, x0, y0 = recent[0]
        f1, x1, y1 = recent[-1]
        df = max(1, f1 - f0)
        return (float(x1 - x0) / df, float(y1 - y0) / df)

    def _detectar_oclusion(self, trace, detections, frame_idx, fps=30.0):
        """
        Retorna True si hay una deteccion de otra persona que cubre la posicion
        esperada del objetivo (el objetivo esta bajo otra persona).
        Se usa para distinguir "oclusion temporal" de "desaparicion real" y
        dar tiempo extra antes de declarar la persona como perdida.

        Correccion de perspectiva: si el posible oclusor es significativamente
        mas pequeno (mas lejano en el mundo real) que el objetivo, no puede
        ocluirlo fisicamente aunque visualmente se superponga en 2D. Solo
        detecciones de escala similar o mayor pueden ocluir a nuestra persona.
        """
        bboxes = trace.get("bboxes", {})
        if not bboxes:
            return False
        try:
            last_frame = int(trace.get("last_seen_frame", max(bboxes.keys())))
            last_bbox  = bboxes.get(last_frame) or bboxes[max(bboxes.keys())]
        except Exception:
            return False

        last_diag        = max(1.0, (last_bbox[2] ** 2 + last_bbox[3] ** 2) ** 0.5)
        last_cx, last_cy = self._bbox_center(last_bbox)
        last_h           = max(1.0, last_bbox[3])

        # Prediccion de posicion usando velocidad
        vx, vy  = trace.get("velocity", (0.0, 0.0))
        elapsed = max(0, frame_idx - last_frame)
        pred_cx = last_cx + vx * elapsed
        pred_cy = last_cy + vy * elapsed

        for det in detections:
            bbox = det.get("bbox")
            if not bbox:
                continue

            # Correccion por perspectiva: una deteccion significativamente mas
            # pequena (mas lejana) que el objetivo no puede ocluirla en el mundo
            # real. Solo detecciones de altura similar o mayor son oclusores validos.
            det_h = max(1.0, bbox[3])
            if det_h < last_h * 0.62:
                continue

            # IoU alto con la ultima posicion conocida → muy probable oclusion
            if self._bbox_iou(last_bbox, bbox) >= 0.18:
                return True

            # La deteccion contiene el centro predicho → oclusion
            bx, by, bw, bh = bbox
            if bx <= pred_cx <= bx + bw and by <= pred_cy <= by + bh:
                return True

            # Centro muy cercano al predicho → oclusion
            cx, cy = self._bbox_center(bbox)
            dist_pred = ((cx - pred_cx) ** 2 + (cy - pred_cy) ** 2) ** 0.5
            if dist_pred < last_diag * 0.70:
                return True

        return False

    def _buscar_reaparicion_mejorada(self, detections, trace, frame, frame_idx,
                                     fps, occupied_track_ids=None):
        """
        Busca la persona perdida/ocluida usando tres pilares:

        1. Zona de busqueda adaptativa basada en velocidad:
           - Predice donde debe estar la persona usando su velocidad media.
           - El radio de busqueda empieza estrecho (1.5× diagonal) y se expande
             gradualmente con el tiempo transcurrido (hasta ~4× diagonal).
           - Esto impide que el recuadro salte a personas lejanas en los primeros
             frames de perdida, y permite encontrarla si aparecio mas lejos.

        2. Similitud de apariencia obligatoria:
           - Usa la firma visual de 5 bandas + gradiente.
           - Umbral que disminuye ligeramente con el tiempo para tolerar cambios
             de pose/iluminacion, pero nunca baja de 0.58.
           - Compara contra la referencia estable (pre-oclusion) ademas de la
             referencia dinamica, para no confundir con el oclusor.

        3. Puntuacion compuesta con bonus de direccion:
           - appearance × 6.5  (dominante)
           - proximidad × 2.5
           - IoU × 2.0
           - area × 0.8
           - confianza × 0.5
           - bonus por moverse en la direccion esperada × hasta 0.6
        """
        occupied_track_ids = occupied_track_ids or set()
        if not detections:
            return None

        bboxes = trace.get("bboxes", {})
        if not bboxes:
            return None

        try:
            last_frame = int(trace.get("last_seen_frame", max(bboxes.keys())))
            last_bbox  = bboxes.get(last_frame) or bboxes[max(bboxes.keys())]
        except Exception:
            return None

        last_cx, last_cy = self._bbox_center(last_bbox)
        last_area        = self._bbox_area(last_bbox)
        last_diag        = max(1.0, (last_bbox[2] ** 2 + last_bbox[3] ** 2) ** 0.5)

        # --- Prediccion de posicion ---
        vx, vy      = trace.get("velocity", (0.0, 0.0))
        elapsed     = max(0, frame_idx - last_frame)
        elapsed_sec = elapsed / max(1.0, float(fps or 30.0))
        pred_cx     = last_cx + vx * elapsed
        pred_cy     = last_cy + vy * elapsed

        # Radio de busqueda: 1.5× diagonal de base, crece 2× por segundo,
        # maximo 4.5× diagonal.
        base_radius = 1.5 * last_diag
        expansion   = min(3.0 * last_diag, elapsed_sec * 2.0 * last_diag)
        search_radius = base_radius + expansion

        # Umbral de apariencia: decrece 0.04 por segundo, minimo 0.58
        reid_threshold = max(
            float(AI_TRACK_REID_MIN_SIMILARITY) - min(0.10, elapsed_sec * 0.04),
            0.58,
        )

        best = None
        best_score    = -1e9
        best_feature  = None
        best_sim      = None

        for det in detections:
            track_id = det.get("track_id")
            if track_id in occupied_track_ids:
                continue

            bbox = det.get("bbox")
            if not bbox:
                continue

            # Filtro de area: maximo 5× de diferencia
            area       = self._bbox_area(bbox)
            area_ratio = area / max(1.0, last_area)
            if area_ratio < 0.20 or area_ratio > 5.00:
                continue

            cx, cy = self._bbox_center(bbox)

            # Distancia desde posicion predicha y desde ultima conocida
            dist_pred = ((cx - pred_cx) ** 2 + (cy - pred_cy) ** 2) ** 0.5
            dist_last = ((cx - last_cx) ** 2 + (cy - last_cy) ** 2) ** 0.5
            dist      = min(dist_pred, dist_last)

            # La deteccion debe estar dentro del radio de busqueda
            if dist > search_radius:
                continue

            # Filtro de perspectiva: distancia normalizada en el plano del suelo.
            # Dos personas que en pixeles parecen cercanas pueden estar en realidad
            # muy separadas si estan a diferente profundidad (perspectiva de camara).
            # Por ejemplo: una persona en el fondo (pequena, arriba) junto a una
            # persona en primer plano (grande, abajo) → en el mundo real estan lejos.
            # Tolerancia: crece ligeramente con el tiempo de busqueda.
            gp_dist     = self._ground_plane_dist(last_bbox, bbox)
            max_gp_dist = 2.8 + min(1.5, elapsed_sec * 0.55)
            if gp_dist > max_gp_dist:
                continue

            # Apariencia: filtro obligatorio
            feature, appearance_sim = self._candidate_appearance_score(frame, trace, bbox)
            if appearance_sim is None:
                appearance_sim = 0.0
            if appearance_sim < reid_threshold:
                continue

            iou          = self._bbox_iou(last_bbox, bbox)
            area_score   = max(0.0, 1.0 - abs(1.0 - area_ratio))
            prox_score   = max(0.0, 1.0 - dist / max(1.0, search_radius))
            conf_score   = float(det.get("conf", 0.0))

            # Bonus por moverse en la direccion esperada
            direction_bonus = 0.0
            speed = (vx ** 2 + vy ** 2) ** 0.5
            if speed > 0.5:
                dx  = cx - last_cx
                dy  = cy - last_cy
                mov = (dx ** 2 + dy ** 2) ** 0.5
                if mov > 1.0:
                    cos_sim = (dx * vx + dy * vy) / (max(1e-6, mov) * max(1e-6, speed))
                    direction_bonus = max(0.0, cos_sim) * 0.6

            score = (
                appearance_sim   * 6.5
                + prox_score     * 2.5
                + iou            * 2.0
                + area_score     * 0.8
                + conf_score     * 0.5
                + direction_bonus
            )

            if score > best_score:
                best_score   = score
                best         = det
                best_feature = feature
                best_sim     = appearance_sim

        if best is not None:
            best["_appearance_feature"]    = best_feature
            best["_appearance_similarity"] = best_sim
        return best

    def _detections_from_result(self, result, frame_shape):
        detections = []
        boxes = getattr(result, "boxes", None)
        if boxes is None or boxes.xyxy is None:
            return detections

        xyxys = boxes.xyxy.cpu().numpy() if hasattr(boxes.xyxy, "cpu") else np.array(boxes.xyxy)
        ids = None
        if getattr(boxes, "id", None) is not None:
            ids = boxes.id.cpu().numpy() if hasattr(boxes.id, "cpu") else np.array(boxes.id)
        confs = None
        if getattr(boxes, "conf", None) is not None:
            confs = boxes.conf.cpu().numpy() if hasattr(boxes.conf, "cpu") else np.array(boxes.conf)

        for i, xyxy in enumerate(xyxys):
            track_id = None
            if ids is not None and i < len(ids):
                try:
                    track_id = int(ids[i])
                except (TypeError, ValueError):
                    track_id = None
            if track_id is None:
                continue
            conf = float(confs[i]) if confs is not None and i < len(confs) else 0.0
            detections.append({
                "track_id": track_id,
                "bbox": self._xyxy_to_xywh(xyxy, frame_shape),
                "conf": conf,
            })
        return detections

    def _elegir_track_inicial(self, detections, x, y):
        if not detections:
            return None
        dentro = [d for d in detections if self._bbox_contains(d["bbox"], x, y)]
        if dentro:
            dentro.sort(key=lambda d: (d["bbox"][2] * d["bbox"][3], -d.get("conf", 0.0)))
            return dentro[0]
        detections.sort(key=lambda d: (self._center_dist2(d["bbox"], x, y), -d.get("conf", 0.0)))
        return detections[0]

    def _indices_muestreo(self, total_frames: int, fps: float) -> list:
        if total_frames <= 1:
            return []
        fps = float(fps or 30.0)
        step = max(1, int(round(fps / max(0.1, float(AI_TRACK_SAMPLE_FPS)))))
        indices = list(range(step, total_frames, step))
        if total_frames - 1 not in indices:
            indices.append(total_frames - 1)
        max_imgs = max(1, int(AI_TRACK_MAX_IMAGES_PER_PERSON))
        if len(indices) > max_imgs:
            if max_imgs == 1:
                return [indices[-1]]
            indices = [
                indices[int(round(i * (len(indices) - 1) / float(max_imgs - 1)))]
                for i in range(max_imgs)
            ]
        return sorted(set(indices))

    def run(self):
        cap = None
        try:
            try:
                from ultralytics import YOLO
            except ImportError as exc:
                raise RuntimeError(
                    "Falta instalar Ultralytics para tracking YOLO. Ejecute: pip install ultralytics"
                ) from exc

            cap = cv2.VideoCapture(self.video_path)
            if not cap.isOpened():
                raise RuntimeError("No se pudo abrir el video para tracking YOLO.")

            total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
            lost_frames = max(1, int(round(float(AI_TRACK_LOST_SECONDS) * float(fps or 30.0))))
            reassociate_delay_frames = max(
                0,
                int(round(float(AI_TRACK_REASSOCIATE_DELAY_SECONDS) * float(fps or 30.0)))
            )
            sample_indices_global = self._indices_muestreo(total_frames, fps)
            sample_set = set(sample_indices_global)

            self.progreso.emit(
                1,
                f"Cargando YOLO {AI_YOLO_MODEL} en {AI_YOLO_DEVICE} "
                f"(imgsz {AI_YOLO_IMGSZ}, BoT-SORT+ReID)..."
            )
            model = YOLO(AI_YOLO_MODEL)

            ok, first_frame = cap.read()
            if not ok:
                raise RuntimeError("No se pudo leer el primer frame para tracking.")

            self.progreso.emit(3, "Detectando personas en el primer frame...")
            first_results = model.track(
                first_frame,
                persist=True,
                classes=[0],
                conf=AI_YOLO_CONF,
                tracker=AI_YOLO_TRACKER,
                imgsz=AI_YOLO_IMGSZ,
                device=AI_YOLO_DEVICE,
                half=AI_YOLO_HALF,
                verbose=False,
            )
            first_dets = self._detections_from_result(first_results[0], first_frame.shape) if first_results else []

            traces = {}
            active = {}
            for punto in self.puntos:
                q = punto.get("queue_index")
                coords = self._parse_bbx(punto.get("bbx", ""))
                if not coords:
                    traces[q] = {
                        "error": "bbx invalido",
                        "bboxes": {},
                        "sample_indices": [],
                        "lost": True,
                        "fps": fps,
                        "total_frames": total_frames,
                    }
                    continue

                selected = self._elegir_track_inicial(list(first_dets), coords[0], coords[1])
                if not selected:
                    traces[q] = {
                        "error": "No se detecto una persona cerca del pixel inicial en el primer frame.",
                        "bboxes": {},
                        "sample_indices": [],
                        "lost": True,
                        "fps": fps,
                        "total_frames": total_frames,
                    }
                    continue

                track_id = selected["track_id"]
                bbox = selected["bbox"]
                appearance_feature = self._appearance_feature(first_frame, bbox)
                traces[q] = {
                    "target_track_id": track_id,
                    "bboxes": {0: bbox},
                    "sample_indices": [],
                    "lost": False,
                    "lost_at_frame": None,
                    "missing_start_frame": None,
                    "reacquired_count": 0,
                    "appearance_ref": appearance_feature,
                    "appearance_last": appearance_feature,
                    "appearance_stable_ref": appearance_feature,
                    "appearance_reject_count": 0,
                    "first_seen_frame": 0,
                    "last_seen_frame": 0,
                    "first_seen_sec": 0.0,
                    "last_seen_sec": 0.0,
                    # Historial de posicion para estimar velocidad
                    "position_history": [(0, float(bbox[0] + bbox[2] / 2.0),
                                          float(bbox[1] + bbox[3] / 2.0))],
                    "velocity": (0.0, 0.0),
                    # Estado de oclusion
                    "occluded": False,
                    "occluded_since_frame": None,
                    # Estado de recuperacion post-perdida
                    "marked_lost": False,
                    "recovery_until_frame": None,
                    "fps": fps,
                    "total_frames": total_frames,
                    "model": AI_YOLO_MODEL,
                    "tracker": AI_YOLO_TRACKER,
                }
                active[q] = True

            if not active:
                self.terminado.emit(traces)
                return

            frame_idx = 0
            last_progress = -1
            while True:
                if self._cancelado:
                    raise RuntimeError("Tracking cancelado por el usuario.")
                ok, frame = cap.read()
                if not ok:
                    break
                frame_idx += 1

                results = model.track(
                    frame,
                    persist=True,
                    classes=[0],
                    conf=AI_YOLO_CONF,
                    tracker=AI_YOLO_TRACKER,
                    imgsz=AI_YOLO_IMGSZ,
                    device=AI_YOLO_DEVICE,
                    half=AI_YOLO_HALF,
                    verbose=False,
                )
                detections = self._detections_from_result(results[0], frame.shape) if results else []
                by_id = {d["track_id"]: d for d in detections}

                for q in list(active.keys()):
                    trace = traces.get(q, {})
                    if trace.get("lost"):
                        active.pop(q, None)
                        continue

                    # Tiempo maximo de perdida (puede extenderse durante oclusion)
                    effective_lost_frames = lost_frames

                    target_id = trace.get("target_track_id")
                    det = by_id.get(target_id)

                    # Incluso si el tracker mantiene el mismo ID, validamos apariencia.
                    # Umbral mas estricto (0.45 vs 0.28 anterior) para detectar cuando
                    # el ID fue transferido a otra persona durante un cruce/oclusion.
                    if det is not None:
                        feature, sim = self._candidate_appearance_score(frame, trace, det["bbox"])
                        det["_appearance_feature"] = feature
                        det["_appearance_similarity"] = sim
                        seen_frames = int(trace.get("last_seen_frame", 0))
                        _reject = (
                            sim is not None
                            and seen_frames > 5
                            and sim < float(AI_TRACK_SAME_ID_MIN_SIMILARITY)
                        )

                        # Validacion adicional post-oclusion: cuando el tracker mantiene
                        # el mismo ID pero la persona paso por detras de otra, el ID
                        # puede haber sido transferido al oclusor. Si la nueva posicion
                        # es inconsistente con la trayectoria predicha Y la similitud
                        # de apariencia no es alta, probablemente hubo intercambio.
                        if not _reject and trace.get("occluded") and sim is not None:
                            bboxes_hist = trace.get("bboxes", {})
                            last_f = int(trace.get("last_seen_frame", 0))
                            last_b = bboxes_hist.get(last_f)
                            if last_b:
                                vx_t, vy_t = trace.get("velocity", (0.0, 0.0))
                                elapsed_t  = max(0, frame_idx - last_f)
                                lcx, lcy   = self._bbox_center(last_b)
                                pred_cx_t  = lcx + vx_t * elapsed_t
                                pred_cy_t  = lcy + vy_t * elapsed_t
                                dcx, dcy   = self._bbox_center(det["bbox"])
                                ldiag      = max(1.0, (last_b[2] ** 2 + last_b[3] ** 2) ** 0.5)
                                pos_dist   = ((dcx - pred_cx_t) ** 2 + (dcy - pred_cy_t) ** 2) ** 0.5
                                # Posicion muy alejada del predicho + apariencia dudosa → rechazo
                                if pos_dist > ldiag * 2.2 and sim < 0.64:
                                    _reject = True

                        if _reject:
                            trace["appearance_reject_count"] = int(trace.get("appearance_reject_count", 0)) + 1
                            det = None

                    if det is None:
                        if trace.get("missing_start_frame") is None:
                            trace["missing_start_frame"] = frame_idx
                        missing = frame_idx - int(trace.get("missing_start_frame") or frame_idx)
                        trace["searching"] = True

                        # IDs de otras personas activas (no reasociar con ellas)
                        occupied = {
                            traces.get(other_q, {}).get("target_track_id")
                            for other_q in active.keys()
                            if other_q != q and not traces.get(other_q, {}).get("lost")
                        }
                        occupied = {tid for tid in occupied if tid is not None}

                        # Detectar oclusion: si hay otra persona encima de la posicion
                        # esperada, dar tiempo extra antes de declarar perdida.
                        is_occluded = self._detectar_oclusion(trace, detections, frame_idx, fps)
                        if is_occluded:
                            if not trace.get("occluded"):
                                trace["occluded"] = True
                                trace["occluded_since_frame"] = frame_idx
                            extra_frames = int(float(fps or 30.0) * float(AI_TRACK_OCCLUSION_EXTRA_SECONDS))
                            effective_lost_frames = lost_frames + extra_frames
                        else:
                            trace.setdefault("occluded", False)

                        # Tolerancia inicial (AI_TRACK_REASSOCIATE_DELAY_SECONDS) antes
                        # de buscar activamente con zona adaptativa + apariencia.
                        if AI_TRACK_ALLOW_REASSOCIATION and missing >= reassociate_delay_frames:
                            det = self._buscar_reaparicion_mejorada(
                                detections, trace, frame, frame_idx, fps, occupied
                            )

                            if det is not None:
                                old_id = trace.get("target_track_id")
                                new_id = det.get("track_id")
                                if new_id != old_id:
                                    trace["target_track_id"] = new_id
                                    trace["reacquired_count"] = int(trace.get("reacquired_count", 0)) + 1
                                    trace.setdefault("reacquired_events", []).append({
                                        "frame": frame_idx,
                                        "sec": frame_idx / float(fps or 30.0),
                                        "old_track_id": old_id,
                                        "new_track_id": new_id,
                                        "appearance_similarity": det.get("_appearance_similarity"),
                                        "delay_before_reassociation_sec": AI_TRACK_REASSOCIATE_DELAY_SECONDS,
                                        "ocluido_durante_busqueda": trace.get("occluded", False),
                                    })

                    if det is not None:
                        bbox = det["bbox"]
                        trace["bboxes"][frame_idx] = bbox
                        feature = det.get("_appearance_feature")
                        self._update_appearance_trace(trace, feature)
                        if det.get("_appearance_similarity") is not None:
                            trace["last_appearance_similarity"] = float(det.get("_appearance_similarity"))
                        trace["last_seen_frame"] = frame_idx
                        trace["last_seen_sec"] = frame_idx / float(fps or 30.0)
                        trace["missing_start_frame"] = None
                        trace["searching"] = False
                        # Persona reencontrada: limpiar estados de perdida y recuperacion
                        trace["marked_lost"] = False
                        trace["recovery_until_frame"] = None
                        # Actualizar historial de posicion y velocidad
                        cx, cy = self._bbox_center(bbox)
                        hist = trace.setdefault("position_history", [])
                        hist.append((frame_idx, cx, cy))
                        if len(hist) > 20:
                            trace["position_history"] = hist[-20:]
                        trace["velocity"] = self._velocidad_media(trace)
                        # Limpiar estado de oclusion al volver a ver la persona
                        trace["occluded"] = False
                        trace["occluded_since_frame"] = None
                    else:
                        if trace.get("missing_start_frame") is None:
                            trace["missing_start_frame"] = frame_idx
                        trace["searching"] = True

                        # Tras AI_TRACK_LOST_SECONDS (1.3 s) sin encontrar a la persona:
                        # la marcamos como PERDIDA visualmente, pero NO detenemos la busqueda.
                        # Se abre una ventana de recuperacion (AI_TRACK_RECOVERY_SECONDS, 3 s)
                        # durante la cual el tracker sigue buscando activamente en el area
                        # donde desaparecio. Si la encuentra → se reactiva normalmente.
                        # Solo al agotar esa ventana se declara la perdida definitiva.
                        if missing >= effective_lost_frames:
                            if not trace.get("marked_lost"):
                                trace["marked_lost"] = True
                                rec_frames = max(1, int(float(fps or 30.0) * AI_TRACK_RECOVERY_SECONDS))
                                trace["recovery_until_frame"] = frame_idx + rec_frames

                            # Ventana de recuperacion expirada → perdida definitiva
                            if frame_idx > int(trace.get("recovery_until_frame") or frame_idx):
                                trace["lost"] = True
                                trace["lost_at_frame"] = trace.get("last_seen_frame", frame_idx)
                                trace["last_seen_sec"] = trace.get("lost_at_frame", frame_idx) / float(fps or 30.0)
                                trace["searching"] = False
                                active.pop(q, None)

                if total_frames > 0:
                    pct = 3 + int((frame_idx / max(1, total_frames - 1)) * 92)
                    if pct != last_progress and (frame_idx % 5 == 0 or pct >= 95):
                        last_progress = pct
                        vivos = len(active)
                        buscando = sum(
                            1 for q in active.keys()
                            if traces.get(q, {}).get("searching") and not traces.get(q, {}).get("marked_lost")
                        )
                        recuperando = sum(
                            1 for q in active.keys()
                            if traces.get(q, {}).get("marked_lost")
                        )
                        msg = f"Tracking YOLO frame {frame_idx}/{total_frames} | activos {vivos} | buscando {buscando}"
                        if recuperando:
                            msg += f" | PERDIDO buscando {recuperando}"
                        self.progreso.emit(min(95, pct), msg)
                if not active:
                    break

            self.progreso.emit(96, "Preparando muestras de tracking para vista previa e IA...")
            for q, trace in traces.items():
                bboxes = trace.get("bboxes", {})
                if not bboxes:
                    trace["sample_indices"] = []
                    trace.setdefault("first_seen_sec", 0.0)
                    trace.setdefault("last_seen_sec", 0.0)
                    continue
                last_seen = int(trace.get("last_seen_frame", max(bboxes.keys())))
                valid_samples = [idx for idx in sample_indices_global if idx in bboxes and idx <= last_seen]
                if last_seen not in valid_samples and last_seen > 0:
                    valid_samples.append(last_seen)
                valid_samples = sorted(set(valid_samples))
                max_imgs = max(1, int(AI_TRACK_MAX_IMAGES_PER_PERSON))
                if len(valid_samples) > max_imgs:
                    valid_samples = [
                        valid_samples[int(round(i * (len(valid_samples) - 1) / float(max_imgs - 1)))]
                        for i in range(max_imgs)
                    ]
                    valid_samples = sorted(set(valid_samples))
                trace["sample_indices"] = valid_samples
                trace["first_seen_sec"] = float(trace.get("first_seen_frame", 0)) / float(fps or 30.0)
                trace["last_seen_sec"] = float(trace.get("last_seen_frame", 0)) / float(fps or 30.0)
                trace["visible_duration_sec"] = max(0.0, trace["last_seen_sec"] - trace["first_seen_sec"])
                re_count = int(trace.get("reacquired_count", 0))
                reject_count = int(trace.get("appearance_reject_count", 0))
                re_msg = (
                    f" Reasociado {re_count} vez/veces durante busqueda "
                    f"tras tolerancia inicial de {AI_TRACK_REASSOCIATE_DELAY_SECONDS:.1f}s."
                    if re_count else ""
                )
                if reject_count:
                    re_msg += f" Rechazo {reject_count} caja(s) por no parecerse visualmente al sujeto original."
                if trace.get("lost"):
                    trace["status"] = (
                        f"Perdido tras {AI_TRACK_LOST_SECONDS:.1f}s sin deteccion. "
                        f"Aparece de {trace['first_seen_sec']:.2f}s a {trace['last_seen_sec']:.2f}s."
                        f"{re_msg}"
                    )
                else:
                    trace["status"] = (
                        f"Detectado de {trace['first_seen_sec']:.2f}s a {trace['last_seen_sec']:.2f}s."
                        f"{re_msg}"
                    )

            self.progreso.emit(100, "Tracking YOLO terminado.")
            self.terminado.emit(traces)
        except Exception as exc:
            self.error.emit(str(exc))
        finally:
            if cap is not None:
                cap.release()


class TrackingProgressDialog(QDialog):
    """Dialogo modal con barra de progreso para preprocesar tracking YOLO."""

    def __init__(self, video_path: str, puntos: list, parent=None):
        super().__init__(parent)
        self.video_path = video_path
        self.puntos = puntos
        self.tracking_data = None
        self.worker = None
        self.worker_thread = None

        self.setWindowTitle("Procesando tracking YOLO")
        self.setMinimumSize(520, 160)
        self.setWindowFlags(self.windowFlags() & ~Qt.WindowContextHelpButtonHint)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(18, 16, 18, 16)
        self.lbl = QLabel("Preparando tracking YOLO...")
        self.lbl.setWordWrap(True)
        layout.addWidget(self.lbl)

        self.progress = QProgressBar()
        self.progress.setRange(0, 100)
        self.progress.setValue(0)
        layout.addWidget(self.progress)

        btn_row = QHBoxLayout()
        btn_row.addStretch()
        self.btn_cancel = QPushButton("Cancelar")
        self.btn_cancel.clicked.connect(self._cancelar)
        btn_row.addWidget(self.btn_cancel)
        layout.addLayout(btn_row)

        QTimer.singleShot(0, self._iniciar)

    def _iniciar(self):
        self.worker = YOLOTrackingBatchWorker(self.video_path, self.puntos)
        self.worker_thread = QThread(self)
        self.worker.moveToThread(self.worker_thread)
        self.worker_thread.started.connect(self.worker.run)
        self.worker.progreso.connect(self._progreso)
        self.worker.error.connect(self._error)
        self.worker.terminado.connect(self._terminado)
        self.worker.terminado.connect(self.worker_thread.quit)
        self.worker.error.connect(self.worker_thread.quit)
        self.worker.terminado.connect(self.worker.deleteLater)
        self.worker_thread.finished.connect(self.worker_thread.deleteLater)
        self.worker_thread.start()

    def _progreso(self, value: int, msg: str):
        self.progress.setValue(max(0, min(100, int(value))))
        self.lbl.setText(msg)

    def _error(self, msg: str):
        self.lbl.setText(f"Error: {msg}")
        QMessageBox.critical(self, "Error de tracking YOLO", msg)
        self.reject()

    def _terminado(self, tracking_data: dict):
        self.tracking_data = tracking_data
        self.progress.setValue(100)
        self.lbl.setText("Tracking terminado. Abriendo vista previa...")
        self.accept()

    def _cancelar(self):
        if self.worker:
            self.worker.cancelar()
        self.lbl.setText("Cancelando tracking...")
        self.btn_cancel.setEnabled(False)

    def closeEvent(self, event):
        if self.worker_thread and self.worker_thread.isRunning():
            self._cancelar()
            event.ignore()
            return
        event.accept()


class TrackingPreviewDialog(QDialog):
    """Vista previa para verificar si la caja de tracking sigue al sujeto correcto."""

    def __init__(self, annotator: "VideoAnnotator", puntos: list, tracking_data: dict, parent=None):
        super().__init__(parent)
        self.annotator = annotator
        self.video_path = annotator.video_path
        self.puntos = puntos
        self.tracking_data = tracking_data or {}
        self.idx = 0
        self.is_playing = False

        self.cap = cv2.VideoCapture(self.video_path)
        self.fps = self.cap.get(cv2.CAP_PROP_FPS) or annotator.fps or 30
        self.total_frames = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT))
        self.helper = AIAnalysisWorker(self.video_path, [], "", self.tracking_data)

        self.setWindowTitle("Vista previa de tracking YOLO antes de enviar a OpenAI")
        self.resize(1280, 780)
        self.setWindowFlags(self.windowFlags() & ~Qt.WindowContextHelpButtonHint)

        self.timer = QTimer(self)
        self.timer.timeout.connect(self._loop)

        self._build_ui()
        if self.puntos:
            self.lista_ids.setCurrentRow(0)
            self._mostrar_frame(0)

    def _build_ui(self):
        layout = QVBoxLayout(self)
        layout.setContentsMargins(10, 10, 10, 10)
        splitter = QSplitter(Qt.Horizontal)

        left = QWidget()
        left_layout = QVBoxLayout(left)
        left_layout.setContentsMargins(0, 0, 8, 0)

        self.scroll = QScrollArea()
        self.scroll.setWidgetResizable(False)
        self.scroll.setAlignment(Qt.AlignCenter)
        self.frame_label = QLabel()
        self.frame_label.setAlignment(Qt.AlignCenter)
        self.frame_label.setMinimumSize(780, 500)
        self.frame_label.setStyleSheet(
            "background-color: #111318; border: 1px solid #3a3d4a; border-radius: 4px;"
        )
        self.scroll.setWidget(self.frame_label)
        left_layout.addWidget(self.scroll, stretch=1)

        controls = QHBoxLayout()
        self.btn_play = QPushButton("▶ Play")
        self.btn_play.setFixedWidth(90)
        self.btn_play.clicked.connect(self._toggle_play)
        controls.addWidget(self.btn_play)
        self.lbl_time = QLabel("00:00 / 00:00")
        self.lbl_time.setFont(QFont("Arial", 10, QFont.Bold))
        controls.addWidget(self.lbl_time)
        self.slider = QSlider(Qt.Horizontal)
        self.slider.setRange(0, max(0, self.total_frames - 1))
        self.slider.valueChanged.connect(self._slider_moved)
        controls.addWidget(self.slider, stretch=1)
        left_layout.addLayout(controls)

        self.lbl_status = QLabel(
            "Revisa si la caja verde sigue al sujeto correcto. Si cambia de persona, cancela antes de gastar tokens."
        )
        self.lbl_status.setWordWrap(True)
        self.lbl_status.setStyleSheet(
            "color: #cfd3dc; padding: 6px; background: #23252e; border: 1px solid #3a3d4a; border-radius: 4px;"
        )
        left_layout.addWidget(self.lbl_status)
        splitter.addWidget(left)

        right = QWidget()
        right_layout = QVBoxLayout(right)
        right_layout.setContentsMargins(8, 0, 0, 0)
        lbl = QLabel("IDs verificados por YOLO:")
        lbl.setStyleSheet("font-weight: bold; color: #8ab4f8;")
        right_layout.addWidget(lbl)
        self.lista_ids = QListWidget()
        for punto in self.puntos:
            trace = self._trace_para_punto(punto) or {}
            status = trace.get("status") or trace.get("error") or "sin estado"
            self.lista_ids.addItem(
                f"ID {punto.get('id')} | bbx {punto.get('bbx')} | {status}"
            )
        self.lista_ids.currentRowChanged.connect(self._cambiar_id)
        right_layout.addWidget(self.lista_ids, stretch=1)

        hint = QLabel(
            "Si YOLO marca PERDIDO significa que no detecto de nuevo a la persona durante 1.5 segundos. "
            "En ese caso la IA recibira solo el tramo visible."
        )
        hint.setWordWrap(True)
        hint.setStyleSheet("color: #9aa0ad; font-size: 12px;")
        right_layout.addWidget(hint)

        btns = QHBoxLayout()
        self.btn_continuar = QPushButton("✔ Continuar con IA")
        self.btn_continuar.setStyleSheet(
            "background-color: #2e7d4f; color: #fff; padding: 8px; font-weight: bold; border: 1px solid #3a9d63;"
        )
        self.btn_continuar.clicked.connect(self.accept)
        btns.addWidget(self.btn_continuar)
        self.btn_cancelar = QPushButton("Cancelar")
        self.btn_cancelar.setStyleSheet("color: #ff6b6b; padding: 8px;")
        self.btn_cancelar.clicked.connect(self.reject)
        btns.addWidget(self.btn_cancelar)
        right_layout.addLayout(btns)
        splitter.addWidget(right)
        splitter.setStretchFactor(0, 3)
        splitter.setStretchFactor(1, 1)
        layout.addWidget(splitter)

    def _trace_para_punto(self, punto: dict):
        q = punto.get("queue_index")
        trace = self.tracking_data.get(q)
        if trace is None:
            try:
                trace = self.tracking_data.get(int(q))
            except (TypeError, ValueError):
                trace = None
        return trace

    def _cambiar_id(self, row: int):
        if row < 0 or row >= len(self.puntos):
            return
        self.idx = row
        self.slider.blockSignals(True)
        self.slider.setValue(0)
        self.slider.blockSignals(False)
        self._mostrar_frame(0)

    def _bbox_para_frame(self, frame_idx: int):
        if not self.puntos:
            return None, False
        trace = self._trace_para_punto(self.puntos[self.idx]) or {}
        if trace.get("error"):
            return None, True
        lost_at = trace.get("lost_at_frame")
        if lost_at is not None and frame_idx > int(lost_at):
            return None, True
        bbox = self.helper._bbox_trace_para_frame(trace, frame_idx)
        return bbox, False

    def _slider_moved(self, val: int):
        self._mostrar_frame(val)

    def _toggle_play(self):
        self.is_playing = not self.is_playing
        if self.is_playing:
            self.btn_play.setText("⏸ Pause")
            self.timer.start(max(1, int(1000 / (self.fps or 30))))
        else:
            self.btn_play.setText("▶ Play")
            self.timer.stop()

    def _loop(self):
        val = self.slider.value() + 1
        if val >= self.slider.maximum():
            self.is_playing = False
            self.timer.stop()
            self.btn_play.setText("▶ Play")
            return
        self.slider.setValue(val)

    def _mostrar_frame(self, frame_idx: int):
        if not self.cap or not self.cap.isOpened():
            self.frame_label.setText("No se pudo abrir el video.")
            return
        frame_idx = max(0, min(int(frame_idx), max(0, self.total_frames - 1)))
        self.cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
        ok, frame = self.cap.read()
        if not ok:
            self.frame_label.setText("No se pudo leer el frame.")
            return

        punto = self.puntos[self.idx] if self.puntos else {}
        trace = self._trace_para_punto(punto) or {}
        bbox, perdido = self._bbox_para_frame(frame_idx)
        if bbox is not None:
            x, y, bw, bh = self.helper._clamp_bbox(bbox, frame.shape)
            x1, y1 = int(round(x)), int(round(y))
            x2, y2 = int(round(x + bw)), int(round(y + bh))
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 3)
            cv2.putText(
                frame,
                f"ID {punto.get('id')} YOLO",
                (x1, max(24, y1 - 8)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.75,
                (0, 255, 0),
                2,
            )
        else:
            coords = self.helper._parse_bbx(punto.get("bbx", ""))
            if coords and frame_idx == 0:
                self.helper._dibujar_punto(frame, coords[0], coords[1], f"ID {punto.get('id')}")
            if perdido:
                cv2.putText(
                    frame,
                    "TRACKING PERDIDO",
                    (18, 40),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.95,
                    (0, 0, 255),
                    3,
                )

        sec = frame_idx / float(self.fps or 30)
        total_sec = int(self.total_frames / self.fps) if self.fps else 0
        self.lbl_time.setText(
            f"{int(sec) // 60:02d}:{int(sec) % 60:02d} / {total_sec // 60:02d}:{total_sec % 60:02d}"
        )
        self.lbl_status.setText(trace.get("status") or trace.get("error") or "Tracking listo.")

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        h, w = rgb.shape[:2]
        canvas_w = max(1, self.frame_label.width())
        canvas_h = max(1, self.frame_label.height())
        ratio = min(canvas_w / w, canvas_h / h)
        nw, nh = max(1, int(w * ratio)), max(1, int(h * ratio))
        resized = cv2.resize(rgb, (nw, nh))
        qimg = QImage(resized.data, nw, nh, resized.shape[2] * nw, QImage.Format_RGB888).copy()
        self.frame_label.setPixmap(QPixmap.fromImage(qimg))

    def closeEvent(self, event):
        self.timer.stop()
        if self.cap:
            self.cap.release()
            self.cap = None
        event.accept()


class IARevisionVideoLabel(QLabel):
    """Label de video para la ventana de revision IA con zoom y arrastre."""

    def __init__(self, dialog=None):
        super().__init__()
        self.dialog = dialog
        self._drag_pos = None
        self.setAlignment(Qt.AlignCenter)
        self.setMinimumSize(680, 460)
        self.setMouseTracking(True)
        self.setStyleSheet(
            "background-color: #111318; border: 1px solid #3a3d4a; border-radius: 4px;"
        )

    def wheelEvent(self, event):
        if self.dialog:
            self.dialog._zoom_ia_delta(event.angleDelta().y())
            event.accept()
            return
        super().wheelEvent(event)

    def mouseDoubleClickEvent(self, event):
        if self.dialog:
            self.dialog._reset_zoom_ia()
            event.accept()
            return
        super().mouseDoubleClickEvent(event)

    def mousePressEvent(self, event):
        if event.button() == Qt.LeftButton:
            self._drag_pos = event.pos()
            self.setCursor(Qt.ClosedHandCursor)
            event.accept()
            return
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event):
        if self._drag_pos is not None and self.dialog and hasattr(self.dialog, "scroll_ia"):
            delta = event.pos() - self._drag_pos
            hbar = self.dialog.scroll_ia.horizontalScrollBar()
            vbar = self.dialog.scroll_ia.verticalScrollBar()
            hbar.setValue(hbar.value() - delta.x())
            vbar.setValue(vbar.value() - delta.y())
            event.accept()
            return
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event):
        if event.button() == Qt.LeftButton:
            self._drag_pos = None
            self.setCursor(Qt.ArrowCursor)
            event.accept()
            return
        super().mouseReleaseEvent(event)


class IARevisionDialog(QDialog):
    """Ventana flotante para revisar y confirmar registros sugeridos por IA."""

    def __init__(self, annotator: "VideoAnnotator", puntos: list, ejemplo_paths: list, tracking_data: dict | None = None, parent=None):
        super().__init__(parent)
        self.annotator = annotator
        self.video_path = annotator.video_path
        self.puntos = puntos
        self.ejemplo_paths = ejemplo_paths
        self.tracking_data = tracking_data or {}
        self.resultados = {}
        self.confirmados = set()
        self.idx = 0
        self.is_playing = False
        self.is_seeking = False
        self.worker = None
        self.worker_thread = None
        self.worker_activo = False
        self.cerrar_al_finalizar_thread = False

        self.setWindowTitle("Revision IA de registros")
        self.resize(1320, 820)
        self.setWindowFlags(self.windowFlags() & ~Qt.WindowContextHelpButtonHint)

        self.cap = cv2.VideoCapture(self.video_path)
        self.fps = self.cap.get(cv2.CAP_PROP_FPS) or annotator.fps or 30
        self.total_frames = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT))
        self.zoom_factor_ia = 1.0

        self.timer = QTimer(self)
        self.timer.timeout.connect(self._loop_video)

        self._build_ui()
        self._mostrar_item_actual()
        self._iniciar_worker()

    def _build_ui(self):
        layout = QVBoxLayout(self)
        layout.setContentsMargins(10, 10, 10, 10)

        splitter = QSplitter(Qt.Horizontal)

        left = QWidget()
        left_layout = QVBoxLayout(left)
        left_layout.setContentsMargins(0, 0, 8, 0)

        self.scroll_ia = QScrollArea()
        self.scroll_ia.setWidgetResizable(False)
        self.scroll_ia.setAlignment(Qt.AlignCenter)
        self.scroll_ia.setStyleSheet(
            "QScrollArea { background-color: #0b0c10; border: 1px solid #3a3d4a; border-radius: 4px; }"
        )

        self.frame_label = IARevisionVideoLabel(self)
        self.scroll_ia.setWidget(self.frame_label)
        left_layout.addWidget(self.scroll_ia, stretch=1)

        controls = QHBoxLayout()
        self.btn_play_ia = QPushButton("▶ Play")
        self.btn_play_ia.setFixedWidth(95)
        self.btn_play_ia.clicked.connect(self._toggle_play)
        controls.addWidget(self.btn_play_ia)

        self.btn_zoom_out_ia = QPushButton("− Zoom")
        self.btn_zoom_out_ia.setFixedWidth(80)
        self.btn_zoom_out_ia.clicked.connect(self._zoom_out_ia)
        controls.addWidget(self.btn_zoom_out_ia)

        self.btn_zoom_reset_ia = QPushButton("100%")
        self.btn_zoom_reset_ia.setFixedWidth(62)
        self.btn_zoom_reset_ia.clicked.connect(self._reset_zoom_ia)
        controls.addWidget(self.btn_zoom_reset_ia)

        self.btn_zoom_in_ia = QPushButton("+ Zoom")
        self.btn_zoom_in_ia.setFixedWidth(80)
        self.btn_zoom_in_ia.clicked.connect(self._zoom_in_ia)
        controls.addWidget(self.btn_zoom_in_ia)

        self.lbl_time_ia = QLabel("00:00 / 00:00")
        self.lbl_time_ia.setFont(QFont("Arial", 10, QFont.Bold))
        controls.addWidget(self.lbl_time_ia)

        self.slider_ia = QSlider(Qt.Horizontal)
        self.slider_ia.setRange(0, max(0, self.total_frames - 1))
        self.slider_ia.sliderPressed.connect(self._slider_press)
        self.slider_ia.sliderReleased.connect(self._slider_release)
        self.slider_ia.valueChanged.connect(self._slider_moved)
        controls.addWidget(self.slider_ia, stretch=1)

        left_layout.addLayout(controls)

        self.lbl_estado_ia = QLabel("Esperando respuesta de OpenAI...")
        self.lbl_estado_ia.setStyleSheet(
            "color: #cfd3dc; padding: 6px; background: #23252e; "
            "border: 1px solid #3a3d4a; border-radius: 4px;"
        )
        left_layout.addWidget(self.lbl_estado_ia)

        splitter.addWidget(left)

        right = QWidget()
        right_layout = QVBoxLayout(right)
        right_layout.setContentsMargins(8, 0, 0, 0)

        nav = QHBoxLayout()
        self.btn_prev = QPushButton("◀")
        self.btn_prev.clicked.connect(self._prev_item)
        nav.addWidget(self.btn_prev)

        self.lbl_nav = QLabel("")
        self.lbl_nav.setAlignment(Qt.AlignCenter)
        self.lbl_nav.setStyleSheet("font-weight: bold; color: #8ab4f8;")
        nav.addWidget(self.lbl_nav, stretch=1)

        self.btn_next = QPushButton("▶")
        self.btn_next.clicked.connect(self._next_item)
        nav.addWidget(self.btn_next)
        right_layout.addLayout(nav)

        form_group = QGroupBox("Registro sugerido por IA")
        form = QFormLayout()
        form.setLabelAlignment(Qt.AlignRight | Qt.AlignTop)
        form.setFieldGrowthPolicy(QFormLayout.ExpandingFieldsGrow)

        self.ia_bbx = QLineEdit()
        form.addRow("bbx (x,y):", self.ia_bbx)

        self.ia_id = QLineEdit()
        form.addRow("ID:", self.ia_id)

        self.ia_desc = QTextEdit()
        self.ia_desc.setMaximumHeight(80)
        form.addRow("Descripcion:", self.ia_desc)

        self.ia_atributos = QTextEdit()
        self.ia_atributos.setMaximumHeight(80)
        form.addRow("Atributos fisicos:", self.ia_atributos)

        self.ia_estado = QTextEdit()
        self.ia_estado.setMaximumHeight(80)
        form.addRow("Estado psicologico:", self.ia_estado)

        self.ia_accion = QTextEdit()
        self.ia_accion.setMaximumHeight(70)
        form.addRow("Accion atomica:", self.ia_accion)

        self.ia_inferencia = QTextEdit()
        self.ia_inferencia.setMaximumHeight(85)
        form.addRow("Inferencia contextual:", self.ia_inferencia)

        self.ia_tiempo = QLineEdit()
        form.addRow("Tiempo etiquetado:", self.ia_tiempo)

        form_group.setLayout(form)
        right_layout.addWidget(form_group)

        self.ia_linea = QTextEdit()
        self.ia_linea.setReadOnly(True)
        self.ia_linea.setMaximumHeight(82)
        self.ia_linea.setPlaceholderText("Vista previa del registro separado por punto y coma.")
        right_layout.addWidget(QLabel("Linea TXT resultante:"))
        right_layout.addWidget(self.ia_linea)

        buttons = QHBoxLayout()
        self.btn_confirmar = QPushButton("✔ Confirmar registro")
        self.btn_confirmar.setStyleSheet(
            "background-color: #2e7d4f; color: #fff; padding: 8px; "
            "font-weight: bold; border: 1px solid #3a9d63;"
        )
        self.btn_confirmar.clicked.connect(self._confirmar_actual)
        buttons.addWidget(self.btn_confirmar)

        self.btn_cancelar_ia = QPushButton("Cancelar IA")
        self.btn_cancelar_ia.setStyleSheet("color: #ffaa00; padding: 8px;")
        self.btn_cancelar_ia.clicked.connect(self._cancelar_worker)
        buttons.addWidget(self.btn_cancelar_ia)

        self.btn_cerrar = QPushButton("Cerrar")
        self.btn_cerrar.clicked.connect(self.close)
        buttons.addWidget(self.btn_cerrar)
        right_layout.addLayout(buttons)

        splitter.addWidget(right)
        splitter.setStretchFactor(0, 3)
        splitter.setStretchFactor(1, 2)
        layout.addWidget(splitter)

        for widget in (
            self.ia_bbx, self.ia_id, self.ia_desc, self.ia_atributos,
            self.ia_estado, self.ia_accion, self.ia_inferencia, self.ia_tiempo,
        ):
            if isinstance(widget, QTextEdit):
                widget.textChanged.connect(self._actualizar_linea_preview)
            else:
                widget.textChanged.connect(self._actualizar_linea_preview)

    def _iniciar_worker(self):
        ejemplos = self._leer_ejemplos()
        self.worker = AIAnalysisWorker(
            self.video_path,
            self.puntos,
            ejemplos,
            self.tracking_data,
        )
        self.worker_thread = QThread(self)
        self.worker.moveToThread(self.worker_thread)
        self.worker_thread.started.connect(self.worker.run)
        self.worker.resultado.connect(self._recibir_resultado)
        self.worker.progreso.connect(self.lbl_estado_ia.setText)
        self.worker.error.connect(self._mostrar_error_worker)
        self.worker.terminado.connect(self._worker_terminado)
        self.worker.terminado.connect(self.worker_thread.quit)
        self.worker.terminado.connect(self.worker.deleteLater)
        self.worker_thread.finished.connect(self._thread_terminado)
        self.worker_thread.finished.connect(self.worker_thread.deleteLater)
        self.worker_activo = True
        self._ia_t0 = time.time()
        self._ia_base_title = self.windowTitle()
        if not hasattr(self, "_ia_cronometro"):
            self._ia_cronometro = QTimer(self)
            self._ia_cronometro.timeout.connect(self._tick_cronometro_ia)
        self._ia_cronometro.start(1000)
        _log_ia(f"Worker de IA iniciado para {len(self.puntos)} punto(s).")
        self.worker_thread.start()

    def _leer_ejemplos(self) -> str:
        bloques = []
        restante = AI_MAX_EXAMPLE_CHARS
        for path in self.ejemplo_paths:
            if restante <= 0:
                break
            try:
                try:
                    with open(path, "r", encoding="utf-8") as f:
                        texto = f.read()
                except UnicodeDecodeError:
                    with open(path, "r", encoding="latin-1", errors="ignore") as f:
                        texto = f.read()
            except OSError:
                continue
            texto = texto.strip()
            if not texto:
                continue
            texto = texto[:restante]
            restante -= len(texto)
            bloques.append(f"Archivo: {os.path.basename(path)}\n{texto}")
        return "\n\n---\n\n".join(bloques)

    def _recibir_resultado(self, registro: dict):
        queue_index = registro.get("_queue_index")
        self.resultados[queue_index] = registro
        if self.puntos[self.idx].get("queue_index") == queue_index:
            self._llenar_formulario(registro)
            self.lbl_estado_ia.setText(
                f"Respuesta lista para ID {registro.get('id')}. Revise y confirme."
            )
            self.btn_confirmar.setEnabled(True)

    def _mostrar_error_worker(self, msg: str):
        self.lbl_estado_ia.setText(f"Error IA: {msg}")
        _log_ia(f"ERROR mostrado al usuario: {msg}")
        QMessageBox.warning(
            self, "Error de IA (OpenAI)",
            f"La IA reporto un problema:\n\n{msg}\n\n"
            "Revise la consola/terminal para ver el detalle completo."
        )

    def _tick_cronometro_ia(self):
        """Actualiza el titulo con los segundos transcurridos mientras la IA trabaja."""
        if not getattr(self, "worker_activo", False):
            if hasattr(self, "_ia_cronometro"):
                self._ia_cronometro.stop()
            self.setWindowTitle(getattr(self, "_ia_base_title", self.windowTitle()))
            return
        seg = int(time.time() - getattr(self, "_ia_t0", time.time()))
        base = getattr(self, "_ia_base_title", "Revision con IA")
        self.setWindowTitle(f"{base}  —  trabajando {seg}s (esperando a OpenAI)")

    def _worker_terminado(self):
        self.worker_activo = False
        self.btn_cancelar_ia.setEnabled(False)
        if hasattr(self, "_ia_cronometro"):
            self._ia_cronometro.stop()
        self.setWindowTitle(getattr(self, "_ia_base_title", self.windowTitle()))
        _log_ia("Worker de IA terminado.")
        if not self.resultados:
            self.lbl_estado_ia.setText("La consulta IA termino sin registros listos.")
        elif len(self.confirmados) >= len(self.puntos):
            self.lbl_estado_ia.setText("Proceso IA terminado.")
            self.cerrar_al_finalizar_thread = True
        else:
            self.lbl_estado_ia.setText("OpenAI termino. Quedan registros por revisar.")

    def _thread_terminado(self):
        if self.cerrar_al_finalizar_thread:
            QMessageBox.information(
                self, "IA terminada",
                "Todos los registros revisados fueron confirmados."
            )
            self.accept()
        self.worker_thread = None
        self.worker = None

    def _cancelar_worker(self):
        if self.worker and self.worker_activo:
            self.worker.cancelar()
            self.btn_cancelar_ia.setEnabled(False)
            self.lbl_estado_ia.setText("Cancelando IA; espere a que termine la llamada actual...")

    def _mostrar_item_actual(self):
        punto = self.puntos[self.idx]
        self.lbl_nav.setText(
            f"Registro IA {self.idx + 1} / {len(self.puntos)}  |  ID {punto.get('id')}"
        )
        self.btn_prev.setEnabled(self.idx > 0)
        self.btn_next.setEnabled(self.idx < len(self.puntos) - 1)

        frame_idx = int(punto.get("frame_index") or 0)
        self._mostrar_frame(frame_idx)

        resultado = self.resultados.get(punto.get("queue_index"))
        if resultado:
            self._llenar_formulario(resultado)
            self.lbl_estado_ia.setText(
                f"Respuesta lista para ID {resultado.get('id')}. Revise y confirme."
            )
            self.btn_confirmar.setEnabled(punto.get("queue_index") not in self.confirmados)
        else:
            self._llenar_formulario({
                "bbx": punto.get("bbx", ""),
                "id": punto.get("id", ""),
                "descripcion": "",
                "atributos fisicos": "",
                "Estado psicologico/actitud": "",
                "Accion atomica": "",
                "Inferencia contextual": "",
                "tiempo etiquetado (hh:mm:ss)": punto.get("tiempo", ""),
            })
            self.lbl_estado_ia.setText(
                f"Esperando respuesta de OpenAI para ID {punto.get('id')}..."
            )
            self.btn_confirmar.setEnabled(False)

    def _llenar_formulario(self, reg: dict):
        self.ia_bbx.setText(str(reg.get("bbx", "")))
        self.ia_id.setText(str(reg.get("id", "")))
        self.ia_desc.setPlainText(str(reg.get("descripcion", "")))
        self.ia_atributos.setPlainText(str(reg.get("atributos fisicos", "")))
        self.ia_estado.setPlainText(str(reg.get("Estado psicologico/actitud", "")))
        self.ia_accion.setPlainText(str(reg.get("Accion atomica", "")))
        self.ia_inferencia.setPlainText(str(reg.get("Inferencia contextual", "")))
        self.ia_tiempo.setText(str(reg.get("tiempo etiquetado (hh:mm:ss)", "")))
        self._actualizar_linea_preview()

    def _registro_desde_form(self) -> dict:
        def limpio(valor):
            return str(valor if valor is not None else "").strip().replace(";", ",")

        try:
            id_val = int(self.ia_id.text().strip())
        except ValueError:
            id_val = int(self.puntos[self.idx].get("id", 1))

        return {
            "bbx": limpio(self.ia_bbx.text()),
            "id": id_val,
            "descripcion": limpiar_texto_ia_sin_especiales(self.ia_desc.toPlainText()),
            "atributos fisicos": limpiar_texto_ia_sin_especiales(self.ia_atributos.toPlainText()),
            "Estado psicologico/actitud": limpiar_texto_ia_sin_especiales(self.ia_estado.toPlainText()),
            "Accion atomica": limpiar_texto_ia_sin_especiales(self.ia_accion.toPlainText()),
            "Inferencia contextual": limpiar_texto_ia_sin_especiales(self.ia_inferencia.toPlainText()),
            "tiempo etiquetado (hh:mm:ss)": limpio(self.ia_tiempo.text()),
        }

    def _actualizar_linea_preview(self):
        reg = self._registro_desde_form_sin_validar()
        self.ia_linea.setPlainText(";".join(str(reg.get(col, "")) for col in COLUMNAS_TXT))

    def _registro_desde_form_sin_validar(self) -> dict:
        return {
            "bbx": self.ia_bbx.text().strip(),
            "id": self.ia_id.text().strip(),
            "descripcion": self.ia_desc.toPlainText().strip(),
            "atributos fisicos": self.ia_atributos.toPlainText().strip(),
            "Estado psicologico/actitud": self.ia_estado.toPlainText().strip(),
            "Accion atomica": self.ia_accion.toPlainText().strip(),
            "Inferencia contextual": self.ia_inferencia.toPlainText().strip(),
            "tiempo etiquetado (hh:mm:ss)": self.ia_tiempo.text().strip(),
        }

    def _confirmar_actual(self):
        punto = self.puntos[self.idx]
        queue_index = punto.get("queue_index")
        if queue_index not in self.resultados:
            self.lbl_estado_ia.setText(
                f"Todavia esperando respuesta de OpenAI para ID {punto.get('id')}..."
            )
            return

        reg = self._registro_desde_form()
        source_index = punto.get("source_index")
        if source_index is not None and 0 <= source_index < len(self.annotator.registros):
            self.annotator.registros[source_index] = reg
            accion = f"actualizado en fila {source_index + 1}"
        else:
            self.annotator.registros.append(reg)
            accion = "agregado"

        self.confirmados.add(queue_index)
        self.annotator._refrescar_tabla()
        self.annotator._delete_temp_form()
        self.annotator._autosave()
        if self.annotator.cap and not self.annotator.is_playing:
            self.annotator.procesar_y_dibujar_frame()

        self.lbl_estado_ia.setText(f"Registro ID {reg.get('id')} {accion}.")
        self.btn_confirmar.setEnabled(False)

        if self.idx < len(self.puntos) - 1:
            self.idx += 1
            self._mostrar_item_actual()
        elif len(self.confirmados) >= len(self.puntos):
            if self.worker_activo or (self.worker_thread and self.worker_thread.isRunning()):
                self.cerrar_al_finalizar_thread = True
                self.lbl_estado_ia.setText("Todo confirmado. Cerrando cuando termine OpenAI...")
            else:
                QMessageBox.information(
                    self, "IA terminada",
                    "Todos los registros revisados fueron confirmados."
                )
                self.accept()

    def _prev_item(self):
        if self.idx > 0:
            self.idx -= 1
            self._mostrar_item_actual()

    def _next_item(self):
        if self.idx < len(self.puntos) - 1:
            self.idx += 1
            self._mostrar_item_actual()

    def _zoom_ia_delta(self, delta: int):
        if delta == 0:
            return
        factor = 1.18 if delta > 0 else 1 / 1.18
        self._set_zoom_ia(self.zoom_factor_ia * factor)

    def _zoom_in_ia(self):
        self._set_zoom_ia(self.zoom_factor_ia * 1.18)

    def _zoom_out_ia(self):
        self._set_zoom_ia(self.zoom_factor_ia / 1.18)

    def _reset_zoom_ia(self):
        self._set_zoom_ia(1.0)

    def _set_zoom_ia(self, value: float):
        self.zoom_factor_ia = max(0.25, min(5.0, float(value)))
        self.btn_zoom_reset_ia.setText(f"{int(self.zoom_factor_ia * 100)}%")
        if self.cap and self.cap.isOpened() and self.puntos:
            self._mostrar_frame(self.slider_ia.value())

    def _toggle_play(self):
        if not self.cap or not self.cap.isOpened():
            return
        self.is_playing = not self.is_playing
        if self.is_playing:
            self.btn_play_ia.setText("⏸ Pause")
            self.timer.start(max(1, int(1000 / (self.fps or 30))))
        else:
            self.btn_play_ia.setText("▶ Play")
            self.timer.stop()

    def _loop_video(self):
        if not self.cap or not self.cap.isOpened():
            return
        current = int(self.cap.get(cv2.CAP_PROP_POS_FRAMES))
        ok, frame = self.cap.read()
        if not ok:
            self.is_playing = False
            self.timer.stop()
            self.btn_play_ia.setText("▶ Play")
            return
        self._render_frame(frame, current)

    def _slider_press(self):
        self.is_seeking = True

    def _slider_release(self):
        self.is_seeking = False
        self._mostrar_frame(self.slider_ia.value())

    def _slider_moved(self, val: int):
        if self.is_seeking:
            self._mostrar_frame(val)

    def _mostrar_frame(self, frame_idx: int):
        if not self.cap or not self.cap.isOpened():
            self.frame_label.setText("No se pudo abrir el video.")
            return
        frame_idx = max(0, min(int(frame_idx), max(0, self.total_frames - 1)))
        self.cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
        ok, frame = self.cap.read()
        if not ok:
            self.frame_label.setText("No se pudo leer el frame.")
            return
        self._render_frame(frame, frame_idx)

    def _render_frame(self, frame, frame_idx: int):
        frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        self._dibujar_marcadores(frame)

        total_sec = int(self.total_frames / self.fps) if self.fps else 0
        cur_sec = int(frame_idx / self.fps) if self.fps else 0
        self.lbl_time_ia.setText(
            f"{cur_sec // 60:02d}:{cur_sec % 60:02d} / "
            f"{total_sec // 60:02d}:{total_sec % 60:02d}"
        )
        self.slider_ia.blockSignals(True)
        self.slider_ia.setValue(frame_idx)
        self.slider_ia.blockSignals(False)

        h, w = frame.shape[:2]
        canvas_w = max(1, self.scroll_ia.viewport().width())
        canvas_h = max(1, self.scroll_ia.viewport().height())
        ratio = min(canvas_w / w, canvas_h / h) * max(0.25, self.zoom_factor_ia)
        new_w = max(1, int(w * ratio))
        new_h = max(1, int(h * ratio))
        resized = cv2.resize(frame, (new_w, new_h))
        qimg = QImage(
            resized.data, new_w, new_h, resized.shape[2] * new_w, QImage.Format_RGB888
        ).copy()
        self.frame_label.resize(new_w, new_h)
        self.frame_label.setPixmap(QPixmap.fromImage(qimg))

    def _dibujar_marcadores(self, frame):
        for reg in self.annotator.registros:
            coords = self._parse_bbx(reg.get("bbx", ""))
            if not coords:
                continue
            x, y = coords
            if 0 <= x < frame.shape[1] and 0 <= y < frame.shape[0]:
                cv2.circle(frame, (x, y), 9, (255, 215, 0), 2)
                cv2.putText(
                    frame, f"ID {reg.get('id','?')}", (x + 12, y - 8),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 215, 0), 2,
                )

        punto = self.puntos[self.idx] if self.puntos else None
        if not punto:
            return
        coords = self._parse_bbx(punto.get("bbx", ""))
        if not coords:
            return
        x, y = coords
        if 0 <= x < frame.shape[1] and 0 <= y < frame.shape[0]:
            overlay = frame.copy()
            cv2.rectangle(overlay, (x - 14, y - 14), (x + 14, y + 14), (0, 255, 0), -1)
            cv2.addWeighted(overlay, 0.45, frame, 0.55, 0, frame)
            cv2.putText(
                frame, f"IA ID {punto.get('id')}", (x + 16, y + 18),
                cv2.FONT_HERSHEY_SIMPLEX, 0.58, (0, 255, 0), 2,
            )

    def _parse_bbx(self, text):
        try:
            x, y = [int(float(v.strip())) for v in str(text).split(",")[:2]]
            return x, y
        except (TypeError, ValueError):
            return None

    def resizeEvent(self, event):
        super().resizeEvent(event)
        if self.cap and not self.is_playing and self.puntos:
            self._mostrar_frame(self.slider_ia.value())

    def closeEvent(self, event):
        if self.worker_activo or (self.worker_thread and self.worker_thread.isRunning()):
            self._cancelar_worker()
            QMessageBox.information(
                self, "IA en proceso",
                "La consulta de OpenAI sigue activa. Espere a que termine para cerrar esta ventana."
            )
            event.ignore()
            return
        self._liberar_recursos()
        event.accept()

    def done(self, result):
        self._liberar_recursos()
        super().done(result)

    def _liberar_recursos(self):
        self.timer.stop()
        if self.cap:
            self.cap.release()
            self.cap = None


# ─────────────────────────────────────────────────────────────────────────────
# VIDEO LABEL — con soporte de arrastre y clic derecho
# ─────────────────────────────────────────────────────────────────────────────

class VideoLabel(QLabel):
    """
    QLabel para mostrar el video.

    Comportamiento de ratón:
      • SIN foco  — clic izq → establece nuevo punto de foco
      • CON foco  — clic izq (y arrastre) → mueve el centro del foco
      • CON foco  — clic der → actualiza el punto/mancha a la nueva posición
    """

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setStyleSheet("background-color: black;")
        self.setAlignment(Qt.AlignCenter)
        self.setMinimumSize(480, 360)
        self.setFocusPolicy(Qt.StrongFocus)
        self.setMouseTracking(True)
        self.parent_app = None
        self._drag_active = False

    def mousePressEvent(self, event):
        if self.parent_app:
            if event.button() == Qt.LeftButton:
                if self.parent_app.is_focused:
                    self._drag_active = True
                    self.parent_app.al_mover_foco_por_click(event.x(), event.y())
                else:
                    self.parent_app.al_establecer_nuevo_foco(event.x(), event.y())
            elif event.button() == Qt.RightButton:
                if self.parent_app.is_focused:
                    self.parent_app.al_actualizar_punto_pintura(event.x(), event.y())
                else:
                    # Clic derecho sin foco: mismo que clic izquierdo
                    self.parent_app.al_establecer_nuevo_foco(event.x(), event.y())
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event):
        if self._drag_active and self.parent_app and self.parent_app.is_focused:
            self.parent_app.al_mover_foco_por_click(event.x(), event.y())
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event):
        if event.button() == Qt.LeftButton:
            self._drag_active = False
        super().mouseReleaseEvent(event)

    def wheelEvent(self, event):
        if self.parent_app:
            self.parent_app.cambiar_tamano_rueda(event.angleDelta().y())
        super().wheelEvent(event)

    def resizeEvent(self, event):
        super().resizeEvent(event)
        if self.parent_app and not self.parent_app.is_playing and self.parent_app.cap:
            self.parent_app.procesar_y_dibujar_frame()

# ─────────────────────────────────────────────────────────────────────────────
# ANOTADOR PRINCIPAL
# ─────────────────────────────────────────────────────────────────────────────

class VideoAnnotator(QMainWindow):

    def __init__(self):
        super().__init__()
        self.setWindowTitle("Anotador de Video — Versión PC")
        self.resize(1550, 880)

        # --- Estado del video ---
        self.cap             = None
        self.is_playing      = False
        self.is_focused      = False
        self.is_seeking      = False
        self.was_playing     = False
        self.real_x          = 0
        self.real_y          = 0
        self.vid_width       = 0
        self.vid_height      = 0
        self.current_ratio   = 1.0
        self.x_offset        = 0
        self.y_offset        = 0
        self.fps             = 30
        self.delay           = 33
        self.crop_start_x    = 0
        self.crop_start_y    = 0
        self.historial_puntos = []
        self.current_marker   = None  # Punto vivo del formulario/registro seleccionado: (x, y)
        self.current_marker_frame_index = None
        self.tamano_enfoque   = 300

        # --- Estado del anotador ---
        self.video_path       = None
        self.txt_path         = None
        self.registros        = []
        self.editing_index    = None
        self.waiting_for_pixel = False   # True → video en frame 0, espera clic izq.

        # --- Timer de reproducción ---
        self.timer = QTimer(self)
        self.timer.setSingleShot(True)
        self.timer.timeout.connect(self.loop_reproduccion)

        # --- Autoguardado periódico (60 s) ---
        self._autosave_timer = QTimer(self)
        self._autosave_timer.timeout.connect(self._autosave_periodico)
        self._autosave_timer.start(60_000)

        # --- Guardado temporal del formulario (debounce 5 s) ---
        self._form_debounce = QTimer(self)
        self._form_debounce.setSingleShot(True)
        self._form_debounce.setInterval(5_000)
        self._form_debounce.timeout.connect(self._save_temp_form)

        self.form_dirty    = False
        self.font_size     = 16
        self.reindexar_al_borrar = True

        self._build_ui()
        self._build_menu()
        self._build_shortcuts()
        self._connect_form_dirty_signals()
        self.apply_font_size(self.font_size)

    # =========================================================
    #  CONSTRUCCIÓN DE LA UI
    # =========================================================

    def _build_menu(self):
        menubar = self.menuBar()

        # ---- Archivo ----
        archivo_menu = menubar.addMenu("Archivo")

        act_abrir = QAction("Abrir Video...  (Ctrl+O)", self)
        act_abrir.setShortcut(QKeySequence("Ctrl+O"))
        act_abrir.triggered.connect(self.cargar_video)
        archivo_menu.addAction(act_abrir)

        self.menu_recientes = archivo_menu.addMenu("📋  Recientes")
        self.menu_recientes.aboutToShow.connect(self._build_menu_recientes)

        archivo_menu.addSeparator()

        act_cargar_txt = QAction("Cargar TXT...", self)
        act_cargar_txt.triggered.connect(self.cargar_txt)
        archivo_menu.addAction(act_cargar_txt)

        act_guardar = QAction("Guardar TXT  (Ctrl+S)", self)
        act_guardar.setShortcut(QKeySequence.Save)
        act_guardar.triggered.connect(self.guardar_txt)
        archivo_menu.addAction(act_guardar)

        archivo_menu.addSeparator()

        act_importar = QAction("📥  Importar registros de otro video…", self)
        act_importar.triggered.connect(self.abrir_importar_registros)
        archivo_menu.addAction(act_importar)

        # ---- Tamaño Enfoque ----
        tamano_menu = menubar.addMenu("Tamano Enfoque")
        for tam in [100, 200, 300, 400, 500]:
            act = QAction(f"{tam}x{tam}", self)
            act.triggered.connect(lambda _checked, t=tam: self.set_tamano_enfoque(t))
            tamano_menu.addAction(act)

        # ---- Letra ----
        letra_menu = menubar.addMenu("Letra")
        self.acciones_letra = {}
        for size in [12, 14, 16, 18, 20, 22, 24]:
            act = QAction(f"{size} px", self, checkable=True)
            act.triggered.connect(lambda _checked, s=size: self.apply_font_size(s))
            letra_menu.addAction(act)
            self.acciones_letra[size] = act

        # ---- Opciones ----
        opciones_menu = menubar.addMenu("Opciones")
        self.act_reindexar = QAction("Renumerar IDs al borrar", self, checkable=True)
        self.act_reindexar.setChecked(self.reindexar_al_borrar)
        self.act_reindexar.toggled.connect(
            lambda v: setattr(self, "reindexar_al_borrar", v)
        )
        opciones_menu.addAction(self.act_reindexar)

    def _build_menu_recientes(self):
        self.menu_recientes.clear()
        recents = load_history()
        if not recents:
            act = QAction("(sin recientes)", self)
            act.setEnabled(False)
            self.menu_recientes.addAction(act)
            return
        for entry in recents:
            path = entry.get("path", "")
            name = os.path.basename(path)
            last = entry.get("last_opened", "")
            exists = os.path.exists(path)
            label = f"{name}   [{last}]"
            if not exists:
                label += "  ⚠"
            act = QAction(label, self)
            act.setEnabled(exists)
            act.triggered.connect(lambda _checked, p=path: self._abrir_video_reciente(p))
            self.menu_recientes.addAction(act)
        self.menu_recientes.addSeparator()
        act_clear = QAction("🗑  Limpiar historial", self)
        act_clear.triggered.connect(self._limpiar_historial)
        self.menu_recientes.addAction(act_clear)

    def _abrir_video_reciente(self, path: str):
        if not os.path.exists(path):
            QMessageBox.warning(self, "No encontrado",
                                f"El archivo ya no existe:\n{path}")
            return
        self._cargar_video_path(path)

    def _limpiar_historial(self):
        save_history([])
        self.status_label.setText("Historial de recientes limpiado.")

    def _build_shortcuts(self):
        QShortcut(QKeySequence(Qt.Key_Up),    self, activated=lambda: self.mover_camara("Up"))
        QShortcut(QKeySequence(Qt.Key_Down),  self, activated=lambda: self.mover_camara("Down"))
        QShortcut(QKeySequence(Qt.Key_Left),  self, activated=lambda: self.mover_camara("Left"))
        QShortcut(QKeySequence(Qt.Key_Right), self, activated=lambda: self.mover_camara("Right"))
        QShortcut(QKeySequence(Qt.Key_Space), self, activated=self.toggle_play)
        QShortcut(QKeySequence("Ctrl+N"),     self, activated=self.limpiar_formulario)

    def _build_ui(self):
        splitter = QSplitter(Qt.Horizontal)

        # ── Panel izquierdo: video ──────────────────────────
        video_widget = QWidget()
        video_layout = QVBoxLayout(video_widget)
        video_layout.setContentsMargins(6, 6, 6, 6)

        self.video_label = VideoLabel()
        self.video_label.parent_app = self
        video_layout.addWidget(self.video_label, stretch=1)

        controls_layout = QHBoxLayout()

        self.btn_play = QPushButton("▶ Play")
        self.btn_play.setFixedWidth(95)
        self.btn_play.clicked.connect(self.toggle_play)
        controls_layout.addWidget(self.btn_play)

        self.lbl_time = QLabel("00:00 / 00:00")
        self.lbl_time.setFont(QFont("Arial", 10, QFont.Bold))
        controls_layout.addWidget(self.lbl_time)

        self.slider = QSlider(Qt.Horizontal)
        self.slider.setRange(0, 100)
        self.slider.sliderPressed.connect(self.slider_press)
        self.slider.sliderReleased.connect(self.slider_release)
        self.slider.valueChanged.connect(self.al_mover_slider)
        controls_layout.addWidget(self.slider, stretch=1)

        self.btn_focus = QPushButton("Quitar Enfoque")
        self.btn_focus.setStyleSheet("color: #ff6b6b;")
        self.btn_focus.setEnabled(False)
        self.btn_focus.clicked.connect(self.quitar_enfoque)
        controls_layout.addWidget(self.btn_focus)

        video_layout.addLayout(controls_layout)

        self.status_label = QLabel("Cargue un video desde Archivo → Abrir Video.")
        self.status_label.setStyleSheet(
            "color: #cfd3dc; padding: 6px; background: #23252e; "
            "border: 1px solid #3a3d4a; border-radius: 4px;"
        )
        video_layout.addWidget(self.status_label)
        splitter.addWidget(video_widget)

        # ── Panel derecho: formulario + tabla ───────────────
        right_widget = QWidget()
        right_layout = QVBoxLayout(right_widget)
        right_layout.setContentsMargins(6, 6, 6, 6)

        form_group = QGroupBox("Registro de etiquetado")
        form_layout = QFormLayout()
        form_layout.setLabelAlignment(Qt.AlignRight | Qt.AlignTop)
        form_layout.setFieldGrowthPolicy(QFormLayout.ExpandingFieldsGrow)

        self.input_bbx = QLineEdit()
        self.input_bbx.setPlaceholderText("e.g. 1401,867  (clic en el video → autorellena)")
        form_layout.addRow("bbx (x,y):", self.input_bbx)

        self.input_id = QSpinBox()
        self.input_id.setRange(1, 99999)
        self.input_id.setValue(1)
        form_layout.addRow("ID:", self.input_id)

        self.input_desc = QTextEdit()
        self.input_desc.setMaximumHeight(75)
        self.input_desc.setPlaceholderText("Descripción general del sujeto...")
        form_layout.addRow("Descripcion:", self.input_desc)

        self.input_atributos = QTextEdit()
        self.input_atributos.setMaximumHeight(75)
        self.input_atributos.setPlaceholderText("Ropa, edad aprox., complexión, etc.")
        form_layout.addRow("Atributos fisicos:", self.input_atributos)

        self.input_estado = QTextEdit()
        self.input_estado.setMaximumHeight(75)
        self.input_estado.setPlaceholderText("Tranquilo, apresurado, distraído, etc.")
        form_layout.addRow("Estado psicologico:", self.input_estado)

        self.input_accion = QTextEdit()
        self.input_accion.setMaximumHeight(75)
        self.input_accion.setPlaceholderText("Camina, observa, toma un producto, etc.")
        form_layout.addRow("Accion atomica:", self.input_accion)

        self.input_inferencia = QTextEdit()
        self.input_inferencia.setMaximumHeight(75)
        self.input_inferencia.setPlaceholderText("Hipótesis sobre la intención / contexto.")
        form_layout.addRow("Inferencia contextual:", self.input_inferencia)

        tiempo_row = QHBoxLayout()
        self.input_tiempo = QLineEdit()
        self.input_tiempo.setPlaceholderText("hh:mm:ss")
        tiempo_row.addWidget(self.input_tiempo)
        btn_capt = QPushButton("Tomar tiempo actual del video")
        btn_capt.clicked.connect(self.tomar_tiempo_actual)
        tiempo_row.addWidget(btn_capt)
        form_layout.addRow("Tiempo etiquetado:", tiempo_row)

        form_group.setLayout(form_layout)
        right_layout.addWidget(form_group)

        btns_widget = QVBoxLayout()
        btns_widget.setSpacing(5)

        # ── Fila 1: acción principal + guardar + cancelar ──
        btn_row1 = QHBoxLayout()

        self.btn_nuevo_pixel = QPushButton("📍 Seleccionar nuevo pixel")
        self.btn_nuevo_pixel.setStyleSheet(
            "background-color: #1a3a5c; color: #8ab4f8; font-weight: bold; "
            "border: 1px solid #3b6ea8; padding: 7px;"
        )
        self.btn_nuevo_pixel.clicked.connect(self.seleccionar_nuevo_pixel)
        btn_row1.addWidget(self.btn_nuevo_pixel)

        self.btn_ia = QPushButton("IA")
        self.btn_ia.setStyleSheet(
            "background-color: #5c3a1a; color: #ffd28a; font-weight: bold; "
            "border: 1px solid #b87a28; padding: 7px;"
        )
        self.btn_ia.setToolTip(
            "Analiza con OpenAI el punto actual del formulario "
            "o las filas seleccionadas de la tabla."
        )
        self.btn_ia.clicked.connect(self.abrir_revision_ia)
        btn_row1.addWidget(self.btn_ia)

        self.btn_guardar_registro = QPushButton("✔ Guardar registro")
        self.btn_guardar_registro.setStyleSheet(
            "background-color: #2e7d4f; color: #fff; padding: 7px; "
            "font-weight: bold; border: 1px solid #3a9d63;"
        )
        self.btn_guardar_registro.clicked.connect(self.guardar_registro)
        btn_row1.addWidget(self.btn_guardar_registro)

        self.btn_cancelar_edicion = QPushButton("✖ Cancelar edición")
        self.btn_cancelar_edicion.setStyleSheet(
            "color: #ffaa00; border: 1px solid #806000; padding: 7px;"
        )
        self.btn_cancelar_edicion.setVisible(False)
        self.btn_cancelar_edicion.clicked.connect(self.cancelar_edicion)
        btn_row1.addWidget(self.btn_cancelar_edicion)

        btns_widget.addLayout(btn_row1)

        # ── Fila 2: limpiar + eliminar ──
        btn_row2 = QHBoxLayout()

        self.btn_limpiar = QPushButton("Limpiar formulario")
        self.btn_limpiar.clicked.connect(self.limpiar_formulario)
        btn_row2.addWidget(self.btn_limpiar)

        self.btn_eliminar = QPushButton("Eliminar seleccionado")
        self.btn_eliminar.setStyleSheet("color: #ff6b6b;")
        self.btn_eliminar.clicked.connect(self.eliminar_seleccionado)
        btn_row2.addWidget(self.btn_eliminar)

        btns_widget.addLayout(btn_row2)

        # ── Fila 3: importar registros ──
        btn_row3 = QHBoxLayout()

        self.btn_importar = QPushButton("📥  Importar registros de otro video")
        self.btn_importar.setStyleSheet(
            "background-color: #28205a; color: #c0a8f8; padding: 7px;"
            " font-weight: bold; border: 1px solid #6050b8; border-radius: 5px;"
        )
        self.btn_importar.setToolTip(
            "Abre un explorador de videos etiquetados\n"
            "para copiar o crear registros desde ellos."
        )
        self.btn_importar.clicked.connect(self.abrir_importar_registros)
        btn_row3.addWidget(self.btn_importar)

        btns_widget.addLayout(btn_row3)
        right_layout.addLayout(btns_widget)

        right_layout.addWidget(QLabel("Registros (clic en fila para editar):"))

        self.tabla = QTableWidget()
        self.tabla.setColumnCount(len(COLUMNAS_TXT))
        self.tabla.setHorizontalHeaderLabels(COLUMNAS_TXT)
        self.tabla.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.tabla.setSelectionMode(QAbstractItemView.ExtendedSelection)
        self.tabla.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.tabla.cellClicked.connect(self.cargar_registro_a_form)
        self.tabla.setContextMenuPolicy(Qt.CustomContextMenu)
        self.tabla.customContextMenuRequested.connect(self._menu_contextual_tabla)
        header = self.tabla.horizontalHeader()
        header.setSectionResizeMode(QHeaderView.Interactive)
        header.setStretchLastSection(True)
        self.tabla.setAlternatingRowColors(True)
        right_layout.addWidget(self.tabla, stretch=1)

        self.btn_guardar_txt = QPushButton("💾  Guardar cambios en el archivo TXT  (Ctrl+S)")
        self.btn_guardar_txt.setStyleSheet(
            "background-color: #1f6feb; color: #fff; padding: 11px; "
            "font-weight: bold; border-radius: 5px; border: 1px solid #3b82f6;"
        )
        self.btn_guardar_txt.clicked.connect(self.guardar_txt)
        right_layout.addWidget(self.btn_guardar_txt)

        splitter.addWidget(right_widget)
        splitter.setStretchFactor(0, 3)
        splitter.setStretchFactor(1, 2)
        splitter.setSizes([900, 650])
        self.setCentralWidget(splitter)

    def _connect_form_dirty_signals(self):
        """Conecta señales de cambio del formulario al flag sucio."""
        self.input_bbx.textChanged.connect(self._on_bbx_changed)
        self.input_desc.textChanged.connect(self._mark_form_dirty)
        self.input_atributos.textChanged.connect(self._mark_form_dirty)
        self.input_estado.textChanged.connect(self._mark_form_dirty)
        self.input_accion.textChanged.connect(self._mark_form_dirty)
        self.input_inferencia.textChanged.connect(self._mark_form_dirty)
        self.input_tiempo.textChanged.connect(self._mark_form_dirty)

    def _mark_form_dirty(self):
        self.form_dirty = True
        if self.video_path:
            self._form_debounce.start()

    def _on_bbx_changed(self):
        """Sincroniza el marcador vivo con el bbx escrito o cargado en el formulario."""
        self._mark_form_dirty()
        self._set_current_marker_from_bbx()
        if self.cap and not self.is_playing:
            self.procesar_y_dibujar_frame()

    # =========================================================
    #  TEMA / LETRA
    # =========================================================

    def apply_font_size(self, fs: int):
        self.font_size = int(fs)
        app = QApplication.instance()
        if app:
            app.setStyleSheet(build_dark_style(self.font_size))
        self.lbl_time.setFont(QFont("Arial", self.font_size, QFont.Bold))
        self._refrescar_tabla()
        if hasattr(self, "acciones_letra"):
            for size, act in self.acciones_letra.items():
                act.setChecked(size == self.font_size)
        self.status_label.setText(f"Tamaño de letra: {self.font_size} px.")

    def _menu_contextual_tabla(self, pos):
        row = self.tabla.rowAt(pos.y())
        if row < 0:
            return
        self.tabla.selectRow(row)
        menu = QMenu(self)
        act_edit = menu.addAction("✏  Editar este registro")
        act_del  = menu.addAction("🗑  Eliminar este registro")
        accion = menu.exec_(self.tabla.viewport().mapToGlobal(pos))
        if accion == act_edit:
            self.cargar_registro_a_form(row, 0)
        elif accion == act_del:
            self.eliminar_seleccionado()

    # =========================================================
    #  LÓGICA DEL VIDEO
    # =========================================================

    def cargar_video(self):
        path, _ = QFileDialog.getOpenFileName(
            self, "Abrir video", "",
            "Videos (*.mp4 *.avi *.mkv *.mov);;Todos (*.*)"
        )
        if path:
            self._cargar_video_path(path)

    def cargar_video_directo(self, path: str):
        """Carga un video directamente por ruta (usado desde VentanaInicio)."""
        if path and os.path.exists(path):
            self._cargar_video_path(path)

    def _cargar_video_path(self, path: str):
        """Lógica interna de apertura de video."""
        if self.cap:
            self.cap.release()

        self.cap = cv2.VideoCapture(path)
        if not self.cap.isOpened():
            QMessageBox.warning(self, "Error", "No se pudo abrir el video.")
            self.cap = None
            return

        self.video_path    = path
        self.is_playing    = False
        self.is_focused    = False
        self.waiting_for_pixel = False
        self.historial_puntos = []
        self.current_marker = None
        self.current_marker_frame_index = None
        self.btn_play.setText("▶ Play")
        self.btn_focus.setEnabled(False)

        self.fps   = self.cap.get(cv2.CAP_PROP_FPS) or 30
        self.delay = max(1, int(1000 / self.fps))
        total_frames = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT))

        self.slider.blockSignals(True)
        self.slider.setRange(0, max(0, total_frames - 1))
        self.slider.setValue(0)
        self.slider.blockSignals(False)
        self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)

        # Agregar al historial
        add_to_history(path)

        # Intentar cargar TXT asociado
        base, _ = os.path.splitext(path)
        candidato = base + ".txt"
        if os.path.exists(candidato):
            self._load_txt_internal(candidato)
        else:
            self.txt_path  = candidato
            self.registros = []
            self._refrescar_tabla()
            self.input_id.setValue(1)
            self._write_txt(candidato)
            self.status_label.setText(
                f"No había TXT → se creó '{os.path.basename(candidato)}' (vacío)."
            )

        # Ofrecer restaurar formulario temporal
        self._check_and_restore_temp_form()

        self.setWindowTitle(
            f"Anotador PC — {os.path.basename(path)}"
            + (f"  [TXT: {os.path.basename(self.txt_path)}]" if self.txt_path else "")
        )
        self.procesar_y_dibujar_frame()

    def set_tamano_enfoque(self, tam: int):
        self.tamano_enfoque = tam
        if self.is_focused and not self.is_playing:
            self.procesar_y_dibujar_frame()

    def cambiar_tamano_rueda(self, delta: int):
        if not self.is_focused:
            return
        paso = 30
        self.tamano_enfoque += paso if delta > 0 else -paso
        self.tamano_enfoque = max(50, min(self.tamano_enfoque, 1000))
        if not self.is_playing:
            self.procesar_y_dibujar_frame()

    def mover_camara(self, direccion: str):
        if not self.is_focused or not self.cap:
            return
        paso = 20
        if direccion == "Up":    self.real_y -= paso
        elif direccion == "Down":  self.real_y += paso
        elif direccion == "Left":  self.real_x -= paso
        elif direccion == "Right": self.real_x += paso

        self.real_x = max(0, min(self.real_x, self.vid_width  - 1))
        self.real_y = max(0, min(self.real_y, self.vid_height - 1))

        # Solo mueve la ventana de enfoque; NO toca current_marker ni input_bbx.
        self.status_label.setText(
            f"Foco desplazado → centro ({self.real_x},{self.real_y})  |  "
            "Clic derecho para actualizar el punto marcado."
        )
        if not self.is_playing:
            self.procesar_y_dibujar_frame()

    def procesar_y_dibujar_frame(self):
        if not self.cap or not self.cap.isOpened():
            return

        current_frame = int(self.cap.get(cv2.CAP_PROP_POS_FRAMES))
        total_frames  = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT))

        if total_frames > 0 and current_frame >= total_frames - 1:
            self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            current_frame = 0

        # Cuando está pausado, reposicionar antes de leer para NO avanzar el frame
        if not self.is_playing:
            self.cap.set(cv2.CAP_PROP_POS_FRAMES, current_frame)

        ret, frame = self.cap.read()
        if not ret:
            return

        if not self.is_seeking:
            self.slider.blockSignals(True)
            self.slider.setValue(current_frame)
            self.slider.blockSignals(False)

        cur_sec = int(current_frame / self.fps) if self.fps else 0
        tot_sec = int(total_frames  / self.fps) if self.fps else 0
        self.lbl_time.setText(
            f"{cur_sec // 60:02d}:{cur_sec % 60:02d} / "
            f"{tot_sec // 60:02d}:{tot_sec % 60:02d}"
        )

        frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        h, w, _ = frame.shape
        self.vid_height, self.vid_width = h, w

        offset_x = offset_y = 0

        if self.is_focused:
            size = self.tamano_enfoque
            half = size // 2
            self.crop_start_x = max(0, min(self.real_x - half, max(0, w - size)))
            self.crop_start_y = max(0, min(self.real_y - half, max(0, h - size)))
            offset_x = self.crop_start_x
            offset_y = self.crop_start_y
            end_x = min(w, self.crop_start_x + size)
            end_y = min(h, self.crop_start_y + size)
            frame = frame[self.crop_start_y:end_y, self.crop_start_x:end_x]
            h, w = frame.shape[:2]

        if not self.is_playing:
            self._dibujar_marcadores(frame, offset_x, offset_y, w, h)

        canvas_w = self.video_label.width()
        canvas_h = self.video_label.height()
        if canvas_w < 10:
            canvas_w, canvas_h = 800, 600

        ratio  = min(canvas_w / w, canvas_h / h)
        new_w  = max(1, int(w * ratio))
        new_h  = max(1, int(h * ratio))

        self.current_ratio = ratio
        self.x_offset = (canvas_w - new_w) // 2
        self.y_offset = (canvas_h - new_h) // 2

        frame_resized = cv2.resize(frame, (new_w, new_h))
        h2, w2, ch2   = frame_resized.shape
        qimg = QImage(
            frame_resized.data, w2, h2, ch2 * w2, QImage.Format_RGB888
        ).copy()
        self.video_label.setPixmap(QPixmap.fromImage(qimg))

    def _dibujar_marcadores(self, frame, offset_x: int, offset_y: int, w: int, h: int):
        """Dibuja puntos guardados y el punto activo del formulario/registro seleccionado."""
        # Historial de puntos nuevos/corregidos (verde suave). Se conserva la lógica de Claude.
        if self.historial_puntos:
            overlay = frame.copy()
            for px, py in self.historial_puntos:
                lx, ly = px - offset_x, py - offset_y
                if 0 <= lx < w and 0 <= ly < h:
                    cv2.rectangle(overlay, (lx - 10, ly - 10), (lx + 10, ly + 10),
                                  (0, 255, 0), -1)
            cv2.addWeighted(overlay, 0.32, frame, 0.68, 0, frame)

        # Registros guardados (amarillo). Al cargar un TXT o guardar registros, todos se despliegan desde la tabla.
        for reg in self.registros:
            coords = self._parse_bbx(reg.get("bbx", ""))
            if not coords:
                continue
            bx, by = coords
            lx, ly = bx - offset_x, by - offset_y
            if 0 <= lx < w and 0 <= ly < h:
                cv2.circle(frame, (lx, ly), 9, (255, 215, 0), 2)
                cv2.putText(frame, f"ID {reg.get('id','?')}", (lx + 12, ly - 8),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 215, 0), 2)

        # Punto activo del formulario o registro seleccionado (verde intenso).
        if self.current_marker:
            px, py = self.current_marker
            lx, ly = px - offset_x, py - offset_y
            if 0 <= lx < w and 0 <= ly < h:
                overlay = frame.copy()
                cv2.rectangle(overlay, (lx - 13, ly - 13), (lx + 13, ly + 13),
                              (0, 255, 0), -1)
                cv2.addWeighted(overlay, 0.48, frame, 0.52, 0, frame)
                etiqueta = "Edit" if self.editing_index is not None else "Nuevo"
                cv2.putText(frame, etiqueta, (lx + 15, ly + 18),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 0), 2)

    def loop_reproduccion(self):
        if not self.is_playing:
            return
        t0 = time.time()
        self.procesar_y_dibujar_frame()
        gasto = int((time.time() - t0) * 1000)
        self.timer.start(max(1, self.delay - gasto))

    # ─── Helpers de coordenadas ─────────────────────────────

    def _coords_video_desde_pantalla(self, sx: int, sy: int):
        """Convierte coords de pantalla (VideoLabel) a coords del frame."""
        rel_x = sx - self.x_offset
        rel_y = sy - self.y_offset
        max_x = self.video_label.width()  - self.x_offset * 2
        max_y = self.video_label.height() - self.y_offset * 2
        if rel_x < 0 or rel_y < 0 or rel_x > max_x or rel_y > max_y:
            return None
        ratio = self.current_ratio or 1.0
        vx = rel_x / ratio
        vy = rel_y / ratio
        if self.is_focused:
            vx += self.crop_start_x
            vy += self.crop_start_y
        vx = max(0, min(int(vx), self.vid_width  - 1)) if self.vid_width  else int(vx)
        vy = max(0, min(int(vy), self.vid_height - 1)) if self.vid_height else int(vy)
        return vx, vy

    def _parse_bbx(self, text):
        """Devuelve (x, y) desde un texto 'x,y'; None si no es válido."""
        try:
            x, y = [int(float(v.strip())) for v in str(text).split(",")[:2]]
        except (ValueError, TypeError):
            return None
        if self.vid_width and self.vid_height:
            x = max(0, min(x, self.vid_width - 1))
            y = max(0, min(y, self.vid_height - 1))
        return x, y

    def _set_current_marker(self, x: int, y: int, update_form: bool = False):
        """Actualiza el punto vivo que se resalta en verde."""
        self.current_marker = (int(x), int(y))
        if update_form:
            self.input_bbx.setText(f"{int(x)},{int(y)}")

    def _set_current_marker_from_bbx(self):
        coords = self._parse_bbx(self.input_bbx.text().strip())
        if coords:
            self.current_marker = coords
        elif not self.input_bbx.text().strip():
            self.current_marker = None

    def _frame_from_time_text(self, text: str):
        """Convierte hh:mm:ss, mm:ss o segundos a índice de frame."""
        if not text or not self.cap:
            return None
        raw = str(text).strip()
        if not raw:
            return None
        try:
            parts = [int(float(p.strip())) for p in raw.split(":") if p.strip() != ""]
        except ValueError:
            return None
        if not parts:
            return None
        if len(parts) == 1:
            total_sec = parts[0]
        elif len(parts) == 2:
            total_sec = parts[0] * 60 + parts[1]
        else:
            total_sec = parts[-3] * 3600 + parts[-2] * 60 + parts[-1]
        frame_idx = int(total_sec * (self.fps or 30))
        total_frames = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if total_frames > 0:
            frame_idx = max(0, min(frame_idx, total_frames - 1))
        return frame_idx

    def _ir_a_tiempo_registro(self, reg) -> bool:
        """Si el registro tiene tiempo, mueve el video a ese momento."""
        frame_idx = self._frame_from_time_text(reg.get("tiempo etiquetado (hh:mm:ss)", ""))
        if frame_idx is None or not self.cap:
            return False
        self.cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
        self.slider.blockSignals(True)
        self.slider.setValue(frame_idx)
        self.slider.blockSignals(False)
        return True

    # ─── Manejadores de clics ───────────────────────────────

    def al_establecer_nuevo_foco(self, sx: int, sy: int):
        """Clic izquierdo SIN foco: establece nuevo punto y arranca el enfoque."""
        if not self.cap:
            return
        coords = self._coords_video_desde_pantalla(sx, sy)
        if coords is None:
            return
        self.real_x, self.real_y = coords
        self.historial_puntos.append((self.real_x, self.real_y))
        self._set_current_marker(self.real_x, self.real_y)
        self.current_marker_frame_index = self._frame_actual()

        coord_str = f"{self.real_x},{self.real_y}"
        QApplication.clipboard().setText(coord_str)
        if self.editing_index is None:
            self.input_bbx.setText(coord_str)

        self.is_focused = True
        self.btn_focus.setEnabled(True)
        self.waiting_for_pixel = False   # Pixel seleccionado → salir del modo espera
        self.status_label.setText(
            f"Enfocado en ({self.real_x},{self.real_y}) | Copiado al portapapeles."
        )
        if not self.is_playing:
            self.toggle_play()
        else:
            self.procesar_y_dibujar_frame()

    def al_mover_foco_por_click(self, sx: int, sy: int):
        """Clic izquierdo CON foco (o arrastre): mueve el centro del foco SIN tocar el marcador."""
        if not self.cap or not self.is_focused:
            return
        coords = self._coords_video_desde_pantalla(sx, sy)
        if coords is None:
            return
        self.real_x, self.real_y = coords
        # Solo desplaza la ventana de enfoque; current_marker e input_bbx permanecen intactos.
        if not self.is_playing:
            self.procesar_y_dibujar_frame()

    def al_actualizar_punto_pintura(self, sx: int, sy: int):
        """Clic derecho CON foco: desplaza la mancha/punto al nuevo lugar."""
        if not self.cap or not self.is_focused:
            return
        coords = self._coords_video_desde_pantalla(sx, sy)
        if coords is None:
            return
        new_x, new_y = coords

        # Mover el último punto del historial a la nueva posición
        if self.historial_puntos:
            self.historial_puntos[-1] = (new_x, new_y)
        else:
            self.historial_puntos.append((new_x, new_y))

        self.real_x, self.real_y = new_x, new_y
        coord_str = f"{self.real_x},{self.real_y}"
        self._set_current_marker(self.real_x, self.real_y, update_form=True)
        self.current_marker_frame_index = self._frame_actual()
        QApplication.clipboard().setText(coord_str)
        self.status_label.setText(
            f"Punto actualizado → ({self.real_x},{self.real_y}) | Copiado."
        )
        if not self.is_playing:
            self.procesar_y_dibujar_frame()

    def quitar_enfoque(self):
        self.is_focused = False
        self.waiting_for_pixel = False
        self.btn_focus.setEnabled(False)
        self.status_label.setText("Enfoque retirado.")
        if self.is_playing:
            self.is_playing = False
            self.btn_play.setText("▶ Play")
            self.timer.stop()
        if self.cap:
            self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            self.slider.blockSignals(True)
            self.slider.setValue(0)
            self.slider.blockSignals(False)
            self.procesar_y_dibujar_frame()

    def toggle_play(self):
        if not self.cap:
            return
        self.is_playing = not self.is_playing
        if self.is_playing:
            self.btn_play.setText("⏸ Pause")
            self.timer.start(self.delay)
        else:
            self.btn_play.setText("▶ Play")
            self.timer.stop()
            self.procesar_y_dibujar_frame()

    def slider_press(self):
        self.is_seeking  = True
        self.was_playing = self.is_playing
        self.is_playing  = False
        self.timer.stop()
        self.procesar_y_dibujar_frame()

    def slider_release(self):
        self.is_seeking = False
        if self.was_playing:
            self.is_playing = True
            self.btn_play.setText("⏸ Pause")
            self.timer.start(self.delay)
        else:
            self.procesar_y_dibujar_frame()

    def al_mover_slider(self, val: int):
        if self.cap and self.is_seeking:
            self.cap.set(cv2.CAP_PROP_POS_FRAMES, int(val))
            self.procesar_y_dibujar_frame()

    # =========================================================
    #  LÓGICA DEL ANOTADOR
    # =========================================================

    def tomar_tiempo_actual(self):
        if not self.cap:
            QMessageBox.information(self, "Sin video", "Cargue un video primero.")
            return
        current_frame = int(self.cap.get(cv2.CAP_PROP_POS_FRAMES))
        total_sec = int(current_frame / self.fps) if self.fps else 0
        h, m, s = total_sec // 3600, (total_sec % 3600) // 60, total_sec % 60
        self.input_tiempo.setText(f"{h:02d}:{m:02d}:{s:02d}")

    def _siguiente_id_disponible(self) -> int:
        ids = []
        for r in self.registros:
            try:
                ids.append(int(r.get("id")))
            except (TypeError, ValueError):
                continue
        return (max(ids) + 1) if ids else 1

    def _reindexar_ids(self):
        for i, reg in enumerate(self.registros):
            reg["id"] = i + 1

    def guardar_registro(self):
        bbx = self.input_bbx.text().strip()
        if not bbx:
            QMessageBox.warning(self, "Falta dato",
                                "Debe ingresar bbx (haga clic en el video).")
            return
        registro = {
            "bbx":                              bbx,
            "id":                               self.input_id.value(),
            "descripcion":                      self.input_desc.toPlainText().strip().replace(";", ","),
            "atributos fisicos":                self.input_atributos.toPlainText().strip().replace(";", ","),
            "Estado psicologico/actitud":       self.input_estado.toPlainText().strip().replace(";", ","),
            "Accion atomica":                   self.input_accion.toPlainText().strip().replace(";", ","),
            "Inferencia contextual":            self.input_inferencia.toPlainText().strip().replace(";", ","),
            "tiempo etiquetado (hh:mm:ss)":     self.input_tiempo.text().strip(),
        }
        if self.editing_index is not None:
            self.registros[self.editing_index] = registro
            self.status_label.setText(f"Registro actualizado (fila {self.editing_index + 1}).")
        else:
            self.registros.append(registro)
            self.status_label.setText(f"Registro agregado (total {len(self.registros)}).")

        self._refrescar_tabla()
        # Borrar formulario temporal (ya está en el TXT principal)
        self._delete_temp_form()
        self._autosave()
        # Misma acción que "Seleccionar nuevo pixel": frame 0 + esperar clic
        self.seleccionar_nuevo_pixel()

    def limpiar_formulario(self):
        # Desconectar temporalmente para no marcar sucio al limpiar
        self._form_debounce.stop()
        self.input_bbx.clear()
        self.input_id.setValue(self._siguiente_id_disponible())
        self.input_desc.clear()
        self.input_atributos.clear()
        self.input_estado.clear()
        self.input_accion.clear()
        self.input_inferencia.clear()
        self.input_tiempo.clear()
        self.editing_index = None
        self.current_marker = None
        self.current_marker_frame_index = None
        self.btn_guardar_registro.setText("✔ Guardar registro")
        self.btn_cancelar_edicion.setVisible(False)
        self.tabla.clearSelection()
        self.form_dirty = False
        if self.cap and not self.is_playing:
            self.procesar_y_dibujar_frame()

    def seleccionar_nuevo_pixel(self):
        """
        Para el video en el frame 0 y activa el modo de espera de clic.
        El video solo se reproducirá cuando el usuario haga clic izquierdo
        para definir el píxel del nuevo sujeto.
        Llamado desde: botón 'Seleccionar nuevo pixel' y al terminar 'Guardar registro'.
        """
        # ── Limpiar formulario ──
        self._form_debounce.stop()
        self.input_bbx.clear()
        self.input_id.setValue(self._siguiente_id_disponible())
        self.input_desc.clear()
        self.input_atributos.clear()
        self.input_estado.clear()
        self.input_accion.clear()
        self.input_inferencia.clear()
        self.input_tiempo.clear()
        self.editing_index    = None
        self.current_marker   = None
        self.current_marker_frame_index = None
        self.btn_guardar_registro.setText("✔ Guardar registro")
        self.btn_cancelar_edicion.setVisible(False)
        self.tabla.clearSelection()
        self.form_dirty = False

        if not self.cap:
            self.status_label.setText("📍 Carga un video y haz clic para seleccionar el píxel.")
            return

        # ── Detener reproducción y volver al frame 0 ──
        self.is_playing = False
        self.timer.stop()
        self.btn_play.setText("▶ Play")
        self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
        self.slider.blockSignals(True)
        self.slider.setValue(0)
        self.slider.blockSignals(False)

        # ── Quitar foco y activar modo espera de clic ──
        self.is_focused        = False
        self.waiting_for_pixel = True
        self.btn_focus.setEnabled(False)

        self.status_label.setText(
            "📍 Haz clic izquierdo sobre el video para seleccionar el píxel del sujeto."
        )
        self.procesar_y_dibujar_frame()

    def cancelar_edicion(self):
        """Cancela la edición del registro seleccionado sin guardar ningún cambio."""
        self.status_label.setText("✖ Edición cancelada — sin cambios guardados.")
        self.limpiar_formulario()

    def cargar_registro_a_form(self, row: int, _col):
        if row < 0 or row >= len(self.registros):
            return
        reg = self.registros[row]
        self._form_debounce.stop()
        self.input_bbx.setText(str(reg.get("bbx", "")))
        try:
            self.input_id.setValue(int(reg.get("id", 1)))
        except (TypeError, ValueError):
            self.input_id.setValue(1)
        self.input_desc.setPlainText(str(reg.get("descripcion", "")))
        self.input_atributos.setPlainText(str(reg.get("atributos fisicos", "")))
        self.input_estado.setPlainText(str(reg.get("Estado psicologico/actitud", "")))
        self.input_accion.setPlainText(str(reg.get("Accion atomica", "")))
        self.input_inferencia.setPlainText(str(reg.get("Inferencia contextual", "")))
        self.input_tiempo.setText(str(reg.get("tiempo etiquetado (hh:mm:ss)", "")))
        self.editing_index = row
        self.btn_guardar_registro.setText(f"✔ Actualizar registro #{row + 1}")
        self.btn_cancelar_edicion.setVisible(True)

        # Parte fusionada: al dar clic en un registro, vuelve a enfocar el video
        # en el bbx de esa fila y resalta ese punto como marcador activo.
        self._set_current_marker_from_bbx()
        salto_tiempo = False
        if self.current_marker:
            self.real_x, self.real_y = self.current_marker
            self.is_focused = True
            self.btn_focus.setEnabled(True)
            salto_tiempo = self._ir_a_tiempo_registro(reg)
            frame_idx = self._frame_from_time_text(reg.get("tiempo etiquetado (hh:mm:ss)", ""))
            self.current_marker_frame_index = frame_idx if frame_idx is not None else self._frame_actual()

        # Pausar para que se vean los puntos/etiquetas al seleccionar la fila.
        if self.is_playing:
            self.is_playing = False
            self.timer.stop()
            self.btn_play.setText("▶ Play")

        self.form_dirty = False
        detalle_tiempo = " y tiempo etiquetado" if salto_tiempo else ""
        self.status_label.setText(
            f"Editando registro #{row + 1}. Enfoque restaurado en su bbx{detalle_tiempo}. "
            "Clic derecho sobre el video para corregir ese punto."
        )
        if self.cap:
            self.procesar_y_dibujar_frame()

    def eliminar_seleccionado(self):
        row = self.tabla.currentRow()
        if row < 0:
            QMessageBox.information(self, "Selección", "Seleccione una fila para eliminar.")
            return
        reply = QMessageBox.question(
            self, "Eliminar registro", f"¿Eliminar registro #{row + 1}?",
            QMessageBox.Yes | QMessageBox.No
        )
        if reply != QMessageBox.Yes:
            return

        reg = self.registros[row]

        # ── Quitar mancha verde (historial) asociada al registro ──
        try:
            bx, by = [int(v) for v in str(reg.get("bbx", "")).split(",")[:2]]
            for i, (px, py) in enumerate(self.historial_puntos):
                if abs(px - bx) <= 5 and abs(py - by) <= 5:
                    del self.historial_puntos[i]
                    break
        except (ValueError, AttributeError, IndexError):
            pass

        del self.registros[row]
        if self.reindexar_al_borrar:
            self._reindexar_ids()
            msg_ids = f"IDs reajustados (1..{len(self.registros)})."
        else:
            msg_ids = "IDs originales conservados."

        self._refrescar_tabla()
        self.limpiar_formulario()
        self._autosave()
        self.status_label.setText(
            f"Registro #{row + 1} eliminado. {msg_ids} 💾 Guardado automático."
        )
        if not self.is_playing:
            self.procesar_y_dibujar_frame()

    def abrir_importar_registros(self):
        """
        Abre el diálogo de importación de registros desde otro video etiquetado.
        Al terminar, la ventana flotante se cierra y se vuelve al anotador principal.
        """
        dlg = ImportarRegistrosDialog(self, parent=self)
        dlg.exec_()
        # Si el usuario aceptó, los cambios ya quedaron aplicados dentro del diálogo.
        # Si canceló, no hay ningún efecto. En ambos casos simplemente regresamos.
        if self.cap and not self.is_playing:
            self.procesar_y_dibujar_frame()

    def abrir_revision_ia(self):
        if not self.video_path or not self.cap:
            QMessageBox.information(self, "Sin video", "Cargue un video antes de usar IA.")
            return

        # Si no hay API key NO se bloquea: se permite revisar el tracking de YOLO y
        # solo se omite el paso de IA (pegue su key en OPENAI_API_KEY_INYECTADA).
        hay_key = bool(obtener_api_key())
        if not hay_key:
            QMessageBox.information(
                self, "Sin API key de OpenAI",
                "No se encontro la API key de OpenAI.\n\n"
                "Puede revisar el tracking de YOLO, pero la IA no completara los campos.\n"
                "Para activar la IA, pegue su key en OPENAI_API_KEY_INYECTADA dentro del "
                "codigo (o defina la variable de entorno OPENAI_API_KEY) y reinicie."
            )

        puntos = self._puntos_para_revision_ia()
        if not puntos:
            QMessageBox.information(
                self, "Sin puntos",
                "Seleccione un pixel en el formulario o una o varias filas de la tabla."
            )
            return

        # Los ejemplos de estilo solo los usa la IA; si no hay key, se omite la pregunta.
        ejemplo_paths = self._seleccionar_archivos_ejemplo_ia() if hay_key else []

        progress = TrackingProgressDialog(self.video_path, puntos, parent=self)
        if progress.exec_() != QDialog.Accepted or not progress.tracking_data:
            self.status_label.setText("Revision IA cancelada antes de enviar a OpenAI.")
            return

        # Registrar el tiempo de SALIDA (cuando el sujeto sale del cuadro o deja de
        # detectarse) como "tiempo etiquetado" de cada punto.
        self._inyectar_tiempo_salida(puntos, progress.tracking_data)

        preview = TrackingPreviewDialog(self, puntos, progress.tracking_data, parent=self)
        if preview.exec_() != QDialog.Accepted:
            self.status_label.setText("Revision de tracking cancelada.")
            return

        # Sin API key: el tracking ya se reviso; se omite el paso de IA.
        if not hay_key:
            self.status_label.setText(
                "Tracking de YOLO revisado. Paso de IA omitido por falta de API key."
            )
            QMessageBox.information(
                self, "Tracking revisado",
                "Tracking de YOLO terminado y revisado.\n\n"
                "El paso de IA se omitio porque no hay API key. Para completar los campos "
                "con IA, pegue su key en OPENAI_API_KEY_INYECTADA y vuelva a ejecutar."
            )
            if self.cap and not self.is_playing:
                self.procesar_y_dibujar_frame()
            return

        dlg = IARevisionDialog(self, puntos, ejemplo_paths, progress.tracking_data, parent=self)
        dlg.exec_()
        if self.cap and not self.is_playing:
            self.procesar_y_dibujar_frame()

    def _seleccionar_archivos_ejemplo_ia(self) -> list:
        """
        Pregunta siempre que se va a usar IA si se desean usar ejemplos de estilo.

        Opciones cuando ya existen ejemplos guardados:
          - Usar ejemplos guardados.
          - Seleccionar otros ejemplos y guardarlos.
          - Continuar sin ejemplos.

        Opciones cuando no existen ejemplos guardados:
          - Seleccionar ejemplos y guardarlos.
          - Continuar sin ejemplos.
        """
        paths_guardados = load_ai_example_paths()

        if paths_guardados:
            msg = QMessageBox(self)
            msg.setWindowTitle("Ejemplos para IA")
            msg.setIcon(QMessageBox.Question)
            msg.setText(
                f"Hay {len(paths_guardados)} archivo(s) de ejemplo IA guardado(s).\n\n"
                "¿Que desea hacer antes de enviar los registros a OpenAI?"
            )
            msg.setInformativeText(
                "Estos archivos sirven como referencia de estilo. "
                "No entrenan permanentemente el modelo; solo se agregan al prompt de esta peticion."
            )

            btn_usar = msg.addButton("Usar guardados", QMessageBox.AcceptRole)
            btn_otros = msg.addButton("Seleccionar otros", QMessageBox.ActionRole)
            btn_sin = msg.addButton("Continuar sin ejemplos", QMessageBox.RejectRole)
            msg.setDefaultButton(btn_usar)
            msg.exec_()

            clicked = msg.clickedButton()
            if clicked == btn_usar:
                self.status_label.setText(
                    f"Usando {len(paths_guardados)} archivo(s) de ejemplo IA guardado(s)."
                )
                return paths_guardados

            if clicked == btn_sin:
                self.status_label.setText("IA sin archivos de ejemplo de estilo.")
                return []

            # Si eligio seleccionar otros, continua al QFileDialog.
        else:
            msg = QMessageBox(self)
            msg.setWindowTitle("Ejemplos para IA")
            msg.setIcon(QMessageBox.Question)
            msg.setText(
                "No hay archivos de ejemplo IA guardados.\n\n"
                "¿Desea seleccionar archivos de ejemplo antes de enviar los registros a OpenAI?"
            )
            msg.setInformativeText(
                "Estos archivos se guardaran localmente para que pueda reutilizarlos despues."
            )

            btn_sel = msg.addButton("Seleccionar ejemplos", QMessageBox.AcceptRole)
            btn_sin = msg.addButton("Continuar sin ejemplos", QMessageBox.RejectRole)
            msg.setDefaultButton(btn_sel)
            msg.exec_()

            if msg.clickedButton() == btn_sin:
                self.status_label.setText("IA sin archivos de ejemplo de estilo.")
                return []

        paths, _ = QFileDialog.getOpenFileNames(
            self,
            "Seleccionar ejemplos para IA",
            "",
            "Textos (*.txt *.csv *.md *.json);;Todos (*.*)",
        )

        if paths:
            save_ai_example_paths(paths)
            self.status_label.setText(
                f"Guardados {len(paths)} archivo(s) de ejemplo IA para futuras ejecuciones."
            )
            return paths

        self.status_label.setText("No se seleccionaron archivos de ejemplo IA.")
        return []

    def _puntos_para_revision_ia(self) -> list:
        puntos = []
        rows = []
        selection = self.tabla.selectionModel()
        if selection:
            rows = sorted({idx.row() for idx in selection.selectedRows()})

        if rows:
            for row in rows:
                if 0 <= row < len(self.registros):
                    punto = self._punto_ia_desde_registro(self.registros[row], row)
                    if punto:
                        puntos.append(punto)
        else:
            punto = self._punto_ia_desde_formulario()
            if punto:
                puntos.append(punto)

        if len(puntos) > AI_MAX_ITEMS:
            QMessageBox.information(
                self,
                "Lote IA limitado",
                f"Se analizaran los primeros {AI_MAX_ITEMS} puntos para cuidar costo y tiempo."
            )
            puntos = puntos[:AI_MAX_ITEMS]

        for i, punto in enumerate(puntos):
            punto["queue_index"] = i
        return puntos

    def _punto_ia_desde_registro(self, reg: dict, source_index: int | None = None):
        bbx = str(reg.get("bbx", "")).strip()
        if not self._parse_bbx(bbx):
            return None
        try:
            id_val = int(reg.get("id", self._siguiente_id_disponible()))
        except (TypeError, ValueError):
            id_val = self._siguiente_id_disponible()
        tiempo = str(reg.get("tiempo etiquetado (hh:mm:ss)", "")).strip()
        frame_idx = self._frame_from_time_text(tiempo) if tiempo else None
        if frame_idx is None:
            frame_idx = self._frame_actual()
            tiempo = self._tiempo_desde_frame(frame_idx)
        return {
            "bbx": bbx,
            "id": id_val,
            "tiempo": tiempo,
            "frame_index": frame_idx,
            "source_index": source_index,
        }

    def _punto_ia_desde_formulario(self):
        bbx = self.input_bbx.text().strip()
        if not self._parse_bbx(bbx):
            return None
        tiempo = self.input_tiempo.text().strip()
        frame_idx = self._frame_from_time_text(tiempo) if tiempo else None
        if frame_idx is None:
            frame_idx = (
                self.current_marker_frame_index
                if self.current_marker_frame_index is not None
                else self._frame_actual()
            )
            tiempo = self._tiempo_desde_frame(frame_idx)
            if not self.input_tiempo.text().strip():
                self.input_tiempo.setText(tiempo)
        return {
            "bbx": bbx,
            "id": self.input_id.value(),
            "tiempo": tiempo,
            "frame_index": frame_idx,
            "source_index": self.editing_index,
        }

    def _frame_actual(self) -> int:
        if not self.cap:
            return 0
        frame_idx = int(self.cap.get(cv2.CAP_PROP_POS_FRAMES))
        total_frames = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if total_frames > 0:
            frame_idx = max(0, min(frame_idx, total_frames - 1))
        return frame_idx

    def _tiempo_desde_frame(self, frame_idx: int) -> str:
        total_sec = int(frame_idx / (self.fps or 30))
        h, m, s = total_sec // 3600, (total_sec % 3600) // 60, total_sec % 60
        return f"{h:02d}:{m:02d}:{s:02d}"

    def _inyectar_tiempo_salida(self, puntos: list, tracking_data: dict):
        """Fija el 'tiempo' de cada punto = momento en que el sujeto sale del cuadro
        o deja de detectarse (last_seen del tracking). Es el tiempo que duro en el
        video y se usara como 'tiempo etiquetado' del registro."""
        for punto in puntos:
            q = punto.get("queue_index")
            trace = tracking_data.get(q)
            if trace is None:
                try:
                    trace = tracking_data.get(int(q))
                except (TypeError, ValueError):
                    trace = None
            if not trace:
                continue
            # Piso (redondeo hacia abajo): 1.97 s -> 00:00:01
            seg = max(0, int(float(trace.get("last_seen_sec") or 0.0)))
            punto["tiempo"] = f"{seg // 3600:02d}:{(seg % 3600) // 60:02d}:{seg % 60:02d}"

    def _refrescar_tabla(self):
        self.tabla.setRowCount(len(self.registros))
        for i, reg in enumerate(self.registros):
            for j, col in enumerate(COLUMNAS_TXT):
                val  = str(reg.get(col, ""))
                item = QTableWidgetItem(val)
                item.setToolTip(val)
                self.tabla.setItem(i, j, item)
        anchos = {0: 80, 1: 50}
        for j, ancho in anchos.items():
            self.tabla.setColumnWidth(j, ancho)
        for j in range(2, len(COLUMNAS_TXT) - 1):
            self.tabla.setColumnWidth(j, 180)
        mono = QFont("Consolas", max(9, getattr(self, "font_size", 16) - 2))
        for i in range(self.tabla.rowCount()):
            it = self.tabla.item(i, 0)
            if it:
                it.setFont(mono)

    # =========================================================
    #  IO DE TXT
    # =========================================================

    def cargar_txt(self):
        path, _ = QFileDialog.getOpenFileName(
            self, "Abrir TXT de etiquetado", "",
            "Texto (*.txt);;Todos (*.*)"
        )
        if path:
            self._load_txt_internal(path)

    def _load_txt_internal(self, path: str):
        try:
            with open(path, "r", encoding="utf-8") as f:
                lineas = [l.rstrip("\n") for l in f.readlines()]
        except (OSError, UnicodeDecodeError) as e:
            QMessageBox.warning(self, "Error", f"No se pudo leer:\n{e}")
            return
        registros = []
        if lineas:
            es_header = lineas[0].lower().lstrip().startswith("bbx")
            data_lines = lineas[1:] if es_header else lineas
            for ln in data_lines:
                if not ln.strip():
                    continue
                partes = [p.strip() for p in ln.split(";")]
                if len(partes) < 2:
                    continue
                while len(partes) < len(COLUMNAS_TXT):
                    partes.append("")
                reg = {col: partes[i] for i, col in enumerate(COLUMNAS_TXT)}
                try:
                    reg["id"] = int(reg["id"])
                except (TypeError, ValueError):
                    pass
                registros.append(reg)
        self.registros = registros
        self.txt_path  = path
        self.current_marker = None
        self._refrescar_tabla()
        self.input_id.setValue(self._siguiente_id_disponible())
        self.status_label.setText(
            f"TXT cargado: {os.path.basename(path)} ({len(registros)} registros)."
        )
        if self.cap and not self.is_playing:
            self.procesar_y_dibujar_frame()

    def guardar_txt(self):
        """Guardado manual — siempre muestra diálogo de ubicación."""
        default = self.txt_path or (
            os.path.splitext(self.video_path)[0] + ".txt"
            if self.video_path else ""
        )
        path, _ = QFileDialog.getSaveFileName(
            self, "Guardar TXT de etiquetado", default,
            "Texto (*.txt);;Todos (*.*)"
        )
        if not path:
            return
        self.txt_path = path
        self._write_txt(path, notify=True)
        # Eliminar formulario temporal (ya guardamos manualmente)
        self._delete_temp_form()

    def _autosave(self):
        """Guardado automático silencioso al TXT principal."""
        if not self.txt_path:
            return
        self._write_txt(self.txt_path)
        self.status_label.setText(
            f"💾 Guardado automático: {len(self.registros)} registro(s) en "
            f"'{os.path.basename(self.txt_path)}'."
        )

    def _autosave_periodico(self):
        """Disparado cada 60 s: guarda registros y/o formulario temporal."""
        if self.registros and self.txt_path:
            self._write_txt(self.txt_path)
        if self.form_dirty and self._form_tiene_datos() and self.video_path:
            self._save_temp_form()
            self.form_dirty = False

    def _write_txt(self, path: str, notify: bool = False):
        try:
            with open(path, "w", encoding="utf-8") as f:
                f.write("; ".join(COLUMNAS_TXT) + "\n")
                for reg in self.registros:
                    f.write(";".join(str(reg.get(col, "")) for col in COLUMNAS_TXT) + "\n")
            self.status_label.setText(
                f"✔ Guardado en {os.path.basename(path)} ({len(self.registros)} registros)."
            )
            if notify:
                QMessageBox.information(
                    self, "Guardado",
                    f"Cambios guardados en:\n{path}\n\n{len(self.registros)} registro(s)."
                )
        except OSError as e:
            QMessageBox.warning(self, "Error al guardar", str(e))

    # =========================================================
    #  FORMULARIO TEMPORAL (AUTOGUARDADO ANTE CIERRE ACCIDENTAL)
    # =========================================================

    def _get_temp_form_path(self) -> str | None:
        if not self.video_path:
            return None
        os.makedirs(TEMP_DIR, exist_ok=True)
        h = hashlib.md5(self.video_path.encode("utf-8")).hexdigest()[:8]
        base = os.path.splitext(os.path.basename(self.video_path))[0]
        return os.path.join(TEMP_DIR, f"_form_{base}_{h}.json")

    def _form_tiene_datos(self) -> bool:
        return bool(
            self.input_bbx.text().strip()          or
            self.input_desc.toPlainText().strip()   or
            self.input_atributos.toPlainText().strip() or
            self.input_estado.toPlainText().strip() or
            self.input_accion.toPlainText().strip() or
            self.input_inferencia.toPlainText().strip() or
            self.input_tiempo.text().strip()
        )

    def _save_temp_form(self):
        path = self._get_temp_form_path()
        if not path:
            return
        data = {
            "video_path": self.video_path or "",
            "saved_at":   datetime.datetime.now().isoformat(),
            "form": {
                "bbx":                      self.input_bbx.text().strip(),
                "id":                       self.input_id.value(),
                "descripcion":              self.input_desc.toPlainText().strip(),
                "atributos_fisicos":        self.input_atributos.toPlainText().strip(),
                "estado_psicologico":       self.input_estado.toPlainText().strip(),
                "accion_atomica":           self.input_accion.toPlainText().strip(),
                "inferencia_contextual":    self.input_inferencia.toPlainText().strip(),
                "tiempo_etiquetado":        self.input_tiempo.text().strip(),
            }
        }
        try:
            with open(path, "w", encoding="utf-8") as f:
                json.dump(data, f, ensure_ascii=False, indent=2)
        except OSError:
            pass

    def _delete_temp_form(self):
        path = self._get_temp_form_path()
        if path and os.path.exists(path):
            try:
                os.remove(path)
            except OSError:
                pass

    def _check_and_restore_temp_form(self):
        path = self._get_temp_form_path()
        if not path or not os.path.exists(path):
            return
        try:
            with open(path, "r", encoding="utf-8") as f:
                data = json.load(f)
            saved_at = data.get("saved_at", "desconocido")
        except (OSError, json.JSONDecodeError):
            return

        reply = QMessageBox.question(
            self, "Datos sin guardar en el formulario",
            f"Se encontró un formulario sin confirmar para este video.\n"
            f"Guardado el: {saved_at}\n\n"
            "¿Desea restaurar esos datos?",
            QMessageBox.Yes | QMessageBox.No
        )
        if reply != QMessageBox.Yes:
            return

        form = data.get("form", {})
        self._form_debounce.stop()  # evitar re-guardar inmediatamente
        self.input_bbx.setText(form.get("bbx", ""))
        try:
            self.input_id.setValue(int(form.get("id", 1)))
        except (TypeError, ValueError):
            pass
        self.input_desc.setPlainText(form.get("descripcion", ""))
        self.input_atributos.setPlainText(form.get("atributos_fisicos", ""))
        self.input_estado.setPlainText(form.get("estado_psicologico", ""))
        self.input_accion.setPlainText(form.get("accion_atomica", ""))
        self.input_inferencia.setPlainText(form.get("inferencia_contextual", ""))
        self.input_tiempo.setText(form.get("tiempo_etiquetado", ""))
        self.form_dirty = False
        self._set_current_marker_from_bbx()
        if self.current_marker:
            self.real_x, self.real_y = self.current_marker
            self.is_focused = True
            self.btn_focus.setEnabled(True)
            frame_idx = self._frame_from_time_text(form.get("tiempo_etiquetado", ""))
            self.current_marker_frame_index = frame_idx if frame_idx is not None else self._frame_actual()

        self._delete_temp_form()
        self.status_label.setText("✔ Formulario temporal restaurado.")

    # =========================================================
    #  CIERRE
    # =========================================================

    def closeEvent(self, event):
        # Guardar registros al TXT principal
        if self.registros and self.txt_path:
            self._write_txt(self.txt_path)

        # Si hay datos en el formulario sin confirmar → guardar en temp
        if self._form_tiene_datos() and self.video_path:
            self._save_temp_form()

        if self.cap:
            self.cap.release()
        event.accept()


# ─────────────────────────────────────────────────────────────────────────────
# PUNTO DE ENTRADA
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    app = QApplication(sys.argv)
    app.setStyle("Fusion")
    app.setStyleSheet(build_dark_style())

    # 1. Mostrar ventana de inicio
    inicio = VentanaInicio()
    inicio.exec_()          # bloqueante — el usuario elige o cierra

    # 2. Abrir el anotador (incluso si no eligió nada, para acceder al menú)
    win = VideoAnnotator()
    win.show()
    if inicio.selected_path:
        win.cargar_video_directo(inicio.selected_path)

    # Permitir Ctrl+C desde consola
    def _terminar(*_):
        print("\nCtrl+C recibido — cerrando...")
        win.close()
        app.quit()

    signal.signal(signal.SIGINT, _terminar)
    sigint_timer = QTimer()
    sigint_timer.timeout.connect(lambda: None)
    sigint_timer.start(200)

    sys.exit(app.exec_())
