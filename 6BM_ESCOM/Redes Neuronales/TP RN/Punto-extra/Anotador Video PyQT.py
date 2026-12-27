"""
Anotador de Video con Enfoque Dinamico (PyQt5)
----------------------------------------------
Migracion de "Ubicacion Pixel Video.py" (Tkinter) a PyQt5,
con un formulario lateral para anadir/editar registros de etiquetado
y una tabla con todos los registros previos.

Formato del TXT (separador ';'):
    bbx; id; descripcion; atributos fisicos; Estado psicologico/actitud;
    Accion atomica; Inferencia contextual; tiempo etiquetado (hh:mm:ss)

Dependencias:
    pip install PyQt5 opencv-python pillow

Uso:
    python "Anotador Video PyQT.py"
    1) Menu Archivo -> Abrir Video (si existe un .txt con el mismo nombre
       junto al video se carga automaticamente).
    2) Clic sobre el sujeto en el video: se enfoca, se copia "x,y" al
       portapapeles y se rellena el campo bbx del formulario.
    3) Llene los demas campos. Use "Tomar tiempo actual del video" para
       capturar el momento en que el sujeto sale (hh:mm:ss).
    4) Guardar registro -> aparece en la tabla.
    5) Clic en una fila para editarla; Eliminar seleccionado para borrarla.
    6) Menu Archivo -> Guardar TXT (Ctrl+S) para escribir el archivo.
"""

import sys
import os
import time
import signal

import cv2
from PyQt5.QtCore import Qt, QTimer
from PyQt5.QtGui import QImage, QPixmap, QKeySequence, QFont
from PyQt5.QtWidgets import (
    QApplication, QMainWindow, QWidget, QLabel, QPushButton, QSlider,
    QVBoxLayout, QHBoxLayout, QFormLayout, QFileDialog, QAction,
    QSplitter, QLineEdit, QTextEdit, QSpinBox, QTableWidget, QTableWidgetItem,
    QHeaderView, QGroupBox, QMessageBox, QShortcut, QAbstractItemView, QMenu,
)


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


# ---------------------------------------------------------------------------
#  Tema nocturno (hoja de estilos Qt) — el tamano de letra es parametrizable
# ---------------------------------------------------------------------------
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
QPushButton:hover {
    background-color: #424657;
}
QPushButton:pressed {
    background-color: #2c2f3a;
}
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
QMenuBar {
    background-color: #16171d;
    color: #e6e6e6;
}
QMenuBar::item:selected {
    background-color: #353845;
}
QMenu {
    background-color: #23252e;
    border: 1px solid #3a3d4a;
}
QMenu::item:selected {
    background-color: #3a5a9a;
}
QSlider::groove:horizontal {
    height: 6px;
    background: #3a3d4a;
    border-radius: 3px;
}
QSlider::handle:horizontal {
    background: #8ab4f8;
    width: 14px;
    margin: -5px 0;
    border-radius: 7px;
}
QScrollBar:vertical, QScrollBar:horizontal {
    background: #23252e;
    border: none;
}
QScrollBar::handle {
    background: #454a5c;
    border-radius: 5px;
}
QScrollBar::handle:hover {
    background: #555a6c;
}
QScrollBar::add-line, QScrollBar::sub-line {
    background: none;
    border: none;
}
QToolTip {
    background-color: #2a2c36;
    color: #f0f0f0;
    border: 1px solid #5a8de8;
}
"""


def build_dark_style(fs=16):
    """Genera la hoja de estilos nocturna con el tamano de letra dado (px)."""
    return _DARK_TEMPLATE.replace("__FS__", str(int(fs)))


class VideoLabel(QLabel):
    """QLabel que delega clic y rueda al MainWindow para enfocar pixeles."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setStyleSheet("background-color: black;")
        self.setAlignment(Qt.AlignCenter)
        self.setMinimumSize(480, 360)
        self.setFocusPolicy(Qt.StrongFocus)
        self.setMouseTracking(True)
        self.parent_app = None  # asignado por el MainWindow

    def mousePressEvent(self, event):
        if event.button() == Qt.LeftButton and self.parent_app:
            self.parent_app.al_hacer_click(event.x(), event.y())
        super().mousePressEvent(event)

    def wheelEvent(self, event):
        if self.parent_app:
            self.parent_app.cambiar_tamano_rueda(event.angleDelta().y())
        super().wheelEvent(event)

    def resizeEvent(self, event):
        super().resizeEvent(event)
        if self.parent_app and not self.parent_app.is_playing and self.parent_app.cap:
            self.parent_app.procesar_y_dibujar_frame()


class VideoAnnotator(QMainWindow):

    def __init__(self):
        super().__init__()
        self.setWindowTitle("Anotador de Video con Enfoque Dinamico (PyQt5)")
        self.resize(1550, 880)

        # --- Estado del video ---
        self.cap = None
        self.is_playing = False
        self.is_focused = False
        self.is_seeking = False
        self.was_playing = False
        self.real_x = 0
        self.real_y = 0
        self.vid_width = 0
        self.vid_height = 0
        self.current_ratio = 1.0
        self.x_offset = 0
        self.y_offset = 0
        self.fps = 30
        self.delay = 33
        self.crop_start_x = 0
        self.crop_start_y = 0
        self.historial_puntos = []
        self.tamano_enfoque = 300

        # --- Estado del anotador ---
        self.video_path = None
        self.txt_path = None
        self.registros = []          # lista de dicts (orden = COLUMNAS_TXT)
        self.editing_index = None    # indice de registro en edicion

        # Timer para reproduccion
        self.timer = QTimer(self)
        self.timer.setSingleShot(True)
        self.timer.timeout.connect(self.loop_reproduccion)

        self.font_size = 16  # tamano de letra base (px), ajustable desde el menu
        self.reindexar_al_borrar = True  # renumerar IDs (1..N) al eliminar registros

        self._build_ui()
        self._build_menu()
        self._build_shortcuts()
        self.apply_font_size(self.font_size)

    # =====================================================
    #               CONSTRUCCION DE LA UI
    # =====================================================

    def _build_menu(self):
        menubar = self.menuBar()

        archivo_menu = menubar.addMenu("Archivo")

        act_abrir = QAction("Abrir Video...", self)
        act_abrir.triggered.connect(self.cargar_video)
        archivo_menu.addAction(act_abrir)

        archivo_menu.addSeparator()

        act_cargar_txt = QAction("Cargar TXT...", self)
        act_cargar_txt.triggered.connect(self.cargar_txt)
        archivo_menu.addAction(act_cargar_txt)

        act_guardar = QAction("Guardar TXT", self)
        act_guardar.setShortcut(QKeySequence.Save)
        act_guardar.triggered.connect(self.guardar_txt)
        archivo_menu.addAction(act_guardar)

        act_guardar_como = QAction("Guardar TXT como...", self)
        act_guardar_como.triggered.connect(self.guardar_txt_como)
        archivo_menu.addAction(act_guardar_como)

        tamano_menu = menubar.addMenu("Tamano Enfoque")
        for tam in [100, 200, 300, 400, 500]:
            act = QAction(f"{tam}x{tam}", self)
            act.triggered.connect(lambda checked, t=tam: self.set_tamano_enfoque(t))
            tamano_menu.addAction(act)

        # Menu de tamano de letra (tema)
        letra_menu = menubar.addMenu("Letra")
        self.acciones_letra = {}
        for size in [12, 14, 16, 18, 20, 22, 24]:
            act = QAction(f"{size} px", self, checkable=True)
            act.triggered.connect(lambda checked, s=size: self.apply_font_size(s))
            letra_menu.addAction(act)
            self.acciones_letra[size] = act

        # Menu de opciones
        opciones_menu = menubar.addMenu("Opciones")
        self.act_reindexar = QAction("Renumerar IDs al borrar", self, checkable=True)
        self.act_reindexar.setChecked(self.reindexar_al_borrar)
        self.act_reindexar.toggled.connect(
            lambda v: setattr(self, "reindexar_al_borrar", v)
        )
        opciones_menu.addAction(self.act_reindexar)

    def _build_shortcuts(self):
        QShortcut(QKeySequence(Qt.Key_Up), self, activated=lambda: self.mover_camara("Up"))
        QShortcut(QKeySequence(Qt.Key_Down), self, activated=lambda: self.mover_camara("Down"))
        QShortcut(QKeySequence(Qt.Key_Left), self, activated=lambda: self.mover_camara("Left"))
        QShortcut(QKeySequence(Qt.Key_Right), self, activated=lambda: self.mover_camara("Right"))
        QShortcut(QKeySequence(Qt.Key_Space), self, activated=self.toggle_play)
        QShortcut(QKeySequence("Ctrl+N"), self, activated=self.limpiar_formulario)

    def _build_ui(self):
        splitter = QSplitter(Qt.Horizontal)

        # =========================
        #   Panel IZQUIERDO: video
        # =========================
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

        self.status_label = QLabel("Cargue un video desde Archivo -> Abrir Video.")
        self.status_label.setStyleSheet(
            "color: #cfd3dc; padding: 6px; background: #23252e; "
            "border: 1px solid #3a3d4a; border-radius: 4px;"
        )
        video_layout.addWidget(self.status_label)

        splitter.addWidget(video_widget)

        # =========================
        #   Panel DERECHO: form + tabla
        # =========================
        right_widget = QWidget()
        right_layout = QVBoxLayout(right_widget)
        right_layout.setContentsMargins(6, 6, 6, 6)

        # --- Formulario ---
        form_group = QGroupBox("Registro de etiquetado")
        form_layout = QFormLayout()
        form_layout.setLabelAlignment(Qt.AlignRight | Qt.AlignTop)
        form_layout.setFieldGrowthPolicy(QFormLayout.ExpandingFieldsGrow)

        self.input_bbx = QLineEdit()
        self.input_bbx.setPlaceholderText("e.g. 1401,867 (clic en el video para autorrellenar)")
        form_layout.addRow("bbx (x,y):", self.input_bbx)

        self.input_id = QSpinBox()
        self.input_id.setRange(1, 99999)
        self.input_id.setValue(1)
        form_layout.addRow("ID:", self.input_id)

        self.input_desc = QTextEdit()
        self.input_desc.setMaximumHeight(75)
        self.input_desc.setPlaceholderText("Descripcion general del sujeto...")
        form_layout.addRow("Descripcion:", self.input_desc)

        self.input_atributos = QTextEdit()
        self.input_atributos.setMaximumHeight(75)
        self.input_atributos.setPlaceholderText("Ropa, edad aprox., complexion, etc.")
        form_layout.addRow("Atributos fisicos:", self.input_atributos)

        self.input_estado = QTextEdit()
        self.input_estado.setMaximumHeight(75)
        self.input_estado.setPlaceholderText("Tranquilo, apresurado, distraido, etc.")
        form_layout.addRow("Estado psicologico:", self.input_estado)

        self.input_accion = QTextEdit()
        self.input_accion.setMaximumHeight(75)
        self.input_accion.setPlaceholderText("Camina, observa, toma un producto, etc.")
        form_layout.addRow("Accion atomica:", self.input_accion)

        self.input_inferencia = QTextEdit()
        self.input_inferencia.setMaximumHeight(75)
        self.input_inferencia.setPlaceholderText("Hipotesis sobre la intencion / contexto.")
        form_layout.addRow("Inferencia contextual:", self.input_inferencia)

        tiempo_row = QHBoxLayout()
        self.input_tiempo = QLineEdit()
        self.input_tiempo.setPlaceholderText("hh:mm:ss (cuando el sujeto sale del video)")
        tiempo_row.addWidget(self.input_tiempo)
        btn_capt_tiempo = QPushButton("Tomar tiempo actual del video")
        btn_capt_tiempo.clicked.connect(self.tomar_tiempo_actual)
        tiempo_row.addWidget(btn_capt_tiempo)
        form_layout.addRow("Tiempo etiquetado:", tiempo_row)

        form_group.setLayout(form_layout)
        right_layout.addWidget(form_group)

        # --- Botones de accion ---
        btn_layout = QHBoxLayout()

        self.btn_guardar_registro = QPushButton("Guardar registro")
        self.btn_guardar_registro.setStyleSheet(
            "background-color: #2e7d4f; color: #ffffff; padding: 7px; "
            "font-weight: bold; border: 1px solid #3a9d63;"
        )
        self.btn_guardar_registro.clicked.connect(self.guardar_registro)
        btn_layout.addWidget(self.btn_guardar_registro)

        self.btn_limpiar = QPushButton("Limpiar formulario")
        self.btn_limpiar.clicked.connect(self.limpiar_formulario)
        btn_layout.addWidget(self.btn_limpiar)

        self.btn_eliminar = QPushButton("Eliminar seleccionado")
        self.btn_eliminar.setStyleSheet("color: #ff6b6b;")
        self.btn_eliminar.clicked.connect(self.eliminar_seleccionado)
        btn_layout.addWidget(self.btn_eliminar)

        right_layout.addLayout(btn_layout)

        # --- Tabla de registros ---
        right_layout.addWidget(QLabel("Registros (clic en una fila para editar):"))

        self.tabla = QTableWidget()
        self.tabla.setColumnCount(len(COLUMNAS_TXT))
        self.tabla.setHorizontalHeaderLabels(COLUMNAS_TXT)
        self.tabla.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.tabla.setSelectionMode(QAbstractItemView.SingleSelection)
        self.tabla.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.tabla.cellClicked.connect(self.cargar_registro_a_form)
        self.tabla.setContextMenuPolicy(Qt.CustomContextMenu)
        self.tabla.customContextMenuRequested.connect(self._menu_contextual_tabla)
        header = self.tabla.horizontalHeader()
        header.setSectionResizeMode(QHeaderView.Interactive)
        header.setStretchLastSection(True)
        self.tabla.setAlternatingRowColors(True)
        right_layout.addWidget(self.tabla, stretch=1)

        # --- Boton prominente para escribir el archivo TXT en disco ---
        self.btn_guardar_txt = QPushButton("💾  Guardar cambios en el archivo TXT  (Ctrl+S)")
        self.btn_guardar_txt.setStyleSheet(
            "background-color: #1f6feb; color: #ffffff; padding: 11px; "
            "font-weight: bold; border-radius: 5px; "
            "border: 1px solid #3b82f6;"
        )
        self.btn_guardar_txt.clicked.connect(self.guardar_txt)
        right_layout.addWidget(self.btn_guardar_txt)

        splitter.addWidget(right_widget)
        splitter.setStretchFactor(0, 3)
        splitter.setStretchFactor(1, 2)
        splitter.setSizes([900, 650])

        self.setCentralWidget(splitter)

    # =====================================================
    #              TAMANO DE LETRA / TEMA
    # =====================================================

    def apply_font_size(self, fs):
        """Aplica el tamano de letra a toda la interfaz."""
        self.font_size = int(fs)
        app = QApplication.instance()
        if app:
            app.setStyleSheet(build_dark_style(self.font_size))
        # Fuentes asignadas explicitamente que no escalan por la hoja de estilos
        self.lbl_time.setFont(QFont("Arial", self.font_size, QFont.Bold))
        self._refrescar_tabla()  # re-aplica la fuente monoespaciada escalada
        # Marca la opcion activa en el menu
        if hasattr(self, "acciones_letra"):
            for size, act in self.acciones_letra.items():
                act.setChecked(size == self.font_size)
        self.status_label.setText(f"Tamano de letra: {self.font_size} px.")

    def _menu_contextual_tabla(self, pos):
        """Menu de clic derecho sobre una fila: editar o eliminar."""
        row = self.tabla.rowAt(pos.y())
        if row < 0:
            return
        self.tabla.selectRow(row)
        menu = QMenu(self)
        act_edit = menu.addAction("✏  Editar este registro")
        act_del = menu.addAction("🗑  Eliminar este registro")
        accion = menu.exec_(self.tabla.viewport().mapToGlobal(pos))
        if accion == act_edit:
            self.cargar_registro_a_form(row, 0)
        elif accion == act_del:
            self.eliminar_seleccionado()

    # =====================================================
    #                  LOGICA DEL VIDEO
    # =====================================================

    def cargar_video(self):
        path, _ = QFileDialog.getOpenFileName(
            self, "Abrir video", "",
            "Videos (*.mp4 *.avi *.mkv *.mov);;Todos (*.*)"
        )
        if not path:
            return

        if self.cap:
            self.cap.release()

        self.cap = cv2.VideoCapture(path)
        if not self.cap.isOpened():
            QMessageBox.warning(self, "Error", "No se pudo abrir el video.")
            self.cap = None
            return

        self.video_path = path
        self.is_playing = False
        self.is_focused = False
        self.historial_puntos = []
        self.btn_play.setText("▶ Play")
        self.btn_focus.setEnabled(False)

        self.fps = self.cap.get(cv2.CAP_PROP_FPS) or 30
        self.delay = max(1, int(1000 / self.fps))
        total_frames = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT))

        self.slider.blockSignals(True)
        self.slider.setRange(0, max(0, total_frames - 1))
        self.slider.setValue(0)
        self.slider.blockSignals(False)

        self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)

        # Intento de carga automatica de TXT con el mismo nombre base
        base, _ = os.path.splitext(path)
        candidato = base + ".txt"
        if os.path.exists(candidato):
            self._load_txt_internal(candidato)
        else:
            # No existe TXT para este video: se crea uno nuevo (solo encabezado)
            self.txt_path = candidato
            self.registros = []
            self._refrescar_tabla()
            self.input_id.setValue(1)
            self._write_txt(candidato)
            self.status_label.setText(
                f"No habia TXT para este video. Se creo "
                f"'{os.path.basename(candidato)}' (vacio)."
            )

        self.setWindowTitle(
            f"Anotador - {os.path.basename(path)}"
            + (f"  [TXT: {os.path.basename(self.txt_path)}]" if self.txt_path else "")
        )
        self.procesar_y_dibujar_frame()

    def set_tamano_enfoque(self, tam):
        self.tamano_enfoque = tam
        if self.is_focused and not self.is_playing:
            self.procesar_y_dibujar_frame()

    def cambiar_tamano_rueda(self, delta):
        if not self.is_focused:
            return
        paso = 30
        if delta > 0:
            self.tamano_enfoque += paso
        else:
            self.tamano_enfoque -= paso
        self.tamano_enfoque = max(50, min(self.tamano_enfoque, 1000))
        if not self.is_playing:
            self.procesar_y_dibujar_frame()

    def mover_camara(self, direccion):
        if not self.is_focused or not self.cap:
            return
        paso = 20
        if direccion == "Up":
            self.real_y -= paso
        elif direccion == "Down":
            self.real_y += paso
        elif direccion == "Left":
            self.real_x -= paso
        elif direccion == "Right":
            self.real_x += paso

        self.real_x = max(0, min(self.real_x, self.vid_width - 1))
        self.real_y = max(0, min(self.real_y, self.vid_height - 1))

        coordenadas_txt = f"{self.real_x},{self.real_y}"
        QApplication.clipboard().setText(coordenadas_txt)

        if self.editing_index is None:
            self.input_bbx.setText(coordenadas_txt)

        self.status_label.setText(f"Camara movida | Copiado: {coordenadas_txt}")

        if not self.is_playing:
            self.procesar_y_dibujar_frame()

    def procesar_y_dibujar_frame(self):
        if not self.cap or not self.cap.isOpened():
            return

        current_frame = int(self.cap.get(cv2.CAP_PROP_POS_FRAMES))
        total_frames = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT))

        if total_frames > 0 and current_frame >= total_frames - 1:
            self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            current_frame = 0

        ret, frame = self.cap.read()
        if not ret:
            return

        if not self.is_seeking:
            self.slider.blockSignals(True)
            self.slider.setValue(current_frame)
            self.slider.blockSignals(False)

        cur_sec = int(current_frame / self.fps) if self.fps else 0
        tot_sec = int(total_frames / self.fps) if self.fps else 0
        self.lbl_time.setText(
            f"{cur_sec // 60:02d}:{cur_sec % 60:02d} / "
            f"{tot_sec // 60:02d}:{tot_sec % 60:02d}"
        )

        frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        h, w, _ = frame.shape
        self.vid_height, self.vid_width = h, w

        offset_x = 0
        offset_y = 0

        if self.is_focused:
            size = self.tamano_enfoque
            half_size = size // 2
            self.crop_start_x = max(0, min(self.real_x - half_size, max(0, w - size)))
            self.crop_start_y = max(0, min(self.real_y - half_size, max(0, h - size)))
            offset_x = self.crop_start_x
            offset_y = self.crop_start_y
            end_x = min(w, self.crop_start_x + size)
            end_y = min(h, self.crop_start_y + size)
            frame = frame[self.crop_start_y:end_y, self.crop_start_x:end_x]
            h, w = frame.shape[:2]

        if not self.is_playing:
            # Historial de clics (verde semitransparente)
            if self.historial_puntos:
                overlay = frame.copy()
                for px, py in self.historial_puntos:
                    lx = px - offset_x
                    ly = py - offset_y
                    cv2.rectangle(overlay, (lx - 10, ly - 10), (lx + 10, ly + 10),
                                  (0, 255, 0), -1)
                cv2.addWeighted(overlay, 0.4, frame, 0.6, 0, frame)

            # Marcadores de los registros guardados (amarillo con ID)
            for reg in self.registros:
                try:
                    bx, by = [int(v) for v in str(reg.get("bbx", "")).split(",")[:2]]
                except (ValueError, AttributeError):
                    continue
                lx = bx - offset_x
                ly = by - offset_y
                if 0 <= lx < w and 0 <= ly < h:
                    cv2.circle(frame, (lx, ly), 9, (255, 215, 0), 2)
                    cv2.putText(frame, f"ID {reg.get('id', '?')}", (lx + 12, ly - 8),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 215, 0), 2)

        canvas_w = self.video_label.width()
        canvas_h = self.video_label.height()
        if canvas_w < 10:
            canvas_w, canvas_h = 800, 600

        ratio = min(canvas_w / w, canvas_h / h)
        new_w, new_h = max(1, int(w * ratio)), max(1, int(h * ratio))

        self.current_ratio = ratio
        self.x_offset = (canvas_w - new_w) // 2
        self.y_offset = (canvas_h - new_h) // 2

        frame_resized = cv2.resize(frame, (new_w, new_h))
        h2, w2, ch2 = frame_resized.shape
        bytes_per_line = ch2 * w2
        qimg = QImage(
            frame_resized.data, w2, h2, bytes_per_line, QImage.Format_RGB888
        ).copy()
        self.video_label.setPixmap(QPixmap.fromImage(qimg))

    def loop_reproduccion(self):
        if not self.is_playing:
            return
        t_inicio = time.time()
        self.procesar_y_dibujar_frame()
        t_fin = time.time()
        gasto_ms = int((t_fin - t_inicio) * 1000)
        espera = max(1, self.delay - gasto_ms)
        self.timer.start(espera)

    def al_hacer_click(self, x, y):
        if not self.cap:
            return

        rel_x = x - self.x_offset
        rel_y = y - self.y_offset

        max_x = self.video_label.width() - self.x_offset * 2
        max_y = self.video_label.height() - self.y_offset * 2
        if rel_x < 0 or rel_y < 0 or rel_x > max_x or rel_y > max_y:
            return

        click_rel_x = rel_x / self.current_ratio
        click_rel_y = rel_y / self.current_ratio

        if self.is_focused:
            self.real_x = int(self.crop_start_x + click_rel_x)
            self.real_y = int(self.crop_start_y + click_rel_y)
        else:
            self.real_x = int(click_rel_x)
            self.real_y = int(click_rel_y)

        self.real_x = max(0, min(self.real_x, self.vid_width - 1))
        self.real_y = max(0, min(self.real_y, self.vid_height - 1))

        self.historial_puntos.append((self.real_x, self.real_y))

        coordenadas_txt = f"{self.real_x},{self.real_y}"
        QApplication.clipboard().setText(coordenadas_txt)

        # Auto-rellenar bbx solo si NO estamos editando un registro existente
        if self.editing_index is None:
            self.input_bbx.setText(coordenadas_txt)

        self.status_label.setText(
            f"Enfocado en ({self.real_x},{self.real_y}) | bbx autorrellenado y "
            f"copiado al portapapeles."
        )

        self.is_focused = True
        self.btn_focus.setEnabled(True)

        if not self.is_playing:
            self.toggle_play()
        else:
            self.procesar_y_dibujar_frame()

    def quitar_enfoque(self):
        self.is_focused = False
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
        self.is_seeking = True
        self.was_playing = self.is_playing
        self.is_playing = False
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

    def al_mover_slider(self, val):
        if self.cap and self.is_seeking:
            self.cap.set(cv2.CAP_PROP_POS_FRAMES, int(val))
            self.procesar_y_dibujar_frame()

    # =====================================================
    #                LOGICA DEL ANOTADOR
    # =====================================================

    def tomar_tiempo_actual(self):
        if not self.cap:
            QMessageBox.information(self, "Sin video", "Cargue un video primero.")
            return
        current_frame = int(self.cap.get(cv2.CAP_PROP_POS_FRAMES))
        total_sec = int(current_frame / self.fps) if self.fps else 0
        h = total_sec // 3600
        m = (total_sec % 3600) // 60
        s = total_sec % 60
        self.input_tiempo.setText(f"{h:02d}:{m:02d}:{s:02d}")

    def _siguiente_id_disponible(self):
        ids = []
        for r in self.registros:
            v = r.get("id")
            try:
                ids.append(int(v))
            except (TypeError, ValueError):
                continue
        return (max(ids) + 1) if ids else 1

    def _reindexar_ids(self):
        """Renumera los IDs de forma consecutiva (1..N) segun el orden actual."""
        for i, reg in enumerate(self.registros):
            reg["id"] = i + 1

    def guardar_registro(self):
        bbx = self.input_bbx.text().strip()
        if not bbx:
            QMessageBox.warning(self, "Falta dato",
                                "Debe ingresar bbx (haga clic en el video).")
            return

        registro = {
            "bbx": bbx,
            "id": self.input_id.value(),
            "descripcion": self.input_desc.toPlainText().strip().replace(";", ","),
            "atributos fisicos": self.input_atributos.toPlainText().strip().replace(";", ","),
            "Estado psicologico/actitud": self.input_estado.toPlainText().strip().replace(";", ","),
            "Accion atomica": self.input_accion.toPlainText().strip().replace(";", ","),
            "Inferencia contextual": self.input_inferencia.toPlainText().strip().replace(";", ","),
            "tiempo etiquetado (hh:mm:ss)": self.input_tiempo.text().strip(),
        }

        if self.editing_index is not None:
            self.registros[self.editing_index] = registro
            self.status_label.setText(
                f"Registro actualizado (fila {self.editing_index + 1})."
            )
            self.editing_index = None
            self.btn_guardar_registro.setText("Guardar registro")
        else:
            self.registros.append(registro)
            self.status_label.setText(
                f"Registro nuevo agregado (total {len(self.registros)})."
            )

        self._refrescar_tabla()
        self.limpiar_formulario()
        self.input_id.setValue(self._siguiente_id_disponible())
        self._autosave()

    def limpiar_formulario(self):
        self.input_bbx.clear()
        self.input_id.setValue(self._siguiente_id_disponible())
        self.input_desc.clear()
        self.input_atributos.clear()
        self.input_estado.clear()
        self.input_accion.clear()
        self.input_inferencia.clear()
        self.input_tiempo.clear()
        self.editing_index = None
        self.btn_guardar_registro.setText("Guardar registro")
        self.tabla.clearSelection()

    def cargar_registro_a_form(self, row, _col):
        if row < 0 or row >= len(self.registros):
            return
        reg = self.registros[row]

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
        self.btn_guardar_registro.setText(f"Actualizar registro #{row + 1}")
        self.status_label.setText(f"Editando registro #{row + 1}")

    def eliminar_seleccionado(self):
        row = self.tabla.currentRow()
        if row < 0:
            QMessageBox.information(self, "Seleccion",
                                    "Seleccione una fila para eliminar.")
            return
        reply = QMessageBox.question(
            self, "Eliminar registro",
            f"¿Eliminar registro #{row + 1}?",
            QMessageBox.Yes | QMessageBox.No
        )
        if reply == QMessageBox.Yes:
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
                f"Registro #{row + 1} eliminado. {msg_ids} "
                f"💾 Cambios guardados automaticamente."
            )
            if not self.is_playing:
                self.procesar_y_dibujar_frame()

    def _refrescar_tabla(self):
        self.tabla.setRowCount(len(self.registros))
        for i, reg in enumerate(self.registros):
            for j, col in enumerate(COLUMNAS_TXT):
                val = str(reg.get(col, ""))
                item = QTableWidgetItem(val)
                item.setToolTip(val)
                self.tabla.setItem(i, j, item)
        # Anchos legibles
        anchos = {0: 80, 1: 50}
        for j, ancho in anchos.items():
            self.tabla.setColumnWidth(j, ancho)
        for j in range(2, len(COLUMNAS_TXT) - 1):
            self.tabla.setColumnWidth(j, 180)
        # bbx en monoespaciado para legibilidad (escala con el tamano de letra)
        mono = QFont("Consolas", max(9, getattr(self, "font_size", 16) - 2))
        for i in range(self.tabla.rowCount()):
            it = self.tabla.item(i, 0)
            if it:
                it.setFont(mono)

    # ---------- IO de TXT ----------

    def cargar_txt(self):
        path, _ = QFileDialog.getOpenFileName(
            self, "Abrir TXT de etiquetado", "",
            "Texto (*.txt);;Todos (*.*)"
        )
        if not path:
            return
        self._load_txt_internal(path)

    def _load_txt_internal(self, path):
        try:
            with open(path, "r", encoding="utf-8") as f:
                lineas = [l.rstrip("\n") for l in f.readlines()]
        except (OSError, UnicodeDecodeError) as e:
            QMessageBox.warning(self, "Error", f"No se pudo leer el archivo:\n{e}")
            return

        registros = []
        if lineas:
            primera = lineas[0]
            es_header = primera.lower().lstrip().startswith("bbx")
            data_lines = lineas[1:] if es_header else lineas

            for ln in data_lines:
                if not ln.strip():
                    continue
                partes = [p.strip() for p in ln.split(";")]
                if len(partes) < 2:
                    continue
                while len(partes) < len(COLUMNAS_TXT):
                    partes.append("")
                reg = {}
                for i, col in enumerate(COLUMNAS_TXT):
                    reg[col] = partes[i]
                try:
                    reg["id"] = int(reg["id"])
                except (TypeError, ValueError):
                    pass
                registros.append(reg)

        self.registros = registros
        self.txt_path = path
        self._refrescar_tabla()
        self.input_id.setValue(self._siguiente_id_disponible())
        self.status_label.setText(
            f"TXT cargado: {os.path.basename(path)} ({len(registros)} registros)."
        )
        if self.cap and not self.is_playing:
            self.procesar_y_dibujar_frame()

    def guardar_txt(self):
        if not self.txt_path:
            self.guardar_txt_como()
            return
        self._write_txt(self.txt_path, notify=True)

    def guardar_txt_como(self):
        default_name = ""
        if self.video_path:
            base, _ = os.path.splitext(os.path.basename(self.video_path))
            default_name = base + ".txt"
        path, _ = QFileDialog.getSaveFileName(
            self, "Guardar TXT", default_name,
            "Texto (*.txt);;Todos (*.*)"
        )
        if not path:
            return
        self.txt_path = path
        self._write_txt(path, notify=True)

    def _autosave(self):
        """Escribe el TXT en disco sin cuadro de dialogo (guardado automatico)."""
        if not self.txt_path:
            return
        self._write_txt(self.txt_path)
        self.status_label.setText(
            f"💾 Guardado automatico: {len(self.registros)} registro(s) en "
            f"'{os.path.basename(self.txt_path)}'."
        )

    def _write_txt(self, path, notify=False):
        try:
            with open(path, "w", encoding="utf-8") as f:
                # Encabezado (igual al formato existente del paquete_24)
                f.write("; ".join(COLUMNAS_TXT) + "\n")
                for reg in self.registros:
                    fila = [str(reg.get(col, "")) for col in COLUMNAS_TXT]
                    f.write(";".join(fila) + "\n")
            self.status_label.setText(
                f"✔ Guardado en {os.path.basename(path)} "
                f"({len(self.registros)} registros)."
            )
            if notify:
                QMessageBox.information(
                    self, "Guardado",
                    f"Cambios guardados correctamente en:\n{path}\n\n"
                    f"{len(self.registros)} registro(s) escritos."
                )
        except OSError as e:
            QMessageBox.warning(self, "Error", f"No se pudo guardar:\n{e}")

    # ---------- Cierre ----------

    def closeEvent(self, event):
        if self.cap:
            self.cap.release()
        event.accept()


if __name__ == "__main__":
    app = QApplication(sys.argv)
    app.setStyle("Fusion")
    app.setStyleSheet(build_dark_style())
    win = VideoAnnotator()
    win.show()

    # --- Permitir terminar con Ctrl+C desde la consola ---
    # El bucle de Qt corre en C++ y no procesa SIGINT hasta que el control
    # vuelve al interprete; un QTimer periodico (no-op) lo permite.
    def _terminar(*_):
        print("\nCtrl+C recibido: cerrando la aplicacion...")
        win.close()          # dispara closeEvent -> libera el video
        app.quit()

    signal.signal(signal.SIGINT, _terminar)
    sigint_timer = QTimer()
    sigint_timer.timeout.connect(lambda: None)
    sigint_timer.start(200)

    sys.exit(app.exec_())
