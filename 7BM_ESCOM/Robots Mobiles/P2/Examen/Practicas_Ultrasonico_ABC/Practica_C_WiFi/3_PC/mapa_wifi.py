#!/usr/bin/env python3
"""
Practica C - mapa del salon en vivo por WiFi.

El UNO manda por UART su telemetria (T,...) y las filas de su mapa (M,...);
el ESP32 las publica en /historial y /mapa (puerto 83). La ventana muestra
dos mapas:
  - el del Arduino, tal como lo tiene el robot;
  - el que reconstruye Python con la telemetria (mapa_logica.py).
Con el robot quieto indica si coinciden.

Uso:
    python mapa_wifi.py --ip 192.168.1.50
    python mapa_wifi.py --video                      (agrega la camara)
    python mapa_wifi.py --ip 127.0.0.1 --puerto 8082 (simulador_robot.py)

Al salir guarda telemetria_<fecha>.csv, mapa_<fecha>.png y mapa_<fecha>.txt.
"""
import argparse
import csv
import datetime
import multiprocessing as mp
import os
import queue
import threading
import time

import numpy as np
import requests

import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.widgets import Button

from mapa_logica import (CELDA_CM, FLECHAS, MAPA_N, NOMBRES_DIR, ROBOT_ANCHO_CM, ROBOT_LARGO_CM,
                         Mapa)
from video_proceso import proceso_video

TECLAS = {
    "g": "G", "s": "S", "m": "M", "z": "Z", "i": "I",
    "up": "F", "left": "L", "right": "R", "down": "B",
}

FONDO = "#0d1015"
PANEL = "#161a21"
TEXTO = "#e6e9ee"
TENUE = "#8b93a1"
AVISO = "#f5b942"
BOTON = "#252b35"
BOTON_SOBRE = "#353d4b"
COLOR_OCUPADO = "#f0883e"
COLOR_DESCONOCIDO = "#1f242c"
COLOR_LIBRE = "#c8d3df"
COLOR_RECORRIDO = "#38bdf8"
COLOR_ROBOT = "#ff4d6d"

# Limites de refresco de la ventana (lo demas espera al siguiente cuadro)
PERIODO_MAPAS_S = 1 / 20
PERIODO_VIDEO_S = 1 / 20

# Posicion de los paneles [x, y, ancho, alto] con y sin la camara
CAJAS_CON_CAMARA = [[0.035, 0.2, 0.29, 0.63], [0.365, 0.2, 0.29, 0.63]]
CAJA_CAMARA = [0.69, 0.2, 0.3, 0.63]
CAJAS_SIN_CAMARA = [[0.05, 0.2, 0.42, 0.63], [0.55, 0.2, 0.42, 0.63]]


def tema_oscuro():
    plt.rcParams.update({
        "figure.facecolor": FONDO, "axes.facecolor": PANEL, "savefig.facecolor": FONDO,
        "text.color": TEXTO, "axes.labelcolor": TENUE, "axes.edgecolor": "#3a414d",
        "xtick.color": TENUE, "ytick.color": TENUE, "axes.titlecolor": TEXTO,
    })
    # Sin atajos de matplotlib (s, g, ...)
    for k in list(plt.rcParams):
        if k.startswith("keymap."):
            plt.rcParams[k] = []


class Receptor(threading.Thread):
    """Consulta /historial y, cuando cambia la version, /mapa. Las ordenes van
    por otro hilo, una por una y en el orden en que se dieron."""

    def __init__(self, base, periodo, base_respaldo=None):
        super().__init__(daemon=True)
        self.base = base
        self.base_respaldo = base_respaldo
        self.periodo = periodo
        self.cola = queue.Queue()
        self.parar = threading.Event()
        self.sesion = requests.Session()
        self.sesion_ordenes = requests.Session()
        self.ultimo = -1
        self.mapa_id = None
        self.mv = None
        self.hay_mapa_uno = None
        self.perdidos = 0
        self.recibidos = 0
        self.primer_seq = None
        # Python se abrio con el robot ya andando: le faltan los primeros paquetes
        self.conexion_tardia = False
        self._sesion_nueva = True
        self.estado = "conectando..."
        self.t_paquete = 0.0
        self.fallas_conexion = 0
        # Reinicios del ESP32 (campo "boot" de /historial)
        self.boot = None
        self.reinicios_esp32 = 0
        self.motivo_esp32 = ""
        # Ordenes
        self.ordenes = queue.Queue()
        self.ultima_orden = ""
        threading.Thread(target=self._enviar_ordenes, daemon=True).start()

    def _pedir_mapa(self):
        r = self.sesion.get(f"{self.base}/mapa", timeout=(2.0, 3.0))
        if r.status_code == 404:
            self.hay_mapa_uno = False
            return
        m = r.json()
        self.hay_mapa_uno = True
        self.cola.put(("mapa", m))

    def _empezar_de_nuevo(self, motivo):
        self.ultimo = -1
        self.primer_seq = None
        self.mv = None
        self._sesion_nueva = False
        self.conexion_tardia = False
        self.cola.put(("reinicio", motivo))

    def run(self):
        while not self.parar.is_set():
            try:
                r = self.sesion.get(f"{self.base}/historial", params={"desde": self.ultimo},
                                    timeout=(2.0, 3.0))
                r.raise_for_status()
                j = r.json()

                # El ESP32 se reinicio (bajo voltaje casi siempre): perdio su
                # historial y su mapa, pero el UNO sigue con el suyo.
                boot = j.get("boot")
                esp_reinicio = boot is not None and self.boot is not None and boot != self.boot
                if boot is not None:
                    self.boot = boot
                    self.motivo_esp32 = j.get("rst", "")
                if esp_reinicio:
                    self.reinicios_esp32 += 1
                    self.mv = None   # su mapa se reconstruye con la orden I
                    print(f"AVISO: el ESP32 se reinicio (motivo: {self.motivo_esp32 or '?'}), "
                          f"van {self.reinicios_esp32}")

                # El seq bajo: el UNO se reinicio o borro su mapa
                ultimo_esp = j.get("ultimo", -1)
                if self.ultimo >= 0 and 0 <= ultimo_esp < self.ultimo:
                    self.mapa_id = j["mapa"]
                    self._empezar_de_nuevo("el UNO se reinicio")
                    continue
                if self.mapa_id is not None and j["mapa"] != self.mapa_id and not esp_reinicio:
                    self.mapa_id = j["mapa"]
                    self._empezar_de_nuevo("el robot borro su mapa (o se reinicio)")
                    continue
                self.mapa_id = j["mapa"]

                for p in j["paquetes"]:
                    if p["seq"] <= self.ultimo:
                        continue
                    if self.primer_seq is None:
                        self.primer_seq = p["seq"]
                        self.conexion_tardia = self._sesion_nueva and p["seq"] > 1
                        self._sesion_nueva = False
                    elif p["seq"] > self.ultimo + 1:
                        self.perdidos += p["seq"] - self.ultimo - 1
                    self.ultimo = p["seq"]
                    self.recibidos += 1
                    self.t_paquete = time.time()
                    self.cola.put(("tel", p))
                if "mv" in j:
                    if j["mv"] != self.mv and self.hay_mapa_uno is not False:
                        self._pedir_mapa()
                        self.mv = j["mv"]
                elif self.hay_mapa_uno is None:
                    self.hay_mapa_uno = False
                self.estado = "conectado"
                self.fallas_conexion = 0
            except requests.exceptions.ConnectionError as e:
                # Sin puerto 83 (programa anterior o simulador): se usa el 82
                self.fallas_conexion += 1
                if self.base_respaldo and self.fallas_conexion >= 3 and self.recibidos == 0:
                    print(f"{self.base} no responde: uso {self.base_respaldo}")
                    self.base, self.base_respaldo = self.base_respaldo, None
                    self.sesion = requests.Session()
                    continue
                self.estado = f"sin conexion ({type(e).__name__})"
                self.parar.wait(0.5)
            except Exception as e:
                self.estado = f"sin telemetria ({type(e).__name__})"
            self.parar.wait(self.periodo)

    def orden(self, c):
        if c == "S":
            # ALTO primero: se descartan las ordenes que no han salido
            try:
                while True:
                    self.ordenes.get_nowait()
            except queue.Empty:
                pass
        self.ordenes.put(c)

    def _enviar_ordenes(self):
        while True:
            c = self.ordenes.get()
            intentos = 3 if c == "S" else 1   # repetir F o L podria moverlo dos veces
            for k in range(intentos):
                try:
                    r = self.sesion_ordenes.get(f"{self.base}/cmd", params={"c": c}, timeout=(2.0, 2.0))
                    ok = r.status_code == 200
                    self.ultima_orden = f"orden {c}: {'enviada' if ok else f'rechazada ({r.status_code})'}"
                    break
                except requests.exceptions.RequestException as e:
                    self.ultima_orden = f"orden {c}: NO llego ({type(e).__name__})"
                    if k == intentos - 1:
                        print(f"No se pudo mandar la orden {c}: {e}")


class Pintor:
    """Redibuja solo lo que cambio (blitting). Un redibujado completo de la
    ventana tarda decenas de ms; repintar solo un mapa o el video, ~1-3 ms."""

    def __init__(self, fig):
        self.fig = fig
        self.canvas = fig.canvas
        self.blit = bool(getattr(self.canvas, "supports_blit", False))
        self.regiones = {}   # nombre -> (ax, [artistas])
        self.fondos = {}
        self.pendientes = set()
        self.canvas.mpl_connect("draw_event", self._al_dibujar)

    def region(self, nombre, ax, artistas):
        for a in artistas:
            a.set_animated(self.blit)
        self.regiones[nombre] = (ax, list(artistas))

    def _al_dibujar(self, ev):
        # Tras un dibujo completo (al abrir, cambiar el tamano, etc.) se guarda
        # el fondo de cada region y se pintan encima los artistas animados
        if not self.blit or self.canvas.is_saving():
            return
        self.fondos = {n: self.canvas.copy_from_bbox(ax.bbox) for n, (ax, _) in self.regiones.items()}
        for ax, arts in self.regiones.values():
            for a in arts:
                ax.draw_artist(a)
        self.pendientes.clear()

    def marcar(self, *nombres):
        self.pendientes.update(nombres)

    def todo(self):
        """Ejes, tamano o textos fijos cambiaron: dibujo completo."""
        self.fondos = {}
        self.pendientes.clear()
        self.canvas.draw_idle()

    def pintar(self):
        if not self.pendientes:
            return
        if not self.blit:
            self.canvas.draw_idle()
            self.pendientes.clear()
            return
        if not self.fondos:
            return   # hay un dibujo completo pendiente, el pinta todo
        for n in self.pendientes:
            ax, arts = self.regiones[n]
            self.canvas.restore_region(self.fondos[n])
            for a in arts:
                ax.draw_artist(a)
            self.canvas.blit(ax.bbox)
        self.pendientes.clear()


def filas_a_vista(filas, n):
    """'#' -> 0, '?' -> 0.5, '.' -> 1"""
    v = np.full((n, n), 0.5)
    for y, fila in enumerate(filas[:n]):
        for x, c in enumerate(fila[:n]):
            if c == "#":
                v[y, x] = 0.0
            elif c == ".":
                v[y, x] = 1.0
    return v


def filas_a_texto(filas, n, pose=None):
    lineas = ["   " + "".join(str(x % 10) for x in range(n))]
    for y in range(n - 1, -1, -1):
        fila = list(filas[y][:n]) if y < len(filas) else []
        fila += ["?"] * (n - len(fila))
        if pose and pose[1] == y and 0 <= pose[0] < n:
            fila[pose[0]] = FLECHAS[pose[2]]
        lineas.append(f"{y:2d} " + "".join(fila))
    return "\n".join(lineas)


def main():
    ap = argparse.ArgumentParser(description="Practica C: mapa del salon en vivo por WiFi")
    ap.add_argument("--ip", default="robotcam.local", help="IP del ESP32-CAM")
    ap.add_argument("--puerto", type=int, default=82, help="puerto del video")
    ap.add_argument("--puerto-tel", type=int, default=None, help="puerto de la telemetria (83 por defecto)")
    ap.add_argument("--periodo", type=float, default=0.15, help="segundos entre consultas")
    ap.add_argument("--video", action="store_true", help="mostrar la camara")
    ap.add_argument("--duracion", type=float, default=0, help="cerrar tras N segundos (0 = nunca)")
    ap.add_argument("--carpeta", default=".", help="carpeta para CSV, PNG y TXT")
    args = ap.parse_args()

    puerto_tel = args.puerto_tel if args.puerto_tel else (83 if args.puerto == 82 else args.puerto)
    base = f"http://{args.ip}:{puerto_tel}"
    base_respaldo = f"http://{args.ip}:{args.puerto}" if puerto_tel != args.puerto else None
    sello = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    os.makedirs(args.carpeta, exist_ok=True)
    ruta_csv = os.path.join(args.carpeta, f"telemetria_{sello}.csv")
    ruta_png = os.path.join(args.carpeta, f"mapa_{sello}.png")
    ruta_txt = os.path.join(args.carpeta, f"mapa_{sello}.txt")

    archivo_csv = open(ruta_csv, "w", newline="")
    escritor = csv.writer(archivo_csv)
    escritor.writerow(["t_pc", "seq", "x", "y", "dir", "frente", "izquierda", "derecha", "ms_esp32"])

    N = MAPA_N
    celda = CELDA_CM
    local = Mapa(N, celda, ROBOT_LARGO_CM, ROBOT_ANCHO_CM)
    paquetes = []
    filas_uno = None
    pose = None
    ultimo_paquete = None
    comparacion = ""

    rx = Receptor(base, args.periodo, base_respaldo)
    rx.start()

    # Video en otro proceso (WebSocket del puerto 82). Se arranca la primera vez
    # que se enciende la camara y despues solo se pausa / reanuda.
    video = {"proc": None, "cola": None, "parar": None, "activo": None}

    def arrancar_video():
        if video["proc"] is not None:
            return
        video["cola"] = mp.Queue(maxsize=2)
        video["parar"] = mp.Event()
        video["activo"] = mp.Event()
        video["proc"] = mp.Process(target=proceso_video,
                                   args=(f"ws://{args.ip}:{args.puerto}/ws", video["cola"],
                                         video["parar"], video["activo"]),
                                   daemon=True)
        video["proc"].start()

    # Ventana
    tema_oscuro()
    fig = plt.figure(figsize=(18 if args.video else 13, 7.4))
    fig.canvas.manager.set_window_title("Practica C - mapa por WiFi")
    pintor = Pintor(fig)

    cmap = ListedColormap([COLOR_OCUPADO, COLOR_DESCONOCIDO, COLOR_LIBRE])
    paneles = []
    for k, (caja, titulo_mapa) in enumerate(zip(CAJAS_SIN_CAMARA, ["Mapa del Arduino", "Mapa reconstruido en Python"])):
        ax = fig.add_axes(caja)
        ax.set_title(titulo_mapa, fontsize=10.5)
        img = ax.imshow(np.full((N, N), 0.5), origin="lower", cmap=cmap, vmin=0, vmax=1,
                        extent=(-0.5, N - 0.5, -0.5, N - 0.5), interpolation="nearest")
        tray, = ax.plot([], [], "-", color=COLOR_RECORRIDO, lw=1.6, alpha=0.9)
        robot, = ax.plot([], [], marker="^", color=COLOR_ROBOT, markersize=12,
                         markeredgecolor="white", markeredgewidth=1.2, ls="")
        paneles.append((ax, img, tray, robot))
        pintor.region(f"mapa{k}", ax, [img, tray, robot])
    img_uno = paneles[0][1]
    img_py = paneles[1][1]

    # Panel de la camara: siempre existe, se muestra u oculta con el boton
    axv = fig.add_axes(CAJA_CAMARA)
    axv.set_title("Camara", fontsize=10, color=TENUE)
    axv.axis("off")
    img_video = axv.imshow(np.zeros((240, 320, 3), dtype=np.uint8))
    txt_video = axv.text(0.5, 0.5, "esperando video...", ha="center", va="center", fontsize=10,
                         color=TENUE, transform=axv.transAxes)
    pintor.region("video", axv, [img_video, txt_video])
    camara = {"on": False, "cuadros": 0}

    def ejes(n, c):
        for ax, img, _, _ in paneles:
            ax.set_xlim(-0.5, n - 0.5)
            ax.set_ylim(-0.5, n - 0.5)
            img.set_extent((-0.5, n - 0.5, -0.5, n - 0.5))
            ax.set_xticks(range(0, n, 2))
            ax.set_yticks(range(0, n, 2))
            ax.set_xticks(np.arange(-0.5, n, 1), minor=True)
            ax.set_yticks(np.arange(-0.5, n, 1), minor=True)
            ax.grid(which="minor", color="#2c323c", lw=0.5)
            ax.tick_params(which="minor", length=0)
            ax.set_xlabel(f"x (celdas de {c:g} cm, este →)")
        paneles[0][0].set_ylabel("y (celdas, norte →)")
    ejes(N, celda)

    # Textos de arriba en su propio eje (asi se repintan sin tocar lo demas)
    axt = fig.add_axes([0.0, 0.875, 1.0, 0.125])
    axt.axis("off")
    titulo = axt.text(0.5, 0.80, "Esperando al robot...", ha="center", va="center", fontsize=11.5,
                      color=TEXTO, transform=axt.transAxes)
    subtitulo = axt.text(0.5, 0.50, "", ha="center", va="center", fontsize=9, color=TENUE,
                         transform=axt.transAxes)
    aviso = axt.text(0.5, 0.20, "", ha="center", va="center", fontsize=9, color=AVISO,
                     transform=axt.transAxes)
    pintor.region("textos", axt, [titulo, subtitulo, aviso])

    leyenda = [Patch(facecolor=COLOR_LIBRE, label="libre"), Patch(facecolor=COLOR_OCUPADO, label="ocupado"),
               Patch(facecolor=COLOR_DESCONOCIDO, edgecolor="#4a515d", label="desconocido"),
               Line2D([], [], color=COLOR_RECORRIDO, lw=2, label="recorrido"),
               Line2D([], [], marker="^", color=COLOR_ROBOT, markeredgecolor="white", ls="", markersize=9, label="robot")]
    fig.legend(handles=leyenda, loc="lower center", bbox_to_anchor=(0.5, 0.085), ncol=5, frameon=False,
               fontsize=9, labelcolor=TENUE, handlelength=1.4)

    estado = {"salir": False}

    def guardar():
        fig.savefig(ruta_png, dpi=120)
        pintor.todo()   # savefig cambia el dpi un momento: fondos nuevos
        with open(ruta_txt, "w", encoding="utf-8") as f:
            if filas_uno is not None:
                f.write("Mapa del Arduino\n" + filas_a_texto(filas_uno, N, pose) + "\n\n")
            f.write("Mapa reconstruido en Python\n" + local.texto(pose) + "\n")
        print(f"Guardado: {ruta_png} y {ruta_txt}")

    botones = [("Explorar", "G"), ("Alto", "S"), ("Medir", "M"), ("↑ Avanzar", "F"), ("↶ Izq", "L"),
               ("↷ Der", "R"), ("↓ 180°", "B"), ("Borrar", "Z"), ("Ver cámara", "camara"),
               ("Guardar", "guardar"), ("Salir", "salir")]
    ancho_b = 0.94 / len(botones)
    widgets = []
    boton_camara = {}

    def poner_camara(on):
        """Muestra u oculta la camara. Oculta NO se desconecta (el ESP32 detendria
        el robot): solo se pausa el video y los mapas usan todo el ancho."""
        camara["on"] = on
        if on:
            arrancar_video()
            video["activo"].set()
            camara["cuadros"] = 0
        elif video["activo"] is not None:
            video["activo"].clear()
        for (ax, _, _, _), caja in zip(paneles, CAJAS_CON_CAMARA if on else CAJAS_SIN_CAMARA):
            ax.set_position(caja)
        axv.set_visible(on)
        img_video.set_visible(on)
        txt_video.set_visible(on)
        if "b" in boton_camara:
            boton_camara["b"].label.set_text("Ocultar cámara" if on else "Ver cámara")
        pintor.todo()
    for k, (texto, accion) in enumerate(botones):
        bax = fig.add_axes([0.03 + k * ancho_b + 0.004, 0.025, ancho_b - 0.008, 0.055])
        color = "#7a2533" if accion == "S" else ("#1f5c3a" if accion == "G" else BOTON)
        sobre = "#9b2f41" if accion == "S" else ("#287a4c" if accion == "G" else BOTON_SOBRE)
        b = Button(bax, texto, color=color, hovercolor=sobre)
        b.label.set_color(TEXTO)
        b.label.set_fontsize(8.5 if accion == "camara" else 9.5)
        for lado in bax.spines.values():
            lado.set_edgecolor("#3a414d")

        def al_click(_ev, a=accion):
            if a == "guardar":
                guardar()
            elif a == "salir":
                estado["salir"] = True
            elif a == "camara":
                poner_camara(not camara["on"])
            else:
                rx.orden(a)
                print(f"Orden -> {a}")
        b.on_clicked(al_click)
        widgets.append(b)
        if accion == "camara":
            boton_camara["b"] = b
    poner_camara(args.video)

    def tecla(ev):
        if ev.key == "q":
            estado["salir"] = True
        elif ev.key == "p":
            guardar()
        elif ev.key == "c":
            poner_camara(not camara["on"])
        elif ev.key in TECLAS:
            rx.orden(TECLAS[ev.key])
            print(f"Orden -> {TECLAS[ev.key]}")
    fig.canvas.mpl_connect("key_press_event", tecla)

    def rehacer_local(n, c, largo, ancho):
        nonlocal local
        local = Mapa(n, c, largo, ancho)
        for q in paquetes:
            local.procesar(q["x"], q["y"], q["dir"], q["front"], q["left"], q["right"])

    def diferencias():
        return sum(a != b for fu, fl in zip(filas_uno, local.filas()) for a, b in zip(fu, fl))

    plt.show(block=False)
    fig.canvas.draw()          # primer dibujo completo: guarda los fondos
    fig.canvas.flush_events()

    t_inicio = time.time()
    t_textos = 0.0
    t_mapas = 0.0
    t_video = 0.0
    t_csv = 0.0
    mapas_sucios = True
    texto_previo = ("", "", "")
    while plt.fignum_exists(fig.number) and not estado["salir"]:
        # Lo que llego del hilo de red
        while True:
            try:
                tipo, p = rx.cola.get_nowait()
            except queue.Empty:
                break
            if tipo == "reinicio":
                print(f"Mapa nuevo: {p}")
                paquetes.clear()
                local.reiniciar()
                filas_uno = None
                pose = None
                ultimo_paquete = None
                comparacion = ""
            elif tipo == "mapa":
                n, c = int(p.get("n") or N), float(p.get("celda") or celda)
                largo = float(p.get("largo") or ROBOT_LARGO_CM)
                ancho = float(p.get("ancho") or ROBOT_ANCHO_CM)
                if n != N or c != celda or largo != local.largo_cm or ancho != local.ancho_cm:
                    N, celda = n, c
                    rehacer_local(N, celda, largo, ancho)
                    ejes(N, celda)
                    pintor.todo()
                # Sin filas (ESP32 recien reiniciado): se conserva lo anterior
                if p.get("filas"):
                    filas_uno = p["filas"]
            else:
                paquetes.append(p)
                local.procesar(p["x"], p["y"], p["dir"], p["front"], p["left"], p["right"])
                pose = (p["x"], p["y"], p["dir"])
                ultimo_paquete = p
                escritor.writerow([f"{time.time():.3f}", p["seq"], p["x"], p["y"], p["dir"],
                                   p["front"], p["left"], p["right"], p.get("ms", "")])
            mapas_sucios = True

        ahora = time.time()
        if mapas_sucios and ahora - t_mapas >= PERIODO_MAPAS_S:
            t_mapas = ahora
            mapas_sucios = False
            img_uno.set_data(filas_a_vista(filas_uno, N) if filas_uno is not None else np.full((N, N), 0.5))
            img_py.set_data(local.vista())
            xs, ys = zip(*local.trayectoria) if local.trayectoria else ([], [])
            for _, _, tray, robot in paneles:
                tray.set_data(xs, ys)
                if pose:
                    robot.set_data([pose[0]], [pose[1]])
                    robot.set_marker(FLECHAS[pose[2]])
                else:
                    robot.set_data([], [])
            pintor.marcar("mapa0", "mapa1")

        # Textos, como mucho 4 veces por segundo
        if ahora - t_textos > 0.25:
            t_textos = ahora
            if ahora - t_csv > 1.0:
                t_csv = ahora
                archivo_csv.flush()
            quieto = ultimo_paquete is not None and ahora - rx.t_paquete > 1.5
            if filas_uno is not None and quieto:
                dif = diferencias()
                comparacion = "Python = Arduino ✓" if dif == 0 else f"Python y Arduino difieren en {dif} celdas"
                if dif and rx.conexion_tardia:
                    comparacion += f" (Python se conecto tarde: empezo en el paquete {rx.primer_seq})"
            elif rx.hay_mapa_uno is False:
                comparacion = "el ESP32 no tiene /mapa"
            if ultimo_paquete:
                q = ultimo_paquete
                t1 = (f"seq {q['seq']}   pose ({q['x']},{q['y']},{NOMBRES_DIR[q['dir']]})   "
                      f"F {q['front']:.1f}   I {q['left']:.1f}   D {q['right']:.1f} cm")
                t2 = (f"recibidos {rx.recibidos}  perdidos {rx.perdidos}  |  {rx.estado}, "
                      f"ultimo dato hace {ahora - rx.t_paquete:.0f} s"
                      + (f"  |  {comparacion}" if comparacion else ""))
            else:
                t1 = f"Esperando telemetria de {rx.base} ..."
                t2 = rx.estado
            partes = []
            if rx.reinicios_esp32:
                veces = "1 vez" if rx.reinicios_esp32 == 1 else f"{rx.reinicios_esp32} veces"
                partes.append(f"el ESP32 se reinicio {veces} (motivo: {rx.motivo_esp32 or '?'}) "
                              f"-> revisen bateria/alimentacion")
            if rx.ultima_orden:
                partes.append(rx.ultima_orden)
            t3 = "   |   ".join(partes)
            if (t1, t2, t3) != texto_previo:
                titulo.set_text(t1)
                subtitulo.set_text(t2)
                aviso.set_text(t3)
                texto_previo = (t1, t2, t3)
                pintor.marcar("textos")

        # Video: solo el cuadro mas nuevo (con la camara oculta se tira)
        if video["cola"] is not None and ahora - t_video >= PERIODO_VIDEO_S:
            cuadro = None
            while True:
                try:
                    cuadro = video["cola"].get_nowait()
                except queue.Empty:
                    break
            if cuadro is not None and camara["on"]:
                t_video = ahora
                if camara["cuadros"] == 0:
                    txt_video.set_visible(False)
                camara["cuadros"] += 1
                h, w = cuadro.shape[:2]
                if img_video.get_array().shape[:2] != (h, w):
                    # Otra resolucion: nuevos limites del eje -> dibujo completo
                    img_video.set_data(cuadro)
                    img_video.set_extent((-0.5, w - 0.5, h - 0.5, -0.5))
                    axv.set_xlim(-0.5, w - 0.5)
                    axv.set_ylim(h - 0.5, -0.5)
                    pintor.todo()
                else:
                    img_video.set_data(cuadro)
                    pintor.marcar("video")

        pintor.pintar()
        fig.canvas.start_event_loop(0.02)
        if args.duracion and time.time() - t_inicio > args.duracion:
            break

    rx.parar.set()
    if video["proc"] is not None:
        video["parar"].set()
        video["proc"].join(timeout=2.0)
        if video["proc"].is_alive():
            video["proc"].terminate()
    archivo_csv.close()
    guardar()
    plt.close(fig)
    print(f"Telemetria en {ruta_csv}  ({rx.recibidos} paquetes, {rx.perdidos} perdidos)")
    if rx.reinicios_esp32:
        print(f"OJO: el ESP32 se reinicio {rx.reinicios_esp32} veces durante la sesion "
              f"(motivo: {rx.motivo_esp32}). Casi siempre es bajo voltaje al mover los motores.")
    if filas_uno is not None:
        print(f"Mapa del Arduino vs reconstruido en Python: {diferencias()} celdas distintas")
        print(filas_a_texto(filas_uno, N, pose))
    else:
        print(local.texto(pose))


if __name__ == "__main__":
    mp.freeze_support()   # Windows
    main()
