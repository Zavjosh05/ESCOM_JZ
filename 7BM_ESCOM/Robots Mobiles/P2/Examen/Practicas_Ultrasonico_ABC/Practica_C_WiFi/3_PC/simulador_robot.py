#!/usr/bin/env python3
"""
Robot y ESP32 simulados para probar mapa_wifi.py sin el robot.

    python simulador_robot.py
    python mapa_wifi.py --ip 127.0.0.1 --puerto 8082

Opciones: --error-giro 3 (grados por giro), --rapido (sin pausas),
          --reinicio-esp32 15 (el "ESP32" se reinicia cada 15 s explorando, como
          con bajo voltaje: 3 s sin red, pierde su historial y su mapa)
"""
import argparse
import base64
import hashlib
import io
import json
import math
import random
import select
import struct
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

from mapa_logica import CELDA_CM, DX, DY, UMBRAL_OCUPADO, Mapa

# Salon (cm). El robot arranca en (0, 0) mirando al norte, celda (10,10).
CAJAS = [
    (-150, -130, 170, 190),   # paredes
    (-65, 30, -45, 150),      # pasillo de mesas
    (45, 30, 65, 150),
    (-130, -90, -60, -70),    # mesa
    (110, -40, 130, -20),     # silla
]
SEGMENTOS = []
for x1, y1, x2, y2 in CAJAS:
    SEGMENTOS += [(x1, y1, x2, y1), (x2, y1, x2, y2), (x2, y2, x1, y2), (x1, y2, x1, y1)]

# Sensores: (adelante, izquierda, angulo) respecto al robot
SENSORES = {"frente": (10, 0, 0.0), "izquierda": (0, 7, math.pi / 2), "derecha": (0, -7, -math.pi / 2)}

DIST_LIBRE_PASO_CM = 32.0
MAX_PASOS = 150


def rayo(ox, oy, ang):
    dx, dy = math.cos(ang), math.sin(ang)
    mejor = 1e9
    for x1, y1, x2, y2 in SEGMENTOS:
        ex, ey = x2 - x1, y2 - y1
        den = dx * ey - dy * ex
        if abs(den) < 1e-9:
            continue
        t = ((x1 - ox) * ey - (y1 - oy) * ex) / den
        u = ((x1 - ox) * dy - (y1 - oy) * dx) / den
        if t > 0 and 0 <= u <= 1 and t < mejor:
            nn = math.hypot(ex, ey)
            if abs(dx * -ey + dy * ex) / nn < math.cos(math.radians(40)):
                continue  # demasiado oblicuo
            mejor = t
    return mejor


class RobotSimulado:
    def __init__(self, error_giro, rapido, reinicio_esp32=0.0):
        self.error_giro = error_giro
        self.reinicio_esp32 = reinicio_esp32
        self.pausa = 0.0 if rapido else 0.4
        self.lock = threading.Lock()
        self.ordenes = []
        self.explorando = False
        # ESP32
        self.historial = []
        self.ultima = None
        self.mapa_version = 0
        self.mapa_id = 1
        self.seq = 0
        self.boot = random.randint(1, 2**31 - 1)
        self.t_boot = time.time()
        self.esp_apagado_hasta = 0.0
        self.esp_filas = None
        self.reiniciar()

    # UNO
    def reiniciar(self):
        self.x, self.y, self.th = 0.0, 0.0, math.pi / 2  # pose real
        self.cx, self.cy, self.dir = 10, 10, 0            # pose que cree el robot
        self.mapa = Mapa()
        self.pasos = 0
        with self.lock:
            self.mapa_id += 1
            self.historial = []
            self.ultima = None
            self.esp_filas = self.mapa.filas()
            self.mapa_version += 1

    def reiniciar_esp32(self):
        """Como un brownout: el UNO sigue, el ESP32 pierde todo y tarda en volver."""
        print("[sim] el ESP32 se reinicia (simulado)")
        with self.lock:
            self.boot = random.randint(1, 2**31 - 1)
            self.t_boot = time.time()
            self.esp_apagado_hasta = time.time() + 3.0
            self.historial = []
            self.ultima = None
            self.mapa_id = 1
            self.esp_filas = ["?" * self.mapa.n] * self.mapa.n
            self.mapa_version += 1
            self.esp_pedir_mapa = True

    def mandar_mapa_completo(self):
        """Orden I: el UNO manda N y todas sus filas."""
        with self.lock:
            self.esp_filas = self.mapa.filas()
            self.mapa_version += 1

    def medir(self, nombre):
        fx, fy, a = SENSORES[nombre]
        ox = self.x + fx * math.cos(self.th) - fy * math.sin(self.th)
        oy = self.y + fx * math.sin(self.th) + fy * math.cos(self.th)
        d = min(rayo(ox, oy, self.th + a + math.radians(k * 3)) for k in range(-5, 6))
        if random.random() < 0.02:
            d *= 1.5 + 2 * random.random()  # rebote
        d += random.gauss(0, 0.5)
        if d > 420 or d < 2:
            return -1.0
        return d

    def observar(self):
        lecturas = {}
        for s in SENSORES:
            v = [self.medir(s) for _ in range(5)]
            validos = sorted(x for x in v if x >= 2)
            lecturas[s] = round(validos[len(validos) // 2], 1) if 2 * len(validos) >= len(v) else -1.0
        f, i, d = lecturas["frente"], lecturas["izquierda"], lecturas["derecha"]
        self.mapa.procesar(self.cx, self.cy, self.dir, f, i, d)
        # telemetria hacia el "ESP32"
        self.seq += 1
        p = {"seq": self.seq, "x": self.cx, "y": self.cy, "dir": self.dir,
             "front": f, "left": i, "right": d, "ms": int(time.time() * 1000) % 10**9}
        with self.lock:
            self.ultima = p
            self.historial = (self.historial + [p])[-64:]
            pedir = getattr(self, "esp_pedir_mapa", False)
            self.esp_pedir_mapa = False
            if not pedir:
                # el UNO manda las filas que cambiaron (aqui: todas)
                self.esp_filas = self.mapa.filas()
                self.mapa_version += 1
        if pedir:
            # el ESP32 recien arrancado le pide al UNO su mapa (%I#)
            self.mandar_mapa_completo()
        return f, i, d

    def avanzar(self):
        nx, ny = self.cx + DX[self.dir], self.cy + DY[self.dir]
        if not self.mapa.dentro(nx, ny):
            return
        recorrido = 0.0
        while recorrido < CELDA_CM:
            if rayo(self.x + 10 * math.cos(self.th), self.y + 10 * math.sin(self.th), self.th) < 12:
                break  # vigilancia frontal
            self.x += math.cos(self.th)
            self.y += math.sin(self.th)
            recorrido += 1
        if recorrido >= CELDA_CM / 2:
            self.cx, self.cy = nx, ny
            self.mapa.registrar_visita(nx, ny)

    def girar(self, derecha):
        signo = -1 if derecha else 1
        self.th += signo * math.radians(90 + random.gauss(0, self.error_giro))
        self.dir = (self.dir + (1 if derecha else 3)) % 4

    def elegir(self, f, i, d):
        giro = [0, 3, 1, 2]
        costo = [0, 3, 3, 8]
        lect = [f, i, d]
        mejor, puntaje_min = None, 1e9
        for k in range(4):
            g = (self.dir + giro[k]) % 4
            nx, ny = self.cx + DX[g], self.cy + DY[g]
            if not self.mapa.dentro(nx, ny) or self.mapa.evidencia[ny, nx] >= UMBRAL_OCUPADO:
                continue
            if k < 3:
                if 2 <= lect[k] <= 400 and lect[k] < DIST_LIBRE_PASO_CM:
                    continue
            elif self.mapa.visitas[ny, nx] == 0:
                continue
            desc = sum(1 for q in range(4)
                       if self.mapa.dentro(nx + DX[q], ny + DY[q])
                       and self.mapa.simbolo(self.mapa.evidencia[ny + DY[q], nx + DX[q]]) == "?")
            puntaje = self.mapa.visitas[ny, nx] * 10 + costo[k] - desc
            if puntaje < puntaje_min:
                mejor, puntaje_min = k, puntaje
        return mejor

    def ejecutar(self, accion):
        if accion == 0:
            self.avanzar()
        elif accion == 1:
            self.girar(False)
        elif accion == 2:
            self.girar(True)
        elif accion == 3:
            self.girar(True)
            self.girar(True)

    def bucle(self):
        while True:
            with self.lock:
                orden = self.ordenes.pop(0) if self.ordenes else None
            if orden:
                letra = orden[0]
                print(f"[sim] orden {orden}")
                if letra == "G":
                    self.explorando = True
                elif letra == "S":
                    self.explorando = False
                elif letra == "Z" and not self.explorando:
                    self.reiniciar()
                elif letra == "I":
                    self.mandar_mapa_completo()
                elif letra == "M" and not self.explorando:
                    self.observar()
                elif letra in "FLRB" and not self.explorando:
                    self.ejecutar("FLRB".index(letra))
                    self.observar()
            if (self.explorando and self.reinicio_esp32 > 0
                    and time.time() - self.t_boot > self.reinicio_esp32):
                self.reiniciar_esp32()
            if self.explorando:
                f, i, d = self.observar()
                a = self.elegir(f, i, d)
                if a is None or self.pasos >= MAX_PASOS:
                    self.explorando = False
                    print("[sim] exploracion terminada")
                else:
                    self.ejecutar(a)
                    self.pasos += 1
                time.sleep(self.pausa)
            else:
                time.sleep(0.05)


# Video por WebSocket (como ws_stream.cpp): cuadros JPEG, "pausa=1/0" por
# cliente, y S al robot cuando se va el ultimo cliente
ws_clientes = {"n": 0}
ws_lock = threading.Lock()


def cuadro_jpeg(robot, k):
    from PIL import Image, ImageDraw   # opcional: sin Pillow no hay video
    img = Image.new("RGB", (320, 240), (20 + (k * 3) % 60, 30, 45))
    d = ImageDraw.Draw(img)
    d.rectangle([0, 200, 320, 240], fill=(60, 60, 70))
    d.text((10, 10), f"camara simulada  cuadro {k}", fill=(230, 230, 230))
    d.text((10, 30), f"pose ({robot.cx},{robot.cy},{'NESO'[robot.dir]})", fill=(255, 200, 80))
    b = io.BytesIO()
    img.save(b, "JPEG", quality=70)
    return b.getvalue()


def ws_leer_trama(sock):
    """Una trama del cliente (siempre enmascarada). Devuelve (opcode, datos)."""
    def leer(n):
        datos = b""
        while len(datos) < n:
            parte = sock.recv(n - len(datos))
            if not parte:
                raise ConnectionError("cerrado")
            datos += parte
        return datos
    b0, b1 = leer(2)
    n = b1 & 0x7F
    if n == 126:
        n = struct.unpack(">H", leer(2))[0]
    elif n == 127:
        n = struct.unpack(">Q", leer(8))[0]
    mascara = leer(4) if b1 & 0x80 else bytes(4)
    datos = bytes(c ^ mascara[i % 4] for i, c in enumerate(leer(n)))
    return b0 & 0x0F, datos


def ws_trama(opcode, datos):
    n = len(datos)
    if n < 126:
        cab = struct.pack(">BB", 0x80 | opcode, n)
    elif n < 65536:
        cab = struct.pack(">BBH", 0x80 | opcode, 126, n)
    else:
        cab = struct.pack(">BBQ", 0x80 | opcode, 127, n)
    return cab + datos


def atender_ws(handler, robot):
    clave = handler.headers.get("Sec-WebSocket-Key", "")
    acepta = base64.b64encode(hashlib.sha1((clave + "258EAFA5-E914-47DA-95CA-C5AB0DC85B11").encode()).digest())
    handler.send_response(101)
    handler.send_header("Upgrade", "websocket")
    handler.send_header("Connection", "Upgrade")
    handler.send_header("Sec-WebSocket-Accept", acepta.decode())
    handler.end_headers()
    handler.wfile.flush()
    handler.close_connection = True
    sock = handler.connection
    with ws_lock:
        ws_clientes["n"] += 1
    print(f"[sim] WS: {ws_clientes['n']} cliente(s) de video")
    pausado, k = False, 0
    try:
        while True:
            # mensajes del cliente sin bloquear el envio
            while select.select([sock], [], [], 0)[0]:
                op, datos = ws_leer_trama(sock)
                if op == 8:
                    raise ConnectionError("cerrado por el cliente")
                texto = datos.decode(errors="replace")
                if texto.startswith("pausa="):
                    pausado = texto != "pausa=0"
                    print(f"[sim] WS: video {'en pausa' if pausado else 'reanudado'}")
            if not pausado:
                sock.sendall(ws_trama(2, cuadro_jpeg(robot, k)))
                k += 1
            time.sleep(0.1)
    except (OSError, ConnectionError):
        pass
    finally:
        with ws_lock:
            ws_clientes["n"] -= 1
            quedan = ws_clientes["n"]
        print(f"[sim] WS: {quedan} cliente(s) de video")
        if quedan == 0:
            with robot.lock:
                robot.ordenes.append("S")   # igual que el ESP32: sin clientes -> alto
            print("[sim] WS: sin clientes -> robot detenido")


# ESP32
def crear_handler(robot):
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def responder(self, obj, codigo=200):
            cuerpo = json.dumps(obj).encode()
            self.send_response(codigo)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(cuerpo)))
            self.send_header("Access-Control-Allow-Origin", "*")
            self.end_headers()
            self.wfile.write(cuerpo)

        def do_GET(self):
            if time.time() < robot.esp_apagado_hasta:
                self.close_connection = True   # "ESP32" reiniciandose: sin respuesta
                return
            u = urlparse(self.path)
            q = parse_qs(u.query)
            if u.path == "/ws" and self.headers.get("Upgrade", "").lower() == "websocket":
                atender_ws(self, robot)
            elif u.path == "/telemetry":
                with robot.lock:
                    p = dict(robot.ultima) if robot.ultima else {"seq": -1}
                    p["mapa"] = robot.mapa_id
                self.responder(p)
            elif u.path == "/historial":
                desde = int(q.get("desde", ["-1"])[0])
                with robot.lock:
                    paq = [p for p in robot.historial if p["seq"] > desde]
                    r = {"mapa": robot.mapa_id, "ultimo": robot.ultima["seq"] if robot.ultima else -1,
                         "malas": 0, "mv": robot.mapa_version, "boot": robot.boot,
                         "up": int(time.time() - robot.t_boot), "rst": "BROWNOUT (simulado)",
                         "paquetes": paq}
                self.responder(r)
            elif u.path == "/mapa":
                with robot.lock:
                    m = robot.mapa
                    r = {"version": robot.mapa_version, "mapa": robot.mapa_id, "boot": robot.boot, "n": m.n,
                         "celda": m.celda_cm, "largo": m.largo_cm, "ancho": m.ancho_cm,
                         "filas": list(robot.esp_filas)}
                self.responder(r)
            elif u.path == "/cmd":
                c = q.get("c", [""])[0].upper()
                if not c or c[0] not in "GSMFLRBZI":
                    self.responder({"ok": False}, 400)
                    return
                with robot.lock:
                    robot.ordenes.append(c)
                self.responder({"ok": True})
            else:
                self.responder({"error": "no existe"}, 404)

        def log_message(self, *a):
            pass

    return Handler


def main():
    ap = argparse.ArgumentParser(description="Robot + ESP32 simulados para probar mapa_wifi.py")
    ap.add_argument("--puerto", type=int, default=8082)
    ap.add_argument("--error-giro", type=float, default=1.0, help="desviacion de cada giro (grados)")
    ap.add_argument("--rapido", action="store_true")
    ap.add_argument("--explorar", action="store_true", help="empezar a explorar sin esperar la orden g")
    ap.add_argument("--reinicio-esp32", type=float, default=0.0,
                    help="reiniciar el ESP32 simulado cada N s mientras explora (0 = nunca)")
    args = ap.parse_args()

    robot = RobotSimulado(args.error_giro, args.rapido, args.reinicio_esp32)
    robot.explorando = args.explorar
    threading.Thread(target=robot.bucle, daemon=True).start()
    srv = ThreadingHTTPServer(("127.0.0.1", args.puerto), crear_handler(robot))
    print(f"Simulador listo: http://127.0.0.1:{args.puerto}/telemetry")
    print(f"Ahora corre:  python mapa_wifi.py --ip 127.0.0.1 --puerto {args.puerto}")
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
