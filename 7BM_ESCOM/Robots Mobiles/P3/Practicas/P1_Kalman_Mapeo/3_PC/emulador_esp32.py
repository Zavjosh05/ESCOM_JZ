"""
Emulador del ESP32 (puerto 83) + UNO (Robot_Mapeo) sobre el simulador.

Sirve para probar robot_link.py y mision.py con el PROTOCOLO REAL (HTTP,
/consola y /enviar, lineas K/E/H) sin el robot:

    python emulador_esp32.py --semilla 3                       (terminal 1)
    python mision.py --ip 127.0.0.1 --puerto 8083 --ficha ../datos/emulador/anclas.json --vision-emulada   (terminal 2)

Imita la semantica del firmware: cada orden ejecuta la primitiva en RobotSim y
publica las muestras K (con el Kalman escalar) y una linea E final. Ademas tiene
/camara_sim (detecciones del simulador) para no depender de la vision real.
"""

import argparse
import json
import os
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

from filtros import KalmanEscalar
from simulador import Mundo, RobotSim


class UnoEmulado:
    def __init__(self, robot):
        self.r = robot
        self.lineas = []            # (id, texto)
        self.lock = threading.Lock()
        self.seq = 0
        self.filtros = {s: KalmanEscalar(1.0, 4.0) for s in "FID"}
        self.cola = []
        self.cv = threading.Condition()
        self.emitir("E,%d,%d,-,INICIO,1.1" % (self._seq(), self.r.t_ms))
        threading.Thread(target=self._trabajar, daemon=True).start()

    def _seq(self):
        self.seq += 1
        return self.seq

    def emitir(self, texto):
        with self.lock:
            nid = (self.lineas[-1][0] + 1) if self.lineas else 1
            self.lineas.append((nid, texto))
            if len(self.lineas) > 300:          # mismo anillo que el ESP32
                self.lineas.pop(0)

    def k(self, t, s, z, v):
        f = self.filtros[s]
        f.paso(z, v)
        self.emitir("K,%d,%d,%s,%.1f,%d,%.2f,%.3f,%.4f,0,0" % (self._seq(), t, s, z, v,
                                                              f.x_est if f.listo else 0, f.P_est if f.listo else 0, f.K))

    def e(self, orden, res, dato):
        self.emitir("E,%d,%d,%s,%s,%.2f" % (self._seq(), self.r.t_ms, orden, res, dato))

    def recibir(self, orden):
        with self.cv:
            self.cola.append(orden.upper())
            self.cv.notify()

    def _trabajar(self):
        while True:
            with self.cv:
                while not self.cola:
                    self.cv.wait()
                o = self.cola.pop(0)
            try:
                self._ejecutar(o)
            except Exception as ex:          # nunca tumbar el emulador
                self.e(o, "error", 0)
                print("error ejecutando", o, ex)

    def _ejecutar(self, o):
        r, c = self.r, o[0]
        if c == "O":
            for (t, s, z, v) in r.observar(max(1, int(o[1:] or 1))):
                self.k(t, s, z, v)
            self.e(o, "ok", int(o[1:] or 1))
        elif c == "A":
            res, frac = r.avanzar_bloque(o[1:] != "0")
            if res != "ok":
                self.emitir("E,%d,%d,-,PELIGRO,%.1f" % (self._seq(), r.t_ms, 9.0))
            self.e(o, res, frac)
        elif c == "G":
            r.girar(o[1])
            for f in self.filtros.values():
                f.reiniciar()
            self.e(o, "ok", 0)
        elif c == "T":
            r.giro_corto(float(o[1:]))
            for f in self.filtros.values():
                f.reiniciar()
            self.e(o, "ok", 0)
        elif c == "M":
            res, cm = r.avanzar_cm(float(o[1:]))
            self.e(o, res, cm)
        elif c == "H":
            res, z = r.acercar_a(float(o[1:]))
            self.e(o, res, z or 0)
        elif c in "PZSV":
            self.e(o, "ok", 0)
        else:
            self.e(o, "error", 0)


def servidor(uno, robot, puerto):
    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def _json(self, obj):
            b = json.dumps(obj).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(b)))
            self.end_headers()
            self.wfile.write(b)

        def do_GET(self):
            u = urlparse(self.path)
            q = {k: v[0] for k, v in parse_qs(u.query).items()}
            if u.path == "/consola":
                desde = int(q.get("desde", -1))
                with uno.lock:
                    ultimo = uno.lineas[-1][0] if uno.lineas else 0
                    lineas = [dict(id=i, t=t) for i, t in uno.lineas if i > desde]
                self._json(dict(ultimo=ultimo, lineas=lineas))
            elif u.path == "/enviar":
                uno.recibir(q.get("t", ""))
                self._json(dict(ok=True))
            elif u.path == "/camara_sim":
                self._json(robot.camara(int(q.get("W", 320)), float(q.get("hfov", 60))))
            else:
                self.send_response(404)
                self.end_headers()

    srv = ThreadingHTTPServer(("127.0.0.1", puerto), H)
    print("Emulador ESP32+UNO en http://127.0.0.1:%d  (/consola /enviar /camara_sim)" % puerto)
    srv.serve_forever()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--semilla", type=int, default=1)
    ap.add_argument("--puerto", type=int, default=8083)
    ap.add_argument("--salida", default="../datos/emulador")
    a = ap.parse_args()
    mundo = Mundo(semilla=a.semilla)
    robot = RobotSim(mundo, semilla=a.semilla + 100)
    os.makedirs(a.salida, exist_ok=True)
    with open(os.path.join(a.salida, "anclas.json"), "w", encoding="utf-8") as f:
        json.dump(mundo.ficha_anclas(), f, indent=2)
    with open(os.path.join(a.salida, "verdad.json"), "w", encoding="utf-8") as f:
        json.dump(dict(objetos=mundo.objetos, semilla=a.semilla), f, indent=2)
    print("Ficha de anclas en %s/anclas.json; objetos reales (solo para evaluar) en verdad.json" % a.salida)
    servidor(UnoEmulado(robot), robot, a.puerto)


if __name__ == "__main__":
    main()
