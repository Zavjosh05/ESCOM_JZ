"""
Enlace con el robot real: PC <-> ESP32-CAM (puerto 83) <-> UNO (Robot_Mapeo).

RobotReal tiene la MISMA interfaz que simulador.RobotSim, asi mision.py corre
igual en el simulador y en el robot:

    observar(rondas) -> [(t_ms, sensor, z, valida), ...]
    avanzar_bloque(seguir_pared=True) -> ("ok", 1.0) | ("cancelado", fraccion)
    girar("L" | "R" | "U")      giro_corto(grados)
    avanzar_cm(cm) -> (resultado, cm)     acercar_a(cm) -> (resultado, z)
    camara(W, hfov) -> [dict(clase, cx, conf, ancho[, pose])]

Protocolo en ../PROTOCOLO.md. Solo usa la biblioteca estandar (urllib).
"""

import json
import threading
import time
import urllib.parse
import urllib.request
from collections import deque


class ErrorRobot(Exception):
    pass


class EnlaceESP32:
    """Manda ordenes por /enviar y lee las lineas del UNO por /consola (en un hilo)."""

    def __init__(self, ip, puerto=83, periodo=0.08, registro=None):
        self.base = "http://%s:%d" % (ip, puerto)
        self.periodo = periodo
        self.desde = -1
        self.cola = deque()
        self.cond = threading.Condition()
        self.registro = registro            # archivo donde guardar TODAS las lineas crudas
        self.vivo = True
        self.listo = False                  # la primera lectura solo fija 'desde' (descarta lo viejo)
        self.errores_red = 0
        self.hilo = threading.Thread(target=self._leer, daemon=True)
        self.hilo.start()

    def _get(self, ruta, timeout=2.0):
        with urllib.request.urlopen(self.base + ruta, timeout=timeout) as r:
            return json.loads(r.read().decode("utf-8", "replace"))

    def _leer(self):
        while self.vivo:
            try:
                datos = self._get("/consola?desde=%d" % self.desde)
                ultimo = int(datos.get("ultimo", -1))
                if ultimo < self.desde:          # el ESP32 se reinicio: su contador volvio a empezar
                    self.desde = -1
                    continue
                nuevas = datos.get("lineas", [])
                if not self.listo:
                    self.desde, self.listo = ultimo, True
                    continue
                if nuevas:
                    with self.cond:
                        for l in nuevas:
                            self.desde = max(self.desde, int(l["id"]))
                            self.cola.append(l["t"])
                            if self.registro:
                                self.registro.write(l["t"] + "\n")
                        self.cond.notify_all()
            except Exception:
                self.errores_red += 1
            time.sleep(self.periodo)

    def enviar(self, orden, intentos=3):
        q = "/enviar?t=" + urllib.parse.quote(orden)
        for i in range(intentos):
            try:
                if self._get(q).get("ok"):
                    return True
            except Exception:
                time.sleep(0.2 * (i + 1))
        raise ErrorRobot("no se pudo enviar %s al ESP32" % orden)

    def siguiente(self, timeout):
        """Siguiente linea del UNO (o None si vence el tiempo)."""
        fin = time.time() + timeout
        with self.cond:
            while not self.cola:
                restante = fin - time.time()
                if restante <= 0:
                    return None
                self.cond.wait(restante)
            return self.cola.popleft()

    def vaciar(self):
        with self.cond:
            self.cola.clear()

    def esperar_listo(self, timeout=5.0):
        fin = time.time() + timeout
        while not self.listo and time.time() < fin:
            time.sleep(0.05)
        if not self.listo:
            raise ErrorRobot("no hay respuesta de %s/consola (IP, puerto 83, hotspot?)" % self.base)

    def cerrar(self):
        self.vivo = False


def parsear(linea):
    """'K,...' -> ('K', dict); 'E,...' -> ('E', dict); otras -> (tipo, texto)."""
    p = linea.strip().split(",")
    if p[0] == "K" and len(p) >= 11:
        return "K", dict(seq=int(p[1]), t=int(p[2]), sensor=p[3], z=float(p[4]), valida=p[5] == "1",
                         x=float(p[6]), P=float(p[7]), K=float(p[8]), pwmL=int(p[9]), pwmR=int(p[10]))
    if p[0] == "E" and len(p) >= 6:
        return "E", dict(seq=int(p[1]), t=int(p[2]), orden=p[3], resultado=p[4], dato=float(p[5]))
    if p[0] == "H" and len(p) >= 3:
        return "H", dict(t=int(p[1]), estado=p[2])
    return "#", linea


class VisionNula:
    """Hasta que exista vision.py (YOLO + ArUco sobre el video del puerto 82)."""

    avisado = False

    def capturar(self, W=320, hfov=60.0):
        if not VisionNula.avisado:
            print("Aviso: sin vision (camara() regresa []): la mision solo usa ultrasonido")
            VisionNula.avisado = True
        return []


class RobotReal:
    TIEMPO_MAX = {"A": 4.0, "G": 4.0, "T": 3.0, "M": 4.0, "H": 12.0, "O": 6.0}

    def __init__(self, enlace, vision=None, parametros=None, bitacora_k=None):
        self.e = enlace
        self.vision = vision or VisionNula()
        self.t_ms = 0
        self.contactos = 0              # solo lo mide el simulador
        self.peligros = 0
        self.bitacora_k = bitacora_k    # callable(dict) para guardar cada muestra K
        self.reinicios_uno = 0
        if parametros:
            self.configurar(parametros)

    # ------------------------------------------------------------ ordenes
    def _orden(self, orden, timeout=None):
        """Manda una orden y espera su linea E. Regresa (E, [muestras K])."""
        orden = orden.upper()
        timeout = timeout or self.TIEMPO_MAX.get(orden[0], 3.0)
        self.e.vaciar()                     # lo que quedo de antes (latidos) no cuenta
        self.e.enviar(orden)
        muestras, fin = [], time.time() + timeout
        while time.time() < fin:
            linea = self.e.siguiente(fin - time.time())
            if linea is None:
                break
            tipo, d = parsear(linea)
            if tipo == "K":
                muestras.append(d)
                self.t_ms = d["t"]
                if self.bitacora_k:
                    self.bitacora_k(d)
            elif tipo == "E":
                self.t_ms = d["t"]
                if d["resultado"] == "PELIGRO":
                    self.peligros += 1
                elif d["resultado"] == "INICIO":
                    self.reinicios_uno += 1
                    raise ErrorRobot("el UNO se reinicio (bateria o brownout); la pose ya no es confiable")
                elif d["orden"] == orden:
                    return d, muestras
        self.e.enviar("S")
        raise ErrorRobot("sin respuesta del UNO a %s en %.1f s" % (orden, timeout))

    def configurar(self, parametros):
        for nombre, valor in parametros.items():
            d, _ = self._orden("P%s%g" % (nombre.upper(), valor))
            if d["resultado"] != "ok":
                raise ErrorRobot("parametro rechazado: %s=%s" % (nombre, valor))

    def alto(self):
        try:
            self.e.enviar("S")
        except ErrorRobot:
            pass

    # ------------------------------------------------------------ interfaz de RobotSim
    def observar(self, rondas=3):
        _, ks = self._orden("O%d" % rondas)
        return [(k["t"], k["sensor"], k["z"], k["valida"]) for k in ks]

    def avanzar_bloque(self, seguir_pared=True):
        d, _ = self._orden("A3" if seguir_pared else "A0")
        if d["resultado"] == "ok":
            return "ok", 1.0
        return "cancelado", d["dato"] if d["resultado"] == "cancelado" else 0.0

    def girar(self, sentido):
        d, _ = self._orden("G" + sentido)
        return d["resultado"]

    def giro_corto(self, grados):
        grados = max(-120.0, min(120.0, grados))
        d, _ = self._orden("T%.1f" % grados)
        return d["resultado"]

    def avanzar_cm(self, cm):
        cm = max(-60.0, min(60.0, cm))
        d, _ = self._orden("M%.1f" % cm)
        return d["resultado"], d["dato"]

    def acercar_a(self, cm):
        d, _ = self._orden("H%.1f" % cm)
        if d["resultado"] == "ok":
            return "ok", d["dato"]
        return d["resultado"], (d["dato"] if d["dato"] > 0 else None)

    def camara(self, W=320, hfov_deg=60.0):
        return self.vision.capturar(W, hfov_deg)


class VisionEmulada:
    """Detecciones del emulador (emulador_esp32.py): para probar sin camara."""

    def __init__(self, ip, puerto):
        self.url = "http://%s:%d/camara_sim" % (ip, puerto)

    def capturar(self, W=320, hfov=60.0):
        with urllib.request.urlopen("%s?W=%d&hfov=%g" % (self.url, W, hfov), timeout=2) as r:
            return json.loads(r.read().decode())
