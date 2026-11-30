"""
Vision del robot real: video del ESP32-CAM (WebSocket :82) -> estaciones ArUco (+ YOLO).

Vision.capturar() regresa lo mismo que RobotSim.camara(), asi mision.py no cambia:
    [dict(clase="ancla:M1", cx, ancho, conf, pose=dict(yaw, lat, dist), ...),
     dict(clase="mochila", cx, ancho, conf), ...]

Siempre espera un cuadro NUEVO (posterior a la llamada anterior), como pide el apunte
(p. 32: "aceptar unicamente cuadros nuevos"); un cuadro viejo no se usa.

    python vision.py --ip <IP> --camara ../datos/camara.json        (ver en vivo la pose de las estaciones)
    python vision.py --imagen foto.png --camara ../datos/camara.json
    python vision.py ... --yolo best.pt                              (agrega los objetos; requiere ultralytics)

Requiere OpenCV >= 4.7 y numpy; el video, websocket-client (pip install websocket-client).
"""

import argparse
import threading
import time

import cv2
import numpy as np

from aruco_pose import LADO_CM, SEPARACION_CM, DetectorAnclas, cargar_camara


class FuenteVideoWS:
    """Recibe JPEG por ws://IP:82/ws en un hilo y guarda solo el cuadro mas nuevo."""

    def __init__(self, ip, puerto=82, framesize=5):
        self.url = "ws://%s:%d/ws" % (ip, puerto)
        self.framesize = framesize            # 5 = QVGA 320x240 (como en la P2)
        self.img, self.seq, self.t = None, 0, 0.0
        self.cond = threading.Condition()
        self.vivo = True
        threading.Thread(target=self._recibir, daemon=True).start()

    def _recibir(self):
        try:
            import websocket                  # websocket-client
        except ImportError:
            raise SystemExit("Falta websocket-client:  pip install websocket-client")
        while self.vivo:
            ws = None
            try:
                ws = websocket.create_connection(self.url, timeout=5)
                ws.settimeout(0.5)
                ws.send("framesize=%d" % self.framesize)
                t_ping = time.time()
                while self.vivo:
                    try:
                        op, data = ws.recv_data()
                    except websocket.WebSocketTimeoutException:
                        op, data = None, None
                    if op == 2:
                        img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
                        if img is not None:
                            with self.cond:
                                self.img, self.seq, self.t = img, self.seq + 1, time.time()
                                self.cond.notify_all()
                    elif op == 8:
                        break
                    if time.time() - t_ping > 1.0:
                        ws.send("ping")
                        t_ping = time.time()
            except Exception:
                time.sleep(1.0)
            finally:
                if ws is not None:            # el ESP32 solo tiene 4 sockets: cerrar siempre
                    try:
                        ws.close(timeout=0.5)
                    except Exception:
                        pass

    def nuevo(self, desde_seq, timeout=1.5):
        """Primer cuadro con seq > desde_seq (o (None, desde_seq) si vence el tiempo)."""
        fin = time.time() + timeout
        with self.cond:
            while self.seq <= desde_seq:
                restante = fin - time.time()
                if restante <= 0:
                    return None, desde_seq
                self.cond.wait(restante)
            return self.img.copy(), self.seq

    def ultimo(self, timeout=1.5):
        return self.nuevo(self.seq - 1 if self.seq else 0, timeout)

    def cerrar(self):
        self.vivo = False


class FuenteImagenes:
    """Imagenes ya cargadas (pruebas / fotos sueltas): cada llamada da la siguiente."""

    def __init__(self, imagenes):
        self.imgs, self.seq = list(imagenes), 0

    def nuevo(self, desde_seq, timeout=0):
        if self.seq >= len(self.imgs):
            return None, desde_seq
        self.seq += 1
        return self.imgs[self.seq - 1], self.seq

    def cerrar(self):
        pass


class DetectorYOLO:
    """Detecciones de objetos con pesos Ultralytics (apunte p. 29). No probado aqui:
    ultralytics no esta instalado en esta PC."""

    def __init__(self, pesos, conf=0.5, imgsz=320):
        from ultralytics import YOLO
        self.modelo, self.conf, self.imgsz = YOLO(pesos), conf, imgsz

    def detectar(self, img):
        r = self.modelo(img, conf=self.conf, imgsz=self.imgsz, verbose=False)[0]
        salida = []
        for box in r.boxes:
            x1, y1, x2, y2 = box.xyxy[0].tolist()
            salida.append(dict(clase=r.names[int(box.cls[0])], cx=(x1 + x2) / 2, ancho=x2 - x1,
                               alto=y2 - y1, conf=float(box.conf[0])))
        return salida


class Vision:
    def __init__(self, fuente, camara_json=None, lado_cm=LADO_CM, separacion_cm=SEPARACION_CM,
                 yolo=None, guardar=None):
        self.fuente = fuente
        self.anclas = None
        if camara_json:
            K, dist, self.tam_cal = cargar_camara(camara_json)
            self.anclas = DetectorAnclas(K, dist, lado_cm, separacion_cm)
        else:
            print("Aviso: sin camara.json no se calcula la pose de las estaciones (solo YOLO)")
        self.yolo = yolo
        self.guardar = guardar                 # carpeta para guardar cada cuadro usado (evidencia)
        self.seq = 0
        self.sin_cuadro = 0

    def capturar(self, W=320, hfov=60.0):
        img, seq = self.fuente.nuevo(self.seq)
        if img is None:
            self.sin_cuadro += 1
            return []
        self.seq = seq
        dets = []
        if self.anclas is not None:
            if (img.shape[1], img.shape[0]) != tuple(self.tam_cal):
                raise ValueError("El video es %dx%d pero la camara se calibro a %dx%d" % (
                    img.shape[1], img.shape[0], *self.tam_cal))
            dets += self.anclas.detectar(img)
        if self.yolo is not None:
            dets += self.yolo.detectar(img)
        escala = W / img.shape[1]              # la mision trabaja con W pixeles de ancho
        for d in dets:
            d["cx"] *= escala
            d["ancho"] *= escala
        if self.guardar:
            cv2.imwrite("%s/cuadro_%05d.jpg" % (self.guardar, seq), img)
        return dets


def dibujar(img, dets):
    vista = img.copy()
    for i, d in enumerate(dets):
        color = (0, 200, 0) if d["clase"].startswith("ancla:") else (0, 140, 255)
        cv2.line(vista, (int(d["cx"]), 0), (int(d["cx"]), vista.shape[0]), color, 1)
        t = d["clase"]
        if "pose" in d:
            p = d["pose"]
            t += " yaw %.1f lat %.1f dist %.1f (%d ArUco)" % (p["yaw"], p["lat"], p["dist"], d["n_marcadores"])
        cv2.putText(vista, t, (4, 14 + 14 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.38, color, 1, cv2.LINE_AA)
    return vista


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ip")
    ap.add_argument("--imagen")
    ap.add_argument("--camara", default="../datos/camara.json")
    ap.add_argument("--yolo")
    ap.add_argument("--lado", type=float, default=LADO_CM)
    ap.add_argument("--separacion", type=float, default=SEPARACION_CM)
    a = ap.parse_args()
    yolo = DetectorYOLO(a.yolo) if a.yolo else None
    if a.imagen:
        v = Vision(FuenteImagenes([cv2.imread(a.imagen)]), a.camara, a.lado, a.separacion, yolo)
        for d in v.capturar(cv2.imread(a.imagen).shape[1]):
            print(d)
        return
    if not a.ip:
        ap.error("indique --ip o --imagen")
    fuente = FuenteVideoWS(a.ip)
    v = Vision(fuente, a.camara, a.lado, a.separacion, yolo)
    print("q para salir")
    while True:
        dets = v.capturar()
        img = fuente.img
        if img is not None:
            cv2.imshow("vision", cv2.resize(dibujar(img, dets), None, fx=2, fy=2))
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break
    fuente.cerrar()


if __name__ == "__main__":
    main()
