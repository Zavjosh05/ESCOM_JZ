"""
Deteccion de las estaciones M1..M3 con ArUco y su pose (apunte pp. 22 y 37-39).

Cada estacion es UNA hoja (generar_marcadores.py) con el punto negro al centro y
DOS marcadores ArUco a los lados, a la misma altura:

      [ArUco 10k+1]      (punto negro)      [ArUco 10k+2]       -> estacion Mk
       <------------ SEPARACION_CM entre centros ------------>

Por que dos: con un solo marcador chico a 320x240, 0.3 px de ruido en las
esquinas ya dan +-5 grados de yaw (girar y desplazarse de lado se ven casi
igual). Con dos marcadores separados la base es mucho mayor y el error baja de
5 a 10 veces (ver prueba_aruco.py). Si solo se ve uno, se usa ese (menos preciso,
marcado con n_marcadores = 1).

Por cada estacion visible regresa lo mismo que el simulador (RobotSim.camara):
    dict(clase="ancla:M1", cx, ancho, conf, pose=dict(yaw, lat, dist), n_marcadores, err_px)

Convenciones (iguales a simulador.py y mision.anclar):
  yaw  [grados]: rumbo del robot menos el rumbo que mira la cara (+ = girado a la IZQUIERDA)
  lat  [cm]:     camara sobre el eje x de la hoja (a la DERECHA de quien la mira); 0 = frente al punto
  dist [cm]:     de la camara al plano de la hoja, sobre la normal

Requisitos: camara calibrada a la MISMA resolucion que el video (camara.json de
calibrar_camara.py) y la hoja impresa a tamano real (medir el lado y la separacion).
Solo depende de OpenCV (>= 4.7, trae cv2.aruco) y numpy.
"""

import json
import math

import cv2
import numpy as np

DICCIONARIO = cv2.aruco.DICT_4X4_50       # celdas grandes: mejor a 320x240
LADO_CM = 7.0                             # lado del cuadro negro del ArUco (sin margen blanco)
SEPARACION_CM = 17.0                      # entre los centros de los dos ArUco


def cargar_camara(ruta):
    d = json.load(open(ruta, encoding="utf-8"))
    return np.array(d["K"], float), np.array(d["dist"], float), (int(d["W"]), int(d["H"]))


def puntos_marcador(lado_cm, x0=0.0):
    """Esquinas TL, TR, BR, BL en el sistema de la hoja (x derecha, y arriba, z hacia la camara)."""
    h = lado_cm / 2.0
    return np.array([[x0 - h, h, 0], [x0 + h, h, 0], [x0 + h, -h, 0], [x0 - h, -h, 0]], np.float32)


def ids_de_estacion(k):
    """Estacion k usa los ids 10k+1 (izquierda) y 10k+2 (derecha). DICT_4X4_50: k de 1 a 4."""
    return 10 * k + 1, 10 * k + 2


def pose_a_yaw_lat_dist(rvec, tvec):
    """rvec/tvec (hoja -> camara) -> (yaw [grados], lat [cm], dist [cm])."""
    R, _ = cv2.Rodrigues(rvec)
    n = R[:, 2]                                    # normal de la hoja en coordenadas de la camara
    yaw = math.degrees(math.atan2(-n[0], -n[2]))
    p = -R.T @ np.asarray(tvec, float).reshape(3)  # camara en coordenadas de la hoja
    return yaw, float(p[0]), float(p[2])


class DetectorAnclas:
    def __init__(self, K, dist, lado_cm=LADO_CM, separacion_cm=SEPARACION_CM, estaciones=(1, 2, 3),
                 diccionario=DICCIONARIO):
        self.K, self.dist = np.asarray(K, float), np.asarray(dist, float)
        self.lado, self.sep = float(lado_cm), float(separacion_cm)
        params = cv2.aruco.DetectorParameters()
        params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
        params.cornerRefinementWinSize = 3
        params.minMarkerPerimeterRate = 0.02       # marcadores chicos (lejanos) en 320x240
        self.det = cv2.aruco.ArucoDetector(cv2.aruco.getPredefinedDictionary(diccionario), params)
        # id -> (estacion, desplazamiento x del centro del marcador en la hoja)
        self.mapa_ids = {}
        for k in estaciones:
            izq, der = ids_de_estacion(k)
            self.mapa_ids[izq] = (k, -self.sep / 2)
            self.mapa_ids[der] = (k, +self.sep / 2)

    def _pose(self, obj, img):
        if len(obj) == 4:
            # Un solo cuadrado: IPPE_SQUARE da las dos soluciones; se toma la de menor error
            n, rvs, tvs, errs = cv2.solvePnPGeneric(obj - np.array([obj[:, 0].mean(), 0, 0], np.float32),
                                                    img, self.K, self.dist, flags=cv2.SOLVEPNP_IPPE_SQUARE)
            errs = np.asarray(errs).reshape(-1)
            k = int(np.argmin(errs))
            # la pose es del marcador: pasar el origen al centro de la hoja (desplazamiento x0)
            R, _ = cv2.Rodrigues(rvs[k])
            t = tvs[k].reshape(3) - R @ np.array([obj[:, 0].mean(), 0, 0])
            return rvs[k], t, float(errs[k])
        ok, rv, tv = cv2.solvePnP(obj, img, self.K, self.dist, flags=cv2.SOLVEPNP_SQPNP)
        rv, tv = cv2.solvePnPRefineLM(obj, img, self.K, self.dist, rv, tv)
        proy, _ = cv2.projectPoints(obj, rv, tv, self.K, self.dist)
        err = float(np.sqrt(np.mean(np.sum((proy.reshape(-1, 2) - img) ** 2, axis=1))))
        return rv, tv, err

    def detectar(self, img):
        gris = img if img.ndim == 2 else cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        esquinas, ids, _ = self.det.detectMarkers(gris)
        if ids is None:
            return []
        grupos = {}
        for c, i in zip(esquinas, ids.flatten()):
            if int(i) not in self.mapa_ids:
                continue                           # un ArUco que no es de las estaciones
            k, x0 = self.mapa_ids[int(i)]
            g = grupos.setdefault(k, {"obj": [], "img": [], "ids": set()})
            if int(i) in g["ids"]:
                continue                           # repetido (no deberia pasar)
            g["ids"].add(int(i))
            g["obj"].append(puntos_marcador(self.lado, x0))
            g["img"].append(c.reshape(4, 2).astype(np.float32))
        salida = []
        for k, g in sorted(grupos.items()):
            obj, imgp = np.vstack(g["obj"]), np.vstack(g["img"])
            rv, tv, err = self._pose(obj, imgp)
            yaw, lat, dist = pose_a_yaw_lat_dist(rv, tv)
            # cx: proyeccion del centro de la hoja (el punto negro)
            centro, _ = cv2.projectPoints(np.zeros((1, 3), np.float32), rv, tv, self.K, self.dist)
            salida.append(dict(clase="ancla:M%d" % k, cx=float(centro.reshape(2)[0]),
                               ancho=float(np.ptp(imgp[:, 0])), conf=1.0, n_marcadores=len(g["ids"]),
                               err_px=round(err, 3), pose=dict(yaw=yaw, lat=lat, dist=dist)))
        return salida


# ------------------------------------------------------------------ imagenes sinteticas (pruebas)
def camara_ideal(W=320, H=240, hfov_deg=60.0):
    fx = (W / 2) / math.tan(math.radians(hfov_deg / 2))
    return np.array([[fx, 0, W / 2], [0, fx, H / 2], [0, 0, 1]], float), np.zeros(5)


def pose_camara(yaw_deg, lat_cm, dist_cm, altura_cm=0.0):
    """Pose de la camara (en el sistema de la hoja) -> rvec, tvec (hoja -> camara)."""
    t = math.radians(yaw_deg)
    xc = np.array([math.cos(t), 0, -math.sin(t)])      # derecha de la imagen
    yc = np.array([0, -1.0, 0])                         # abajo de la imagen
    zc = np.array([-math.sin(t), 0, -math.cos(t)])      # al frente
    R = np.column_stack([xc, yc, zc]).T
    tvec = -R @ np.array([lat_cm, altura_cm, dist_cm])
    rvec, _ = cv2.Rodrigues(R)
    return rvec, tvec


def imagen_hoja(k, lado_cm=LADO_CM, sep_cm=SEPARACION_CM, px_cm=40, punto_cm=7.0, ancho_cm=27.0, alto_cm=13.0):
    """Hoja de la estacion k (escala de grises) y los cm por pixel. Centro de la hoja = punto negro."""
    W, H = int(ancho_cm * px_cm), int(alto_cm * px_cm)
    hoja = np.full((H, W), 255, np.uint8)
    dic = cv2.aruco.getPredefinedDictionary(DICCIONARIO)
    n = int(lado_cm * px_cm)
    for ident, x0 in zip(ids_de_estacion(k), (-sep_cm / 2, sep_cm / 2)):
        m = cv2.aruco.generateImageMarker(dic, ident, n)
        cx, cy = int(W / 2 + x0 * px_cm), H // 2
        hoja[cy - n // 2:cy - n // 2 + n, cx - n // 2:cx - n // 2 + n] = m
    cv2.circle(hoja, (W // 2, H // 2), int(punto_cm / 2 * px_cm), 0, -1, lineType=cv2.LINE_AA)
    return hoja, 1.0 / px_cm


def render_estacion(K, rvec, tvec, k=1, W=320, H=240, fondo=110, ruido=3.0, desenfoque=0.0, rng=None, **kw):
    """Imagen sintetica de la hoja de la estacion k vista desde la pose dada."""
    rng = rng or np.random.default_rng(0)
    hoja, s = imagen_hoja(k, **kw)
    h, w = hoja.shape
    A = np.array([[s, 0, -w / 2 * s], [0, -s, h / 2 * s], [0, 0, 1]])    # pixel de la hoja -> (X, Y) cm
    R, _ = cv2.Rodrigues(rvec)
    Ht = K @ np.column_stack([R[:, 0], R[:, 1], np.asarray(tvec).reshape(3)]) @ A
    img = cv2.warpPerspective(hoja, Ht, (W, H), flags=cv2.INTER_AREA, borderValue=fondo)
    mascara = cv2.warpPerspective(np.full_like(hoja, 255), Ht, (W, H), borderValue=0)
    img = np.where(mascara > 0, img, fondo).astype(np.float32)
    if desenfoque > 0:
        img = cv2.GaussianBlur(img, (0, 0), desenfoque)
    img += rng.normal(0, ruido, img.shape)
    return np.clip(img, 0, 255).astype(np.uint8)
