"""
Simulador del laberinto y del robot (fase 0: probar la logica de la PC sin hardware).

Mundo: rectangulos alineados a los ejes, en cm (paredes de mesas, objetos de prueba).
Robot: pose REAL continua (x, y, theta) con errores de avance y giro; la mision
no la conoce, solo recibe lo mismo que daria el robot real:
  - observar(n): n rondas F, I, D de lecturas crudas (z, valida) con ruido,
    ecos perdidos en incidencia oblicua y ecos espurios;
  - avanzar_bloque(): 20 cm nominales; se cancela si el frontal crudo marca peligro
    (regresa la fraccion avanzada); el seguimiento de pared corrige parte del rumbo;
  - girar('L'|'R'|'U'), giro_corto(grados);
  - camara(): detecciones tipo YOLO (clase, cx, conf) de los objetos en el campo
    de vision, con fallos y confusiones; tambien las anclas (punto + ID).

La misma interfaz la implementara el enlace real con el ESP32 (robot_link.py).
"""

import math
import random

import numpy as np

CELDA = 20.0
CLASES = ["botella", "mochila", "maleta", "balon", "bolsa", "planta", "peluche", "senal_alto"]


class Mundo:
    def __init__(self, columnas=24, filas=16, semilla=1, n_mesas=5, n_objetos=3, inicio=(3, 2)):
        self.C, self.F = columnas, filas
        self.rng = random.Random(semilla)
        self.inicio = inicio
        self.rects = []          # (x0, y0, x1, y1, tipo, etiqueta)
        W, H = columnas * CELDA, filas * CELDA
        # Paredes exteriores: el borde de la zona acordada (celdas -0.5 .. N-0.5)
        x0, y0, x1, y1 = -CELDA / 2, -CELDA / 2, W - CELDA / 2, H - CELDA / 2
        g = 6.0
        self.rects += [(x0 - g, y0 - g, x1 + g, y0, "pared", "borde"), (x0 - g, y1, x1 + g, y1 + g, "pared", "borde"),
                       (x0 - g, y0, x0, y1, "pared", "borde"), (x1, y0, x1 + g, y1, "pared", "borde")]
        self._mesas(n_mesas)
        self._objetos(n_objetos)
        self._anclas()

    # ------------------------------------------------------------ generacion
    def _celdas_libres(self, inflar=1):
        """Rejilla de verdad: ocupada si un rect toca la celda (para conectividad)."""
        occ = np.zeros((self.F, self.C), bool)
        for (a, b, c, d, tipo, etiqueta) in self.rects:
            if etiqueta == "borde":
                continue
            for f in range(self.F):
                for col in range(self.C):
                    cx, cy = col * CELDA, f * CELDA
                    if a < cx + CELDA / 2 and c > cx - CELDA / 2 and b < cy + CELDA / 2 and d > cy - CELDA / 2:
                        occ[f, col] = True
        inf = occ.copy()
        for df in range(-inflar, inflar + 1):
            for dc in range(-inflar, inflar + 1):
                inf |= np.roll(np.roll(occ, df, 0), dc, 1)
        # El borde exterior tambien infla
        inf[:inflar, :] = inf[-inflar:, :] = True
        inf[:, :inflar] = inf[:, -inflar:] = True
        return occ, ~inf

    def _conexo(self):
        occ, libre = self._celdas_libres()
        c0, f0 = self.inicio
        if not libre[f0, c0]:
            return False
        vis = np.zeros_like(libre)
        pila = [(c0, f0)]
        vis[f0, c0] = True
        while pila:
            c, f = pila.pop()
            for dc, df in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                n = (c + dc, f + df)
                if 0 <= n[0] < self.C and 0 <= n[1] < self.F and libre[n[1], n[0]] and not vis[n[1], n[0]]:
                    vis[n[1], n[0]] = True
                    pila.append(n)
        # Todo lo libre debe ser alcanzable y quedar al menos 40 % de la zona transitable
        return (vis == libre).all() and libre.mean() > 0.40

    def _mesas(self, n):
        puestas = 0
        for _ in range(400):
            if puestas == n:
                break
            horizontal = self.rng.random() < 0.5
            largo, ancho = 120.0, 6.0          # mesa de canto (pared delgada)
            w, h = (largo, ancho) if horizontal else (ancho, largo)
            x = self.rng.uniform(-CELDA / 2, self.C * CELDA - CELDA / 2 - w)
            y = self.rng.uniform(-CELDA / 2, self.F * CELDA - CELDA / 2 - h)
            x, y = round(x / 10) * 10 - 3, round(y / 10) * 10 - 3
            self.rects.append((x, y, x + w, y + h, "pared", "mesa"))
            if self._conexo():
                puestas += 1
            else:
                self.rects.pop()

    def _objetos(self, n):
        clases = self.rng.sample(CLASES, n)
        self.objetos = []
        for clase in clases:
            for _ in range(300):
                c, f = self.rng.randrange(2, self.C - 2), self.rng.randrange(2, self.F - 2)
                if abs(c - self.inicio[0]) + abs(f - self.inicio[1]) < 4:
                    continue
                lado = 26.0
                r = (c * CELDA - lado / 2, f * CELDA - lado / 2, c * CELDA + lado / 2, f * CELDA + lado / 2,
                     "objeto", clase)
                self.rects.append(r)
                if self._conexo():
                    self.objetos.append(dict(clase=clase, c=c, f=f))
                    break
                self.rects.pop()

    def _anclas(self, n=3, separacion_cm=40.0):
        """M1..M3: punto negro + ID (patron cuadrado tipo ArUco) en la cara de una mesa.

        Para cada ancla se arma la FICHA que conoceria el equipo antes de la prueba
        (apunte p. 37): posicion del marcador, normal de la cara, celda de la estacion
        (a ~40 cm de la cara, como el ejemplo M1 (3,15) -> parada (3,13)), rumbo para
        mirarla, distancia frontal esperada del sensor y desplazamiento lateral entre la
        estacion y la linea normal del marcador.
        """
        self.anclas = []
        _, libre = self._celdas_libres()
        rumbo_de = {(0, 1): "N", (0, -1): "S", (1, 0): "E", (-1, 0): "O"}
        for (x0, y0, x1, y1, _, etiqueta) in [r for r in self.rects if r[5] == "mesa"]:
            if len(self.anclas) == n:
                break
            if (x1 - x0) > (y1 - y0):
                mx = (x0 + x1) / 2
                caras = [((mx, y0), (0, -1)), ((mx, y1), (0, 1))]
            else:
                my = (y0 + y1) / 2
                caras = [((x0, my), (-1, 0)), ((x1, my), (1, 0))]
            self.rng.shuffle(caras)
            for (mx, my), (nx, ny) in caras:
                c = round((mx + nx * separacion_cm) / CELDA)
                f = round((my + ny * separacion_cm) / CELDA)
                if not (0 <= c < self.C and 0 <= f < self.F) or not libre[f, c]:
                    continue
                sx, sy = c * CELDA, f * CELDA
                dn = (sx - mx) * nx + (sy - my) * ny               # cara -> centro de la estacion
                lateral = (sx - mx) * (-ny) + (sy - my) * nx       # sobre t = n girada +90
                self.anclas.append(dict(id="M%d" % (len(self.anclas) + 1), x=mx, y=my, nx=nx, ny=ny,
                                        estacion=(c, f), rumbo=rumbo_de[(-nx, -ny)],
                                        d_sensor=round(dn - 11.25, 2), lateral=round(lateral, 2)))
                break

    def ficha_anclas(self):
        """Lo unico que la mision sabe de las anclas (no incluye paredes ni objetos)."""
        return {a["id"]: dict((k, a[k]) for k in ("x", "y", "nx", "ny", "estacion", "rumbo", "d_sensor", "lateral"))
                for a in self.anclas}

    def verdad(self):
        """Rejilla de ocupacion real (para evaluar, nunca para la mision)."""
        occ, _ = self._celdas_libres(inflar=0)
        return occ

    # ------------------------------------------------------------ rayos
    def rayo(self, x, y, ang, max_d=400.0):
        """Primer rectangulo que cruza el rayo: (distancia, rect, coseno de incidencia)."""
        dx, dy = math.cos(ang), math.sin(ang)
        mejor = (max_d + 1, None, 1.0)
        for r in self.rects:
            x0, y0, x1, y1 = r[:4]
            tmin, tmax, normal = -1e9, 1e9, None
            ok = True
            for (o, dd, lo, hi, n_lo, n_hi) in ((x, dx, x0, x1, (-1, 0), (1, 0)), (y, dy, y0, y1, (0, -1), (0, 1))):
                if abs(dd) < 1e-12:
                    if o < lo or o > hi:
                        ok = False
                        break
                    continue
                t1, t2 = (lo - o) / dd, (hi - o) / dd
                n1, n2 = n_lo, n_hi
                if t1 > t2:
                    t1, t2, n1, n2 = t2, t1, n2, n1
                if t1 > tmin:
                    tmin, normal = t1, n1
                tmax = min(tmax, t2)
            if not ok or tmax < max(tmin, 0) or tmin < 0:
                continue
            if tmin < mejor[0]:
                cos_inc = abs(dx * normal[0] + dy * normal[1]) if normal else 1.0
                mejor = (tmin, r, cos_inc)
        return mejor


class RobotSim:
    """Interfaz que usa mision.py (la misma que tendra el robot real)."""

    def __init__(self, mundo, semilla=7, sigma_z=1.0, err_avance=0.06, err_giro_deg=3.0, umbral_freno=10.0):
        self.m = mundo
        self.rng = random.Random(semilla)
        c, f = mundo.inicio
        self.x, self.y, self.th = c * CELDA, f * CELDA, math.pi / 2      # inicio mirando al norte
        self.sigma_z, self.err_avance, self.err_giro = sigma_z, err_avance, math.radians(err_giro_deg)
        self.umbral_freno = umbral_freno
        self.t_ms = 0
        self.contactos = 0
        self.aruco = None            # usar_aruco_real(): (K, DetectorAnclas)
        self.sensores = {"F": (11.25, 0.0, 0.0), "I": (0.0, 10.0, math.pi / 2), "D": (0.0, -10.0, -math.pi / 2)}

    # ------------------------------------------------------------ sensores
    def _medir(self, s):
        sx, sy, a = self.sensores[s]
        x = self.x + sx * math.cos(self.th) - sy * math.sin(self.th)
        y = self.y + sx * math.sin(self.th) + sy * math.cos(self.th)
        mejor = None
        for dang in (-7.5, 0.0, 7.5):                  # cono de ~15 grados: primer eco
            d, r, cos_inc = self.m.rayo(x, y, self.th + a + math.radians(dang))
            if r is None or d > 200:
                continue
            if cos_inc < math.cos(math.radians(40)) and self.rng.random() < 0.7:
                continue                                # rebote especular: no regresa
            if mejor is None or d < mejor:
                mejor = d
        u = self.rng.random()
        if mejor is None or u < 0.03:
            return 0.0, False                           # timeout
        if u < 0.05:
            return self.rng.uniform(5, 150), True       # eco espurio
        z = mejor + self.rng.gauss(0, self.sigma_z)
        return z, 3 <= z <= 200

    def observar(self, rondas=3):
        out = []
        for _ in range(rondas):
            for s in ("F", "I", "D"):
                self.t_ms += 25
                z, v = self._medir(s)
                out.append((self.t_ms, s, z, v))
        return out

    def frente_crudo(self):
        return self._medir("F")

    # ------------------------------------------------------------ movimiento
    def _contacto(self):
        for (x0, y0, x1, y1, _, _) in self.m.rects:
            px, py = min(max(self.x, x0), x1), min(max(self.y, y0), y1)
            if math.hypot(self.x - px, self.y - py) < 10.5:
                return True
        return False

    def avanzar_bloque(self, seguir_pared=True):
        objetivo = CELDA * (1 + self.rng.gauss(0, self.err_avance))
        avanzado = 0.0
        while avanzado < objetivo:
            z, v = self._medir("F")
            if v and z < self.umbral_freno:
                self.t_ms += 80
                return "cancelado", avanzado / CELDA
            paso = min(2.0, objetivo - avanzado)
            self.x += paso * math.cos(self.th)
            self.y += paso * math.sin(self.th)
            avanzado += paso
            self.t_ms += 45
            if self._contacto():
                self.contactos += 1
                self.x -= paso * math.cos(self.th)
                self.y -= paso * math.sin(self.th)
                return "cancelado", (avanzado - paso) / CELDA
        # Kp lateral: si hay pared a un lado cerca, corrige parte del error de rumbo
        if seguir_pared:
            for s in ("I", "D"):
                z, v = self._medir(s)
                if v and z < 40:
                    card = round(self.th / (math.pi / 2)) * (math.pi / 2)
                    self.th = card + 0.4 * (self.th - card)
                    break
        return "ok", 1.0

    def girar(self, sentido):
        ang = {"L": math.pi / 2, "R": -math.pi / 2, "U": math.pi}[sentido]
        self.th += ang + self.rng.gauss(0, self.err_giro * (2 if sentido == "U" else 1))
        self.t_ms += 470 if sentido != "U" else 940
        return "ok"

    def giro_corto(self, grados):
        self.th += math.radians(grados) * (1 + self.rng.gauss(0, 0.05))
        self.t_ms += 60 + int(abs(grados) * 5)
        return "ok"

    def avanzar_cm(self, d):
        """Avance corto por tiempo (+ adelante, - atras), con freno frontal. Para estaciones."""
        objetivo = abs(d) * (1 + self.rng.gauss(0, self.err_avance))
        signo = 1 if d >= 0 else -1
        movido = 0.0
        while movido < objetivo:
            if signo > 0:
                z, v = self._medir("F")
                if v and z < self.umbral_freno:
                    return "cancelado", signo * movido
            paso = min(1.0, objetivo - movido)
            self.x += signo * paso * math.cos(self.th)
            self.y += signo * paso * math.sin(self.th)
            movido += paso
            self.t_ms += 25
            if self._contacto():
                self.contactos += 1
                self.x -= signo * paso * math.cos(self.th)
                self.y -= signo * paso * math.sin(self.th)
                return "cancelado", signo * (movido - paso)
        return "ok", signo * movido

    def acercar_a(self, d_objetivo, tol=1.5, max_iter=6):
        """Lazo cerrado con el frontal: avanzar/retroceder hasta leer d_objetivo (orden H<cm> en el UNO)."""
        z = None
        for _ in range(max_iter):
            lecturas = [z for z, v in (self._medir("F") for _ in range(3)) if v]
            self.t_ms += 75
            if len(lecturas) < 2:
                return "sin_eco", None
            z = sorted(lecturas)[len(lecturas) // 2]
            if abs(z - d_objetivo) <= tol:
                return "ok", z
            res, _ = self.avanzar_cm(z - d_objetivo)
            if res != "ok":
                return res, z
        return "ok", z

    # ------------------------------------------------------------ camara
    def camara(self, W=320, hfov_deg=60.0, alcance=180.0):
        """Detecciones del cuadro actual: lista de dict(clase, cx, conf, ancho)."""
        self.t_ms += 90
        fx = (W / 2) / math.tan(math.radians(hfov_deg / 2))
        dets = []
        candidatos = [(o["c"] * CELDA, o["f"] * CELDA, o["clase"], 26.0, None) for o in self.m.objetos]
        candidatos += [(a["x"], a["y"], "ancla:" + a["id"], 12.0, a) for a in self.m.anclas]
        for (ox, oy, clase, tam, ancla) in candidatos:
            if ancla is not None and (self.x - ox) * ancla["nx"] + (self.y - oy) * ancla["ny"] < 5:
                continue                                                # el marcador mira hacia el otro lado
            dx, dy = ox - self.x, oy - self.y
            d = math.hypot(dx, dy)
            beta = math.atan2(dy, dx) - self.th
            beta = math.atan2(math.sin(beta), math.cos(beta))
            if d > alcance or abs(beta) > math.radians(hfov_deg / 2) - 0.03:
                continue
            dr, r, _ = self.m.rayo(self.x, self.y, self.th + beta)      # linea de vista
            if r is not None and dr < d - tam / 2 - 2 and not (r[4] == "objeto" and r[5] == clase):
                continue                                                # algo lo tapa
            if self.rng.random() > 0.85:
                continue                                                # YOLO no lo detecta
            if not clase.startswith("ancla:") and self.rng.random() < 0.05:
                clase = self.rng.choice(CLASES)                         # confusion de clase
            cx = W / 2 - fx * math.tan(beta) + self.rng.gauss(0, 4)     # beta>0 = izquierda
            det = dict(clase=clase, cx=cx, conf=round(self.rng.uniform(0.55, 0.95), 2), ancho=fx * tam / max(d, 1))
            if ancla is not None:
                # Pose relativa del marcador (ArUco + solvePnP con camara calibrada), con ruido.
                # yaw: rumbo del robot menos el rumbo que mira la cara (+ = girado a la izquierda).
                # lat: robot respecto a la normal del marcador, sobre t = n girada +90 [cm].
                # dist: de la camara (al frente del robot) a la cara, sobre la normal [cm].
                frente = math.atan2(-ancla["ny"], -ancla["nx"])
                yaw = math.atan2(math.sin(self.th - frente), math.cos(self.th - frente))
                vx, vy = self.x - ox, self.y - oy
                dn = vx * ancla["nx"] + vy * ancla["ny"]
                lat = vx * (-ancla["ny"]) + vy * ancla["nx"]
                if self.aruco is None:
                    det["pose"] = dict(yaw=math.degrees(yaw) + self.rng.gauss(0, 1.5),
                                       lat=lat + self.rng.gauss(0, 2.0),
                                       dist=(dn - 11.25) * (1 + self.rng.gauss(0, 0.03)))
                else:
                    # Realista: se RENDERIZA la hoja de la estacion vista desde la camara (al frente
                    # del robot) y se pasa por el detector ArUco real (aruco_pose.DetectorAnclas).
                    from aruco_pose import pose_camara, render_estacion
                    K, detector = self.aruco
                    cxc = self.x + 11.25 * math.cos(self.th)
                    cyc = self.y + 11.25 * math.sin(self.th)
                    vx, vy = cxc - ox, cyc - oy
                    rv, tv = pose_camara(math.degrees(yaw), vx * (-ancla["ny"]) + vy * ancla["nx"],
                                         vx * ancla["nx"] + vy * ancla["ny"])
                    img = render_estacion(K, rv, tv, k=int(ancla["id"][1:]), W=W, H=int(W * 0.75),
                                          desenfoque=0.7, rng=self.np_rng)
                    res = detector.detectar(img)
                    if not res:
                        continue
                    det["pose"], det["cx"] = res[0]["pose"], res[0]["cx"]
                    det["n_marcadores"] = res[0]["n_marcadores"]
            dets.append(det)
        return dets

    def usar_aruco_real(self, W=320, hfov_deg=60.0):
        """Las estaciones se ven con imagenes sinteticas + el detector ArUco real (requiere OpenCV)."""
        from aruco_pose import DetectorAnclas, camara_ideal
        K, D = camara_ideal(W, int(W * 0.75), hfov_deg)
        self.aruco = (K, DetectorAnclas(K, D))
        self.np_rng = np.random.default_rng(self.rng.randrange(10 ** 6))
