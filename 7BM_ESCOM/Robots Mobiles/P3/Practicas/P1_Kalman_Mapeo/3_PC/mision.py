"""
Mision de exploracion (apunte pp. 43-45): maquina de estados de alto nivel en la PC.

  OBSERVAR -> (ALINEAR -> ubicar objeto) -> decidir frontera -> girar / AVANZAR un bloque -> OBSERVAR ...
  Si el avance se cancela por peligro frontal: EVITAR (no se cuenta el bloque, se mapea y se replanifica).

La seguridad inmediata (frenar ante un frontal crudo cercano) la hace el robot
(el UNO en el real, RobotSim en la simulacion); aqui todas las decisiones se
toman DETENIDO y con lecturas nuevas.

    python mision.py --sim --semilla 3                 # un laberinto simulado
    python mision.py --sim --semilla 1 2 3 4 5 --resumen   # varios, con tabla de metricas

Salida en --salida/<semilla>/: mapa.png, ocupacion.csv, objetos.json/csv y las
cinco bitacoras del apunte (p. 50).
"""

import argparse
import csv
import math
import os

import numpy as np

from filtros import KalmanEscalar, KalmanPixel
from mapa import CELDA_CM, DERECHA_DE, IZQUIERDA_DE, PASO, RUMBOS, Mapa

# Parametros (los de Kalman se reemplazan con los de calibracion_R.json en el robot real)
CONFIG = dict(
    Q=1.0, R={"F": 1.0, "I": 1.0, "D": 1.0},
    rondas_observar=3, min_validas=2,
    W=320, hfov_deg=60.0,
    frames_confirmar=5, votos_confirmar=3,
    tol_alineado=0.05, max_intentos_alinear=4,
    max_acciones=900, inflar_celdas=1,
    # Anclas (inciso C): ir a una estacion cada N bloques si esta a <= max_desvio pasos
    anclas=True, bloques_entre_anclas=10, max_desvio_ancla=12, espera_tras_fallo=40, espera_misma_ancla=80,
    tol_yaw=3.0, tol_lateral=5.0, tol_distancia=3.0, intentos_ancla=5,
    # Camara: a cuantos cm del centro del robot esta (al frente) y cuanto mas atras que el
    # sensor frontal queda su lente (para comparar la distancia del ArUco con el eco).
    camara_adelante_cm=11.25, camara_detras_sensor_cm=0.0,
    modo_estrecho=False,      # True: si no hay fronteras con inflado, probar sin inflar (riesgo de roce)
)


class Bitacora:
    """Los cinco registros del apunte (p. 50)."""

    CABECERAS = {
        "sensores": "seq,t_ms,estado,c,f,rumbo,sensor,z,x,P,K,valida",
        "vision": "img_seq,clase,track_id,conf,cx,cx_filtrado,celda_obj",
        "objetos": "obj_id,clase,c,f,n_obs,estado,seq",
        "correcciones": "correccion,id,pose_antes,pose_despues,verificada",
        "obstaculos": "obstaculo,seq,celda,maniobra,resultado",
    }

    def __init__(self, carpeta):
        os.makedirs(carpeta, exist_ok=True)
        self.archivos = {}
        for nombre, cab in self.CABECERAS.items():
            f = open(os.path.join(carpeta, "bitacora_%s.csv" % nombre), "w", newline="", encoding="utf-8")
            f.write(cab + "\n")
            self.archivos[nombre] = csv.writer(f), f
        self.seq = 0

    def escribir(self, nombre, fila):
        self.archivos[nombre][0].writerow(fila)

    def cerrar(self):
        for _, f in self.archivos.values():
            f.close()


class Mision:
    def __init__(self, robot, mapa, inicio, carpeta, config=CONFIG, ficha=None):
        self.r, self.m, self.cfg = robot, mapa, config
        self.c, self.f, self.rumbo = inicio
        self.m.inicio = (self.c, self.f)
        self.m.marcar_visitada(self.c, self.f)
        self.log = Bitacora(carpeta)
        self.filtros = {s: KalmanEscalar(config["Q"], config["R"][s]) for s in "FID"}
        self.estado = "OBSERVAR"
        self.mirado_360 = set()
        self.cancelaciones = {}
        self.acciones = 0
        self.img_seq = 0
        self.eventos = dict(bloques=0, cancelados=0, giros=0, alineaciones=0, objetos_vistos=0,
                            anclajes=0, anclajes_rechazados=0)
        self.ficha = ficha or {}                 # anclas.json: id -> estacion, rumbo, d_sensor, lateral...
        self.bloques_desde_ancla = 0
        self.ancla_fallida = {}                  # id -> accion en que fallo (para no reintentar enseguida)
        self.ancla_usada = {}                    # id -> accion del ultimo anclaje verificado
        self.n_correccion = 0
        self.al_anclar = None                    # gancho de evaluacion (solo simulador)
        self.fx = (config["W"] / 2) / math.tan(math.radians(config["hfov_deg"] / 2))

    # ------------------------------------------------------------ utilidades
    @property
    def theta(self):
        return math.radians(RUMBOS[self.rumbo])

    def pose_cm(self):
        return self.c * CELDA_CM, self.f * CELDA_CM

    def reiniciar_filtros(self):
        for k in self.filtros.values():
            k.reiniciar()

    # ------------------------------------------------------------ OBSERVAR
    def observar(self, theta_extra=0.0):
        """Rondas F/I/D detenido; Kalman por sensor; integra al mapa una vez por sensor."""
        validas = {s: 0 for s in "FID"}
        crudas = {s: [] for s in "FID"}
        ultimo = {}
        for (t, s, z, v) in self.r.observar(self.cfg["rondas_observar"]):
            k = self.filtros[s]
            k.paso(z, v)
            validas[s] += v
            if v:
                crudas[s].append(z)
            self.log.seq += 1
            self.log.escribir("sensores", [self.log.seq, t, self.estado, self.c, self.f, self.rumbo, s,
                                           "%.2f" % z, "%.2f" % k.x_est if k.listo else "",
                                           "%.3f" % k.P_est if k.listo else "", "%.4f" % k.K, int(v)])
            ultimo[s] = (z, v)
        X, Y = self.pose_cm()
        impactos = {}
        for s in "FID":
            k = self.filtros[s]
            # Consistencia: al menos 'min_validas' lecturas crudas cerca de la estimacion.
            # Kalman no elimina un eco falso (apunte p. 7); si la primera lectura tras un
            # reinicio es espuria, la estimacion queda lejos de las demas y no se mapea.
            tol = 2.5 * math.sqrt(k.R) + 2.0
            cerca = sum(abs(z - k.x_est) <= tol for z in crudas[s]) if k.listo else 0
            if k.listo and validas[s] >= self.cfg["min_validas"] and cerca >= self.cfg["min_validas"]:
                impactos[s] = self.m.integrar(X, Y, self.theta + theta_extra, s, k.x_est, True)
            elif validas[s] == 0:
                self.m.integrar_sin_eco(X, Y, self.theta + theta_extra, s)
        return impactos, ultimo

    # ------------------------------------------------------------ VISION
    def _beta(self, cx):
        """Angulo hacia la deteccion, positivo a la IZQUIERDA (antihorario) [rad]."""
        return math.atan((self.cfg["W"] / 2 - cx) / self.fx)

    def capturar(self, n):
        """n cuadros nuevos con el robot detenido."""
        cuadros = []
        for _ in range(n):
            self.img_seq += 1
            cuadros.append((self.img_seq, self.r.camara(self.cfg["W"], self.cfg["hfov_deg"])))
        return cuadros

    def confirmar(self, cuadros):
        """3 de 5 cuadros para la misma pista (apunte p. 32). Pista = clase + centro cercano."""
        pistas = {}
        for seq, dets in cuadros:
            for d in dets:
                if d["clase"].startswith("ancla:"):
                    continue
                clave = None
                for (cl, cx0) in pistas:
                    if cl == d["clase"] and abs(cx0 - d["cx"]) < 40:
                        clave = (cl, cx0)
                if clave is None:
                    clave = (d["clase"], d["cx"])
                    pistas[clave] = []
                pistas[clave].append((seq, d))
        confirmadas = []
        for (clase, _), obs in pistas.items():
            if len({s for s, _ in obs}) >= self.cfg["votos_confirmar"]:
                kp = KalmanPixel(obs[0][1]["cx"])
                for _, d in obs[1:]:
                    kp.paso(d["cx"])
                confirmadas.append(dict(clase=clase, cx=kp.x_est, conf=max(d["conf"] for _, d in obs),
                                        ancho=obs[-1][1]["ancho"], obs=obs))
        return confirmadas

    def anclas_vistas(self, cuadros):
        ids = {}
        for _, dets in cuadros:
            for d in dets:
                if d["clase"].startswith("ancla:"):
                    ids.setdefault(d["clase"][6:], []).append(d)
        return {k: v for k, v in ids.items() if len(v) >= self.cfg["votos_confirmar"]}

    def ubicar(self, det):
        """ALINEAR con la deteccion, tomar eco frontal, proyectar y regresar al rumbo nominal."""
        self.estado = "ALINEAR"
        self.eventos["alineaciones"] += 1
        girado = 0.0
        track = "T%03d" % self.img_seq
        kp = KalmanPixel(det["cx"])
        for _ in range(self.cfg["max_intentos_alinear"]):
            e = (kp.x_est - self.cfg["W"] / 2) / (self.cfg["W"] / 2)
            if abs(e) <= self.cfg["tol_alineado"]:
                break
            beta = math.degrees(self._beta(kp.x_est))
            self.r.giro_corto(beta)
            girado += beta
            kp = None
            for seq, dets in self.capturar(3):
                cand = [d for d in dets if d["clase"] == det["clase"]]
                if cand:
                    d = min(cand, key=lambda d: abs(d["cx"] - self.cfg["W"] / 2))
                    if kp is None:
                        kp = KalmanPixel(d["cx"])
                    else:
                        kp.paso(d["cx"])
                    self.log.escribir("vision", [seq, det["clase"], track, d["conf"], "%.1f" % d["cx"],
                                                 "%.1f" % kp.x_est, ""])
            if kp is None:
                break                                    # se perdio la deteccion: detener la maniobra
        celda = None
        if kp is not None and abs((kp.x_est - self.cfg["W"] / 2) / (self.cfg["W"] / 2)) <= 2 * self.cfg["tol_alineado"]:
            self.reiniciar_filtros()
            impactos, ultimo = self.observar(theta_extra=math.radians(girado))
            z_cam = self.fx * 26.0 / max(det["ancho"], 1)          # solo para verificar compatibilidad
            kf = self.filtros["F"]
            if impactos.get("F") and kf.listo and abs(kf.x_est - z_cam) < 0.5 * z_cam + 15:
                celda = impactos["F"]
        if girado:
            self.r.giro_corto(-girado)
            self.reiniciar_filtros()
        if celda:
            o = self.m.registrar_objeto(det["clase"], celda[0], celda[1], det["conf"], self.log.seq,
                                        (self.c, self.f, self.rumbo))
            self.log.escribir("objetos", [o["obj_id"], o["clase"], o["c"], o["f"], o["n_obs"], o["estado"], o["seq"]])
            self.log.escribir("vision", [self.img_seq, det["clase"], track, det["conf"], "", "",
                                         "(%d,%d)" % celda])
        self.estado = "OBSERVAR"
        return celda

    def mirar(self):
        """Capturar, confirmar y ubicar los objetos nuevos que se vean."""
        cuadros = self.capturar(self.cfg["frames_confirmar"])
        for seq, dets in cuadros:
            for d in dets:
                self.log.escribir("vision", [seq, d["clase"], "", d["conf"], "%.1f" % d["cx"], "", ""])
        for k, v in self.anclas_vistas(cuadros).items():
            if all(r["id"] != k for r in self.m.referencias):
                # Fase 0: solo se registra desde donde se vio; la celda del marcador y la
                # correccion de pose (ANCLAR) son del inciso C, con la ficha anclas.json.
                self.m.referencias.append(dict(id=k, vista_desde=(self.c, self.f, self.rumbo)))
        for det in self.confirmar(cuadros):
            # Ya registrado cerca en esa direccion: no repetir la maniobra
            beta = self._beta(det["cx"])
            ya = False
            for o in self.m.objetos:
                if o["clase"] == det["clase"] and o["estado"] == "confirmado":
                    ang = math.atan2(o["f"] - self.f, o["c"] - self.c) - self.theta
                    ang = math.atan2(math.sin(ang), math.cos(ang))
                    if abs(ang - beta) < math.radians(15):
                        ya = True
            if not ya:
                self.eventos["objetos_vistos"] += 1
                self.ubicar(det)

    def mirar_alrededor(self):
        """En cruces y extremos: 4 giros de 90 observando (apunte p. 43)."""
        for _ in range(4):
            self.girar("L")
            self.observar()
            self.mirar()
        self.mirado_360.add((self.c, self.f))

    # ------------------------------------------------------------ MOVIMIENTO
    def girar(self, sentido):
        self.r.girar(sentido)
        self.eventos["giros"] += 1
        if sentido == "L":
            self.rumbo = IZQUIERDA_DE[self.rumbo]
        elif sentido == "R":
            self.rumbo = DERECHA_DE[self.rumbo]
        else:
            self.rumbo = IZQUIERDA_DE[IZQUIERDA_DE[self.rumbo]]
        self.reiniciar_filtros()                 # cambio la superficie de cada sensor
        self.acciones += 1

    def orientar(self, hacia):
        if hacia == self.rumbo:
            return
        if hacia == IZQUIERDA_DE[self.rumbo]:
            self.girar("L")
        elif hacia == DERECHA_DE[self.rumbo]:
            self.girar("R")
        else:
            self.girar("U")

    def avanzar(self):
        self.estado = "SEGUIR"
        res, frac = self.r.avanzar_bloque()
        self.acciones += 1
        dc, df = PASO[self.rumbo]
        if res == "ok":
            self.c, self.f = self.c + dc, self.f + df
            self.m.marcar_visitada(self.c, self.f)
            self.eventos["bloques"] += 1
            self.bloques_desde_ancla += 1
        else:
            # Bloque cancelado: NO cuenta como 20 cm (apunte p. 42)
            self.estado = "EVITAR"
            self.eventos["cancelados"] += 1
            # Un freno puede venir de un solo eco espurio (el UNO frena con UNA lectura
            # cruda de peligro). Se vuelve a medir detenido: si el frente esta libre se
            # permite un reintento; si se repite o el frente esta cerca, la celda queda
            # bloqueada en la capa de navegacion.
            destino = (self.c + dc, self.f + df)
            self.reiniciar_filtros()
            self.observar()
            kf = self.filtros["F"]
            frente_libre = kf.listo and kf.x_est > 25.0
            n = self.cancelaciones.get(destino, 0) + 1
            self.cancelaciones[destino] = n
            if not frente_libre or n >= 2:
                self.m.marcar_bloqueada(*destino)
            self.log.escribir("obstaculos", ["frontal", self.log.seq, "(%d,%d)" % (self.c + dc, self.f + df),
                                             "cancelar bloque (%.0f %% avanzado)" % (100 * frac), "replanificar"])
        self.estado = "OBSERVAR"
        return res == "ok"

    # ------------------------------------------------------------ ANCLAR (apunte pp. 36-39, 46)
    def pose_ancla(self, aid, n=5):
        """Pose relativa del marcador aid en n cuadros nuevos (mediana); None si < 3 detecciones."""
        obs = []
        for seq, dets in self.capturar(n):
            for d in dets:
                if d["clase"] == "ancla:" + aid and "pose" in d:
                    obs.append(d)
                    self.log.escribir("vision", [seq, "ancla:" + aid, aid, d["conf"], "%.1f" % d["cx"], "", ""])
        if len(obs) < self.cfg["votos_confirmar"]:
            return None

        def med(xs):
            return sorted(xs)[len(xs) // 2]
        return dict(cx=med([d["cx"] for d in obs]), yaw=med([d["pose"]["yaw"] for d in obs]),
                    lat=med([d["pose"]["lat"] for d in obs]), dist=med([d["pose"]["dist"] for d in obs]))

    def pose_desde_ancla(self, a, obs):
        """Pose global (x, y [cm], rumbo [grados]) que implica la observacion del marcador."""
        nx, ny = a["nx"], a["ny"]
        dn = obs["dist"] + self.cfg["camara_adelante_cm"]
        x = a["x"] + nx * dn - ny * obs["lat"]
        y = a["y"] + ny * dn + nx * obs["lat"]
        th = math.degrees(math.atan2(-ny, -nx)) + obs["yaw"]
        return x, y, th % 360

    def anclar(self, aid):
        """Estacion verificada: centrar, ponerse perpendicular, corregir lateral, acercarse y verificar.

        Solo si TODO se verifica (ID, perpendicularidad por el patron, lateral, eco frontal y
        distancia de la camara compatibles) se corrige la pose. Si no, se registra rechazada.
        """
        a = self.ficha[aid]
        self.estado = "ALINEAR"
        antes = (self.c, self.f, self.rumbo)
        verificada, motivo, z = False, "", None
        estimada = None                       # pose real estimada con la primera observacion
        for _ in range(self.cfg["intentos_ancla"]):
            obs = self.pose_ancla(aid)
            if obs is None:
                # Buscar la hoja con giros cortos alternados: +12, -24, +36, -48 (barre +-30 grados)
                girado = 0.0
                for g in (12, -24, 36, -48):
                    self.r.giro_corto(g)
                    girado += g
                    obs = self.pose_ancla(aid)
                    if obs:
                        break
                else:
                    self.r.giro_corto(-girado)
                    motivo = "marcador no visible"
                    break
            if estimada is None:
                estimada = self.pose_desde_ancla(a, obs)
            # 1. Centrar el punto si esta muy de lado (para no perderlo de vista)
            e = (obs["cx"] - self.cfg["W"] / 2) / (self.cfg["W"] / 2)
            if abs(e) > 0.5:
                self.r.giro_corto(math.degrees(self._beta(obs["cx"])))
                obs = self.pose_ancla(aid) or obs
            # 2. Perpendicular a la cara (rumbo del patron cuadrado)
            if abs(obs["yaw"]) > self.cfg["tol_yaw"] / 2:
                self.r.giro_corto(-obs["yaw"])
                previa = obs
                obs = self.pose_ancla(aid)
                if obs is None:
                    # Muy desplazado de lado: al quedar perpendicular el marcador sale del campo de
                    # vision. El lateral medido antes del giro sigue valido (no depende del rumbo).
                    obs = dict(previa, yaw=0.0)
                    motivo = "marcador fuera de vista al quedar perpendicular"
            # 3. Lateral: +t es la DERECHA del robot cuando mira la cara
            e_lat = obs["lat"] - a["lateral"]
            if abs(e_lat) > self.cfg["tol_lateral"]:
                ida, vuelta = ("L", "R") if e_lat > 0 else ("R", "L")
                self.r.girar(ida)
                self.r.avanzar_cm(abs(e_lat))
                self.r.girar(vuelta)
                motivo = "lateral %.0f cm corregido; repetir" % e_lat
                continue
            # 4. Distancia frontal con el ultrasonico (lazo cerrado)
            self.estado = "ANCLAR"
            res, z = self.r.acercar_a(a["d_sensor"])
            if res != "ok":
                motivo = "acercamiento: " + res
                continue
            # 5. Verificar todo con una captura nueva
            obs = self.pose_ancla(aid)
            if obs is None:
                motivo = "sin marcador al verificar"
                continue
            fallas = []
            if abs(obs["yaw"]) > self.cfg["tol_yaw"]:
                fallas.append("yaw %.1f" % obs["yaw"])
            if abs(obs["lat"] - a["lateral"]) > self.cfg["tol_lateral"] + 1:
                fallas.append("lat %.1f" % (obs["lat"] - a["lateral"]))
            if abs(z - a["d_sensor"]) > self.cfg["tol_distancia"]:
                fallas.append("eco %.1f" % (z - a["d_sensor"]))
            dist_cam = obs["dist"] - self.cfg["camara_detras_sensor_cm"]
            if abs(dist_cam - z) > 0.1 * z + 3:
                fallas.append("camara vs eco %.1f" % (dist_cam - z))
            if not fallas:
                verificada = True
                break
            motivo = ", ".join(fallas)
        if verificada:
            self.c, self.f = a["estacion"]
            self.rumbo = a["rumbo"]
            self.ancla_usada[aid] = self.acciones
            self.m.marcar_visitada(self.c, self.f)
            self.eventos["anclajes"] += 1
            if all(r.get("id") != aid or "c" not in r for r in self.m.referencias):
                self.m.referencias.append(dict(id=aid, c=self.c, f=self.f, estado="estacion verificada"))
            if self.al_anclar:
                self.al_anclar(self, aid)
        else:
            self.eventos["anclajes_rechazados"] += 1
            self.ancla_fallida[aid] = self.acciones
            # Regresar a un rumbo cardinal: el nominal no cambia
            obs = self.pose_ancla(aid)
            if obs:
                self.r.giro_corto(-obs["yaw"])
        self.n_correccion += 1
        # pose_antes: la nominal y la que se estimo con el marcador (cm, cm, grados)
        txt_antes = "(%d,%d,%s)" % antes
        if estimada:
            txt_antes += " estimada (%.0f cm, %.0f cm, %.0f grados)" % estimada
        self.log.escribir("correcciones", [self.n_correccion, aid, txt_antes,
                                           "(%d,%d,%s)" % (self.c, self.f, self.rumbo),
                                           1 if verificada else "0 (%s)" % motivo])
        self.bloques_desde_ancla = 0
        self.reiniciar_filtros()
        self.acciones += 1
        self.estado = "OBSERVAR"
        return verificada

    def elegir_ancla(self, dist):
        """Estacion alcanzable mas cercana, si toca corregir y no fallo hace poco."""
        if not (self.cfg["anclas"] and self.ficha) or self.bloques_desde_ancla < self.cfg["bloques_entre_anclas"]:
            return None
        mejor = None
        for aid, a in self.ficha.items():
            if self.acciones - self.ancla_fallida.get(aid, -10 ** 6) < self.cfg["espera_tras_fallo"]:
                continue
            if self.acciones - self.ancla_usada.get(aid, -10 ** 6) < self.cfg["espera_misma_ancla"]:
                continue
            c, f = a["estacion"]
            if not self.m.dentro(c, f) or dist[f, c] < 0 or dist[f, c] > self.cfg["max_desvio_ancla"]:
                continue
            if mejor is None or dist[f, c] < mejor[0]:
                mejor = (dist[f, c], aid)
        return mejor[1] if mejor else None

    # ------------------------------------------------------------ CICLO
    def ejecutar(self):
        self.observar()
        self.mirar()
        self.mirar_alrededor()
        inflar = None                     # None = el del mapa; 0 = modo estrecho
        vueltas = 0
        while self.acciones < self.cfg["max_acciones"]:
            vueltas += 1
            if vueltas > 20 * self.cfg["max_acciones"]:      # proteccion contra ciclos sin accion
                self.log.escribir("obstaculos", ["planificacion", self.log.seq, "(%d,%d)" % (self.c, self.f),
                                                 "ciclo sin avance", "fin"])
                break
            fronteras, dist = self.m.fronteras((self.c, self.f), inflar)
            if not fronteras and inflar is None and self.m.inflar > 0 and self.cfg["modo_estrecho"]:
                # Sin fronteras con la capa inflada: probar pasos estrechos (mas lento y
                # con la seguridad frontal del robot); se registra en la bitacora.
                inflar = 0
                self.eventos["modo_estrecho"] = self.eventos.get("modo_estrecho", 0) + 1
                self.log.escribir("obstaculos", ["planificacion", self.log.seq, "(%d,%d)" % (self.c, self.f),
                                                 "sin fronteras con inflado: modo estrecho", "replanificar"])
                continue
            if not fronteras:
                break
            aqui = (self.c, self.f)
            # Toca ir a una estacion de referencia?
            aid = self.elegir_ancla(dist)
            if aid is not None:
                est = tuple(self.ficha[aid]["estacion"])
                if aqui == est:
                    self.orientar(self.ficha[aid]["rumbo"])
                    self.anclar(aid)
                    self.observar()
                    self.mirar()
                    continue
                ruta = self.m.ruta_a(aqui, est, inflar)
                if ruta and len(ruta) >= 2:
                    sig = ruta[1]
                    hacia = [k for k, v in PASO.items() if v == (sig[0] - self.c, sig[1] - self.f)][0]
                    if hacia != self.rumbo:
                        self.orientar(hacia)
                        self.observar()
                        self.mirar()
                    elif self.avanzar():
                        self.observar()
                        self.mirar()
                    else:
                        self.observar()
                    continue
                self.ancla_fallida[aid] = self.acciones          # no alcanzable por ahora
            if aqui in fronteras:
                if aqui not in self.mirado_360:
                    self.mirar_alrededor()
                    continue
                self.m.descartada[self.f, self.c] = True       # ya se miro todo desde aqui
                continue
            # Frontera mas cercana; empate -> la que queda al frente
            dc, df = PASO[self.rumbo]
            meta = min(fronteras, key=lambda p: (dist[p[1], p[0]],
                                                 -((p[0] - self.c) * dc + (p[1] - self.f) * df)))
            ruta = self.m.ruta_a(aqui, meta, inflar)
            if not ruta or len(ruta) < 2:
                self.m.descartada[meta[1], meta[0]] = True
                continue
            sig = ruta[1]
            hacia = [k for k, v in PASO.items() if v == (sig[0] - self.c, sig[1] - self.f)][0]
            if hacia != self.rumbo:
                self.orientar(hacia)
                self.observar()
                self.mirar()
                continue                                         # replanificar con lo nuevo
            # 'sig' viene del BFS (que ya incluye la salida de la zona inflada): es valido.
            if self.avanzar():
                inflar = None
                self.observar()
                self.mirar()
                if len(ruta) == 2 and (self.c, self.f) not in self.mirado_360:
                    self.mirar_alrededor()                       # llego a la frontera
            else:
                self.observar()
        self.log.cerrar()


# ---------------------------------------------------------------- evaluacion (solo simulacion)
def evaluar(mision, mundo, robot):
    e = mision.m.estado()
    verdad = mundo.verdad()
    obs = e != -1
    accesibles = ~verdad
    res = dict(
        celdas_observadas=int(obs.sum()),
        cobertura_pct=round(float(100.0 * (obs & accesibles).sum() / accesibles.sum()), 1),
        falsos_libres=int(((e == 0) & verdad).sum()),
        falsos_ocupados=int(((e == 1) & ~verdad).sum()),
        contactos=robot.contactos,
        tiempo_s=round(robot.t_ms / 1000, 1),
        deriva_cm=round(math.hypot(robot.x - mision.c * CELDA_CM, robot.y - mision.f * CELDA_CM), 1),
        deriva_grados=round(abs(math.degrees(math.atan2(math.sin(robot.th - mision.theta),
                                                        math.cos(robot.th - mision.theta)))), 1),
        **mision.eventos,
    )
    errores, encontrados = [], 0
    for o in mundo.objetos:
        cand = [m for m in mision.m.objetos if m["clase"] == o["clase"] and m["estado"] == "confirmado"]
        if cand:
            m = min(cand, key=lambda m: math.hypot(m["c"] - o["c"], m["f"] - o["f"]))
            errores.append(CELDA_CM * math.hypot(m["c"] - o["c"], m["f"] - o["f"]))
            encontrados += 1
    res["objetos_encontrados"] = "%d/%d" % (encontrados, len(mundo.objetos))
    res["error_objetos_cm"] = [round(x, 1) for x in errores]
    reales = {o["clase"] for o in mundo.objetos}
    confirmados = [m for m in mision.m.objetos if m["estado"] == "confirmado"]
    res["objetos_falsos"] = len([m for m in confirmados if m["clase"] not in reales])
    res["duplicados"] = len([m for m in confirmados if m["clase"] in reales]) - encontrados
    return res


def correr_real(a):
    """Robot real (o emulador_esp32.py) por el protocolo de PROTOCOLO.md."""
    import json
    import time
    from robot_link import EnlaceESP32, ErrorRobot, RobotReal, VisionEmulada

    cfg_archivo = json.load(open(a.config, encoding="utf-8")) if os.path.exists(a.config) else {}
    cfg = dict(CONFIG, anclas=not a.sin_anclas)
    cfg.update(cfg_archivo.get("mision", {}))
    if cfg_archivo.get("calibracion_R") and os.path.exists(cfg_archivo["calibracion_R"]):
        cal = json.load(open(cfg_archivo["calibracion_R"], encoding="utf-8"))["por_sensor"]
        cfg["R"] = {s: cal[s]["R"] for s in "FID" if s in cal}
    parametros = dict(cfg_archivo.get("parametros_uno", {}))
    parametros.update({"RF": cfg["R"]["F"], "RI": cfg["R"]["I"], "RD": cfg["R"]["D"], "Q": cfg["Q"]})
    ficha = json.load(open(a.ficha, encoding="utf-8")) if a.ficha else {}
    c0, f0, r0 = cfg_archivo.get("inicio", [3, 2, "N"])
    C, F = cfg_archivo.get("mapa", [24, 16])

    carpeta = os.path.join(a.salida if a.salida != "../datos/sim" else "../datos/corridas",
                           time.strftime("corrida_%Y%m%d_%H%M%S"))
    os.makedirs(carpeta, exist_ok=True)
    crudo = open(os.path.join(carpeta, "lineas_uno.txt"), "w", encoding="utf-8")
    enlace = EnlaceESP32(a.ip, a.puerto, registro=crudo)
    enlace.esperar_listo()
    if a.vision_emulada:
        vision = VisionEmulada(a.ip, a.puerto)
    else:
        from vision import DetectorYOLO, FuenteVideoWS, Vision
        guardar = None
        if a.guardar_cuadros:
            guardar = os.path.join(carpeta, "cuadros")
            os.makedirs(guardar, exist_ok=True)
        vision = Vision(FuenteVideoWS(a.ip), a.camara if os.path.exists(a.camara) else None,
                        yolo=DetectorYOLO(a.yolo) if a.yolo else None, guardar=guardar)
    robot = RobotReal(enlace, vision=vision, parametros=parametros)
    mapa = Mapa(C, F, inflar_celdas=cfg["inflar_celdas"])
    m = Mision(robot, mapa, (c0, f0, r0), carpeta, cfg, ficha=ficha)
    motivo = "fin normal"
    try:
        m.ejecutar()
    except (ErrorRobot, KeyboardInterrupt) as ex:
        motivo = "detenida: %s" % (ex or "Ctrl+C")
        robot.alto()
        m.log.cerrar()
    finally:
        enlace.cerrar()
        crudo.close()
    mapa.exportar(carpeta, titulo="Corrida %s · %s" % (os.path.basename(carpeta), motivo))
    with open(os.path.join(carpeta, "resultado.txt"), "w", encoding="utf-8") as fh:
        fh.write("motivo: %s\npeligros: %d\n" % (motivo, robot.peligros))
        for k, v in m.eventos.items():
            fh.write("%s: %s\n" % (k, v))
    print("%s · %s · resultados en %s" % (motivo, m.eventos, carpeta))
    return m


def correr_sim(semilla, salida, err_giro=3.0, err_avance=0.06, anclas=True, aruco_real=False, exportar=True):
    from simulador import Mundo, RobotSim
    mundo = Mundo(semilla=semilla)
    robot = RobotSim(mundo, semilla=semilla + 100, err_giro_deg=err_giro, err_avance=err_avance)
    if aruco_real:
        robot.usar_aruco_real(CONFIG["W"], CONFIG["hfov_deg"])
    mapa = Mapa(mundo.C, mundo.F, inflar_celdas=CONFIG["inflar_celdas"])
    carpeta = os.path.join(salida, "sim_%02d" % semilla)
    cfg = dict(CONFIG, anclas=anclas)
    m = Mision(robot, mapa, (mundo.inicio[0], mundo.inicio[1], "N"), carpeta, cfg, ficha=mundo.ficha_anclas())
    errores_ancla = []

    def al_anclar(mis, aid):          # error REAL justo despues de corregir (solo se sabe en simulacion)
        errores_ancla.append(round(math.hypot(robot.x - mis.c * CELDA_CM, robot.y - mis.f * CELDA_CM), 1))
    m.al_anclar = al_anclar
    m.ejecutar()
    res = evaluar(m, mundo, robot)
    res["error_tras_anclar_cm"] = errores_ancla
    titulo = "Simulación %d · cobertura %.0f %% · objetos %s" % (semilla, res["cobertura_pct"], res["objetos_encontrados"])
    if exportar:
        mapa.exportar(carpeta, titulo=titulo, verdad=mundo.verdad().astype(float))
    with open(os.path.join(carpeta, "resultado.txt"), "w", encoding="utf-8") as fh:
        fh.write("objetos reales: %s\n" % mundo.objetos)
        for k, v in res.items():
            fh.write("%s: %s\n" % (k, v))
    return res


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sim", action="store_true", help="usar el simulador (por ahora el unico modo)")
    ap.add_argument("--semilla", type=int, nargs="+", default=[1])
    ap.add_argument("--salida", default="../datos/sim")
    ap.add_argument("--resumen", action="store_true")
    ap.add_argument("--err-giro", type=float, default=3.0, help="sigma del error de cada giro de 90 [grados]")
    ap.add_argument("--err-avance", type=float, default=0.06, help="sigma relativa del avance de 20 cm")
    ap.add_argument("--sin-anclas", action="store_true", help="desactivar la correccion con estaciones")
    ap.add_argument("--ip", help="robot real (o emulador): IP del ESP32-CAM")
    ap.add_argument("--puerto", type=int, default=83)
    ap.add_argument("--config", default="config_robot.json")
    ap.add_argument("--ficha", help="anclas.json (ficha de las estaciones)")
    ap.add_argument("--vision-emulada", action="store_true", help="detecciones de emulador_esp32.py")
    ap.add_argument("--camara", default="../datos/camara.json", help="calibracion (calibrar_camara.py)")
    ap.add_argument("--yolo", help="pesos de YOLO (requiere ultralytics)")
    ap.add_argument("--guardar-cuadros", action="store_true", help="guardar cada cuadro usado (evidencia)")
    ap.add_argument("--aruco-real", action="store_true",
                    help="(--sim) ver las estaciones renderizando la hoja y usando el detector ArUco real")
    a = ap.parse_args()
    if a.ip:
        return correr_real(a)
    if not a.sim:
        ap.error("use --sim (simulador) o --ip (robot real / emulador)")
    filas = []
    for s in a.semilla:
        res = correr_sim(s, a.salida, a.err_giro, a.err_avance, not a.sin_anclas, a.aruco_real)
        filas.append((s, res))
        print("semilla %d: %s" % (s, res))
    if a.resumen and filas:
        print("\n%-7s %9s %8s %8s %9s %6s %6s %8s %9s %8s %8s" % ("semilla", "cobert.%", "f.libre", "f.ocup",
                                                              "objetos", "dupl", "falsos", "contact", "deriva", "t[s]",
                                                              "anclas"))
        for s, r in filas:
            print("%-7d %9.1f %8d %8d %9s %6d %6d %8d %7.1fcm %8.0f %5d/%-2d" % (
                s, r["cobertura_pct"], r["falsos_libres"], r["falsos_ocupados"], r["objetos_encontrados"],
                r["duplicados"], r["objetos_falsos"], r["contactos"], r["deriva_cm"], r["tiempo_s"],
                r["anclajes"], r["anclajes"] + r["anclajes_rechazados"]))


if __name__ == "__main__":
    main()
