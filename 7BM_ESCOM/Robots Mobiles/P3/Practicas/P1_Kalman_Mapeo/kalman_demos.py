"""
Demostraciones del filtro de Kalman para la Practica 1 del parcial 3.

Seis simulaciones (solo numpy + matplotlib) que acompanan a la investigacion:

  A) Kalman 1D sobre un HC-SR04: el robot se acerca a una pared.
     Compara lectura cruda, mediana movil de 5 (lo que ya usamos en P2)
     y Kalman con estado [distancia, velocidad] + compuerta de Mahalanobis.

  B) Seguimiento de una deteccion de video (centro del bounding box de YOLO)
     con modelo de velocidad constante, ruido y frames perdidos (oclusion).

  C) EKF de pose (x, y, theta) para un robot diferencial SIN encoders
     (movimiento por tiempo, igual que en la practica B) corregido con los
     tres ultrasonicos contra las paredes del salon, y el mapa de ocupacion
     (log-odds) que sale con la pose cruda vs con la pose del EKF.

  D) Sintonia: el mismo Kalman 1D con Q muy chica, adecuada y muy grande.
  E) "Diente de sierra": como sube P al predecir y baja al medir.
  F) Elipses de incertidumbre del EKF: crecen al avanzar y cada pared las
     encoge solo en su direccion.

Uso:
    python kalman_demos.py          -> guarda las graficas en ./img
"""

import os

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

AQUI = os.path.dirname(os.path.abspath(__file__))
IMG = os.path.join(AQUI, "img")
os.makedirs(IMG, exist_ok=True)

SIN_LECTURA = -1.0
CHI2_1GL_99 = 6.63  # umbral de la compuerta para una medicion escalar (99 %)


def rmse(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    m = ~np.isnan(a)
    return float(np.sqrt(np.mean((a[m] - b[m]) ** 2)))


# ---------------------------------------------------------------------------
# A) Kalman 1D para un ultrasonico
# ---------------------------------------------------------------------------
class Kalman1DVel:
    """Estado x = [d, v]. Mide solo d. Igual de simple para portarlo al UNO."""

    def __init__(self, d0, sigma_med=1.5, sigma_acel=10.0, compuerta=True):
        self.compuerta = compuerta
        self.x = np.array([d0, 0.0])
        self.P = np.diag([25.0, 100.0])
        self.R = sigma_med ** 2
        self.sa2 = sigma_acel ** 2

    def predecir(self, dt):
        F = np.array([[1.0, dt], [0.0, 1.0]])
        # Ruido de aceleracion blanca (modelo de velocidad casi constante)
        Q = self.sa2 * np.array([[dt ** 4 / 4, dt ** 3 / 2], [dt ** 3 / 2, dt ** 2]])
        self.x = F @ self.x
        self.P = F @ self.P @ F.T + Q

    def corregir(self, z):
        """Regresa True si la medicion se acepto."""
        if z == SIN_LECTURA:
            return False
        H = np.array([1.0, 0.0])
        y = z - H @ self.x                 # innovacion
        S = H @ self.P @ H + self.R        # varianza de la innovacion
        if self.compuerta and y * y / S > CHI2_1GL_99:   # eco espurio -> se ignora
            return False
        K = self.P @ H / S                 # ganancia de Kalman
        self.x = self.x + K * y
        self.P = (np.eye(2) - np.outer(K, H)) @ self.P
        return True


def demo_a(rng):
    dt = 0.08                      # ~3 sensores x 25 ms
    t = np.arange(0, 8, dt)
    verdad = 150.0 - 15.0 * t      # se acerca a 15 cm/s

    z = verdad + rng.normal(0, 1.5, t.size)
    raros = rng.random(t.size)
    z[raros < 0.04] = SIN_LECTURA                              # sin eco
    eco = (raros >= 0.04) & (raros < 0.08)
    z[eco] = rng.uniform(20, 400, eco.sum())                   # eco espurio

    # Mediana movil de 5 sobre lecturas validas (como FiltroMediana)
    med = np.full(t.size, np.nan)
    ventana = []
    for i, zi in enumerate(z):
        ventana.append(zi)
        ventana = ventana[-5:]
        val = [v for v in ventana if 2 <= v <= 400]
        if len(val) * 2 >= len(ventana):
            med[i] = np.median(val)

    kf = Kalman1DVel(z[0] if z[0] > 0 else 150.0)
    est, sig, vel = [], [], []
    for zi in z:
        kf.predecir(dt)
        kf.corregir(zi)
        est.append(kf.x[0])
        sig.append(np.sqrt(kf.P[0, 0]))
        vel.append(kf.x[1])
    est, sig = np.array(est), np.array(sig)

    zc = np.where(z == SIN_LECTURA, np.nan, z)
    print("[A] RMSE crudo   : %6.2f cm" % rmse(zc, verdad))
    print("[A] RMSE mediana : %6.2f cm" % rmse(med, verdad))
    print("[A] RMSE Kalman  : %6.2f cm   (velocidad estimada final %.1f cm/s, real -15)"
          % (rmse(est, verdad), vel[-1]))

    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(t, zc, ".", color="0.6", ms=4, label="HC-SR04 crudo (con ecos espurios)")
    ax.plot(t, med, color="tab:orange", lw=1.5, label="Mediana movil 5")
    ax.plot(t, est, color="tab:blue", lw=2, label="Kalman [d, v]")
    ax.fill_between(t, est - 2 * sig, est + 2 * sig, color="tab:blue", alpha=0.2, label="Kalman +-2 sigma")
    ax.plot(t, verdad, "k--", lw=1, label="Distancia real")
    ax.set_ylim(0, 200)
    ax.set_xlabel("tiempo [s]")
    ax.set_ylabel("distancia [cm]")
    ax.set_title("A) Kalman 1D sobre un ultrasonico")
    ax.legend(loc="upper right")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(IMG, "A_kalman_ultrasonico.png"), dpi=130)
    plt.close(fig)


# ---------------------------------------------------------------------------
# B) Seguimiento de una deteccion de video (velocidad constante 2D)
# ---------------------------------------------------------------------------
class KalmanCV2D:
    """x = [cx, cy, vx, vy] en pixeles; mide [cx, cy]."""

    def __init__(self, z0, dt, sigma_px=6.0, sigma_acel=150.0):
        self.dt = dt
        self.x = np.array([z0[0], z0[1], 0.0, 0.0])
        self.P = np.diag([50.0, 50.0, 1e4, 1e4])
        self.F = np.eye(4)
        self.F[0, 2] = self.F[1, 3] = dt
        q = np.array([[dt ** 4 / 4, dt ** 3 / 2], [dt ** 3 / 2, dt ** 2]]) * sigma_acel ** 2
        self.Q = np.zeros((4, 4))
        self.Q[np.ix_([0, 2], [0, 2])] = q
        self.Q[np.ix_([1, 3], [1, 3])] = q
        self.H = np.array([[1.0, 0, 0, 0], [0, 1.0, 0, 0]])
        self.R = np.eye(2) * sigma_px ** 2

    def predecir(self):
        self.x = self.F @ self.x
        self.P = self.F @ self.P @ self.F.T + self.Q

    def corregir(self, z):
        y = z - self.H @ self.x
        S = self.H @ self.P @ self.H.T + self.R
        K = self.P @ self.H.T @ np.linalg.inv(S)
        self.x = self.x + K @ y
        self.P = (np.eye(4) - K @ self.H) @ self.P


def demo_b(rng):
    fps = 12.0                     # ESP32-CAM tipico en QVGA/VGA
    dt = 1.0 / fps
    t = np.arange(0, 10, dt)
    cx = 320 + 220 * np.sin(0.5 * t)
    cy = 240 + 120 * np.sin(1.0 * t)
    verdad = np.c_[cx, cy]

    det = verdad + rng.normal(0, 6, verdad.shape)
    perdida = rng.random(t.size) < 0.15                      # YOLO no detecta
    perdida |= (t > 4.0) & (t < 5.0)                         # oclusion de 1 s
    det[perdida] = np.nan

    kf = KalmanCV2D(det[0], dt)
    est = []
    for i in range(t.size):
        if i > 0:
            kf.predecir()
        if not perdida[i]:
            kf.corregir(det[i])
        est.append(kf.x[:2].copy())
    est = np.array(est)

    err_det = np.linalg.norm(det - verdad, axis=1)
    err_kf = np.linalg.norm(est - verdad, axis=1)
    print("[B] Error medio deteccion cruda : %5.1f px (%d de %d frames sin deteccion)"
          % (np.nanmean(err_det), perdida.sum(), t.size))
    print("[B] Error medio Kalman en esos mismos frames con deteccion: %5.1f px"
          % err_kf[~perdida].mean())
    occl = (t > 4.0) & (t < 5.0)
    print("[B] Error Kalman durante la oclusion de 1 s: medio %.1f px, maximo %.1f px"
          % (err_kf[occl].mean(), err_kf[occl].max()))

    fig, axs = plt.subplots(1, 2, figsize=(13, 5))
    ax = axs[0]
    ax.plot(cx, cy, "k--", lw=1, label="trayectoria real")
    ax.plot(det[:, 0], det[:, 1], ".", color="0.6", label="detecciones (YOLO)")
    ax.plot(est[:, 0], est[:, 1], color="tab:blue", lw=1.8, label="Kalman CV")
    ax.plot(est[perdida, 0], est[perdida, 1], "o", color="tab:red", ms=3,
            label="frames sin deteccion (solo prediccion)")
    ax.set_xlim(0, 640)
    ax.set_ylim(480, 0)
    ax.set_aspect("equal")
    ax.set_title("B) Centro del bounding box en la imagen 640x480")
    ax.legend(fontsize=8)
    ax2 = axs[1]
    ax2.plot(t, err_det, ".", color="0.6", label="error deteccion")
    ax2.plot(t, err_kf, color="tab:blue", label="error Kalman")
    ax2.axvspan(4, 5, color="tab:red", alpha=0.15, label="oclusion")
    ax2.set_xlabel("tiempo [s]")
    ax2.set_ylabel("error [px]")
    ax2.legend()
    ax2.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(IMG, "B_kalman_video.png"), dpi=130, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------
# C) EKF de pose + mapa de ocupacion
# ---------------------------------------------------------------------------
ANCHO, ALTO = 400.0, 300.0         # salon simulado [cm]
PAREDES = [((0, 0), (ANCHO, 0)), ((ANCHO, 0), (ANCHO, ALTO)),
           ((ANCHO, ALTO), (0, ALTO)), ((0, ALTO), (0, 0))]
CAJA = [((180, 130), (220, 130)), ((220, 130), (220, 170)),
        ((220, 170), (180, 170)), ((180, 170), (180, 130))]   # obstaculo NO conocido
RANGO_MAX = 250.0
# (dx, dy, angulo) de cada sensor respecto al centro del robot
SENSORES = [(11.25, 0.0, 0.0), (0.0, 10.0, np.pi / 2), (0.0, -10.0, -np.pi / 2)]


def rayo(px, py, ang, segmentos):
    """Distancia al primer segmento y el coseno de incidencia (para el HC-SR04)."""
    dx, dy = np.cos(ang), np.sin(ang)
    mejor, cos_inc = np.inf, 1.0
    for (x1, y1), (x2, y2) in segmentos:
        ex, ey = x2 - x1, y2 - y1
        den = dx * ey - dy * ex
        if abs(den) < 1e-9:
            continue
        tr = ((x1 - px) * ey - (y1 - py) * ex) / den
        ts = ((x1 - px) * dy - (y1 - py) * dx) / den
        if tr > 0 and 0 <= ts <= 1 and tr < mejor:
            mejor = tr
            n = np.array([-ey, ex]) / np.hypot(ex, ey)
            cos_inc = abs(n @ np.array([dx, dy]))
    return mejor, cos_inc


def posicion_sensor(pose, s):
    x, y, th = pose
    dx, dy, a = s
    return (x + dx * np.cos(th) - dy * np.sin(th),
            y + dx * np.sin(th) + dy * np.cos(th), th + a)


def medir_real(pose, rng):
    """Lo que leeria el HC-SR04 de verdad: paredes + caja, ruido y rebotes."""
    out = []
    for s in SENSORES:
        sx, sy, sa = posicion_sensor(pose, s)
        d, c = rayo(sx, sy, sa, PAREDES + CAJA)
        if d > RANGO_MAX:
            out.append(SIN_LECTURA)
        elif c < np.cos(np.radians(35)) and rng.random() < 0.7:
            out.append(SIN_LECTURA)       # incidencia oblicua: el eco se va de lado
        else:
            out.append(d + rng.normal(0, 2.0))
    return out


def h_paredes(pose, s):
    """Modelo de medicion del EKF: solo conoce las 4 paredes."""
    sx, sy, sa = posicion_sensor(pose, s)
    return rayo(sx, sy, sa, PAREDES)[0]


def plan_rectangulo(vueltas=2):
    """Secuencia (v [cm/s], w [rad/s], duracion [s]) como avance/giro por tiempo."""
    tramos = []
    for _ in range(vueltas):
        for largo in (200, 150, 200, 150):
            tramos.append((20.0, 0.0, largo / 20.0))
            tramos.append((0.0, np.pi / 4, 2.0))       # 90 grados a la izquierda
    return tramos


class Ocupacion:
    def __init__(self, celda=5.0):
        self.c = celda
        self.L = np.zeros((int(ALTO / celda), int(ANCHO / celda)))

    def actualizar(self, pose, lecturas):
        for s, d in zip(SENSORES, lecturas):
            if d == SIN_LECTURA:
                continue
            sx, sy, sa = posicion_sensor(pose, s)
            alcance = min(d, RANGO_MAX)
            for r in np.arange(0, alcance - self.c, self.c * 0.5):   # libres
                self._suma(sx + r * np.cos(sa), sy + r * np.sin(sa), -0.4)
            if d < RANGO_MAX:
                self._suma(sx + d * np.cos(sa), sy + d * np.sin(sa), +0.9)  # ocupada

    def _suma(self, x, y, v):
        i, j = int(y // self.c), int(x // self.c)
        if 0 <= i < self.L.shape[0] and 0 <= j < self.L.shape[1]:
            self.L[i, j] = np.clip(self.L[i, j] + v, -5, 5)

    def probabilidad(self):
        return 1.0 - 1.0 / (1.0 + np.exp(self.L))


def demo_c(rng):
    dt = 0.1
    periodo_sensores = 3                 # una ronda de 3 sensores cada 0.3 s
    verdad = np.array([100.0, 75.0, 0.0])
    odo = verdad.copy()                  # "dead reckoning" por tiempo
    ekf = verdad.copy()
    P = np.diag([4.0, 4.0, np.radians(2) ** 2])

    mapa_odo, mapa_ekf, mapa_real = Ocupacion(), Ocupacion(), Ocupacion()
    hist = {"verdad": [], "odo": [], "ekf": [], "sig": []}
    aceptadas = rechazadas = 0
    k = 0

    for v, w, dur in plan_rectangulo():
        for _ in range(int(round(dur / dt))):
            # Movimiento real: el robot avanza 8 % menos y gira 6 % de mas
            vr = v * 0.92 + rng.normal(0, 0.5)
            wr = w * 1.06 + rng.normal(0, 0.01)
            verdad = verdad + [vr * dt * np.cos(verdad[2]), vr * dt * np.sin(verdad[2]), wr * dt]

            # Odometria por tiempo (lo que hoy cree el robot)
            odo = odo + [v * dt * np.cos(odo[2]), v * dt * np.sin(odo[2]), w * dt]

            # EKF: prediccion con el mismo modelo
            th = ekf[2]
            ekf = ekf + [v * dt * np.cos(th), v * dt * np.sin(th), w * dt]
            F = np.array([[1, 0, -v * dt * np.sin(th)], [0, 1, v * dt * np.cos(th)], [0, 0, 1]])
            V = np.array([[dt * np.cos(th), 0], [dt * np.sin(th), 0], [0, dt]])
            M = np.diag([(0.12 * abs(v) + 0.5) ** 2, (0.10 * abs(w) + 0.01) ** 2])
            P = F @ P @ F.T + V @ M @ V.T

            k += 1
            if k % periodo_sensores == 0:
                z = medir_real(verdad, rng)
                for s, zi in zip(SENSORES, z):
                    if zi == SIN_LECTURA:
                        continue
                    hx = h_paredes(ekf, s)
                    if not np.isfinite(hx) or hx > RANGO_MAX:
                        continue
                    # Jacobiano numerico de h respecto a (x, y, theta)
                    H = np.zeros(3)
                    for j, eps in enumerate((0.5, 0.5, 1e-3)):
                        e = np.zeros(3)
                        e[j] = eps
                        H[j] = (h_paredes(ekf + e, s) - h_paredes(ekf - e, s)) / (2 * eps)
                    R = 3.0 ** 2
                    y = zi - hx
                    S = H @ P @ H + R
                    if y * y / S > CHI2_1GL_99:     # p. ej. eco de la caja
                        rechazadas += 1
                        continue
                    K = P @ H / S
                    ekf = ekf + K * y
                    P = (np.eye(3) - np.outer(K, H)) @ P
                    aceptadas += 1
                mapa_odo.actualizar(odo, z)
                mapa_ekf.actualizar(ekf, z)
                mapa_real.actualizar(verdad, z)

            hist["verdad"].append(verdad.copy())
            hist["odo"].append(odo.copy())
            hist["ekf"].append(ekf.copy())
            hist["sig"].append(np.sqrt(P[0, 0] + P[1, 1]))

    Vd, Od, Ed = (np.array(hist[n]) for n in ("verdad", "odo", "ekf"))
    e_odo = np.hypot(*(Od[:, :2] - Vd[:, :2]).T)
    e_ekf = np.hypot(*(Ed[:, :2] - Vd[:, :2]).T)
    print("[C] Error final de posicion: odometria por tiempo %.1f cm | EKF %.1f cm"
          % (e_odo[-1], e_ekf[-1]))
    print("[C] Error final de rumbo   : odometria %.1f grados | EKF %.1f grados"
          % (np.degrees(abs(Od[-1, 2] - Vd[-1, 2])), np.degrees(abs(Ed[-1, 2] - Vd[-1, 2]))))
    print("[C] Mediciones aceptadas %d, rechazadas por la compuerta %d (eco de la caja)"
          % (aceptadas, rechazadas))

    fig, axs = plt.subplots(2, 2, figsize=(13, 10))
    ax = axs[0, 0]
    for (a, b) in PAREDES + CAJA:
        ax.plot([a[0], b[0]], [a[1], b[1]], "k-", lw=2)
    ax.plot(Vd[:, 0], Vd[:, 1], "k--", lw=1, label="real")
    ax.plot(Od[:, 0], Od[:, 1], color="tab:orange", label="odometria por tiempo")
    ax.plot(Ed[:, 0], Ed[:, 1], color="tab:blue", label="EKF + ultrasonicos")
    ax.set_aspect("equal")
    ax.set_title("C) Trayectoria (2 vueltas)")
    ax.legend(fontsize=8)

    ax = axs[0, 1]
    tt = np.arange(len(e_odo)) * dt
    ax.plot(tt, e_odo, color="tab:orange", label="odometria")
    ax.plot(tt, e_ekf, color="tab:blue", label="EKF")
    ax.plot(tt, 2 * np.array(hist["sig"]), ":", color="tab:blue", label="EKF 2 sigma (P)")
    ax.set_xlabel("tiempo [s]")
    ax.set_ylabel("error de posicion [cm]")
    ax.legend()
    ax.grid(alpha=0.3)

    ext = [0, ANCHO, 0, ALTO]
    for ax, mp, tit in ((axs[1, 0], mapa_odo, "Mapa con pose de odometria"),
                        (axs[1, 1], mapa_ekf, "Mapa con pose del EKF")):
        ax.imshow(mp.probabilidad(), origin="lower", extent=ext, cmap="gray_r", vmin=0, vmax=1)
        for (a, b) in PAREDES + CAJA:
            ax.plot([a[0], b[0]], [a[1], b[1]], "r-", lw=0.6, alpha=0.6)
        ax.set_title(tit + " (rojo = real)")
    fig.tight_layout()
    fig.savefig(os.path.join(IMG, "C_ekf_pose_y_mapa.png"), dpi=130)
    plt.close(fig)


# ---------------------------------------------------------------------------
# D) Sintonia: que pasa al mover Q (sigma_acel) con el mismo R
# ---------------------------------------------------------------------------
def demo_d(rng):
    dt = 0.08
    t = np.arange(0, 9, dt)
    # Se acerca a 20 cm/s, se detiene 2 s y luego se aleja a 25 cm/s
    verdad = np.where(t < 3, 150 - 20 * t,
                      np.where(t < 5, 90.0, 90 + 25 * (t - 5)))
    z = verdad + rng.normal(0, 2.0, t.size)

    casos = [(2.0, "Q muy chica (sigma_a = 2): suave pero se atrasa en cada cambio"),
             (25.0, "Q adecuada (sigma_a = 25)"),
             (400.0, "Q muy grande (sigma_a = 400): sigue al ruido")]
    fig, axs = plt.subplots(3, 1, figsize=(10, 8), sharex=True)
    for ax, (sa, titulo) in zip(axs, casos):
        kf = Kalman1DVel(z[0], sigma_med=2.0, sigma_acel=sa, compuerta=False)
        est = []
        for zi in z:
            kf.predecir(dt)
            kf.corregir(zi)
            est.append(kf.x[0])
        est = np.array(est)
        e = rmse(est, verdad)
        print("[D] sigma_a = %5.0f -> RMSE %.2f cm" % (sa, e))
        ax.plot(t, z, ".", color="0.65", ms=3, label="HC-SR04 (sigma = 2 cm)")
        ax.plot(t, verdad, "k--", lw=1, label="real")
        ax.plot(t, est, color="tab:blue", lw=1.8, label="Kalman")
        ax.set_title("%s   |   RMSE = %.2f cm" % (titulo, e), fontsize=10)
        ax.set_ylabel("distancia [cm]")
        ax.grid(alpha=0.3)
        ax.set_ylim(80, 200)
    axs[0].legend(loc="upper center", fontsize=8)
    axs[-1].set_xlabel("tiempo [s]")
    fig.tight_layout()
    fig.savefig(os.path.join(IMG, "D_sintonia_Q.png"), dpi=130)
    plt.close(fig)


# ---------------------------------------------------------------------------
# E) La incertidumbre en el tiempo: "diente de sierra" de P
# ---------------------------------------------------------------------------
def demo_e():
    dt = 0.1
    q = (8.0 * dt) ** 2         # el modelo se equivoca ~8 cm/s
    R = 2.0 ** 2                # HC-SR04, sigma = 2 cm
    P = 1.0
    ts, sig = [0.0], [1.0]
    marcas = []
    for k in range(1, 121):
        t = k * dt
        P = P + q                                 # prediccion: crece
        ts.append(t)
        sig.append(np.sqrt(P))
        hueco = 5.0 <= t < 8.0                    # 3 s sin mediciones
        if k % 5 == 0 and not hueco:              # una medicion cada 0.5 s
            K = P / (P + R)
            P = (1 - K) * P                       # correccion: baja
            ts.append(t)
            sig.append(np.sqrt(P))
            marcas.append(t)

    fig, ax = plt.subplots(figsize=(10, 3.8))
    ax.plot(ts, sig, color="tab:purple", lw=1.8)
    ax.axvspan(5.0, 8.0, color="tab:orange", alpha=0.12)
    for m in marcas:
        ax.axvline(m, color="tab:green", alpha=0.15, lw=1)
    ax.axhline(2.0, color="tab:blue", ls=":", lw=1)
    ax.text(9.0, 2.75, "sigma del sensor (2 cm)", color="tab:blue", fontsize=8)
    ax.text(6.5, max(sig) * 0.92, "sin mediciones:\nsolo se predice\ny P crece", ha="center",
            fontsize=9, color="tab:orange")
    ax.annotate("cada medicion baja P", xy=(2.5, sig[ts.index(2.5) + 1]), xytext=(1.0, 3.6),
                arrowprops=dict(arrowstyle="->", color="tab:green"), color="tab:green", fontsize=9)
    ax.set_xlabel("tiempo [s]")
    ax.set_ylabel("sigma de la estimacion [cm]")
    ax.set_ylim(0, max(sig) * 1.08)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(IMG, "E_diente_de_sierra.png"), dpi=130)
    plt.close(fig)
    print("[E] sigma estable con mediciones: %.2f cm | al final del hueco: %.2f cm"
          % (sig[ts.index(4.5) + 1], max(sig)))


# ---------------------------------------------------------------------------
# F) Elipses de incertidumbre del EKF de pose
# ---------------------------------------------------------------------------
def _elipse(ax, P2, centro, **kw):
    from matplotlib.patches import Ellipse
    val, vec = np.linalg.eigh(P2)
    ang = np.degrees(np.arctan2(vec[1, 1], vec[0, 1]))
    w, h = 2 * 2 * np.sqrt(val[1]), 2 * 2 * np.sqrt(val[0])     # 2 sigma
    ax.add_patch(Ellipse(centro, w, h, angle=ang, fill=False, **kw))


def demo_f():
    dt, v = 0.1, 20.0
    x = np.array([0.0, 0.0, 0.0])
    P = np.diag([1.0, 1.0, np.radians(1) ** 2])
    M = np.diag([6.0 ** 2, 0.15 ** 2])           # sigma_v = 6 cm/s, sigma_w = 0.15 rad/s
    PARED_X, PARED_Y, R = 150.0, 60.0, 2.0 ** 2
    hist = [(x.copy(), P.copy())]
    for k in range(60):                           # 6 s en linea recta
        th = x[2]
        x = x + [v * dt * np.cos(th), v * dt * np.sin(th), 0.0]
        F = np.array([[1, 0, -v * dt * np.sin(th)], [0, 1, v * dt * np.cos(th)], [0, 0, 1]])
        V = np.array([[dt * np.cos(th), 0], [dt * np.sin(th), 0], [0, dt]])
        P = F @ P @ F.T + V @ M @ V.T
        if (k + 1) % 10 == 0:
            hist.append((x.copy(), P.copy()))

    def corregir(P, H):
        S = H @ P @ H + R
        K = P @ H / S
        return (np.eye(3) - np.outer(K, H)) @ P

    P_avance = P.copy()
    P_frente = corregir(P_avance, np.array([-1.0, 0.0, 0.0]))     # pared de enfrente
    P_lado = corregir(P_frente, np.array([0.0, -1.0, 0.0]))       # pared izquierda

    def s(P):
        return np.sqrt(P[0, 0]), np.sqrt(P[1, 1]), np.degrees(np.sqrt(P[2, 2]))
    for nombre, PP in (("despues de avanzar", P_avance), ("+ pared de enfrente", P_frente),
                       ("+ pared izquierda", P_lado)):
        print("[F] %-20s sigma_x %.1f cm  sigma_y %.1f cm  sigma_theta %.1f grados" % ((nombre,) + s(PP)))

    fig, axs = plt.subplots(1, 3, figsize=(13, 4.4), gridspec_kw={"width_ratios": [2.2, 1, 1]})
    ax = axs[0]
    ax.plot([h[0][0] for h in hist], [h[0][1] for h in hist], "k-", lw=1)
    for xi, Pi in hist:
        _elipse(ax, Pi[:2, :2], xi[:2], color="tab:red", lw=1.5)
        ax.plot(*xi[:2], "ko", ms=3)
    ax.axvline(PARED_X, color="0.3", lw=3)
    ax.axhline(PARED_Y, color="0.3", lw=3)
    ax.text(PARED_X - 3, 25, "pared de\nenfrente", ha="right", fontsize=8)
    ax.text(5, PARED_Y - 8, "pared izquierda", fontsize=8)
    ax.set_xlim(-10, 160)
    ax.set_ylim(-35, 65)
    ax.set_aspect("equal")
    ax.set_title("1) Avanza 6 s sin medir: la elipse (2 sigma) crece,\nsobre todo de lado", fontsize=10)

    zoom = dict(xlim=(x[0] - 22, x[0] + 22), ylim=(-22, 22))
    for ax, antes, despues, titulo in (
            (axs[1], P_avance, P_frente, "2) Mide la pared de enfrente:\nse encoge solo en x"),
            (axs[2], P_frente, P_lado, "3) Mide la pared izquierda:\nse encoge en y (y en theta)")):
        _elipse(ax, antes[:2, :2], x[:2], color="0.6", lw=1.2, ls="--")
        _elipse(ax, despues[:2, :2], x[:2], color="tab:green", lw=2)
        ax.plot(*x[:2], "ko", ms=3)
        ax.set(**zoom)
        ax.set_aspect("equal")
        ax.set_title(titulo, fontsize=10)
        sx, sy, st = s(despues)
        ax.text(0.03, 0.04, "sigma_x %.1f cm\nsigma_y %.1f cm\nsigma_theta %.1f grados" % (sx, sy, st),
                transform=ax.transAxes, fontsize=8, va="bottom")
    axs[1].annotate("", xy=(x[0] + 18, 15), xytext=(x[0] + 4, 15),
                    arrowprops=dict(arrowstyle="->", color="tab:blue"))
    axs[1].text(x[0] + 4, 17, "sensor frontal", color="tab:blue", fontsize=8)
    axs[2].annotate("", xy=(x[0] - 15, 18), xytext=(x[0] - 15, 4),
                    arrowprops=dict(arrowstyle="->", color="tab:blue"))
    axs[2].text(x[0] - 13, 10, "sensor\nizquierdo", color="tab:blue", fontsize=8)
    for ax in axs:
        ax.set_xlabel("x [cm]")
        ax.grid(alpha=0.25)
    axs[0].set_ylabel("y [cm]")
    fig.tight_layout()
    fig.savefig(os.path.join(IMG, "F_elipses_incertidumbre.png"), dpi=130)
    plt.close(fig)


if __name__ == "__main__":
    rng = np.random.default_rng(7)
    demo_a(rng)
    demo_b(rng)
    demo_c(rng)
    demo_d(np.random.default_rng(11))
    demo_e()
    demo_f()
    print("Graficas en", IMG)
