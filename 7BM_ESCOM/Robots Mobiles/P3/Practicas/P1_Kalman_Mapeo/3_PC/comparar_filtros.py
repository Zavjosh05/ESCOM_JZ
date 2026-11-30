"""
Comparacion fuera de linea: sin filtro vs media movil vs Kalman (inciso A, apunte p. 20).

Procesa la MISMA secuencia de lecturas crudas con cada filtro, para que la
comparacion sea equivalente. La referencia fisica (columna d_ref, medida con
regla) solo se usa para evaluar, nunca la ve el filtro.

Entrada: CSV con columnas t_ms,sensor,z_cm,valida[,d_ref] (sirve la salida de
Calibracion_R o la bitacora del robot). Para medir el RETARDO, grabar un
cambio real de distancia (mover el robot o la pared) y cambiar d_ref con la
orden d<cm> al momento de moverlo.

    python comparar_filtros.py datos/escalon_F.csv --sensor F --R 0.5
    python comparar_filtros.py datos/escalon_F.csv --sensor F --calib datos/calibracion_R.json
    python comparar_filtros.py --demo                 (secuencia sintetica 20 -> 40 -> 25 cm)

Metricas por filtro: MAE contra la regla, desviacion en tramos estaticos,
retardo t90 en cada escalon (tiempo hasta cubrir el 90 % del cambio) y
numero de muestras sin estimacion. Tambien guarda el CSV filtrado con el
formato de bitacora del apunte (t_ms,sensor,z_cm,valida,x_cm,P_cm2,K).
"""

import argparse
import csv
import json
import os
import sys

import numpy as np

from filtros import FiltroMedia, KalmanEscalar


def leer(ruta, sensor):
    t, z, v, ref = [], [], [], []
    with open(ruta, encoding="utf-8", errors="replace") as f:
        lineas = [l for l in f if l.strip() and not l.startswith("#")]
    lector = csv.DictReader(lineas)
    for r in lector:
        if r.get("sensor", "").strip().upper() != sensor:
            continue
        try:
            t.append(int(r["t_ms"]))
            z.append(float(r.get("z_cm") or r.get("z") or 0))
            v.append(str(r.get("valida", "1")).strip() == "1")
            d = r.get("d_ref")
            ref.append(float(d) if d not in (None, "") else np.nan)
        except (KeyError, ValueError):
            continue
    return np.array(t), np.array(z), np.array(v, bool), np.array(ref, float)


def demo(ruta, rng=np.random.default_rng(5)):
    """Secuencia sintetica: estatico 20, escalon a 40, rampa a 25 (robot moviendose)."""
    dt = 75
    t = np.arange(0, 12000, dt)
    ref = np.where(t < 4000, 20.0, np.where(t < 7000, 40.0, np.clip(40 - (t - 7000) * 0.006, 25, 40)))
    z = ref + rng.normal(0, 1.2, t.size)
    valida = rng.random(t.size) > 0.05
    espurio = rng.random(t.size) < 0.03
    z[espurio] += rng.uniform(8, 30, espurio.sum())     # ecos falsos
    z[~valida] = 0
    with open(ruta, "w", encoding="utf-8") as f:
        f.write("t_ms,sensor,z_cm,valida,d_ref\n")
        for ti, zi, vi, ri in zip(t, z, valida, ref):
            f.write("%d,F,%.2f,%d,%.1f\n" % (ti, zi, vi, ri))
    return ruta


def aplicar(nombre, z, v, R, Q=None, n_media=None):
    est, P, K = np.full(z.size, np.nan), np.full(z.size, np.nan), np.full(z.size, np.nan)
    if nombre == "crudo":
        est[v] = z[v]
    elif n_media:
        m = FiltroMedia(n_media)
        for i in range(z.size):
            m.agregar(z[i], v[i])
            if m.lista:
                est[i] = m.valor
    else:
        k = KalmanEscalar(Q, R)
        for i in range(z.size):
            k.paso(z[i], v[i])
            if k.listo:
                est[i], P[i], K[i] = k.x_est, k.P_est, k.K
    return est, P, K


def escalones(t, ref, minimo=3.0):
    """Indices donde la referencia cambia al menos 'minimo' cm de golpe."""
    out = []
    for i in range(1, ref.size):
        if np.isfinite(ref[i]) and np.isfinite(ref[i - 1]) and abs(ref[i] - ref[i - 1]) >= minimo:
            out.append(i)
    return out


def metricas(t, est, ref):
    ok = np.isfinite(est) & np.isfinite(ref)
    mae = float(np.mean(np.abs(est[ok] - ref[ok]))) if ok.any() else np.nan
    # Dispersion en tramos estaticos (referencia constante, sin los 1.5 s despues de un cambio)
    disp = []
    cambios = escalones(t, ref, 0.01)
    for a, b in zip([0] + cambios, cambios + [ref.size]):
        seg = slice(a, b)
        tt, ee, rr = t[seg], est[seg], ref[seg]
        if len(set(np.round(rr[np.isfinite(rr)], 3))) != 1:
            continue
        sel = (tt - tt[0] > 1500) & np.isfinite(ee)
        if sel.sum() > 3:
            disp.append(float(np.std(ee[sel])))
    # Retardo t90 en cada escalon
    t90 = []
    for i in escalones(t, ref):
        antes, despues = ref[i - 1], ref[i]
        meta = antes + 0.9 * (despues - antes)
        sig = (despues > antes)
        for j in range(i, ref.size):
            if np.isfinite(est[j]) and ((est[j] >= meta) if sig else (est[j] <= meta)):
                t90.append(t[j] - t[i])
                break
    return dict(MAE=mae, desv_estatica=float(np.mean(disp)) if disp else np.nan,
                t90_ms=float(np.mean(t90)) if t90 else np.nan, sin_estimacion=int(np.isnan(est).sum()))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("archivo", nargs="?")
    ap.add_argument("--sensor", default="F")
    ap.add_argument("--R", type=float, help="varianza del sensor [cm^2]")
    ap.add_argument("--calib", help="calibracion_R.json de analizar_R.py (toma R del sensor)")
    ap.add_argument("--Q", type=float, nargs="+", default=[0.1, 1.0, 4.0])
    ap.add_argument("--media", type=int, nargs="+", default=[5])
    ap.add_argument("--salida", default="datos")
    ap.add_argument("--demo", action="store_true")
    a = ap.parse_args()
    os.makedirs(a.salida, exist_ok=True)
    s = a.sensor.upper()

    ruta = demo(os.path.join(a.salida, "escalon_demo.csv")) if a.demo else a.archivo
    if not ruta:
        ap.error("indique un archivo o --demo")
    R = a.R
    if R is None and a.calib:
        R = json.load(open(a.calib, encoding="utf-8"))["por_sensor"][s]["R"]
    if R is None:
        R = 1.44 if a.demo else 4.0
        print("Aviso: sin --R ni --calib; se usa R = %.2f cm^2" % R)

    t, z, v, ref = leer(ruta, s)
    if not t.size:
        sys.exit("No hay lecturas del sensor %s en %s" % (s, ruta))

    variantes = [("crudo", dict())] + [("media %d" % n, dict(n_media=n)) for n in a.media] + \
                [("Kalman Q=%g" % q, dict(Q=q)) for q in a.Q]
    resultados = {}
    print("\nSensor %s · R = %.3f cm^2 · %d muestras (%d invalidas)\n" % (s, R, t.size, (~v).sum()))
    print("%-14s %8s %12s %9s %10s" % ("filtro", "MAE[cm]", "desv_est[cm]", "t90[ms]", "sin_est"))
    for nombre, kw in variantes:
        est, P, K = aplicar("crudo" if nombre == "crudo" else nombre, z, v, R, **kw)
        m = metricas(t, est, ref)
        resultados[nombre] = (est, P, K, m)
        print("%-14s %8.2f %12.2f %9.0f %10d" % (nombre, m["MAE"], m["desv_estatica"], m["t90_ms"], m["sin_estimacion"]))

    base = os.path.splitext(os.path.basename(ruta))[0]
    # CSV con formato de bitacora (Kalman con el Q de en medio)
    qmed = sorted(a.Q)[len(a.Q) // 2]
    est, P, K, _ = resultados["Kalman Q=%g" % qmed]
    with open(os.path.join(a.salida, base + "_kalman.csv"), "w", encoding="utf-8") as f:
        f.write("t_ms,sensor,z_cm,valida,x_cm,P_cm2,K\n")
        for i in range(t.size):
            f.write("%d,%s,%.2f,%d,%.2f,%.3f,%.4f\n" % (t[i], s, z[i], v[i], est[i], P[i], K[i]))

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(11, 4.8))
    ts = (t - t[0]) / 1000
    ax.plot(ts[v], z[v], ".", color="0.6", ms=4, label="crudo")
    if np.isfinite(ref).any():
        ax.step(ts, ref, "k--", lw=1, where="post", label="regla (referencia)")
    colores = ["tab:orange", "tab:red", "tab:green", "tab:blue", "tab:purple", "tab:cyan"]
    for c, (nombre, (est, _, _, m)) in zip(colores, [x for x in resultados.items() if x[0] != "crudo"]):
        ax.plot(ts, est, color=c, lw=1.6, label="%s  (MAE %.2f, t90 %.0f ms)" % (nombre, m["MAE"], m["t90_ms"]))
    ax.set_xlabel("tiempo [s]")
    ax.set_ylabel("distancia [cm]")
    ax.set_title("Sensor %s · mismas lecturas, distintos filtros (R = %.2f cm²)" % (s, R))
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8, loc="best")
    fig.tight_layout()
    png = os.path.join(a.salida, base + "_comparacion.png")
    fig.savefig(png, dpi=130)
    plt.close(fig)
    print("\nGuardado: %s y %s" % (png, os.path.join(a.salida, base + "_kalman.csv")))


if __name__ == "__main__":
    main()
