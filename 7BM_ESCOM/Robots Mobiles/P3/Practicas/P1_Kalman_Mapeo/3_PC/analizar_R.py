"""
Estimacion de R (y del sesgo) de cada HC-SR04 a partir de lecturas crudas.

Entrada: lo que imprime 1_UNO/Calibracion_R (lineas t_ms,sensor,eco_us,z_cm,valida,d_ref;
las que empiezan con '#' se ignoran). Pueden ser varios archivos, uno por distancia.

    python analizar_R.py datos/R_20cm.csv datos/R_40cm.csv datos/R_60cm.csv
    python analizar_R.py --puerto COM5 --guardar datos/R_crudo.csv     (captura directa; requiere pyserial)
    python analizar_R.py --demo                                         (datos sinteticos, para probar)

Salida:
  - tabla por sensor y distancia: validas, % invalidas, media, sesgo, desviacion, R
  - R por sensor = varianza combinada de todas las distancias (apunte p. 14)
  - ajuste lineal z = a*d + b si hay 2+ distancias (para corregir el sesgo)
  - calibracion_R.json y una grafica PNG
"""

import argparse
import csv
import json
import os
import sys

import numpy as np

SENSORES = ("F", "I", "D")
NOMBRE = {"F": "frontal", "I": "izquierdo", "D": "derecho"}


def leer(archivos):
    filas = []
    for ruta in archivos:
        with open(ruta, encoding="utf-8", errors="replace") as f:
            for linea in f:
                linea = linea.strip()
                if not linea or linea.startswith("#") or linea.startswith("t_ms"):
                    continue
                partes = linea.split(",")
                if len(partes) < 6:
                    continue
                try:
                    filas.append(dict(t_ms=int(partes[0]), sensor=partes[1].strip().upper(),
                                      eco_us=int(partes[2]), z=float(partes[3]),
                                      valida=partes[4].strip() == "1", d_ref=float(partes[5])))
                except ValueError:
                    continue
    return filas


def capturar(puerto, destino, baud=115200):
    try:
        import serial
    except ImportError:
        sys.exit("Falta pyserial:  pip install pyserial")
    print("Leyendo %s; escribir ordenes en el Monitor Serie no es posible aqui:" % puerto)
    print("  configure d/s/n antes, o escriba aqui la orden y Enter (Ctrl+C termina).")
    import threading
    s = serial.Serial(puerto, baud, timeout=0.2)
    def teclado():
        for linea in sys.stdin:
            s.write((linea.strip() + "\n").encode())
    threading.Thread(target=teclado, daemon=True).start()
    with open(destino, "a", encoding="utf-8") as f:
        try:
            while True:
                l = s.readline().decode(errors="replace").strip()
                if l:
                    print(l)
                    f.write(l + "\n")
                    f.flush()
        except KeyboardInterrupt:
            pass
    return destino


def demo(ruta):
    """Datos sinteticos con sesgo, ruido distinto por sensor y algunas lecturas invalidas."""
    rng = np.random.default_rng(3)
    params = {"F": (1.02, 0.6, 0.8), "I": (1.00, -0.4, 1.1), "D": (0.98, 0.9, 1.5)}   # ganancia, offset, sigma
    t = 0
    with open(ruta, "w", encoding="utf-8") as f:
        f.write("t_ms,sensor,eco_us,z_cm,valida,d_ref\n")
        for d in (20.0, 40.0, 60.0):
            for _ in range(50):
                for s in SENSORES:
                    a, b, sig = params[s]
                    t += 25
                    if rng.random() < 0.04:
                        f.write("%d,%s,0,0.00,0,%.1f\n" % (t, s, d))
                        continue
                    z = a * d + b + rng.normal(0, sig)
                    f.write("%d,%s,%d,%.2f,1,%.1f\n" % (t, s, int(z * 2 / 0.0343), z, d))
    return ruta


def analizar(filas):
    res = {"por_distancia": [], "por_sensor": {}}
    for s in SENSORES:
        dists = sorted({r["d_ref"] for r in filas if r["sensor"] == s})
        if not dists:
            continue
        sumas_var, gl, xs, ys = 0.0, 0, [], []
        for d in dists:
            todas = [r for r in filas if r["sensor"] == s and r["d_ref"] == d]
            z = np.array([r["z"] for r in todas if r["valida"]])
            inval = len(todas) - len(z)
            if len(z) < 2:
                continue
            var = float(np.var(z, ddof=1))
            res["por_distancia"].append(dict(sensor=s, d_ref=d, validas=int(len(z)), invalidas=int(inval),
                                             pct_invalidas=round(100.0 * inval / len(todas), 1),
                                             media=round(float(z.mean()), 3), sesgo=round(float(z.mean() - d), 3),
                                             desv=round(float(np.sqrt(var)), 3), R=round(var, 4)))
            sumas_var += var * (len(z) - 1)
            gl += len(z) - 1
            xs += [d] * len(z)
            ys += list(z)
        if not gl:
            continue
        info = dict(R=round(sumas_var / gl, 4), desv=round(float(np.sqrt(sumas_var / gl)), 3),
                    distancias=dists)
        if len(set(xs)) >= 2:
            a, b = np.polyfit(xs, ys, 1)
            info["ajuste_z_igual_a_por_d_mas_b"] = dict(a=round(float(a), 5), b=round(float(b), 4))
        res["por_sensor"][s] = info
    return res


def imprimir(res):
    print("\n%-3s %7s %7s %6s %8s %8s %7s %8s" % ("s", "d_ref", "valid", "%inv", "media", "sesgo", "desv", "R"))
    for r in res["por_distancia"]:
        print("%-3s %7.1f %7d %6.1f %8.2f %8.2f %7.3f %8.3f" % (
            r["sensor"], r["d_ref"], r["validas"], r["pct_invalidas"], r["media"], r["sesgo"], r["desv"], r["R"]))
    print("\nR recomendada por sensor (varianza combinada):")
    for s, info in res["por_sensor"].items():
        extra = ""
        if "ajuste_z_igual_a_por_d_mas_b" in info:
            aj = info["ajuste_z_igual_a_por_d_mas_b"]
            extra = "   ajuste z = %.4f*d %+.3f  ->  d = (z %+.3f) / %.4f" % (aj["a"], aj["b"], -aj["b"], aj["a"])
        print("  %s (%s): R = %.3f cm^2  (sigma %.2f cm)%s" % (s, NOMBRE[s], info["R"], info["desv"], extra))


def graficar(filas, res, ruta):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    sens = [s for s in SENSORES if s in res["por_sensor"]]
    fig, axs = plt.subplots(1, len(sens), figsize=(4.2 * len(sens), 4), squeeze=False)
    for ax, s in zip(axs[0], sens):
        dists = res["por_sensor"][s]["distancias"]
        datos = [[r["z"] - d for r in filas if r["sensor"] == s and r["d_ref"] == d and r["valida"]]
                 for d in dists]
        ax.boxplot(datos, tick_labels=["%g cm" % d for d in dists])
        ax.axhline(0, color="k", lw=0.8, ls="--")
        ax.set_title("%s: R = %.2f cm²" % (NOMBRE[s], res["por_sensor"][s]["R"]))
        ax.set_ylabel("lectura − regla [cm]")
        ax.grid(alpha=0.3)
    fig.suptitle("Error de las lecturas crudas por distancia (la caja muestra el sesgo y la dispersión)")
    fig.tight_layout()
    fig.savefig(ruta, dpi=130)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("archivos", nargs="*")
    ap.add_argument("--puerto")
    ap.add_argument("--guardar", default="datos/R_crudo.csv")
    ap.add_argument("--demo", action="store_true")
    ap.add_argument("--salida", default="datos")
    a = ap.parse_args()
    os.makedirs(a.salida, exist_ok=True)

    archivos = list(a.archivos)
    if a.demo:
        archivos = [demo(os.path.join(a.salida, "R_demo.csv"))]
    elif a.puerto:
        os.makedirs(os.path.dirname(a.guardar) or ".", exist_ok=True)
        archivos = [capturar(a.puerto, a.guardar)]
    if not archivos:
        ap.error("indique archivos CSV, --puerto o --demo")

    filas = leer(archivos)
    if not filas:
        sys.exit("No hay lecturas en los archivos")
    res = analizar(filas)
    imprimir(res)
    pref = "demo_" if a.demo else ""
    js = os.path.join(a.salida, pref + "calibracion_R.json")
    with open(js, "w", encoding="utf-8") as f:
        json.dump(res, f, indent=2, ensure_ascii=False)
    png = os.path.join(a.salida, pref + "calibracion_R.png")
    graficar(filas, res, png)
    print("\nGuardado: %s, %s" % (js, png))


if __name__ == "__main__":
    main()
