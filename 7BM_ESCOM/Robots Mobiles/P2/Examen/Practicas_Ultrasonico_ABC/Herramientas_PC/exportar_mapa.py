#!/usr/bin/env python3
"""
Convierte el mapa que imprime el robot (? . # ^ > v <) en PNG, TXT y GIF.

    python exportar_mapa.py --archivo salida.txt          (texto del Monitor Serie)
    python exportar_mapa.py --puerto COM5                 (mapa guardado en la EEPROM)
    python exportar_mapa.py --puerto COM5 --escuchar 300 --orden G --gif

Con --puerto se abre sin DTR para no reiniciar el UNO y se manda "C".
Requisitos: matplotlib numpy pillow pyserial
"""
import argparse
import datetime
import os
import re
import sys
import time

import numpy as np

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap

N = 20  # se ajusta al mapa leido
FLECHAS = {"^": 0, ">": 1, "v": 2, "<": 3}
NOMBRES = {"NORTE": 0, "ESTE": 1, "SUR": 2, "OESTE": 3}
MARCAS = ["^", ">", "v", "<"]
RE_POSE = re.compile(r"pose=\((\d+),(\d+),(NORTE|ESTE|SUR|OESTE)\)")
RE_FILA = re.compile(r"^\s?(\d{1,2}) ([?.#^>v<]+)\s*$")


def limpiar(linea):
    """Quita el prefijo del ESP32 y los saltos de linea."""
    linea = linea.rstrip("\r\n")
    if linea.startswith("UNO> "):
        linea = linea[5:]
    return linea


def extraer_mapas(lineas):
    """Busca todos los mapas impresos. Regresa una lista de
    (celdas 20x20 de caracteres [y][x], pose (x,y,dir) o None, pose_texto)."""
    lineas = [limpiar(l) for l in lineas]
    mapas = []
    ultima_pose = None
    i = 0
    while i < len(lineas):
        m = RE_POSE.search(lineas[i])
        if m:
            ultima_pose = (int(m.group(1)), int(m.group(2)), NOMBRES[m.group(3)])
        if lineas[i].strip().startswith("0123456789"):
            n = len(lineas[i].strip())
            filas = {}
            j = i + 1
            while j < len(lineas) and len(filas) < n:
                f = RE_FILA.match(lineas[j])
                if not f or len(f.group(2)) != n:
                    break
                filas[int(f.group(1))] = f.group(2)
                j += 1
            if len(filas) == n and all(y in filas for y in range(n)):
                celdas = [[filas[y][x] for x in range(n)] for y in range(n)]
                robot = None
                for y in range(n):
                    for x in range(n):
                        if celdas[y][x] in FLECHAS:
                            robot = (x, y, FLECHAS[celdas[y][x]])
                mapas.append((celdas, robot, ultima_pose))
                i = j
                continue
        i += 1
    return mapas


def trayectoria(lineas):
    """Posiciones (x, y) de cada '# paso ... pose=(x,y,DIR)' en orden."""
    tray = []
    for l in lineas:
        m = RE_POSE.search(limpiar(l))
        if m:
            p = (int(m.group(1)), int(m.group(2)))
            if not tray or tray[-1] != p:
                tray.append(p)
    return tray


def dibujar(celdas, robot, tray, titulo, ruta):
    N = len(celdas)
    vista = np.full((N, N), 0.5)
    for y in range(N):
        for x in range(N):
            c = celdas[y][x]
            if c == "#":
                vista[y, x] = 0.0
            elif c == "." or c in FLECHAS:
                vista[y, x] = 1.0
    fig, ax = plt.subplots(figsize=(6.4, 6.6))
    ax.imshow(vista, origin="lower", cmap=ListedColormap(["#222222", "#9a9a9a", "#ffffff"]),
              vmin=0, vmax=1, extent=(-0.5, N - 0.5, -0.5, N - 0.5), interpolation="nearest")
    ax.set_xticks(range(0, N, 2))
    ax.set_yticks(range(0, N, 2))
    ax.set_xticks(np.arange(-0.5, N, 1), minor=True)
    ax.set_yticks(np.arange(-0.5, N, 1), minor=True)
    ax.grid(which="minor", color="#cccccc", lw=0.4)
    ax.tick_params(which="minor", length=0)
    if tray and len(tray) > 1:
        xs, ys = zip(*tray)
        ax.plot(xs, ys, "-", color="#2a9df4", lw=1.5, alpha=0.8, label="recorrido")
    if robot:
        ax.plot([robot[0]], [robot[1]], marker=MARCAS[robot[2]], color="#e8402a",
                markersize=13, markeredgecolor="k", ls="")
    libres = sum(r.count(".") for r in celdas)
    ocup = sum(r.count("#") for r in celdas)
    ax.set_title(f"{titulo}\nlibres {libres}  ocupadas {ocup}  desconocidas {N * N - libres - ocup - (1 if robot else 0)}",
                 fontsize=10)
    ax.set_xlabel("x (celdas, ESTE →)")
    ax.set_ylabel("y (celdas, NORTE →)")
    fig.tight_layout()
    fig.savefig(ruta, dpi=130)
    plt.close(fig)


def texto_mapa(celdas):
    N = len(celdas)
    out = ["   " + "".join(str(x % 10) for x in range(N))]
    for y in range(N - 1, -1, -1):
        out.append(f"{y:2d} " + "".join(celdas[y]))
    return "\n".join(out)


def capturar(puerto, segundos, ordenes):
    import serial  # pip install pyserial
    print(f"Abriendo {puerto}...")
    # Se abre con DTR apagado: en Windows esto suele evitar que el UNO se
    # reinicie al conectar. En Linux/Mac a veces se reinicia de todos modos;
    # no importa, el mapa esta en la EEPROM y la orden C lo recupera.
    s = serial.Serial()
    s.port = puerto
    s.baudrate = 115200
    s.timeout = 0.2
    s.dtr = False
    s.rts = False
    s.open()
    time.sleep(2.5)  # por si se reinicio: que termine el arranque del UNO
    lineas = []
    for o in ordenes:
        s.write((o + "\n").encode())
        print(f"Orden enviada: {o}")
        time.sleep(0.3)
    fin = time.time() + segundos
    while time.time() < fin:
        l = s.readline().decode("utf-8", errors="replace")
        if l:
            lineas.append(l)
            print(l, end="")
    s.close()
    return lineas


def main():
    ap = argparse.ArgumentParser(description="Exporta el mapa del robot a imagen PNG (y GIF)")
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--archivo", help="texto copiado del Monitor Serie")
    g.add_argument("--puerto", help="puerto del UNO, ej. COM5 o /dev/ttyACM0")
    ap.add_argument("--escuchar", type=float, default=0, help="segundos escuchando (modo en vivo)")
    ap.add_argument("--orden", action="append", default=None, help="orden a mandar al abrir (se puede repetir)")
    ap.add_argument("--gif", action="store_true", help="animacion de como crecio el mapa")
    ap.add_argument("--salida", default=None, help="nombre base de los archivos")
    args = ap.parse_args()

    base = args.salida or "mapa_" + datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    if os.path.dirname(base):
        os.makedirs(os.path.dirname(base), exist_ok=True)   # --salida en una carpeta nueva

    if args.archivo:
        with open(args.archivo, encoding="utf-8", errors="replace") as f:
            lineas = f.readlines()
        titulo = f"Mapa del robot ({os.path.basename(args.archivo)})"
    else:
        if args.escuchar > 0:
            ordenes = args.orden if args.orden is not None else []
            lineas = capturar(args.puerto, args.escuchar, ordenes)
            titulo = "Mapa del robot (captura en vivo)"
        else:
            ordenes = args.orden if args.orden is not None else ["C"]
            lineas = capturar(args.puerto, 4, ordenes)
            titulo = "Mapa del robot (recuperado de la EEPROM)"
        with open(base + "_log.txt", "w", encoding="utf-8") as f:
            f.writelines(lineas)

    mapas = extraer_mapas(lineas)
    if not mapas:
        print("No se encontro ningun mapa impreso (busco la linea '   0123456789...' y 20 filas).")
        if any("No hay mapa guardado" in l for l in lineas):
            print("El robot dice que no hay mapa guardado en la EEPROM.")
        sys.exit(1)

    celdas, robot, _ = mapas[-1]
    tray = trayectoria(lineas)
    dibujar(celdas, robot, tray, titulo, base + ".png")
    with open(base + ".txt", "w", encoding="utf-8") as f:
        f.write(texto_mapa(celdas) + "\n")
    print(f"\nListo: {base}.png y {base}.txt  ({len(mapas)} mapas encontrados, se exporto el ultimo)")

    if args.gif and len(mapas) > 1:
        from PIL import Image
        cuadros = []
        tray_parcial = []
        for k, (c, r, pose) in enumerate(mapas):
            if pose and (not tray_parcial or tray_parcial[-1] != pose[:2]):
                tray_parcial.append(pose[:2])
            ruta = f"{base}_cuadro.png"
            dibujar(c, r, list(tray_parcial), f"Paso {k + 1} de {len(mapas)}", ruta)
            cuadros.append(Image.open(ruta).convert("P", palette=Image.ADAPTIVE))
        os.remove(f"{base}_cuadro.png")
        cuadros[0].save(base + ".gif", save_all=True, append_images=cuadros[1:], duration=350, loop=0)
        print(f"Animacion: {base}.gif ({len(cuadros)} cuadros)")


if __name__ == "__main__":
    main()
