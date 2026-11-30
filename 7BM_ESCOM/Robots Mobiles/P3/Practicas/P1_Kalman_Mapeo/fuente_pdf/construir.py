#!/usr/bin/env python3
"""
Arma Investigacion_Kalman.pdf a partir de investigacion.html (mismo estilo que
la documentacion de las practicas A, B y C de la P2).

Los listados de codigo NO se copian a mano: cada
    <codigo archivo="ruta desde 'Robots Mobiles'" desde="a" hasta="b" lado="uno|pc">
se llena con esas lineas del archivo real, asi el PDF siempre coincide con el codigo.
Las campanas de Gauss de las figuras salen de <gauss media=".." sigma=".." clase="..">.

    python construir.py          (deja el PDF en P1_Kalman_Mapeo/)

Necesita Google Chrome (o Edge) e internet para las fuentes Inter y Lora.
No necesita librerias de Python: el pie de pagina lo pone Chrome (@page).
"""
import html
import math
import os
import re
import shutil
import subprocess
import sys
import textwrap

AQUI = os.path.dirname(os.path.abspath(__file__))
PRACTICA = os.path.dirname(AQUI)                                         # P1_Kalman_Mapeo
RAIZ = os.path.normpath(os.path.join(AQUI, "..", "..", "..", ".."))       # Robots Mobiles
FUENTE = os.path.join(AQUI, "investigacion.html")
SALIDA = os.path.join(PRACTICA, "Investigacion_Kalman.pdf")

FUENTES = ('<link href="https://fonts.googleapis.com/css2?family=Inter:ital,wght@0,400;0,500;0,600;0,700;1,400'
           '&family=Lora:wght@400;700&display=block" rel="stylesheet">')

CHROMES = [r"C:\Program Files\Google\Chrome\Application\chrome.exe",
           r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
           "google-chrome", "chromium", "chromium-browser"]

PALABRAS_CPP = {"float", "bool", "if", "return", "void", "class", "const", "int", "unsigned"}
PALABRAS_PY = {"def", "class", "return", "if", "for", "in", "continue", "not", "and", "or", "self"}


# ---------- listados de codigo ----------
def resaltar(linea, python):
    """Comentarios en gris, cadenas en naranja y palabras clave en azul."""
    claves = PALABRAS_PY if python else PALABRAS_CPP
    out, i, n = [], 0, len(linea)
    while i < n:
        c = linea[i]
        if (python and c == "#") or (not python and linea.startswith("//", i)):
            out.append(f'<span class="c">{html.escape(linea[i:])}</span>')
            break
        if c in "\"'":
            j = i + 1
            while j < n and linea[j] != c:
                j += 2 if linea[j] == "\\" else 1
            j = min(j + 1, n)
            out.append(f'<span class="s">{html.escape(linea[i:j])}</span>')
            i = j
            continue
        if c.isalpha() or c == "_":
            j = i
            while j < n and (linea[j].isalnum() or linea[j] == "_"):
                j += 1
            palabra = linea[i:j]
            out.append(f'<span class="k">{palabra}</span>' if palabra in claves else html.escape(palabra))
            i = j
            continue
        out.append(html.escape(c))
        i += 1
    return "".join(out)


def bloque_codigo(m):
    attrs = dict(re.findall(r'(\w+)="([^"]*)"', m.group(1)))
    ruta = os.path.join(RAIZ, attrs["archivo"])
    a, b = int(attrs["desde"]), int(attrs["hasta"])
    lineas = open(ruta, encoding="utf-8").read().split("\n")
    if b > len(lineas):
        sys.exit(f"{attrs['archivo']} tiene {len(lineas)} lineas, se pidio hasta la {b}")
    trozo = textwrap.dedent("\n".join(lineas[a - 1:b])).split("\n")      # quita la sangria comun
    python = ruta.endswith(".py")
    cuerpo = "".join(f'<span class="l"><span class="n">{a + k}</span>{resaltar(t, python) or " "}</span>'
                     for k, t in enumerate(trozo))
    nombre = attrs.get("titulo", os.path.basename(ruta))
    rango = f"línea {a}" if a == b else f"líneas {a}–{b}"
    return (f'<div class="codigo {attrs.get("lado", "uno")}"><pre>{cuerpo}</pre></div>'
            f'<div class="pie">{nombre} · {rango}</div>')


def campana(m):
    """Curva normal como <path> de SVG (eje en y=base, altura proporcional a 1/sigma)."""
    at = dict(re.findall(r'(\w+)="([^"]*)"', m.group(1)))
    media, sigma = float(at["media"]), float(at["sigma"])
    k, base = float(at.get("k", 4800)), float(at.get("base", 230))
    x0, x1 = float(at.get("x0", 40)), float(at.get("x1", 640))
    pts, x = [], x0
    while x <= x1:
        pts.append(f"{x:.0f},{base - (k / sigma) * math.exp(-0.5 * ((x - media) / sigma) ** 2):.1f}")
        x += 4
    d = "M" + " L".join(pts)
    return f'<path d="{d}" class="{at.get("clase", "")}"/>'


def campana_vertical(m):
    """Como campana() pero acostada: la curva crece hacia la izquierda desde x=base."""
    at = dict(re.findall(r'(\w+)="([^"]*)"', m.group(1)))
    media, sigma = float(at["media"]), float(at["sigma"])
    k, base = float(at.get("k", 1200)), float(at["base"])
    y0, y1 = float(at["y0"]), float(at["y1"])
    pts, y = [], y0
    while y <= y1:
        pts.append(f"{base - (k / sigma) * math.exp(-0.5 * ((y - media) / sigma) ** 2):.1f},{y:.0f}")
        y += 3
    return f'<path d="M{" L".join(pts)}" class="{at.get("clase", "")}"/>'


def logistica(m):
    """Curva no lineal para la figura del EKF: y = base - alto / (1 + e^-(x - centro)/escala)."""
    at = dict(re.findall(r'(\w+)="([^"]*)"', m.group(1)))
    x0, x1 = float(at["x0"]), float(at["x1"])
    base, alto = float(at["base"]), float(at["alto"])
    centro, escala = float(at["centro"]), float(at["escala"])
    pts = [f"{x:.0f},{base - alto / (1 + math.exp(-(x - centro) / escala)):.1f}"
           for x in range(int(x0), int(x1) + 1, 6)]
    return f'<path d="M{" L".join(pts)}" fill="none" stroke="#1f2733" stroke-width="2"/>'


def rejilla_sonar(m):
    """Rejilla de ocupacion con el cono de un ultrasonico: libres, ocupadas y desconocidas."""
    at = dict(re.findall(r'(\w+)="([^"]*)"', m.group(1)))
    cs, x0, y0 = float(at.get("celda", 22)), float(at.get("x0", 70)), float(at.get("y0", 10))
    cols, rows = int(at.get("cols", 15)), int(at.get("filas", 9))
    sx, sy = float(at.get("sx", 48)), y0 + rows * cs / 2
    half = math.radians(float(at.get("medio_angulo", 12)))
    d = float(at.get("celdas_eco", 10)) * cs
    out = []
    for i in range(rows):
        for j in range(cols):
            cx, cy = x0 + j * cs + cs / 2, y0 + i * cs + cs / 2
            r, a = math.hypot(cx - sx, cy - sy), math.atan2(cy - sy, cx - sx)
            if abs(a) <= half and r < d - cs * 0.6:
                c = "#cdeedb"                      # libre
            elif abs(a) <= half + 0.04 and r <= d + cs * 0.6:
                c = "#2f3a48"                      # ocupada
            else:
                c = "#f2f4f7"                      # desconocida
            out.append(f'<rect x="{x0 + j * cs:.0f}" y="{y0 + i * cs:.0f}" width="{cs:.0f}" height="{cs:.0f}" '
                       f'fill="{c}" stroke="#d9dee5" stroke-width="0.8"/>')
    ax, ay1, ay2 = sx + d * math.cos(half), sy - d * math.sin(half), sy + d * math.sin(half)
    out.append(f'<path d="M{sx},{sy} L{ax:.1f},{ay1:.1f} A{d},{d} 0 0 1 {ax:.1f},{ay2:.1f} Z" '
               f'fill="rgba(59,111,216,.10)" stroke="#3b6fd8" stroke-width="1.3"/>')
    return "\n".join(out)


def expandir(texto):
    texto = re.sub(r"<codigo\s+([^>]*)/?>(?:</codigo>)?", bloque_codigo, texto)
    texto = re.sub(r"<gaussv\s+([^>]*)/?>(?:</gaussv>)?", campana_vertical, texto)
    texto = re.sub(r"<gauss\s+([^>]*)/?>(?:</gauss>)?", campana, texto)
    texto = re.sub(r"<logistica\s+([^>]*)/?>(?:</logistica>)?", logistica, texto)
    texto = re.sub(r"<rejilla\s+([^>]*)/?>(?:</rejilla>)?", rejilla_sonar, texto)
    return texto.replace("<!--FUENTES-->", FUENTES)


# ---------- impresion ----------
def chrome():
    for c in CHROMES:
        if os.path.exists(c) or shutil.which(c):
            return c
    sys.exit("No encontre Chrome ni Edge para imprimir el HTML")


def main():
    tmp = os.path.join(AQUI, "_investigacion.html")      # junto al css y las fuentes
    with open(tmp, "w", encoding="utf-8") as f:
        f.write(expandir(open(FUENTE, encoding="utf-8").read()))
    try:
        url = "file:///" + tmp.replace("\\", "/")
        subprocess.run([chrome(), "--headless=new", "--disable-gpu", "--no-pdf-header-footer",
                        "--virtual-time-budget=20000", f"--print-to-pdf={SALIDA}", url],
                       check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    finally:
        os.remove(tmp)
    print("Listo:", SALIDA)


if __name__ == "__main__":
    main()
