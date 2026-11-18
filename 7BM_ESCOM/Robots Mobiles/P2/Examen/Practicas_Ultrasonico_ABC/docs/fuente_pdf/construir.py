#!/usr/bin/env python3
"""
Arma Documentacion_Practicas_ABC.pdf.

Las paginas que no cambiaron se toman del PDF base (base_original_2026-11-13.pdf);
las nuevas salen de los parte_*.html de esta carpeta, impresos con Chrome. Los
listados de codigo NO se copian a mano: cada <codigo archivo=".." desde="a"
hasta="b"> se llena con esas lineas del archivo real, asi el documento siempre
coincide con el codigo.

    pip install pypdf
    python construir.py                    (deja el PDF en Practicas_Ultrasonico_ABC/)
    python construir.py --solo parte_cap7_9 (solo imprime esa parte, para revisar)

Necesita Google Chrome (o Edge) e internet para las fuentes Inter y Lora.
"""
import argparse
import html
import os
import re
import shutil
import subprocess
import sys

AQUI = os.path.dirname(os.path.abspath(__file__))
RAIZ = os.path.normpath(os.path.join(AQUI, "..", ".."))          # Practicas_Ultrasonico_ABC
BASE = os.path.join(AQUI, "base_original_2026-11-13.pdf")
SALIDA = os.path.join(RAIZ, "Documentacion_Practicas_ABC.pdf")
TMP = os.path.join(AQUI, "_construccion")

# Orden final: ("base", primera, ultima) son paginas del PDF base (desde 1);
# ("parte", nombre) es un parte_*.html completo.
ORDEN = [
    ("base", 1, 1),
    ("parte", "parte_02_03"),          # indice y archivos del proyecto
    ("base", 4, 37),
    ("parte", "parte_38_39"),          # Config.h con los valores actuales
    ("base", 40, 60),
    ("parte", "parte_cap7_9"),         # practica C, estado y glosario
]

# Correcciones pequenas sobre paginas del base: (pagina base, x0, y0, x1, y1 en pt, html)
PARCHES = [
    (1, 52, 657, 420, 676,
     '<span class="pt">Fecha: 18 de noviembre de 2026 (práctica C: reinicios del ESP32, interfaz y cámara)</span>'),
    (40, 52, 560, 560, 593,
     '<span class="cap"><b>Figura 20.</b> Ejemplo con una calibración anterior (44.4 cm/s, celdas de 20 cm, 150 ms de '
     'tiempo muerto): con 180 en vez de 120 va (180−50)/(120−50) = 1.86 veces más rápido; cada celda dura 150 + 20/82 → 393 ms, no 600.</span>'),
    (47, 98, 614, 300, 632, '<span class="tb">paso (sección 6.7, líneas 297 y 301).</span>'),
]

PIE = "Prácticas A, B y C · Sensores ultrasónicos · Documentación"
FUENTES = ('<link href="https://fonts.googleapis.com/css2?family=Inter:ital,wght@0,400;0,500;0,600;0,700;1,400'
           '&family=Lora:wght@400;700&display=block" rel="stylesheet">')

CHROMES = [r"C:\Program Files\Google\Chrome\Application\chrome.exe",
           r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
           "google-chrome", "chromium", "chromium-browser"]


# ---------- listados de codigo ----------
def resaltar(linea, python):
    """Comentarios en gris y cadenas en naranja (como el PDF original)."""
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
    python = ruta.endswith(".py")
    cuerpo = "".join(f'<span class="l"><span class="n">{k}</span>{resaltar(lineas[k - 1], python) or " "}</span>'
                     for k in range(a, b + 1))
    nombre = attrs.get("titulo", os.path.basename(ruta))
    rango = f"línea {a}" if a == b else f"líneas {a}–{b}"
    return (f'<div class="codigo {attrs.get("lado", "uno")}"><pre>{cuerpo}</pre></div>'
            f'<div class="pie">{nombre} · {rango}</div>')


def expandir(texto):
    texto = re.sub(r"<codigo\s+([^>]*)/?>(?:</codigo>)?", bloque_codigo, texto)
    return texto.replace("<!--FUENTES-->", FUENTES)


# ---------- impresion ----------
def chrome():
    for c in CHROMES:
        if os.path.exists(c) or shutil.which(c):
            return c
    sys.exit("No encontre Chrome ni Edge para imprimir el HTML")


def imprimir(html_path, pdf_path):
    url = "file:///" + html_path.replace("\\", "/")
    subprocess.run([chrome(), "--headless=new", "--disable-gpu", "--no-pdf-header-footer",
                    "--virtual-time-budget=20000", f"--print-to-pdf={pdf_path}", url],
                   check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def construir_parte(nombre):
    src = os.path.join(AQUI, nombre + ".html")
    dst = os.path.join(AQUI, "_" + nombre + ".html")      # junto al css y las fuentes
    with open(dst, "w", encoding="utf-8") as f:
        f.write(expandir(open(src, encoding="utf-8").read()))
    pdf = os.path.join(TMP, nombre + ".pdf")
    imprimir(dst, pdf)
    os.remove(dst)
    return pdf


def capa_encima(total, parches_por_pagina):
    """Una pagina por pagina final: tapa el pie viejo y escribe 'n / total' y los parches."""
    css = """
@page { size: letter; margin: 0; }
html { -webkit-print-color-adjust: exact; print-color-adjust: exact; }
body { margin: 0; font-family: Inter, sans-serif; }
.hoja { width: 8.5in; height: 11in; position: relative; break-after: page; overflow: hidden; }
.hoja:last-child { break-after: auto; }
.tapa { position: absolute; background: #fff; }
.pie { position: absolute; left: 54pt; right: 54pt; top: 766pt; height: 14pt; background: #fff;
       font-size: 6.6pt; color: #6b7685; display: flex; justify-content: space-between; align-items: center; }
.pt { font-size: 8.6pt; color: #4b5563; line-height: 1.5; }
.tb { font-size: 8.6pt; color: #1f2733; line-height: 1.5; }
.cap { font-size: 7.6pt; color: #3d4756; line-height: 14pt; display: block; padding-top: 1pt; }
.cap b { color: #1f2733; }
"""
    hojas = []
    for k in range(1, total + 1):
        extra = "".join(
            f'<div class="tapa" style="left:{x0}pt;top:{y0}pt;width:{x1 - x0}pt;height:{y1 - y0}pt">{h}</div>'
            for (x0, y0, x1, y1, h) in parches_por_pagina.get(k, []))
        hojas.append(f'<div class="hoja">{extra}<div class="pie"><span>{PIE}</span><span>{k} / {total}</span></div></div>')
    doc = f"<!doctype html><html><head><meta charset='utf-8'>{FUENTES}<style>{css}</style></head><body>{''.join(hojas)}</body></html>"
    ruta = os.path.join(TMP, "capa.html")
    open(ruta, "w", encoding="utf-8").write(doc)
    pdf = os.path.join(TMP, "capa.pdf")
    imprimir(ruta, pdf)
    return pdf


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--solo", help="imprimir solo esta parte (sin armar el PDF)")
    ap.add_argument("--salida", default=SALIDA)
    args = ap.parse_args()
    from pypdf import PdfReader, PdfWriter
    os.makedirs(TMP, exist_ok=True)

    if args.solo:
        print(construir_parte(args.solo))
        return

    base = PdfReader(BASE)
    paginas, origen = [], []        # origen: pagina del base o None
    for item in ORDEN:
        if item[0] == "base":
            for p in range(item[1], item[2] + 1):
                paginas.append(base.pages[p - 1])
                origen.append(p)
        else:
            parte = PdfReader(construir_parte(item[1]))
            print(f"{item[1]}: {len(parte.pages)} paginas")
            paginas.extend(parte.pages)
            origen.extend([None] * len(parte.pages))

    parches = {}
    for (pb, x0, y0, x1, y1, h) in PARCHES:
        parches.setdefault(origen.index(pb) + 1, []).append((x0, y0, x1, y1, h))
    capa = PdfReader(capa_encima(len(paginas), parches))

    w = PdfWriter()
    for k, pag in enumerate(paginas):
        nueva = w.add_page(pag)
        nueva.merge_page(capa.pages[k])
        nueva.compress_content_streams()
    w.add_metadata({"/Title": "Prácticas A, B y C · Sensores ultrasónicos · Documentación"})
    w.compress_identical_objects()
    with open(args.salida, "wb") as f:
        w.write(f)
    print(f"Listo: {args.salida} ({len(paginas)} paginas)")


if __name__ == "__main__":
    main()
