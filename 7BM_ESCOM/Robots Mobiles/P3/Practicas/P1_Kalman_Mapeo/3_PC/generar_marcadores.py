"""
Hojas imprimibles de las estaciones M1..M3 (una por pagina, carta horizontal, 300 dpi).

Cada hoja (apunte p. 22: "circulo negro mate ... en el centro de cada cara visible de
mesa ... junto al circulo un identificador unico (texto, patron o ArUco)"):

      [ArUco 10k+1]      (punto negro)      [ArUco 10k+2]          Mk
   lado 7 cm; 17 cm entre centros; punto de 7 cm; regla de 10 cm para verificar

    python generar_marcadores.py                      -> ../datos/estaciones_M1-M3.pdf (+ PNG)
    python generar_marcadores.py --estaciones 1 2 3 4 --lado 7 --separacion 17

IMPRIMIR AL 100 % ("tamano real", sin "ajustar a la pagina") y MEDIR con regla el lado
del ArUco y la separacion: si no salen exactos, pasar los valores medidos a la mision.
Pegar la hoja PLANA en la cara de la mesa, con el punto negro a la altura de la camara
y centrado en la cara; registrar en anclas.json la posicion del punto (centro de la hoja).
"""

import argparse
import os

import cv2
import numpy as np
from PIL import Image

from aruco_pose import DICCIONARIO, LADO_CM, SEPARACION_CM, ids_de_estacion

DPI = 300
PX_CM = DPI / 2.54
ANCHO_CM, ALTO_CM = 27.94, 21.59          # carta horizontal


def px(cm):
    return int(round(cm * PX_CM))


def texto(img, t, x_cm, y_cm, escala=1.0, grosor=3, centrado=False):
    fuente = cv2.FONT_HERSHEY_SIMPLEX
    (w, h), _ = cv2.getTextSize(t, fuente, escala, grosor)
    x = px(x_cm) - (w // 2 if centrado else 0)
    cv2.putText(img, t, (x, px(y_cm)), fuente, escala, 0, grosor, cv2.LINE_AA)


def hoja(k, lado, sep, punto):
    img = np.full((px(ALTO_CM), px(ANCHO_CM)), 255, np.uint8)
    cx, cy = ANCHO_CM / 2, ALTO_CM / 2 - 1.0          # centro de la hoja = punto negro
    dic = cv2.aruco.getPredefinedDictionary(DICCIONARIO)
    n = px(lado)
    for ident, dx in zip(ids_de_estacion(k), (-sep / 2, sep / 2)):
        m = cv2.aruco.generateImageMarker(dic, ident, n, borderBits=1)
        x0, y0 = px(cx + dx) - n // 2, px(cy) - n // 2
        img[y0:y0 + n, x0:x0 + n] = m
        texto(img, "id %d" % ident, cx + dx, cy + lado / 2 + 1.2, 1.2, 3, True)
    cv2.circle(img, (px(cx), px(cy)), px(punto / 2), 0, -1, cv2.LINE_AA)
    # Marcas de centro (para alinear con el centro de la cara de la mesa)
    for y in (0.4, ALTO_CM - 0.4):
        cv2.line(img, (px(cx), px(y) - px(0.4)), (px(cx), px(y) + px(0.4)), 0, 4)
    # Nombre grande y datos
    texto(img, "M%d" % k, cx, 3.2, 4.0, 10, True)
    texto(img, "ArUco DICT_4X4_50 ids %d y %d - lado %.1f cm - %.1f cm entre centros - punto %.1f cm" % (
        *ids_de_estacion(k), lado, sep, punto), cx, ALTO_CM - 3.6, 1.15, 3, True)
    texto(img, "Imprimir al 100 % (tamano real). Medir lado y separacion; el punto negro va al centro de la cara.",
          cx, ALTO_CM - 2.6, 1.0, 2, True)
    # Regla de 10 cm para verificar la escala de impresion
    y = ALTO_CM - 1.4
    x0 = cx - 5
    cv2.line(img, (px(x0), px(y)), (px(x0 + 10), px(y)), 0, 4)
    for i in range(11):
        alto = 0.35 if i % 5 == 0 else 0.2
        cv2.line(img, (px(x0 + i), px(y) - px(alto)), (px(x0 + i), px(y)), 0, 4)
    texto(img, "10 cm", x0 + 10.4, y + 0.15, 0.9, 2)
    return img


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--estaciones", type=int, nargs="+", default=[1, 2, 3])
    ap.add_argument("--lado", type=float, default=LADO_CM)
    ap.add_argument("--separacion", type=float, default=SEPARACION_CM)
    ap.add_argument("--punto", type=float, default=7.0, help="diametro del punto negro [cm]")
    ap.add_argument("--salida", default="../datos/estaciones")
    a = ap.parse_args()
    if any(k < 1 or k > 4 for k in a.estaciones):
        raise SystemExit("DICT_4X4_50 alcanza para las estaciones 1 a 4 (ids 11..42)")
    if a.separacion - a.lado - a.punto < 1.5:
        raise SystemExit("El punto no cabe entre los ArUco con margen blanco: baje --punto o suba --separacion")
    os.makedirs(os.path.dirname(a.salida) or ".", exist_ok=True)
    paginas = []
    for k in a.estaciones:
        img = hoja(k, a.lado, a.separacion, a.punto)
        cv2.imwrite("%s_M%d.png" % (a.salida, k), img)
        paginas.append(Image.fromarray(img).convert("L"))
    pdf = "%s_M%d-M%d.pdf" % (a.salida, a.estaciones[0], a.estaciones[-1])
    paginas[0].save(pdf, save_all=True, append_images=paginas[1:], resolution=DPI)
    print("Guardado %s (%d hojas carta horizontal a %d dpi) y los PNG" % (pdf, len(paginas), DPI))


if __name__ == "__main__":
    main()
