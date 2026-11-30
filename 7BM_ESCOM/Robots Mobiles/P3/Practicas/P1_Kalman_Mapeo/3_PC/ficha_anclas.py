"""
Arma anclas.json (la ficha de las estaciones, apunte p. 37) a partir de lo que se
mide en el salon. Es lo UNICO que se le da al programa: no incluye paredes ni objetos.

Por cada hoja pegada en una mesa se mide, con la cinta de la cuadricula:
  - x, y: posicion del PUNTO NEGRO en cm (origen en el centro de la celda (0,0),
          x hacia las columnas, y hacia las filas; celda (c, f) = (20c, 20f) cm)
  - mira: hacia donde mira la hoja (N, S, E u O), o sea, de que lado se para el robot

Archivo de entrada (anclas_medidas.json):
    {"M1": {"x": 60, "y": 297, "mira": "S"},
     "M2": {"x": 431, "y": 100, "mira": "O"}}

    python ficha_anclas.py anclas_medidas.json            -> anclas.json

Para cada estacion calcula la celda donde se detiene el robot (a ~40 cm de la hoja,
como el ejemplo M1 (3,15) -> (3,13) del apunte; una celda mas lejos si la camara
quedaria a menos de 25 cm y no veria los dos ArUco), el rumbo para mirarla, la distancia
frontal esperada del ultrasonico y el desplazamiento lateral entre la celda y el punto.
"""

import argparse
import json

CELDA = 20.0
NORMAL = {"N": (0, 1), "S": (0, -1), "E": (1, 0), "O": (-1, 0)}
RUMBO_PARA_MIRAR = {"N": "S", "S": "N", "E": "O", "O": "E"}
MIN_CAMARA_CM = 25.0      # con 60 grados de campo, a 25 cm se ven ~29 cm: caben los dos ArUco


def ficha(medidas, separacion_cm=40.0, sensor_adelante_cm=11.25):
    salida = {}
    for aid, m in medidas.items():
        nx, ny = NORMAL[m["mira"].upper()]
        x, y = float(m["x"]), float(m["y"])
        # La camara debe quedar a >= MIN_CAMARA_CM de la hoja para ver los DOS ArUco (24 cm de ancho)
        for sep in (separacion_cm, separacion_cm + CELDA, separacion_cm + 2 * CELDA):
            c = round((x + nx * sep) / CELDA)
            f = round((y + ny * sep) / CELDA)
            sx, sy = c * CELDA, f * CELDA
            dn = (sx - x) * nx + (sy - y) * ny             # hoja -> centro de la estacion
            if dn - sensor_adelante_cm >= MIN_CAMARA_CM:
                break
        lateral = (sx - x) * (-ny) + (sy - y) * nx         # sobre t = n girada +90 (derecha del robot)
        salida[aid] = dict(x=x, y=y, nx=nx, ny=ny, estacion=[c, f], rumbo=RUMBO_PARA_MIRAR[m["mira"].upper()],
                           d_sensor=round(dn - sensor_adelante_cm, 2), lateral=round(lateral, 2))
        if abs(lateral) > 10:
            print("Aviso %s: el punto queda a %.0f cm de lado de la celda de parada; conviene mover la hoja" % (aid, lateral))
    return salida


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("medidas")
    ap.add_argument("--salida", default="anclas.json")
    ap.add_argument("--separacion", type=float, default=40.0, help="cm de la hoja a la celda de parada")
    a = ap.parse_args()
    f = ficha(json.load(open(a.medidas, encoding="utf-8")), a.separacion)
    json.dump(f, open(a.salida, "w", encoding="utf-8"), indent=2)
    for aid, d in f.items():
        print("%s: parada en %s mirando al %s; eco frontal esperado %.1f cm; lateral %.1f cm" % (
            aid, tuple(d["estacion"]), d["rumbo"], d["d_sensor"], d["lateral"]))
    print("Guardado", a.salida)


if __name__ == "__main__":
    main()
