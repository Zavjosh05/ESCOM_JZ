"""
Mision completa en 8 laberintos simulados viendo las estaciones con el detector ArUco
REAL: el simulador renderiza la hoja (dos ArUco + punto) desde la pose de la camara y
aruco_pose.DetectorAnclas calcula yaw/lat/dist, igual que con la ESP32-CAM.

    python prueba_anclas_aruco.py          (solo OpenCV + numpy; no dibuja mapas)

Imprime la misma tabla que mision.py --resumen y el error REAL justo despues de anclar.
"""

import math

from mision import correr_sim

print("%-7s %9s %9s %7s %8s %9s %14s" % ("semilla", "cobert.%", "objetos", "dupl", "contact", "deriva", "anclas (ok/int)"))
errores = []
for s in range(1, 9):
    r = correr_sim(s, "../datos/_aruco_real", anclas=True, aruco_real=True, exportar=False)
    errores += r["error_tras_anclar_cm"]
    print("%-7d %9.1f %9s %7d %8d %7.1fcm %8d/%d" % (s, r["cobertura_pct"], r["objetos_encontrados"], r["duplicados"],
                                                    r["contactos"], r["deriva_cm"], r["anclajes"],
                                                    r["anclajes"] + r["anclajes_rechazados"]))
if errores:
    errores.sort()
    print("\nError real tras anclar: mediana %.1f cm, maximo %.1f cm (%d anclajes)" % (
        errores[len(errores) // 2], errores[-1], len(errores)))
