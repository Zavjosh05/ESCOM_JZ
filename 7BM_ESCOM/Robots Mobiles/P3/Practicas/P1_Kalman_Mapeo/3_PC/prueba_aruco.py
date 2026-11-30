"""
Pruebas de aruco_pose.py con imagenes SINTETICAS (pose conocida), sin camara.

    python prueba_aruco.py

Simula la ESP32-CAM a 320x240 con ~60 grados de campo, ruido y desenfoque, mira
la hoja de una estacion (dos ArUco + punto negro) y compara yaw/lat/dist medidos
contra los reales. Dice, antes del laboratorio, hasta que distancia y angulo es
confiable la estacion. Solo necesita OpenCV y numpy.
"""

import numpy as np

from aruco_pose import DetectorAnclas, camara_ideal, pose_camara, render_estacion

K, D = camara_ideal(320, 240, 60.0)
det = DetectorAnclas(K, D)
rng = np.random.default_rng(1)
ok = fallas = 0


def verificar(nombre, cond):
    global ok, fallas
    ok += bool(cond)
    fallas += not cond
    print(("[ok]    " if cond else "[FALLA] ") + nombre)


def medir(yaw, lat, dist, k=1, **kw):
    rvec, tvec = pose_camara(yaw, lat, dist)
    return det.detectar(render_estacion(K, rvec, tvec, k=k, rng=rng, **kw))


def pose(r):
    return r[0]["pose"] if r else dict(yaw=99, lat=99, dist=99)


# --- casos puntuales (estacion a 40 cm)
r = medir(0, 0, 40)
verificar("de frente a 40 cm: detecta M1 con sus 2 marcadores", r and r[0]["clase"] == "ancla:M1" and r[0]["n_marcadores"] == 2)
p = pose(r)
verificar("  yaw ~ 0 (+-1 grado)", abs(p["yaw"]) < 1)
verificar("  lat ~ 0 (+-1 cm)", abs(p["lat"]) < 1)
verificar("  dist ~ 40 (+-1 cm)", abs(p["dist"] - 40) < 1)
verificar("  cx = punto negro al centro de la imagen", r and abs(r[0]["cx"] - 160) < 2)
r = medir(10, 0, 40)
verificar("girado 10 grados a la izquierda -> yaw ~ +10", abs(pose(r)["yaw"] - 10) < 1)
verificar("  ... y el punto aparece a la DERECHA (cx > 160)", r and r[0]["cx"] > 160)
verificar("girado a la derecha -> yaw ~ -10", abs(pose(medir(-10, 0, 40))["yaw"] + 10) < 1)
r = medir(0, 6, 40)
verificar("robot 6 cm a la derecha del punto -> lat ~ +6", abs(pose(r)["lat"] - 6) < 1)
verificar("  ... y el punto aparece a la IZQUIERDA (cx < 160)", r and r[0]["cx"] < 160)
verificar("estacion 3 -> ancla:M3", (medir(0, 0, 50, k=3) or [{}])[0].get("clase") == "ancla:M3")
verificar("ArUco de otra estacion (k=4, ids 41 y 42) no se reporta", not medir(0, 0, 40, k=4))

# Un solo marcador visible (el otro tapado): sigue funcionando, menos preciso
rvec, tvec = pose_camara(0, 0, 40)
img = render_estacion(K, rvec, tvec, k=1, rng=rng)
img[:, 180:] = 110                                # tapar la mitad derecha
r = det.detectar(img)
verificar("solo un marcador visible -> n_marcadores = 1, pose razonable",
          r and r[0]["n_marcadores"] == 1 and abs(pose(r)["dist"] - 40) < 3 and abs(pose(r)["lat"]) < 6)

# --- barrido de precision (mediana de 5 cuadros, como en mision.anclar)
print("\nPrecision esperada: hoja con 2 ArUco de 7 cm a 17 cm, 320x240, ruido 3, desenfoque 0.7 px")
print("mediana de 5 cuadros; yaw en -15..15 grados, lat en -8..8 cm")
print("%6s %8s %8s %8s %8s %8s %8s" % ("dist", "yaw_med", "yaw_p95", "lat_med", "lat_p95", "dist_p95", "visible"))
filas = {}
for d in (30, 40, 55, 70, 90, 120):
    ey, el, ed, vis, tot = [], [], [], 0, 0
    for yaw in (-15, -8, -3, 0, 3, 8, 15):
        for lat in (-8, -3, 0, 3, 8):
            tot += 1
            medidas = [medir(yaw, lat, d, desenfoque=0.7) for _ in range(5)]
            medidas = [m[0]["pose"] for m in medidas if m and m[0]["n_marcadores"] == 2]
            if len(medidas) < 3:
                continue
            vis += 1
            ey.append(abs(np.median([m["yaw"] for m in medidas]) - yaw))
            el.append(abs(np.median([m["lat"] for m in medidas]) - lat))
            ed.append(abs(np.median([m["dist"] for m in medidas]) - d))
    filas[d] = (ey, el)
    if ey:
        print("%4d cm %7.2f° %7.2f° %6.2fcm %6.2fcm %6.2fcm %5d/%d" % (
            d, np.median(ey), np.percentile(ey, 95), np.median(el), np.percentile(el, 95),
            np.percentile(ed, 95), vis, tot))
    else:
        print("%4d cm   (no se ve completa)" % d)

ey, el = filas[40]
verificar("a 40 cm: yaw p95 < 3 grados y lat p95 < 5 cm (tolerancias de mision.anclar)",
          ey and np.percentile(ey, 95) < 3 and np.percentile(el, 95) < 5)

print("\n%d/%d pruebas correctas" % (ok, ok + fallas))
raise SystemExit(1 if fallas else 0)
