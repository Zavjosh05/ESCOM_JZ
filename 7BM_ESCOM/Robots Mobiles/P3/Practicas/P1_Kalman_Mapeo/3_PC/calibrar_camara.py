"""
Calibracion de la ESP32-CAM con un tablero de ajedrez (apunte p. 39: "Calibrar camara
-> intrinsecos + distorsion"). Sin esto, la pose de los ArUco no es confiable.

1. Imprimir un tablero de 10 x 7 cuadros (9 x 6 esquinas interiores), pegarlo plano en
   un carton y medir el lado de un cuadro.
2. Capturar 15-25 fotos A LA RESOLUCION DEL VIDEO (320x240) desde varios angulos,
   distancias y rincones de la imagen:

       python calibrar_camara.py --ip <IP>                 (barra espaciadora = foto, q = calibrar)
       python calibrar_camara.py --carpeta fotos_tablero   (fotos ya tomadas)
       python calibrar_camara.py --demo                    (tablero sintetico, para probar)

Salida: camara.json con K, dist, W, H y el error de reproyeccion (rms < 0.5 px es bueno).
"""

import argparse
import glob
import json
import os
import time

import cv2
import numpy as np

ESQUINAS = (9, 6)


def detectar_tablero(gris):
    ok, c = cv2.findChessboardCorners(gris, ESQUINAS, cv2.CALIB_CB_ADAPTIVE_THRESH | cv2.CALIB_CB_NORMALIZE_IMAGE)
    if not ok:
        return None
    return cv2.cornerSubPix(gris, c, (5, 5), (-1, -1),
                            (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.01))


def calibrar(imagenes, lado_mm):
    obj = np.zeros((ESQUINAS[0] * ESQUINAS[1], 3), np.float32)
    obj[:, :2] = np.mgrid[0:ESQUINAS[0], 0:ESQUINAS[1]].T.reshape(-1, 2) * lado_mm / 10.0   # cm
    objs, imgs, tam = [], [], None
    for img in imagenes:
        gris = img if img.ndim == 2 else cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        tam = gris.shape[::-1]
        c = detectar_tablero(gris)
        if c is not None:
            objs.append(obj)
            imgs.append(c)
    if len(objs) < 8:
        raise SystemExit("Solo %d fotos con el tablero completo; se necesitan al menos 8 (mejor 15-25)" % len(objs))
    rms, K, dist, _, _ = cv2.calibrateCamera(objs, imgs, tam, None, None)
    return dict(K=K.tolist(), dist=dist.reshape(-1).tolist(), W=tam[0], H=tam[1], rms=float(rms),
                n_fotos=len(objs), lado_mm=lado_mm, hfov_deg=float(np.degrees(2 * np.arctan(tam[0] / 2 / K[0, 0]))),
                fecha=time.strftime("%Y-%m-%d %H:%M"))


def tablero_sintetico(K, W, H, rng):
    """Una foto sintetica del tablero en una pose al azar (para --demo)."""
    cuadro_px, nx, ny = 40, ESQUINAS[0] + 1, ESQUINAS[1] + 1
    t = np.full(((ny + 2) * cuadro_px, (nx + 2) * cuadro_px), 255, np.uint8)
    for j in range(ny):
        for i in range(nx):
            if (i + j) % 2 == 0:
                y0, x0 = (j + 1) * cuadro_px, (i + 1) * cuadro_px
                t[y0:y0 + cuadro_px, x0:x0 + cuadro_px] = 0
    s = 2.5 / cuadro_px                                     # 2.5 cm por cuadro
    A = np.array([[s, 0, -t.shape[1] / 2 * s], [0, s, -t.shape[0] / 2 * s], [0, 0, 1]])
    rv = rng.normal(0, 0.35, 3)
    tv = np.array([rng.uniform(-6, 6), rng.uniform(-4, 4), rng.uniform(40, 70)])
    R, _ = cv2.Rodrigues(rv)
    Hm = K @ np.column_stack([R[:, 0], R[:, 1], tv]) @ A
    img = cv2.warpPerspective(t, Hm, (W, H), borderValue=128).astype(np.float32)
    img += rng.normal(0, 2, img.shape)
    return np.clip(img, 0, 255).astype(np.uint8)


def capturar_en_vivo(ip, carpeta):
    from vision import FuenteVideoWS
    os.makedirs(carpeta, exist_ok=True)
    fuente = FuenteVideoWS(ip)
    fotos, n = [], 0
    print("Barra espaciadora = foto (solo si se ve el tablero completo), q = calibrar")
    while True:
        img, _ = fuente.ultimo(timeout=2.0)
        if img is None:
            continue
        vista = img.copy()
        c = detectar_tablero(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY))
        if c is not None:
            cv2.drawChessboardCorners(vista, ESQUINAS, c, True)
        cv2.putText(vista, "fotos: %d" % n, (5, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 0), 1)
        cv2.imshow("calibracion", cv2.resize(vista, None, fx=2, fy=2, interpolation=cv2.INTER_NEAREST))
        tecla = cv2.waitKey(30) & 0xFF
        if tecla == ord(" ") and c is not None:
            n += 1
            fotos.append(img)
            cv2.imwrite(os.path.join(carpeta, "tablero_%02d.png" % n), img)
        elif tecla == ord("q"):
            break
    cv2.destroyAllWindows()
    fuente.cerrar()
    return fotos


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ip")
    ap.add_argument("--carpeta", default="../datos/fotos_tablero")
    ap.add_argument("--lado-mm", type=float, default=25.0, help="lado de UN cuadro del tablero impreso")
    ap.add_argument("--salida", default="../datos/camara.json")
    ap.add_argument("--demo", action="store_true")
    a = ap.parse_args()

    if a.demo:
        from aruco_pose import camara_ideal
        K_real, _ = camara_ideal(320, 240, 62.0)
        rng = np.random.default_rng(4)
        fotos = [tablero_sintetico(K_real, 320, 240, rng) for _ in range(25)]
        res = calibrar(fotos, 25.0)
        print("fx real %.1f -> calibrado %.1f; cx real 160 -> %.1f; rms %.3f px con %d fotos" % (
            K_real[0, 0], res["K"][0][0], res["K"][0][2], res["rms"], res["n_fotos"]))
        a.salida = a.salida.replace("camara.json", "camara_demo.json")
    elif a.ip:
        res = calibrar(capturar_en_vivo(a.ip, a.carpeta), a.lado_mm)
    else:
        archivos = sorted(glob.glob(os.path.join(a.carpeta, "*.png")) + glob.glob(os.path.join(a.carpeta, "*.jpg")))
        res = calibrar([cv2.imread(f) for f in archivos], a.lado_mm)

    os.makedirs(os.path.dirname(a.salida) or ".", exist_ok=True)
    json.dump(res, open(a.salida, "w", encoding="utf-8"), indent=2)
    print("Guardado %s: %dx%d, fx=%.1f, campo horizontal %.1f grados, rms %.3f px (%d fotos)" % (
        a.salida, res["W"], res["H"], res["K"][0][0], res["hfov_deg"], res["rms"], res["n_fotos"]))
    if res["rms"] > 0.8:
        print("Aviso: rms alto. Repetir con el tablero mas plano, mejor luz y fotos sin movimiento.")


if __name__ == "__main__":
    main()
