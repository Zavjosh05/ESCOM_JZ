"""
Pruebas rapidas (sin pytest) de filtros.py y mapa.py.

    python pruebas.py
"""

import math

from filtros import FiltroMedia, KalmanEscalar, KalmanPixel
from mapa import Mapa, bresenham, impacto

ok = fallas = 0


def verificar(nombre, cond):
    global ok, fallas
    if cond:
        ok += 1
    else:
        fallas += 1
    print(("[ok]    " if cond else "[FALLA] ") + nombre)


# --- Kalman escalar: ejemplo del apunte (pp. 12-13) ---
k = KalmanEscalar(1, 4)
k.iniciar_con(20, 4)
k.paso(24)
verificar("Kalman it.1 x = 22.22", abs(k.x_est - 22.222) < 1e-3 and abs(k.K - 5 / 9) < 1e-6)
k.paso(18)
verificar("Kalman it.2 x = 20.34, P = 1.78", abs(k.x_est - 20.338) < 1e-3 and abs(k.P_est - 1044 / 585) < 1e-6)
k2 = KalmanEscalar(1, 9)
verificar("sin eco no inicializa", not k2.paso(5, False) and not k2.listo)
k2.paso(30, True)
verificar("primera lectura: x = z, P = R", k2.x_est == 30 and k2.P_est == 9)
k2.paso(0, False)
verificar("sin eco: P crece Q", k2.P_est == 10 and k2.x_est == 30 and k2.K == 0)
px = KalmanPixel(Q=9, R=16)
px.iniciar_con(160, 25)
verificar("Kalman pixeles: 166.8 px (apunte p. 30)", abs(px.paso(170) - 166.8) < 1e-9)
verificar("pixeles: paso(None) solo predice", px.paso(None) == px.x_est)
m = FiltroMedia(3)
for z, v in ((10, True), (20, True), (99, False), (30, True), (40, True)):
    m.agregar(z, v)
verificar("media movil 3 = 30", m.valor == 30)

# --- Proyeccion (apunte p. 41) ---
verificar("impacto(60,160,pi,0,0,0,40) = (1,8)", impacto(60, 160, math.pi, 0, 0, 0, 40) == (1, 8))
verificar("bresenham recto", bresenham(0, 0, 3, 0) == [(0, 0), (1, 0), (2, 0), (3, 0)])
verificar("bresenham diagonal", bresenham(0, 0, 2, 2) == [(0, 0), (1, 1), (2, 2)])

# --- Integracion de lecturas ---
mp = Mapa(10, 6, inflar_celdas=0)
mp.marcar_visitada(2, 2)
# Robot en (2,2) mirando al este; pared a 61.25 cm del sensor frontal -> impacto en x = 40+11.25+61.25 = 112.5 cm -> c = 6
imp = None
for _ in range(1):
    imp = mp.integrar(40, 40, 0.0, "F", 61.25, True)
e = mp.estado()
verificar("impacto frontal en (6,2)", imp == (6, 2))
verificar("celdas atravesadas libres (3..5)", all(e[2, c] == 0 for c in (3, 4, 5)))
verificar("un solo eco ya marca ocupada (voto +6 >= 4)", e[2, 6] == 1)
verificar("detras del impacto sigue desconocida", e[2, 7] == -1)
mp.integrar(40, 40, 0.0, "F", 0, False)
verificar("timeout no cambia el mapa", (mp.estado() == e).all())
# Un solo 'libre' no borra una ocupacion fuerte
mp.integrar(40, 40, 0.0, "F", 61.25, True)
mp.integrar(40, 40, 0.0, "F", 61.25, True)       # votos de (6,2) = 18
mp.integrar(40, 40, 0.0, "F", 100, True)         # ahora el eco pasa de largo: un voto libre
verificar("ocupacion fuerte no se borra con un eco", mp.estado()[2, 6] == 1)
# Sin eco: libre debil, hace falta repetir
mp5 = Mapa(10, 6, inflar_celdas=0)
mp5.integrar_sin_eco(40, 40, 0.0, "F")
verificar("una observacion sin eco no declara libre", mp5.estado()[2, 4] == -1)
mp5.integrar_sin_eco(40, 40, 0.0, "F")
verificar("dos observaciones sin eco si (tramo corto)", mp5.estado()[2, 4] == 0 and mp5.estado()[2, 7] == -1)
# Pared justo en el borde entre celdas (x = 110): cae en la celda de la pared (6), no en la 5
mp6 = Mapa(10, 6, inflar_celdas=0)
verificar("profundidad: borde de celda -> celda de la pared", mp6.integrar(40, 40, 0.0, "F", 110 - 51.25, True) == (6, 2))
# Fuera de la zona: no se crea pared en el borde
mp2 = Mapa(5, 5, inflar_celdas=0)
verificar("impacto fuera del mapa no crea pared", mp2.integrar(40, 40, 0.0, "F", 140, True) is None
          and (mp2.estado() == 1).sum() == 0)

# --- Fronteras y BFS ---
mp3 = Mapa(6, 3, inflar_celdas=0)
for c in range(3):
    mp3.marcar_visitada(c, 1)
fr, dist = mp3.fronteras((0, 1))
verificar("fronteras = celdas visitadas junto a desconocidas", set(fr) == {(0, 1), (1, 1), (2, 1)})
verificar("ruta BFS", mp3.ruta_a((0, 1), (2, 1)) == [(0, 1), (1, 1), (2, 1)])

# --- Semantica sin duplicados (apunte p. 35) ---
mp4 = Mapa(10, 10, inflar_celdas=0)
mp4.marcar_visitada(1, 1)
mp4.integrar(20, 20, 0.0, "F", 48.75, True)      # ocupada en (4,1)
o1 = mp4.registrar_objeto("mochila", 4, 1, 0.8, 10, (1, 1, "E"))
o2 = mp4.registrar_objeto("mochila", 5, 1, 0.9, 11, (1, 1, "E"))
verificar("misma clase a 1 celda = mismo objeto", o1 is o2 and o1["n_obs"] == 2 and len(mp4.objetos) == 1)
verificar("con ocupacion observada queda confirmado", o1["estado"] == "confirmado")
mp4.registrar_objeto("botella", 4, 1, 0.7, 12, (1, 1, "E"))
verificar("otra clase = otro objeto", len(mp4.objetos) == 2)

print("\n%d/%d pruebas correctas" % (ok, ok + fallas))
raise SystemExit(1 if fallas else 0)
