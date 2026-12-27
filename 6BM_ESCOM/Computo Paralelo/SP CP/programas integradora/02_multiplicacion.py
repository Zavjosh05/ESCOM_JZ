"""02_multiplicacion.py — Multiplicacion elemento a elemento."""
import numpy as np
from viz import *

banner("Programa 2 (Python): Multiplicacion vectorial con numpy")

A = np.array([1.5, 2.5, 3.5, 4.5], dtype=np.float32)
B = np.array([2.0, 2.0, 2.0, 2.0], dtype=np.float32)

section("Datos de entrada")
show_lanes_header(4)
show_lanes("Q1 = A", A)
show_lanes("Q2 = B", B)

section("Operacion: A * B  (numpy lo traduce a VMUL.F32 en ARM)")
C = A * B
show_op_elementwise("A * B", "*", A, B, C)

section("Resultado")
show_lanes_header(4)
show_lanes("Q0 = R", C)

print(f"""
{DIM}NOTA: como B es un vector de 2.0 constantes, numpy podria optimizar esto
con {RESET}A * 2.0{DIM}, que en NEON usa el {RESET}broadcast{DIM} (VDUP) + VMUL.{RESET}
""")

D = A * 2.0
section("Forma alternativa: A * escalar (usa VDUP + VMUL)")
show_lanes("A * 2.0", D)

summary(4, "VMUL.F32")
caso_uso("escalado de imagenes (contraste), normalizacion de\n"
         "vectores, ajuste de ganancia en audio digital.")
