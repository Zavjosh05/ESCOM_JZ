"""01_suma.py — Suma vectorial elemento a elemento con numpy."""
import numpy as np
from viz import *

banner("Programa 1 (Python): Suma vectorial con numpy")

print("""
En Python NO escribimos instrucciones NEON directamente. En su lugar
usamos numpy, que internamente compila a NEON cuando corre en ARM.
Cuando escribes A + B, numpy genera codigo equivalente a:
    VLD1.32 {Q0}, [A]
    VLD1.32 {Q1}, [B]
    VADD.F32 Q2, Q0, Q1   <-- 4 floats sumados en 1 instruccion
    VST1.32 {Q2}, [C]
""")

A = np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float32)
B = np.array([10.0, 20.0, 30.0, 40.0], dtype=np.float32)

section("Paso 1: arreglos numpy de tipo float32")
show_lanes_header(4)
show_lanes("Q1 = A", A)
show_lanes("Q2 = B", B)

section("Paso 2: una operacion vectorial (A + B)")
C = A + B
show_op_elementwise("A + B  (numpy lo traduce a VADD.F32 en ARM)", "+", A, B, C)

section("Paso 3: resultado")
show_lanes_header(4)
show_lanes("Q0 = C", C)

summary(4, "VADD.F32")
caso_uso("toda operacion vectorial en numpy. Es el bloque de\n"
         "construccion para algebra lineal, procesamiento de senales y vision.")
