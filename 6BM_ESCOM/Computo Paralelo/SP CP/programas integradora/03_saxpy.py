"""03_saxpy.py — SAXPY: Y = a*X + Y (kernel BLAS basico)."""
import numpy as np
from viz import *

banner("Programa 3 (Python): SAXPY -- Y = a*X + Y")

print("""
SAXPY (Single-precision A*X Plus Y) es uno de los kernels mas usados
en BLAS. En numpy se escribe directamente Y += a*X y se traduce a
una secuencia VMLA.F32 sobre el Cortex-A8.
""")

X = np.array([1, 2, 3, 4], dtype=np.float32)
Y = np.array([10, 20, 30, 40], dtype=np.float32)
a = 2.0

section("Estado inicial")
show_lanes_header(4)
show_lanes("Q1 = X", X)
show_lanes("Q2 = Y", Y)
print(f"  escalar a = {a}")

section("Operacion fusionada: Y += a*X")
print(f"  {YELLOW}numpy llama a VMLA.F32 (multiply-accumulate){RESET}")
print(f"  {DIM}─────────────────────────────────────────────{RESET}")
Y_old = Y.copy()
Y += a * X
for i in range(4):
    print(f"   lane[{i}]: {Y_old[i]:5.1f} + {a:3.1f} * {X[i]:4.1f}  =  "
          f"{GREEN}{Y[i]:6.1f}{RESET}")
print(f"  {DIM}─────────────────────────────────────────────{RESET}")
print(f"  {GREEN}→ 4 MUL + 4 ADD = 8 ops en una instruccion VMLA{RESET}")

section("Resultado")
show_lanes_header(4)
show_lanes("Q2' = Y", Y)

print(f"\n{GREEN}{'=' * 60}{RESET}")
print(f"{GREEN} RESUMEN{RESET}")
print("   VMLA combina multiplicacion + suma en 1 instruccion.")
print("   8 ops aritmeticas (4 MUL + 4 ADD) en 1 ciclo NEON.")
print(f"{GREEN}{'=' * 60}{RESET}")

caso_uso("multiplicacion de matrices (GEMM), redes neuronales,\n"
         "transformaciones de coordenadas 3D, filtros IIR/FIR.")
