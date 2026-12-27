"""05_max_min.py — Maximo, minimo y argmax con numpy."""
import numpy as np
from viz import *

banner("Programa 5 (Python): Maximo y minimo con numpy")

A = np.array([3.5, 1.2, 7.8, 2.1, 9.3, 4.6, 8.0, 5.5], dtype=np.float32)

section("Datos de entrada")
print(f"  A = {A}")

section("Paso 1: numpy procesa el array por bloques de 4 con VMAX/VMIN")
print(f"  {DIM}Primera mitad:{RESET}  {A[:4]}")
print(f"  {DIM}Segunda mitad:{RESET} {A[4:]}")

m_partial = np.maximum(A[:4], A[4:])
print(f"\n  {YELLOW}VMAX.F32 entre las 2 mitades{RESET}")
print(f"  {DIM}─────────────────────────────────────────────{RESET}")
for i in range(4):
    print(f"   lane[{i}]: max({A[i]:.1f}, {A[i+4]:.1f}) = {GREEN}{m_partial[i]:.1f}{RESET}")
print(f"  {DIM}─────────────────────────────────────────────{RESET}")

section("Paso 2: reduccion final")
maximo = A.max()
minimo = A.min()
argmax = A.argmax()

print(f"  {GREEN}max(A) = {maximo}{RESET}")
print(f"  {GREEN}min(A) = {minimo}{RESET}")
print(f"  {GREEN}argmax(A) = {argmax}{RESET}   (indice del maximo)")

section("Comparacion: bucle Python vs numpy")
print(f"""
  {RED}Forma lenta (Python puro):{RESET}
      m = A[0]
      for i in range(1, len(A)):
          if A[i] > m: m = A[i]

  {GREEN}Forma rapida (numpy con NEON):{RESET}
      m = A.max()        # 1 llamada, vectorizada

  Para arreglos grandes (>1000 elementos), la version numpy es
  10x-100x mas rapida.
""")

summary(4, "VMAX.F32")
caso_uso("ReLU en redes neuronales (que es max(x, 0)),\n"
         "deteccion de picos en senales, normalizacion min-max.")
