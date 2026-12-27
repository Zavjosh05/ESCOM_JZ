"""09_norma.py — Norma euclidiana de un vector."""
import numpy as np
from viz import *

banner("Programa 9 (Python): Norma euclidiana de un vector")

v = np.array([3.0, 4.0, 0.0, 0.0], dtype=np.float32)

section("Datos")
print(f"  v = {v}    |v| esperado = 5.0")

section("Paso 1: elevar al cuadrado cada componente (VMUL.F32 NEON)")
sq = v ** 2
show_op_elementwise("v ** 2 (cada lane * si mismo)", "²=", v, v, sq)

section("Paso 2: suma de los 4 lanes (reduccion horizontal)")
total = show_reduction_tree(sq, label="v²")

section("Paso 3: raiz cuadrada (escalar)")
norma = np.sqrt(total)
print(f"\n  sqrt({total:.1f}) = {GREEN}{norma:.2f}{RESET}")

section("Tres formas equivalentes en numpy")
n1 = np.linalg.norm(v)
n2 = np.sqrt(np.sum(v ** 2))
n3 = np.sqrt(v @ v)

print(f"  np.linalg.norm(v) = {n1}")
print(f"  np.sqrt(np.sum(v**2)) = {n2}")
print(f"  np.sqrt(v @ v) = {n3}")
print(f"\n  Las tres dan el mismo resultado, todas usan NEON internamente.")

print(f"\n{GREEN}{'=' * 60}{RESET}")
print(f"{GREEN} RESUMEN{RESET}")
print("   4 multiplicaciones en 1 instruccion VMUL.")
print("   3 sumas en arbol + 1 raiz cuadrada al final.")
print("   Patron general: SIMD para el cuerpo, escalar para reduccion.")
print(f"{GREEN}{'=' * 60}{RESET}")

caso_uso("distancia euclidiana entre vectores (KNN, k-means),\n"
         "normalizacion L2 en machine learning, magnitud de gradientes\n"
         "en deteccion de bordes (Sobel).")
