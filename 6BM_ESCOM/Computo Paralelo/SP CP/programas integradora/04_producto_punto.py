"""04_producto_punto.py — Producto punto con reduccion horizontal."""
import numpy as np
from viz import *

banner("Programa 4 (Python): Producto punto con numpy")

A = np.array([1, 2, 3, 4, 5, 6, 7, 8], dtype=np.float32)
B = np.ones(8, dtype=np.float32)

section("Datos de entrada")
print(f"  A = {A}")
print(f"  B = {B}")
print(f"  Objetivo: sum(A[i] * B[i])")

section("Paso 1: producto elemento a elemento (VMUL.F32 en NEON)")
P = A * B
print(f"  A * B = {P}")

section("Paso 2: visualizar lo que numpy hace internamente")
print(f"""
  numpy acumula los productos en un registro Q (4 lanes) y luego
  reduce horizontalmente. Conceptualmente:

       iter 1: acc = [{P[0]:.0f}, {P[1]:.0f}, {P[2]:.0f}, {P[3]:.0f}]    (A[0..3] * B[0..3])
       iter 2: acc = [{P[0]+P[4]:.0f}, {P[1]+P[5]:.0f}, {P[2]+P[6]:.0f}, {P[3]+P[7]:.0f}]   (acc += A[4..7] * B[4..7])
""")

acc_final = np.array([P[i] + P[i+4] for i in range(4)])
section("Paso 3: reduccion horizontal del registro acumulador")
show_reduction_tree(acc_final, label="acc")

resultado = np.dot(A, B)
print(f"\n  {GREEN}A . B = {resultado}{RESET}   (np.dot lo hace todo en una llamada)")

print(f"\n{GREEN}{'=' * 60}{RESET}")
print(f"{GREEN} RESUMEN{RESET}")
print("   8 multiply-accumulates ejecutados en SIMD por numpy.")
print("   numpy llama a la rutina sdot de BLAS (OpenBLAS, BLIS).")
print("   En ARM, OpenBLAS esta compilado con instrucciones NEON.")
print(f"{GREEN}{'=' * 60}{RESET}")

caso_uso("similitud coseno entre vectores (NLP, busqueda),\n"
         "redes neuronales (un perceptron es un producto punto + activacion).")
