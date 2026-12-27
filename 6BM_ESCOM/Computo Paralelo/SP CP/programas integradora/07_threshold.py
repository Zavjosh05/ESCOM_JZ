"""07_threshold.py — Umbralizacion sin condicionales (mascaras)."""
import numpy as np
from viz import *

banner("Programa 7 (Python): Umbralizacion con np.where (mascaras)")

print("""
En SIMD no se pueden usar 'if' por elemento (rompen el paralelismo).
En su lugar se usan MASCARAS: una comparacion vectorial produce un
vector de True/False, y np.where selecciona valores en base a esa mascara.

Equivale a las instrucciones NEON: VCGT (compara) + VBSL (selecciona).
""")

A = np.array([1.0, 5.0, 2.0, 8.0, 0.5, 7.2, 3.1, 6.9], dtype=np.float32)
umbral = 3.0

section("Datos")
print(f"  A      = {A}")
print(f"  umbral = {umbral}")

section("Paso 1: comparacion vectorial (VCGT.F32 en NEON)")
mask = A > umbral
print(f"  {YELLOW}A > umbral{RESET}")
print(f"  {DIM}─────────────────────────────────────────────{RESET}")
for i in range(len(A)):
    sym = f"{GREEN}TRUE{RESET}" if mask[i] else f"{DIM}FALSE{RESET}"
    print(f"   lane[{i}]: {A[i]:.1f} > {umbral:.1f}  =  {sym}")
print(f"  {DIM}─────────────────────────────────────────────{RESET}")
print(f"  mascara = {mask}")

section("Paso 2: seleccion con np.where (VBSL en NEON)")
resultado = np.where(mask, A, 0.0)
print(f"  {YELLOW}np.where(mask, A, 0){RESET}  -- 'si mask True toma A, si no toma 0'")
print(f"  {DIM}─────────────────────────────────────────────{RESET}")
for i in range(len(A)):
    sel = f"A[{i}]={A[i]:.1f}" if mask[i] else "0.0"
    print(f"   lane[{i}]: mask={str(mask[i]):5s}  ->  toma {sel}  =  {GREEN}{resultado[i]:.1f}{RESET}")
print(f"  {DIM}─────────────────────────────────────────────{RESET}")

section("Resultado final")
print(f"  Original:    {A}")
print(f"  Umbralizado: {GREEN}{resultado}{RESET}")

print(f"\n{GREEN}{'=' * 60}{RESET}")
print(f"{GREEN} RESUMEN{RESET}")
print("   Comparar -> mascara -> seleccionar. SIN if por elemento.")
print("   En NEON: VCGT + VBSL = 2 instrucciones para 4 elementos.")
print(f"{GREEN}{'=' * 60}{RESET}")

caso_uso("binarizacion de imagenes (OpenCV cv2.threshold),\n"
         "ReLU en redes neuronales: np.where(x > 0, x, 0),\n"
         "filtrado de outliers en estadistica.")
