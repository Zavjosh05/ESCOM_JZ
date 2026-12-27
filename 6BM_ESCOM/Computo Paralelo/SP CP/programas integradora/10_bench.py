"""10_bench.py — Benchmark visual: Python puro vs numpy (SIMD)."""
import numpy as np
import time
from viz import *

banner("Programa 10 (Python): Benchmark Python puro vs numpy (SIMD)")

print("""
Este es el programa MAS IMPORTANTE para entender por que numpy/SIMD
importan. Sumamos dos arreglos de 100,000 floats con dos enfoques:

   1) Python puro:   un loop con sumas escalares
   2) numpy:         A + B  (que internamente usa NEON en ARM)
""")

N = 100_000
np.random.seed(42)
A = np.random.rand(N).astype(np.float32)
B = np.random.rand(N).astype(np.float32)

section("Metodo 1: Python puro (un escalar a la vez)")
t0 = time.perf_counter()
C_py = [A[i] + B[i] for i in range(N)]
t_py = (time.perf_counter() - t0) * 1000  # ms
print(f"  Tiempo: {RED}{t_py:8.2f} ms{RESET}")

section("Metodo 2: numpy (SIMD vectorizado, NEON en ARM)")
t0 = time.perf_counter()
C_np = A + B
t_np = (time.perf_counter() - t0) * 1000
print(f"  Tiempo: {GREEN}{t_np:8.2f} ms{RESET}")

speedup = t_py / t_np

section("Visualizacion del speedup")
# Barras proporcionales
max_bar = 50
py_bar = max_bar
np_bar = max(1, int(max_bar * t_np / t_py))

print(f"\n  Python puro {RED}{'█' * py_bar}{RESET}  {t_py:7.2f} ms")
print(f"  numpy/NEON  {GREEN}{'█' * np_bar}{RESET}  {t_np:7.2f} ms")

print(f"\n  {GREEN}Aceleracion: {speedup:.1f}x{RESET}")
print(f"  numpy es {speedup:.1f} veces mas rapido que Python puro\n")

section("Por que es tan grande la diferencia")
print("""
   Python puro:
     - cada operacion pasa por el interprete (chequeos de tipo, refcount)
     - una sola suma a la vez
     - sin vectorizacion

   numpy/NEON:
     - llama directamente a codigo C compilado
     - procesa 4 floats por instruccion NEON (Cortex-A8)
     - sin overhead del interprete

   En una pcDuino real este speedup puede ser de 100x-200x para
   arreglos grandes, gracias a que numpy esta compilado con -mfpu=neon.
""")

print(f"{GREEN}{'=' * 60}{RESET}")
print(f"{GREEN} CONCLUSION{RESET}")
print(f"   Regla #1 de codigo numerico en Python: NUNCA hagas un loop")
print(f"   sobre un array si puedes usar numpy. Es la diferencia entre")
print(f"   esperar segundos vs milisegundos.")
print(f"{GREEN}{'=' * 60}{RESET}")
