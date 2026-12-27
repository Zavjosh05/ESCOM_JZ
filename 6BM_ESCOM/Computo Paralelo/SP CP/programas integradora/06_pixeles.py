"""06_pixeles.py — Procesamiento de pixeles uint8 con numpy."""
import numpy as np
from viz import *

banner("Programa 6 (Python): Ajuste de brillo de imagen (uint8)")

print("""
Cuando trabajamos con imagenes en numpy (dtype=uint8), numpy procesa
16 pixeles por instruccion gracias a VADD.I8 (NEON puede operar sobre
128 bits = 16 bytes a la vez).
""")

# Una fila de 16 pixeles en escala de grises
pixeles = np.array([10, 20, 30, 40, 50, 60, 70, 80,
                    90, 100, 110, 120, 130, 140, 150, 160], dtype=np.uint8)

section("Datos: una fila de 16 pixeles")
print(f"  {' '.join(f'{p:3d}' for p in pixeles)}")

section("Operacion: aumentar brillo en 20 unidades")
print(f"  {YELLOW}numpy lo traduce a VADD.I8 (16 pixeles en 1 instruccion){RESET}\n")

nuevos = pixeles + np.uint8(20)
print("  Pixel   |  +20  | Resultado")
print(f"  {DIM}--------+-------+----------{RESET}")
for i in range(0, len(pixeles), 4):
    fila_orig = ', '.join(f'{p:3d}' for p in pixeles[i:i+4])
    fila_new  = ', '.join(f'{p:3d}' for p in nuevos[i:i+4])
    print(f"   [{fila_orig}]  -> [{fila_new}]")

section("CUIDADO: aritmetica uint8 hace wraparound")
print("""
  Si un pixel ya es 250 y le sumamos 20:
""")
demo = np.array([240, 250, 255, 100], dtype=np.uint8)
nuevos_demo = demo + np.uint8(20)
print(f"  Original:  {demo}")
print(f"  + 20:      {nuevos_demo}    {RED}<- overflow!{RESET}")
print()
print(f"  Para evitarlo en numpy:")
saturado = np.clip(demo.astype(np.int16) + 20, 0, 255).astype(np.uint8)
print(f"  {GREEN}np.clip(...) = {saturado}{RESET}   (saturado correctamente)")
print(f"  {DIM}En C++ con NEON se hace con VQADD.U8 (saturacion automatica){RESET}")

print(f"\n{GREEN}{'=' * 60}{RESET}")
print(f"{GREEN} RESUMEN{RESET}")
print("   numpy procesa 16 pixeles uint8 por instruccion NEON.")
print("   Una imagen 640x480 (307200 pixeles) se procesa en")
print("   solo ~19200 instrucciones NEON (vs 307200 escalares).")
print(f"{GREEN}{'=' * 60}{RESET}")

caso_uso("ajuste de brillo/contraste, conversion de color,\n"
         "binarizacion de imagenes (umbral), composicion alpha.")
