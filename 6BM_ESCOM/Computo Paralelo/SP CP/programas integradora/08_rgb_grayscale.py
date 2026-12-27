"""08_rgb_grayscale.py — Conversion RGB -> escala de grises."""
import numpy as np
from viz import *

banner("Programa 8 (Python): Conversion RGB a escala de grises")

print("""
Una operacion clasica de vision: convertir una imagen RGB a escala
de grises usando los coeficientes ITU-R BT.601:
                Y = 0.299*R + 0.587*G + 0.114*B

numpy aplica esto pixel por pixel con SIMD (NEON). Cada pixel requiere
3 MUL + 2 ADD, pero NEON los hace en paralelo sobre 4 pixeles a la vez.
""")

# Imagen pequeña: 4 pixeles RGB
rgb = np.array([
    [255,   0,   0],   # rojo puro
    [  0, 255,   0],   # verde puro
    [  0,   0, 255],   # azul puro
    [128, 128, 128],   # gris medio
], dtype=np.float32)

coef = np.array([0.299, 0.587, 0.114], dtype=np.float32)

section("Datos: 4 pixeles RGB")
print(f"  {DIM}pixel  |   R     G     B  {RESET}")
print(f"  {DIM}-------+-------------------{RESET}")
for i, (name, (r, g, b)) in enumerate(zip(["rojo", "verde", "azul", "gris"], rgb)):
    print(f"  [{i}] {name:5s}| {r:5.0f} {g:5.0f} {b:5.0f}")

section("Paso 1: aplicar coeficientes a cada canal (VMUL por escalar)")
mul_r = rgb[:, 0] * coef[0]
mul_g = rgb[:, 1] * coef[1]
mul_b = rgb[:, 2] * coef[2]

print(f"\n  R * {coef[0]}  =  {mul_r}")
print(f"  G * {coef[1]}  =  {mul_g}")
print(f"  B * {coef[2]}  =  {mul_b}")

section("Paso 2: sumar los 3 canales (VADD.F32 vectorial)")
gris = mul_r + mul_g + mul_b

print(f"\n  pixel | R*0.299 + G*0.587 + B*0.114 = gris")
print(f"  {DIM}------+----------------------------+------{RESET}")
for i in range(4):
    print(f"   [{i}]  | {mul_r[i]:7.2f} + {mul_g[i]:7.2f} + {mul_b[i]:7.2f}   =  "
          f"{GREEN}{gris[i]:6.2f}{RESET}")

section("Atajo numpy: producto matriz-vector (BLAS)")
print(f"  {YELLOW}gris = rgb @ coef{RESET}  -- numpy llama a SGEMV de BLAS")
print(f"  {DIM}OpenBLAS en ARM esta compilado con NEON{RESET}")
gris2 = rgb @ coef
print(f"\n  Resultado: {GREEN}{gris2}{RESET}")

print(f"\n{GREEN}{'=' * 60}{RESET}")
print(f"{GREEN} RESUMEN{RESET}")
print("   Conversion RGB -> gris de 4 pixeles en ~3 instrucciones NEON.")
print("   Una imagen 640x480 son 307200 pixeles. Sin NEON tomaria")
print("   millones de operaciones escalares; con NEON unas 76800 instrs.")
print(f"{GREEN}{'=' * 60}{RESET}")

caso_uso("preprocesamiento para vision (Sobel, Canny operan sobre\n"
         "imagenes en gris), reduccion de costo computacional en\n"
         "deteccion de bordes y reconocimiento.")
