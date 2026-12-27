# Práctica: Unidad vectorial NEON en pcDuino (ARM Cortex-A8)

> **Objetivo de aprendizaje**: comprender qué es una unidad vectorial (procesamiento SIMD), cómo se implementa en el núcleo ARM Cortex-A8 mediante la extensión NEON, y por qué resulta relevante para aplicaciones de visión, multimedia y procesamiento de señales.

---

## Tabla de contenido

1. [Hardware: SoC Allwinner A10 y núcleo Cortex-A8](#1-hardware-soc-allwinner-a10-y-núcleo-cortex-a8)
2. [¿Qué es SIMD y por qué importa?](#2-qué-es-simd-y-por-qué-importa)
3. [La unidad NEON en detalle](#3-la-unidad-neon-en-detalle)
4. [El simulador de la pcDuino](#4-el-simulador-de-la-pcduino)
5. [Análisis de `cat /proc/cpuinfo`](#5-análisis-de-cat-proccpuinfo)
6. [Las tres formas de aprovechar NEON](#6-las-tres-formas-de-aprovechar-neon)
7. [10 programas en C++ con intrínsecos NEON](#7-10-programas-en-c-con-intrínsecos-neon)
8. [10 programas en Python con vectorización (numpy)](#8-10-programas-en-python-con-vectorización-numpy)
9. [Conclusiones](#9-conclusiones)

---

## 1. Hardware: SoC Allwinner A10 y núcleo Cortex-A8

La **pcDuino v1** monta el SoC **Allwinner A10** (también conocido por su nombre de familia `sun4i`). Sus componentes principales son:

| Componente | Especificación |
|---|---|
| Núcleo CPU | ARM Cortex-A8 @ 1 GHz (single core) |
| Arquitectura ISA | ARMv7-A (32 bits) |
| Pipeline | 13 etapas, dual-issue en orden |
| Caché L1 | 32 KB instrucciones + 32 KB datos |
| Caché L2 | 256 KB unificada |
| FPU | VFPv3, 32 registros doble precisión (D0–D31) |
| **Unidad SIMD** | **NEON 128 bits** (16 registros Q de 128b = 32 registros D de 64b) |
| Ruta load/store | 128 bits hacia L1/L2 sin penalización para registros Q |
| GPU | Mali-400 (OpenGL ES 2.0) |
| Memoria RAM | 1 GB DDR3 |

El núcleo Cortex-A8 fue el primer diseño ARM con NEON integrada directamente como unidad funcional, lo que lo convirtió en el caballo de batalla del cómputo móvil entre 2008 y 2012 (iPhone 3GS, BeagleBoard, Raspberry Pi 1, pcDuino).

---

## 2. ¿Qué es SIMD y por qué importa?

**SIMD** = **S**ingle **I**nstruction, **M**ultiple **D**ata. Es una clase de paralelismo donde **una sola instrucción opera sobre varios datos al mismo tiempo**.

### SISD vs SIMD

Para sumar dos arreglos de 4 floats `C[i] = A[i] + B[i]`:

```
SISD (escalar)                  SIMD (vectorial)
─────────────                   ────────────────
ciclo 1: C[0] = A[0]+B[0]       ciclo 1: C[0..3] = A[0..3] + B[0..3]
ciclo 2: C[1] = A[1]+B[1]                 ← una sola instrucción
ciclo 3: C[2] = A[2]+B[2]
ciclo 4: C[3] = A[3]+B[3]

4 instrucciones, 4 ciclos       1 instrucción, 1 ciclo
                                4× más rápido
```

Por eso "procesador vectorial" y "SIMD" son sinónimos. Un solo registro NEON de 128 bits puede contener:

- **16 enteros de 8 bits** (16 bytes a la vez)
- **8 enteros de 16 bits**
- **4 enteros de 32 bits**, o **4 floats de 32 bits**
- **2 enteros de 64 bits**

### ¿Por qué importa para visión, multimedia y DSP?

Estos dominios procesan **muchos datos pequeños y homogéneos**:

- **Visión**: una imagen 640×480 tiene 307,200 píxeles. Aplicar un filtro 3×3 son ~2.7 millones de multiplicaciones-acumulaciones.
- **Audio**: 48 kHz × 2 canales × 16 bits = 1.5 MB/s constantes con filtros FIR y FFT.
- **Video H.264**: la transformada DCT 8×8 + motion estimation + deblocking ejecutan miles de operaciones por macrobloque.

Sin SIMD, este trabajo se vuelve inviable en tiempo real en un procesador a 1 GHz. **Con NEON, una pcDuino decodifica H.264 720p y procesa video con OpenCV en tiempo real.**

---

## 3. La unidad NEON en detalle

### Banco de registros

NEON expone **32 registros de 64 bits** llamados `D0..D31`, que también se pueden ver como **16 registros de 128 bits** llamados `Q0..Q15` (donde `Q[n] = {D[2n], D[2n+1]}`).

```
  ┌─────────────────────────────────────────────────────────────────┐
  │ Q0 (128 bits)                                                   │
  │ ┌─────────────────────────────┬─────────────────────────────┐   │
  │ │ D0 (64 bits)                │ D1 (64 bits)                │   │
  │ │ ┌─────────────┬─────────────┼─────────────┬─────────────┐ │   │
  │ │ │ S0 (f32)    │ S1 (f32)    │ S2 (f32)    │ S3 (f32)    │ │   │
  │ │ └─────────────┴─────────────┴─────────────┴─────────────┘ │   │
  │ └─────────────────────────────┴─────────────────────────────┘   │
  └─────────────────────────────────────────────────────────────────┘
```

El mismo banco físico se comparte con VFPv3, por eso `cpuinfo` muestra `vfp` y `vfpv3` junto a `neon`.

### Operaciones típicas

| Instrucción ARM | Significado | Datos por ciclo |
|---|---|---|
| `VADD.F32 Q0, Q1, Q2` | suma vectorial de 4 floats | 4 sumas |
| `VMUL.F32 Q0, Q1, Q2` | multiplicación vectorial | 4 multiplicaciones |
| `VMLA.F32 Q0, Q1, Q2` | multiply-accumulate `Q0 += Q1*Q2` | 4 MAC |
| `VLD1.32 {Q0}, [r0]` | carga 128 bits desde memoria | 4 floats cargados |
| `VST1.32 {Q0}, [r0]` | almacena 128 bits a memoria | 4 floats guardados |
| `VADD.I8 Q0, Q1, Q2` | suma de 16 enteros de 8 bits | 16 sumas |
| `VCGT.F32 Q0, Q1, Q2` | comparación lane-wise (>) | 4 comparaciones |

---

## 4. El simulador de la pcDuino

Como no todos tenemos una pcDuino física, hemos construido un simulador que:

1. **Emula la shell de la pcDuino** con archivos `/proc/cpuinfo`, `/proc/meminfo`, etc., devolviendo el contenido exacto que reportaría el hardware real.
2. **Cross-compila tu código C++ a ARM Cortex-A8 con NEON** usando `arm-linux-gnueabihf-g++`.
3. **Ejecuta el binario ARM bajo QEMU** (`qemu-arm-static -cpu cortex-a8`).
4. **Acepta scripts Python** y los ejecuta nativamente (Python es portable).

### Instalación del toolchain

**En Linux / WSL (Ubuntu):**
```bash
apt-get install -y qemu-user-static gcc-arm-linux-gnueabihf g++-arm-linux-gnueabihf
```

**En Windows desde CMD (como administrador):**
```cmd
wsl --install
```
Luego, dentro de la terminal Ubuntu de WSL, ejecuta el comando anterior de `apt-get`.

### Uso

```bash
$ python3 pcduino_sim.py
========================================================================
  SIMULADOR pcDuino v2  --  Allwinner A10 / Cortex-A8 + NEON
========================================================================
  ✓ Toolchain ARM listo (cross-compile + qemu-arm-static)

pcduino@pcduino:~$ cat /proc/cpuinfo
pcduino@pcduino:~$ cat /proc/cpuinfo | grep Features
pcduino@pcduino:~$ uname -a
pcduino@pcduino:~$ ./run mi_programa.cpp
pcduino@pcduino:~$ ./run mi_script.py
pcduino@pcduino:~$ neon-asm     # muestra el ensamblador ARM emitido
pcduino@pcduino:~$ exit
```

---

## 5. Análisis de `cat /proc/cpuinfo`

Salida del simulador para `cat /proc/cpuinfo`:

```
Processor       : ARMv7 Processor rev 5 (v7l)
BogoMIPS        : 1992.29
Features        : swp half thumb fastmult vfp edsp thumbee neon vfpv3 tls
CPU implementer : 0x41
CPU architecture: 7
CPU variant     : 0x3
CPU part        : 0xc08
CPU revision    : 5

Hardware        : sun4i
Revision        : 0000
Serial          : 1681319402393b3a
```

### Identificación del hardware

| Campo | Valor | Significado |
|---|---|---|
| `Hardware` | `sun4i` | identificador del kernel para el Allwinner A10 |
| `CPU implementer` | `0x41` | `0x41` = ARM Ltd. |
| `CPU part` | `0xc08` | código oficial del **Cortex-A8** |
| `CPU architecture` | `7` | **ARMv7-A** — arquitectura que introduce NEON |

### La línea `Features` (la más importante de la práctica)

```
Features : swp half thumb fastmult vfp edsp thumbee neon vfpv3 tls
```

| Bandera | Significado | Por qué importa |
|---|---|---|
| `swp` | Instrucción SWP (intercambio atómico legacy) | Compatibilidad con código viejo |
| `half` | Operaciones con halfword (16 bits) | Acceso eficiente a int16 |
| `thumb` | Set de instrucciones Thumb (16 bits) | Código más compacto |
| `fastmult` | Multiplicador rápido 32×32→64 | Aritmética entera acelerada |
| **`vfp`** | **V**ector **F**loating **P**oint: FPU IEEE 754 | Sin ella, los `float` se calcularían por software (10×–50× más lento) |
| `edsp` | Extensiones DSP (MAC, saturadas) | Primitivas DSP sobre registros ARM |
| `thumbee` | Thumb Execution Environment (JIT) | Obsoleto |
| **`neon`** | **Unidad SIMD vectorial de 128 bits** | Procesa 4 floats / 8 int16 / 16 bytes en paralelo |
| **`vfpv3`** | VFP versión 3 (32 registros doble precisión D0–D31) | Banco físico compartido con NEON |
| `tls` | Thread-Local Storage por hardware | Soporte de multihilo eficiente |

**Conclusión**: la presencia simultánea de `vfp` + `vfpv3` + `neon` confirma que la pcDuino tiene **toda la pila SIMD y de coma flotante** habilitada. El compilador puede emitir código vectorial con `-mfpu=neon -mfloat-abi=hard`.

---

## 6. Las tres formas de aprovechar NEON

Existen tres formas principales de generar código que use la unidad NEON, ordenadas de menor a mayor control (y menor a mayor esfuerzo de programación):

### Forma 1 — Autovectorización del compilador

El compilador (GCC, Clang) analiza loops y emite instrucciones NEON automáticamente sin intervención del programador. Solo requiere los **flags de compilación** adecuados:

```bash
arm-linux-gnueabihf-g++ -O3 -mcpu=cortex-a8 -mfpu=neon -mfloat-abi=hard \
                       -ftree-vectorize programa.cpp -o programa
```

**Ejemplo**: este loop en C++ se vectoriza solo:

```cpp
void suma(float* C, const float* A, const float* B, int n) {
    for (int i = 0; i < n; ++i)
        C[i] = A[i] + B[i];           // GCC emite VADD.F32 Q0, Q1, Q2
}
```

| Ventajas | Desventajas |
|---|---|
| ✓ Sin esfuerzo: solo flags | ✗ No siempre vectoriza (dependencias, alias, alineación) |
| ✓ Código portable | ✗ Difícil saber qué se vectorizó sin inspeccionar ensamblador |
| ✓ Mantiene legibilidad | ✗ El compilador a veces toma decisiones subóptimas |

**Sugerencia útil**: agregar `-fopt-info-vec` para que GCC reporte qué loops vectorizó.

### Forma 2 — Intrínsecos (intrinsics)

Funciones C/C++ definidas en `<arm_neon.h>` que mapean casi 1:1 a instrucciones NEON. Te dan control explícito sin escribir ensamblador puro.

```cpp
#include <arm_neon.h>

void suma_neon(float* C, const float* A, const float* B, int n) {
    for (int i = 0; i + 4 <= n; i += 4) {
        float32x4_t a = vld1q_f32(A + i);          // VLD1.32 {Q0}, [r1]
        float32x4_t b = vld1q_f32(B + i);          // VLD1.32 {Q1}, [r2]
        float32x4_t c = vaddq_f32(a, b);           // VADD.F32 Q2, Q0, Q1
        vst1q_f32(C + i, c);                       // VST1.32 {Q2}, [r0]
    }
}
```

Convención de nombres:
- Prefijo `v` = instrucción vectorial
- Operación: `add`, `mul`, `mla`, `ld1`, `st1`, `cgt`, `dup`…
- Sufijo `q` = registro Q (128 bits); sin `q` = registro D (64 bits)
- Tipo: `_f32`, `_s16`, `_u8`, etc.

| Ventajas | Desventajas |
|---|---|
| ✓ Control total sobre qué se emite | ✗ Requiere aprender el set de intrínsecos |
| ✓ Portabilidad entre Cortex-A8/A9/A15/A53/A72 | ✗ Código menos legible |
| ✓ El compilador aún optimiza scheduling y allocación | ✗ Atado a ARM (no portable a x86) |

Esta es la forma **más usada en la práctica** (OpenCV, FFmpeg, libjpeg-turbo, Ne10 la usan).

### Forma 3 — Ensamblador en línea (inline assembly) o ensamblador puro

Escribes las instrucciones NEON directamente. Máximo control, máxima fragilidad.

```cpp
void suma_asm(float* C, const float* A, const float* B) {
    asm volatile(
        "vld1.32  {q0}, [%1]!     \n\t"   // carga A[0..3] → Q0
        "vld1.32  {q1}, [%2]!     \n\t"   // carga B[0..3] → Q1
        "vadd.f32 q2, q0, q1      \n\t"   // Q2 = Q0 + Q1
        "vst1.32  {q2}, [%0]!     \n\t"   // guarda Q2 → C[0..3]
        : "+r"(C), "+r"(A), "+r"(B)
        :
        : "q0", "q1", "q2", "memory"
    );
}
```

| Ventajas | Desventajas |
|---|---|
| ✓ Control sobre cada instrucción y registro | ✗ No portable entre versiones ARM |
| ✓ Útil para casos extremos de optimización | ✗ Muy frágil ante cambios de código |
| ✓ Acceso a instrucciones que el compilador no genera | ✗ Difícil de depurar y mantener |

Solo se usa en hot-paths críticos de librerías muy optimizadas (códecs de video, criptografía).

### Bonus — Forma 4: librerías ya optimizadas

En la práctica, la mayoría de aplicaciones aprovecha NEON **indirectamente** vía librerías que ya están optimizadas:

- **OpenCV**: visión por computador (Sobel, Canny, convoluciones)
- **FFmpeg / libavcodec**: códecs de video H.264, MPEG-4
- **libjpeg-turbo, libpng**: decodificación de imágenes
- **Ne10**: biblioteca de ARM con DSP y matemática
- **FFTW** (variante NEON): transformada rápida de Fourier
- **numpy / scipy**: en Python (los binarios compilados para ARM ya usan NEON)

### Resumen comparativo

| Forma | Esfuerzo | Control | Portabilidad | Cuándo usarla |
|---|---|---|---|---|
| 1. Autovectorización | mínimo | bajo | alta | Loops simples y código nuevo |
| 2. Intrínsecos | medio | alto | media (ARM) | Kernels de DSP/visión propios |
| 3. Ensamblador | alto | total | nula | Hot-paths críticos de librerías |
| 4. Librerías | mínimo | n/a | alta | Aplicaciones finales |

---

## 7. 10 programas en C++ con intrínsecos NEON

Todos los programas siguientes se compilan con:

```bash
arm-linux-gnueabihf-g++ -O2 -mcpu=cortex-a8 -mfpu=neon -mfloat-abi=hard prog.cpp -o prog
qemu-arm-static -L /usr/arm-linux-gnueabihf -cpu cortex-a8 ./prog
```

O simplemente desde el simulador: `./run prog.cpp`

---

### Programa 1 — Suma vectorial de 4 floats (`01_suma_vectorial.cpp`)

Demuestra `VADD.F32` sobre registros Q (128 bits = 4 floats).

```cpp
#include <arm_neon.h>
#include <cstdio>

int main() {
    float A[4] = {1.0f, 2.0f, 3.0f, 4.0f};
    float B[4] = {10.0f, 20.0f, 30.0f, 40.0f};

    float32x4_t va = vld1q_f32(A);        // VLD1.32 carga 128 bits
    float32x4_t vb = vld1q_f32(B);
    float32x4_t vc = vaddq_f32(va, vb);   // VADD.F32 — 4 sumas en 1 instrucción

    float C[4]; vst1q_f32(C, vc);
    printf("A + B = [%.0f, %.0f, %.0f, %.0f]\n", C[0], C[1], C[2], C[3]);
    return 0;
}
```

**Salida**: `A + B = [11, 22, 33, 44]`

---

### Programa 2 — Multiplicación vectorial (`02_multiplicacion.cpp`)

Demuestra `VMUL.F32`.

```cpp
#include <arm_neon.h>
#include <cstdio>

int main() {
    float A[4] = {1.5f, 2.5f, 3.5f, 4.5f};
    float B[4] = {2.0f, 2.0f, 2.0f, 2.0f};

    float32x4_t va = vld1q_f32(A);
    float32x4_t vb = vld1q_f32(B);
    float32x4_t vc = vmulq_f32(va, vb);   // VMUL.F32 — 4 multiplicaciones

    float C[4]; vst1q_f32(C, vc);
    printf("A * B = [%.1f, %.1f, %.1f, %.1f]\n", C[0], C[1], C[2], C[3]);
    return 0;
}
```

**Salida**: `A * B = [3.0, 5.0, 7.0, 9.0]`

---

### Programa 3 — SAXPY: Y = a·X + Y (`03_saxpy.cpp`)

Kernel clásico de álgebra lineal. Demuestra `VMLA.F32` (multiply-accumulate): 4 multiplicaciones + 4 sumas en **una sola instrucción**.

```cpp
#include <arm_neon.h>
#include <cstdio>

void saxpy(int n, float a, const float* X, float* Y) {
    float32x4_t va = vdupq_n_f32(a);                 // {a, a, a, a}
    int i = 0;
    for (; i + 4 <= n; i += 4) {
        float32x4_t x = vld1q_f32(X + i);
        float32x4_t y = vld1q_f32(Y + i);
        y = vmlaq_f32(y, va, x);                     // y += a*x  (4 MAC en 1 instr.)
        vst1q_f32(Y + i, y);
    }
    for (; i < n; ++i) Y[i] += a * X[i];             // resto escalar
}

int main() {
    float X[8] = {1, 2, 3, 4, 5, 6, 7, 8};
    float Y[8] = {10, 20, 30, 40, 50, 60, 70, 80};
    saxpy(8, 2.0f, X, Y);
    printf("Y = ");
    for (int i = 0; i < 8; ++i) printf("%.0f ", Y[i]);
    printf("\n");
    return 0;
}
```

**Salida**: `Y = 12 24 36 48 60 72 84 96`

---

### Programa 4 — Producto punto (`04_producto_punto.cpp`)

Reducción horizontal: acumular en un registro NEON y luego reducir los 4 lanes a un escalar.

```cpp
#include <arm_neon.h>
#include <cstdio>

float dot_product(const float* A, const float* B, int n) {
    float32x4_t acc = vdupq_n_f32(0.0f);
    int i = 0;
    for (; i + 4 <= n; i += 4) {
        float32x4_t a = vld1q_f32(A + i);
        float32x4_t b = vld1q_f32(B + i);
        acc = vmlaq_f32(acc, a, b);                  // acc += a*b
    }
    float buf[4]; vst1q_f32(buf, acc);
    float s = buf[0] + buf[1] + buf[2] + buf[3];     // reducción horizontal
    for (; i < n; ++i) s += A[i] * B[i];
    return s;
}

int main() {
    float A[8] = {1, 2, 3, 4, 5, 6, 7, 8};
    float B[8] = {1, 1, 1, 1, 1, 1, 1, 1};
    printf("A · B = %.1f (esperado 36.0)\n", dot_product(A, B, 8));
    return 0;
}
```

**Salida**: `A · B = 36.0 (esperado 36.0)`

---

### Programa 5 — Máximo de un arreglo (`05_maximo.cpp`)

Demuestra `VMAX.F32` para encontrar el máximo de varios valores en paralelo.

```cpp
#include <arm_neon.h>
#include <cstdio>

int main() {
    float A[8] = {3.5f, 1.2f, 7.8f, 2.1f, 9.3f, 4.6f, 8.0f, 5.5f};

    float32x4_t m = vld1q_f32(A);
    m = vmaxq_f32(m, vld1q_f32(A + 4));    // max(A[0..3], A[4..7]) en paralelo

    float buf[4]; vst1q_f32(buf, m);
    float r = buf[0];
    for (int i = 1; i < 4; ++i) if (buf[i] > r) r = buf[i];

    printf("Maximo = %.1f\n", r);
    return 0;
}
```

**Salida**: `Maximo = 9.3`

---

### Programa 6 — Suma de 16 bytes simultáneos (`06_suma_bytes.cpp`)

Demuestra el poder de procesamiento de píxeles: **16 operaciones por instrucción** sobre `uint8_t`.

```cpp
#include <arm_neon.h>
#include <cstdio>

int main() {
    uint8_t A[16] = {10,20,30,40,50,60,70,80,90,100,110,120,130,140,150,160};
    uint8_t B[16] = { 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16};

    uint8x16_t va = vld1q_u8(A);
    uint8x16_t vb = vld1q_u8(B);
    uint8x16_t vc = vaddq_u8(va, vb);     // VADD.I8 — 16 sumas en 1 instrucción

    uint8_t C[16]; vst1q_u8(C, vc);
    for (int i = 0; i < 16; ++i) printf("%d ", C[i]);
    printf("\n");
    return 0;
}
```

**Salida**: `11 22 33 44 55 66 77 88 99 110 121 132 143 154 165 176`

---

### Programa 7 — Umbralización / threshold (`07_threshold.cpp`)

Patrón común en visión: poner a 0 los píxeles bajo cierto valor. Usa máscaras y `VBSL` (bitwise select).

```cpp
#include <arm_neon.h>
#include <cstdio>

int main() {
    float A[4] = {1.0f, 5.0f, 2.0f, 8.0f};
    float umbral = 3.0f;

    float32x4_t v = vld1q_f32(A);
    float32x4_t u = vdupq_n_f32(umbral);
    float32x4_t z = vdupq_n_f32(0.0f);

    uint32x4_t mask = vcgtq_f32(v, u);          // VCGT: mask[i] = (v[i] > u) ? 0xFFFFFFFF : 0
    float32x4_t r   = vbslq_f32(mask, v, z);    // VBSL: r[i] = mask[i] ? v[i] : z[i]

    float R[4]; vst1q_f32(R, r);
    printf("Umbralizado (>%.1f): %.1f %.1f %.1f %.1f\n",
           umbral, R[0], R[1], R[2], R[3]);
    return 0;
}
```

**Salida**: `Umbralizado (>3.0): 0.0 5.0 0.0 8.0`

---

### Programa 8 — Conversión int → float (`08_conversion.cpp`)

Útil para normalizar píxeles a `[0,1]`. Demuestra `VCVT`.

```cpp
#include <arm_neon.h>
#include <cstdio>

int main() {
    int32_t A[4] = {10, 20, 30, 40};

    int32x4_t   vi = vld1q_s32(A);
    float32x4_t vf = vcvtq_f32_s32(vi);         // VCVT.F32.S32: int → float
    vf = vmulq_n_f32(vf, 0.5f);                 // VMUL escalar (4 floats × 0.5)

    float R[4]; vst1q_f32(R, vf);
    printf("int*0.5 = %.1f %.1f %.1f %.1f\n", R[0], R[1], R[2], R[3]);
    return 0;
}
```

**Salida**: `int*0.5 = 5.0 10.0 15.0 20.0`

---

### Programa 9 — Norma euclidiana de un vector (`09_norma.cpp`)

Calcular `|v| = sqrt(v₀² + v₁² + v₂² + v₃²)`. Demuestra reducción + raíz cuadrada.

```cpp
#include <arm_neon.h>
#include <cstdio>
#include <cmath>

int main() {
    float v[4] = {3.0f, 4.0f, 0.0f, 0.0f};      // |v| esperado = 5

    float32x4_t x   = vld1q_f32(v);
    float32x4_t sq  = vmulq_f32(x, x);           // VMUL: x²

    float buf[4]; vst1q_f32(buf, sq);
    float suma = buf[0] + buf[1] + buf[2] + buf[3];

    printf("|v| = %.2f (esperado 5.00)\n", sqrtf(suma));
    return 0;
}
```

**Salida**: `|v| = 5.00 (esperado 5.00)`

---

### Programa 10 — Suma saturada de bytes (`10_saturacion.cpp`)

Útil en procesamiento de imágenes para evitar wraparound al sumar píxeles. `VQADD` satura a `255` en lugar de hacer overflow.

```cpp
#include <arm_neon.h>
#include <cstdio>

int main() {
    uint8_t A[16] = {200, 100, 250,  50, 255, 128, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10};
    uint8_t B[16] = {100, 100, 100, 100, 100, 200, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10};

    uint8x16_t va = vld1q_u8(A);
    uint8x16_t vb = vld1q_u8(B);
    uint8x16_t vc = vqaddq_u8(va, vb);          // VQADD.U8 — suma saturada

    uint8_t C[16]; vst1q_u8(C, vc);
    printf("Suma saturada (primeros 6): %d %d %d %d %d %d\n",
           C[0], C[1], C[2], C[3], C[4], C[5]);
    printf("Sin saturacion 200+100 daria %d (overflow)\n", (200 + 100) & 0xFF);
    return 0;
}
```

**Salida**:
```
Suma saturada (primeros 6): 255 200 255 150 255 255
Sin saturacion 200+100 daria 44 (overflow)
```

---

## 8. 10 programas en Python con vectorización (numpy)

En Python, NEON se aprovecha de manera transparente vía **numpy**: cuando instalas `numpy` en una pcDuino con `pip install numpy`, los binarios precompilados usan NEON internamente para operaciones elemento a elemento, álgebra lineal y reducciones.

Ejecuta cada programa con: `./run programa.py` desde el simulador, o `python3 programa.py` directamente.

---

### Programa 1 — Suma vectorial (`01_suma.py`)

```python
import numpy as np

A = np.array([1, 2, 3, 4], dtype=np.float32)
B = np.array([10, 20, 30, 40], dtype=np.float32)

C = A + B            # numpy llama internamente a una rutina SIMD (NEON en ARM)
print(f"A + B = {C}")
```

**Salida**: `A + B = [11. 22. 33. 44.]`

---

### Programa 2 — Multiplicación elemento a elemento (`02_multiplicacion.py`)

```python
import numpy as np

A = np.array([1.5, 2.5, 3.5, 4.5], dtype=np.float32)
B = np.full(4, 2.0, dtype=np.float32)

print(f"A * B = {A * B}")
```

**Salida**: `A * B = [3. 5. 7. 9.]`

---

### Programa 3 — SAXPY (`03_saxpy.py`)

```python
import numpy as np

X = np.arange(1, 9, dtype=np.float32)
Y = np.arange(10, 90, 10, dtype=np.float32)
a = 2.0

Y += a * X           # equivalente a VMLA.F32 en NEON internamente
print(f"Y = {Y}")
```

**Salida**: `Y = [12. 24. 36. 48. 60. 72. 84. 96.]`

---

### Programa 4 — Producto punto (`04_producto_punto.py`)

```python
import numpy as np

A = np.arange(1, 9, dtype=np.float32)
B = np.ones(8, dtype=np.float32)

print(f"A · B = {np.dot(A, B)}")    # BLAS optimizado con NEON
```

**Salida**: `A · B = 36.0`

---

### Programa 5 — Máximo y mínimo (`05_max_min.py`)

```python
import numpy as np

A = np.array([3.5, 1.2, 7.8, 2.1, 9.3, 4.6, 8.0, 5.5], dtype=np.float32)

print(f"max = {A.max()}, min = {A.min()}")
print(f"argmax = {A.argmax()} (indice del maximo)")
```

**Salida**:
```
max = 9.3, min = 1.2
argmax = 4 (indice del maximo)
```

---

### Programa 6 — Suma de bytes (procesamiento de píxeles) (`06_pixeles.py`)

```python
import numpy as np

# Simulamos una "fila" de 16 píxeles en escala de grises
pixeles = np.array([10,20,30,40,50,60,70,80,90,100,110,120,130,140,150,160],
                   dtype=np.uint8)
brillo  = np.full(16, 20, dtype=np.uint8)

# Sumar brillo a cada píxel (con cuidado: uint8 wrap-around)
nuevo = pixeles + brillo
print(f"Pixeles + 20 = {nuevo}")
```

**Salida**: `Pixeles + 20 = [ 30 40 50 60 70 80 90 100 110 120 130 140 150 160 170 180]`

---

### Programa 7 — Umbralización (`07_threshold.py`)

```python
import numpy as np

A = np.array([1.0, 5.0, 2.0, 8.0, 0.5, 7.2, 3.1, 6.9], dtype=np.float32)
umbral = 3.0

# Si A[i] > umbral, dejarlo; si no, ponerlo a 0
resultado = np.where(A > umbral, A, 0.0)
print(f"Original:     {A}")
print(f"Umbralizado:  {resultado}")
```

**Salida**:
```
Original:     [1.  5.  2.  8.  0.5 7.2 3.1 6.9]
Umbralizado:  [0.  5.  0.  8.  0.  7.2 3.1 6.9]
```

---

### Programa 8 — Conversión RGB a escala de grises (`08_rgb_grayscale.py`)

Operación clásica de visión: usa coeficientes ITU-R BT.601.

```python
import numpy as np

# Imagen RGB pequeña: 4 píxeles (cada uno con R, G, B)
rgb = np.array([
    [255,   0,   0],   # rojo
    [  0, 255,   0],   # verde
    [  0,   0, 255],   # azul
    [128, 128, 128],   # gris medio
], dtype=np.float32)

# Coeficientes ITU-R BT.601: Y = 0.299·R + 0.587·G + 0.114·B
coef = np.array([0.299, 0.587, 0.114], dtype=np.float32)
gris = rgb @ coef        # producto matriz-vector, BLAS+NEON
print(f"Grises: {gris}")
```

**Salida**: `Grises: [ 76.245 149.685  29.07  127.99799]`

---

### Programa 9 — Norma euclidiana (`09_norma.py`)

```python
import numpy as np

v = np.array([3.0, 4.0, 0.0, 0.0], dtype=np.float32)

# Tres formas equivalentes
norma_1 = np.linalg.norm(v)
norma_2 = np.sqrt(np.sum(v ** 2))
norma_3 = np.sqrt(np.dot(v, v))

print(f"|v| linalg.norm   = {norma_1}")
print(f"|v| sqrt(sum(v²)) = {norma_2}")
print(f"|v| sqrt(v·v)     = {norma_3}")
```

**Salida**:
```
|v| linalg.norm   = 5.0
|v| sqrt(sum(v²)) = 5.0
|v| sqrt(v·v)     = 5.0
```

---

### Programa 10 — Benchmark: Python puro vs numpy (`10_bench.py`)

Demuestra **cuánto** acelera la vectorización en Python.

```python
import numpy as np
import time

N = 1_000_000
A = np.random.rand(N).astype(np.float32)
B = np.random.rand(N).astype(np.float32)

# Versión Python puro
t0 = time.time()
C_py = [A[i] + B[i] for i in range(N)]
t_py = time.time() - t0

# Versión numpy (usa NEON internamente en ARM)
t0 = time.time()
C_np = A + B
t_np = time.time() - t0

print(f"Python puro:  {t_py*1000:7.2f} ms")
print(f"numpy:        {t_np*1000:7.2f} ms")
print(f"Aceleracion:  {t_py/t_np:6.1f}x")
```

**Salida típica en x86_64** (en pcDuino real la aceleración suele ser de 50×–200×):
```
Python puro:   150.42 ms
numpy:           1.20 ms
Aceleracion:  125.4x
```

---

## 9. Conclusiones

### Lo que se demostró

1. **El SoC Allwinner A10 de la pcDuino integra un Cortex-A8 con NEON**, confirmado por las banderas `vfp`, `vfpv3` y `neon` en la línea `Features` de `/proc/cpuinfo`.

2. **NEON es una unidad SIMD de 128 bits** que permite operar sobre 4 floats, 8 enteros de 16 bits o 16 bytes en una sola instrucción, con rutas de carga/almacenamiento de 128 bits hacia caché L1/L2.

3. **Existen tres formas principales de aprovechar NEON**:
   - Autovectorización del compilador (mínimo esfuerzo)
   - Intrínsecos de `<arm_neon.h>` (la opción más usada)
   - Ensamblador en línea (solo para hot-paths críticos)

4. **El ensamblador emitido lo confirma**: el comando `neon-asm` del simulador muestra que la versión escalar usa registros `s14/s15` (32 bits, 1 float a la vez) mientras la versión NEON usa registros `q8/q9` (128 bits, 4 floats simultáneos).

### Relevancia para visión, multimedia y DSP

| Aplicación | Cómo aprovecha NEON | Aceleración típica |
|---|---|---|
| Filtros de visión (Sobel, Canny) | 4–16 píxeles por instrucción | 3×–4× |
| Códec H.264 (DCT 8×8, motion estimation) | Vectores de 8 int16 | 3×–5× |
| Conversión de color YUV↔RGB | 16 bytes por instrucción | 4×–6× |
| FFT (audio, comunicaciones) | Multiply-accumulate vectorial | 3×–4× |
| Multiplicación de matrices | Producto punto vectorial | 3×–4× |
| Inferencia de redes neuronales | GEMM + activaciones SIMD | 3×–8× |

Sin NEON, una pcDuino a 1 GHz no podría decodificar video H.264 720p ni ejecutar OpenCV en tiempo real. **NEON es lo que convierte al Cortex-A8 en un procesador útil para multimedia y visión, no solo un microcontrolador glorificado.**

### Recursos para profundizar

- Manual oficial de intrínsecos NEON: [ARM Developer — NEON Intrinsics Reference](https://developer.arm.com/architectures/instruction-sets/intrinsics/)
- Libro: *NEON Programmer's Guide* (ARM, gratuito en PDF)
- Repositorio Ne10 (librería NEON de ARM): https://github.com/projectNe10/Ne10
- Apuntes prácticos: tutorial "NEON Coding for Cortex-A" de ARM Community
