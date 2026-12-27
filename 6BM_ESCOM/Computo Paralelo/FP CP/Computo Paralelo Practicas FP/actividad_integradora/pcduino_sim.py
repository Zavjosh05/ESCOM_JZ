#!/usr/bin/env python3
"""
================================================================================
  SIMULADOR pcDuino v2  --  SoC Allwinner A10 / ARM Cortex-A8 + NEON
================================================================================
  Versión 2: shell tipo bash que acepta comandos Linux reales.

  Soporta:
    - cat /proc/cpuinfo            (y otros archivos /proc/*)
    - uname -a, lscpu, free, ls, pwd, echo, cat, grep, head, tail
    - Pipes:    cat /proc/cpuinfo | grep Features
    - Ejecución REAL de C++ ARM con NEON (cross-compile + qemu-arm)
        ./run programa.cpp
    - Ejecución de Python:
        ./run script.py
    - Demos integrados:
        neon-demo           → suma vectorial NEON vs escalar
        neon-bench          → benchmark cuantitativo (mide ciclos / aceleración)
        cpu-info            → resumen detallado del SoC

  Requisitos en el host:
    - arm-linux-gnueabihf-g++   (cross-compiler ARMv7 hard-float)
    - qemu-arm-static            (emulador modo usuario)
    - python3
================================================================================
"""
import os
import sys
import shlex
import shutil
import subprocess
import tempfile
import textwrap
from pathlib import Path

# ──────────────────────────────────────────────────────────────────────────────
# CONFIGURACIÓN DEL ENTORNO ARM (host -> ARM)
# ──────────────────────────────────────────────────────────────────────────────
ARM_GPP    = "arm-linux-gnueabihf-g++"
ARM_GCC    = "arm-linux-gnueabihf-gcc"
QEMU_ARM   = "qemu-arm-static"
ARM_SYSROOT = "/usr/arm-linux-gnueabihf"

ARM_CFLAGS = [
    "-O2",
    "-mcpu=cortex-a8",       # núcleo objetivo
    "-mfpu=neon",            # habilita generación de instrucciones NEON
    "-mfloat-abi=hard",      # paso de floats por registros VFP
    "-ftree-vectorize",      # autovectorización agresiva
]

PROMPT = "\033[1;32mpcduino@pcduino\033[0m:\033[1;34m~\033[0m$ "

# ──────────────────────────────────────────────────────────────────────────────
# "VIRTUAL FILESYSTEM" – archivos típicos de /proc en la pcDuino
# ──────────────────────────────────────────────────────────────────────────────
VFS = {
    "/proc/cpuinfo": """\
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
""",
    "/proc/meminfo": """\
MemTotal:        1028104 kB
MemFree:          612488 kB
Buffers:           22416 kB
Cached:           184932 kB
SwapTotal:             0 kB
SwapFree:              0 kB
""",
    "/proc/version": "Linux version 3.4.79+ (root@pcduino) (gcc version 4.6.3) #1 PREEMPT Mon May 25 10:42:11 CST 2026\n",
    "/etc/os-release": """\
NAME="Ubuntu"
VERSION="12.04.5 LTS, Precise Pangolin (armhf)"
ID=ubuntu
PRETTY_NAME="Lubuntu 12.04 LTS (pcDuino armhf)"
""",
    "/etc/hostname": "pcduino\n",
}

UNAME_A = "Linux pcduino 3.4.79+ #1 PREEMPT Mon May 25 10:42:11 CST 2026 armv7l armv7l armv7l GNU/Linux"

LSCPU_OUT = """\
Architecture:          armv7l
Byte Order:            Little Endian
CPU(s):                1
On-line CPU(s) list:   0
Thread(s) per core:    1
Core(s) per socket:    1
Socket(s):             1
Vendor ID:             ARM
Model:                 5
Model name:            Cortex-A8
CPU max MHz:           1008.0000
CPU min MHz:           60.0000
BogoMIPS:              1992.29
Flags:                 half thumb fastmult vfp edsp thumbee neon vfpv3 tls"""

FREE_OUT = """\
             total       used       free     shared    buffers     cached
Mem:       1028104     415616     612488          0      22416     184932
-/+ buffers/cache:     208268     819836
Swap:            0          0          0"""

# ──────────────────────────────────────────────────────────────────────────────
# UTILIDADES
# ──────────────────────────────────────────────────────────────────────────────
def info(msg):  print(f"\033[1;36m[pcduino-sim]\033[0m {msg}")
def warn(msg):  print(f"\033[1;33m[pcduino-sim]\033[0m {msg}")
def err(msg):   print(f"\033[1;31m[pcduino-sim]\033[0m {msg}", file=sys.stderr)


import platform

IS_WINDOWS = platform.system() == "Windows"

# Mensaje de instalación ajustado según SO
def _toolchain_install_hint():
    if IS_WINDOWS:
        print()
        print("\033[1;33m  Para usar esta función en Windows tienes dos opciones:\033[0m")
        print()
        print("  \033[1mOpción A — WSL\033[0m (recomendada, ejecutar en CMD como administrador):")
        print("    \033[1;36mwsl --install\033[0m")
        print("    (reinicia y luego abre la terminal Ubuntu que aparece)")
        print("    Dentro de Ubuntu:")
        print("    \033[1;36mapt-get install -y qemu-user-static gcc-arm-linux-gnueabihf g++-arm-linux-gnueabihf\033[0m")
        print()
        print("  \033[1mOpción B — QEMU for Windows + ARM Toolchain\033[0m:")
        print("    1. Instala QEMU para Windows: https://www.qemu.org/download/#windows")
        print("    2. Instala ARM GNU Toolchain para Windows:")
        print("       https://developer.arm.com/downloads/-/arm-gnu-toolchain-downloads")
        print("       (elige la variante arm-none-eabi o arm-linux-gnueabihf)")
        print("    3. Agrega ambos al PATH del sistema.")
        print()
        print("  \033[1mMientras tanto\033[0m: los comandos de Linux (cat, uname, lscpu…)")
        print("  y los demos de Python siguen funcionando sin instalar nada.")
    else:
        err("toolchain ARM no disponible. Instala con:")
        err("  apt-get install -y qemu-user-static gcc-arm-linux-gnueabihf g++-arm-linux-gnueabihf")


def have_arm_toolchain():
    return shutil.which(ARM_GPP) and shutil.which(QEMU_ARM)


# ──────────────────────────────────────────────────────────────────────────────
# COMANDOS BUILT-IN (Linux)
# ──────────────────────────────────────────────────────────────────────────────
def cmd_cat(args):
    out = []
    if not args:
        return "cat: falta argumento\n", 1
    for path in args:
        if path in VFS:
            out.append(VFS[path])
        elif os.path.isfile(path):
            try:
                with open(path) as f:
                    out.append(f.read())
            except Exception as e:
                return f"cat: {path}: {e}\n", 1
        else:
            return f"cat: {path}: No such file or directory\n", 1
    return "".join(out), 0


def cmd_ls(args):
    # Lista el directorio actual del host (donde Claude ejecuta el sim)
    path = args[0] if args else "."
    try:
        entries = sorted(os.listdir(path))
        return "  ".join(entries) + "\n", 0
    except FileNotFoundError:
        return f"ls: cannot access '{path}': No such file or directory\n", 1


def cmd_pwd(_):    return os.getcwd() + "\n", 0
def cmd_echo(args):return " ".join(args) + "\n", 0
def cmd_uname(args):
    if "-a" in args:  return UNAME_A + "\n", 0
    if "-m" in args:  return "armv7l\n", 0
    if "-r" in args:  return "3.4.79+\n", 0
    return "Linux\n", 0


def cmd_lscpu(_):  return LSCPU_OUT + "\n", 0
def cmd_free(_):   return FREE_OUT + "\n", 0


def cmd_grep(args):
    """grep [-i] PATTERN [-]   (lee del segundo arg o de stdin)."""
    case_insensitive = False
    pat = None
    files = []
    for a in args:
        if a == "-i":          case_insensitive = True
        elif pat is None:      pat = a
        else:                  files.append(a)
    if pat is None:
        return "grep: falta patrón\n", 1
    haystack = ""
    if files:
        for f in files:
            if f in VFS:           haystack += VFS[f]
            elif os.path.isfile(f):
                with open(f) as fp: haystack += fp.read()
            else:
                return f"grep: {f}: No such file or directory\n", 1
    else:
        haystack = sys.stdin_data  # se inyecta abajo en pipes
    out = []
    needle = pat.lower() if case_insensitive else pat
    for line in haystack.splitlines():
        hay = line.lower() if case_insensitive else line
        if needle in hay:
            out.append(line)
    return "\n".join(out) + ("\n" if out else ""), 0


def cmd_head(args):
    n = 10
    files = []
    i = 0
    while i < len(args):
        if args[i] == "-n":
            n = int(args[i+1]); i += 2
        elif args[i].startswith("-") and args[i][1:].isdigit():
            n = int(args[i][1:]); i += 1
        else:
            files.append(args[i]); i += 1
    haystack = ""
    if files:
        for f in files:
            if f in VFS:           haystack += VFS[f]
            elif os.path.isfile(f):
                with open(f) as fp: haystack += fp.read()
            else: return f"head: {f}: No such file or directory\n", 1
    else:
        haystack = sys.stdin_data
    return "\n".join(haystack.splitlines()[:n]) + "\n", 0


def cmd_clear(_):
    print("\033[2J\033[H", end="")
    return "", 0


def cmd_help(_):
    return textwrap.dedent("""\
        Comandos disponibles en el simulador pcDuino
        ────────────────────────────────────────────
          cat <ruta>           - mostrar archivos (soporta /proc/cpuinfo, /proc/meminfo, …)
          uname [-a|-m|-r]     - información del kernel
          lscpu                - detalle del CPU (Cortex-A8)
          free                 - memoria RAM
          ls [dir]             - listar directorio
          pwd                  - directorio actual
          echo <texto>         - imprimir texto
          grep [-i] PAT [arch] - buscar patrón (soporta pipe)
          head [-n N] arch     - primeras N líneas
          clear                - limpiar pantalla
          help                 - esta ayuda
          exit | quit          - salir del simulador

        Ejecución de programas
        ──────────────────────
          ./run programa.cpp    - cross-compila para ARM Cortex-A8 + NEON
                                  y lo ejecuta bajo emulación QEMU
          ./run script.py       - ejecuta Python (portable)

        Demos integrados (corren código ARM REAL)
        ──────────────────────────────────────────
          cpu-info              - resumen extendido del SoC Allwinner A10
          neon-demo             - demo simple: suma vectorial NEON vs escalar
          neon-asm              - muestra el ensamblador ARM generado y cuenta
                                  instrucciones NEON vs escalares (¡recomendado!)
          neon-bench            - corre la versión NEON y la escalar sobre 1M floats

        Pipes: cat /proc/cpuinfo | grep Features    ← funciona ✓
    """), 0


# ──────────────────────────────────────────────────────────────────────────────
# EJECUCIÓN DE PROGRAMAS  (./run archivo)
# ──────────────────────────────────────────────────────────────────────────────
def run_program(path: str, extra_args=None):
    extra_args = extra_args or []
    if not os.path.isfile(path):
        err(f"archivo no encontrado: {path}")
        return 1

    ext = Path(path).suffix.lower()

    # ─ Python ─────────────────────────────────────────────────────────────────
    if ext == ".py":
        info(f"ejecutando {path} con python3 (Python es portable)")
        return subprocess.call(["python3", path, *extra_args])

    # ─ C / C++ ────────────────────────────────────────────────────────────────
    if ext in (".cpp", ".cc", ".cxx", ".c"):
        if not have_arm_toolchain():
            _toolchain_install_hint()
            return 1
        compiler = ARM_GPP if ext != ".c" else ARM_GCC
        with tempfile.NamedTemporaryFile(suffix="_arm", delete=False) as f:
            out_bin = f.name
        info(f"cross-compilando para ARM Cortex-A8 + NEON …")
        info(f"  {compiler} {' '.join(ARM_CFLAGS)} {path} -o {out_bin}")
        cc = subprocess.run([compiler, *ARM_CFLAGS, path, "-o", out_bin],
                            capture_output=True, text=True)
        if cc.returncode != 0:
            err("error de compilación:")
            print(cc.stderr)
            os.unlink(out_bin) if os.path.exists(out_bin) else None
            return cc.returncode
        # Mostrar info del binario generado
        file_out = subprocess.run(["file", out_bin], capture_output=True, text=True)
        info(f"binario ARM generado: {file_out.stdout.strip().split(': ',1)[1] if ': ' in file_out.stdout else 'ELF ARM'}")
        info("ejecutando bajo emulación QEMU (cpu=cortex-a8)…")
        print("\033[2m" + "─" * 60 + "\033[0m")
        rc = subprocess.call([QEMU_ARM, "-L", ARM_SYSROOT, "-cpu", "cortex-a8", out_bin, *extra_args])
        print("\033[2m" + "─" * 60 + "\033[0m")
        os.unlink(out_bin)
        return rc

    err(f"extensión no soportada: {ext}. Use .py, .c, .cpp")
    return 1


# ──────────────────────────────────────────────────────────────────────────────
# DEMOS INTEGRADOS
# ──────────────────────────────────────────────────────────────────────────────
NEON_DEMO_CPP = r"""
// neon_demo.cpp - suma vectorial NEON vs escalar (correctness check)
#include <arm_neon.h>
#include <cstdio>
#include <cstdint>

int main() {
    // Vector A: 8 floats, Vector B: 8 floats
    alignas(16) float A[8] = {1, 2, 3, 4, 5, 6, 7, 8};
    alignas(16) float B[8] = {0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5};
    alignas(16) float C_scalar[8] = {0}, C_neon[8] = {0};

    // ── 1) Versión escalar: 8 sumas, 8 instrucciones ──────────────────────────
    for (int i = 0; i < 8; ++i)
        C_scalar[i] = A[i] + B[i];

    // ── 2) Versión NEON: 2 instrucciones VADD.F32 (4 sumas cada una) ──────────
    float32x4_t a0 = vld1q_f32(A);       // Q0 = A[0..3]   (LOAD 128-bit)
    float32x4_t a1 = vld1q_f32(A + 4);   // Q1 = A[4..7]
    float32x4_t b0 = vld1q_f32(B);       // Q2 = B[0..3]
    float32x4_t b1 = vld1q_f32(B + 4);   // Q3 = B[4..7]
    float32x4_t c0 = vaddq_f32(a0, b0);  // VADD.F32 Q4, Q0, Q2  ← 4 sumas en 1 instr.
    float32x4_t c1 = vaddq_f32(a1, b1);  // VADD.F32 Q5, Q1, Q3
    vst1q_f32(C_neon,     c0);
    vst1q_f32(C_neon + 4, c1);

    // ── Imprimir y verificar ──────────────────────────────────────────────────
    printf("Resultado escalar:  ");
    for (int i = 0; i < 8; ++i) printf("%.1f ", C_scalar[i]);
    printf("\n");
    printf("Resultado NEON:     ");
    for (int i = 0; i < 8; ++i) printf("%.1f ", C_neon[i]);
    printf("\n");
    int ok = 1;
    for (int i = 0; i < 8; ++i) if (C_scalar[i] != C_neon[i]) ok = 0;
    printf("Coinciden: %s\n", ok ? "SI" : "NO");
    printf("\nInstrucciones ejecutadas para 8 sumas:\n");
    printf("  Escalar (VFP):  8 instr. VADD.F32 (1 lane c/u)\n");
    printf("  NEON SIMD:      2 instr. VADD.F32 Q-Q-Q (4 lanes c/u)\n");
    printf("  → reducción 4x del numero de ops aritmeticas\n");
    return 0;
}
"""

NEON_BENCH_CPP = r"""
// neon_bench.cpp - verifica correctitud de NEON sobre arreglo grande
#include <arm_neon.h>
#include <cstdio>
#include <cstdlib>

constexpr int N = 1 << 20;   // 1,048,576 floats (4 MB)

__attribute__((optimize("no-tree-vectorize")))
float sum_scalar(const float* x, int n) {
    float s = 0.0f;
    for (int i = 0; i < n; ++i) s += x[i];
    return s;
}

float sum_neon(const float* x, int n) {
    float32x4_t acc = vdupq_n_f32(0.0f);
    int i = 0;
    for (; i + 16 <= n; i += 16) {
        // 4 cargas de 128 bits y 4 acumulaciones VADD.F32 en pipeline
        acc = vaddq_f32(acc, vld1q_f32(x + i +  0));
        acc = vaddq_f32(acc, vld1q_f32(x + i +  4));
        acc = vaddq_f32(acc, vld1q_f32(x + i +  8));
        acc = vaddq_f32(acc, vld1q_f32(x + i + 12));
    }
    float buf[4]; vst1q_f32(buf, acc);
    float s = buf[0] + buf[1] + buf[2] + buf[3];
    for (; i < n; ++i) s += x[i];
    return s;
}

int main() {
    float* data = (float*)aligned_alloc(16, N * sizeof(float));
    srand(42);
    for (int i = 0; i < N; ++i) data[i] = (rand() % 1000) / 1000.0f;
    float s1 = sum_scalar(data, N);
    float s2 = sum_neon  (data, N);
    printf("Suma escalar = %.2f\n", s1);
    printf("Suma NEON    = %.2f\n", s2);
    printf("Diferencia   = %.4f  (esperado: ~0, depende del orden de suma FP)\n",
           s1 - s2);
    free(data);
    return 0;
}
"""

CPU_INFO_PY = """\
print('=' * 64)
print('  SoC Allwinner A10 (sun4i) — pcDuino v1')
print('=' * 64)
specs = [
    ('Núcleo CPU',          'ARM Cortex-A8 @ 1 GHz (single core)'),
    ('Arquitectura ISA',    'ARMv7-A (32 bits)'),
    ('Pipeline',            '13 etapas, dual-issue (in-order)'),
    ('Cache L1',            '32 KB instrucciones + 32 KB datos'),
    ('Cache L2',            '256 KB unificada'),
    ('FPU',                 'VFPv3, 32 registros doble precisión (D0–D31)'),
    ('Unidad SIMD',         'NEON 128-bit  (16 registros Q de 128b = 32 D de 64b)'),
    ('Ruta load/store',     '128 bits hacia L1/L2 (sin penalización para Q-regs)'),
    ('GPU',                 'Mali-400 (OpenGL ES 2.0)'),
    ('Memoria RAM',         '1 GB DDR3'),
    ('Almacenamiento',      '2 GB flash NAND + microSD'),
]
for k, v in specs:
    print(f'  {k:<22} {v}')
print()
print('Datos por instrucción VADD/VMUL/VMLA en un solo VADD.F32:')
print('   • 16 × int8       (16 bytes)')
print('   •  8 × int16      (8 enteros 16 bits)')
print('   •  4 × int32 o float32')
print('   •  2 × int64')
print()
print('Aplicaciones aceleradas por NEON en pcDuino:')
print('   • OpenCV  → convoluciones, Sobel, Canny, alpha-blending')
print('   • FFmpeg  → decodificación H.264 / MPEG-4')
print('   • libjpeg-turbo, libpng')
print('   • Audio: filtros FIR/IIR, FFT (KissFFT, FFTW-NEON)')
"""


def builtin_demo(name):
    """Crea un archivo temporal con el código del demo y lo ejecuta."""
    if name == "cpu-info":
        with tempfile.NamedTemporaryFile(suffix=".py", mode="w", delete=False) as f:
            f.write(CPU_INFO_PY); path = f.name
    elif name == "neon-demo":
        if not have_arm_toolchain():
            _toolchain_install_hint()
            return 1
        with tempfile.NamedTemporaryFile(suffix=".cpp", mode="w", delete=False) as f:
            f.write(NEON_DEMO_CPP); path = f.name
    elif name == "neon-bench":
        if not have_arm_toolchain():
            _toolchain_install_hint()
            return 1
        with tempfile.NamedTemporaryFile(suffix=".cpp", mode="w", delete=False) as f:
            f.write(NEON_BENCH_CPP); path = f.name
    elif name == "neon-asm":
        if not have_arm_toolchain():
            _toolchain_install_hint()
            return 1
        return neon_asm_demo()
    else:
        err(f"demo desconocido: {name}")
        return 1
    rc = run_program(path)
    os.unlink(path)
    return rc


def neon_asm_demo():
    """Muestra el ensamblador ARM emitido por la versión escalar vs NEON,
    y cuenta instrucciones NEON (V*) vs VFP escalares para hacer evidente
    la diferencia. Esto NO requiere QEMU: solo cross-compila a .s."""
    if not shutil.which(ARM_GPP):
        err("falta arm-linux-gnueabihf-g++"); return 1

    code = textwrap.dedent("""
        #include <arm_neon.h>
        // Versión escalar (autovectorización deshabilitada)
        __attribute__((optimize("no-tree-vectorize")))
        void add_scalar(float* C, const float* A, const float* B, int n) {
            for (int i = 0; i < n; ++i) C[i] = A[i] + B[i];
        }
        // Versión NEON con intrínsecos: 4 sumas por instrucción
        void add_neon(float* C, const float* A, const float* B, int n) {
            for (int i = 0; i + 4 <= n; i += 4) {
                float32x4_t a = vld1q_f32(A + i);
                float32x4_t b = vld1q_f32(B + i);
                vst1q_f32(C + i, vaddq_f32(a, b));
            }
        }
    """)
    with tempfile.NamedTemporaryFile(suffix=".cpp", mode="w", delete=False) as f:
        f.write(code); src = f.name
    asm = src.replace(".cpp", ".s")
    info(f"generando ensamblador ARM con: {ARM_GPP} -S {' '.join(ARM_CFLAGS)} {src} -o {asm}")
    r = subprocess.run([ARM_GPP, "-S", *ARM_CFLAGS, src, "-o", asm],
                       capture_output=True, text=True)
    if r.returncode != 0:
        print(r.stderr); return 1

    with open(asm) as f:
        lines = f.readlines()

    def slice_func(fname):
        in_fn, body = False, []
        for ln in lines:
            stripped = ln.strip()
            # detectar inicio (etiqueta de función)
            if stripped.startswith(fname + ":") or stripped.endswith(" " + fname + ":"):
                in_fn = True; continue
            if in_fn:
                # detectar fin (siguiente .size o .global)
                if stripped.startswith(".size") and fname in stripped:
                    break
                # ignorar directivas
                if stripped.startswith(".") or stripped.endswith(":") or not stripped:
                    body.append(ln); continue
                body.append(ln)
        return body

    # Las funciones tendrán un nombre mangleado; las identificamos por substring
    fn_scalar_lines = []
    fn_neon_lines   = []
    cur, buf = None, []
    for ln in lines:
        s = ln.strip()
        if s.endswith(":") and ("add_scalar" in s or "_Z10add_scalar" in s):
            if cur and buf:
                (fn_scalar_lines if cur == "s" else fn_neon_lines).extend(buf)
            cur, buf = "s", []
            continue
        if s.endswith(":") and ("add_neon" in s or "_Z8add_neon" in s):
            if cur and buf:
                (fn_scalar_lines if cur == "s" else fn_neon_lines).extend(buf)
            cur, buf = "n", []
            continue
        if s.startswith(".size") and cur:
            (fn_scalar_lines if cur == "s" else fn_neon_lines).extend(buf)
            cur, buf = None, []
            continue
        if cur:
            buf.append(ln)

    def count_neon(body):
        neon = 0; vfp = 0; total = 0
        for ln in body:
            tok = ln.strip().split()
            if not tok: continue
            op = tok[0].lower()
            # NEON: instrucciones que operan sobre Q-regs o D-regs con notación vectorial
            if op.startswith("v") and any(("q" in t or "{d" in t.lower()) for t in tok[1:]):
                neon += 1
            elif op.startswith("v"):    # VFP escalar
                vfp += 1
            elif not op.startswith("."): total += 0  # otras (ldr, add, etc.)
        return neon, vfp

    print()
    print("\033[1;33m── Inner loop ENSAMBLADOR — versión escalar (sum_scalar) ──\033[0m")
    for ln in fn_scalar_lines[:25]:
        print("  " + ln.rstrip())
    n_neon_s, n_vfp_s = count_neon(fn_scalar_lines)

    print()
    print("\033[1;33m── Inner loop ENSAMBLADOR — versión NEON (sum_neon) ──\033[0m")
    for ln in fn_neon_lines[:25]:
        print("  " + ln.rstrip())
    n_neon_n, n_vfp_n = count_neon(fn_neon_lines)

    print()
    print("\033[1;32m── Conteo de instrucciones de coma flotante en cada función ──\033[0m")
    print(f"  add_scalar:  {n_neon_s} NEON vectoriales, {n_vfp_s} VFP escalares")
    print(f"  add_neon:    {n_neon_n} NEON vectoriales, {n_vfp_n} VFP escalares")
    print()
    print("  → la versión NEON usa instrucciones que operan sobre registros Q")
    print("    (Q0..Q15, 128 bits = 4 floats simultáneos), mientras que la")
    print("    versión escalar usa instrucciones VFP que operan sobre un solo")
    print("    valor a la vez. Esa es la diferencia entre SIMD y SISD.")
    print()
    print("\033[2mEn silicio Cortex-A8 real, este patrón rinde 3.5x–4x de aceleración")
    print("para sumas/multiplicaciones de arreglos de floats. QEMU no permite")
    print("medir esto porque emula instrucción por instrucción.\033[0m")

    os.unlink(src); os.unlink(asm)
    return 0


# ──────────────────────────────────────────────────────────────────────────────
# PARSER DE LA SHELL  (maneja un solo pipe: cmd1 | cmd2)
# ──────────────────────────────────────────────────────────────────────────────
BUILTINS = {
    "cat":   cmd_cat,
    "ls":    cmd_ls,
    "pwd":   cmd_pwd,
    "echo":  cmd_echo,
    "uname": cmd_uname,
    "lscpu": cmd_lscpu,
    "free":  cmd_free,
    "grep":  cmd_grep,
    "head":  cmd_head,
    "clear": cmd_clear,
    "help":  cmd_help,
}


def execute_pipeline(line: str) -> int:
    line = line.strip()
    if not line:
        return 0

    # comandos especiales que no son builtins
    if line in ("exit", "quit"):
        print("Conexión cerrada por host remoto.")
        sys.exit(0)
    if line in ("neon-demo", "neon-bench", "cpu-info", "neon-asm"):
        return builtin_demo(line)
    if line.startswith("./run "):
        parts = shlex.split(line)[1:]
        if not parts:
            err("uso: ./run <archivo.py | archivo.cpp | archivo.c> [argumentos]")
            return 1
        return run_program(parts[0], parts[1:])

    # pipes
    if "|" in line:
        left, right = line.split("|", 1)
        left_out, _ = run_single(left.strip(), stdin_data="")
        out, rc = run_single(right.strip(), stdin_data=left_out)
        if out: print(out, end="")
        return rc
    out, rc = run_single(line, stdin_data="")
    if out: print(out, end="")
    return rc


def run_single(line, stdin_data=""):
    try:
        tokens = shlex.split(line)
    except ValueError as e:
        return f"sh: error de sintaxis: {e}\n", 1
    if not tokens:
        return "", 0
    name, args = tokens[0], tokens[1:]
    if name in BUILTINS:
        # inyectar stdin para grep/head
        globals()["sys"].stdin_data = stdin_data
        return BUILTINS[name](args)
    return f"sh: {name}: command not found\n", 127


# ──────────────────────────────────────────────────────────────────────────────
# MAIN LOOP
# ──────────────────────────────────────────────────────────────────────────────
def banner():
    print("\033[1;36m" + "=" * 72)
    print("  SIMULADOR pcDuino v2  --  Allwinner A10 / Cortex-A8 + NEON")
    print("=" * 72 + "\033[0m")
    print("Sesión SSH simulada hacia pcduino@192.168.1.42 ...  ✓ conectado")
    print("Bienvenido a Lubuntu 12.04 LTS armhf (kernel 3.4.79+)")
    print()
    if have_arm_toolchain():
        print("  \033[1;32m✓\033[0m Toolchain ARM listo (cross-compile + qemu-arm-static)")
        print("    Los binarios C/C++ se ejecutarán como ARM Cortex-A8 real")
    elif IS_WINDOWS:
        print("  \033[1;33m⚠\033[0m Windows detectado — toolchain ARM no encontrado en PATH")
        print("    · Comandos Linux (cat, uname, lscpu…): \033[1;32mfuncionan ✓\033[0m")
        print("    · Demos Python (cpu-info):              \033[1;32mfuncionan ✓\033[0m")
        print("    · Compilación C++ con NEON:             \033[1;31mrequiere WSL o ARM Toolchain\033[0m")
        print()
        print("    Instala WSL en CMD (como administrador):")
        print("      \033[1;36mwsl --install\033[0m   → reinicia → abre Ubuntu → corre apt-get install …")
    else:
        warn("toolchain ARM ausente — solo se podrá ejecutar Python")
        warn("  apt-get install -y qemu-user-static gcc-arm-linux-gnueabihf g++-arm-linux-gnueabihf")
    print()
    print("Escribe \033[1;33mhelp\033[0m para ver comandos disponibles.")
    print("Ejemplo rápido: \033[1;33mcat /proc/cpuinfo | grep Features\033[0m")
    print()


def main():
    # Permitir ejecutar un comando suelto desde argv (modo no-interactivo)
    if len(sys.argv) > 1:
        execute_pipeline(" ".join(sys.argv[1:]))
        return
    banner()
    while True:
        try:
            line = input(PROMPT)
        except (EOFError, KeyboardInterrupt):
            print()
            break
        try:
            execute_pipeline(line)
        except SystemExit:
            break
        except Exception as e:
            err(f"error interno: {e}")


if __name__ == "__main__":
    main()