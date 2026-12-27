"""viz.py — utilidades visuales para los programas Python del simulador NEON.

Importar con:  from viz import *
"""
import numpy as np

# Colores ANSI
CYAN   = "\033[1;36m"
YELLOW = "\033[1;33m"
GREEN  = "\033[1;32m"
RED    = "\033[1;31m"
BLUE   = "\033[1;34m"
MAG    = "\033[1;35m"
DIM    = "\033[2m"
RESET  = "\033[0m"


def banner(title: str) -> None:
    """Imprime un banner de seccion."""
    n = len(title) + 4
    print(f"\n{CYAN}{'─' * n}")
    print(f"  {title}")
    print(f"{'─' * n}{RESET}")


def section(s: str) -> None:
    """Imprime un sub-encabezado de paso."""
    print(f"\n{BLUE}▸ {s}{RESET}")


def show_lanes(name: str, arr, lane_count: int = 4, width: int = 9, fmt: str = ".2f") -> None:
    """Imprime un arreglo como si fueran lanes de un registro Q."""
    arr = np.asarray(arr).flatten()
    cells = " | ".join(f"{x:{width}{fmt}}" for x in arr[:lane_count])
    print(f"  {name:<10}[{cells}]")


def show_lanes_header(lane_count: int = 4) -> None:
    """Imprime el encabezado lane[0] | lane[1] | ... según el conteo."""
    cells = "  ".join(f"lane[{i}]   " for i in range(lane_count))
    print(f"           {DIM}{cells}{RESET}")
    print(f"          {'─' * (12 * lane_count)}")


def show_op_elementwise(op_name: str,
                        op_sym: str,
                        A,
                        B,
                        R,
                        fmt: str = "7.2f") -> None:
    """Visualiza una operacion elemento a elemento entre dos arreglos."""
    A = np.asarray(A).flatten()
    B = np.asarray(B).flatten()
    R = np.asarray(R).flatten()
    n = min(len(A), len(B), len(R), 4)  # mostrar maximo 4 lanes
    print(f"\n  {YELLOW}{op_name}{RESET}")
    print(f"  {DIM}{'─' * 50}{RESET}")
    for i in range(n):
        print(f"   lane[{i}]: {A[i]:{fmt}}  {op_sym}  {B[i]:{fmt}}  =  "
              f"{GREEN}{R[i]:{fmt}}{RESET}")
    if len(A) > 4:
        print(f"   {DIM}... ({len(A) - 4} lanes mas, todos en paralelo){RESET}")
    print(f"  {DIM}{'─' * 50}{RESET}")


def show_reduction_tree(arr, label: str = "acc") -> float:
    """Visualiza la reduccion horizontal de 4 valores como un arbol."""
    arr = np.asarray(arr).flatten()
    if len(arr) != 4:
        raise ValueError("show_reduction_tree requiere 4 valores")
    a, b, c, d = arr
    p1 = a + b
    p2 = c + d
    total = p1 + p2
    print(f"\n        {label} = [ {a:5.1f}  ,  {b:5.1f}  ,  {c:5.1f}  ,  {d:5.1f} ]")
    print(f"                   \\        /         \\        /")
    print(f"                    {YELLOW}{p1:5.1f}{RESET}              {YELLOW}{p2:5.1f}{RESET}")
    print(f"                         \\               /")
    print(f"                          {GREEN}{total:5.1f}{RESET}  <- resultado final")
    return total


def summary(n_ops: int, instr: str) -> None:
    """Imprime un cuadro de resumen."""
    print(f"\n{GREEN}{'=' * 60}{RESET}")
    print(f"{GREEN} RESUMEN{RESET}")
    print(f"   {n_ops} operaciones que numpy ejecuta vectorialmente.")
    print(f"   En ARM Cortex-A8, numpy usa internamente la instruccion {instr}")
    print(f"   procesando 4 floats / 16 bytes por instruccion (NEON SIMD).")
    print(f"{GREEN}{'=' * 60}{RESET}")


def caso_uso(text: str) -> None:
    print(f"\n{MAG}Caso de uso real:{RESET} {text}")
