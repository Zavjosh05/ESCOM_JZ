// 09_norma.cpp
// Norma euclidiana: |v| = sqrt(v0^2 + v1^2 + v2^2 + v3^2)
#include "viz.hpp"
#include <cmath>

int main() {
    banner("Programa 9: Norma euclidiana de un vector");

    float v[4] = {3.0f, 4.0f, 0.0f, 0.0f};  // |v| = 5

    section("Datos: v = (3, 4, 0, 0)   --   |v| esperado = 5");

    section("Paso 1: cargar el vector en un registro Q");
    print_lanes_header_4();
    float32x4_t x = vld1q_f32(v);
    print_q_f32("Q1 = v", x);

    section("Paso 2: elevar al cuadrado cada componente (VMUL)");
    float32x4_t sq = vmulq_f32(x, x);               // VMUL.F32 Q0, Q1, Q1

    printf("\n  " COL_YELLOW "VMUL.F32 Q0, Q1, Q1" COL_RESET "  (cada lane * si mismo)\n");
    float xb[4], sb[4]; vst1q_f32(xb, x); vst1q_f32(sb, sq);
    printf("  " COL_DIM "─────────────────────────────────────────────" COL_RESET "\n");
    for (int i = 0; i < 4; ++i)
        printf("   lane[%d]: %.1f * %.1f = " COL_GREEN "%.1f" COL_RESET "\n",
               i, xb[i], xb[i], sb[i]);
    printf("  " COL_DIM "─────────────────────────────────────────────" COL_RESET "\n");
    print_q_f32("Q0 = v^2", sq);

    section("Paso 3: sumar los 4 lanes (reduccion horizontal)");
    printf("\n   Q0 = [ %.1f , %.1f , %.1f , %.1f ]\n",
           sb[0], sb[1], sb[2], sb[3]);
    printf("            \\     /         \\     /\n");
    printf("            " COL_YELLOW "%.1f" COL_RESET "              " COL_YELLOW "%.1f" COL_RESET "\n",
           sb[0]+sb[1], sb[2]+sb[3]);
    printf("              \\                /\n");
    printf("               " COL_GREEN "%.1f" COL_RESET "  <- suma total\n",
           sb[0]+sb[1]+sb[2]+sb[3]);

    float suma = sb[0] + sb[1] + sb[2] + sb[3];

    section("Paso 4: raiz cuadrada (escalar)");
    float norma = sqrtf(suma);
    printf("\n   sqrt(%.1f) = " COL_GREEN "%.2f" COL_RESET "\n", suma, norma);

    printf("\n  " COL_GREEN "|v| = %.2f" COL_RESET "  (esperado: 5.00)\n", norma);

    printf("\n" COL_GREEN "============================================================" COL_RESET "\n");
    printf(  COL_GREEN " RESUMEN" COL_RESET "\n");
    printf("   4 multiplicaciones en 1 instruccion VMUL.\n");
    printf("   En escalar: 4 MUL + 3 ADD + 1 SQRT.\n");
    printf("   Patron: SIMD para el cuerpo, escalar para reduccion final.\n");
    printf(  COL_GREEN "============================================================" COL_RESET "\n");

    printf("\n" COL_MAG "Caso de uso real:" COL_RESET " distancia entre vectores (KNN,\n");
    printf("clustering), normalizacion de descriptores en SIFT/SURF, fisica\n");
    printf("de motores de juego, simulaciones de particulas.\n");
    return 0;
}
