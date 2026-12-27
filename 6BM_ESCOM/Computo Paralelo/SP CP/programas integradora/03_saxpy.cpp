// 03_saxpy.cpp
// SAXPY: Y = a*X + Y  -- el kernel mas comun de algebra lineal
// Demuestra VMLA.F32 (multiply-accumulate): 8 ops en 1 instruccion
#include "viz.hpp"

int main() {
    banner("Programa 3: SAXPY -- Y = a*X + Y (VMLA.F32)");

    float X[4] = {1.0f, 2.0f, 3.0f, 4.0f};
    float Y[4] = {10.0f, 20.0f, 30.0f, 40.0f};
    float a = 2.0f;

    section("Paso 1: Estado inicial");
    print_lanes_header_4();
    float32x4_t vx = vld1q_f32(X);
    float32x4_t vy = vld1q_f32(Y);
    print_q_f32("Q1 = X", vx);
    print_q_f32("Q2 = Y", vy);
    printf("  escalar a = %.1f\n", a);

    section("Paso 2: Broadcast del escalar a un registro Q completo");
    float32x4_t va = vdupq_n_f32(a);                // VDUP.32 Q3, a
    printf("  " COL_YELLOW "VDUP.32 Q3, a" COL_RESET "  (copia el escalar a los 4 lanes)\n");
    print_q_f32("Q3 = {a..a}", va);

    section("Paso 3: VMLA.F32 Q2, Q3, Q1  (Y = Y + a*X, fusionado)");
    float32x4_t vy_new = vmlaq_f32(vy, va, vx);     // VMLA.F32 Q2, Q3, Q1

    printf("\n  " COL_YELLOW "VMLA.F32 Q2, Q3, Q1" COL_RESET "  (multiply-accumulate vectorial)\n");
    printf("  " COL_DIM "─────────────────────────────────────────────────" COL_RESET "\n");
    float xb[4], yb[4], ab[4], rb[4];
    vst1q_f32(xb, vx); vst1q_f32(yb, vy);
    vst1q_f32(ab, va); vst1q_f32(rb, vy_new);
    for (int i = 0; i < 4; ++i) {
        printf("   lane[%d]: %5.1f + %3.1f * %5.1f  =  " COL_GREEN "%6.1f" COL_RESET "\n",
               i, yb[i], ab[i], xb[i], rb[i]);
    }
    printf("  " COL_DIM "─────────────────────────────────────────────────" COL_RESET "\n");
    printf("  " COL_GREEN "→ 4 multiplicaciones + 4 sumas = 8 ops en 1 instruccion" COL_RESET "\n");

    section("Paso 4: Resultado final");
    print_lanes_header_4();
    print_q_f32("Q2' = Y", vy_new);

    printf("\n" COL_GREEN "============================================================" COL_RESET "\n");
    printf(  COL_GREEN " RESUMEN" COL_RESET "\n");
    printf("   VMLA combina multiplicacion + suma en 1 instruccion.\n");
    printf("   8 operaciones aritmeticas (4 MUL + 4 ADD) ejecutadas en 1 ciclo.\n");
    printf("   En escalar: 8 instrucciones separadas. Aceleracion hasta 8x.\n");
    printf(  COL_GREEN "============================================================" COL_RESET "\n");

    printf("\n" COL_MAG "Caso de uso real:" COL_RESET " es la base de TODO el algebra lineal\n");
    printf("(BLAS, LAPACK, redes neuronales, transformaciones 3D).\n");
    return 0;
}
