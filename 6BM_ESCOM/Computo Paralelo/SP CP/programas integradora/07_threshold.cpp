// 07_threshold.cpp
// Umbralizacion: tipico en vision. Demuestra mascaras (VCGT) y VBSL.
#include "viz.hpp"

int main() {
    banner("Programa 7: Umbralizacion -- mascaras NEON (VCGT + VBSL)");

    printf("\nEn vision por computador es comun '" COL_YELLOW "umbralizar" COL_RESET
           "': dejar solo\n");
    printf("los pixeles que superan cierto valor y poner el resto a 0.\n");
    printf("NEON lo hace SIN saltos condicionales, usando mascaras.\n");

    float A[4] = {1.0f, 5.0f, 2.0f, 8.0f};
    float umbral = 3.0f;

    section("Paso 1: cargar datos y broadcast del umbral");
    print_lanes_header_4();
    float32x4_t v = vld1q_f32(A);
    float32x4_t u = vdupq_n_f32(umbral);
    float32x4_t z = vdupq_n_f32(0.0f);
    print_q_f32("Q1 = A     ", v);
    print_q_f32("Q2 = umbral", u);
    print_q_f32("Q3 = ceros ", z);

    section("Paso 2: VCGT genera una mascara (0xFFFFFFFF si v>u, 0 si no)");
    uint32x4_t mask = vcgtq_f32(v, u);              // VCGT.F32 Q4, Q1, Q2

    printf("\n  " COL_YELLOW "VCGT.F32 Q4, Q1, Q2" COL_RESET "  (compara lane a lane: >)\n");
    printf("  " COL_DIM "─────────────────────────────────────────────" COL_RESET "\n");
    float ab[4], ub[4]; vst1q_f32(ab, v); vst1q_f32(ub, u);
    uint32_t mb[4]; vst1q_u32(mb, mask);
    for (int i = 0; i < 4; ++i) {
        const char* res = (mb[i] == 0xFFFFFFFFu) ? "TRUE  (0xFFFFFFFF)" : "FALSE (0x00000000)";
        printf("   lane[%d]: %.1f > %.1f ? %s\n", i, ab[i], ub[i], res);
    }
    printf("  " COL_DIM "─────────────────────────────────────────────" COL_RESET "\n");
    print_q_u32_hex("Q4=mask", mask);

    section("Paso 3: VBSL selecciona usando la mascara");
    printf("  " COL_DIM "Para cada bit en Q4: si es 1 toma Q1, si es 0 toma Q3" COL_RESET "\n");

    float32x4_t r = vbslq_f32(mask, v, z);          // VBSL Q4, Q1, Q3

    printf("\n  " COL_YELLOW "VBSL Q4, Q1, Q3" COL_RESET "  (bitwise select)\n");
    float rb[4]; vst1q_f32(rb, r);
    printf("  " COL_DIM "─────────────────────────────────────────────" COL_RESET "\n");
    for (int i = 0; i < 4; ++i) {
        printf("   lane[%d]: mask=%-5s -> resultado = " COL_GREEN "%.1f" COL_RESET "\n",
               i, (mb[i] ? "TRUE" : "FALSE"), rb[i]);
    }
    printf("  " COL_DIM "─────────────────────────────────────────────" COL_RESET "\n");

    section("Paso 4: resultado final");
    print_lanes_header_4();
    print_q_f32("Q0 = R", r);

    printf("\n" COL_GREEN "============================================================" COL_RESET "\n");
    printf(  COL_GREEN " RESUMEN" COL_RESET "\n");
    printf("   Umbralizacion de 4 valores sin saltos condicionales (sin if).\n");
    printf("   Esto es VITAL en SIMD: los ifs rompen el paralelismo.\n");
    printf("   Patron: comparar -> mascara -> seleccionar.\n");
    printf(  COL_GREEN "============================================================" COL_RESET "\n");
    return 0;
}
