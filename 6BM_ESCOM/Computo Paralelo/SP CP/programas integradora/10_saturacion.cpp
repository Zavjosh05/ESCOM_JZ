// 10_saturacion.cpp
// Aritmetica saturada (VQADD): no hace overflow, satura al maximo
#include "viz.hpp"

int main() {
    banner("Programa 10: Suma SATURADA de bytes (VQADD.U8)");

    printf("\nEn imagenes, los pixeles son uint8 (0..255).\n");
    printf("Si sumamos 200 + 100, queremos " COL_YELLOW "255" COL_RESET ", no " COL_RED "44" COL_RESET
           " (overflow).\n");
    printf("NEON tiene VQADD que " COL_GREEN "satura automaticamente" COL_RESET ".\n");

    uint8_t A[16] = {200, 100, 250,  50, 255, 128, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10};
    uint8_t B[16] = {100, 100, 100, 100, 100, 200, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10};

    section("Datos");
    print_lanes_header_16();
    uint8x16_t va = vld1q_u8(A);
    uint8x16_t vb = vld1q_u8(B);
    print_q_u8("Q1 = A", va);
    print_q_u8("Q2 = B", vb);

    section("Comparacion: suma normal (con overflow) vs saturada");
    uint8x16_t vc_norm = vaddq_u8(va, vb);          // VADD.I8  -- overflow!
    uint8x16_t vc_sat  = vqaddq_u8(va, vb);         // VQADD.U8 -- saturada

    printf("\n  " COL_YELLOW "VADD.I8 Q0, Q1, Q2" COL_RESET
           "   (suma normal: " COL_RED "hace wraparound" COL_RESET ")\n");
    printf("  " COL_YELLOW "VQADD.U8 Q3, Q1, Q2" COL_RESET
           "  (suma saturada: " COL_GREEN "clamp a 255" COL_RESET ")\n");

    uint8_t cn[16], cs[16];
    vst1q_u8(cn, vc_norm); vst1q_u8(cs, vc_sat);

    printf("\n  Lane | A    + B    | Normal       | Saturada     |\n");
    printf("  " COL_DIM "-----+-------------+--------------+--------------+" COL_RESET "\n");
    for (int i = 0; i < 6; ++i) {
        int sum = A[i] + B[i];
        const char* warn_n = (sum > 255) ? COL_RED " <- WRAP" COL_RESET : "";
        const char* warn_s = (sum > 255) ? COL_GREEN " <- saturado" COL_RESET : "";
        printf("   %2d  | %3d + %3d   = %3d%s | = %3d%s\n",
               i, A[i], B[i], cn[i], warn_n, cs[i], warn_s);
    }

    section("Resultados completos");
    print_lanes_header_16();
    print_q_u8("Normal ", vc_norm);
    print_q_u8("Saturada", vc_sat);

    printf("\n" COL_GREEN "============================================================" COL_RESET "\n");
    printf(  COL_GREEN " RESUMEN" COL_RESET "\n");
    printf("   16 sumas saturadas en 1 sola instruccion VQADD.U8.\n");
    printf("   Sin VQADD, habria que hacer un if/clamp por cada pixel.\n");
    printf("   La saturacion es 'gratuita' en hardware NEON.\n");
    printf(  COL_GREEN "============================================================" COL_RESET "\n");

    printf("\n" COL_MAG "Caso de uso real:" COL_RESET " ajuste de brillo en imagenes\n");
    printf("(el pixel mas brillante es 255, no puede ser mas), audio digital\n");
    printf("(el sample maximo es +32767 en int16, evitar clipping audible),\n");
    printf("y procesamiento de video en general.\n");
    return 0;
}
