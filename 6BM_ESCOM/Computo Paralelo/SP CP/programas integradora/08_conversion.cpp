// 08_conversion.cpp
// Conversion vectorial int -> float con VCVT
#include "viz.hpp"

int main() {
    banner("Programa 8: Conversion int<->float vectorial (VCVT)");

    printf("\nNEON tiene instrucciones que convierten 4 enteros a 4 floats\n");
    printf("(o viceversa) en " COL_YELLOW "una sola instruccion VCVT" COL_RESET ".\n");
    printf("Tipico al normalizar pixeles uint8 al rango [0.0, 1.0].\n");

    int32_t A[4] = {10, 20, 30, 40};

    section("Paso 1: cargar enteros en un Q de 4 lanes de 32 bits");
    print_lanes_header_4();
    int32x4_t vi = vld1q_s32(A);
    print_q_s32("Q1 = A(int)", vi);

    section("Paso 2: convertir int32 -> float32 (4 lanes en 1 instruccion)");
    float32x4_t vf = vcvtq_f32_s32(vi);             // VCVT.F32.S32 Q0, Q1

    printf("\n  " COL_YELLOW "VCVT.F32.S32 Q0, Q1" COL_RESET
           "  (4 conversiones simultaneas)\n");
    int32_t ib[4]; vst1q_s32(ib, vi);
    float fb[4]; vst1q_f32(fb, vf);
    printf("  " COL_DIM "─────────────────────────────────────────────" COL_RESET "\n");
    for (int i = 0; i < 4; ++i)
        printf("   lane[%d]: int %3d  ->  float " COL_GREEN "%.1f" COL_RESET "\n",
               i, ib[i], fb[i]);
    printf("  " COL_DIM "─────────────────────────────────────────────" COL_RESET "\n");
    print_q_f32("Q0 (float)", vf);

    section("Paso 3: aplicar transformacion -- multiplicar por 0.5");
    float32x4_t vfh = vmulq_n_f32(vf, 0.5f);        // VMUL.F32 Q0, Q0, scalar
    printf("\n  " COL_YELLOW "VMUL.F32 Q0, Q0, 0.5" COL_RESET "\n");
    print_q_f32("Q0 * 0.5", vfh);

    section("Paso 4: volver a int (con redondeo)");
    int32x4_t vi2 = vcvtq_s32_f32(vfh);             // VCVT.S32.F32 Q1, Q0
    printf("\n  " COL_YELLOW "VCVT.S32.F32 Q1, Q0" COL_RESET "  (truncamiento hacia cero)\n");
    print_q_s32("Q1 (int)", vi2);

    summary(4, "VCVT");

    printf("\n" COL_MAG "Caso de uso real:" COL_RESET " procesar pixeles uint8 en\n");
    printf("OpenCV requiere convertirlos a float [0,1], aplicar filtros\n");
    printf("(Gaussiano, Sobel), y volver a uint8 con saturacion.\n");
    return 0;
}
