// 06_suma_bytes.cpp
// Demuestra el poder maximo de NEON: 16 operaciones en 1 instruccion
#include "viz.hpp"

int main() {
    banner("Programa 6: Suma de 16 bytes en paralelo (VADD.I8)");

    printf("\nNEON puede operar sobre " COL_YELLOW "16 enteros de 8 bits" COL_RESET
           " simultaneamente,\n");
    printf("porque 16 bytes = 128 bits = 1 registro Q completo.\n");
    printf("Esto es CRITICO para procesamiento de imagenes (cada pixel = 1 byte).\n");

    uint8_t A[16] = {10,20,30,40,50,60,70,80,90,100,110,120,130,140,150,160};
    uint8_t B[16] = { 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16};

    section("Paso 1: cargar 16 bytes en cada registro Q");
    print_lanes_header_16();
    uint8x16_t va = vld1q_u8(A);
    uint8x16_t vb = vld1q_u8(B);
    print_q_u8("Q1 = A", va);
    print_q_u8("Q2 = B", vb);

    section("Paso 2: una sola instruccion VADD.I8 suma los 16 pares");
    uint8x16_t vc = vaddq_u8(va, vb);

    printf("\n  " COL_YELLOW "VADD.I8 Q0, Q1, Q2" COL_RESET
           "   (16 sumas independientes, en paralelo)\n\n");

    uint8_t cb[16]; vst1q_u8(cb, vc);
    printf("  " COL_DIM "primeros 4 lanes como ejemplo:" COL_RESET "\n");
    for (int i = 0; i < 4; ++i)
        printf("   lane[%2d]: %3d + %3d = " COL_GREEN "%3d" COL_RESET "\n",
               i, A[i], B[i], cb[i]);
    printf("   " COL_DIM "...y asi hasta lane[15], los 16 al mismo tiempo" COL_RESET "\n");

    section("Paso 3: resultado completo");
    print_lanes_header_16();
    print_q_u8("Q0 = R", vc);

    printf("\n" COL_GREEN "============================================================" COL_RESET "\n");
    printf(  COL_GREEN " RESUMEN" COL_RESET "\n");
    printf("   16 sumas ejecutadas en 1 sola instruccion VADD.I8.\n");
    printf("   Equivalente escalar: 16 instrucciones ADD separadas.\n");
    printf("   Aceleracion teorica en Cortex-A8: hasta 16x.\n");
    printf(  COL_GREEN "============================================================" COL_RESET "\n");

    printf("\n" COL_MAG "Caso de uso real:" COL_RESET " brillo/contraste de imagenes,\n");
    printf("ajustar exposicion, sumar canales RGB. Una imagen 640x480\n");
    printf("son 307200 pixeles -- procesar uno por uno seria imposible\n");
    printf("en tiempo real. Con NEON se procesan 16 a la vez.\n");
    return 0;
}
