// 04_producto_punto.cpp
// Producto punto: muestra la REDUCCION horizontal de un registro Q
#include "viz.hpp"

int main() {
    banner("Programa 4: Producto punto -- reduccion horizontal NEON");

    float A[8] = {1, 2, 3, 4, 5, 6, 7, 8};
    float B[8] = {1, 1, 1, 1, 1, 1, 1, 1};

    section("Datos de entrada");
    printf("  A = [1, 2, 3, 4, 5, 6, 7, 8]\n");
    printf("  B = [1, 1, 1, 1, 1, 1, 1, 1]\n");
    printf("  Producto punto = sum(A[i] * B[i]) = ?\n");

    section("Paso 1: acumular productos en un Q (acumulador SIMD)");
    float32x4_t acc = vdupq_n_f32(0.0f);            // acc = {0,0,0,0}
    print_lanes_header_4();
    print_q_f32("acc init", acc);

    // Primera iteracion: lanes 0..3
    float32x4_t a0 = vld1q_f32(A);
    float32x4_t b0 = vld1q_f32(B);
    acc = vmlaq_f32(acc, a0, b0);                   // acc += A[0..3]*B[0..3]
    printf("\n  Iteracion 1: acc += A[0..3] * B[0..3]   (VMLA.F32)\n");
    print_q_f32("Q1 = A[0..3]", a0);
    print_q_f32("Q2 = B[0..3]", b0);
    print_q_f32("acc despues", acc);

    // Segunda iteracion: lanes 4..7
    float32x4_t a1 = vld1q_f32(A + 4);
    float32x4_t b1 = vld1q_f32(B + 4);
    acc = vmlaq_f32(acc, a1, b1);                   // acc += A[4..7]*B[4..7]
    printf("\n  Iteracion 2: acc += A[4..7] * B[4..7]   (VMLA.F32)\n");
    print_q_f32("Q1 = A[4..7]", a1);
    print_q_f32("Q2 = B[4..7]", b1);
    print_q_f32("acc despues", acc);

    section("Paso 2: reduccion horizontal (sumar los 4 lanes)");
    printf("\n  Despues del loop, acc tiene 4 sumas parciales que hay\n");
    printf("  que combinar en un solo escalar. Esquema visual:\n\n");

    float buf[4]; vst1q_f32(buf, acc);
    printf("        acc = [ %5.1f  ,  %5.1f  ,  %5.1f  ,  %5.1f ]\n",
           buf[0], buf[1], buf[2], buf[3]);
    printf("                  \\        /         \\        /\n");
    printf("                   \\      /           \\      /\n");
    printf("                    " COL_YELLOW "%5.1f               %5.1f" COL_RESET "\n",
           buf[0]+buf[1], buf[2]+buf[3]);
    printf("                       \\                /\n");
    printf("                        \\              /\n");
    printf("                         " COL_GREEN "%5.1f" COL_RESET "  <-- resultado final\n\n",
           buf[0]+buf[1]+buf[2]+buf[3]);

    float resultado = buf[0] + buf[1] + buf[2] + buf[3];
    printf("  Producto punto A . B = " COL_GREEN "%.1f" COL_RESET " (esperado: 36)\n", resultado);

    printf("\n" COL_GREEN "============================================================" COL_RESET "\n");
    printf(  COL_GREEN " RESUMEN" COL_RESET "\n");
    printf("   8 multiply-accumulates en solo 2 instrucciones VMLA.\n");
    printf("   En escalar: 8 MUL + 8 ADD = 16 instrucciones.\n");
    printf("   Patron clave: acumular en SIMD, reducir al final.\n");
    printf(  COL_GREEN "============================================================" COL_RESET "\n");
    return 0;
}
