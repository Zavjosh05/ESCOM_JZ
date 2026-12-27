// 02_multiplicacion.cpp
// Demuestra VMUL.F32: 4 multiplicaciones en 1 instruccion
#include "viz.hpp"

int main() {
    banner("Programa 2: Multiplicacion vectorial NEON (VMUL.F32)");

    float A[4] = {1.5f, 2.5f, 3.5f, 4.5f};
    float B[4] = {2.0f, 2.0f, 2.0f, 2.0f};

    section("Paso 1: Cargar los vectores en registros Q");
    print_lanes_header_4();
    float32x4_t va = vld1q_f32(A);
    float32x4_t vb = vld1q_f32(B);
    print_q_f32("Q1 = A", va);
    print_q_f32("Q2 = B", vb);

    section("Paso 2: Multiplicar lane por lane");
    float32x4_t vc = vmulq_f32(va, vb);             // VMUL.F32 Q0, Q1, Q2
    show_op_f32("multiplicacion", "VMUL.F32 Q0, Q1, Q2", va, vb, vc);

    section("Paso 3: Resultado");
    print_lanes_header_4();
    print_q_f32("Q0 = R", vc);

    summary(4, "VMUL.F32");

    printf("\n" COL_MAG "Caso de uso real:" COL_RESET " escalado de imagenes, normalizacion\n");
    printf("de coordenadas, ajuste de volumen en audio (todos requieren\n");
    printf("multiplicar miles de valores por el mismo factor o por otro vector).\n");
    return 0;
}
