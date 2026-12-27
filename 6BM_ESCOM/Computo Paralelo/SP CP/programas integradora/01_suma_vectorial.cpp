// 01_suma_vectorial.cpp
// Demuestra VADD.F32: 4 sumas en 1 instruccion
// Compilar: arm-linux-gnueabihf-g++ -O2 -mcpu=cortex-a8 -mfpu=neon -mfloat-abi=hard 01_suma_vectorial.cpp -o 01_suma
#include "viz.hpp"

int main() {
    banner("Programa 1: Suma vectorial NEON (VADD.F32)");

    float A[4] = {1.0f, 2.0f, 3.0f, 4.0f};
    float B[4] = {10.0f, 20.0f, 30.0f, 40.0f};

    section("Paso 1: Cargar 4 floats en cada registro Q (128 bits)");
    print_lanes_header_4();
    float32x4_t va = vld1q_f32(A);                  // VLD1.32 {Q1}, [Rn]
    float32x4_t vb = vld1q_f32(B);                  // VLD1.32 {Q2}, [Rn]
    print_q_f32("Q1 = A", va);
    print_q_f32("Q2 = B", vb);
    printf("  " COL_DIM "(cada lane es un float independiente de 32 bits)" COL_RESET "\n");

    section("Paso 2: Sumar los registros, lane a lane, en paralelo");
    float32x4_t vc = vaddq_f32(va, vb);             // VADD.F32 Q0, Q1, Q2

    show_op_f32("suma vectorial", "VADD.F32 Q0, Q1, Q2", va, vb, vc);

    section("Paso 3: Guardar el registro Q0 en memoria");
    float C[4]; vst1q_f32(C, vc);                   // VST1.32 {Q0}, [Rn]
    print_lanes_header_4();
    print_q_f32("Q0 = C", vc);

    summary(4, "VADD.F32");

    printf("\n" COL_MAG "En comparacion, el codigo escalar requeriria:" COL_RESET "\n");
    printf("   VADD.F32 S0, S1, S2     ; C[0] = A[0] + B[0]\n");
    printf("   VADD.F32 S3, S4, S5     ; C[1] = A[1] + B[1]\n");
    printf("   VADD.F32 S6, S7, S8     ; C[2] = A[2] + B[2]\n");
    printf("   VADD.F32 S9, S10, S11   ; C[3] = A[3] + B[3]\n");
    printf("   " COL_DIM "(4 instrucciones, 4 ciclos)" COL_RESET "\n");
    return 0;
}
