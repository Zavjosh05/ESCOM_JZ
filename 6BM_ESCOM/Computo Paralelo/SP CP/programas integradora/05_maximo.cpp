// 05_maximo.cpp
// Encontrar el maximo de un arreglo usando VMAX.F32
#include "viz.hpp"

int main() {
    banner("Programa 5: Maximo de arreglo (VMAX.F32)");

    float A[8] = {3.5f, 1.2f, 7.8f, 2.1f, 9.3f, 4.6f, 8.0f, 5.5f};

    section("Datos");
    printf("  A = [3.5, 1.2, 7.8, 2.1, 9.3, 4.6, 8.0, 5.5]\n");
    printf("  Objetivo: encontrar el maximo\n");

    section("Paso 1: cargar 2 mitades en registros Q");
    float32x4_t lo = vld1q_f32(A);
    float32x4_t hi = vld1q_f32(A + 4);
    print_lanes_header_4();
    print_q_f32("Q1 = lo  ", lo);
    print_q_f32("Q2 = hi  ", hi);

    section("Paso 2: VMAX.F32 entre las dos mitades, lane a lane");
    float32x4_t m = vmaxq_f32(lo, hi);
    printf("\n  " COL_YELLOW "VMAX.F32 Q0, Q1, Q2" COL_RESET "\n");
    printf("  " COL_DIM "─────────────────────────────────────────────" COL_RESET "\n");
    float lb[4], hb[4], mb[4];
    vst1q_f32(lb, lo); vst1q_f32(hb, hi); vst1q_f32(mb, m);
    for (int i = 0; i < 4; ++i) {
        printf("   lane[%d]: max(%4.1f, %4.1f) = " COL_GREEN "%4.1f" COL_RESET "\n",
               i, lb[i], hb[i], mb[i]);
    }
    printf("  " COL_DIM "─────────────────────────────────────────────" COL_RESET "\n");
    print_q_f32("Q0 = max", m);

    section("Paso 3: reduccion horizontal para obtener el escalar");
    printf("\n  Ahora Q0 contiene 4 maximos parciales. Los reducimos:\n\n");
    printf("        Q0 = [ %4.1f  ,  %4.1f  ,  %4.1f  ,  %4.1f ]\n",
           mb[0], mb[1], mb[2], mb[3]);
    float p1 = (mb[0] > mb[1]) ? mb[0] : mb[1];
    float p2 = (mb[2] > mb[3]) ? mb[2] : mb[3];
    printf("                  \\     /         \\     /\n");
    printf("                   " COL_YELLOW "%4.1f             %4.1f" COL_RESET "  <- max parciales\n",
           p1, p2);
    float resultado = (p1 > p2) ? p1 : p2;
    printf("                       \\          /\n");
    printf("                        " COL_GREEN "%4.1f" COL_RESET "  <- maximo final\n\n", resultado);

    printf("  " COL_GREEN "Maximo = %.1f" COL_RESET "\n", resultado);

    summary(4, "VMAX.F32");
    printf("\n" COL_MAG "Caso de uso real:" COL_RESET " ReLU en redes neuronales\n");
    printf("(que es max(x, 0)), normalizacion de senales, deteccion de picos.\n");
    return 0;
}
