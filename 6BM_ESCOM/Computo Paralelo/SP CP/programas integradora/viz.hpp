// viz.hpp - Utilidades de visualización para los programas NEON
// Incluir con: #include "viz.hpp"
#ifndef VIZ_HPP
#define VIZ_HPP

#include <arm_neon.h>
#include <cstdio>
#include <cstring>
#include <cstdint>

// ─── Colores ANSI ───────────────────────────────────────────────────────────
#define COL_CYAN   "\033[1;36m"
#define COL_YELLOW "\033[1;33m"
#define COL_GREEN  "\033[1;32m"
#define COL_RED    "\033[1;31m"
#define COL_BLUE   "\033[1;34m"
#define COL_MAG    "\033[1;35m"
#define COL_RESET  "\033[0m"
#define COL_DIM    "\033[2m"

// ─── Banner de sección ──────────────────────────────────────────────────────
static inline void banner(const char* title) {
    int n = (int)strlen(title);
    printf("\n" COL_CYAN);
    for (int i = 0; i < n + 4; ++i) printf("─");
    printf("\n  %s\n", title);
    for (int i = 0; i < n + 4; ++i) printf("─");
    printf(COL_RESET "\n");
}

static inline void section(const char* s) {
    printf("\n" COL_BLUE "▸ %s" COL_RESET "\n", s);
}

// ─── Encabezado de carriles (lanes) ─────────────────────────────────────────
static inline void print_lanes_header_4(void) {
    printf("            " COL_DIM "lane[0]     lane[1]     lane[2]     lane[3]" COL_RESET "\n");
    printf("           ───────────────────────────────────────────────\n");
}

static inline void print_lanes_header_8(void) {
    printf("           " COL_DIM " l0   l1   l2   l3   l4   l5   l6   l7" COL_RESET "\n");
    printf("          ──────────────────────────────────────────\n");
}

static inline void print_lanes_header_16(void) {
    printf("           " COL_DIM " l0  l1  l2  l3  l4  l5  l6  l7  l8  l9 l10 l11 l12 l13 l14 l15" COL_RESET "\n");
    printf("          ─────────────────────────────────────────────────────────────────\n");
}

// ─── Imprimir registro Q (128 bits) con distintas vistas ────────────────────
static inline void print_q_f32(const char* name, float32x4_t v) {
    float b[4]; vst1q_f32(b, v);
    printf("  %-8s [%9.2f |%9.2f |%9.2f |%9.2f]\n",
           name, b[0], b[1], b[2], b[3]);
}

static inline void print_q_s32(const char* name, int32x4_t v) {
    int32_t b[4]; vst1q_s32(b, v);
    printf("  %-8s [%9d |%9d |%9d |%9d]\n",
           name, b[0], b[1], b[2], b[3]);
}

static inline void print_q_u32_hex(const char* name, uint32x4_t v) {
    uint32_t b[4]; vst1q_u32(b, v);
    printf("  %-8s [%9x |%9x |%9x |%9x]\n",
           name, b[0], b[1], b[2], b[3]);
}

static inline void print_q_s16(const char* name, int16x8_t v) {
    int16_t b[8]; vst1q_s16(b, v);
    printf("  %-8s [", name);
    for (int i = 0; i < 8; ++i) printf("%4d%s", b[i], i < 7 ? "|" : "]\n");
}

static inline void print_q_u8(const char* name, uint8x16_t v) {
    uint8_t b[16]; vst1q_u8(b, v);
    printf("  %-8s [", name);
    for (int i = 0; i < 16; ++i) printf("%3d%s", b[i], i < 15 ? "|" : "]\n");
}

// ─── Visualización de la operación entre dos registros ──────────────────────
static inline void show_op_f32(const char* op_name,
                                const char* asm_instr,
                                float32x4_t A, float32x4_t B, float32x4_t R) {
    float a[4], b[4], r[4];
    vst1q_f32(a, A); vst1q_f32(b, B); vst1q_f32(r, R);
    printf("\n  " COL_YELLOW "%s" COL_RESET "  (%s)\n", asm_instr, op_name);
    printf("  " COL_DIM "─────────────────────────────────────────────────" COL_RESET "\n");
    for (int i = 0; i < 4; ++i) {
        printf("   lane[%d]: %8.2f  %s  %8.2f  =  " COL_GREEN "%8.2f" COL_RESET "\n",
               i, a[i],
               (strstr(op_name,"suma")? "+" :
                strstr(op_name,"mult")? "*" :
                strstr(op_name,"resta")? "-" : "?"),
               b[i], r[i]);
    }
    printf("  " COL_DIM "─────────────────────────────────────────────────" COL_RESET "\n");
    printf("  " COL_GREEN "→ 4 operaciones ejecutadas en 1 instruccion (paralelo)" COL_RESET "\n");
}

// ─── Resumen final ──────────────────────────────────────────────────────────
static inline void summary(int n_ops_paralelas, const char* instr_name) {
    printf("\n" COL_GREEN "============================================================" COL_RESET "\n");
    printf(  COL_GREEN " RESUMEN" COL_RESET "\n");
    printf("   %d operaciones ejecutadas en 1 instruccion %s\n",
           n_ops_paralelas, instr_name);
    printf("   Equivalente escalar: %d instrucciones separadas\n",
           n_ops_paralelas);
    printf("   Aceleracion teorica en Cortex-A8: hasta %dx\n", n_ops_paralelas);
    printf(  COL_GREEN "============================================================" COL_RESET "\n");
}

#endif // VIZ_HPP
