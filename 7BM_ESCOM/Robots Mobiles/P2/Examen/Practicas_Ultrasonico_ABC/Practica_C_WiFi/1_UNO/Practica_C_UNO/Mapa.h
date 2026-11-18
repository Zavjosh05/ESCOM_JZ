// Mapa.h - reticula, pose, ray casting y evidencia
// x crece al este, y al norte. La orientacion inicial del robot es el norte.
// Evidencia por celda: 0 desconocido, <= -1 libre, >= 3 ocupado.
#ifndef MAPA_H
#define MAPA_H

#include <Arduino.h>
#include "Config.h"

#define EVID_MAX 10
#define EVID_MIN -10
#define EVID_RAYO_LIBRE -1
#define EVID_ECO_OCUPADO 3
#define EVID_ROBOT -3
#define UMBRAL_OCUPADO 3
#define UMBRAL_LIBRE -1

#define DIST_MIN_CM_MAPA 2.0
#define DIST_MAX_CM_MAPA 300.0

typedef enum { NORTE = 0, ESTE = 1, SUR = 2, OESTE = 3 } Direccion;

typedef struct {
  int8_t x;
  int8_t y;
  Direccion dir;
} Pose;

extern int8_t evidencia[MAPA_N][MAPA_N];  // [y][x]
extern uint8_t visitas[MAPA_N][MAPA_N];
extern Pose robot;
extern const int8_t dx[4];
extern const int8_t dy[4];

void inicializarMapa();
inline bool dentroMapa(int x, int y) { return x >= 0 && x < MAPA_N && y >= 0 && y < MAPA_N; }

// Direccion global de cada sensor
inline Direccion dirFrente(Direccion d) { return d; }
inline Direccion dirDerecha(Direccion d) { return (Direccion)((d + 1) % 4); }
inline Direccion dirAtras(Direccion d) { return (Direccion)((d + 2) % 4); }
inline Direccion dirIzquierda(Direccion d) { return (Direccion)((d + 3) % 4); }
const __FlashStringHelper *nombreDir(Direccion d);
char flechaDir(Direccion d);

// Celda del eco contando desde la del robot (minimo 1).
// desde_centro_cm: distancia del sensor al centro del robot.
int pasoObstaculo(float distancia_cm, float desde_centro_cm);

void marcarLibre(int x, int y);
void marcarOcupado(int x, int y);
void marcarRayo(float distancia_cm, Direccion dir, float desde_centro_cm);

extern uint32_t filasCambiadas;   // un bit por fila modificada

void registrarVisita();

// La pose se actualiza despues del movimiento
void girarPoseDerecha();
void girarPoseIzquierda();
void avanzarPose();

char simboloCelda(int8_t valor);
void imprimirMapa();
int contarFrontera();   // celdas libres junto a una desconocida

#endif
