// Movimiento.h - avance y giros por tiempo (sin encoders)
#ifndef MOVIMIENTO_H
#define MOVIMIENTO_H

#include <Arduino.h>
#include "Sensores.h"
#include "Config.h"

extern int VEL_AVANCE;
extern int VEL_GIRO;
extern unsigned long T_CELDA_MS;
extern float cmPorSegundo;
extern float tMuertoMs;
extern unsigned long T_GIRO90_MS;
extern int AJUSTE_DER;               // PWM extra a la rueda derecha

extern bool corregirConPared;        // control PD con la pared lateral (W0 / W1)

// T_CELDA_MS = tMuertoMs + CELDA_CM / cmPorSegundo
void recalcularTiempoCelda();

// Rapidez proporcional a (PWM - PWM_SIN_AVANCE)
#define PWM_SIN_AVANCE 50.0
float escalaVelocidad(float pwmNuevo, float pwmAntes);
void cambiarVelocidad(int velAvance, int velGiro);

typedef enum { MOV_OK, MOV_INTERRUMPIDO_CONTADO, MOV_INTERRUMPIDO_NO_CONTADO } ResultadoMov;

// Si se detiene por un obstaculo, la celda cuenta si ya llevaba la mitad
ResultadoMov avanzarUnaCelda();

void girar90(bool haciaDerecha);

void retrocederPoco(float cm);

// Avance continuo: avanceActualizar() mide un sensor por llamada.
//   AV_CELDA: paso por el centro de la siguiente celda
//   AV_OBSTACULO: algo a menos de DIST_ALTO_AVANCE_CM
#ifndef MOVIMIENTO_CONTINUO
#define MOVIMIENTO_CONTINUO 0
#endif
typedef enum { AV_SIGUE, AV_CELDA, AV_OBSTACULO } EventoAvance;

void avanceIniciar();
EventoAvance avanceActualizar();
void avanceFrenar();
float avanceFraccionCelda();       // 0..1 de la celda actual
float avanceUltimoFrente();
Distancias lecturasEnMarcha();

#endif
