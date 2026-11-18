// Explorador.h - medir, mapear, decidir y mover
// Se elige la celda vecina transitable con menos visitas; desempata el menor
// giro y luego mas vecinos desconocidos.
#ifndef EXPLORADOR_H
#define EXPLORADOR_H

#include <Arduino.h>
#include "Sensores.h"
#include "Mapa.h"
#include "Movimiento.h"

// Sin eco cuenta como libre para decidir (nunca para el mapa).
#define SIN_ECO_ES_LIBRE 1

#define RONDAS_FILTRO 5   // lecturas por sensor (mediana)

// Tras 4 giros seguidos en la misma celda solo se permite avanzar o dar
// media vuelta.
#define MAX_GIROS_SEGUIDOS 4

typedef enum { ACC_ADELANTE = 0, ACC_IZQUIERDA, ACC_DERECHA, ACC_ATRAS, ACC_NINGUNA } Accion;

extern Distancias ultimaObs;
extern Distancias ultimaCruda;

// Robot quieto: mide, filtra, proyecta y registra la visita
Distancias observar();

// Igual que observar() con lecturas ya tomadas (en marcha)
Distancias registrarObservacion(Distancias d);

Accion elegirAccion(const Distancias &d);

// Mueve y despues actualiza la pose. false si no se pudo.
bool ejecutarAccion(Accion a);

const __FlashStringHelper *nombreAccion(Accion a);

void imprimirObservacion(unsigned int paso, const Distancias &d);

#endif
