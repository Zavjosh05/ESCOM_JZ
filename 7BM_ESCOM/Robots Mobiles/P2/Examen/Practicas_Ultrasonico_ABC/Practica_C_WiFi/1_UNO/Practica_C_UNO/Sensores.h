// Sensores.h - tres HC-SR04 (frente, izquierda, derecha) a 90 grados
#ifndef SENSORES_H
#define SENSORES_H

#include <Arduino.h>

// Pines
#define TRIG_F 12
#define ECHO_F 13
#define TRIG_I 11
#define ECHO_I 9
#define TRIG_D 8
#define ECHO_D 7

#define DIST_MIN_CM 2.0
#define DIST_MAX_CM 400.0
#define ECO_TIMEOUT_US 25000UL  // ~4.3 m
#define PAUSA_ENTRE_SENSORES_MS 25  // evita ecos cruzados
#define ESPERA_ECO_MAX_MS 250   // algunos modulos dejan ECHO en alto sin eco

// Sin eco valido
#define SIN_LECTURA -1.0

typedef struct {
  float frente;
  float izquierda;
  float derecha;
} Distancias;

void sensores_init();

// cm o SIN_LECTURA. Espera a que ECHO este en bajo antes de disparar.
float medirDistancia(uint8_t trig, uint8_t echo, unsigned long timeout_us = ECO_TIMEOUT_US);

// No espera: si ECHO sigue en alto regresa SIN_LECTURA (nada cerca).
float medirSiLibre(uint8_t trig, uint8_t echo, unsigned long timeout_us = ECO_TIMEOUT_US);

inline bool lecturaValida(float d) { return d >= DIST_MIN_CM && d <= DIST_MAX_CM; }

// Uno tras otro, nunca al mismo tiempo
Distancias leerTresSensores();

// Mediana de 'rondas' lecturas de cada sensor (intercaladas F, I, D)
Distancias leerTresFiltradoBloque(uint8_t rondas = 5, Distancias *ultimaCruda = NULL);

// Mediana de los valores validos; SIN_LECTURA si son menos de la mitad
float medianaValidos(const float *v, uint8_t n);

// Mediana movil de las ultimas n lecturas (una ventana por sensor)
#define MEDIANA_MAX 7

class FiltroMediana {
 public:
  explicit FiltroMediana(uint8_t n = 5) : n_(n > MEDIANA_MAX ? MEDIANA_MAX : (n < 1 ? 1 : n)) { reiniciar(); }
  void reiniciar() {
    idx_ = 0;
    cant_ = 0;
  }
  float agregar(float nueva) {
    v_[idx_] = nueva;
    idx_ = (idx_ + 1) % n_;
    if (cant_ < n_) cant_++;
    return medianaValidos(v_, cant_);
  }
 private:
  float v_[MEDIANA_MAX];
  uint8_t n_, idx_, cant_;
};

#endif
