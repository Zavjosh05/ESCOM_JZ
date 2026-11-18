// Sensores.cpp
#include "Sensores.h"

void sensores_init() {
  pinMode(TRIG_F, OUTPUT);
  pinMode(ECHO_F, INPUT);
  pinMode(TRIG_I, OUTPUT);
  pinMode(ECHO_I, INPUT);
  pinMode(TRIG_D, OUTPUT);
  pinMode(ECHO_D, INPUT);
  digitalWrite(TRIG_F, LOW);
  digitalWrite(TRIG_I, LOW);
  digitalWrite(TRIG_D, LOW);
}

float medirDistancia(uint8_t trig, uint8_t echo, unsigned long timeout_us) {
  // Espera a que termine el pulso anterior
  unsigned long t0 = millis();
  while (digitalRead(echo) == HIGH && millis() - t0 < ESPERA_ECO_MAX_MS) { }

  digitalWrite(trig, LOW);
  delayMicroseconds(2);
  digitalWrite(trig, HIGH);
  delayMicroseconds(10);
  digitalWrite(trig, LOW);

  unsigned long tiempo = pulseIn(echo, HIGH, timeout_us);
  if (tiempo == 0) return SIN_LECTURA;

  float d = (tiempo * 0.0343) / 2.0;
  if (d < DIST_MIN_CM) return SIN_LECTURA;
  return d;
}

float medirSiLibre(uint8_t trig, uint8_t echo, unsigned long timeout_us) {
  if (digitalRead(echo) == HIGH) return SIN_LECTURA;
  return medirDistancia(trig, echo, timeout_us);
}

Distancias leerTresSensores() {
  Distancias d;
  d.frente = medirDistancia(TRIG_F, ECHO_F);
  delay(PAUSA_ENTRE_SENSORES_MS);
  d.izquierda = medirDistancia(TRIG_I, ECHO_I);
  delay(PAUSA_ENTRE_SENSORES_MS);
  d.derecha = medirDistancia(TRIG_D, ECHO_D);
  delay(PAUSA_ENTRE_SENSORES_MS);
  return d;
}

float medianaValidos(const float *v, uint8_t n) {
  float w[MEDIANA_MAX > 9 ? MEDIANA_MAX : 9];
  uint8_t m = 0;
  for (uint8_t i = 0; i < n && m < sizeof(w) / sizeof(w[0]); i++) {
    if (lecturaValida(v[i])) w[m++] = v[i];
  }
  if (m == 0 || 2 * m < n) return SIN_LECTURA;

  for (uint8_t i = 0; i + 1 < m; i++) {
    for (uint8_t j = 0; j + 1 < m - i; j++) {
      if (w[j] > w[j + 1]) {
        float aux = w[j];
        w[j] = w[j + 1];
        w[j + 1] = aux;
      }
    }
  }
  if (m % 2) return w[m / 2];
  return (w[m / 2 - 1] + w[m / 2]) / 2.0;
}

Distancias leerTresFiltradoBloque(uint8_t rondas, Distancias *ultimaCruda) {
  if (rondas > 9) rondas = 9;
  if (rondas < 1) rondas = 1;
  float f[9], iz[9], de[9];
  Distancias cruda = {SIN_LECTURA, SIN_LECTURA, SIN_LECTURA};
  for (uint8_t k = 0; k < rondas; k++) {
    cruda = leerTresSensores();
    f[k] = cruda.frente;
    iz[k] = cruda.izquierda;
    de[k] = cruda.derecha;
  }
  if (ultimaCruda) *ultimaCruda = cruda;
  Distancias r;
  r.frente = medianaValidos(f, rondas);
  r.izquierda = medianaValidos(iz, rondas);
  r.derecha = medianaValidos(de, rondas);
  return r;
}
