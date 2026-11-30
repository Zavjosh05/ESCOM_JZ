// RobotSensores.cpp - basada en Sensores.cpp de la P2.
#include "RobotSensores.h"

static PinesSonar cfg;

void sensores_init(const PinesSonar &pines) {
  cfg = pines;
  for (uint8_t s = 0; s < SONAR_N; s++) {
    pinMode(cfg.trig[s], OUTPUT);
    pinMode(cfg.echo[s], INPUT);
    digitalWrite(cfg.trig[s], LOW);
  }
}

const PinesSonar &sensores_pines() { return cfg; }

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

float medirSonar(Sonar s, unsigned long timeout_us) {
  if (s >= SONAR_N) return SIN_LECTURA;
  return medirDistancia(cfg.trig[s], cfg.echo[s], timeout_us);
}

float medirSiLibre(uint8_t trig, uint8_t echo, unsigned long timeout_us) {
  if (digitalRead(echo) == HIGH) return SIN_LECTURA;
  return medirDistancia(trig, echo, timeout_us);
}

float medirSonarSiLibre(Sonar s, unsigned long timeout_us) {
  if (s >= SONAR_N) return SIN_LECTURA;
  return medirSiLibre(cfg.trig[s], cfg.echo[s], timeout_us);
}

Distancias leerTresSensores() {
  Distancias d;
  d.frente = medirSonar(SONAR_FRENTE);
  delay(PAUSA_ENTRE_SENSORES_MS);
  d.izquierda = medirSonar(SONAR_IZQUIERDA);
  delay(PAUSA_ENTRE_SENSORES_MS);
  d.derecha = medirSonar(SONAR_DERECHA);
  delay(PAUSA_ENTRE_SENSORES_MS);
  return d;
}

bool SonarPorTurnos::actualizar(MuestraSonar &m) {
  unsigned long ahora = millis();
  if (!primero_ && ahora - tUltimo_ < intervalo_) return false;
  primero_ = false;
  tUltimo_ = ahora;

  uint8_t s = (solo_ >= 0 && solo_ < SONAR_N) ? (uint8_t)solo_ : sig_;
  if (solo_ < 0) sig_ = (sig_ + 1) % SONAR_N;

  m.sensor = (Sonar)s;
  m.t_ms = ahora;
  m.eco_us = 0;
  m.z = 0;
  m.valida = false;

  uint8_t trig = cfg.trig[s], echo = cfg.echo[s];
  if (digitalRead(echo) == HIGH) return true;    // ECHO ocupado: muestra invalida

  // Timeout acotado al rango util (+10 %): 58 us por cm de ida y vuelta.
  unsigned long timeout = (unsigned long)(rmax_ * 1.1f * 58.3f) + 200;
  digitalWrite(trig, LOW);
  delayMicroseconds(2);
  digitalWrite(trig, HIGH);
  delayMicroseconds(10);
  digitalWrite(trig, LOW);
  m.eco_us = pulseIn(echo, HIGH, timeout);

  m.z = 0.0343f * m.eco_us / 2.0f;
  m.valida = m.eco_us > 0 && isfinite(m.z) && m.z >= rmin_ && m.z <= rmax_;
  return true;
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
