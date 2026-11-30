// RobotKalman1D.h - filtro de Kalman 1D para un ultrasonico.
//
// Estado [d, v]: distancia (cm) y su velocidad (cm/s), modelo de velocidad
// casi constante. Mide solo d. Explicado en
// P3/Practicas/P1_Kalman_Mapeo/Investigacion_Kalman.pdf (seccion 1.9).
//
//   Kalman1D kf(1.5, 10.0);              // sigma del sensor [cm], sigma de aceleracion [cm/s^2]
//   float d = kf.actualizar(medirSonar(SONAR_FRENTE), dt_s);
//
// - Lectura SIN_LECTURA: solo predice (sigue dando estimacion, crece P).
// - Eco espurio (innovacion fuera de 3 sigma aprox.): se descarta.
// - Despues de un giro la distancia lateral cambia de golpe: llamar reiniciar().
#ifndef ROBOT_KALMAN1D_H
#define ROBOT_KALMAN1D_H

#include "RobotSensores.h"

#define KALMAN_COMPUERTA_CHI2 6.63f   // chi^2 con 1 grado de libertad al 99 %

class Kalman1D {
 public:
  Kalman1D(float sigmaSensor = 1.5f, float sigmaAcel = 10.0f)
      : R(sigmaSensor * sigmaSensor), qa(sigmaAcel * sigmaAcel) { reiniciar(); }

  void reiniciar() {
    listo = false;
    d = 0;
    v = 0;
    P00 = 25;
    P01 = 0;
    P11 = 100;
    rechazadas = 0;
  }

  // z en cm (o SIN_LECTURA), dt en segundos. Regresa la distancia estimada
  // (SIN_LECTURA solo si todavia no ha llegado ninguna lectura valida).
  float actualizar(float z, float dt) {
    bool valida = lecturaValida(z);
    if (!listo) {
      if (!valida) return SIN_LECTURA;
      d = z;
      listo = true;
      return d;
    }
    // --- Prediccion ---
    float dt2 = dt * dt, dt3 = dt2 * dt, dt4 = dt3 * dt;
    d += v * dt;
    P00 += 2 * dt * P01 + dt2 * P11 + qa * dt4 / 4;
    P01 += dt * P11 + qa * dt3 / 2;
    P11 += qa * dt2;
    if (!valida) return d;                         // sin eco: solo predice
    // --- Correccion ---
    float y = z - d;
    float S = P00 + R;
    if (y * y > KALMAN_COMPUERTA_CHI2 * S) {       // eco espurio
      rechazadas++;
      return d;
    }
    float K0 = P00 / S, K1 = P01 / S;
    d += K0 * y;
    v += K1 * y;
    P11 -= K1 * P01;                               // (I - K H) P, en este orden
    P01 -= K0 * P01;
    P00 -= K0 * P00;
    return d;
  }

  bool inicializado() const { return listo; }
  float distancia() const { return listo ? d : SIN_LECTURA; }
  float velocidad() const { return v; }
  float sigma() const { return sqrt(P00); }       // incertidumbre de d [cm]
  unsigned int ecosRechazados() const { return rechazadas; }

 private:
  float R, qa;
  float d, v, P00, P01, P11;
  bool listo;
  unsigned int rechazadas;
};

#endif
