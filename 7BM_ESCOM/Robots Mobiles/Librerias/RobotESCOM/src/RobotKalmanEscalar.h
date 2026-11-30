// RobotKalmanEscalar.h - filtro de Kalman escalar de PERSISTENCIA (A = 1, H = 1).
//
// Es el filtro que pide el apunte "Filtro de Kalman y percepcion visual en
// robotica movil" (P3, p. 15), sin cambios en la formula:
//
//   Prediccion:  x_pred = x_est            P_pred = P_est + Q
//   Correccion:  K = P_pred / (P_pred + R)
//                x_est = x_pred + K * (z - x_pred)
//                P_est = (1 - K) * P_pred
//
// - La primera lectura valida inicializa x_est = z y P_est = R (no se usa un 0 ficticio).
// - Sin eco valido: solo se predice (P crece), K = 0 y paso() regresa false.
// - reiniciar() al girar o cambiar de superficie.
// - Una instancia POR SENSOR (o por pista en imagen): nunca mezclar canales.
//
// No depende de Arduino.h, asi que tambien se prueba en la PC
// (extras/tests/test_filtros.cpp). Unidades: cm y cm^2 (o px y px^2 en imagen).
#ifndef ROBOT_KALMAN_ESCALAR_H
#define ROBOT_KALMAN_ESCALAR_H

#include <math.h>

struct KalmanEscalar {
  float x_est = 0, P_est = 4, Q = 1, R = 4;
  float K = 0;           // ganancia del ultimo paso (0 si no hubo correccion)
  float innov = 0;       // innovacion z - x_pred del ultimo paso
  bool listo = false;

  KalmanEscalar() {}
  KalmanEscalar(float q, float r) { configurar(q, r); }

  // R > 0 y Q >= 0; si no, se dejan los valores anteriores y regresa false.
  bool configurar(float q, float r) {
    if (!(r > 0) || !(q >= 0) || !isfinite(q) || !isfinite(r)) return false;
    Q = q;
    R = r;
    return true;
  }

  void reiniciar() {
    listo = false;
    K = 0;
    innov = 0;
  }

  // Para reproducir ejemplos con estado inicial conocido (p. ej. el del apunte).
  void iniciarCon(float x0, float P0) {
    x_est = x0;
    P_est = P0;
    K = 0;
    innov = 0;
    listo = true;
  }

  // Se llama UNA vez por periodo del sensor, aunque el eco sea invalido.
  // Regresa true si incorporo una medicion nueva.
  bool paso(float z, bool valida) {
    if (!listo) {
      if (!valida) return false;
      x_est = z;
      P_est = R;
      K = 0;
      innov = 0;
      listo = true;
      return true;
    }
    // 1. Prediccion (persistencia)
    float x_pred = x_est;
    float P_pred = P_est + Q;
    // Sin eco: solo conservar la prediccion
    if (!valida) {
      x_est = x_pred;
      P_est = P_pred;
      K = 0;
      innov = 0;
      return false;
    }
    // 2. Correccion
    K = P_pred / (P_pred + R);
    innov = z - x_pred;
    x_est = x_pred + K * innov;
    P_est = (1.0f - K) * P_pred;
    return true;
  }

  bool inicializado() const { return listo; }
};

#endif
