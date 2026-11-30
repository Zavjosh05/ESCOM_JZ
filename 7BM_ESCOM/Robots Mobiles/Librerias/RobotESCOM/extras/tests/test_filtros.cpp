// Pruebas en la PC de los filtros que no dependen de Arduino.
//
//   g++ -std=c++11 -Wall -Wextra -I../../src test_filtros.cpp -o test_filtros && ./test_filtros
//
// El caso principal es el ejemplo numerico del apunte (P3, pp. 12-13):
//   x0 = 20 cm, P0 = 4, Q = 1, R = 4;  z1 = 24 -> 22.22 (K 0.5556, P 2.22)
//                                      z2 = 18 -> 20.34 (K 0.4462, P 1.78)
// Con fracciones exactas: K2 = 29/65, x2 = 20.338, P2 = 1044/585.
#include <cmath>
#include <cstdio>

#include "RobotFiltroMedia.h"
#include "RobotKalmanEscalar.h"

static int fallas = 0, pruebas = 0;

static void cerca(const char *que, double obtenido, double esperado, double tol) {
  pruebas++;
  bool ok = std::fabs(obtenido - esperado) <= tol;
  if (!ok) fallas++;
  std::printf("%s %-42s obtenido %9.4f  esperado %9.4f\n", ok ? "[ok]  " : "[FALLA]", que, obtenido, esperado);
}

static void verdad(const char *que, bool cond) {
  pruebas++;
  if (!cond) fallas++;
  std::printf("%s %s\n", cond ? "[ok]  " : "[FALLA]", que);
}

int main() {
  // --- Ejemplo numerico del apunte ---
  KalmanEscalar k(1.0f, 4.0f);
  k.iniciarCon(20.0f, 4.0f);
  verdad("paso(24) incorpora la medicion", k.paso(24.0f, true));
  cerca("iteracion 1: K", k.K, 5.0 / 9.0, 1e-4);
  cerca("iteracion 1: x", k.x_est, 22.2222, 1e-3);
  cerca("iteracion 1: P", k.P_est, 2.2222, 1e-3);
  cerca("iteracion 1: innovacion", k.innov, 4.0, 1e-5);
  k.paso(18.0f, true);
  cerca("iteracion 2: K = 29/65", k.K, 29.0 / 65.0, 1e-5);
  cerca("iteracion 2: x (apunte: 20.34)", k.x_est, 20.33846, 1e-3);
  cerca("iteracion 2: P (apunte: 1.78)", k.P_est, 1044.0 / 585.0, 1e-4);

  // --- Inicializacion con la primera lectura valida (P = R) ---
  KalmanEscalar a(1.0f, 9.0f);
  verdad("sin lectura valida no inicializa", !a.paso(0.0f, false) && !a.inicializado());
  verdad("primera valida inicializa", a.paso(31.0f, true) && a.inicializado());
  cerca("x0 = primera lectura", a.x_est, 31.0, 1e-6);
  cerca("P0 = R", a.P_est, 9.0, 1e-6);

  // --- Sin eco: conserva x, P crece en Q, K = 0, regresa false ---
  float x_antes = a.x_est, P_antes = a.P_est;
  verdad("eco invalido regresa false", !a.paso(123.0f, false));
  cerca("x no cambia sin eco", a.x_est, x_antes, 1e-6);
  cerca("P crece Q sin eco", a.P_est, P_antes + 1.0, 1e-6);
  cerca("K = 0 sin eco", a.K, 0.0, 1e-9);

  // --- Configuracion invalida se rechaza ---
  KalmanEscalar c(1.0f, 4.0f);
  verdad("R = 0 rechazado", !c.configurar(1.0f, 0.0f) && c.R == 4.0f);
  verdad("Q < 0 rechazado", !c.configurar(-1.0f, 4.0f) && c.Q == 1.0f);
  verdad("Q = 0 aceptado", c.configurar(0.0f, 4.0f));

  // --- reiniciar(): la siguiente valida vuelve a inicializar ---
  c.paso(50.0f, true);
  c.paso(52.0f, true);
  c.reiniciar();
  c.paso(80.0f, true);
  cerca("tras reiniciar x = nueva lectura", c.x_est, 80.0, 1e-6);

  // --- Kalman en pixeles (apunte p. 30): P=25, Q=9, R=16, centro 160 -> z=170 ---
  KalmanEscalar px(9.0f, 16.0f);
  px.iniciarCon(160.0f, 25.0f);
  px.paso(170.0f, true);
  cerca("pixeles: K = 34/50", px.K, 0.68, 1e-5);
  cerca("pixeles: centro 166.8", px.x_est, 166.8, 1e-4);

  // --- Media movil ---
  FiltroMedia m(3);
  verdad("media vacia no esta lista", !m.lista());
  m.agregar(10, true);
  cerca("media de 1", m.valor(), 10.0, 1e-6);
  m.agregar(20, true);
  m.agregar(999, false);  // invalida: no entra
  cerca("media de 2 (ignora invalida)", m.valor(), 15.0, 1e-6);
  m.agregar(30, true);
  m.agregar(40, true);    // sale el 10
  cerca("media movil de 3", m.valor(), 30.0, 1e-6);
  verdad("ventana llena = 3", m.cantidad() == 3);
  FiltroMedia g(50);
  verdad("ventana limitada a MEDIA_MAX", g.tamano() == MEDIA_MAX);

  std::printf("\n%d/%d pruebas correctas\n", pruebas - fallas, pruebas);
  return fallas ? 1 : 0;
}
