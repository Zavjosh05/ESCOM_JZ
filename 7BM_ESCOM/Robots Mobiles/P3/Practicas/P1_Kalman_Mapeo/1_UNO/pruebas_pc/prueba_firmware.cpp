// Prueba de la LOGICA de Robot_Mapeo en la PC (sin UNO): protocolo, primitivas,
// freno frontal, Kp lateral, confirmacion de saltos y orden H en lazo cerrado.
//
//   cd 1_UNO/pruebas_pc
//   g++ -std=c++11 -Wall -Imock -I../../../../../Librerias/RobotESCOM/src prueba_firmware.cpp
//       ../../../../../Librerias/RobotESCOM/src/RobotMotores.cpp
//       ../../../../../Librerias/RobotESCOM/src/RobotSensores.cpp -o prueba_firmware
//
// Fisica minima: el frente se acerca/aleja segun el PWM de las ruedas (45.3 cm/s a 120).
#include "Arduino.h"

unsigned long g_us = 0;
float g_distancia_cm[14];
int g_pwm[14], g_dig[14];
SerialMock Serial;

#include "../Robot_Mapeo/Robot_Mapeo.ino"

#include <vector>

static int fallas = 0, total = 0;
static size_t leido = 0;
static std::vector<std::string> lineas;

static void verificar(const char *que, bool ok) {
  total++;
  if (!ok) fallas++;
  printf("%s %s\n", ok ? "[ok]   " : "[FALLA]", que);
}

// cm/s hacia adelante segun PWM y direccion, con el tiempo muerto de arranque (TMU = 116 ms)
static unsigned long arranque_us = 0;
static bool parado = true;
static float velocidad_robot() {
  float izq = (g_dig[MOTOR_IZQ_DIR] == MOTOR_IZQ_ADELANTE ? 1 : -1) * g_pwm[MOTOR_IZQ_PWM];
  float der = (g_dig[MOTOR_DER_DIR] == MOTOR_DER_ADELANTE ? 1 : -1) * g_pwm[MOTOR_DER_PWM];
  if (g_pwm[MOTOR_IZQ_PWM] == 0 && g_pwm[MOTOR_DER_PWM] == 0) { parado = true; return 0; }
  if (parado) { parado = false; arranque_us = g_us; }
  if (g_us - arranque_us < 116000) return 0;
  return 45.3f * ((izq + der) / 2) / 120.0f;
}

static void tomar_lineas() {
  size_t p;
  while ((p = Serial.salida.find("\r\n", leido)) != std::string::npos) {
    lineas.push_back(Serial.salida.substr(leido, p - leido));
    leido = p + 2;
  }
}

static void correr_ms(unsigned long ms) {
  unsigned long fin = g_us + ms * 1000;
  while (g_us < fin) {
    unsigned long antes = g_us;
    loop();
    g_us += 200;
    float dt = (g_us - antes) / 1e6f;
    if (g_distancia_cm[ECHO_F] > 0) g_distancia_cm[ECHO_F] -= velocidad_robot() * dt;
  }
  tomar_lineas();
}

static void enviar(const char *o) {
  Serial.entrada += "%";
  Serial.entrada += o;
  Serial.entrada += "#";
}

// Espera la linea E de 'orden'; regresa resultado y dato. Cuenta las K de por medio.
static bool esperar_E(const char *orden, std::string &res, float &dato, int *nk = nullptr,
                      unsigned long max_ms = 15000, unsigned long *ms = nullptr) {
  size_t desde = lineas.size();
  unsigned long t0 = millis();
  for (unsigned long t = 0; t < max_ms; t += 5) {
    correr_ms(5);
    for (size_t i = desde; i < lineas.size(); i++) {
      const std::string &l = lineas[i];
      if (l.rfind("E,", 0) != 0) continue;
      // E,seq,t,orden,res,dato
      char o[16], r[16];
      unsigned long s, tt;
      float d;
      if (sscanf(l.c_str(), "E,%lu,%lu,%15[^,],%15[^,],%f", &s, &tt, o, r, &d) == 5 && !strcmp(o, orden)) {
        res = r;
        dato = d;
        if (nk) {
          *nk = 0;
          for (size_t j = desde; j < i; j++) *nk += lineas[j].rfind("K,", 0) == 0;
        }
        if (ms) *ms = millis() - t0;
        return true;
      }
    }
  }
  return false;
}

static bool hay(const char *prefijo, size_t desde) {
  for (size_t i = desde; i < lineas.size(); i++)
    if (lineas[i].find(prefijo) != std::string::npos) return true;
  return false;
}

int main() {
  g_distancia_cm[ECHO_F] = 150;
  g_distancia_cm[ECHO_I] = 25;
  g_distancia_cm[ECHO_D] = 0;   // sin eco a la derecha
  setup();
  tomar_lineas();
  verificar("arranque: E INICIO", hay(",-,INICIO,", 0));
  verificar("arranque: imprime parametros (#)", hay("# Q=", 0));

  std::string r;
  float d;
  int nk;
  unsigned long ms;

  enviar("V");
  verificar("V -> ok", esperar_E("V", r, d) && r == "ok");
  enviar("PKP2.5");
  verificar("PKP2.5 -> ok", esperar_E("PKP2.5", r, d) && r == "ok" && fabs(par.KP - 2.5) < 1e-6);
  enviar("PRF0");
  verificar("PRF0 (R = 0) -> error", esperar_E("PRF0", r, d) && r == "error");
  enviar("PXYZ3");
  verificar("parametro desconocido -> error", esperar_E("PXYZ3", r, d) && r == "error");
  enviar("X9");
  verificar("orden desconocida -> error", esperar_E("X9", r, d) && r == "error");

  enviar("O2");
  verificar("O2 -> 6 lineas K y ok", esperar_E("O2", r, d, &nk) && r == "ok" && nk == 6);

  // Avanzar un bloque con pared izquierda a 25 cm (DREF 20): debe cerrarse hacia ella
  enviar("A1");
  correr_ms(200);
  int izq = g_pwm[MOTOR_IZQ_PWM], der = g_pwm[MOTOR_DER_PWM];
  verificar("A1 con pared izq. lejana: rueda izq. mas lenta (se acerca)", izq < der);
  verificar("A1 termina ok en ~557 ms", esperar_E("A1", r, d, nullptr, 2000, &ms) && r == "ok");
  float frente_tras = g_distancia_cm[ECHO_F];
  verificar("el frente se acerco ~20 cm (fisica del mock)", frente_tras < 135 && frente_tras > 120);

  // Pared derecha a 15 cm (cerca): debe alejarse -> rueda derecha mas rapida
  g_distancia_cm[ECHO_I] = 0;
  g_distancia_cm[ECHO_D] = 15;
  enviar("Z");
  esperar_E("Z", r, d);
  enviar("O1");
  esperar_E("O1", r, d);
  enviar("A2");
  correr_ms(200);
  izq = g_pwm[MOTOR_IZQ_PWM];
  der = g_pwm[MOTOR_DER_PWM];
  verificar("A2 con pared der. cercana: rueda der. mas rapida (se aleja)", der > izq);
  esperar_E("A2", r, d);

  // Freno frontal: obstaculo a 8 cm (umbral 12)
  g_distancia_cm[ECHO_F] = 30;
  enviar("A0");
  correr_ms(100);
  g_distancia_cm[ECHO_F] = 8;
  size_t antes = lineas.size();
  verificar("A0 con obstaculo a 8 cm -> cancelado", esperar_E("A0", r, d) && r == "cancelado" && d < 1.0);
  verificar("  ... y avisa PELIGRO", hay(",-,PELIGRO,", antes));
  verificar("  ... y los motores quedan apagados", g_pwm[MOTOR_IZQ_PWM] == 0 && g_pwm[MOTOR_DER_PWM] == 0);

  // Ocupado: una orden de movimiento mientras otra corre
  g_distancia_cm[ECHO_F] = 150;
  enviar("A0");
  correr_ms(50);
  enviar("O1");
  verificar("orden durante otra -> ocupado", esperar_E("O1", r, d) && r == "ocupado");
  verificar("  ... y la primera termina ok", esperar_E("A0", r, d) && r == "ok");

  // S aborta
  enviar("A0");
  correr_ms(100);
  enviar("S");
  antes = lineas.size();
  verificar("S durante A0 -> A0 abortado", esperar_E("A0", r, d) && r == "abortado");
  verificar("  ... y S ok, motores apagados", hay(",S,ok,", antes) && g_pwm[MOTOR_IZQ_PWM] == 0);

  // Giros por tiempo
  enviar("GL");
  verificar("GL dura T90 (~468 ms)", esperar_E("GL", r, d, nullptr, 3000, &ms) && r == "ok" && ms >= 460 && ms <= 520);
  verificar("  ... y reinicia los filtros", !filtro[0].listo && !filtro[1].listo && !filtro[2].listo);
  enviar("T-10");
  verificar("T-10 dura ~52 ms y es a la derecha", esperar_E("T-10", r, d, nullptr, 2000, &ms) && r == "ok" && ms < 90 && d < 0);
  enviar("T200");
  verificar("T200 (fuera de rango) -> error", esperar_E("T200", r, d) && r == "error");

  // Movimiento corto
  float f0 = g_distancia_cm[ECHO_F];
  enviar("M10");
  verificar("M10 -> ok", esperar_E("M10", r, d) && r == "ok");
  verificar("  ... avanzo ~10 cm (+ tiempo muerto)", f0 - g_distancia_cm[ECHO_F] > 8 && f0 - g_distancia_cm[ECHO_F] < 20);

  // Acercarse en lazo cerrado
  g_distancia_cm[ECHO_F] = 55;
  enviar("H30");
  verificar("H30 desde 55 cm -> ok", esperar_E("H30", r, d) && r == "ok");
  verificar("  ... termina a 30 +- 2 cm", fabs(g_distancia_cm[ECHO_F] - 30) < 2.5 && fabs(d - 30) < 1.6);
  g_distancia_cm[ECHO_F] = 0;
  enviar("H30");
  verificar("H30 sin eco frontal -> sin_eco", esperar_E("H30", r, d) && r == "sin_eco");
  g_distancia_cm[ECHO_F] = 150;

  // Confirmacion de saltos: una lectura aislada a 60 no mueve el filtro lateral
  g_distancia_cm[ECHO_I] = 25;
  g_distancia_cm[ECHO_D] = 0;
  enviar("Z");
  esperar_E("Z", r, d);
  enviar("O3");
  esperar_E("O3", r, d);
  float x_antes = filtro[1].x_est;
  g_distancia_cm[ECHO_I] = 60;
  enviar("O1");                 // una sola lectura izquierda a 60
  esperar_E("O1", r, d);
  verificar("salto aislado: el filtro izq. no se mueve", fabs(filtro[1].x_est - x_antes) < 0.5);
  enviar("O3");                 // tres seguidas: superficie nueva
  esperar_E("O3", r, d);
  verificar("salto confirmado (3 lecturas): el filtro pasa a ~60", fabs(filtro[1].x_est - 60) < 2);

  correr_ms(1100);
  verificar("latido H cada segundo", hay("H,", lineas.size() > 30 ? lineas.size() - 30 : 0));

  printf("\n%d/%d pruebas correctas\n", total - fallas, total);
  return fallas ? 1 : 0;
}
