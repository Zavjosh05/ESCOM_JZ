// Robot_Mapeo - firmware del UNO para la practica 1 del parcial 3 (Kalman + YOLO + mapeo).
//
// El UNO es el EJECUTOR y la SEGURIDAD; la PC decide (mision.py). Protocolo
// completo en ../../PROTOCOLO.md. Resumen:
//   A<p>  avanzar un bloque con Kp lateral (p: 0 sin pared, 1 izq, 2 der, 3 auto)
//   GL GR GU  giro de 90/180   T<grados> giro corto   M<cm> avance corto
//   H<cm> acercarse con el frontal   O<n> observar n rondas   Z  S  V  P<nombre><valor>
// Respuestas: K (muestra + Kalman), E (fin de orden / eventos), H (latido), # (texto).
//
// Todas las primitivas terminan solas. Durante cualquier movimiento hacia
// adelante, una lectura frontal CRUDA valida menor que FRENO frena con
// contragolpe y cancela la primitiva (apunte pp. 17 y 42).
//
// Ordenes desde el ESP32 como %orden# o desde el Monitor Serie como orden + Enter.
// Libreria: RobotESCOM >= 1.1 (Librerias/RobotESCOM). Subir con el ESP32 desconectado.
#include <RobotESCOM.h>
#include "Parametros.h"

// ---------------------------------------------------------------- estado
Params par = PARAMS_INICIALES;

KalmanEscalar filtro[SONAR_N];
SonarPorTurnos turnos(PAUSA_ENTRE_SENSORES_MS, 3.0, 200.0);
unsigned long tUltimaValida[SONAR_N] = {0, 0, 0};
uint8_t saltos[SONAR_N] = {0, 0, 0};
bool monitor = false;                 // PMON1: imprimir K aunque no haya primitiva

enum Tipo : uint8_t { LIBRE = 0, AVANZAR, GIRAR, MOVER, ACERCAR, OBSERVAR };
const char *const NOMBRE_TIPO[] = {"LIBRE", "AVANZAR", "GIRAR", "MOVER", "ACERCAR", "OBSERVAR"};

struct Accion {
  Tipo tipo;
  char orden[14];
  unsigned long t0, dur;
  int8_t signo;            // +1 adelante / izquierda, -1 atras / derecha
  uint8_t pared;           // AVANZAR: 0 sin, 1 izq, 2 der, 3 auto
  float objetivo;          // ACERCAR: cm; MOVER: cm
  uint8_t iter, fase;      // ACERCAR: fase 0 medir, 1 moverse
  float med[5];
  uint8_t nmed, nint;      // lecturas validas / intentos de lectura
  unsigned long tLibreDesde;
  uint16_t muestras, meta; // OBSERVAR
} act;

unsigned long seqLinea = 0;
const char LETRA[SONAR_N] = {'F', 'I', 'D'};

// ---------------------------------------------------------------- salida
void evento(const char *orden, const char *resultado, float dato, uint8_t dec = 2) {
  Serial.print(F("E,"));
  Serial.print(++seqLinea); Serial.print(',');
  Serial.print(millis()); Serial.print(',');
  Serial.print(orden); Serial.print(',');
  Serial.print(resultado); Serial.print(',');
  Serial.println(dato, dec);
}

void lineaK(const MuestraSonar &m) {
  uint8_t s = m.sensor;
  const KalmanEscalar &k = filtro[s];
  Serial.print(F("K,"));
  Serial.print(++seqLinea); Serial.print(',');
  Serial.print(m.t_ms); Serial.print(',');
  Serial.print(LETRA[s]); Serial.print(',');
  Serial.print(m.z, 1); Serial.print(',');
  Serial.print(m.valida ? 1 : 0); Serial.print(',');
  Serial.print(k.listo ? k.x_est : 0.0, 2); Serial.print(',');
  Serial.print(k.listo ? k.P_est : 0.0, 3); Serial.print(',');
  Serial.print(k.K, 4); Serial.print(',');
  Serial.print(motores_velIzq()); Serial.print(',');
  Serial.println(motores_velDer());
}

void imprimirParametros() {
  Serial.print(F("# Robot_Mapeo RobotESCOM v")); Serial.println(robot_version());
  Serial.print(F("# Q=")); Serial.print(par.Q, 3);
  Serial.print(F(" RF=")); Serial.print(par.R[0], 3);
  Serial.print(F(" RI=")); Serial.print(par.R[1], 3);
  Serial.print(F(" RD=")); Serial.println(par.R[2], 3);
  Serial.print(F("# KP=")); Serial.print(par.KP, 2);
  Serial.print(F(" LIM=")); Serial.print(par.LIM, 0);
  Serial.print(F(" DREF=")); Serial.print(par.DREF, 1);
  Serial.print(F(" PARED=")); Serial.println(par.PARED, 1);
  Serial.print(F("# BASE=")); Serial.print(par.BASE, 0);
  Serial.print(F(" GIRO=")); Serial.print(par.GIRO, 0);
  Serial.print(F(" ADER=")); Serial.print(par.ADER, 0);
  Serial.print(F(" CMS=")); Serial.print(par.CMS, 2);
  Serial.print(F(" TMU=")); Serial.print(par.TMU, 0);
  Serial.print(F(" T90=")); Serial.println(par.T90, 0);
  Serial.print(F("# FRENO=")); Serial.print(par.FRENO, 1);
  Serial.print(F(" FMS=")); Serial.print(par.FMS, 0);
  Serial.print(F(" CELDA=")); Serial.println(CELDA_CM, 1);
}

// ---------------------------------------------------------------- filtros
void configurarFiltros() {
  for (uint8_t s = 0; s < SONAR_N; s++) filtro[s].configurar(par.Q, par.R[s]);
}

void reiniciarFiltros() {
  for (uint8_t s = 0; s < SONAR_N; s++) {
    filtro[s].reiniciar();
    saltos[s] = 0;
  }
}

// Kalman escalar + confirmacion de saltos: un salto aislado (> SALTO_CM) puede
// ser un eco falso; si se repite SALTOS_CONFIRMAR veces es una superficie nueva
// (esquina, puerta, objeto) y el filtro se reinicia con la lectura nueva (apunte p. 17).
void filtrar(const MuestraSonar &m) {
  uint8_t s = m.sensor;
  KalmanEscalar &k = filtro[s];
  bool valida = m.valida;
  if (valida && k.listo && fabs(m.z - k.x_est) > SALTO_CM) {
    if (++saltos[s] >= SALTOS_CONFIRMAR) {
      k.reiniciar();
      saltos[s] = 0;
    } else {
      valida = false;                 // solo prediccion mientras se confirma
    }
  } else if (valida) {
    saltos[s] = 0;
  }
  k.paso(m.z, valida);
  if (valida) tUltimaValida[s] = m.t_ms;
}

bool paredValida(uint8_t s) {
  const KalmanEscalar &k = filtro[s];
  return k.listo && millis() - tUltimaValida[s] < PARED_RECIENTE_MS && k.x_est < par.PARED;
}

// ---------------------------------------------------------------- movimiento
unsigned long msPorCm(float cm) { return (unsigned long)(par.TMU + fabs(cm) / par.CMS * 1000.0); }

void ruedas(int izq, int der) {
  // ADER: PWM extra a la rueda derecha (en el sentido en que gire)
  if (der > 0) der += (int)par.ADER;
  else if (der < 0) der -= (int)par.ADER;
  motores_diferencial(izq, der);
}

bool avanzaHaciaAdelante() {
  return act.tipo == AVANZAR || (act.tipo == MOVER && act.signo > 0) ||
         (act.tipo == ACERCAR && act.fase == 1 && act.signo > 0);
}

void terminar(const char *resultado, float dato, uint8_t dec = 2) {
  motores_detener();
  turnos.soloSensor(-1);
  evento(act.orden, resultado, dato, dec);
  act.tipo = LIBRE;
}

// ---------------------------------------------------------------- inicio de primitivas
void iniciar(Tipo t, const char *orden) {
  memset(&act, 0, sizeof(act));
  act.tipo = t;
  strncpy(act.orden, orden, sizeof(act.orden) - 1);
  act.t0 = millis();
  act.signo = 1;
}

void empezarGiro(float grados) {
  act.signo = grados >= 0 ? 1 : -1;
  act.dur = (unsigned long)(fabs(grados) / 90.0 * par.T90);
  int g = (int)par.GIRO;
  if (act.signo > 0) ruedas(-g, g);   // izquierda (antihorario)
  else ruedas(g, -g);
}

void empezarMovimiento(float cm) {
  act.signo = cm >= 0 ? 1 : -1;
  act.dur = msPorCm(cm);
  act.t0 = millis();
  int b = (int)par.BASE * act.signo;
  ruedas(b, b);
}

void procesarOrden(char *o) {
  while (*o == ' ' || *o == '%') o++;
  for (char *p = o; *p; p++) *p = toupper(*p);
  if (!*o) return;
  char c = o[0];

  if (c == 'S') {
    if (act.tipo != LIBRE) terminar("abortado", 0);
    motores_detener();
    evento("S", "ok", 0, 0);
    return;
  }
  if (c == 'V') { imprimirParametros(); evento("V", "ok", 0, 0); return; }
  if (c == 'Z') { reiniciarFiltros(); evento("Z", "ok", 0, 0); return; }
  if (c == 'P') {
    char *p = o + 1;
    char nombre[8];
    uint8_t n = 0;
    while (*p && isalpha(*p) && n < sizeof(nombre) - 1) nombre[n++] = *p++;
    nombre[n] = 0;
    float v = atof(p);
    bool ok = *p != 0;
    if (!ok) {}
    else if (!strcmp(nombre, "Q")) { ok = v >= 0; if (ok) par.Q = v; }
    else if (!strcmp(nombre, "RF")) { ok = v > 0; if (ok) par.R[0] = v; }
    else if (!strcmp(nombre, "RI")) { ok = v > 0; if (ok) par.R[1] = v; }
    else if (!strcmp(nombre, "RD")) { ok = v > 0; if (ok) par.R[2] = v; }
    else if (!strcmp(nombre, "KP")) par.KP = v;
    else if (!strcmp(nombre, "LIM")) par.LIM = constrain(v, 0, 120);
    else if (!strcmp(nombre, "DREF")) par.DREF = v;
    else if (!strcmp(nombre, "PARED")) par.PARED = v;
    else if (!strcmp(nombre, "BASE")) { ok = v >= 60 && v <= 255; if (ok) par.BASE = v; }
    else if (!strcmp(nombre, "GIRO")) { ok = v >= 60 && v <= 255; if (ok) par.GIRO = v; }
    else if (!strcmp(nombre, "ADER")) par.ADER = constrain(v, -60, 60);
    else if (!strcmp(nombre, "CMS")) { ok = v > 1; if (ok) par.CMS = v; }
    else if (!strcmp(nombre, "TMU")) { ok = v >= 0; if (ok) par.TMU = v; }
    else if (!strcmp(nombre, "T90")) { ok = v > 50; if (ok) par.T90 = v; }
    else if (!strcmp(nombre, "FRENO")) { ok = v >= 3; if (ok) par.FRENO = v; }
    else if (!strcmp(nombre, "FMS")) par.FMS = constrain(v, 0, 400);
    else if (!strcmp(nombre, "MON")) monitor = v != 0;
    else ok = false;
    configurarFiltros();
    evento(o, ok ? "ok" : "error", v);
    return;
  }

  if (act.tipo != LIBRE) { evento(o, "ocupado", 0, 0); return; }

  if (c == 'A') {
    iniciar(AVANZAR, o);
    act.pared = constrain(atoi(o + 1), 0, 3);
    act.dur = msPorCm(CELDA_CM);
    ruedas((int)par.BASE, (int)par.BASE);
  } else if (c == 'G' && (o[1] == 'L' || o[1] == 'R' || o[1] == 'U')) {
    iniciar(GIRAR, o);
    empezarGiro(o[1] == 'L' ? 90 : o[1] == 'R' ? -90 : 180);
  } else if (c == 'T') {
    float g = atof(o + 1);
    if (fabs(g) > 120) { evento(o, "error", g); return; }
    iniciar(GIRAR, o);
    empezarGiro(g);
  } else if (c == 'M') {
    float cm = atof(o + 1);
    if (fabs(cm) > 60) { evento(o, "error", cm); return; }
    iniciar(MOVER, o);
    act.objetivo = cm;
    empezarMovimiento(cm);
  } else if (c == 'H') {
    float cm = atof(o + 1);
    if (cm < 5 || cm > 150) { evento(o, "error", cm); return; }
    iniciar(ACERCAR, o);
    act.objetivo = cm;
    act.fase = 0;
    act.tLibreDesde = millis() + 60;
    turnos.soloSensor(SONAR_FRENTE);
  } else if (c == 'O') {
    iniciar(OBSERVAR, o);
    act.meta = 3 * constrain(atoi(o + 1), 1, 20);
  } else {
    evento(o, "error", 0, 0);
  }
}

// ---------------------------------------------------------------- avance de primitivas
void actualizarAccion() {
  unsigned long ahora = millis();
  switch (act.tipo) {
    case LIBRE:
      return;

    case AVANZAR: {
      if (ahora - act.t0 >= act.dur) {
        motores_frenar((unsigned int)par.FMS);
        terminar("ok", 1.0);
        return;
      }
      // Kp lateral (apunte p. 18): solo con datos recientes y una pared identificada
      int8_t lado = -1;
      bool izq = paredValida(SONAR_IZQUIERDA), der = paredValida(SONAR_DERECHA);
      if (act.pared == 1 && izq) lado = SONAR_IZQUIERDA;
      else if (act.pared == 2 && der) lado = SONAR_DERECHA;
      else if (act.pared == 3) {
        if (izq && der) lado = filtro[1].x_est <= filtro[2].x_est ? SONAR_IZQUIERDA : SONAR_DERECHA;
        else if (izq) lado = SONAR_IZQUIERDA;
        else if (der) lado = SONAR_DERECHA;
      }
      int b = (int)par.BASE, l = b, r = b;
      if (lado >= 0) {
        float e = filtro[lado].x_est - par.DREF;
        float u = constrain(par.KP * e, -par.LIM, par.LIM);
        if (lado == SONAR_DERECHA) { l = b + (int)u; r = b - (int)u; }   // lejos -> girar a la derecha
        else { l = b - (int)u; r = b + (int)u; }                         // pared izquierda: signo invertido
      }
      ruedas(constrain(l, 0, 255), constrain(r, 0, 255));
      return;
    }

    case GIRAR:
      if (ahora - act.t0 >= act.dur) {
        motores_detener();
        reiniciarFiltros();             // cambio la superficie que ve cada sensor
        terminar("ok", act.signo * (float)act.dur, 0);
      }
      return;

    case MOVER:
      if (ahora - act.t0 >= act.dur) {
        if (act.signo > 0) motores_frenar((unsigned int)(par.FMS / 2));
        terminar("ok", act.objetivo, 1);
      }
      return;

    case ACERCAR:
      if (act.fase == 1 && ahora - act.t0 >= act.dur) {
        motores_detener();
        act.fase = 0;
        act.nmed = act.nint = 0;
        act.iter++;
        act.tLibreDesde = ahora + 80;     // dejar que se asiente antes de medir
      }
      return;

    case OBSERVAR:
      if (act.muestras >= act.meta) terminar("ok", act.meta / 3, 0);
      return;
  }
}

// Una muestra nueva de un sensor: filtro, seguridad, primitivas que miden y registro
void procesarMuestra(const MuestraSonar &m) {
  filtrar(m);
  if (act.tipo != LIBRE || monitor) lineaK(m);

  // SEGURIDAD: frontal crudo valido de peligro mientras se avanza
  if (m.sensor == SONAR_FRENTE && m.valida && m.z < par.FRENO && avanzaHaciaAdelante()) {
    motores_frenar((unsigned int)par.FMS);
    evento("-", "PELIGRO", m.z, 1);
    if (act.tipo == AVANZAR) {
      float frac = constrain((float)(millis() - act.t0) / act.dur, 0, 1);
      terminar("cancelado", frac, 2);
    } else if (act.tipo == MOVER) {
      float cm = constrain((float)(millis() - act.t0 - par.TMU) / 1000.0 * par.CMS, 0, fabs(act.objetivo));
      terminar("cancelado", cm, 1);
    } else {
      terminar("cancelado", m.z, 1);
    }
    return;
  }

  if (act.tipo == OBSERVAR) {
    act.muestras++;
  } else if (act.tipo == ACERCAR && act.fase == 0 && m.sensor == SONAR_FRENTE && m.t_ms >= act.tLibreDesde) {
    act.nint++;
    if (m.valida && act.nmed < 5) act.med[act.nmed++] = m.z;
    if (act.nmed >= 3) {
      // mediana de 3
      float a = act.med[0], b = act.med[1], c = act.med[2];
      float z = max(min(a, b), min(max(a, b), c));
      float error = z - act.objetivo;
      if (fabs(error) <= TOL_ACERCAR) { terminar("ok", z, 1); return; }
      if (act.iter >= MAX_ITER_ACERCAR) { terminar("tope", z, 1); return; }
      act.fase = 1;
      empezarMovimiento(constrain(error, -30, 30));
    } else if (act.nint >= 8) {
      terminar("sin_eco", 0, 0);
    }
  }
}

// ---------------------------------------------------------------- serie
void leerSerie() {
  static char buf[24];
  static uint8_t n = 0;
  while (Serial.available()) {
    char c = Serial.read();
    if (c == '%') { n = 0; continue; }
    if (c == '#' || c == '\n' || c == '\r') {
      if (n) {
        buf[n] = 0;
        procesarOrden(buf);
        n = 0;
      }
      continue;
    }
    if (n < sizeof(buf) - 1) buf[n++] = c;
  }
}

void latido() {
  static unsigned long t = 0;
  if (millis() - t < 1000) return;
  t = millis();
  Serial.print(F("H,"));
  Serial.print(t); Serial.print(',');
  Serial.println(NOMBRE_TIPO[act.tipo]);
}

// ---------------------------------------------------------------- setup / loop
void setup() {
  Serial.begin(115200);
  motores_init();
  sensores_init();
  configurarFiltros();
  act.tipo = LIBRE;
  evento("-", "INICIO", 1.1, 1);
  imprimirParametros();
}

void loop() {
  leerSerie();
  MuestraSonar m;
  if (turnos.actualizar(m)) procesarMuestra(m);
  actualizarAccion();
  latido();
}
