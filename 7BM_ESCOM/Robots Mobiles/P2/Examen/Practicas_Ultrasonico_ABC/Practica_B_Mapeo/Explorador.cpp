// Explorador.cpp
#include "Explorador.h"

Distancias ultimaObs = {SIN_LECTURA, SIN_LECTURA, SIN_LECTURA};
Distancias ultimaCruda = {SIN_LECTURA, SIN_LECTURA, SIN_LECTURA};

static float redondear01(float v) {
  if (v < 0) return v;
  return floor(v * 10.0 + 0.5) / 10.0;
}

Distancias observar() {
  Distancias d = leerTresFiltradoBloque(RONDAS_FILTRO, &ultimaCruda);
#if MAPA_CRUDO
  // El mapa usa la ultima lectura sin filtrar; las decisiones, la mediana
  registrarObservacion(ultimaCruda);
  ultimaObs = d;
  return d;
#else
  return registrarObservacion(d);
#endif
}

Distancias registrarObservacion(Distancias d) {
  // 0.1 cm, igual que la telemetria de la practica C
  d.frente = redondear01(d.frente);
  d.izquierda = redondear01(d.izquierda);
  d.derecha = redondear01(d.derecha);

  marcarRayo(d.frente, dirFrente(robot.dir), ROBOT_LARGO_CM / 2);
  marcarRayo(d.izquierda, dirIzquierda(robot.dir), ROBOT_ANCHO_CM / 2);
  marcarRayo(d.derecha, dirDerecha(robot.dir), ROBOT_ANCHO_CM / 2);

  registrarVisita();

  ultimaObs = d;
  return d;
}

static int desconocidosAlrededor(int x, int y) {
  int n = 0;
  for (int k = 0; k < 4; k++) {
    int nx = x + dx[k], ny = y + dy[k];
    if (dentroMapa(nx, ny) && simboloCelda(evidencia[ny][nx]) == '?') n++;
  }
  return n;
}

static bool sensorVeLibre(float dist, float minimo) {
  if (lecturaValida(dist)) return dist >= minimo;
  return SIN_ECO_ES_LIBRE;
}

// Giros seguidos en la misma celda
static int8_t giroCeldaX = -1, giroCeldaY = -1;
static uint8_t girosSeguidos = 0;

// Direcciones que el frontal vio bloqueadas desde esta celda
static int8_t vetoX = -1, vetoY = -1;
static uint8_t vetoMask = 0;

static void revisarCeldaVeto() {
  if (robot.x != vetoX || robot.y != vetoY) {
    vetoX = robot.x;
    vetoY = robot.y;
    vetoMask = 0;
  }
}

// Retrocede si las esquinas delanteras tocarian algo al girar
static void hacerEspacioParaGirar() {
  float f = ultimaObs.frente;
  if (lecturaValida(f) && f < HOLGURA_GIRO_FRENTE_CM) {
    Serial.print(F("# poco espacio para girar (frente a "));
    Serial.print(f, 1);
    Serial.println(F(" cm): retrocede un poco"));
    retrocederPoco(HOLGURA_GIRO_FRENTE_CM - f + 2);
  }
  if ((lecturaValida(ultimaObs.izquierda) && ultimaObs.izquierda < LATERAL_MINIMO_CM) ||
      (lecturaValida(ultimaObs.derecha) && ultimaObs.derecha < LATERAL_MINIMO_CM)) {
    Serial.println(F("# OJO: algo muy cerca de un costado; al girar puede rozarlo"));
  }
}

static void contarGiro() {
  if (robot.x != giroCeldaX || robot.y != giroCeldaY) {
    giroCeldaX = robot.x;
    giroCeldaY = robot.y;
    girosSeguidos = 0;
  }
  if (girosSeguidos < 255) girosSeguidos++;
}

Accion elegirAccion(const Distancias &d) {
  // adelante, izquierda, derecha, atras
  static const uint8_t giroRel[4] = {0, 3, 1, 2};
  static const int8_t costoGiro[4] = {0, 3, 3, 8};
  const float lectura[3] = {d.frente, d.izquierda, d.derecha};

  Accion mejor = ACC_NINGUNA;
  int mejorPuntaje = 32767;
  bool sinGiros = (robot.x == giroCeldaX && robot.y == giroCeldaY && girosSeguidos >= MAX_GIROS_SEGUIDOS);
  revisarCeldaVeto();
  if (lecturaValida(d.frente) && d.frente < DIST_LIBRE_PASO_CM) vetoMask |= (1 << robot.dir);

  for (uint8_t i = 0; i < 4; i++) {
    Direccion g = (Direccion)((robot.dir + giroRel[i]) % 4);
    int nx = robot.x + dx[g];
    int ny = robot.y + dy[g];
    if (!dentroMapa(nx, ny)) continue;
    if (vetoMask & (1 << g)) continue;
    // Una celda visitada no es pared aunque el mapa diga '#'
    if (evidencia[ny][nx] >= UMBRAL_OCUPADO && visitas[ny][nx] == 0) continue;

    if (i == 0) {
      if (!sensorVeLibre(lectura[i], DIST_LIBRE_PASO_CM)) continue;
    } else if (i < 3) {
      if (sinGiros) continue;
      if (!sensorVeLibre(lectura[i], DIST_LIBRE_PASO_CM)) continue;
    } else {
      // Sin sensor atras: solo a una celda ya visitada
      if (visitas[ny][nx] == 0) continue;
    }

    int puntaje = visitas[ny][nx] * 10 + costoGiro[i] - desconocidosAlrededor(nx, ny);
    if (puntaje < mejorPuntaje) {
      mejorPuntaje = puntaje;
      mejor = (Accion)i;
    }
  }
  return mejor;
}

bool ejecutarAccion(Accion a) {
  switch (a) {
    case ACC_ADELANTE: {
      int nx = robot.x + dx[robot.dir], ny = robot.y + dy[robot.dir];
      if (!dentroMapa(nx, ny)) {
        Serial.println(F("# No avanzo: saldria del mapa"));
        return false;
      }
      ResultadoMov r = avanzarUnaCelda();
      if (r == MOV_INTERRUMPIDO_NO_CONTADO) {
        Serial.println(F("# Avance interrumpido por obstaculo (no se cuenta la celda)"));
        return false;
      }
      if (r == MOV_INTERRUMPIDO_CONTADO) Serial.println(F("# Avance interrumpido, pero ya habia recorrido mas de media celda"));
      avanzarPose();
      registrarVisita();
      return true;
    }
    case ACC_IZQUIERDA:
      hacerEspacioParaGirar();
      contarGiro();
      girar90(false);
      girarPoseIzquierda();
      return true;
    case ACC_DERECHA:
      hacerEspacioParaGirar();
      contarGiro();
      girar90(true);
      girarPoseDerecha();
      return true;
    case ACC_ATRAS:
      hacerEspacioParaGirar();
      contarGiro();
      girar90(true);
      girarPoseDerecha();
      girar90(true);
      girarPoseDerecha();
      return true;
    default:
      return false;
  }
}

const __FlashStringHelper *nombreAccion(Accion a) {
  switch (a) {
    case ACC_ADELANTE:  return F("AVANZAR");
    case ACC_IZQUIERDA: return F("GIRAR IZQ");
    case ACC_DERECHA:   return F("GIRAR DER");
    case ACC_ATRAS:     return F("MEDIA VUELTA");
    default:            return F("NINGUNA");
  }
}

void imprimirObservacion(unsigned int paso, const Distancias &d) {
  Serial.print(F("# paso ")); Serial.print(paso);
  Serial.print(F("  pose=(")); Serial.print(robot.x); Serial.print(',');
  Serial.print(robot.y); Serial.print(','); Serial.print(nombreDir(robot.dir));
  Serial.print(F(")  F=")); Serial.print(d.frente, 1);
  Serial.print(F(" I=")); Serial.print(d.izquierda, 1);
  Serial.print(F(" D=")); Serial.print(d.derecha, 1);
  Serial.print(F("  frontera=")); Serial.println(contarFrontera());
}
