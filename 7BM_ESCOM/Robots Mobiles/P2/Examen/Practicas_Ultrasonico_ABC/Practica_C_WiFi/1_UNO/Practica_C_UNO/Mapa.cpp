// Mapa.cpp
#include "Mapa.h"

int8_t evidencia[MAPA_N][MAPA_N];
uint8_t visitas[MAPA_N][MAPA_N];
Pose robot = {INICIO_X, INICIO_Y, NORTE};

//                     N  E  S   O
const int8_t dx[4] = {0, 1, 0, -1};
const int8_t dy[4] = {1, 0, -1, 0};

void inicializarMapa() {
  for (int y = 0; y < MAPA_N; y++) {
    for (int x = 0; x < MAPA_N; x++) {
      evidencia[y][x] = 0;
      visitas[y][x] = 0;
    }
  }
  robot.x = INICIO_X;
  robot.y = INICIO_Y;
  robot.dir = NORTE;
  filasCambiadas = 0xFFFFFFFFUL;
}

const __FlashStringHelper *nombreDir(Direccion d) {
  switch (d) {
    case NORTE: return F("NORTE");
    case ESTE:  return F("ESTE");
    case SUR:   return F("SUR");
    default:    return F("OESTE");
  }
}

char flechaDir(Direccion d) {
  switch (d) {
    case NORTE: return '^';
    case ESTE:  return '>';
    case SUR:   return 'v';
    default:    return '<';
  }
}

uint32_t filasCambiadas = 0;

int pasoObstaculo(float distancia_cm, float desde_centro_cm) {
  int paso = (int)floor((distancia_cm + desde_centro_cm) / CELDA_CM + 0.5);
  return paso < 1 ? 1 : paso;
}

#if !MAPA_CRUDO
static int8_t limitarEvidencia(int v) {
  if (v > EVID_MAX) return EVID_MAX;
  if (v < EVID_MIN) return EVID_MIN;
  return (int8_t)v;
}
#endif

void marcarLibre(int x, int y) {
  filasCambiadas |= (1UL << y);
#if MAPA_CRUDO
  evidencia[y][x] = UMBRAL_LIBRE;
#else
  evidencia[y][x] = limitarEvidencia(evidencia[y][x] + EVID_RAYO_LIBRE);
#endif
}

void marcarOcupado(int x, int y) {
  filasCambiadas |= (1UL << y);
#if MAPA_CRUDO
  evidencia[y][x] = UMBRAL_OCUPADO;
#else
  evidencia[y][x] = limitarEvidencia(evidencia[y][x] + EVID_ECO_OCUPADO);
#endif
}

void marcarRayo(float distancia, Direccion dir, float desde_centro) {
  // -1 o fuera de rango: se ignora
  if (distancia < DIST_MIN_CM_MAPA || distancia > DIST_MAX_CM_MAPA) return;

  // Lecturas largas: solo celdas libres hasta RANGO_MAPA_CM
  bool hayEco = distancia <= RANGO_MAPA_CM;
  int paso = pasoObstaculo(hayEco ? distancia : RANGO_MAPA_CM, desde_centro);

  // Celdas antes del eco: libres
  for (int k = 1; k < paso; k++) {
    int x = robot.x + dx[dir] * k;
    int y = robot.y + dy[dir] * k;
    if (!dentroMapa(x, y)) return;
    marcarLibre(x, y);
  }

  // Celda del eco: ocupada
  if (hayEco) {
    int ox = robot.x + dx[dir] * paso;
    int oy = robot.y + dy[dir] * paso;
    if (dentroMapa(ox, oy)) marcarOcupado(ox, oy);
  }
}

void registrarVisita() {
  if (!dentroMapa(robot.x, robot.y)) return;
  if (evidencia[robot.y][robot.x] > EVID_ROBOT) {
    evidencia[robot.y][robot.x] = EVID_ROBOT;
    filasCambiadas |= (1UL << robot.y);
  }
  if (visitas[robot.y][robot.x] < 255) visitas[robot.y][robot.x]++;
}

void girarPoseDerecha() { robot.dir = dirDerecha(robot.dir); }
void girarPoseIzquierda() { robot.dir = dirIzquierda(robot.dir); }
void avanzarPose() {
  robot.x += dx[robot.dir];
  robot.y += dy[robot.dir];
}

char simboloCelda(int8_t valor) {
  if (valor >= UMBRAL_OCUPADO) return '#';
  if (valor <= UMBRAL_LIBRE) return '.';
  return '?';
}

void imprimirMapa() {
  // Norte arriba: y desde MAPA_N-1 hasta 0
  Serial.print(F("   "));
  for (int x = 0; x < MAPA_N; x++) Serial.print((char)('0' + x % 10));
  Serial.println();
  for (int y = MAPA_N - 1; y >= 0; y--) {
    if (y < 10) Serial.print(' ');
    Serial.print(y);
    Serial.print(' ');
    for (int x = 0; x < MAPA_N; x++) {
      if (x == robot.x && y == robot.y) Serial.print(flechaDir(robot.dir));
      else Serial.print(simboloCelda(evidencia[y][x]));
    }
    Serial.println();
  }
}

int contarFrontera() {
  int n = 0;
  for (int y = 0; y < MAPA_N; y++) {
    for (int x = 0; x < MAPA_N; x++) {
      if (evidencia[y][x] > UMBRAL_LIBRE) continue;
      for (int d = 0; d < 4; d++) {
        int nx = x + dx[d], ny = y + dy[d];
        if (dentroMapa(nx, ny) && simboloCelda(evidencia[ny][nx]) == '?') {
          n++;
          break;
        }
      }
    }
  }
  return n;
}
