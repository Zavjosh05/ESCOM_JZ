// Movimiento.cpp
#include "Movimiento.h"
#include "Motores.h"
#include "Sensores.h"

// Tiempos reescalados si la velocidad no es la de calibracion
#define ESCALA_AVANCE ((VELOCIDAD_AVANCE - PWM_SIN_AVANCE) / (VEL_CALIBRACION - PWM_SIN_AVANCE))
#define ESCALA_GIRO ((VELOCIDAD_GIRO - PWM_SIN_AVANCE) / (VEL_GIRO_CALIBRACION - PWM_SIN_AVANCE))
int VEL_AVANCE = VELOCIDAD_AVANCE;
int VEL_GIRO = VELOCIDAD_GIRO;
float cmPorSegundo = CM_POR_SEGUNDO * ESCALA_AVANCE;
float tMuertoMs = T_MUERTO_MS;
unsigned long T_CELDA_MS = (unsigned long)(T_MUERTO_MS + CELDA_CM * 1000.0 / (CM_POR_SEGUNDO * ESCALA_AVANCE) + 0.5);
unsigned long T_GIRO90_MS = (unsigned long)(T_GIRO90_MS_INICIAL / ESCALA_GIRO + 0.5);
int AJUSTE_DER = AJUSTE_DER_INICIAL;
bool corregirConPared = CORREGIR_CON_PARED;

void recalcularTiempoCelda() {
  T_CELDA_MS = (unsigned long)(tMuertoMs + CELDA_CM * 1000.0 / cmPorSegundo + 0.5);
}

float escalaVelocidad(float pwmNuevo, float pwmAntes) {
  return (pwmNuevo - PWM_SIN_AVANCE) / (pwmAntes - PWM_SIN_AVANCE);
}

// Orden V
void cambiarVelocidad(int velAvance, int velGiro) {
  velAvance = constrain(velAvance, MOTOR_PWM_MINIMO, 255);
  velGiro = constrain(velGiro, MOTOR_PWM_MINIMO, 255);
  cmPorSegundo *= escalaVelocidad(velAvance, VEL_AVANCE);
  T_GIRO90_MS = (unsigned long)(T_GIRO90_MS / escalaVelocidad(velGiro, VEL_GIRO) + 0.5);
  VEL_AVANCE = velAvance;
  VEL_GIRO = velGiro;
  recalcularTiempoCelda();
}

static const unsigned long RAMPA_MS = 120;
static const unsigned long ASENTAR_MS = 200;   // espera tras frenar
static const unsigned long LATERAL_TIMEOUT_US = 4000;  // ~68 cm

// Rumbo con la pared lateral (PD)
static const float PARED_MAX_CM = 60.0;
static const float SALTO_MAX_CM = 8.0;    // salto mayor: la pared termino
static const float KP_RECTO = 2.0;
static const float KD_RECTO = 1.0;
static const int CORR_RECTO_MAX = 20;

// Contragolpe proporcional a la velocidad. Con pwm 255 equivale a motores_frenar(ms).
static void frenarCon(int velIzq, int velDer, unsigned int ms, int pwm) {
  int mag = max(abs(velIzq), abs(velDer));
  if (ms > 0 && mag > 0) {
    int ci = (velIzq > 0) ? -pwm : (velIzq < 0) ? pwm : 0;
    int cd = (velDer > 0) ? -pwm : (velDer < 0) ? pwm : 0;
    motores_diferencial(ci, cd);
    delay((unsigned long)ms * mag / 255);
  }
  motores_detener();
}

static void frenar(int velIzq, int velDer) { frenarCon(velIzq, velDer, FRENO_MS, FRENO_PWM); }

static void avanceDiferencial(int velIzq, int velDer) {
  motores_diferencial(constrain(velIzq, 0, 255), constrain(velDer + AJUSTE_DER, 0, 255));
}

ResultadoMov avanzarUnaCelda() {
  // Pared de referencia: la lateral mas cercana
  uint8_t trigLat = 0, echoLat = 0;
  int signo = 0;  // +1 izquierda, -1 derecha
  float dRef = SIN_LECTURA;
  if (corregirConPared) {
    float di = medirSiLibre(TRIG_I, ECHO_I, LATERAL_TIMEOUT_US);
    delay(PAUSA_ENTRE_SENSORES_MS);
    float dd = medirSiLibre(TRIG_D, ECHO_D, LATERAL_TIMEOUT_US);
    delay(PAUSA_ENTRE_SENSORES_MS);
    bool vi = lecturaValida(di) && di < PARED_MAX_CM;
    bool vd = lecturaValida(dd) && dd < PARED_MAX_CM;
    if (vi && (!vd || di <= dd)) { trigLat = TRIG_I; echoLat = ECHO_I; signo = 1; dRef = di; }
    else if (vd) { trigLat = TRIG_D; echoLat = ECHO_D; signo = -1; dRef = dd; }
  }

  unsigned long t0 = millis();
  unsigned long transcurrido = 0;
  bool interrumpido = false;
  float dPrev = dRef;
  unsigned long tPrev = t0;
  int corr = 0;
  uint8_t cercaSeguidas = 0;
  int velI = 0, velD = 0;

  while ((transcurrido = millis() - t0) < T_CELDA_MS) {
    int v = VEL_AVANCE;
    if (transcurrido < RAMPA_MS) {
      v = MOTOR_PWM_MINIMO + (long)(VEL_AVANCE - MOTOR_PWM_MINIMO) * transcurrido / RAMPA_MS;
    }
    velI = v - signo * corr;
    velD = v + signo * corr;
    avanceDiferencial(velI, velD);

    // Frente: 2 lecturas seguidas cerca para detenerse
    float f = medirSiLibre(TRIG_F, ECHO_F, 4000);
    if (lecturaValida(f) && f < DIST_ALTO_AVANCE_CM) {
      if (++cercaSeguidas >= 2) {
        interrumpido = true;
        break;
      }
    } else {
      cercaSeguidas = 0;
    }
    delay(12);

    if (signo != 0) {
      float d = medirSiLibre(trigLat, echoLat, LATERAL_TIMEOUT_US);
      unsigned long ahora = millis();
      if (lecturaValida(d) && fabs(d - dRef) < SALTO_MAX_CM) {
        float dt = (ahora - tPrev) / 1000.0;
        float deriv = (dt > 0.01) ? (d - dPrev) / dt : 0;
        corr = constrain((int)(KP_RECTO * (d - dRef) + KD_RECTO * deriv), -CORR_RECTO_MAX, CORR_RECTO_MAX);
        dPrev = d;
        tPrev = ahora;
      } else {
        corr = 0;
      }
      delay(12);
    }
  }
  frenar(velI, velD);
  delay(ASENTAR_MS);

  if (!interrumpido) return MOV_OK;
  return (transcurrido * 2 >= T_CELDA_MS) ? MOV_INTERRUMPIDO_CONTADO : MOV_INTERRUMPIDO_NO_CONTADO;
}

void girar90(bool haciaDerecha) {
  unsigned long t0 = millis();
  unsigned long t;
  int vGiro = 0;
  while ((t = millis() - t0) < T_GIRO90_MS) {
    int v = VEL_GIRO;
    if (t < RAMPA_MS) v = MOTOR_PWM_MINIMO + (long)(VEL_GIRO - MOTOR_PWM_MINIMO) * t / RAMPA_MS;
    vGiro = v;
    if (haciaDerecha) motores_girarDerecha(v);
    else motores_girarIzquierda(v);
    delay(5);
  }
  if (haciaDerecha) frenarCon(vGiro, -vGiro, FRENO_GIRO_MS, FRENO_GIRO_PWM);
  else frenarCon(-vGiro, vGiro, FRENO_GIRO_MS, FRENO_GIRO_PWM);
  delay(ASENTAR_MS);
}

void retrocederPoco(float cm) {
  unsigned long ms = (unsigned long)(cm * 1000.0 / cmPorSegundo) + RAMPA_MS / 2;
  int v = VEL_AVANCE;
  unsigned long t0 = millis(), t;
  while ((t = millis() - t0) < ms) {
    v = (t < RAMPA_MS) ? MOTOR_PWM_MINIMO + (long)(VEL_AVANCE - MOTOR_PWM_MINIMO) * t / RAMPA_MS : VEL_AVANCE;
    motores_diferencial(-v, -v);
    delay(5);
  }
  frenar(-v, -v);
  delay(ASENTAR_MS);
}

// ---- Avance continuo ----
static const unsigned long TIMEOUT_MARCHA_US = (unsigned long)(RANGO_MAPA_CM * 2.0 / 0.0343) + 500;
static const unsigned long PAUSA_MARCHA_MS = 8;
static const uint8_t SEC_F = 0, SEC_I = 1, SEC_D = 2;
static const uint8_t SECUENCIA[4] = {SEC_F, SEC_I, SEC_F, SEC_D};

static unsigned long av_t0;
static uint8_t av_celdas;            // centros de celda ya pasados
static uint8_t av_slot;
static uint8_t av_cerca;
static float av_frenteAlto;
static int av_velI, av_velD;
static int av_signo;
static float av_dRef, av_dPrev;
static unsigned long av_tPrev;
static int av_corr;
static uint8_t av_malas;
// Guardia lateral: se aleja 6 vueltas y regresa otras 6
static int av_evade;
static uint8_t av_evadeN;
static const uint8_t EVADE_VUELTAS = 12;
// Giro estimado por las correcciones. Se limita para que al terminar una pared
// el robot no siga la esquina y quede en diagonal.
static float av_giroEst;
static unsigned long av_tGiro;
static const float GIRO_CORR_MAX_GRADOS = 8.0;
static const unsigned long DERIV_BASE_MS = 150;
// Ultimas 3 lecturas de cada sensor y su hora
static float av_hist[3][3];
static unsigned long av_tHist[3][3];
static uint8_t av_idx[3];

static void av_guardar(uint8_t s, float d) {
  av_hist[s][av_idx[s]] = d;
  av_tHist[s][av_idx[s]] = millis();
  av_idx[s] = (av_idx[s] + 1) % 3;
}

// ms desde el arranque hasta el centro de la celda k
static float av_tCentro(uint8_t k) {
  return tMuertoMs + k * CELDA_CM * 1000.0 / cmPorSegundo;
}

void avanceIniciar() {
  av_signo = 0;
  av_corr = 0;
  av_malas = 0;
  av_cerca = 0;
  av_evade = 0;
  av_evadeN = 0;
  av_giroEst = 0;
  av_velI = 0;
  av_velD = 0;
  av_tGiro = millis();
  av_slot = 0;
  av_celdas = 0;
  av_frenteAlto = SIN_LECTURA;
  for (uint8_t s = 0; s < 3; s++) {
    av_idx[s] = 0;
    for (uint8_t k = 0; k < 3; k++) av_hist[s][k] = SIN_LECTURA;
  }
  av_t0 = millis();
  av_tPrev = av_t0;
}

static void av_adoptarPared(int signo, float d) {
  if (!corregirConPared || av_signo != 0) return;
  if (!lecturaValida(d) || d >= PARED_MAX_CM) return;
  av_signo = signo;
  av_dRef = (d < LATERAL_MINIMO_CM + 3) ? LATERAL_MINIMO_CM + 3 : d;
  av_dPrev = d;
  av_tPrev = millis() - DERIV_BASE_MS;
  av_corr = 0;
  av_malas = 0;
}

static void av_corregir(float d) {
  unsigned long ahora = millis();
  if (lecturaValida(d) && fabs(d - av_dRef) < SALTO_MAX_CM) {
    float dt = (ahora - av_tPrev) / 1000.0;
    float deriv = (dt > 0.01) ? (d - av_dPrev) / dt : 0;
    av_corr = constrain((int)(KP_RECTO * (d - av_dRef) + KD_RECTO * deriv), -CORR_RECTO_MAX, CORR_RECTO_MAX);
    int giroPedido = av_signo * av_corr;            // >0 hacia la izquierda
    if ((giroPedido > 0 && av_giroEst >= GIRO_CORR_MAX_GRADOS) ||
        (giroPedido < 0 && av_giroEst <= -GIRO_CORR_MAX_GRADOS)) av_corr = 0;
    // Derivada contra una lectura de hace al menos DERIV_BASE_MS
    if (ahora - av_tPrev >= DERIV_BASE_MS) {
      av_dPrev = d;
      av_tPrev = ahora;
    }
    av_malas = 0;
  } else {
    av_corr = 0;
    if (++av_malas >= 3) av_signo = 0;
  }
}

EventoAvance avanceActualizar() {
  unsigned long t = millis() - av_t0;
  int v = VEL_AVANCE;
  if (t < RAMPA_MS) v = MOTOR_PWM_MINIMO + (long)(VEL_AVANCE - MOTOR_PWM_MINIMO) * t / RAMPA_MS;
  // Diferencia de +-c PWM: c / (VEL_GIRO - PWM_SIN_AVANCE) de la rapidez de un giro de 90
  {
    unsigned long ahora = millis();
    float dt = (ahora - av_tGiro) / 1000.0;
    av_tGiro = ahora;
    float c = (av_velD - av_velI) / 2.0;
    av_giroEst += c * dt * 90.0 / ((VEL_GIRO - PWM_SIN_AVANCE) * (T_GIRO90_MS / 1000.0));
  }
  int ev = 0;
  if (av_evadeN > 0) {
    ev = (av_evadeN > EVADE_VUELTAS / 2) ? av_evade : -av_evade;
    av_evadeN--;
  }
  av_velI = v - av_signo * av_corr + ev;
  av_velD = v + av_signo * av_corr - ev;
  avanceDiferencial(av_velI, av_velD);

  // Un sensor por vuelta
  uint8_t s = SECUENCIA[av_slot];
  av_slot = (av_slot + 1) % 4;
  if (s == SEC_F) {
    float f = medirSiLibre(TRIG_F, ECHO_F, TIMEOUT_MARCHA_US);
    av_guardar(SEC_F, f);
    if (lecturaValida(f) && f < DIST_ALTO_AVANCE_CM) {
      if (++av_cerca >= 2) {
        av_frenteAlto = f;
        return AV_OBSTACULO;
      }
    } else {
      av_cerca = 0;
    }
  } else {
    bool izq = (s == SEC_I);
    float d = izq ? medirSiLibre(TRIG_I, ECHO_I, TIMEOUT_MARCHA_US) : medirSiLibre(TRIG_D, ECHO_D, TIMEOUT_MARCHA_US);
    av_guardar(s, d);
    int signo = izq ? 1 : -1;
    if (lecturaValida(d) && d < LATERAL_MINIMO_CM && av_evadeN == 0) {
      av_evade = izq ? CORR_RECTO_MAX : -CORR_RECTO_MAX;
      av_evadeN = EVADE_VUELTAS;
    }
    if (av_signo == signo) av_corregir(d);
    else av_adoptarPared(signo, d);
  }
  delay(PAUSA_MARCHA_MS);

  if (millis() - av_t0 >= av_tCentro(av_celdas + 1)) {
    av_celdas++;
    return AV_CELDA;
  }
  return AV_SIGUE;
}

void avanceFrenar() {
  frenar(av_velI, av_velD);
  delay(ASENTAR_MS);
}

float avanceFraccionCelda() {
  float t = millis() - av_t0;
  float t0 = (av_celdas == 0) ? 0 : av_tCentro(av_celdas);
  float t1 = av_tCentro(av_celdas + 1);
  return constrain((t - t0) / (t1 - t0), 0.0, 1.0);
}

float avanceUltimoFrente() { return av_frenteAlto; }

Distancias lecturasEnMarcha() {
  // Frente corregido por lo avanzado desde la lectura
  float f[3];
  unsigned long ahora = millis();
  for (uint8_t k = 0; k < 3; k++) {
    f[k] = av_hist[SEC_F][k];
    if (lecturaValida(f[k])) {
      f[k] -= cmPorSegundo * (ahora - av_tHist[SEC_F][k]) / 1000.0;
      if (f[k] < DIST_MIN_CM) f[k] = DIST_MIN_CM;
    }
  }
  Distancias d;
  d.frente = medianaValidos(f, 3);
  d.izquierda = medianaValidos(av_hist[SEC_I], 3);
  d.derecha = medianaValidos(av_hist[SEC_D], 3);
  return d;
}
