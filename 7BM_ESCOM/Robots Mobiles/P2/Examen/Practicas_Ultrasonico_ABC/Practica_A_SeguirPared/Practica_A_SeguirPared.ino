// Practica A - seguir una pared con realimentacion
// error = distancia lateral - REF. Pared a la izquierda:
//   pwmIzq = BASE - corr, pwmDer = BASE + corr (a la derecha se invierte).
// MODO_CONTROL 0: todo/nada con banda muerta. 1: P + D.
// Frena si el frontal ve algo a < 20 cm y reanuda a > 26 cm.
// Ordenes (115200): g iniciar, s detener, o lazo abierto, e sensores,
//   k<KP> d<KD> r<REF> b<BASE> c<CORR_MAX> f<CORR_FIJA> m0/m1, ? ayuda
// Salida por ciclo para el Serial Plotter: lat, ref, err, corr, pwmI, pwmD

#include "Motores.h"
#include "Sensores.h"

#define PARED_IZQUIERDA 1     // 0 = pared a la derecha
#define MODO_CONTROL_INICIAL 1
#define ARRANQUE_AUTOMATICO_MS 3000  // 0 = esperar 'g'

float REF = 25.0;        // cm
float KP = 1.5;          // PWM por cm
float KD = 2.0;          // PWM por cm/s
int BASE = 120;
int CORR_MAX = 30;
int modoControl = MODO_CONTROL_INICIAL;

// Todo/nada
const float BANDA_MUERTA = 3.0;  // cm
const float VEL_REGRESO = 3.0;   // cm/s
int CORR_FIJA = 10;

// Seguridad frontal
const float FRENTE_ALTO = 20.0;
const float FRENTE_REANUDA = 26.0;
const unsigned long FRENTE_TIMEOUT_US = 6000;  // ~1 m
const unsigned int FRENO_MS = 255;

const unsigned long PERDIDA_MS = 1500;   // sin pared: fin
const unsigned long FIN_POR_BLOQUEO_MS = 5000;
const unsigned long RAMPA_MS = 300;
const unsigned long LAZO_ABIERTO_MS = 4000;
const uint8_t VENTANA_MEDIANA = 5;

#if PARED_IZQUIERDA
#define TRIG_LAT TRIG_I
#define ECHO_LAT ECHO_I
const int SIGNO = 1;
#else
#define TRIG_LAT TRIG_D
#define ECHO_LAT ECHO_D
const int SIGNO = -1;
#endif

enum Estado { ESPERA, SIGUIENDO, LAZO_ABIERTO };
Estado estado = ESPERA;

FiltroMediana filtroFrente(3);
FiltroMediana filtroLateral(VENTANA_MEDIANA);

unsigned long tArranque = 0;
bool usuarioEscribio = false;
unsigned long tUltimaPared = 0;
bool bloqueadoFrente = false;
unsigned long tBloqueo = 0;

// Derivada del error (cm/s) contra la muestra de hace 3 ciclos
const uint8_t HIST = 4;
float histE[HIST];
unsigned long histT[HIST];
uint8_t nHist = 0, iHist = 0;

void reiniciarDerivada() { nHist = 0; iHist = 0; }

float derivadaError(float e) {
  histE[iHist] = e;
  histT[iHist] = millis();
  iHist = (iHist + 1) % HIST;
  if (nHist < HIST) nHist++;
  if (nHist < 2) return 0;
  uint8_t nuevo = (iHist + HIST - 1) % HIST;
  uint8_t viejo = (nHist < HIST) ? 0 : iHist;
  float dt = (histT[nuevo] - histT[viejo]) / 1000.0;
  if (dt < 0.01) return 0;
  return (histE[nuevo] - histE[viejo]) / dt;
}

// Metricas
struct Metricas {
  unsigned long muestras;
  float sumaAbs;
  float maxAbs;
  unsigned int cambiosSigno;
  unsigned int paradasSeguridad;
  int signoPrevio;
  unsigned long tInicio;
  float dLatInicio, dLatFin;  // lazo abierto
} met;

void reiniciarMetricas() {
  met.muestras = 0;
  met.sumaAbs = 0;
  met.maxAbs = 0;
  met.cambiosSigno = 0;
  met.paradasSeguridad = 0;
  met.signoPrevio = 0;
  met.tInicio = millis();
  met.dLatInicio = SIN_LECTURA;
  met.dLatFin = SIN_LECTURA;
}

void registrarError(float e) {
  met.muestras++;
  float a = fabs(e);
  met.sumaAbs += a;
  if (a > met.maxAbs) met.maxAbs = a;
  int s = (e > 0.5) ? 1 : (e < -0.5 ? -1 : 0);
  if (s != 0) {
    if (met.signoPrevio != 0 && s != met.signoPrevio) met.cambiosSigno++;
    met.signoPrevio = s;
  }
}

void imprimirResumen(const __FlashStringHelper *motivo) {
  float seg = (millis() - met.tInicio) / 1000.0;
  Serial.println();
  Serial.println(F("========== RESUMEN PRACTICA A =========="));
  Serial.print(F(" Motivo de fin:        ")); Serial.println(motivo);
  Serial.print(F(" Modo:                 ")); Serial.println(modoControl ? F("proporcional") : F("todo/nada"));
  Serial.print(F(" REF / KP / KD / BASE: ")); Serial.print(REF, 1); Serial.print(F(" / "));
  Serial.print(KP, 2); Serial.print(F(" / ")); Serial.print(KD, 2); Serial.print(F(" / ")); Serial.println(BASE);
  Serial.print(F(" Tiempo de recorrido:  ")); Serial.print(seg, 1); Serial.println(F(" s"));
  Serial.print(F(" Muestras validas:     ")); Serial.println(met.muestras);
  if (met.muestras > 0) {
    Serial.print(F(" Error medio absoluto: ")); Serial.print(met.sumaAbs / met.muestras, 2); Serial.println(F(" cm"));
    Serial.print(F(" Error maximo:         ")); Serial.print(met.maxAbs, 2); Serial.println(F(" cm"));
    Serial.print(F(" Cambios de signo:     ")); Serial.print(met.cambiosSigno);
    if (seg > 0) { Serial.print(F("  (")); Serial.print(met.cambiosSigno / seg, 2); Serial.print(F(" por s)")); }
    Serial.println();
  }
  Serial.print(F(" Paradas por seguridad: ")); Serial.println(met.paradasSeguridad);
  Serial.println(F("========================================"));
}

// Rampa de arranque
float factorRampa() {
  unsigned long t = millis() - tArranque;
  if (t >= RAMPA_MS) return 1.0;
  return 0.4 + 0.6 * (float)t / RAMPA_MS;
}

void moverMotores(int pwmIzq, int pwmDer) {
  float k = factorRampa();
  motores_diferencial((int)(pwmIzq * k), (int)(pwmDer * k));
}

void iniciar(Estado e) {
  filtroFrente.reiniciar();
  filtroLateral.reiniciar();
  reiniciarMetricas();
  reiniciarDerivada();
  bloqueadoFrente = false;
  tArranque = tUltimaPared = millis();
  estado = e;
  Serial.println(e == SIGUIENDO ? F("# Seguimiento de pared INICIADO") : F("# Prueba en LAZO ABIERTO iniciada"));
}

void detener(const __FlashStringHelper *motivo) {
  motores_frenar(FRENO_MS);
  if (estado == LAZO_ABIERTO) {
    Serial.println();
    Serial.println(F("====== LAZO ABIERTO (mismo PWM en ambos lados) ======"));
    Serial.print(F(" Distancia lateral al inicio: ")); Serial.println(met.dLatInicio, 1);
    Serial.print(F(" Distancia lateral al final:  ")); Serial.println(met.dLatFin, 1);
    if (lecturaValida(met.dLatInicio) && lecturaValida(met.dLatFin)) {
      float dd = met.dLatFin - met.dLatInicio;
      Serial.print(F(" Cambio: ")); Serial.print(dd, 1);
      Serial.println(dd > 0 ? F(" cm -> se ALEJA de la pared") : F(" cm -> se ACERCA a la pared"));
    }
    Serial.println(F(" Sin realimentacion nadie corrige esa deriva."));
    Serial.println(F("====================================================="));
  } else if (estado == SIGUIENDO) {
    imprimirResumen(motivo);
  }
  estado = ESPERA;
}

void seguirPared(float dFrente, float dLat) {
  // Seguridad frontal
  if (!bloqueadoFrente && lecturaValida(dFrente) && dFrente < FRENTE_ALTO) {
    bloqueadoFrente = true;
    met.paradasSeguridad++;
    tBloqueo = millis();
    Serial.println(F("# Obstaculo al frente: ALTO"));
  } else if (bloqueadoFrente && (!lecturaValida(dFrente) || dFrente > FRENTE_REANUDA)) {
    bloqueadoFrente = false;
    tArranque = millis();
    reiniciarDerivada();
    Serial.println(F("# Frente libre: se reanuda"));
  }
  if (bloqueadoFrente) {
    motores_frenar(FRENO_MS);
    if (millis() - tBloqueo > FIN_POR_BLOQUEO_MS) {
      detener(F("obstaculo al frente por mucho tiempo (fin del recorrido)"));
      return;
    }
    tUltimaPared = millis();
    return;
  }

  // Sin lectura lateral: recto; si dura PERDIDA_MS, termina
  if (!lecturaValida(dLat)) {
    if (millis() - tUltimaPared > PERDIDA_MS) {
      detener(F("se perdio la pared (fin de la pared?)"));
      return;
    }
    moverMotores(BASE, BASE);
    Serial.println(F("lat:-1"));
    return;
  }
  tUltimaPared = millis();

  // Error y correccion
  float error = dLat - REF;
  float dError = derivadaError(error);
  float corrF;
  if (modoControl == 0) {
    // Corrige solo si salio de la banda y aun no viene de regreso
    if (error > BANDA_MUERTA && dError > -VEL_REGRESO) corrF = CORR_FIJA;
    else if (error < -BANDA_MUERTA && dError < VEL_REGRESO) corrF = -CORR_FIJA;
    else corrF = 0;
  } else {
    corrF = KP * error + KD * dError;
  }

  int corr = constrain((int)corrF, -CORR_MAX, CORR_MAX);

  // SIGNO: +1 pared izquierda, -1 derecha
  int pwmIzq = constrain(BASE - SIGNO * corr, 0, 255);
  int pwmDer = constrain(BASE + SIGNO * corr, 0, 255);
  moverMotores(pwmIzq, pwmDer);

  registrarError(error);

  // Serial Plotter
  Serial.print(F("lat:")); Serial.print(dLat, 1);
  Serial.print(F(",ref:")); Serial.print(REF, 1);
  Serial.print(F(",err:")); Serial.print(error, 1);
  Serial.print(F(",corr:")); Serial.print(corr);
  Serial.print(F(",pwmI:")); Serial.print(pwmIzq);
  Serial.print(F(",pwmD:")); Serial.print(pwmDer);
  Serial.print(F(",frente:")); Serial.println(dFrente, 1);
}

void lazoAbierto(float dLat) {
  if (lecturaValida(dLat)) {
    if (!lecturaValida(met.dLatInicio)) met.dLatInicio = dLat;
    met.dLatFin = dLat;
  }
  moverMotores(BASE, BASE);
  Serial.print(F("lat:")); Serial.println(dLat, 1);
  if (millis() - tArranque >= LAZO_ABIERTO_MS) detener(F("fin de lazo abierto"));
}

// Ordenes
void imprimirAyuda() {
  Serial.println(F("=== PRACTICA A: seguir pared ==="));
  Serial.print(F(" Pared a la ")); Serial.println(PARED_IZQUIERDA ? F("IZQUIERDA (sensor TRIG D11 / ECHO D9)") : F("DERECHA (sensor TRIG D8 / ECHO D7)"));
  Serial.print(F(" modo=")); Serial.print(modoControl ? F("P") : F("todo/nada"));
  Serial.print(F(" REF=")); Serial.print(REF, 1);
  Serial.print(F(" KP=")); Serial.print(KP, 2);
  Serial.print(F(" KD=")); Serial.print(KD, 2);
  Serial.print(F(" BASE=")); Serial.print(BASE);
  Serial.print(F(" CORR_MAX=")); Serial.println(CORR_MAX);
  Serial.println(F(" g=iniciar  s=detener  o=lazo abierto  e=ver sensores"));
  Serial.println(F(" k<KP> d<KD> r<REF> b<BASE> c<CORR_MAX> f<CORR_FIJA> m0/m1  ?=ayuda"));
}

void verSensores() {
  Distancias d = leerTresFiltradoBloque(5);
  Serial.print(F("# frente=")); Serial.print(d.frente, 1);
  Serial.print(F(" izq=")); Serial.print(d.izquierda, 1);
  Serial.print(F(" der=")); Serial.print(d.derecha, 1);
  Serial.println(F("  (cm, -1 = sin eco; comparen con cinta metrica)"));
}

void procesarComando(char *s) {
  usuarioEscribio = true;
  while (*s == ' ') s++;
  char c = tolower(s[0]);
  float v = atof(s + 1);
  bool hayValor = s[1] != '\0';
  switch (c) {
    case 'g': if (estado == ESPERA) iniciar(SIGUIENDO); break;
    case 'o': if (estado == ESPERA) iniciar(LAZO_ABIERTO); break;
    case 's': detener(F("orden del usuario")); break;
    case 'e': if (estado == ESPERA) verSensores(); break;
    case 'k': if (hayValor) KP = v; imprimirAyuda(); break;
    case 'd': if (hayValor) KD = v; imprimirAyuda(); break;
    case 'r': if (hayValor) REF = v; imprimirAyuda(); break;
    case 'b': if (hayValor) BASE = constrain((int)v, 0, 255); imprimirAyuda(); break;
    case 'c': if (hayValor) CORR_MAX = constrain((int)v, 0, 255); imprimirAyuda(); break;
    case 'f': if (hayValor) CORR_FIJA = constrain((int)v, 0, 255); imprimirAyuda(); break;
    case 'm': if (hayValor) modoControl = ((int)v) ? 1 : 0; imprimirAyuda(); break;
    case '?': imprimirAyuda(); break;
    default: break;
  }
}

void leerComandos() {
  static char buf[16];
  static uint8_t n = 0;
  while (Serial.available()) {
    char c = Serial.read();
    if (c == '\n' || c == '\r') {
      if (n > 0) {
        buf[n] = '\0';
        procesarComando(buf);
        n = 0;
      }
    } else if (n < sizeof(buf) - 1) {
      buf[n++] = c;
    }
  }
}

void setup() {
  Serial.begin(115200);
  motores_init();
  sensores_init();
  delay(200);
  imprimirAyuda();
#if ARRANQUE_AUTOMATICO_MS > 0
  Serial.print(F("# Arranque automatico en ")); Serial.print(ARRANQUE_AUTOMATICO_MS / 1000); Serial.println(F(" s (s = cancelar)"));
#endif
}

void loop() {
  leerComandos();

#if ARRANQUE_AUTOMATICO_MS > 0
  static bool autoHecho = false;
  if (!autoHecho && (usuarioEscribio || millis() > ARRANQUE_AUTOMATICO_MS)) {
    autoHecho = true;
    if (!usuarioEscribio && estado == ESPERA) iniciar(SIGUIENDO);
  }
#endif

  if (estado == ESPERA) {
    delay(20);
    return;
  }

  // Frente y luego lateral, nunca juntos
  float dF = filtroFrente.agregar(medirSiLibre(TRIG_F, ECHO_F, FRENTE_TIMEOUT_US));
  delay(PAUSA_ENTRE_SENSORES_MS);
  float dL = filtroLateral.agregar(medirDistancia(TRIG_LAT, ECHO_LAT));
  delay(PAUSA_ENTRE_SENSORES_MS);

  if (estado == SIGUIENDO) seguirPared(dF, dL);
  else if (estado == LAZO_ABIERTO) lazoAbierto(dL);
}
