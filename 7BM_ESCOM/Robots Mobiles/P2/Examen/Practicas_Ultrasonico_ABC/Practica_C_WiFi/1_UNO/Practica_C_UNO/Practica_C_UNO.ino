// Practica C - UNO: mapeo de la practica B + telemetria y mapa por UART
// Lineas al ESP32 (UART, divisor 1k/2k en D1 -> GPIO15):
//   T,seq,x,y,dir,frente,izquierda,derecha   en cada observacion (y cada 1 s)
//   M,y,????..#..                            filas del mapa que cambiaron
//   N,celdas,cm_celda,largo,ancho            al arrancar y al borrar
//   Z                                        mapa borrado
// Ordenes del ESP32: %G# %S# %M# %F# %L# %R# %B# %Z# ...

#include <EEPROM.h>
#include "Config.h"
#include "Motores.h"
#include "Sensores.h"
#include "Mapa.h"
#include "Movimiento.h"
#include "Explorador.h"

#define IMPRIMIR_MAPA 1             // mapa en texto para el Monitor Serie del ESP32
#define LATIDO_TELEMETRIA_MS 1000

bool explorando = false;
unsigned int paso = 0;
bool usuarioEscribio = false;
bool enMarcha = false;

// Telemetria
unsigned int secuencia = 0;
Pose poseTel;               // pose al medir
Distancias distTel;
unsigned long tUltimoEnvio = 0;

void mandarLineaTelemetria() {
  Serial.print(F("T,"));
  Serial.print(secuencia);
  Serial.print(',');
  Serial.print(poseTel.x);
  Serial.print(',');
  Serial.print(poseTel.y);
  Serial.print(',');
  Serial.print((int)poseTel.dir);
  Serial.print(',');
  Serial.print(distTel.frente, 1);
  Serial.print(',');
  Serial.print(distTel.izquierda, 1);
  Serial.print(',');
  Serial.println(distTel.derecha, 1);
  tUltimoEnvio = millis();
}

// Justo despues de observar(), antes de mover
void enviarTelemetria(const Distancias &d) {
  secuencia++;
  poseTel = robot;
  distTel = d;
  mandarLineaTelemetria();
}

void latidoTelemetria() {
  if (secuencia > 0 && millis() - tUltimoEnvio >= LATIDO_TELEMETRIA_MS) mandarLineaTelemetria();
}

// Filas que cambiaron: M,y,????..#..
void enviarFilasMapa() {
  for (int y = 0; y < MAPA_N; y++) {
    if (!(filasCambiadas & (1UL << y))) continue;
    Serial.print(F("M,"));
    Serial.print(y);
    Serial.print(',');
    for (int x = 0; x < MAPA_N; x++) Serial.print(simboloCelda(evidencia[y][x]));
    Serial.println();
  }
  filasCambiadas = 0;
}

// N,celdas,cm_celda,largo,ancho
void enviarInfoMapa() {
  Serial.print(F("N,"));
  Serial.print(MAPA_N);
  Serial.print(',');
  Serial.print(CELDA_CM, 1);
  Serial.print(',');
  Serial.print(ROBOT_LARGO_CM, 1);
  Serial.print(',');
  Serial.println(ROBOT_ANCHO_CM, 1);
}

Distancias observarYEnviar() {
  Distancias d = observar();
  enviarTelemetria(d);
  enviarFilasMapa();
  return d;
}

// EEPROM: [0]=0xB5 [1]=version [2]=x [3]=y [4]=dir [5,6]=paso [7]=MAPA_N [8..]=evidencia
const int EE_MAPA = 8;

void guardarMapa() {
  EEPROM.update(0, 0xB5);
  EEPROM.update(1, 2);
  EEPROM.update(7, MAPA_N);
  EEPROM.update(2, robot.x);
  EEPROM.update(3, robot.y);
  EEPROM.update(4, (uint8_t)robot.dir);
  EEPROM.update(5, paso & 0xFF);
  EEPROM.update(6, paso >> 8);
  for (int y = 0; y < MAPA_N; y++)
    for (int x = 0; x < MAPA_N; x++) EEPROM.update(EE_MAPA + y * MAPA_N + x, (uint8_t)evidencia[y][x]);
}

bool cargarMapa() {
  if (EEPROM.read(0) != 0xB5 || EEPROM.read(1) != 2 || EEPROM.read(7) != MAPA_N) return false;
  robot.x = EEPROM.read(2);
  robot.y = EEPROM.read(3);
  robot.dir = (Direccion)(EEPROM.read(4) & 3);
  paso = EEPROM.read(5) | (EEPROM.read(6) << 8);
  for (int y = 0; y < MAPA_N; y++)
    for (int x = 0; x < MAPA_N; x++) evidencia[y][x] = (int8_t)EEPROM.read(EE_MAPA + y * MAPA_N + x);
  return true;
}

void observarEImprimir() {
  Distancias d = observarYEnviar();
  imprimirObservacion(paso, d);
#if IMPRIMIR_MAPA
  imprimirMapa();
#endif
  guardarMapa();
}

void detenerExploracion(const __FlashStringHelper *motivo) {
  explorando = false;
  if (enMarcha) {
    avanceFrenar();
    enMarcha = false;
  }
  motores_detener();
  Serial.print(F("# Exploracion detenida: "));
  Serial.println(motivo);
#if IMPRIMIR_MAPA
  imprimirMapa();
#endif
  guardarMapa();
}

#if MOVIMIENTO_CONTINUO
// Igual que la B; en cada centro de celda tambien manda telemetria y filas
void terminarMarcha() {
  avanceFrenar();
  enMarcha = false;
#if IMPRIMIR_MAPA
  imprimirMapa();
#endif
  guardarMapa();
  if (paso >= MAX_PASOS) detenerExploracion(F("se alcanzo MAX_PASOS"));
}

void pasoEnMarcha() {
  EventoAvance ev = avanceActualizar();
  if (ev == AV_SIGUE) return;

  if (ev == AV_OBSTACULO) {
    bool contar = avanceFraccionCelda() >= 0.5;
    Serial.print(F("# ALTO: algo al frente a "));
    Serial.print(avanceUltimoFrente(), 1);
    Serial.println(contar ? F(" cm (cuenta la celda)") : F(" cm (no cuenta la celda)"));
    if (contar) {
      avanzarPose();
      registrarVisita();
      paso++;
    }
    terminarMarcha();
    return;
  }

  // AV_CELDA
  avanzarPose();
  paso++;
  Distancias d = registrarObservacion(lecturasEnMarcha());
  enviarTelemetria(d);
  enviarFilasMapa();
  imprimirObservacion(paso, d);
  if (paso >= MAX_PASOS) {
    terminarMarcha();
    return;
  }
  Accion a = elegirAccion(d);
  if (a == ACC_ADELANTE) return;
  Serial.print(F("# frena para decidir (en marcha eligio: "));
  Serial.print(nombreAccion(a));
  Serial.println(')');
  terminarMarcha();
}

void pasoExploracion() {
  if (enMarcha) {
    pasoEnMarcha();
    return;
  }
  Distancias d = observarYEnviar();
  imprimirObservacion(paso, d);
  Accion a = elegirAccion(d);
  Serial.print(F("# decision: "));
  Serial.println(nombreAccion(a));
#if IMPRIMIR_MAPA
  imprimirMapa();
#endif
  guardarMapa();

  if (a == ACC_NINGUNA) {
    detenerExploracion(F("no hay celda vecina libre"));
    return;
  }
  if (paso > 4 && contarFrontera() == 0) {
    detenerExploracion(F("ya no quedan celdas libres junto a zonas desconocidas"));
    return;
  }
  if (a == ACC_ADELANTE) {
    Serial.println(F("# en marcha..."));
    avanceIniciar();
    enMarcha = true;
    return;
  }
  ejecutarAccion(a);
  paso++;
  if (paso >= MAX_PASOS) detenerExploracion(F("se alcanzo MAX_PASOS"));
}

#else
void pasoExploracion() {
  Distancias d = observarYEnviar();
  imprimirObservacion(paso, d);
  Accion a = elegirAccion(d);
  Serial.print(F("# decision: "));
  Serial.println(nombreAccion(a));
#if IMPRIMIR_MAPA
  imprimirMapa();
#endif
  guardarMapa();

  if (a == ACC_NINGUNA) {
    detenerExploracion(F("no hay celda vecina libre"));
    return;
  }
  if (paso > 4 && contarFrontera() == 0) {
    detenerExploracion(F("ya no quedan celdas libres junto a zonas desconocidas"));
    return;
  }
  ejecutarAccion(a);
  paso++;
  if (paso >= MAX_PASOS) detenerExploracion(F("se alcanzo MAX_PASOS"));
}
#endif

void movimientoManual(Accion a) {
  if (explorando) return;
  if (a == ACC_ADELANTE) {
    float f = medirDistancia(TRIG_F, ECHO_F);
    if (lecturaValida(f) && f < DIST_LIBRE_PASO_CM) {
      Serial.print(F("# No avanzo: hay algo al frente a "));
      Serial.print(f, 1);
      Serial.println(F(" cm"));
      return;
    }
  }
  if (ejecutarAccion(a)) paso++;
  observarEImprimir();
}

void imprimirConfig() {
  Serial.print(F(" Celda/paso: ")); Serial.print(CELDA_CM, 0);
  Serial.print(F(" cm   Mapa: ")); Serial.print(MAPA_N); Serial.print('x'); Serial.print(MAPA_N);
  Serial.print(F(" = ")); Serial.print(MAPA_N * CELDA_CM / 100.0, 1); Serial.print(F(" m por lado   Alcance desde el inicio: ~"));
  Serial.print((MAPA_N - 1 - INICIO_X) * CELDA_CM / 100.0, 1); Serial.println(F(" m"));
  Serial.print(F(" PWM avance ")); Serial.print(VEL_AVANCE); Serial.print(F(" / giro ")); Serial.print(VEL_GIRO);
  Serial.print(F(" -> ")); Serial.print(cmPorSegundo, 1); Serial.print(F(" cm/s + ")); Serial.print(tMuertoMs, 0);
  Serial.print(F(" ms muertos -> ")); Serial.print(T_CELDA_MS);
  Serial.print(F(" ms por celda   MAX_PASOS: ")); Serial.println(MAX_PASOS);
  Serial.print(F(" Avanza si hay > ")); Serial.print(DIST_LIBRE_PASO_CM, 0);
  Serial.print(F(" cm libres; frena si aparece algo a < ")); Serial.print(DIST_ALTO_AVANCE_CM, 0); Serial.println(F(" cm"));
}

// Orden K: avanza ~1 m. K<cm>: distancia medida, corrige la velocidad.
int celdasPruebaK() {
  int n = (int)(100.0 / CELDA_CM + 0.5);
  return n < 3 ? 3 : n;
}

void calibrarK(bool hayValor, long medido) {
  // cm por celda = cmPorSegundo / 1000 * (T_CELDA_MS - tMuertoMs)
  static unsigned long tPrueba = 0;
  static unsigned long tAnt = 0;
  static float dAnt = 0;
  int n = celdasPruebaK();
  float esperado = n * CELDA_CM;
  if (!hayValor) {
    tPrueba = T_CELDA_MS;
    Serial.print(F("# Prueba K: avanzando ")); Serial.print(n); Serial.print(F(" celdas = "));
    Serial.print(esperado, 0); Serial.println(F(" cm esperados..."));
    for (int i = 0; i < n; i++) avanzarUnaCelda();
    Serial.println(F("# Midan con cinta cuanto avanzo y escriban K<cm>, por ejemplo K94"));
    return;
  }
  if (tPrueba == 0 || medido < 3) {
    Serial.println(F("# Primero manden K solo (para que avance) y luego K<cm>"));
    return;
  }
  float d = (float)medido / n;
  unsigned long tNuevo;
  if (tAnt != 0 && tAnt != tPrueba && fabs(d - dAnt) > 0.5) {
    // Dos pruebas con tiempos distintos: velocidad y tiempo muerto
    float a = (d - dAnt) / ((float)tPrueba - (float)tAnt);   // cm por ms
    float t0 = tPrueba - d / a;
    if (a > 0 && t0 >= 0 && t0 < tPrueba) { cmPorSegundo = a * 1000.0; tMuertoMs = t0; }
    else cmPorSegundo = d * 1000.0 / (tPrueba - tMuertoMs);
  } else {
    cmPorSegundo = d * 1000.0 / max(50.0, (float)tPrueba - tMuertoMs);
  }
  tAnt = tPrueba;
  dAnt = d;
  recalcularTiempoCelda();
  // Maximo x1.6 por intento
  tNuevo = constrain(T_CELDA_MS, (unsigned long)(tPrueba * 0.6), (unsigned long)(tPrueba * 1.6));
  if (tNuevo != T_CELDA_MS) {
    T_CELDA_MS = tNuevo;
    cmPorSegundo = CELDA_CM * 1000.0 / max(50.0, (float)T_CELDA_MS - tMuertoMs);
  }
  tPrueba = 0;
  Serial.print(F("# Avanzo ")); Serial.print(d, 1); Serial.print(F(" cm por celda. Ahora: "));
  Serial.print(T_CELDA_MS); Serial.println(F(" ms por celda. Repitan K hasta que salga ~1 m."));
  Serial.print(F("# Para no perderlo al apagar, en Config.h: CM_POR_SEGUNDO "));
  Serial.print(cmPorSegundo, 1); Serial.print(F("  T_MUERTO_MS ")); Serial.print(tMuertoMs, 0);
  Serial.print(F("  VEL_CALIBRACION ")); Serial.println(VEL_AVANCE);
}

void imprimirAyuda() {
  Serial.println(F("=== PRACTICA C: mapa en reticula + telemetria WiFi (Config.h) ==="));
  imprimirConfig();
  Serial.println(F(" G explorar  S detener  M medir  F avanzar  L/R girar  B media vuelta"));
  Serial.println(F(" Z borrar mapa  I imprimir  C cargar de EEPROM  E crudas/filtradas  O orientaciones"));
  Serial.println(F(" K calibrar avance (K y luego K<cm>)  Q<ms> giro 90  V<pwm> velocidad  A<pwm> ajuste der  W0/W1 rumbo"));
  Serial.print(F(" Actual: celda=")); Serial.print(T_CELDA_MS); Serial.print(F("ms"));
  Serial.print(F(" Q=")); Serial.print(T_GIRO90_MS);
  Serial.print(F(" V=")); Serial.print(VEL_AVANCE);
  Serial.print(F(" A=")); Serial.print(AJUSTE_DER);
  Serial.print(F(" W=")); Serial.println(corregirConPared ? 1 : 0);
  Serial.println(F(" Simbolos: ? desconocido   . libre   # ocupado   ^ > v < robot (norte arriba)"));
}

void pruebaOrientaciones() {
  // Etapa B4
  Serial.print(F("# robot.dir=")); Serial.print(nombreDir(robot.dir));
  Serial.print(F("  frente->")); Serial.print(nombreDir(dirFrente(robot.dir)));
  Serial.print(F("  izquierda->")); Serial.print(nombreDir(dirIzquierda(robot.dir)));
  Serial.print(F("  derecha->")); Serial.println(nombreDir(dirDerecha(robot.dir)));
}

void lecturasCrudas() {
  // Etapa B3
  for (int i = 0; i < 5; i++) {
    Distancias c = leerTresSensores();
    Serial.print(F("# crudo  F=")); Serial.print(c.frente, 1);
    Serial.print(F(" I=")); Serial.print(c.izquierda, 1);
    Serial.print(F(" D=")); Serial.println(c.derecha, 1);
  }
  Distancias f = leerTresFiltradoBloque(RONDAS_FILTRO);
  Serial.print(F("# filtrado F=")); Serial.print(f.frente, 1);
  Serial.print(F(" I=")); Serial.print(f.izquierda, 1);
  Serial.print(F(" D=")); Serial.println(f.derecha, 1);
}

void procesarComando(char *s) {
  while (*s == ' ' || *s == '%') s++;
  char c = toupper(s[0]);
  // El ESP32 manda I solo al arrancar: no cuenta como "el usuario escribio"
  // (si contara, cancelaria ARRANQUE_AUTOMATICO_MS)
  if (c != 'I') usuarioEscribio = true;
  bool hayValor = s[1] != '\0' && s[1] != '#';
  long v = atol(s + 1);

  switch (c) {
    case 'G':
      if (!explorando) {
        explorando = true;
        Serial.println(F("# Exploracion automatica INICIADA (S para detener)"));
      }
      break;
    case 'S':
      if (explorando) detenerExploracion(F("orden del usuario"));
      else motores_detener();
      break;
    case 'M': if (!explorando) observarEImprimir(); break;
    case 'F': movimientoManual(ACC_ADELANTE); break;
    case 'L': movimientoManual(ACC_IZQUIERDA); break;
    case 'R': movimientoManual(ACC_DERECHA); break;
    case 'B': movimientoManual(ACC_ATRAS); break;
    case 'Z':
      if (!explorando) {
        inicializarMapa();
        paso = 0;
        guardarMapa();
        Serial.println(F("Z"));
        enviarInfoMapa();
        enviarFilasMapa();
        Serial.println(F("# Mapa borrado. Pose en el centro mirando al NORTE"));
        imprimirMapa();
      }
      break;
    case 'I':
      // Ademas del texto, manda N y TODAS las filas: si el ESP32 se reinicio
      // (bajo voltaje con los motores) perdio el mapa y asi lo recupera.
      imprimirMapa();
      enviarInfoMapa();
      filasCambiadas = 0xFFFFFFFFUL;
      enviarFilasMapa();
      break;
    case 'C':
      if (!explorando) {
        if (cargarMapa()) {
          Serial.println(F("# Mapa cargado de EEPROM"));
          imprimirMapa();
          filasCambiadas = 0xFFFFFFFFUL;
          enviarFilasMapa();
        }
        else Serial.println(F("# No hay mapa guardado"));
      }
      break;
    case 'E': if (!explorando) lecturasCrudas(); break;
    case 'O': pruebaOrientaciones(); break;
    case 'K': if (!explorando) calibrarK(hayValor, v); break;
    case 'P':
      if (hayValor) { T_CELDA_MS = constrain(v, 50, 5000); cmPorSegundo = CELDA_CM * 1000.0 / max(50.0, (float)T_CELDA_MS - tMuertoMs); }
      imprimirAyuda();
      break;
    case 'Q':
      if (hayValor) {
        T_GIRO90_MS = constrain(v, 50, 5000);
        Serial.print(F("# Para no perderlo, en Config.h: T_GIRO90_MS_INICIAL ")); Serial.print(T_GIRO90_MS);
        Serial.print(F("  VEL_GIRO_CALIBRACION ")); Serial.println(VEL_GIRO);
      }
      imprimirAyuda();
      break;
    case 'V':
      if (hayValor) {
        cambiarVelocidad(v, v);
        Serial.println(F("# Velocidad cambiada; tiempos de celda y giro reajustados (estimado: revisen con K y Q)."));
      }
      imprimirAyuda();
      break;
    case 'A': if (hayValor) AJUSTE_DER = constrain(v, -100, 100); imprimirAyuda(); break;
    case 'W': if (hayValor) corregirConPared = (v != 0); imprimirAyuda(); break;
    case 'H': case '?': imprimirAyuda(); break;
    default: break;
  }
}

// Acepta "F\n" o "%F#"
void leerComandos() {
  static char buf[16];
  static uint8_t n = 0;
  while (Serial.available()) {
    char c = Serial.read();
    if (c == '%') {
      n = 0;
    } else if (c == '\n' || c == '\r' || c == '#') {
      if (n > 0) {
        buf[n] = '\0';
        n = 0;
        procesarComando(buf);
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
  inicializarMapa();
  delay(300);
  imprimirAyuda();
  Serial.println(F("Z"));
  enviarInfoMapa();
  enviarFilasMapa();
  Serial.println(F("# Coloquen el robot en el punto de inicio mirando al 'norte' del mapa."));
  Serial.println(F("# Desde la PC: g = explorar, m = medir, flechas = mover una celda."));
}

void loop() {
  leerComandos();
  latidoTelemetria();

#if ARRANQUE_AUTOMATICO_MS > 0
  static bool autoHecho = false;
  if (!autoHecho && (usuarioEscribio || millis() > ARRANQUE_AUTOMATICO_MS)) {
    autoHecho = true;
    if (!usuarioEscribio) explorando = true;
  }
#endif

  if (explorando) {
    pasoExploracion();
    // Pausa solo con el robot quieto
    unsigned long t0 = millis();
    while (explorando && !enMarcha && millis() - t0 < PAUSA_ENTRE_PASOS_MS) {
      leerComandos();
      latidoTelemetria();
    }
  }
}
