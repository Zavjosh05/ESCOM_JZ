// Practica B - mapa del salon en reticula con tres HC-SR04
// Ordenes (Monitor Serie 115200, nueva linea):
//   G explorar  S detener  M medir  F avanzar  L/R girar  B media vuelta
//   Z borrar  I imprimir  C cargar EEPROM  E crudas/filtradas  O orientaciones
//   K / K<cm> calibrar avance  Q<ms> giro  V<pwm>  A<pwm>  W0/W1  P<ms>  H ayuda

#include <EEPROM.h>
#include "Config.h"
#include "Motores.h"
#include "Sensores.h"
#include "Mapa.h"
#include "Movimiento.h"
#include "Explorador.h"

bool explorando = false;
unsigned int paso = 0;
bool usuarioEscribio = false;
bool mapaPendiente = false;   // mapa en EEPROM sin leer desde la PC
bool yaExploro = false;
bool arranqueResuelto = false;
unsigned long reanudarEn = 0;       // millis() para reanudar tras un reinicio
bool ordenFueTrama = false;         // la orden llego como %X#
bool enMarcha = false;

// EEPROM: [0]=0xB5 [1]=version [2]=x [3]=y [4]=dir [5,6]=paso [7]=MAPA_N [8..]=evidencia,
// luego pendiente, estado, orden, reinicios y un bit por celda visitada
const int EE_MAPA = 8;
const int EE_PENDIENTE = EE_MAPA + MAPA_N * MAPA_N;
const int EE_ESTADO = EE_PENDIENTE + 1;
const int EE_ORDEN = EE_PENDIENTE + 2;
const int EE_REINICIOS = EE_PENDIENTE + 3;
const int EE_VISITADAS = EE_PENDIENTE + 4;
const uint8_t EE_VERSION = 3;

// MIDIENDO o MOVIENDO al encender: el UNO se reinicio a mitad de la exploracion
enum EstadoExpl : uint8_t {
  EST_NADA = 0,
  EST_MIDIENDO = 1,
  EST_MOVIENDO = 2,
  EST_FIN_ORDEN = 10,
  EST_FIN_SIN_VECINA = 11,
  EST_FIN_FRONTERA = 12,
  EST_FIN_MAX_PASOS = 13
};

void marcarEstado(uint8_t e) { EEPROM.update(EE_ESTADO, e); }
void iniciarExploracion(const __FlashStringHelper *mensaje);

void guardarMapa() {
  EEPROM.update(0, 0xB5);
  EEPROM.update(1, EE_VERSION);
  EEPROM.update(7, MAPA_N);
  EEPROM.update(2, robot.x);
  EEPROM.update(3, robot.y);
  EEPROM.update(4, (uint8_t)robot.dir);
  EEPROM.update(5, paso & 0xFF);
  EEPROM.update(6, paso >> 8);
  for (int y = 0; y < MAPA_N; y++)
    for (int x = 0; x < MAPA_N; x++) EEPROM.update(EE_MAPA + y * MAPA_N + x, (uint8_t)evidencia[y][x]);
  for (int i = 0; i < MAPA_N * MAPA_N; i += 8) {
    uint8_t b = 0;
    for (int k = 0; k < 8 && i + k < MAPA_N * MAPA_N; k++)
      if (visitas[(i + k) / MAPA_N][(i + k) % MAPA_N] > 0) b |= (1 << k);
    EEPROM.update(EE_VISITADAS + i / 8, b);
  }
  EEPROM.update(EE_PENDIENTE, paso > 0 ? 1 : 0);
}

// En marcha solo se guarda la pose
void guardarPose() {
  EEPROM.update(2, robot.x);
  EEPROM.update(3, robot.y);
  EEPROM.update(4, (uint8_t)robot.dir);
  EEPROM.update(5, paso & 0xFF);
  EEPROM.update(6, paso >> 8);
}

void marcarRecogido() {
  if (!mapaPendiente) return;
  mapaPendiente = false;
  EEPROM.update(EE_PENDIENTE, 0);
  Serial.println(F("# Mapa marcado como recogido: el proximo encendido arranca solo."));
}

// Mano frente al sensor ~1 s y retirarla: exploracion nueva
void revisarGestoMano() {
#if ARRANQUE_CON_MANO
  static unsigned long tRevision = 0;
  static uint8_t cerca = 0;
  static bool armado = false;
  // Solo antes de la primera exploracion de este encendido
  if (yaExploro || reanudarEn) return;
  if (millis() - tRevision < 100) return;
  tRevision = millis();
  float d = medirSiLibre(TRIG_F, ECHO_F, 6000);
  if (lecturaValida(d) && d < MANO_CERCA_CM) {
    if (cerca < 255) cerca++;
    if (cerca == 10 && !armado) {
      armado = true;
      Serial.println(F("# Mano detectada: retirenla y el robot arranca en 1 s"));
    }
  } else {
    cerca = 0;
    if (armado && (!lecturaValida(d) || d > 2 * MANO_CERCA_CM)) {
      armado = false;
      delay(1000);
      if (mapaPendiente) { mapaPendiente = false; Serial.println(F("# Se empieza un mapa nuevo (el anterior se reemplaza)")); }
      inicializarMapa();
      paso = 0;
      usuarioEscribio = true;
      iniciarExploracion(F("# Exploracion automatica INICIADA con la mano (S para detener)"));
    }
  }
#endif
}

bool cargarMapa() {
  if (EEPROM.read(0) != 0xB5 || EEPROM.read(1) != EE_VERSION || EEPROM.read(7) != MAPA_N) return false;
  robot.x = EEPROM.read(2);
  robot.y = EEPROM.read(3);
  robot.dir = (Direccion)(EEPROM.read(4) & 3);
  paso = EEPROM.read(5) | (EEPROM.read(6) << 8);
  for (int y = 0; y < MAPA_N; y++)
    for (int x = 0; x < MAPA_N; x++) evidencia[y][x] = (int8_t)EEPROM.read(EE_MAPA + y * MAPA_N + x);
  for (int i = 0; i < MAPA_N * MAPA_N; i++)
    visitas[i / MAPA_N][i % MAPA_N] = (EEPROM.read(EE_VISITADAS + i / 8) >> (i % 8)) & 1;
  return true;
}

void observarEImprimir() {
  Distancias d = observar();
  imprimirObservacion(paso, d);
  imprimirMapa();
  guardarMapa();
}

void iniciarExploracion(const __FlashStringHelper *mensaje) {
  explorando = true;
  yaExploro = true;
  reanudarEn = 0;
  EEPROM.update(EE_REINICIOS, 0);
  marcarEstado(EST_MIDIENDO);
  Serial.println(mensaje);
}

void detenerExploracion(const __FlashStringHelper *motivo, uint8_t estado) {
  explorando = false;
  if (enMarcha) {
    avanceFrenar();
    enMarcha = false;
  }
  motores_detener();
  Serial.print(F("# Exploracion detenida: "));
  Serial.println(motivo);
  imprimirMapa();
  guardarMapa();
  marcarEstado(estado);
}

void imprimirComoTermino(uint8_t e, unsigned int pasoGuardado) {
  if (e == EST_NADA || e == 0xFF) return;
  Serial.print(F("# La exploracion anterior "));
  switch (e) {
    case EST_FIN_ORDEN:
      Serial.print(F("se detuvo por la orden '"));
      Serial.write(EEPROM.read(EE_ORDEN));
      Serial.println(F("' (Monitor Serie o ESP32)."));
      break;
    case EST_FIN_SIN_VECINA:
      Serial.println(F("termino: no habia celda vecina libre (el robot quedo encerrado)."));
      break;
    case EST_FIN_FRONTERA:
      Serial.println(F("termino: ya no quedaban zonas desconocidas alcanzables."));
      break;
    case EST_FIN_MAX_PASOS:
      Serial.println(F("termino: llego a MAX_PASOS (Config.h)."));
      break;
    case EST_MIDIENDO:
    case EST_MOVIENDO:
      Serial.print(F("NO termino: el UNO se REINICIO en el paso "));
      Serial.print(pasoGuardado);
      if (e == EST_MOVIENDO) Serial.println(F(" mientras los motores se movian (arranque/freno)."));
      else Serial.println(F(" mientras estaba quieto midiendo."));
      Serial.println(F("#   Si nadie conecto el USB en ese momento, fue una caida de voltaje:"));
      Serial.println(F("#   baterias bajas o el contragolpe del freno. Carguen las baterias y/o"));
      Serial.println(F("#   en Config.h bajen FRENO_PWM a 150 (o FRENO_MS 0 para probar sin freno)."));
      Serial.print(F("#   Reinicios en esta exploracion: "));
      Serial.println(EEPROM.read(EE_REINICIOS));
      break;
    default:
      Serial.println(F("no dejo registro."));
      break;
  }
}

#if MOVIMIENTO_CONTINUO
// Parado: mide y decide. En marcha: en cada centro de celda actualiza el mapa
// y vuelve a decidir; solo frena para girar o ante un obstaculo.
void terminarMarcha() {
  avanceFrenar();
  enMarcha = false;
  imprimirMapa();
  guardarMapa();
  marcarEstado(EST_MIDIENDO);
  if (paso >= MAX_PASOS) detenerExploracion(F("se alcanzo MAX_PASOS"), EST_FIN_MAX_PASOS);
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
  imprimirObservacion(paso, d);
  guardarPose();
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
  Distancias d = observar();
  imprimirObservacion(paso, d);
  Accion a = elegirAccion(d);
  Serial.print(F("# decision: "));
  Serial.println(nombreAccion(a));
  imprimirMapa();
  guardarMapa();

  if (a == ACC_NINGUNA) {
    detenerExploracion(F("no hay celda vecina libre"), EST_FIN_SIN_VECINA);
    return;
  }
  if (paso > 4 && contarFrontera() == 0) {
    detenerExploracion(F("ya no quedan celdas libres junto a zonas desconocidas"), EST_FIN_FRONTERA);
    return;
  }
  marcarEstado(EST_MOVIENDO);
  if (a == ACC_ADELANTE) {
    Serial.println(F("# en marcha..."));
    avanceIniciar();
    enMarcha = true;
    return;
  }
  ejecutarAccion(a);
  paso++;
  guardarMapa();
  marcarEstado(EST_MIDIENDO);
  if (paso >= MAX_PASOS) detenerExploracion(F("se alcanzo MAX_PASOS"), EST_FIN_MAX_PASOS);
}

#else
void pasoExploracion() {
  Distancias d = observar();
  imprimirObservacion(paso, d);
  Accion a = elegirAccion(d);
  Serial.print(F("# decision: "));
  Serial.println(nombreAccion(a));
  imprimirMapa();
  guardarMapa();

  if (a == ACC_NINGUNA) {
    detenerExploracion(F("no hay celda vecina libre"), EST_FIN_SIN_VECINA);
    return;
  }
  if (paso > 4 && contarFrontera() == 0) {
    detenerExploracion(F("ya no quedan celdas libres junto a zonas desconocidas"), EST_FIN_FRONTERA);
    return;
  }
  marcarEstado(EST_MOVIENDO);
  ejecutarAccion(a);
  paso++;
  guardarMapa();
  marcarEstado(EST_MIDIENDO);
  if (paso >= MAX_PASOS) detenerExploracion(F("se alcanzo MAX_PASOS"), EST_FIN_MAX_PASOS);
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
  Serial.println(MOVIMIENTO_CONTINUO ? F(" Movimiento CONTINUO: solo se detiene para girar o ante un obstaculo")
                                     : F(" Movimiento celda por celda: se detiene a medir en cada celda"));
#if MAPA_CRUDO
  Serial.println(F(" Mapa CRUDO: una lectura por sensor, la ultima decide cada celda (sin filtro ni evidencia)"));
#endif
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
  Serial.println(F("=== PRACTICA B: mapa en reticula (Config.h) ==="));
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
#if !ACEPTAR_TRAMAS_ESP32
  if (ordenFueTrama) {
    Serial.print(F("# Ignorada la trama %"));
    Serial.print(s);
    Serial.println(F("# (viene del ESP32-CAM; Config.h ACEPTAR_TRAMAS_ESP32)"));
    return;
  }
#endif
  usuarioEscribio = true;
  marcarRecogido();
  if (reanudarEn) {
    reanudarEn = 0;
    marcarEstado(EST_NADA);
    Serial.println(F("# No se reanuda la exploracion (llego una orden). G para explorar."));
  }
  bool hayValor = s[1] != '\0' && s[1] != '#';
  long v = atol(s + 1);

  switch (c) {
    case 'G':
      if (!explorando) iniciarExploracion(F("# Exploracion automatica INICIADA (S para detener)"));
      break;
    case 'S':
      if (explorando) {
        EEPROM.update(EE_ORDEN, c);
        if (ordenFueTrama) detenerExploracion(F("orden S que llego como %S# (del ESP32-CAM)"), EST_FIN_ORDEN);
        else detenerExploracion(F("orden S del Monitor Serie"), EST_FIN_ORDEN);
      } else {
        motores_detener();
      }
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
        Serial.println(F("# Mapa borrado. Pose = (10,10,NORTE)"));
        imprimirMapa();
      }
      break;
    case 'I': imprimirMapa(); break;
    case 'C':
      if (!explorando) {
        if (cargarMapa()) { Serial.println(F("# Mapa cargado de EEPROM")); imprimirMapa(); }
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
      ordenFueTrama = true;
    } else if (c == '\n' || c == '\r' || c == '#') {
      if (n > 0) {
        buf[n] = '\0';
        n = 0;
        procesarComando(buf);
      }
      ordenFueTrama = false;
    } else if (n < sizeof(buf) - 1) {
      buf[n++] = c;
    }
  }
}

void setup() {
  Serial.begin(115200);
  motores_init();
  sensores_init();
  delay(300);
  imprimirAyuda();

  // Al abrir el puerto USB el UNO se reinicia; se muestra el mapa guardado
  if (cargarMapa()) {
    mapaPendiente = EEPROM.read(EE_PENDIENTE) == 1;
    uint8_t e = EEPROM.read(EE_ESTADO);
    bool seCorto = (e == EST_MIDIENDO || e == EST_MOVIENDO);
    uint8_t r = EEPROM.read(EE_REINICIOS);
    if (seCorto) {
      if (r < 255) r++;
      EEPROM.update(EE_REINICIOS, r);
    }
    Serial.print(F("# Mapa guardado de la exploracion anterior (paso "));
    Serial.print(paso);
    Serial.println(F("):"));
    imprimirMapa();
    imprimirComoTermino(e, paso);

    if (seCorto) {
#if REANUDAR_TRAS_REINICIO
      if (r <= MAX_REINICIOS) {
        reanudarEn = millis() + REANUDAR_ESPERA_MS;
        if (reanudarEn == 0) reanudarEn = 1;
        arranqueResuelto = true;
        Serial.print(F("# REANUDANDO la exploracion en "));
        Serial.print(REANUDAR_ESPERA_MS / 1000);
        Serial.println(F(" s con este mapa (escriban cualquier orden para cancelar)."));
        if (e == EST_MOVIENDO) Serial.println(F("# (se corto a mitad de un movimiento: la pose puede estar corrida hasta 1 celda)"));
        return;
      }
      Serial.println(F("# Demasiados reinicios seguidos: ya no se reanuda. Revisen baterias / freno."));
#endif
      marcarEstado(EST_NADA);
    }
    Serial.println(F("# C = seguir con este mapa   Z o G = empezar uno nuevo"));
    if (mapaPendiente) {
      Serial.println(F("# Este mapa no se ha recogido: el robot NO arranca solo para no borrarlo."));
      Serial.println(F("# Escriban cualquier orden (o usen exportar_mapa.py) para marcarlo como recogido."));
    }
  }
  inicializarMapa();
  paso = 0;
  Serial.println(F("# Coloquen el robot en el punto de inicio mirando al 'norte' del mapa."));
  Serial.println(F("# M = primera medicion, G = explorar, C = recuperar el mapa anterior."));
}

void loop() {
  leerComandos();

  if (reanudarEn && (long)(millis() - reanudarEn) >= 0) {
    reanudarEn = 0;
    explorando = true;
    yaExploro = true;
    marcarEstado(EST_MIDIENDO);
    Serial.println(F("# Exploracion REANUDADA"));
  }

#if ARRANQUE_AUTOMATICO_MS > 0
  if (!arranqueResuelto && (usuarioEscribio || millis() > ARRANQUE_AUTOMATICO_MS)) {
    arranqueResuelto = true;
    if (!usuarioEscribio && !mapaPendiente) {
      iniciarExploracion(F("# Arranque automatico: explorando"));
    } else if (mapaPendiente) {
      Serial.println(F("# No arranco solo: hay un mapa sin recoger (orden G o la mano para explorar)"));
    }
  }
#endif

  if (!explorando) revisarGestoMano();

  if (explorando) {
    pasoExploracion();
    // Pausa solo con el robot quieto
    unsigned long t0 = millis();
    while (explorando && !enMarcha && millis() - t0 < PAUSA_ENTRE_PASOS_MS) leerComandos();
  }
}
