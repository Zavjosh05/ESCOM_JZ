// Calibracion del robot para las practicas B y C
// Se mueve igual que la practica B (rampa, freno y espera).
// Por WiFi: http://<IP>:82/calibrar con el ESP32 de la practica C.
// Por USB: Monitor Serie 115200, nueva linea. ALTO, S o X detienen.
//   1 sensores  2 recto  3 velocidad  4 giro (4I izquierda)
//   5 comprobar 3 celdas  6 freno  7 valores para Config.h
//   V<pwm> avance  G<pwm> giro  A<pwm> rueda derecha  D<cm> alto (prueba 6)

#include "Motores.h"
#include "Sensores.h"

// Valores actuales de Config.h (el freno debe ser el mismo)
#define CELDA_CM 30.0
#define VELOCIDAD_AVANCE 120
#define VELOCIDAD_GIRO 120
#define FRENO_MS 255
#define FRENO_PWM 255
#define FRENO_GIRO_MS 0
#define FRENO_GIRO_PWM 120
#define CM_POR_SEGUNDO_INICIAL 45.3
#define T_MUERTO_MS_INICIAL 116
#define T_GIRO90_MS_INICIAL 540
#define AJUSTE_DER_INICIAL 5
#define DIST_ALTO_INICIAL 12.0

// Igual que Movimiento.cpp
const unsigned long RAMPA_MS = 120;
const unsigned long ASENTAR_MS = 200;
const unsigned long T_CORTO_MS = 800;   // prueba 3, recorrido 1
const unsigned long T_LARGO_MS = 2500;  // prueba 3, recorrido 2

int velAvance = VELOCIDAD_AVANCE;
int velGiro = VELOCIDAD_GIRO;
int ajusteDer = AJUSTE_DER_INICIAL;
float cmPorSegundo = CM_POR_SEGUNDO_INICIAL;
float tMuertoMs = T_MUERTO_MS_INICIAL;
unsigned long tGiro90 = T_GIRO90_MS_INICIAL;
float distAlto = DIST_ALTO_INICIAL;
float altoSugerido = DIST_ALTO_INICIAL;
bool velocidadMedida = false, giroMedido = false, frenoMedido = false;

// Movimientos
void avanceDiferencial(int vi, int vd) {
  motores_diferencial(constrain(vi, 0, 255), constrain(vd + ajusteDer, 0, 255));
}

void frenarCon(int velIzq, int velDer, unsigned int ms, int pwm) {
  int mag = max(abs(velIzq), abs(velDer));
  if (ms > 0 && mag > 0) {
    int ci = (velIzq > 0) ? -pwm : (velIzq < 0) ? pwm : 0;
    int cd = (velDer > 0) ? -pwm : (velDer < 0) ? pwm : 0;
    motores_diferencial(ci, cd);
    delay((unsigned long)ms * mag / 255);
  }
  motores_detener();
}

void frenar(int velIzq, int velDer) { frenarCon(velIzq, velDer, FRENO_MS, FRENO_PWM); }

int velRampa(int vel, unsigned long t) {
  if (t >= RAMPA_MS) return vel;
  return MOTOR_PWM_MINIMO + (long)(vel - MOTOR_PWM_MINIMO) * t / RAMPA_MS;
}

// S o X recibida durante un movimiento
bool altoPedido() {
  bool alto = false;
  while (Serial.available()) {
    char c = toupper(Serial.read());
    if (c == 'S' || c == 'X') alto = true;
  }
  if (alto) Serial.println(F("** ALTO: movimiento detenido **"));
  return alto;
}

// Avanza recto 'ms' y frena. false si se detuvo con ALTO.
bool avanzarDurante(unsigned long ms) {
  unsigned long t0 = millis(), t;
  int v = 0;
  bool completo = true;
  while ((t = millis() - t0) < ms) {
    v = velRampa(velAvance, t);
    avanceDiferencial(v, v);
    if (altoPedido()) {
      completo = false;
      break;
    }
    delay(5);
  }
  frenar(v, v);
  delay(ASENTAR_MS);
  return completo;
}

bool girar90(bool derecha) {
  unsigned long t0 = millis(), t;
  int v = 0;
  bool completo = true;
  while ((t = millis() - t0) < tGiro90) {
    v = velRampa(velGiro, t);
    if (derecha) motores_girarDerecha(v);
    else motores_girarIzquierda(v);
    if (altoPedido()) {
      completo = false;
      break;
    }
    delay(5);
  }
  if (derecha) frenarCon(v, -v, FRENO_GIRO_MS, FRENO_GIRO_PWM);
  else frenarCon(-v, v, FRENO_GIRO_MS, FRENO_GIRO_PWM);
  delay(ASENTAR_MS);
  return completo;
}

// ms para avanzar 'cm'
unsigned long tiempoPara(float cm) {
  return (unsigned long)(tMuertoMs + cm * 1000.0 / cmPorSegundo + 0.5);
}

// Lee una linea ("texto\n" o "%texto#"). vaciaVale: un Enter solo cuenta.
String leerLinea(bool vaciaVale = false) {
  String s = "";
  while (true) {
    if (Serial.available()) {
      char c = Serial.read();
      if (c == '\r') continue;
      if (c == '%') {
        s = "";
        continue;
      }
      if (c == '\n' || c == '#') {
        if (s.length() > 0 || vaciaVale) break;
      } else {
        s += c;
      }
    }
  }
  s.trim();
  return s;
}

// false si se cancela con X
bool pedirNumero(const __FlashStringHelper *pregunta, float &valor) {
  while (true) {
    Serial.print(pregunta);
    Serial.println(F(" (X = cancelar):"));
    String s = leerLinea();
    Serial.print(F("   -> "));
    Serial.println(s);
    if (s.equalsIgnoreCase("x")) return false;
    char *fin;
    double v = strtod(s.c_str(), &fin);
    if (fin != s.c_str()) {
      valor = v;
      return true;
    }
    Serial.println(F("   No es un numero, otra vez."));
  }
}

bool esperarListo(const __FlashStringHelper *msg) {
  Serial.print(msg);
  Serial.println(F("  -> Enter para empezar (X = cancelar)"));
  while (Serial.available()) Serial.read();
  String s = leerLinea(true);
  if (s.equalsIgnoreCase("x") || s.equalsIgnoreCase("s")) {
    Serial.println(F("Cancelado."));
    return false;
  }
  for (int i = 3; i > 0; i--) {
    Serial.print(i);
    Serial.println(F("..."));
    for (int k = 0; k < 10; k++) {
      if (altoPedido()) return false;
      delay(100);
    }
  }
  Serial.println(F("ya"));
  return true;
}

void imprimirDist(float d) {
  if (lecturaValida(d)) {
    if (d < 100) Serial.print(' ');
    if (d < 10) Serial.print(' ');
    Serial.print(d, 1);
  } else {
    Serial.print(F("  ---"));
  }
}

// Pruebas
void pruebaSensores() {
  Serial.println(F("\n== 1. SENSORES EN VIVO (cualquier tecla + Enter para salir) =="));
  Serial.println(F("Pongan la mano frente a cada sensor: debe cambiar SOLO esa columna."));
  Serial.println(F("--- = sin eco (nada en ~4 m, o la superficie no regresa el sonido)"));
  while (Serial.available()) Serial.read();
  unsigned long t0 = millis();
  while (!Serial.available() && millis() - t0 < 30000) {
    Distancias d = leerTresSensores();
    Serial.print(F("FRENTE ")); imprimirDist(d.frente);
    Serial.print(F("   IZQUIERDA ")); imprimirDist(d.izquierda);
    Serial.print(F("   DERECHA ")); imprimirDist(d.derecha);
    Serial.println(F(" cm"));
    delay(150);
  }
  while (Serial.available()) Serial.read();
}

void pruebaRecto() {
  Serial.println(F("\n== 2. RECTO =="));
  Serial.println(F("Pongan el robot sobre una linea del piso (junta de losetas)."));
  if (!esperarListo(F("Va a avanzar 2.5 s sin correccion."))) return;
  if (!avanzarDurante(2500)) return;
  Serial.println(F("Si se fue a la IZQUIERDA: la rueda derecha va mas rapido -> escriban A-5"));
  Serial.println(F("Si se fue a la DERECHA:   la rueda derecha va mas lento  -> escriban A5"));
  Serial.println(F("Repitan 2 hasta que se desvie poco (unos cm en 1 m es normal)."));
  Serial.print(F("Ajuste actual A = ")); Serial.println(ajusteDer);
}

void pruebaVelocidad() {
  Serial.println(F("\n== 3. VELOCIDAD (dos recorridos) =="));
  Serial.println(F("Marquen en el piso donde queda la PUNTA del robot. Despues de cada"));
  Serial.println(F("recorrido midan, con la cinta, cuanto avanzo esa punta."));
  float d1, d2;
  if (!esperarListo(F("Recorrido 1: corto (0.8 s)."))) return;
  if (!avanzarDurante(T_CORTO_MS)) return;
  if (!pedirNumero(F("cm que avanzo en el recorrido 1"), d1)) return;
  Serial.println(F("Regresen el robot a la marca."));
  if (!esperarListo(F("Recorrido 2: largo (2.5 s, ~1 m)."))) return;
  if (!avanzarDurante(T_LARGO_MS)) return;
  if (!pedirNumero(F("cm que avanzo en el recorrido 2"), d2)) return;

  // cm = v * (t - tMuerto); dos puntos dan v y tMuerto
  if (d2 <= d1 + 5) {
    Serial.println(F("El recorrido 2 debe ser bastante mas largo que el 1. Revisen y repitan 3."));
    return;
  }
  float v = (d2 - d1) * 1000.0 / (T_LARGO_MS - T_CORTO_MS);
  float tm = T_CORTO_MS - d1 * 1000.0 / v;
  Serial.print(F("\nVelocidad en marcha: ")); Serial.print(v, 1); Serial.println(F(" cm/s"));
  Serial.print(F("Tiempo que se pierde al arrancar y frenar: ")); Serial.print(tm, 0); Serial.println(F(" ms"));
  if (tm < -300 || tm > 800) {
    Serial.println(F("OJO: ese tiempo perdido es raro. Revisen las medidas y repitan 3."));
  }
  cmPorSegundo = v;
  tMuertoMs = tm;
  velocidadMedida = true;
  Serial.print(F("Una celda de ")); Serial.print(CELDA_CM, 0); Serial.print(F(" cm = "));
  Serial.print(tiempoPara(CELDA_CM)); Serial.println(F(" ms de motores. Comprueben con 5."));
}

void pruebaGiro(bool derecha) {
  Serial.println(F("\n== 4. GIRO DE 90 GRADOS =="));
  Serial.println(F("Alineen el robot con una linea del piso y fijense hacia donde mira."));
  Serial.print(F("Va a girar 4 veces 90 grados a la "));
  Serial.println(derecha ? F("DERECHA (con 4I prueban a la izquierda).") : F("IZQUIERDA."));
  Serial.print(F("Tiempo de giro actual: ")); Serial.print(tGiro90); Serial.println(F(" ms"));
  if (!esperarListo(F("Al final debe quedar mirando igual que al inicio."))) return;
  for (int i = 0; i < 4; i++) {
    if (!girar90(derecha)) return;
    delay(300);
  }
  float x;
  Serial.println(F("Si le FALTO para completar la vuelta escriban los grados en negativo (-20);"));
  Serial.println(F("si se PASO, en positivo (15). Si quedo bien, 0."));
  if (!pedirNumero(F("grados de mas (+) o de menos (-)"), x)) return;
  if (x <= -300 || x >= 300) {
    Serial.println(F("Eso es demasiado: revisen el robot y repitan."));
    return;
  }
  unsigned long nuevo = (unsigned long)(tGiro90 * 360.0 / (360.0 + x) + 0.5);
  Serial.print(F("Tiempo de giro: ")); Serial.print(tGiro90); Serial.print(F(" -> "));
  Serial.print(nuevo); Serial.println(F(" ms"));
  tGiro90 = nuevo;
  giroMedido = true;
  if (fabs(x) > 5) Serial.println(F("Repitan 4 hasta que el error sea de 5 grados o menos."));
  else Serial.println(F("Listo: el giro ya esta bien."));
}

void pruebaCeldas() {
  Serial.println(F("\n== 5. COMPROBAR: 3 CELDAS SEGUIDAS =="));
  float cm = 3 * CELDA_CM;
  Serial.print(F("Debe avanzar ")); Serial.print(cm, 0);
  Serial.print(F(" cm (")); Serial.print(tiempoPara(cm)); Serial.println(F(" ms de motores)."));
  if (!velocidadMedida) Serial.println(F("(Todavia con los valores de partida: hagan la prueba 3 primero.)"));
  if (!esperarListo(F("Marquen la punta del robot."))) return;
  if (!avanzarDurante(tiempoPara(cm))) return;
  float d;
  if (!pedirNumero(F("cm que avanzo"), d)) return;
  float err = d - cm;
  Serial.print(F("Error: ")); Serial.print(err, 1); Serial.print(F(" cm ("));
  Serial.print(100.0 * err / cm, 0); Serial.println(F(" %)."));
  if (fabs(err) <= cm * 0.05) Serial.println(F("Bien: menos del 5 %."));
  else Serial.println(F("Mas del 5 %: repitan la prueba 3 midiendo con cuidado."));
}

void pruebaFreno() {
  Serial.println(F("\n== 6. FRENO ANTE UN OBSTACULO =="));
  Serial.println(F("Pongan el robot a ~1 m de una pared o caja, mirandola de frente."));
  Serial.print(F("Va a avanzar y frenar cuando el sensor frontal lea menos de "));
  Serial.print(distAlto, 0); Serial.println(F(" cm (como en la practica B)."));
  if (!esperarListo(F("Si no ve nada, se detiene solo a los 5 s."))) return;
  unsigned long t0 = millis(), t;
  uint8_t cerca = 0;
  float detecto = SIN_LECTURA;
  int v = 0;
  bool turnoFrente = true;
  while ((t = millis() - t0) < 5000) {
    v = velRampa(velAvance, t);
    avanceDiferencial(v, v);
    if (turnoFrente) {
      float f = medirSiLibre(TRIG_F, ECHO_F, 12000);
      if (lecturaValida(f) && f < distAlto) {
        if (++cerca >= 2) {
          detecto = f;
          break;
        }
      } else {
        cerca = 0;
      }
    } else {
      medirSiLibre(TRIG_I, ECHO_I, 12000);
    }
    turnoFrente = !turnoFrente;
    if (altoPedido()) {
      frenar(v, v);
      return;
    }
    delay(8);
  }
  frenar(v, v);
  delay(ASENTAR_MS + 300);
  if (!lecturaValida(detecto)) {
    Serial.println(F("No detecto nada en 5 s: revisen el sensor frontal (prueba 1)."));
    return;
  }
  Distancias q = leerTresFiltradoBloque(5);
  Serial.print(F("Detecto el obstaculo a ")); Serial.print(detecto, 1);
  Serial.print(F(" cm y quedo detenido a ")); imprimirDist(q.frente); Serial.println(F(" cm."));
  if (lecturaValida(q.frente)) {
    float recorrido = detecto - q.frente;
    if (recorrido >= 0) {
      Serial.print(F("Despues de ver el obstaculo todavia avanzo ~"));
      Serial.print(recorrido, 1); Serial.println(F(" cm (reaccion + freno)."));
    } else {
      Serial.print(F("Con el freno RETROCEDIO ~")); Serial.print(-recorrido, 1);
      Serial.println(F(" cm: el contragolpe es fuerte (pueden bajar FRENO_MS)."));
    }
    altoSugerido = 10.0 + max(recorrido, 0.0f);
    Serial.print(F("Para que se detenga a unos 10 cm: DIST_ALTO_AVANCE_CM = "));
    Serial.println(altoSugerido, 0);
    frenoMedido = true;
  }
  Serial.println(F("Para cambiar la distancia de esta prueba: D<cm> (ej. D18)."));
}

void imprimirConfig() {
  Serial.println(F("\n// ---- Para Config.h (practica B y C): REEMPLACEN estas lineas ----"));
  Serial.print(F("#define VELOCIDAD_AVANCE ")); Serial.println(velAvance);
  Serial.print(F("#define CM_POR_SEGUNDO ")); Serial.print(cmPorSegundo, 1);
  Serial.println(velocidadMedida ? F("") : F("        // SIN MEDIR (prueba 3)"));
  Serial.print(F("#define T_MUERTO_MS ")); Serial.println(tMuertoMs, 0);
  Serial.print(F("#define VEL_CALIBRACION ")); Serial.println(velAvance);
  Serial.print(F("#define VELOCIDAD_GIRO ")); Serial.println(velGiro);
  Serial.print(F("#define T_GIRO90_MS_INICIAL ")); Serial.print(tGiro90);
  Serial.println(giroMedido ? F("") : F("        // SIN MEDIR (prueba 4)"));
  Serial.print(F("#define VEL_GIRO_CALIBRACION ")); Serial.println(velGiro);
  Serial.print(F("#define AJUSTE_DER_INICIAL ")); Serial.println(ajusteDer);
  if (frenoMedido) {
    Serial.print(F("// sugerido por la prueba 6 (debe ser menor que MARGEN_FRENTE_CM):\n// #define DIST_ALTO_AVANCE_CM "));
    Serial.println(altoSugerido, 0);
  }
  Serial.println(F("// FRENO_MS, FRENO_PWM, FRENO_GIRO_MS y FRENO_GIRO_PWM: dejen los mismos con los que calibraron."));
  Serial.println(F("// Y aqui arriba, en este programa, actualicen los valores de partida."));
}

void imprimirMenu() {
  Serial.println(F("\n==== CALIBRACION DEL ROBOT (practicas B y C) ===="));
  Serial.println(F(" 1  Sensores en vivo           2  Recto (ajuste A)"));
  Serial.println(F(" 3  Velocidad (2 recorridos)   4  Giro de 90 (4I: izquierda)"));
  Serial.println(F(" 5  Comprobar 3 celdas         6  Freno ante obstaculo"));
  Serial.println(F(" 7  Imprimir valores para Config.h"));
  Serial.println(F(" V150 vel. avance  G150 vel. giro  A5/A-5 ajuste der.  D15 distancia de alto"));
  Serial.print(F(" Ahora: avance ")); Serial.print(velAvance);
  Serial.print(F("  giro ")); Serial.print(velGiro);
  Serial.print(F("  A=")); Serial.print(ajusteDer);
  Serial.print(F("  ")); Serial.print(cmPorSegundo, 1); Serial.print(F(" cm/s + "));
  Serial.print(tMuertoMs, 0); Serial.print(F(" ms  giro90=")); Serial.print(tGiro90);
  Serial.print(F(" ms  alto<")); Serial.print(distAlto, 0); Serial.println(F(" cm"));
  Serial.println(F(" Orden recomendado: 1 2 3 4 5 6 7"));
}

void setup() {
  Serial.begin(115200);
  motores_init();
  sensores_init();
  motores_detener();
  Serial.println(F("\nPor WiFi: http://robotcam.local:82/calibrar (con el ESP32 de la practica C)"));
  imprimirMenu();
}

void loop() {
  String s = leerLinea();
  char c = toupper(s[0]);
  long n = s.substring(1).toInt();
  bool hayNumero = s.length() > 1;
  switch (c) {
    case '1': pruebaSensores(); break;
    case '2': pruebaRecto(); break;
    case '3': pruebaVelocidad(); break;
    case '4': pruebaGiro(!(s.length() > 1 && toupper(s[1]) == 'I')); break;
    case '5': pruebaCeldas(); break;
    case '6': pruebaFreno(); break;
    case '7': imprimirConfig(); break;
    case 'V':
      if (hayNumero) {
        velAvance = constrain(n, MOTOR_PWM_MINIMO, 255);
        velocidadMedida = false;
        Serial.println(F("Velocidad cambiada: hagan otra vez la prueba 3 (y 6)."));
      }
      break;
    case 'G':
      if (hayNumero) {
        velGiro = constrain(n, MOTOR_PWM_MINIMO, 255);
        giroMedido = false;
        Serial.println(F("Velocidad de giro cambiada: hagan otra vez la prueba 4."));
      }
      break;
    case 'A': if (hayNumero) ajusteDer = constrain(n, -100, 100); break;
    case 'D': if (hayNumero) distAlto = constrain(n, 5, 60); break;
    default: break;
  }
  imprimirMenu();
}
