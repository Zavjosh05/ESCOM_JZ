// Calibracion_R - lecturas CRUDAS de los HC-SR04 para estimar R (inciso A).
//
// Apunte p. 14: robot inmovil frente a una pared plana, 30 a 50 muestras
// validas por sensor a 2 o 3 distancias conocidas (20, 40, 60 cm). Se
// registran los datos crudos (no promediados). R = varianza; el sesgo
// (media - regla) se reporta aparte.
//
// Uso (Monitor Serie a 115200, "Nueva linea"):
//   d20   distancia medida con regla (solo es una etiqueta para el CSV)
//   sF    sensor a calibrar: F, I, D o T (los tres por turnos)
//   n50   muestras validas por sensor
//   g     empezar   |   x  detener   |   ?  ayuda
// Copiar todo lo impreso a un .csv (o usar analizar_R.py --puerto COMx) y
// procesarlo con 3_PC/analizar_R.py.
//
// Libreria: RobotESCOM >= 1.1 (Librerias/RobotESCOM, ver su README).
#include <RobotESCOM.h>

SonarPorTurnos turnos(PAUSA_ENTRE_SENSORES_MS, 3.0, 200.0);

float distRef = 20.0;
int sensorSel = -1;            // -1 = todos por turnos
unsigned int nObjetivo = 50;
bool capturando = false;

// Estadistica en linea (Welford) por sensor
unsigned int nVal[SONAR_N], nInv[SONAR_N];
double media[SONAR_N], m2[SONAR_N];

const char LETRA[SONAR_N] = {'F', 'I', 'D'};

void ayuda() {
  Serial.println(F("# Calibracion_R  (RobotESCOM v" ROBOTESCOM_VERSION ")"));
  Serial.println(F("# d<cm> distancia de regla | s<F|I|D|T> sensor | n<N> muestras | g empezar | x detener"));
  Serial.print(F("# actual: d=")); Serial.print(distRef);
  Serial.print(F(" sensor=")); Serial.print(sensorSel < 0 ? 'T' : LETRA[sensorSel]);
  Serial.print(F(" n=")); Serial.println(nObjetivo);
}

bool completo() {
  for (uint8_t s = 0; s < SONAR_N; s++) {
    if (sensorSel >= 0 && s != sensorSel) continue;
    // Tope de intentos: si un sensor no da eco no se queda colgado
    if (nVal[s] < nObjetivo && nVal[s] + nInv[s] < 3 * nObjetivo) return false;
  }
  return true;
}

void resumen() {
  for (uint8_t s = 0; s < SONAR_N; s++) {
    if (sensorSel >= 0 && s != sensorSel) continue;
    double var = nVal[s] > 1 ? m2[s] / (nVal[s] - 1) : 0;
    Serial.print(F("# RESUMEN sensor=")); Serial.print(LETRA[s]);
    Serial.print(F(" d_ref=")); Serial.print(distRef, 1);
    Serial.print(F(" validas=")); Serial.print(nVal[s]);
    Serial.print(F(" invalidas=")); Serial.print(nInv[s]);
    Serial.print(F(" media=")); Serial.print(media[s], 2);
    Serial.print(F(" sesgo=")); Serial.print(media[s] - distRef, 2);
    Serial.print(F(" desv=")); Serial.print(sqrt(var), 3);
    Serial.print(F(" R=")); Serial.println(var, 3);
  }
}

void empezar() {
  for (uint8_t s = 0; s < SONAR_N; s++) { nVal[s] = nInv[s] = 0; media[s] = m2[s] = 0; }
  turnos.soloSensor(sensorSel);
  Serial.println(F("t_ms,sensor,eco_us,z_cm,valida,d_ref"));
  capturando = true;
}

void leerOrden() {
  static char buf[16];
  static uint8_t n = 0;
  while (Serial.available()) {
    char c = Serial.read();
    if (c != '\n' && c != '\r') {
      if (n < sizeof(buf) - 1) buf[n++] = c;
      continue;
    }
    if (!n) continue;
    buf[n] = 0;
    n = 0;
    char o = toupper(buf[0]);
    if (o == 'D') distRef = atof(buf + 1);
    else if (o == 'N') nObjetivo = constrain(atoi(buf + 1), 5, 500);
    else if (o == 'S') {
      char l = toupper(buf[1]);
      sensorSel = l == 'F' ? SONAR_FRENTE : l == 'I' ? SONAR_IZQUIERDA : l == 'D' ? SONAR_DERECHA : -1;
    } else if (o == 'G') { empezar(); continue; }
    else if (o == 'X') { if (capturando) { capturando = false; resumen(); } continue; }
    ayuda();
  }
}

void setup() {
  Serial.begin(115200);
  motores_init();        // motores apagados: el robot debe estar inmovil
  sensores_init();
  ayuda();
}

void loop() {
  leerOrden();
  if (!capturando) return;

  MuestraSonar m;
  if (!turnos.actualizar(m)) return;
  uint8_t s = m.sensor;
  if (sensorSel >= 0 && s != sensorSel) return;
  if (nVal[s] >= nObjetivo) return;             // este ya termino; los otros siguen

  Serial.print(m.t_ms); Serial.print(',');
  Serial.print(LETRA[s]); Serial.print(',');
  Serial.print(m.eco_us); Serial.print(',');
  Serial.print(m.z, 2); Serial.print(',');
  Serial.print(m.valida ? 1 : 0); Serial.print(',');
  Serial.println(distRef, 1);

  if (m.valida) {
    nVal[s]++;
    double delta = m.z - media[s];
    media[s] += delta / nVal[s];
    m2[s] += delta * (m.z - media[s]);
  } else {
    nInv[s]++;
  }
  if (completo()) {
    capturando = false;
    resumen();
  }
}
