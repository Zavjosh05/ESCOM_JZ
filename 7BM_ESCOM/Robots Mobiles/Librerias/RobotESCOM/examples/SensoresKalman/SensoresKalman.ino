// SensoresKalman - compara lectura cruda, mediana movil y Kalman 1D en los
// tres HC-SR04. Abrir Herramientas > Serial Plotter a 115200.
//
// Sirve tambien para medir R de cada sensor: robot quieto frente a una pared,
// la varianza de la columna "crudo" es sigma_sensor^2.
#include <RobotESCOM.h>

FiltroMediana mediana[SONAR_N];
Kalman1D kalman[SONAR_N] = {Kalman1D(1.5, 10.0), Kalman1D(1.5, 10.0), Kalman1D(1.5, 10.0)};
const char *nombre[SONAR_N] = {"F", "I", "D"};

unsigned long tAnterior;

void setup() {
  Serial.begin(115200);
  sensores_init();
  tAnterior = millis();
}

void loop() {
  Distancias crudo = leerTresSensores();
  float z[SONAR_N] = {crudo.frente, crudo.izquierda, crudo.derecha};

  unsigned long ahora = millis();
  float dt = (ahora - tAnterior) / 1000.0;
  tAnterior = ahora;

  for (uint8_t s = 0; s < SONAR_N; s++) {
    float med = mediana[s].agregar(z[s]);
    float kf = kalman[s].actualizar(z[s], dt);
    Serial.print(nombre[s]); Serial.print(F("_crudo:"));   Serial.print(z[s]);
    Serial.print(' ');
    Serial.print(nombre[s]); Serial.print(F("_mediana:")); Serial.print(med);
    Serial.print(' ');
    Serial.print(nombre[s]); Serial.print(F("_kalman:"));  Serial.print(kf);
    Serial.print(s + 1 < SONAR_N ? ' ' : '\n');
  }
}
