// PruebaMotores - recorre los movimientos basicos de la libreria RobotESCOM.
// (Es la antigua p1_a de Motores.cpp, ahora como ejemplo.)
//
// Subir con el ESP32-CAM desconectado (comparte D0/D1) y el robot levantado
// o en el piso con espacio.
#include <RobotESCOM.h>

const uint8_t VEL = 120;
const unsigned long TIEMPO_MS = 1000;

void setup() {
  Serial.begin(115200);
  Serial.print(F("RobotESCOM v"));
  Serial.println(robot_version());

  motores_init();          // pines del kit (D2/D5 izq, D4/D6 der)
  // Para otros pines:  PinesMotores p; p.dirIzq = 7; motores_init(p);
  delay(3000);
}

void loop() {
  Serial.println(F("adelante"));             motores_adelante(VEL);      delay(TIEMPO_MS);
  Serial.println(F("atras"));                motores_atras(VEL);         delay(TIEMPO_MS);
  Serial.println(F("curva adelante der"));   motores_curva(VEL, 50);     delay(TIEMPO_MS);
  Serial.println(F("curva atras izq"));      motores_curva(-VEL, -50);   delay(TIEMPO_MS);
  Serial.println(F("giro der sobre eje"));   motores_girarDerecha(VEL);  delay(TIEMPO_MS);
  Serial.println(F("giro izq sobre eje"));   motores_girarIzquierda(VEL);delay(TIEMPO_MS);
  Serial.println(F("adelante + frenar"));    motores_adelante(VEL);      delay(TIEMPO_MS);
  motores_frenar(255);
  delay(3000);
}
