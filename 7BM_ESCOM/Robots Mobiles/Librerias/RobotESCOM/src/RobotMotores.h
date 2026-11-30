/*
 * RobotMotores.h - basada en Motores.h version "MotoresFreno" (P2).
 *
 * Pinout por defecto (kit LAFVIN):
 *   Motor A (A1/A2): DIRA -> D2   PWMA -> D5   (lado IZQUIERDO)
 *   Motor B (B1/B2): DIRB -> D4   PWMB -> D6   (lado DERECHO)
 *
 * Tabla de verdad del kit:
 *                    D2     D5      D4     D6
 *   Adelante         HIGH   0-255   LOW    0-255
 *   Atrás            LOW    0-255   HIGH   0-255
 *   Girar izquierda  LOW    0-255   LOW    0-255
 *   Girar derecha    HIGH   0-255   HIGH   0-255
 *   Alto             --     0       --     0
 *
 * El lado derecho esta cableado en espejo (avanza con DIR en LOW).
 *
 * Cambios respecto a Motores.h de la P2:
 *   - Los pines ya no son fijos: motores_init() recibe un PinesMotores
 *     (si no se pasa nada usa los del kit, igual que antes).
 *   - Se quitaron p1_a / p1_b_y_c / p1_b_y_c_alterno (eran de la practica 1).
 *   - motores_pwmMinimo() da la zona muerta configurada.
 */
#ifndef ROBOT_MOTORES_H
#define ROBOT_MOTORES_H

#include <Arduino.h>

// Pines por defecto (los del kit). Se dejan como #define para que el codigo
// de la P2 que los usaba siga compilando.
#define MOTOR_IZQ_DIR   2   // DIRA
#define MOTOR_IZQ_PWM   5   // PWMA
#define MOTOR_DER_DIR   4   // DIRB
#define MOTOR_DER_PWM   6   // PWMB
#define MOTOR_IZQ_ADELANTE  HIGH
#define MOTOR_DER_ADELANTE  LOW

#define MOTOR_VELOCIDAD_MAX 255

// Valor minimo con el que se empiezan a mover los motores (por defecto).
#define MOTOR_PWM_MINIMO 60

// Configuracion. Para cambiar algo:
//   PinesMotores p;  p.pwmMinimo = 70;  motores_init(p);
struct PinesMotores {
  uint8_t dirIzq = MOTOR_IZQ_DIR;
  uint8_t pwmIzq = MOTOR_IZQ_PWM;
  uint8_t dirDer = MOTOR_DER_DIR;
  uint8_t pwmDer = MOTOR_DER_PWM;
  uint8_t izqAdelante = MOTOR_IZQ_ADELANTE;   // nivel de DIR que hace avanzar
  uint8_t derAdelante = MOTOR_DER_ADELANTE;
  uint8_t pwmMinimo = MOTOR_PWM_MINIMO;       // zona muerta (motores_curva)
};

enum Movimiento : uint8_t {
  MOV_DETENIDO = 0,
  MOV_ADELANTE,
  MOV_ATRAS,
  MOV_GIRO_IZQUIERDA,
  MOV_GIRO_DERECHA,
  MOV_DIFERENCIAL      // velocidades independientes por lado
};

// Inicializacion (sin argumentos = pines del kit)
void motores_init(const PinesMotores &pines = PinesMotores());

// Configuracion en uso
const PinesMotores &motores_pines();
uint8_t motores_pwmMinimo();

// Movimientos básicos (continuos hasta nueva orden). velocidad: 0-255 (PWM)
void motores_adelante(uint8_t velocidad);
void motores_atras(uint8_t velocidad);
void motores_girarIzquierda(uint8_t velocidad);
void motores_girarDerecha(uint8_t velocidad);
void motores_detener();   // corta la potencia: el robot sigue rodando por inercia

// Freno activo: invierte cada lado un instante y luego se detiene.
// ms_a_tope = duración del contragolpe si venía a 255 (se reduce en
// proporción si venía más lento). Más si todavía se desliza, menos si el
// robot sale hacia atrás.
void motores_frenar(unsigned int ms_a_tope = 80);

// Ejecuta cualquiera de los movimientos básicos a partir del enum.
// MOV_DIFERENCIAL no es válido aquí (necesita dos velocidades): detiene.
void motores_mover(Movimiento mov, uint8_t velocidad);

// Rango: -255 (atrás a tope) ... 0 (alto) ... +255 (adelante a tope)
void motores_diferencial(int velIzq, int velDer);

// Ultima velocidad aplicada a cada lado (-255..255). Sirve como entrada
// u = (v, w) de un filtro de Kalman / EKF de pose.
int motores_velIzq();
int motores_velDer();

// Vuelta en arco, tipo automóvil.
//   velocidad : -255 .. 255  (signo = sentido de marcha; 0 = alto)
//   intensidad: -100 (arco cerrado a la izquierda) .. 0 (recto) .. 100 (derecha)
// La rueda exterior conserva 'velocidad' y la interior se reduce en
// proporción a |intensidad|. Con ±100 la interior queda detenida.
// Radio aproximado: R = (L / 2) * (vExt + vInt) / (vExt - vInt), L = ancho de vía.
// Si la rueda interior queda bajo pwmMinimo se suben ambas manteniendo la
// proporción; si no cabe en 255, la interior se detiene (pivota).
void motores_curva(int velocidad, int intensidad);

#endif // ROBOT_MOTORES_H
