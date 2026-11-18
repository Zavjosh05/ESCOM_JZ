/*
 * Pinout:
 *   Motor A (A1/A2): DIRA -> D2   PWMA -> D5
 *   Motor B (B1/B2): DIRB -> D4   PWMB -> D6
 *
 * Tabla de verdad:
 *                    D2     D5      D4     D6
 *   Adelante         HIGH   0-255   LOW    0-255
 *   Atrás            LOW    0-255   HIGH   0-255
 *   Girar izquierda  LOW    0-255   LOW    0-255
 *   Girar derecha    HIGH   0-255   HIGH   0-255
 *   Alto             --     0       --     0
 *
 * De la tabla el motor A es el lado IZQUIERDO y que el lado derecho
 * esta cableado en espejo (avanza con DIR en LOW).
 */
#ifndef MOTORES_H
#define MOTORES_H

#include <Arduino.h>

// Pines
#define MOTOR_IZQ_DIR   2   // DIRA
#define MOTOR_IZQ_PWM   5   // PWMA
#define MOTOR_DER_DIR   4   // DIRB
#define MOTOR_DER_PWM   6   // PWMB

// Nivel lógico del pin DIR que hace avanzar cada lado.
#define MOTOR_IZQ_ADELANTE  HIGH
#define MOTOR_DER_ADELANTE  LOW

#define MOTOR_VELOCIDAD_MAX 255

// Valor minimo con el que se empiezan a mover los motores
#define MOTOR_PWM_MINIMO 60

// Tipos
enum Movimiento : uint8_t {
  MOV_DETENIDO = 0,
  MOV_ADELANTE,
  MOV_ATRAS,
  MOV_GIRO_IZQUIERDA,
  MOV_GIRO_DERECHA,
  MOV_DIFERENCIAL      // velocidades independientes por lado
};

// Inicialización
void motores_init();

// Movimientos básicos (continuos hasta nueva orden) 
// velocidad: 0-255 (PWM)
void motores_adelante(uint8_t velocidad);
void motores_atras(uint8_t velocidad);
void motores_girarIzquierda(uint8_t velocidad);
void motores_girarDerecha(uint8_t velocidad);
void motores_detener();   // corta la potencia: el robot sigue rodando por inercia

// Freno activo: invierte cada lado un instante y luego se detiene.
// ms_a_tope = duración del contragolpe si venía a 255 (se reduce en
// proporción si venía más lento). Ajústalo probando: más si todavía se
// desliza, menos si el robot sale hacia atrás.
void motores_frenar(unsigned int ms_a_tope = 80);

// Ejecuta cualquiera de los movimientos básicos a partir del enum.
// Nota: MOV_DIFERENCIAL no es válido aquí (necesita dos velocidades);
// si se pasa, el robot se detiene. Usa motores_diferencial().
void motores_mover(Movimiento mov, uint8_t velocidad);

// Rango: -255 (atrás a tope) ... 0 (alto) ... +255 (adelante a tope)
void motores_diferencial(int velIzq, int velDer);

// Vuelta en arco, tipo automóvil
// Ambas ruedas giran en el MISMO sentido a distinta velocidad, así que
// el robot describe un arco en vez de pivotar sobre su propio eje.
//
//   velocidad : -255 .. 255  (signo = sentido de marcha; 0 = alto)
//   intensidad: -100 .. 100
//                 -100 = arco cerrado a la izquierda
//                    0 = recto
//                  100 = arco cerrado a la derecha
//
// La rueda exterior conserva 'velocidad' y la interior se reduce en
// proporción a |intensidad|. Con intensidad = ±100 la rueda interior
// queda detenida y el robot pivota sobre ella (radio = medio ancho de
// vía), que es la vuelta más cerrada posible sin invertir una rueda.
//
// Radio aproximado desde el centro del robot, con L = ancho de vía:
//   R = (L / 2) * (vExt + vInt) / (vExt - vInt)
// Es solo una estimación: las ruedas patinan y los motores no son
// idénticos, así que el radio real se ajusta probando.
//
// Zona muerta: si la rueda interior quedara por debajo de
// MOTOR_PWM_MINIMO, se suben AMBAS velocidades manteniendo su
// proporción (y por tanto el radio). Si al hacerlo la rueda exterior
// se pasaría de 255, la interior se detiene y el robot pivota sobre
// ella. Es decir, el arco pedido se respeta siempre que quepa en el
// rango de PWM disponible.
void motores_curva(int velocidad, int intensidad);

// Para practica

//prueba de direcciones
void p1_a(uint8_t v, unsigned long tiempo);
void p1_b_y_c();
void p1_b_y_c_alterno();

#endif // MOTORES_H