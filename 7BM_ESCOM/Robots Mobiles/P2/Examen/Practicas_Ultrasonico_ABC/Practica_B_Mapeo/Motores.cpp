// Motores.cpp
#include "Motores.h"
 
// vel con signo: >0 adelante, <0 atrás, 0 alto.
static void escribirLado(uint8_t pinDir, uint8_t pinPwm, uint8_t nivelAdelante, int vel)
{
  vel = constrain(vel, -MOTOR_VELOCIDAD_MAX, MOTOR_VELOCIDAD_MAX);
  if (vel >= 0) {
    digitalWrite(pinDir, nivelAdelante);
    analogWrite(pinPwm, vel);
  } else {
    digitalWrite(pinDir, !nivelAdelante);
    analogWrite(pinPwm, -vel);
  }
}

// Última velocidad aplicada a cada lado (la usa motores_frenar).
static int velIzqActual = 0;
static int velDerActual = 0;

static void aplicar(int velIzq, int velDer)
{
  velIzqActual = constrain(velIzq, -MOTOR_VELOCIDAD_MAX, MOTOR_VELOCIDAD_MAX);
  velDerActual = constrain(velDer, -MOTOR_VELOCIDAD_MAX, MOTOR_VELOCIDAD_MAX);
  escribirLado(MOTOR_IZQ_DIR, MOTOR_IZQ_PWM, MOTOR_IZQ_ADELANTE, velIzq);
  escribirLado(MOTOR_DER_DIR, MOTOR_DER_PWM, MOTOR_DER_ADELANTE, velDer);
}

// Inicialización
void motores_init()
{
  pinMode(MOTOR_IZQ_DIR, OUTPUT);
  pinMode(MOTOR_IZQ_PWM, OUTPUT);
  pinMode(MOTOR_DER_DIR, OUTPUT);
  pinMode(MOTOR_DER_PWM, OUTPUT);
  motores_detener();
}

// Movimientos básicos
void motores_mover(Movimiento mov, uint8_t velocidad)
{
  int v = velocidad;
  switch (mov) {
    case MOV_ADELANTE:        aplicar( v,  v); break;
    case MOV_ATRAS:           aplicar(-v, -v); break;
    case MOV_GIRO_IZQUIERDA:  aplicar(-v,  v); break;
    case MOV_GIRO_DERECHA:    aplicar( v, -v); break;
    case MOV_DETENIDO:
    default:
      aplicar(0, 0);
      mov = MOV_DETENIDO;
      velocidad = 0;
      break;
  }
}

void motores_adelante(uint8_t velocidad)       { motores_mover(MOV_ADELANTE, velocidad); }
void motores_atras(uint8_t velocidad)          { motores_mover(MOV_ATRAS, velocidad); }
void motores_girarIzquierda(uint8_t velocidad) { motores_mover(MOV_GIRO_IZQUIERDA, velocidad); }
void motores_girarDerecha(uint8_t velocidad)   { motores_mover(MOV_GIRO_DERECHA, velocidad); }
void motores_detener()                         { motores_mover(MOV_DETENIDO, 0); }

// Freno activo (contragolpe): cada lado gira un instante en sentido
// contrario a como venía y luego se detiene. El contragolpe dura
// ms_a_tope si el robot venía a 255 y menos si venía más lento, para
// que no salga hacia atrás.
void motores_frenar(unsigned int ms_a_tope)
{
  int vi = velIzqActual;
  int vd = velDerActual;
  int mag = max(abs(vi), abs(vd));

  if (mag > 0 && ms_a_tope > 0) {
    int contraIzq = (vi > 0) ? -MOTOR_VELOCIDAD_MAX : (vi < 0) ? MOTOR_VELOCIDAD_MAX : 0;
    int contraDer = (vd > 0) ? -MOTOR_VELOCIDAD_MAX : (vd < 0) ? MOTOR_VELOCIDAD_MAX : 0;
    escribirLado(MOTOR_IZQ_DIR, MOTOR_IZQ_PWM, MOTOR_IZQ_ADELANTE, contraIzq);
    escribirLado(MOTOR_DER_DIR, MOTOR_DER_PWM, MOTOR_DER_ADELANTE, contraDer);
    delay((unsigned long)ms_a_tope * mag / MOTOR_VELOCIDAD_MAX);
  }
  motores_detener();
}

void motores_diferencial(int velIzq, int velDer)
{
  velIzq = constrain(velIzq, -MOTOR_VELOCIDAD_MAX, MOTOR_VELOCIDAD_MAX);
  velDer = constrain(velDer, -MOTOR_VELOCIDAD_MAX, MOTOR_VELOCIDAD_MAX);
  aplicar(velIzq, velDer);
}


// Vuelta tipo automovil
void motores_curva(int velocidad, int intensidad)
{
  velocidad  = constrain(velocidad, -MOTOR_VELOCIDAD_MAX, MOTOR_VELOCIDAD_MAX);
  intensidad = constrain(intensidad, -100, 100);

  if (velocidad == 0) {
    motores_detener();
    return;
  }

  // Se trabaja con magnitudes (sin signo) y al final se reaplica el sentido.
  bool haciaAtras = (velocidad < 0);
  long magExt = haciaAtras ? -(long)velocidad : (long)velocidad;   // rueda exterior
  long k      = (intensidad < 0) ? -(long)intensidad : (long)intensidad;  // 0..100

  long magInt = magExt * (100 - k) / 100;                          // rueda interior

  // Zona muerta del motorreductor.
  if (magInt > 0 && magInt < MOTOR_PWM_MINIMO) {
    // Sube ambas ruedas conservando la proporción, o sea, el radio del arco.
    long escalado = magExt * MOTOR_PWM_MINIMO / magInt;
    if (escalado <= MOTOR_VELOCIDAD_MAX) {
      magExt = escalado;
      magInt = MOTOR_PWM_MINIMO;
    } else {
      magInt = 0;   // no cabe en el PWM disponible: pivota sobre la rueda interior
    }
  }

  if (haciaAtras) {
    magExt = -magExt;
    magInt = -magInt;
  }

  // intensidad > 0 -> curva a la DERECHA, así que la interior es la derecha.
  if (intensidad >= 0) {
    motores_diferencial((int)magExt, (int)magInt);
  } else {
    motores_diferencial((int)magInt, (int)magExt);
  }
}

//Para practica

void p1_a(uint8_t v, unsigned long tiempo)
{
  //Movimiento hacia adelante
  motores_adelante(v);
  delay(tiempo);
  //Movimiento hacia atras
  motores_atras(v);
  delay(tiempo);
  //vuelta abierta adelante derecha
  motores_curva(v, 50);
  delay(tiempo);
  //vuelta abierta atras izquierda
  motores_curva(-v,-50);
  delay(tiempo);
  //vuelta sobre el eje a la derecha
  motores_girarDerecha(v);
  delay(tiempo);
  //vuelta sobre el eje a la izquierda
  motores_girarIzquierda(v);
  delay(tiempo);
  motores_detener();
  delay(tiempo);
}

//Recorrido descrito por el profe
void p1_b_y_c()
{
  motores_adelante(100);
  delay(1000);
  motores_girarIzquierda(100);
  delay(500);
  motores_adelante(100);
  delay(1000);
  motores_girarDerecha(100);
  delay(500);
  motores_adelante(100);
  delay(1000);
  motores_girarDerecha(100);
  delay(500);
  motores_adelante(100);
  delay(1000);
  motores_girarIzquierda(100);
  delay(500);
  motores_adelante(100);
  delay(1000);
  motores_detener();
  delay(5000);
}

//recorrido contrario al descrito por el profe
void p1_b_y_c_alterno()
{
  motores_adelante(100);
  delay(1000);
  motores_girarDerecha(100);
  delay(500);
  motores_adelante(100);
  delay(1000);
  motores_girarIzquierda(100);
  delay(500);
  motores_adelante(100);
  delay(1000);
  motores_girarIzquierda(100);
  delay(500);
  motores_adelante(100);
  delay(1000);
  motores_girarDerecha(100);
  delay(500);
  motores_adelante(100);
  delay(1000);
  motores_detener();
}