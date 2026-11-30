// RobotMotores.cpp - basada en Motores.cpp version "MotoresFreno" (P2).
#include "RobotMotores.h"

static PinesMotores cfg;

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

static void escribirIzq(int vel) { escribirLado(cfg.dirIzq, cfg.pwmIzq, cfg.izqAdelante, vel); }
static void escribirDer(int vel) { escribirLado(cfg.dirDer, cfg.pwmDer, cfg.derAdelante, vel); }

// Última velocidad aplicada a cada lado (la usa motores_frenar).
static int velIzqActual = 0;
static int velDerActual = 0;

static void aplicar(int velIzq, int velDer)
{
  velIzqActual = constrain(velIzq, -MOTOR_VELOCIDAD_MAX, MOTOR_VELOCIDAD_MAX);
  velDerActual = constrain(velDer, -MOTOR_VELOCIDAD_MAX, MOTOR_VELOCIDAD_MAX);
  escribirIzq(velIzqActual);
  escribirDer(velDerActual);
}

void motores_init(const PinesMotores &pines)
{
  cfg = pines;
  pinMode(cfg.dirIzq, OUTPUT);
  pinMode(cfg.pwmIzq, OUTPUT);
  pinMode(cfg.dirDer, OUTPUT);
  pinMode(cfg.pwmDer, OUTPUT);
  motores_detener();
}

const PinesMotores &motores_pines() { return cfg; }
uint8_t motores_pwmMinimo() { return cfg.pwmMinimo; }
int motores_velIzq() { return velIzqActual; }
int motores_velDer() { return velDerActual; }

void motores_mover(Movimiento mov, uint8_t velocidad)
{
  int v = velocidad;
  switch (mov) {
    case MOV_ADELANTE:        aplicar( v,  v); break;
    case MOV_ATRAS:           aplicar(-v, -v); break;
    case MOV_GIRO_IZQUIERDA:  aplicar(-v,  v); break;
    case MOV_GIRO_DERECHA:    aplicar( v, -v); break;
    case MOV_DETENIDO:
    default:                  aplicar( 0,  0); break;
  }
}

void motores_adelante(uint8_t velocidad)       { motores_mover(MOV_ADELANTE, velocidad); }
void motores_atras(uint8_t velocidad)          { motores_mover(MOV_ATRAS, velocidad); }
void motores_girarIzquierda(uint8_t velocidad) { motores_mover(MOV_GIRO_IZQUIERDA, velocidad); }
void motores_girarDerecha(uint8_t velocidad)   { motores_mover(MOV_GIRO_DERECHA, velocidad); }
void motores_detener()                         { motores_mover(MOV_DETENIDO, 0); }

// Freno activo (contragolpe): cada lado gira un instante en sentido
// contrario a como venía y luego se detiene. Dura ms_a_tope si venía a 255
// y menos si venía más lento, para que no salga hacia atrás.
void motores_frenar(unsigned int ms_a_tope)
{
  int vi = velIzqActual;
  int vd = velDerActual;
  int mag = max(abs(vi), abs(vd));

  if (mag > 0 && ms_a_tope > 0) {
    int contraIzq = (vi > 0) ? -MOTOR_VELOCIDAD_MAX : (vi < 0) ? MOTOR_VELOCIDAD_MAX : 0;
    int contraDer = (vd > 0) ? -MOTOR_VELOCIDAD_MAX : (vd < 0) ? MOTOR_VELOCIDAD_MAX : 0;
    escribirIzq(contraIzq);
    escribirDer(contraDer);
    delay((unsigned long)ms_a_tope * mag / MOTOR_VELOCIDAD_MAX);
  }
  motores_detener();
}

void motores_diferencial(int velIzq, int velDer)
{
  aplicar(velIzq, velDer);
}

void motores_curva(int velocidad, int intensidad)
{
  velocidad  = constrain(velocidad, -MOTOR_VELOCIDAD_MAX, MOTOR_VELOCIDAD_MAX);
  intensidad = constrain(intensidad, -100, 100);

  if (velocidad == 0) {
    motores_detener();
    return;
  }

  // Se trabaja con magnitudes y al final se reaplica el sentido.
  bool haciaAtras = (velocidad < 0);
  long magExt = haciaAtras ? -(long)velocidad : (long)velocidad;          // rueda exterior
  long k      = (intensidad < 0) ? -(long)intensidad : (long)intensidad;  // 0..100

  long magInt = magExt * (100 - k) / 100;                                  // rueda interior

  // Zona muerta del motorreductor.
  long minimo = cfg.pwmMinimo;
  if (magInt > 0 && magInt < minimo) {
    // Sube ambas ruedas conservando la proporción, o sea, el radio del arco.
    long escalado = magExt * minimo / magInt;
    if (escalado <= MOTOR_VELOCIDAD_MAX) {
      magExt = escalado;
      magInt = minimo;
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
