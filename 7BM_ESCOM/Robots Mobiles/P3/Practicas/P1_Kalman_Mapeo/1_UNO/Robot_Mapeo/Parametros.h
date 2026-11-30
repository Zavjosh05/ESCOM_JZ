// Parametros.h - valores iniciales de Robot_Mapeo.
//
// Todos se pueden cambiar en vivo con P<nombre><valor> (ver PROTOCOLO.md); la PC
// los manda al conectarse desde su configuracion (calibracion_R.json para R).
// Los de movimiento vienen de la calibracion de la practica B de la P2
// (Config.h: CM_POR_SEGUNDO 45.3, T_MUERTO_MS 116, T_GIRO90 468, AJUSTE_DER 5,
// a PWM 120) y HAY QUE RECALIBRARLOS para celdas de 20 cm con la bateria real.
#ifndef PARAMETROS_H
#define PARAMETROS_H

#define CELDA_CM 20.0

struct Params {
  float Q;          // varianza de proceso por paso [cm^2] (apunte: probar 0.1, 1, 4)
  float R[3];       // varianza de medicion F, I, D [cm^2] (Calibracion_R + analizar_R.py)
  float KP;         // PWM por cm de error lateral (apunte: 2)
  float LIM;        // correccion maxima [PWM]
  float DREF;       // distancia deseada a la pared, desde el sensor lateral [cm]
  float PARED;      // mas lejos que esto no se considera pared para el Kp [cm]
  float BASE;       // PWM de avance (al que se midio CMS)
  float GIRO;       // PWM de giro (al que se midio T90)
  float ADER;       // PWM extra a la rueda derecha
  float CMS;        // cm/s a BASE
  float TMU;        // tiempo muerto [ms] (arranque de los motores)
  float T90;        // ms para girar 90 grados a GIRO
  float FRENO;      // umbral frontal crudo de peligro [cm]
  float FMS;        // contragolpe de motores_frenar a 255 [ms]
};

#define PARAMS_INICIALES { 1.0, {4.0, 4.0, 4.0}, 2.0, 30.0, 20.0, 45.0, \
                           120.0, 120.0, 5.0, 45.3, 116.0, 468.0, 12.0, 255.0 }

// Confirmacion de saltos (cambio de superficie): un salto mayor a SALTO_CM se
// ignora salvo que se repita SALTOS_CONFIRMAR veces seguidas.
#define SALTO_CM 15.0
#define SALTOS_CONFIRMAR 3

// Una pared lateral solo cuenta si tuvo lectura valida hace menos de esto
#define PARED_RECIENTE_MS 300

// Acercamiento en lazo cerrado (orden H)
#define TOL_ACERCAR 1.5
#define MAX_ITER_ACERCAR 6

#endif
