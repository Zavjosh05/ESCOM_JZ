// Config.h - parametros de la practica B
#ifndef CONFIG_H
#define CONFIG_H

// --- Velocidad (PWM 60..255) ---
// Al cambiarlas se reescalan los tiempos de avance y giro respecto a la
// velocidad de calibracion. El giro conviene recalibrarlo (orden Q).
#define VELOCIDAD_AVANCE 120
#define VELOCIDAD_GIRO 120

// --- Robot y celda ---
// Largo: sensor frontal a la parte trasera. Ancho: entre sensores laterales.
// Radio de giro sobre su eje: sqrt(11.25^2 + 10^2) = 15 cm.
#define ROBOT_LARGO_CM 22.5
#define ROBOT_ANCHO_CM 20.0

// Avance por paso = tamano de celda. 30 cm deja girar dentro de la celda.
#define CELDA_CM 25.0

// Tiempo por celda = T_MUERTO_MS + CELDA_CM / CM_POR_SEGUNDO (orden K)
#define CM_POR_SEGUNDO 45.3
#define T_MUERTO_MS 116
#define VEL_CALIBRACION 120        // VELOCIDAD_AVANCE usada al calibrar

// --- Mapa ---
// 2 bytes de RAM por celda; maximo 25.
#define MAPA_N 10
#define INICIO_X (MAPA_N / 2)
#define INICIO_Y (MAPA_N / 2)

// --- Exploracion ---
#define MAX_PASOS 50
#define PAUSA_ENTRE_PASOS_MS 300
// 1: no se detiene mientras pueda seguir derecho. 0: celda por celda.
#define MOVIMIENTO_CONTINUO 1
#define ARRANQUE_AUTOMATICO_MS 5000   // 0 = esperar la orden G
// No arranca solo si hay un mapa guardado que no se ha leido desde la PC.
#define ARRANQUE_CON_MANO 1
#define MANO_CERCA_CM 8.0

// --- Giro y freno ---
#define T_GIRO90_MS_INICIAL 468    // orden Q
#define VEL_GIRO_CALIBRACION 120
#define AJUSTE_DER_INICIAL 5       // orden A
#define FRENO_MS 255               // contragolpe al terminar un avance (0 = sin freno)
#define FRENO_PWM 255              // bajar a 150 si el UNO se reinicia al frenar
// En los giros el contragolpe hace variar el angulo con la bateria.
#define FRENO_GIRO_MS 0
#define FRENO_GIRO_PWM 120
#define CORREGIR_CON_PARED 1

// --- Distancias de seguridad ---
// Para avanzar o girar hacia un lado: libre >= CELDA_CM + MARGEN_FRENTE_CM.
#define MARGEN_FRENTE_CM 20.0
#define DIST_LIBRE_PASO_CM (CELDA_CM + MARGEN_FRENTE_CM)
// Frena en marcha si algo aparece mas cerca (2 lecturas seguidas).
#define DIST_ALTO_AVANCE_CM 12.0
// Antes de girar retrocede si el frente esta mas cerca (15 - 11.25 + 3).
#define HOLGURA_GIRO_FRENTE_CM 7.0
// En marcha se aleja del lado que este mas cerca.
#define LATERAL_MINIMO_CM 5.0

// --- Mapa: datos ---
// Mas alla de esto solo se marcan celdas libres.
#define RANGO_MAPA_CM 200.0
// 1: el mapa usa una sola lectura por sensor y la ultima decide cada celda
// (para comparar con el mapa filtrado; usar con MOVIMIENTO_CONTINUO 0).
// Las decisiones de movimiento siguen usando la mediana.
#define MAPA_CRUDO 0

// --- Reinicios ---
#define REANUDAR_TRAS_REINICIO 1
#define REANUDAR_ESPERA_MS 4000
#define MAX_REINICIOS 5
// Tramas %X# del ESP32 (la pagina de la camara manda %S# al cerrarse).
#define ACEPTAR_TRAMAS_ESP32 0

#if MAPA_N > 25
#error "MAPA_N mayor a 25 no cabe en la RAM del Arduino UNO"
#endif
#if VELOCIDAD_AVANCE < 60 || VELOCIDAD_AVANCE > 255 || VELOCIDAD_GIRO < 60 || VELOCIDAD_GIRO > 255
#error "VELOCIDAD_AVANCE y VELOCIDAD_GIRO van de 60 a 255"
#endif
static_assert(DIST_ALTO_AVANCE_CM < MARGEN_FRENTE_CM, "DIST_ALTO_AVANCE_CM debe ser menor que MARGEN_FRENTE_CM");
#if MAPA_N < 5
#error "MAPA_N muy chico"
#endif

#endif
