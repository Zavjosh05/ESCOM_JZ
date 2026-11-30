// RobotSensores.h - tres HC-SR04 (frente, izquierda, derecha) a 90 grados.
// Basada en Sensores.h de la P2 (practicas A, B y C).
//
// Cambios respecto a la P2:
//   - Los pines se pueden cambiar con sensores_init(PinesSonar) sin tocar
//     la libreria. Sin argumentos usa los del robot (los #define de abajo).
//   - medirSonar(SONAR_FRENTE) / medirSonarSiLibre(...) usan los pines
//     configurados; medirDistancia(trig, echo) sigue igual que antes.
#ifndef ROBOT_SENSORES_H
#define ROBOT_SENSORES_H

#include <Arduino.h>

// Pines por defecto (como estan conectados en el robot)
#define TRIG_F 12
#define ECHO_F 13
#define TRIG_I 11
#define ECHO_I 9
#define TRIG_D 8
#define ECHO_D 7

#define DIST_MIN_CM 2.0
#define DIST_MAX_CM 400.0
#define ECO_TIMEOUT_US 25000UL      // ~4.3 m
#define PAUSA_ENTRE_SENSORES_MS 25  // evita ecos cruzados
#define ESPERA_ECO_MAX_MS 250       // algunos modulos dejan ECHO en alto sin eco

// Sin eco valido
#define SIN_LECTURA -1.0

enum Sonar : uint8_t { SONAR_FRENTE = 0, SONAR_IZQUIERDA, SONAR_DERECHA, SONAR_N };

struct PinesSonar {
  uint8_t trig[SONAR_N] = {TRIG_F, TRIG_I, TRIG_D};
  uint8_t echo[SONAR_N] = {ECHO_F, ECHO_I, ECHO_D};
};

typedef struct {
  float frente;
  float izquierda;
  float derecha;
} Distancias;

void sensores_init(const PinesSonar &pines = PinesSonar());
const PinesSonar &sensores_pines();

// cm o SIN_LECTURA. Espera a que ECHO este en bajo antes de disparar.
float medirDistancia(uint8_t trig, uint8_t echo, unsigned long timeout_us = ECO_TIMEOUT_US);
float medirSonar(Sonar s, unsigned long timeout_us = ECO_TIMEOUT_US);

// No espera: si ECHO sigue en alto regresa SIN_LECTURA (nada cerca).
float medirSiLibre(uint8_t trig, uint8_t echo, unsigned long timeout_us = ECO_TIMEOUT_US);
float medirSonarSiLibre(Sonar s, unsigned long timeout_us = ECO_TIMEOUT_US);

inline bool lecturaValida(float d) { return d >= DIST_MIN_CM && d <= DIST_MAX_CM; }

// Uno tras otro, nunca al mismo tiempo
Distancias leerTresSensores();

// ---------------------------------------------------------------------------
// Adquisicion POR TURNOS (F, I, D, F, ...) sin bloquear el loop.
// Cada llamada a actualizar() dispara como maximo UN sensor, y solo si ya
// paso 'intervalo_ms' desde el disparo anterior (periodo por sensor ~3x).
// No espera a que ECHO baje (si sigue en alto, la muestra es invalida) y el
// timeout se acota al rango util, asi el peor caso es de ~13 ms con 200 cm.
//
//   SonarPorTurnos turnos;          // 25 ms, rango 3..200 cm (apunte p. 17)
//   MuestraSonar m;
//   if (turnos.actualizar(m)) filtro[m.sensor].paso(m.z, m.valida);
// ---------------------------------------------------------------------------
struct MuestraSonar {
  Sonar sensor;
  unsigned long t_ms;     // hora del disparo
  unsigned long eco_us;   // duracion del eco (0 = timeout / sin eco)
  float z;                // cm (0 si no hubo eco)
  bool valida;            // eco > 0 y z dentro de [rangoMin, rangoMax]
};

class SonarPorTurnos {
 public:
  SonarPorTurnos(unsigned int intervalo_ms = PAUSA_ENTRE_SENSORES_MS,
                 float rangoMin_cm = 3.0, float rangoMax_cm = 200.0)
      : intervalo_(intervalo_ms), rmin_(rangoMin_cm), rmax_(rangoMax_cm) {}

  // true si se tomo una muestra nueva (en m).
  bool actualizar(MuestraSonar &m);

  // Para leer siempre el mismo sensor (p. ej. calibracion de uno solo).
  void soloSensor(int s) { solo_ = s; }      // -1 = todos por turnos
  void rango(float minimo, float maximo) { rmin_ = minimo; rmax_ = maximo; }
  void intervalo(unsigned int ms) { intervalo_ = ms; }
  Sonar siguiente() const { return (Sonar)sig_; }

 private:
  unsigned int intervalo_;
  float rmin_, rmax_;
  unsigned long tUltimo_ = 0;
  uint8_t sig_ = SONAR_FRENTE;
  int solo_ = -1;
  bool primero_ = true;
};

// Mediana de 'rondas' lecturas de cada sensor (intercaladas F, I, D)
Distancias leerTresFiltradoBloque(uint8_t rondas = 5, Distancias *ultimaCruda = NULL);

// Mediana de los valores validos; SIN_LECTURA si son menos de la mitad
float medianaValidos(const float *v, uint8_t n);

// Mediana movil de las ultimas n lecturas (una ventana por sensor)
#define MEDIANA_MAX 7

class FiltroMediana {
 public:
  explicit FiltroMediana(uint8_t n = 5) : n_(n > MEDIANA_MAX ? MEDIANA_MAX : (n < 1 ? 1 : n)) { reiniciar(); }
  void reiniciar() {
    idx_ = 0;
    cant_ = 0;
  }
  float agregar(float nueva) {
    v_[idx_] = nueva;
    idx_ = (idx_ + 1) % n_;
    if (cant_ < n_) cant_++;
    return medianaValidos(v_, cant_);
  }
 private:
  float v_[MEDIANA_MAX];
  uint8_t n_, idx_, cant_;
};

#endif
