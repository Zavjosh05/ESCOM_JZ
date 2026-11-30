# RobotESCOM

Librería única del robot de Robots Móviles (kit WiFi Camera Smart Robot Car: Arduino UNO + shield +
ESP32-CAM). Reemplaza las copias de `Motores.*` y `Sensores.*` que traía cada sketch a partir del
parcial 3. **Las prácticas de P1 y P2 no se tocaron**: siguen con sus propias copias.

| Archivo | Qué es | Viene de |
|---|---|---|
| `src/RobotESCOM.h` | Incluye todo + `robot_version()` | — |
| `src/RobotMotores.*` | Motores, curva tipo automóvil, `motores_frenar()` | `Motores.*` versión MotoresFreno (P2) |
| `src/RobotSensores.*` | 3 HC-SR04, mediana por bloque, `FiltroMediana` | `Sensores.*` (P2, prácticas A/B/C) |
| `src/RobotKalman1D.h` | Kalman `[d, v]` por sensor con compuerta (comparación opcional) | P3, práctica 1 |
| `src/RobotKalmanEscalar.h` | **Kalman escalar de persistencia** (A = H = 1), idéntico al del apunte de la P3-P1 | P3, práctica 1 |
| `src/RobotFiltroMedia.h` | Media móvil de las últimas N lecturas válidas | P3, práctica 1 |
| `SonarPorTurnos` (en `RobotSensores`) | Lectura F, I, D por turnos sin bloquear, con timeout acotado al rango | P3, práctica 1 |
| `extras/tests/test_filtros.cpp` | Pruebas en la PC (g++) de los dos filtros anteriores | — |
| `examples/PruebaMotores` | Recorre todos los movimientos (antes `p1_a`) | — |
| `examples/SensoresKalman` | Crudo vs mediana vs Kalman en el Serial Plotter | — |

## Instalación (una vez por computadora)

En PowerShell, crear una *junction* del sketchbook a esta carpeta (no necesita administrador):

```powershell
New-Item -ItemType Directory -Force "$env:USERPROFILE\Documents\Arduino\libraries" | Out-Null
New-Item -ItemType Junction -Path "$env:USERPROFILE\Documents\Arduino\libraries\RobotESCOM" -Target "<ruta del repo>\7BM_ESCOM\Robots Mobiles\Librerias\RobotESCOM"
```

Reiniciar el Arduino IDE. Los ejemplos aparecen en *Archivo → Ejemplos → RobotESCOM*.

Si no se quiere junction (por ejemplo en otra PC), copiar la carpeta `RobotESCOM` completa a
`Documents\Arduino\libraries\`.

## Uso

```cpp
#include <RobotESCOM.h>

void setup() {
  motores_init();     // pines del kit
  sensores_init();    // F D12/D13, I D11/D9, D D8/D7
}
```

Pines distintos sin tocar la librería:

```cpp
PinesMotores pm;  pm.pwmMinimo = 70;            motores_init(pm);
PinesSonar   ps;  ps.trig[SONAR_DERECHA] = 3;   sensores_init(ps);
float d = medirSonar(SONAR_DERECHA);             // usa los pines configurados
```

## Diferencias con las copias de la P2

* Los nombres de archivo llevan prefijo `Robot` (no chocan con otras librerías `Motores.h`).
* Pines configurables con `PinesMotores` / `PinesSonar`. Los `#define` de antes (`TRIG_F`,
  `MOTOR_IZQ_DIR`, `MOTOR_PWM_MINIMO`, …) siguen existiendo como **valores por defecto**, así que el
  código de la P2 que los usa compila igual.
* Se quitaron `p1_a`, `p1_b_y_c` y `p1_b_y_c_alterno` (código de la práctica 1).
* Nuevo: `motores_velIzq()` / `motores_velDer()` (entrada `u` para un EKF), `medirSonar()`,
  `medirSonarSiLibre()`, `Kalman1D`.

## Reusar `Movimiento.*` / `Config.h` de la práctica C

No están en la librería porque dependen del `Config.h` de cada práctica. Para usarlos en un sketch
nuevo: copiar `Movimiento.*` y `Config.h` (están en `P3/Librerias_Base/`) al sketch y cambiar en
`Movimiento.h` / `Movimiento.cpp`:

```cpp
#include "Motores.h"    →   #include <RobotESCOM.h>
#include "Sensores.h"   →   (quitar)
```

Con los pines del kit no hace falta nada más.

## Entregar un sketch en .zip

Un sketch que usa la librería no compila solo en otra PC. `exportar_entrega.ps1` (en
`Robots Mobiles/Librerias/`) arma un zip con el sketch y una copia de la librería en `src/`,
cambiando los `#include` para que compile sin instalar nada.

## Versiones

Cambiar `version=` en `library.properties` y `ROBOTESCOM_VERSION` en `src/RobotESCOM.h` juntos.

* **1.0.0** (2026-11-24): primera versión, desde MotoresFreno + Sensores de la P2, más Kalman1D.
* **1.1.0** (2026-11-26): `KalmanEscalar`, `FiltroMedia`, `SonarPorTurnos`; pruebas en la PC.
