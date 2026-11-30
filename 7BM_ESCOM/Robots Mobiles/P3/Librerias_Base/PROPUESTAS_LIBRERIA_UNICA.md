# Propuestas: una sola copia de las librerías del robot

> **Implementada la propuesta 1** (24/11/2026), con los cambios de diseño 1, 2 y 4 y el script
> `exportar_entrega.ps1`. La librería está en `Robots Mobiles/Librerias/RobotESCOM/` (ver su
> `README.md`). Las prácticas de P1 y P2 se dejaron como estaban, con sus copias.

## El problema hoy

Sin contar la de esta carpeta, hay **12 copias** del par `Motores.h/.cpp` en P1 y P2, con **3 versiones**
del `.h` y 4 del `.cpp`:

| Versión | Dónde está |
|---|---|
| Original IR (78 líneas `.h`) | `P1/Practicas/Control_IR_Robot` |
| Con curva (100 líneas `.h`) | `P1/Examen`, `P1/Practicas/Control_P1` (con un `.cpp` ligeramente distinto), `P2/Practicas/Robot_YOLO`, `Practica_BLE_Robot`, `P2/Pruebas/*` |
| **MotoresFreno** (106 líneas `.h`, la última) | `P2/Practicas/MotoresFreno` y las 4 carpetas de `Practicas_Ultrasonico_ABC` |

`Sensores.*` (4 copias) y `Movimiento.*` (2 copias) siguen el mismo camino. Si se arregla un bug en
una copia, las otras se quedan con el bug. Además:

* Los **pines están fijos con `#define`** en el `.h`. Una librería de Arduino se compila aparte del
  `.ino`, así que un `#define` en el sketch no llega al `.cpp` de la librería.
* `Motores.cpp` todavía trae **código de práctica** (`p1_a`, `p1_b_y_c`, `p1_b_y_c_alterno`) mezclado
  con la librería.
* `Movimiento.*` depende de `Config.h`, que es específico de cada práctica.

El sketchbook del Arduino IDE está en `C:\Users\josh\Documents\Arduino` y todavía no tiene carpeta
`libraries`.

---

## Propuesta 1: librería Arduino de verdad, ligada al repo con una *junction* (recomendada)

Una carpeta única versionada en git:

```
Robots Mobiles/Librerias/RobotESCOM/
├── library.properties        (name=RobotESCOM, version=1.0.0, architectures=avr)
├── src/
│   ├── RobotESCOM.h          (incluye todo)
│   ├── Motores.h / .cpp
│   ├── Sensores.h / .cpp
│   └── Kalman1D.h            (lo nuevo de este parcial)
└── examples/
    ├── PruebaMotores/PruebaMotores.ino
    └── PruebaSensores/PruebaSensores.ino
```

Y **una vez por computadora**, una junction (no necesita permisos de administrador) para que el IDE la
vea como si estuviera instalada:

```powershell
New-Item -ItemType Junction -Path "$env:USERPROFILE\Documents\Arduino\libraries\RobotESCOM" -Target "C:\Users\josh\Documents\GitHub\ESCOM_JZ\7BM_ESCOM\Robots Mobiles\Librerias\RobotESCOM"
```

En cada sketch: `#include <RobotESCOM.h>` y nada más. Se edita en un solo lugar y git guarda la
historia.

* **Ventajas**: es como trabajan las librerías "reales". Funciona con Arduino IDE 2 y con
  `arduino-cli`, los ejemplos aparecen en *Archivo → Ejemplos* y se puede versionar
  (`version=` + `#define ROBOTESCOM_VERSION`, impreso al arrancar para saber qué versión tiene el
  robot).
* **Desventajas**: un compañero, u otra PC, tiene que crear la junction o copiar la carpeta a
  `libraries`. Un `.zip` del sketch para entregar ya no compila solo; eso se resuelve con un script
  `exportar_entrega.ps1` que copia la librería dentro del sketch al empaquetar.

## Propuesta 2: fuente única + script de sincronización

Se mantiene el estilo de la P2 (cada sketch con su copia, porque "el IDE lo abre sin configurar
nada"), pero las copias **ya no se editan a mano**:

* Fuente única en `Robots Mobiles/Librerias/`.
* `sincronizar_librerias.ps1` busca en el parcial actual los sketches que tienen `Motores.h`,
  `Sensores.h`, etc. y los sobreescribe con la fuente. Antes compara hashes y **avisa si alguna copia
  fue modificada a mano**, para no perder cambios.
* Opcional: un *pre-commit hook* que falle si alguna copia no coincide con la fuente.

* **Ventajas**: cero configuración en el IDE; los zips de entrega funcionan tal cual.
* **Desventajas**: siguen existiendo copias (más ruido en git) y hay que acordarse de correr el
  script.

## Propuesta 3: compilar con PlatformIO o `arduino-cli` apuntando a la carpeta común

* **PlatformIO** (extensión de VS Code), con un `platformio.ini` por proyecto:
  `lib_extra_dirs = ../../Librerias` (o `lib_deps = symlink://../../Librerias/RobotESCOM`).
* **arduino-cli**: `arduino-cli compile --libraries "..\..\Librerias" -b arduino:avr:uno`.

* **Ventajas**: sin junctions ni copias. La configuración queda en el repo y es reproducible. El
  mismo esquema sirve para el ESP32 (`CameraWebServer`, `ws_stream`, etc. también están
  copiados 5–6 veces).
* **Desventajas**: cambia la forma de trabajar (ya no el botón "Subir" del Arduino IDE). Los
  compañeros tendrían que instalar PlatformIO.

## Propuesta 4: carpeta `src/` dentro de cada sketch como junction

El Arduino IDE compila también lo que haya en `<sketch>/src/`. Cada sketch tendría `src` como
junction a la carpeta común y usaría `#include "src/Motores.h"`.

* **Desventaja fuerte**: git no versiona bien las junctions de Windows y habría que recrearlas en
  cada clon y en cada sketch. Es más frágil que la propuesta 1, así que no la recomiendo.

---

## Cambios de diseño (aplican a cualquier propuesta)

1. **Sacar el código de práctica** de la librería: `p1_a`, `p1_b_y_c` y `p1_b_y_c_alterno` regresan
   al `.ino` de la P1.
2. **Pines configurables sin tocar la librería**: una estructura con valores por defecto del kit
   LAFVIN.
   ```cpp
   struct PinesMotores { uint8_t dirIzq = 2, pwmIzq = 5, dirDer = 4, pwmDer = 6;
                         uint8_t izqAdelante = HIGH, derAdelante = LOW; };
   void motores_init(const PinesMotores &p = PinesMotores());
   ```
   Lo mismo para `Sensores` (`PinesSonar{trig, echo}` ×3).
3. **`Config.h` se queda en cada sketch**, porque es de la práctica. `Movimiento` entra a la librería
   solo si recibe sus parámetros (celda, cm/s, T_GIRO90…) en una estructura y no con `#include
   "Config.h"`. Si no, se queda como módulo del proyecto.
4. **Nombres con prefijo** (`RobotESCOM.h` / `Robot*`), para no chocar con otras librerías que se
   llamen `Motores.h` o `Sensores.h`.
5. **Lado PC**: lo mismo para Python. Un paquete `Librerias/robot_pc/` con `mapa_logica.py`, el
   cliente de telemetría y el Kalman/EKF, instalado con `pip install -e`, en lugar de copiar
   `mapa_logica.py` a cada `3_PC/`.

**Recomendación**: propuesta 1, más los cambios de diseño 1, 2 y 4, más un `exportar_entrega.ps1`
para los zips. Es la que menos fricción tiene con el Arduino IDE que ya usan y deja una sola fuente
de verdad.
