# Práctica 1 (Parcial 3): filtro de Kalman, YOLO y mapeo de un laberinto

Una sola práctica en dos partes: la **investigación** (las cinco preguntas sobre el filtro de Kalman) y la
**parte práctica** del apunte (incisos A, B y C).

| Archivo / carpeta | Qué es |
|---|---|
| `Apunte_Kalman_Robotica_Movil_v3 (1).pdf` | El apunte del profesor (51 páginas) |
| [Investigacion_Kalman.pdf](Investigacion_Kalman.pdf) | **Investigación** (entregable). Fuente: `fuente_pdf/` (`python fuente_pdf/construir.py`); gráficas: `kalman_demos.py` → `img/`; `Investigacion_Kalman.md` es el borrador |
| [PLAN.md](PLAN.md) | Resumen del apunte y plan de desarrollo |
| [PROTOCOLO.md](PROTOCOLO.md) | Órdenes y líneas entre la PC, el ESP32 y el UNO |
| `1_UNO/`, `2_ESP32/`, `3_PC/` | Código del robot, del puente y de la PC |
| `datos/` | Calibraciones, corridas del simulador y del robot |

Este archivo resume **qué hay hecho** y **cómo usarlo**.

## Estado: fase 0 + firmware listos (sin probar en el robot)

| Pieza | Dónde | Estado |
|---|---|---|
| `KalmanEscalar` (A = H = 1, el del apunte), `FiltroMedia`, `SonarPorTurnos` | `Librerias/RobotESCOM` v1.1 | Probado en la PC (28/28, incluye el ejemplo numérico de la p. 13) y compilado para el UNO |
| Sketch para medir R | `1_UNO/Calibracion_R` | Compila (24 % flash, 14 % RAM). **Falta probar en el robot** |
| Análisis de R y sesgo | `3_PC/analizar_R.py` | Probado con datos sintéticos (`--demo`) |
| Comparación sin filtro / media / Kalman (Q = 0.1, 1, 4) | `3_PC/comparar_filtros.py` | Probado con datos sintéticos (`--demo`) |
| Mapa: ocupación, semántica, navegación, inflado, `impacto()`, Bresenham, fronteras, BFS, exportación | `3_PC/mapa.py` | 26/26 pruebas (`pruebas.py`) |
| Simulador de laberintos aleatorios con 3 objetos y anclas M1–M3 (ficha + pose del marcador) | `3_PC/simulador.py` | Funciona |
| Misión de exploración (máquina de estados con ALINEAR/ANCLAR) + las 5 bitácoras del apunte | `3_PC/mision.py` | Funciona en el simulador (`--sim`) y por el protocolo real (`--ip`) |
| **Firmware del UNO**: primitivas A/G/T/M/H/O, freno frontal, Kp lateral, Kalman por sensor, confirmación de saltos, líneas K/E/H | `1_UNO/Robot_Mapeo` | Compila (42 % flash, 33 % RAM). Lógica probada en la PC con un Arduino simulado: 31/31 (`1_UNO/pruebas_pc`). **Falta probar en el robot** |
| **Puente ESP32-CAM**: video :82 + `/consola` y `/enviar` en :83 | `2_ESP32/CameraWebServer_P3` | Compila (35 % flash). Cambios mínimos sobre el de la P2-C. **Falta probar** |
| **Enlace PC**: `RobotReal` con la misma interfaz que `RobotSim` | `3_PC/robot_link.py` | Probado de punta a punta con `emulador_esp32.py` (HTTP + protocolo real): exploración completa, 3/3 objetos |
| Protocolo | [PROTOCOLO.md](PROTOCOLO.md) | — |
| **Estaciones con ArUco**: hoja con 2 ArUco + punto negro, detección y pose (`yaw`, `lat`, `dist`) | `3_PC/aruco_pose.py`, `generar_marcadores.py` | 14/14 pruebas con imágenes sintéticas (`prueba_aruco.py`); hojas M1–M3 en `datos/estaciones_M1-M3.pdf` |
| **Calibración de la cámara** (tablero de ajedrez) | `3_PC/calibrar_camara.py` | Probada con tableros sintéticos (`--demo`: fx 266.3 → 267.6) |
| **Visión del robot**: video WS :82 → estaciones (+ YOLO opcional) con la misma salida que el simulador | `3_PC/vision.py` | Detección probada con imágenes; **el video real y YOLO no se han probado** |
| Ficha de anclas a partir de lo medido en el salón | `3_PC/ficha_anclas.py` | Da lo mismo que la ficha del simulador |

## Cómo correrlo

Python con `numpy` y `matplotlib` (sirve el `.venv` de `P2/Examen`).

```powershell
cd "P3\Practicas\P1_Kalman_Mapeo\3_PC"
```

```powershell
python pruebas.py
```

```powershell
python analizar_R.py --demo --salida ..\datos\demo
```

```powershell
python comparar_filtros.py --demo --salida ..\datos\demo
```

```powershell
python mision.py --sim --semilla 1 2 3 4 5 6 7 8 --resumen --salida ..\datos\sim_con_anclas
```

Pruebas de la librería en la PC (g++):

```powershell
cd "Librerias\RobotESCOM\extras\tests"; g++ -std=c++11 -Wall -I../../src test_filtros.cpp -o test_filtros; .\test_filtros
```

Prueba del firmware en la PC (g++, sin UNO):

```powershell
cd "1_UNO\pruebas_pc"; $L="../../../../../Librerias/RobotESCOM/src"; g++ -std=c++11 -Wall -Imock -I$L prueba_firmware.cpp $L/RobotMotores.cpp $L/RobotSensores.cpp -o prueba_firmware; .\prueba_firmware
```

Misión por el protocolo real contra el emulador (dos terminales, desde `3_PC`):

```powershell
python emulador_esp32.py --semilla 3
```

```powershell
python mision.py --ip 127.0.0.1 --puerto 8083 --ficha ..\datos\emulador\anclas.json --vision-emulada --salida ..\datos\emulador
```

### En el laboratorio (fase 1): medir R
1. Subir `1_UNO/Calibracion_R` al UNO, con el ESP32 desconectado.
2. Robot quieto frente a una pared plana. En el Monitor Serie: `d20`, `sT`, `g`. Repetir con `d40` y `d60`.
3. Copiar lo impreso a `datos/R_20cm.csv`, etc. (o usar `python analizar_R.py --puerto COM5 --guardar datos/R.csv`).
4. Correr `python analizar_R.py datos/R_20cm.csv datos/R_40cm.csv datos/R_60cm.csv`. Saca R por sensor, el
   sesgo, el ajuste lineal y `calibracion_R.json`.

## Resultados del simulador (8 laberintos aleatorios de 24 × 16)

Condiciones: error de cada giro de 90° con σ = 3° (realista para giros por tiempo) y avance de 20 cm
± 6 %. Son los mismos laberintos y objetos con y sin anclas.

```powershell
python mision.py --sim --semilla 1 2 3 4 5 6 7 8 --resumen --salida ..\datos\sim_con_anclas
```

```powershell
python mision.py --sim --semilla 1 2 3 4 5 6 7 8 --resumen --sin-anclas --salida ..\datos\sim_sin_anclas
```

| Promedio de 8 laberintos | Sin anclas | **Con anclas** |
|---|---|---|
| Laberintos con los 3 objetos encontrados | 6 de 8 | **8 de 8** |
| Cobertura de la zona accesible | 78 % | **84 %** |
| Deriva al terminar (real vs. nominal) | 72 cm (29–103) | **25 cm (13–38)** |
| Objetos duplicados (total en los 8) | 19 | 15 |
| Celdas falsas libres / falsas ocupadas (total) | 209 / 380 | 182 / 364 |
| Contactos (total) | 22 | 31 |
| Tiempo por corrida | 6.6 min | 7.0 min |
| Anclajes verificados | — | 16 de 17 |
| Error **real** justo después de anclar | — | 0.1–4.9 cm |

En cada `sim_XX/` están `mapa.png` (con el contorno real en rojo, solo para evaluar), `ocupacion.csv`,
`objetos.json/csv`, las cinco bitácoras y `resultado.txt`.

### Cómo funciona la estación (estado ANCLAR, apunte pp. 36–39)
1. **Ficha de anclas** (lo único que se sabe antes): por cada M1–M3, la posición del marcador, la
   normal de la cara, la **celda de la estación** (a ~40 cm de la cara, como el ejemplo M1 (3,15) → (3,13)),
   el rumbo para mirarla, la distancia frontal esperada y el desplazamiento lateral. No incluye paredes ni
   objetos. En el simulador sale de `Mundo.ficha_anclas()`; en el salón será `anclas.json`.
2. **Cuándo ir:** cada 10 bloques, si alguna estación queda a ≤ 12 pasos por celdas libres. No repite la
   misma estación enseguida y espera tras un fallo.
3. **En la estación:**
   1. Centrar el punto (alineación visual) si está muy de lado.
   2. Ponerse perpendicular con el *yaw* del patrón cuadrado (ArUco + `solvePnP`).
   3. Corregir el lateral con un giro de 90°, un avance corto y otro giro.
   4. Acercarse en lazo cerrado con el ultrasónico frontal (primitiva nueva `acercar_a` → orden `H<cm>` en el UNO).
4. **Verificar** con una captura nueva: yaw < 3°, lateral < 6 cm, eco frontal a ±3 cm de lo esperado y
   distancia de la cámara compatible con el eco. Solo entonces se corrige la pose; si no, la corrección
   queda **rechazada** en la bitácora con el motivo.
5. La bitácora `correcciones` registra la pose nominal *y* la que se estimó con el marcador antes de
   corregir. Ejemplo: `M1, (18,14,S) estimada (375 cm, 279 cm, 270°) → (18,14,S), 1`, o sea, el robot
   estaba 15 cm corrido.

**Lectura honesta:**
- Las anclas bajan la deriva a un tercio y hacen que los 3 objetos aparezcan en todos los laberintos.
- **Quedan duplicados:** objetos vistos *antes* de anclar, desde una pose ya corrida. El apunte pide no
  mover lo observado sin una transformación justificada (p. 41), así que no se borran solos.
- **Los contactos no bajaron:** las maniobras de estación pasan cerca de las mesas.
- **Requiere calibrar la cámara** (ArUco con pose). Sin eso, solo queda la opción "estación asistida".

### Estaciones con ArUco (corrección autónoma, apunte p. 39)
**Qué es ArUco:** un marcador cuadrado blanco y negro (como un QR muy simple) con un número de
identificación. OpenCV encuentra sus 4 esquinas y, con la cámara calibrada y el tamaño real,
calcula con `solvePnP` dónde está la cámara respecto a él. No es IA: YOLO sigue siendo el modelo
de IA; ArUco aporta identificación y geometría.

**Diseño de la hoja (una por estación, carta horizontal):** dos ArUco de 7 cm con centros a 17 cm y
el punto negro de 7 cm en medio. La estación Mk usa los ids 10k+1 (izquierda) y 10k+2 (derecha) de
`DICT_4X4_50`; alcanza para M1–M4. La hoja trae una regla de 10 cm para verificar la escala.

**Por qué dos y no uno:** con un solo ArUco de 12 cm a 320×240, un ruido de 0.3 px en las esquinas
basta para dar ±5° de error, porque girar y desplazarse de lado se ven casi igual. Con dos separados
el error baja de 5 a 10 veces (`prueba_aruco.py`; mediana de 5 cuadros; percentil 95):

| Distancia cámara–hoja | Error de yaw | Error lateral | Error de distancia |
|---|---|---|---|
| 30 cm | 0.3° | 0.2 cm | 0.1 cm |
| 40 cm | 1.0° | 0.7 cm | 0.3 cm |
| 55 cm | 1.8° | 1.8 cm | 0.6 cm |
| 70 cm | 4.6° | 5.8 cm | 0.9 cm |

La verificación debe hacerse a **55 cm o menos**. `ficha_anclas.py` pone la celda de parada para que
la cámara quede entre 25 y 50 cm de la hoja; más cerca ya no caben los dos ArUco en la imagen.

**Misión completa con el detector real** (`prueba_anclas_aruco.py`): el simulador renderiza la hoja
desde la pose real de la cámara y la pasa por `DetectorAnclas`. En 8 laberintos: 14 de 18 anclajes
verificados y error **real** tras anclar de 1.2 cm de mediana (5.2 cm máximo). Los rechazos se
registran con su motivo: "marcador no visible" o lateral corregido sin llegar a verificar.

**En el laboratorio:**
1. `python generar_marcadores.py` → imprimir `datos/estaciones_M1-M3.pdf` al 100 %. Medir el lado
   (7 cm) y la separación (17 cm); si difieren, pasar los valores reales a la misión.
2. Pegar cada hoja **plana**, centrada en la cara de la mesa y con el punto a la altura de la cámara.
3. Medir la posición del punto en cm sobre la cuadrícula y hacia dónde mira la hoja →
   `anclas_medidas.json` → `python ficha_anclas.py anclas_medidas.json --salida ../datos/anclas.json`.
4. Calibrar la cámara: imprimir un tablero de 10×7 cuadros (9×6 esquinas) y correr
   `python calibrar_camara.py --ip <IP> --lado-mm <lado de un cuadro>` (15–25 fotos a 320×240) →
   `datos/camara.json`.
5. Verificar en vivo: `python vision.py --ip <IP>`. Muestra yaw, lat y dist de cada estación;
   comprobarlos con cinta y transportador.
6. Misión: `python mision.py --ip <IP> --ficha ../datos/anclas.json --guardar-cuadros`.

**Dependencias:** OpenCV ≥ 4.7 (trae `cv2.aruco`) y `websocket-client`. El Python del sistema ya tiene
OpenCV 4.13, pero no matplotlib; el `.venv` de la P2 tiene matplotlib, pero no OpenCV. Para correr
todo en uno solo:

```powershell
pip install opencv-python websocket-client matplotlib
```

### Decisiones de diseño tomadas en la fase 0 (para el reporte)
- **Votos de ocupación** −2 libre / +6 ocupada (el −1/+3 de la P2 ×2). Un eco no borra una ocupación fuerte.
- **Timeouts:** nunca crean pared. Una observación completa **sin ningún** eco da libre *débil* (−1) en
  60 cm, así que hacen falta dos. Sin esto, las zonas abiertas (> 2 m) nunca quedaban libres y la
  exploración se detenía.
- **Celda del impacto 3 cm detrás del eco:** una pared en el borde de una celda cae en la celda de la
  pared y no en la del pasillo.
- **Consistencia por observación:** solo se mapea si al menos 2 lecturas crudas están cerca de la
  estimación de Kalman. Kalman no elimina un eco falso (apunte p. 7) y un solo eco espurio cerraba
  pasillos.
- **Bloqueo al avanzar → capa de navegación**, no de ocupación. Primero se mide de nuevo; solo se
  bloquea la celda si el frente está cerca o el bloqueo se repite (el UNO frena con una sola lectura
  cruda, que puede ser espuria).
- **Salida de la zona inflada:** el BFS deja cruzar celdas libres infladas solo para *salir* de ellas.
  Sin esto, el robot quedaba "atrapado" junto a una pared.
- **Mismo objeto = misma clase en una celda vecina, incluidas las diagonales.** El apunte da como ejemplo
  el radio Manhattan 1; el eco de un objeto de 26 cm cae a veces en la diagonal.

### En el laboratorio: primera prueba del firmware (primero con las ruedas en el aire)
1. **UNO:** subir `1_UNO/Robot_Mapeo` con el ESP32 desconectado (comparten D0/D1). En el Monitor Serie
   (115200, "Nueva línea") deben salir `E,…,-,INICIO,1.1` y las líneas `#`.
2. **Probar a mano** desde el Monitor Serie: `V`, `O2` (6 líneas K), `GL`, `GR`, `T-15`, `M10`, `A0`,
   `A3` y `S`. Con la mano frente al sensor durante `A0` deben salir `PELIGRO` y `cancelado`.
3. **ESP32:** subir `2_ESP32/CameraWebServer_P3` (placa "AI Thinker ESP32-CAM"). Revisar el **divisor de
   voltaje** D1 → 1 kΩ → GPIO15 → 2 kΩ → GND (P2-C, §4.1).
4. **Navegador:** `http://<IP>:83/consola?desde=-1` muestra las líneas del UNO y
   `http://<IP>:83/enviar?t=O1` manda una orden.
5. **PC:** con R ya medida (`datos/calibracion_R.json`, referenciada en `3_PC/config_robot.json`), correr
   `python mision.py --ip <IP> --ficha anclas.json`. Sin `--vision-emulada` todavía no hay cámara (solo
   ultrasonido) hasta que exista `vision.py`.
6. Todo lo que manda el UNO queda en `datos/corridas/<fecha>/lineas_uno.txt`. Las líneas K son el
   registro del inciso A (`t_ms,sensor,z,valida,x,P,K,pwmL,pwmR`).

## Siguiente
1. **Fase 1 (con robot):** medir R, recalibrar el movimiento a celdas de 20 cm (`CMS`, `TMU`, `T90` y
   `ADER` en `config_robot.json`) y probar las primitivas una por una.
2. **YOLO en `vision.py`:** el gancho `--yolo best.pt` ya existe (código del apunte, p. 29), pero falta
   instalar `ultralytics`, validar las 8 clases desde la ESP32-CAM y medir las métricas (inciso B).
3. En el simulador: alinearse con la pared lateral al avanzar, revisar los duplicados y bajar los contactos.
