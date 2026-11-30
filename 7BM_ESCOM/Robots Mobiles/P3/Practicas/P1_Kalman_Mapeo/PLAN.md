# Práctica 1 (Parcial 3): Kalman + YOLO + mapeo de un laberinto

Fuente: `Apunte_Kalman_Robotica_Movil_v3 (1).pdf` (en esta carpeta) (51 páginas). Práctica integradora por
equipos, de 6 a 9 horas de laboratorio (propuesta de 7.5 h).

---

## 1. Resumen: qué hay que hacer

### Objetivo
El robot debe **generar solo** un mapa de ocupación y una **capa semántica** de un laberinto armado con
mesas en el salón. Tiene que **evitar 3 obstáculos** colocados en lugares desconocidos, **identificarlos
con YOLO** y **reducir la deriva** usando referencias visuales y lecturas ultrasónicas filtradas con
Kalman.

> **Condición esencial:** no se precarga el mapa ni la posición de los obstáculos. El plano del docente
> solo sirve para evaluar. Prohibido programar una secuencia fija de giros.

### Escenario
- **Cuadrícula de 20 cm** marcada con cinta. Ejemplo de 24 × 16 celdas (4.8 × 3.2 m). **Ojo:** en la
  P2 usábamos celdas de 25 cm.
- **Pose inicial conocida**, por ejemplo (3, 2) mirando al norte. Las filas crecen hacia el norte y los
  rumbos son E, N, O, S.
- **Paredes:** mesas o paneles de cartón a la altura de los sensores. Pueden reacomodarse entre pruebas.
- **Anclas M1, M2 y M3:** un punto negro (8 a 15 cm) centrado en la cara de una mesa, más un **código
  único** (texto, patrón o ArUco) a la altura de la cámara. Solo se conoce la "ficha de anclas" (ID,
  celda y cara); no el plano de las paredes.
- **Obstáculos:** el equipo propone un **catálogo de 8 clases** de objetos (seguros, detectables por YOLO
  y por el ultrasónico). El docente elige **3 al azar** y los coloca en celdas libres sin decirlo.
- **Fases de prueba:**
  - *Desarrollo:* montaje fijo, objetos conocidos, se puede medir a mano.
  - *Demostración:* 3 clases y posiciones al azar.
  - *Generalización:* mismo programa, modelo y ganancias, con otro montaje. Solo se reinician el mapa,
    la pose inicial y la ficha de anclas.
- **No se permite corregir el mapa a mano.** Toda intervención por seguridad se registra.

### Inciso A (30 %): Kalman escalar + control proporcional para seguir paredes
- **Kalman escalar de persistencia:** A = 1, H = 1, sin velocidad ni entrada de control.
  - Un filtro **por sensor** (F, I, D).
  - La primera lectura válida inicializa el filtro con P = R.
  - Si no hay eco, solo se predice (P crece).
  - Se reinicia el filtro cuyo sensor cambió de superficie (después de girar).
- **Calibración de R:** 30 a 50 lecturas crudas por sensor, a 20, 40 y 60 cm. Reportar el sesgo aparte.
  **Q:** probar 0.1, 1 y 4 cm²/paso.
- **Seguridad frontal:** una lectura frontal **cruda** de peligro detiene el robot aunque el filtro diga
  otra cosa.
- **Control Kp lateral:** dref = 20 cm, e = x̂ − dref, u = Kp·e, motores = base ± u (saturados).
  - Seguir pared derecha o izquierda; para la izquierda se invierte el signo.
  - Resolver tramo recto, esquina interior y esquina exterior (o cambio de contorno).
- **Comparación contra el filtro de media:**
  - fuera de línea, con la misma secuencia: sin filtro / media / Kalman;
  - en el robot, con el mismo tramo: media vs Kalman.
  - Métricas: MAE contra regla, dispersión, retardo, tiempo, paradas y pérdidas de pared.
- **Evidencia:** gráficas crudo vs filtrado; Q, R y P por sensor; código; video del contorno; tabla
  comparativa. **No** se exige que Kalman le gane a la media, pero sí explicar el resultado.

### Inciso B (30 %): YOLO con 8 clases + Kalman visual + alineación
- **Catálogo de 8 clases** aprobado por el docente.
  - Dataset tomado **con la ESP32-CAM a la altura del robot**: 30 a 60 imágenes por clase nueva, con
    variación de distancia, orientación, luz, fondo y oclusión, más imágenes negativas.
  - División 70/20/10 **por escena**, no por cuadros consecutivos del mismo video.
- **Entrenamiento por transferencia** (Ultralytics, imgsz 320).
- **Métricas por clase:** precision, recall, mAP50, mAP50-95, matriz de confusión y **latencia**
  (captura → inferencia → control).
- **Diagnóstico de errores** y correcciones, cambiando un factor a la vez. El test se usa solo al final.
- **Kalman en píxeles:** el centro horizontal de la caja, **un filtro por ID o pista**, en px².
  - R se calibra con un marcador fijo y Q con giros cortos.
- **Alineación visual Kp_cam:**
  - e = (cx_filt − c0)/(W/2), u = Kp_cam·e, limitado a ±45 PWM, con zona muerta de 0.05.
  - Se acepta como alineado cuando |e| < 0.05 en **3 imágenes nuevas consecutivas**.
- **Confirmación temporal:** 3 de 5 cuadros nuevos con el robot detenido, para la misma pista.
- **Localización del obstáculo:**
  1. Centrar el objeto con la cámara.
  2. Tomar un eco frontal nuevo compatible con el objeto (no con la pared de atrás).
  3. Proyectar la lectura a la celda.
- **Registro semántico sin duplicados:** si aparece la misma clase a 1 celda Manhattan o menos, es el
  mismo objeto; si hay ambigüedad, queda "en revisión".
- **Regla de diseño:** si YOLO falla, el ultrasonido sigue deteniendo y esquivando. Un objeto no
  reconocido queda en el mapa como ocupado y "desconocido".

### Inciso C (40 %): mapa autónomo, evasión, exploración y corrección de deriva
- **Capas del mapa:**
  - ocupación (−1 desconocida, 0 libre, 1 ocupada);
  - semántica (objeto, clase, celda, confianza, evidencia);
  - navegación (visitadas, pendientes, bloqueadas);
  - referencias (ID y pose).
  - Además, una **capa inflada** separada para planificar, según la huella del robot.
- **Proyección de lecturas:** función `impacto(X, Y, θ, sx, sy, α, d)` más **Bresenham** para las celdas
  intermedias.
  - No marcar como libre lo que está detrás de un reflector.
  - Un *timeout* no es ni pared ni espacio libre.
- **Evasión:** ante un eco frontal crudo de peligro, frenar sin esperar a YOLO ni a Kalman.
  - Un bloque cancelado **no** cuenta como 20 cm.
  - Se inspeccionan los lados y se busca un paso verificable.
- **Exploración por fronteras + BFS** sobre el mapa inflado. En cruces y extremos, rotar para mirar con
  la cámara.
  - **Termina** al cubrir la zona accesible y localizar los 3 objetos; no al ver 3 detecciones ni al
    volver al inicio.
- **Corrección de deriva en estaciones (anclas):**
  1. Aproximarse.
  2. Centrar el punto negro.
  3. Verificar perpendicularidad: con un patrón cuadrado calibrado (ArUco + solvePnP) o con una
     estación comprobada.
  4. Corregir la pose con la distancia frontal: `p_robot = p_marcador − d·n`.
  - Registrar antes y después. La corrección asistida se reporta como asistida.
  - **No se implementa un EKF de pose** en esta práctica: la pose es discreta (bloques) y se corrige
    con anclas.
- **Máquina de estados:** SEGUIR, OBSERVAR, EVITAR, ALINEAR, ANCLAR y PARAR. La seguridad frontal está
  siempre activa y nunca hay dos controladores mandando a los motores al mismo tiempo.
- **Exportación:** PNG/PDF del mapa, CSV de ocupación, CSV/JSON de objetos, ruta, leyenda, inicio,
  referencias y zonas desconocidas.
- **Validación:**
  - error de pose en estaciones **no** usadas para anclar;
  - error de ubicación de cada obstáculo (cm);
  - cobertura, falsos libres y falsos ocupados;
  - contactos, intervenciones y tiempo.

### Entregables
- **Reporte PDF:** montaje, catálogo, arquitectura, parámetros, experimentos, diagnóstico de YOLO,
  comparación y conclusiones. Las fotos y el plano del docente van solo *después* de la prueba.
- **Código y modelo:** Arduino y Python, configuración, pesos o instrucciones de reproducción, versiones
  de librerías y archivos de calibración.
- **Mapa:** PNG/PDF y CSV; objetos en CSV/JSON; escala, leyenda, inicio, recorrido, referencias y zonas
  desconocidas.
- **Bitácoras** con estos formatos exactos:
  ```
  seq,t_ms,estado,c,f,rumbo,sensor,z,x,P,K,valida
  img_seq,clase,track_id,conf,cx,cx_filtrado,celda_obj
  obj_id,clase,c,f,n_obs,estado,seq
  correccion,id,pose_antes,pose_despues,verificada
  obstaculo,seq,celda,maniobra,resultado
  ```
- **Video:** detección, frenado, identificación, evasión, búsqueda de referencias, corrección y mapa
  final. Indicar si la corrección fue autónoma o asistida.

---

## 2. Diferencias con lo que ya tenemos

| Tema | Lo que tenemos | Lo que pide el apunte | Acción |
|---|---|---|---|
| Kalman ultrasónico | `RobotKalman1D` con estado `[d, v]` | **Escalar de persistencia** (A = H = 1), P₀ = R, exponer K | Agregar `KalmanEscalar` a RobotESCOM igual al del apunte; dejar `[d, v]` como comparación opcional |
| Filtro de referencia | Mediana móvil (P2) | "Filtro **por media**" | Agregar `FiltroMedia` (media móvil de N) para la comparación; reportar también la mediana |
| Celda | 25 cm, mapa 10×10 en el UNO | **20 cm**, ~24×16 | Recalibrar `T_CELDA`; el mapa se mueve a la PC (2 KB de RAM no alcanzan) |
| Seguir pared | PD (KP 1.5, KD 2), dref 25 | **P** con dref 20 y Kp ≈ 2 PWM/cm | Usar Kp puro como pide el apunte; KD solo como mejora documentada |
| Mapa / exploración | Explorador en el UNO (votos −1/+3) | Ocupación + semántica + fronteras + BFS + capa inflada | Reescribir en Python (PC); reusar `mapa_logica.py` y `exportar_mapa.py` |
| YOLO | COCO preentrenado, 5 clases como órdenes | **8 clases propias**, métricas, ajuste fino | Dataset desde el robot + fine-tuning |
| Pose | Discreta por bloques, sin corrección | Discreta + **anclas** M1–M3 | Detector de punto negro + ArUco; corrección en estación |
| Investigación P1 | Proponía EKF de pose | "**No se implementa un EKF de pose**" | El EKF queda fuera; usar el Kalman escalar y anclas |

---

## 3. Arquitectura propuesta

```
 ┌──────── Arduino UNO (ejecutor + seguridad) ────────┐ UART  ┌──── ESP32-CAM ────┐ WiFi ┌──────────────── PC · Python (cerebro) ─────────────────┐
 │ RobotESCOM: motores, freno, 3×HC-SR04 por turnos   │──────▶│ video WS :82      │─────▶│ mision.py: máquina de estados SEGUIR/OBSERVAR/EVITAR/   │
 │ KalmanEscalar ×3 (+ media para comparar)           │       │ telemetría :83    │      │            ALINEAR/ANCLAR/PARAR                          │
 │ Primitivas: avanzar 1 bloque con Kp lateral,       │◀──────│ /cmd → "%…#"      │◀─────│ mapa.py: ocupación, semántica, navegación, inflada       │
 │ girar 90/180, giro corto, observar, parar          │  cmd  │ (reusar Práctica  │ cmd  │ explorar.py: fronteras + BFS                             │
 │ SEGURIDAD LOCAL: frontal crudo < umbral → freno,   │       │  C de la P2)      │      │ vision.py: YOLO 8 clases, KalmanPixel por pista,         │
 │ sin órdenes 1 s → alto, sin eco frontal → alto     │       └───────────────────┘      │            confirmación 3/5, punto negro + ArUco         │
 └────────────────────────────────────────────────────┘                                  │ bitacora.py: los 5 CSV del apunte · exportar.py: mapa    │
                                                                                         └──────────────────────────────────────────────────────────┘
```

**Por qué así:**
- El apunte pide que *"Arduino conserve la lógica de seguridad, adquisición de ultrasonidos y motores"* y
  que YOLO corra en la computadora.
- Un mapa de 24×16 con 4 capas no cabe en los 2 KB del UNO; en la P2 ya estábamos al límite con 10×10.
- La navegación es **por bloques y con paradas** (avanzar 20 cm, detenerse, observar, decidir). Así la
  latencia del WiFi (~200 ms) no afecta la seguridad, y cada captura queda ligada a una pose fija, como
  pide el apunte.

### Protocolo (borrador, extiende el de la Práctica C)
PC → UNO, vía ESP32 como `%…#`:

| Orden | Acción en el UNO |
|---|---|
| `A<pared>` | Avanzar **un bloque** de 20 cm con Kp lateral (`I`, `D` o `0` = sin pared). Termina con un evento |
| `G<L\|R\|U>` | Giro de 90° izquierda / derecha / 180°, por tiempo calibrado; reinicia los filtros de los lados |
| `T<±pwm>,<ms>` | Giro corto para la alineación visual (limitado por el UNO) |
| `O<n>` | Observar detenido: n rondas F/I/D y enviar crudo y filtrado |
| `P<clave>=<valor>` | Ajustar parámetros en vivo (Q, R, Kp, base, dref, umbral de freno) |
| `Z` / `S` | Reiniciar filtros / parar |

UNO → PC:
- `K,seq,t_ms,sensor,z,valida,x,P,K,pwmL,pwmR`: una línea por muestra. Es casi el formato de bitácora
  del inciso A.
- `E,seq,tipo,dato`: eventos `BLOQUE_OK`, `BLOQUE_CANCELADO,<fracción>`, `PELIGRO`, `GIRO_OK`,
  `SIN_PARED`, `CAMBIO_CONTORNO`.
- `H,…`: latido con estado y voltaje si se puede medir.

Ancho de banda: 3 sensores × ~13 Hz × ~45 B ≈ 1.8 KB/s, holgado para 115200 baudios.

---

## 4. Plan por inciso

### Inciso A
1. **Librería RobotESCOM v1.1:**
   - `KalmanEscalar` idéntico al del apunte, con `x_est`, `P_est`, `K` y `paso(z, valida)`, y Q/R
     configurables por sensor;
   - `FiltroMedia` (media móvil);
   - lectura **por turnos** no bloqueante (un sensor por llamada, con marca de tiempo).
2. **Sketch `Calibracion_R`:** 50 lecturas crudas por sensor a 20, 40 y 60 cm, en CSV por Serial.
   - Script `analizar_R.py`: media, sesgo, varianza (R) y gráfica.
3. **Script `comparar_filtros.py`:** con la misma secuencia grabada, sin filtro vs media(N) vs Kalman con
   Q = 0.1, 1 y 4.
   - Calcula MAE contra referencia, dispersión y retardo (escalón real: mover el robot o la pared).
4. **Sketch `SeguirPared_Kp`** (base del firmware final): Kp lateral, frenado frontal crudo, esquina
   interior/exterior y reinicio de filtros después de cada giro.
   - Ensayar con los tres filtros.
   - Reusar el lazo abierto, el resumen de error medio, los cambios de signo y el Serial Plotter de la
     Práctica A de la P2.
5. **Recalibrar movimiento a 20 cm:** `CM_POR_SEGUNDO`, `T_MUERTO_MS` y `T_GIRO90_MS`. Reusar el sketch
   `Calibracion_Robot` de la P2.

### Inciso B
1. **Catálogo de 8 clases.** El apunte **no** exige que sean distintas de COCO. Al contrario: recomienda
   *"seleccionar las cinco clases restantes entre categorías ya soportadas por los pesos disponibles"*
   (p. 22). En la versión de 6 h dice *"reutilizar pesos para las ocho clases"* (p. 49), y permite las
   clases de la práctica anterior (p. 4). Requisitos: objetos físicamente distintos, seguros, detectables
   por YOLO **y por el ultrasonido**, y aprobados por el docente.

   **Estrategia:** primero clases de COCO (sin entrenar). Solo se hace ajuste fino de las que fallen
   desde la vista baja de la ESP32-CAM. Aun así hace falta un **set de validación/test etiquetado desde
   el robot** (~15–20 imágenes por clase), porque las métricas por clase son obligatorias (pp. 25 y 48).

   | # | Objeto físico | Clase COCO | Eco / montaje |
   |---|---|---|---|
   | 1 | Botella grande opaca o garrafón | `bottle` | Ya usada en la P2 |
   | 2 | Mochila rellena | `backpack` | Buen reflector si está rellena |
   | 3 | Maleta pequeña | `suitcase` | Cara plana: eco excelente |
   | 4 | Balón grande inmovilizado | `sports ball` | Superficie curva: probar el eco |
   | 5 | Bolsa de mano rellena | `handbag` | Probar el eco |
   | 6 | Planta artificial en maceta | `potted plant` | Maceta estable |
   | 7 | Peluche grande | `teddy bear` | La tela absorbe: probar el eco; si falla, ponerle base rígida |
   | 8 | Señal de alto sobre una caja | `stop sign` | Clase de la P2; la caja da el eco (base documentada) |

   **Respaldo con ajuste fino** (si alguna de arriba falla): caja de cartón, cono o cubeta plástica.
   Para estas se parte de pesos COCO (`yolov8n.pt` / `yolo11n.pt`, `imgsz=320`) con 30–60 fotos por clase.
2. **Herramienta `capturar_dataset.py`:** reusa el WebSocket de `yolo_robot.py` y guarda cuadros QVGA
   con una tecla, organizados por escena.
   - Etiquetar con Label Studio, Roboflow o CVAT en formato YOLO.
   - `armar_dataset.py` divide 70/20/10 por escena y genera `data.yaml`.
3. **Entrenamiento y evaluación:** `entrenar.py` y `evaluar.py` con métricas por clase, matriz de
   confusión, barrido de `conf` (0.25, 0.45, 0.65) y latencia medida de punta a punta.
4. **`vision.py`:**
   - `detectar()` (formato del apunte), pistas por clase y proximidad (reusar el *tracker* de
     `yolo_robot.py`), `KalmanPixel` por pista y `confirmar()` 3 de 5;
   - detector de **punto negro** (OpenCV: umbral + circularidad) y de **ArUco** (ID y esquinas).
5. **Alineación:** `orden_visual()` → `T<±pwm>,<ms>`; se acepta con 3 cuadros nuevos dentro de la
   tolerancia.
   - Bitácora `img_seq,clase,track_id,conf,cx,cx_filtrado,celda_obj`.
6. **Localización del obstáculo:** centrar, `O5` para eco frontal, verificar compatibilidad y proyectar
   con `impacto()`.
   - Registro semántico con `buscar_mismo()`.

### Inciso C
1. **`mapa.py`:** capas, `impacto()` con los desplazamientos reales de los sensores
   (`ROBOT_LARGO_CM` y `ROBOT_ANCHO_CM` de `Config.h`), Bresenham, votos por celda (se reutiliza la idea
   −1/+3 con límite) y capa inflada.
   - Inflado: el robot mide 22.5 × 20 cm, más que una celda, así que se infla **1 celda**. Los pasillos
     necesitan ≥ 2 celdas (40 cm); avisar al montar.
2. **`explorar.py`:** fronteras (libre alcanzable junto a desconocida), BFS sobre libres e inflada,
   elección de frontera (la más cercana, con desempate por rumbo actual para girar menos) y una lista de
   cruces y zonas pendientes.
3. **`mision.py`:** la máquina de estados del apunte (pp. 44–45).
   - Toda decisión se toma **detenido**.
   - Un bloque cancelado no avanza la pose.
   - Después de cada giro: reinicio de filtros + ecos nuevos.
   - En cruces: rotar y mirar.
4. **Anclas:**
   - `anclas.json` (ficha: ID → celda, cara y distancia de parada);
   - estado ANCLAR: centrar el punto, revisar perpendicularidad con ArUco (yaw de `solvePnP` menor que
     un umbral) y validar con el eco frontal.
   - Corregir `p = p_M − d·n` y registrar `correccion,id,pose_antes,pose_despues,verificada`.
   - **Requiere calibrar la cámara** (tablero de ajedrez).
5. **`exportar.py`:** mapa PNG/PDF con leyenda, inicio, anclas, objetos, ruta y desconocidas; CSV de
   ocupación; JSON/CSV de objetos; y las 5 bitácoras.
6. **Simulador:** adaptar `simulador_robot.py` de la P2 al nuevo protocolo, con celdas de 20 cm,
   laberinto aleatorio, 3 objetos, anclas y ruido.
   - Así se prueba toda la lógica de la PC **sin el robot** y se generan laberintos distintos para
     probar la "generalización".

---

## 5. Estructura de carpetas propuesta

```
P3/Practicas/P1_Kalman_Mapeo/
├── PLAN.md                     (este archivo)
├── 1_UNO/
│   ├── Calibracion_R/          sketch: lecturas crudas a CSV
│   ├── SeguirPared_Kp/         inciso A (y base del firmware final)
│   └── Robot_Mapeo/            firmware final: primitivas + seguridad + telemetría K/E/H
├── 2_ESP32/
│   └── CameraWebServer_P3/     copia de CameraWebServer_Telemetria (P2-C) con el protocolo nuevo
├── 3_PC/
│   ├── analizar_R.py  comparar_filtros.py          inciso A
│   ├── capturar_dataset.py armar_dataset.py entrenar.py evaluar.py   inciso B
│   ├── vision.py  mapa.py  explorar.py  mision.py  bitacora.py  exportar.py  robot_link.py
│   ├── simulador.py            sin robot
│   ├── anclas.json  config.yaml
│   └── requirements.txt
├── dataset/                    (no subir imágenes pesadas a git si es mucho; .gitignore)
├── datos/                      CSV de calibración y corridas
└── reporte/                    fuente del PDF (mismo estilo que la investigación)
```

Las librerías del UNO vienen de `Librerias/RobotESCOM`; nada se copia por sketch.

---

## 6. Orden de trabajo

| Fase | Qué | ¿Necesita robot? |
|---|---|---|
| 0 | RobotESCOM v1.1 (`KalmanEscalar`, `FiltroMedia`, lectura por turnos); protocolo; esqueleto de `3_PC`; simulador | No |
| 0 | `mapa.py` + `explorar.py` + `mision.py` probados en el simulador con laberintos aleatorios | No |
| 1 | Calibración: R por sensor, movimiento a 20 cm, giros, umbral de frenado a la velocidad real | Sí |
| 2 | Inciso A completo: Kp lateral, esquinas, comparación media vs Kalman, gráficas, video | Sí |
| 3 | Probar las 8 clases COCO con la ESP32-CAM a la altura del robot (**empezar ya**); set de validación/test etiquetado; ajuste fino solo de las que fallen | Solo la cámara |
| 4 | Inciso B: Kalman de píxeles, alineación, confirmación 3/5, localización de objetos | Sí |
| 5 | Inciso C: integración, anclas (calibrar la cámara), exploración real, exportación | Sí |
| 6 | Ensayos con montaje variable, demo, reporte y video | Sí |

**Ruta crítica:** validar las 8 clases con fotos reales desde el robot (fase 3). Si alguna clase COCO
falla desde la vista baja, hay que cambiarla o entrenarla antes de cerrar el catálogo con el docente. La fase 0 se puede hacer completa ahora mismo sin hardware.

---

## 7. Riesgos

| Riesgo | Mitigación |
|---|---|
| El ESP32 se reinicia al mover motores (brownout, visto en la P2) | Baterías cargadas, capacitor de 470–1000 µF junto al ESP32, `FRENO_PWM` más bajo; la PC tolera reconexiones |
| Celdas de 20 cm con un robot de 22.5 cm | Inflar 1 celda; pedir pasillos ≥ 40 cm; giros sobre su eje (radio 15 cm) |
| Objetos con mal eco (pelota, cono, peluches) | Probar el eco **antes** de cerrar el catálogo; cambiar los que fallen |
| YOLO confunde clases con la vista baja | Dataset propio desde el robot + negativas del salón |
| Giros por tiempo que no dan 90° | Recalibrar con la batería real; alinear con la pared lateral; anclas |
| El punto negro no da perpendicularidad | ArUco + `solvePnP` (requiere calibrar la cámara); si no, estación asistida (documentada) |
| D1 a 5 V hacia el GPIO15 del ESP32 | Divisor de voltaje (ya documentado en la P2-C) |

---

## 8. Preguntas para el profesor
1. ¿Fecha de entrega y de demostración? ¿Cuántas sesiones de laboratorio?
2. ¿Tamaño de la zona y de la cuadrícula del montaje real? ¿Ancho mínimo de los pasillos?
3. ¿Se permite ArUco junto al punto negro para la corrección autónoma?
4. ¿Fecha límite para aprobar el catálogo de 8 clases?
5. ¿El mapa debe dibujarse en vivo o basta con exportarlo al final de la corrida?
6. ¿Se puede usar la mediana además de la media en la comparación del inciso A?

---

## 9. Siguiente paso inmediato
Fase 0, sin robot:
1. RobotESCOM v1.1: `KalmanEscalar` (fiel al apunte, con prueba contra el ejemplo numérico de la p. 13:
   20 → 22.22 → 20.34 cm), `FiltroMedia` y lectura por turnos.
2. Sketch `Calibracion_R` + `analizar_R.py`, para llegar al laboratorio y medir R en 25 minutos.
3. Esqueleto de `3_PC` (`mapa.py` con `impacto()` + Bresenham + fronteras/BFS) y el simulador.
