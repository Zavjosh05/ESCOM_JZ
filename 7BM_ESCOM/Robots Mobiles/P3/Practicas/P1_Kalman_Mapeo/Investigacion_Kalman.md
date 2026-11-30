# Práctica 1 (Parcial 3): Filtro de Kalman en robótica móvil

> La versión para entregar es **`Investigacion_Kalman.pdf`**, que se arma desde
> `fuente_pdf/investigacion.html` con `python fuente_pdf/construir.py`. Este `.md` es el borrador
> en texto plano; si se cambia algo, cambiarlo en el HTML.

**Preguntas a responder**

1. ¿Qué es el filtro de Kalman?
2. ¿Cómo se implementa para seguimiento de trayectorias?
3. ¿Cuál es su relevancia en robótica móvil?
4. ¿Cómo se complementa con algoritmos de IA?
5. ¿Cómo se implementa para hacer mapas con robots móviles?

Además, en la sección 6 se aterriza todo a la **parte práctica**: mapear el salón con la cámara
(ESP32-CAM) y los tres HC-SR04, con un modelo de IA y corrigiendo con Kalman tanto el video como la
trayectoria.

Las gráficas salen de `kalman_demos.py` (en esta misma carpeta), una simulación con
numpy y matplotlib:

```powershell
python kalman_demos.py
```

---

## 1. ¿Qué es el filtro de Kalman?

El filtro de Kalman (Rudolf E. Kálmán, 1960) es un **estimador recursivo**: combina

* lo que **predice un modelo** de cómo evoluciona el sistema (por ejemplo "si mandé PWM 120 durante 0.5 s,
  avancé unos 22 cm"), y
* lo que **mide un sensor** (por ejemplo el HC-SR04 dice que la pared está a 47 cm),

pesando cada fuente según **qué tanta incertidumbre tiene**. El resultado es una estimación
mejor que cualquiera de las dos por separado. Además da la **media** del estado y su **covarianza**, o sea,
cuánto confía en ella.

Es *recursivo* porque no guarda el historial de mediciones: solo necesita el estado anterior y su
covarianza. Por eso cabe incluso en un Arduino UNO.

Si el sistema es **lineal** y los ruidos son **gaussianos de media cero**, el filtro de Kalman es el
estimador óptimo: minimiza el error cuadrático medio. Si no se cumple, sigue siendo el mejor estimador
*lineal*.

### 1.1 Modelo

| Símbolo | Significado | Ejemplo en nuestro robot |
|---|---|---|
| **x** | estado (lo que se quiere estimar) | distancia a la pared y su velocidad; o la pose (x, y, θ) |
| **u** | entrada de control | PWM o velocidad comandada (v, ω) |
| **z** | medición | lectura del HC-SR04, centro del bounding box de YOLO |
| **F** | modelo de transición | `d_k = d_{k-1} + v·Δt` |
| **B** | cómo afecta el control | `x += v·Δt·cosθ` |
| **H** | qué parte del estado mide el sensor | el ultrasónico mide solo `d`, no `v` |
| **Q** | ruido de **proceso** (qué tan malo es el modelo) | patinan las ruedas, el motor derecho es más débil |
| **R** | ruido de **medición** (qué tan malo es el sensor) | σ ≈ 1–2 cm del HC-SR04 |
| **P** | covarianza del estado (incertidumbre actual) | crece al predecir y baja al medir |

```
x_k = F·x_{k-1} + B·u_k + w_k        w ~ N(0, Q)   (modelo)
z_k = H·x_k + v_k                    v ~ N(0, R)   (sensor)
```

### 1.2 Algoritmo (dos pasos que se repiten)

**Predicción**: con el modelo, antes de ver la medición.

```
x⁻ = F·x + B·u
P⁻ = F·P·Fᵀ + Q                 ← la incertidumbre CRECE
```

**Corrección**: cuando llega una medición.

```
y = z − H·x⁻                    innovación: lo que el sensor dice que el modelo no predijo
S = H·P⁻·Hᵀ + R                 incertidumbre de esa innovación
K = P⁻·Hᵀ·S⁻¹                   ganancia de Kalman
x = x⁻ + K·y
P = (I − K·H)·P⁻                ← la incertidumbre BAJA
```

**Intuición de la ganancia** (caso escalar): `K = P⁻ / (P⁻ + R)`.

* Sensor muy bueno (R → 0): K → 1 y el filtro le cree a la medición.
* Sensor muy malo (R → ∞): K → 0 y el filtro le cree al modelo.
* Si pasa mucho tiempo sin medir, P⁻ crece, K sube y la siguiente medición pesa más.

`Q` y `R` son las **perillas** del filtro: Q grande lo hace rápido pero ruidoso, R grande lo hace suave pero
con retraso.

### 1.3 Variantes

| Variante | Cuándo se usa | Idea |
|---|---|---|
| **KF** (lineal) | Modelo y sensor lineales | Ecuaciones de arriba |
| **EKF** (extendido) | No lineal pero "suave": robot diferencial (cos θ, sin θ), sensor rango-ángulo | Linealiza con jacobianos `F = ∂f/∂x` y `H = ∂h/∂x` en la estimación actual |
| **UKF** (unscented) | Muy no lineal | Propaga 2n+1 "puntos sigma" por el modelo real; no necesita jacobianos |
| **Filtro de información** | Muchas mediciones, SLAM grande | Usa P⁻¹ (matriz dispersa) |
| **Filtro de partículas** (MCL) | Distribuciones multimodales: "puedo estar en cualquiera de dos pasillos iguales" | Muchas hipótesis con pesos; no es Kalman, pero es la misma familia bayesiana |

Todas son casos del **filtro de Bayes**: predecir con el modelo de movimiento y corregir con el
modelo de sensor. Es la idea central de *Probabilistic Robotics* (Thrun, Burgard y Fox).

### 1.4 Ejemplo: Kalman 1D sobre un HC-SR04

Estado `x = [d, ḋ]` (distancia y velocidad de acercamiento) y modelo de velocidad casi constante:

```
F = | 1  Δt |      H = [1  0]      R = σ_sensor²      Q = σ_a² · | Δt⁴/4  Δt³/2 |
    | 0   1 |                                                    | Δt³/2  Δt²   |
```

Hay dos detalles que importan con el HC-SR04:

* **Sin eco (`SIN_LECTURA`)**: solo se hace la predicción y se salta la corrección. El filtro sigue dando
  una estimación y su P crece.
* **Ecos espurios** (rebotes en patas de sillas, otro sensor): son *outliers* y el Kalman normal no los
  soporta porque asume ruido gaussiano. Se agrega una **compuerta de Mahalanobis**: si `y²/S > 6.63`
  (χ² con 1 grado de libertad al 99 %), la medición se descarta.

![Kalman 1D vs mediana](img/A_kalman_ultrasonico.png)

En la simulación (robot acercándose a 15 cm/s, σ = 1.5 cm, 4 % sin eco y 4 % de ecos espurios):

| Método | RMSE |
|---|---|
| Lectura cruda | 32 cm (por los ecos espurios) |
| Mediana móvil de 5 (la que usamos en la P2) | 2.6 cm, con **retraso** |
| Kalman `[d, v]` + compuerta | **0.7 cm**, sin retraso, y además estima la velocidad |

La mediana va "atrás" de la distancia real porque mira lecturas viejas. Kalman no tiene ese
problema porque **sabe que el robot se mueve** y predice hacia dónde.

Versión para el UNO (cabe sin problema: 6 `float` por sensor):

```cpp
// Kalman1D.h  — estado [d, v], unidades cm y s
class Kalman1D {
 public:
  Kalman1D(float sigmaSensor = 1.5f, float sigmaAcel = 10.0f)
      : R(sigmaSensor * sigmaSensor), qa(sigmaAcel * sigmaAcel) { reiniciar(); }

  void reiniciar() { listo = false; v = 0; P00 = 25; P01 = 0; P11 = 100; }

  // z en cm (o SIN_LECTURA), dt en segundos. Regresa la distancia estimada.
  float actualizar(float z, float dt) {
    bool valida = lecturaValida(z);
    if (!listo) {
      if (!valida) return SIN_LECTURA;
      d = z; listo = true; return d;
    }
    // --- Predicción ---
    float dt2 = dt * dt, dt3 = dt2 * dt, dt4 = dt3 * dt;
    d += v * dt;
    P00 += 2 * dt * P01 + dt2 * P11 + qa * dt4 / 4;
    P01 += dt * P11 + qa * dt3 / 2;
    P11 += qa * dt2;
    if (!valida) return d;                       // sin eco: solo predice
    // --- Corrección ---
    float y = z - d;
    float S = P00 + R;
    if (y * y > 6.63f * S) return d;             // compuerta: eco espurio
    float K0 = P00 / S, K1 = P01 / S;
    d += K0 * y;
    v += K1 * y;
    P11 -= K1 * P01;                             // (I - K H) P, en este orden
    P01 -= K0 * P01;
    P00 -= K0 * P00;
    return d;
  }
  float velocidad() const { return v; }

 private:
  float R, qa, d = 0, v = 0, P00, P01, P11;
  bool listo;
};
```

Con el robot quieto, `σ_a` puede ser chico (5–10 cm/s²). Si el robot gira, la distancia lateral
cambia de golpe, así que conviene **reiniciar** el filtro después de cada giro de 90° o subir `σ_a`.

---

## 2. ¿Cómo se implementa para seguimiento de trayectorias?

"Seguimiento de trayectorias" tiene dos sentidos, y en la parte práctica se usan los dos:

* **(a) Estimar la trayectoria de algo**: la del propio robot (dónde estoy) o la de un objeto en el video
  (dónde está la persona o la silla que detectó YOLO).
* **(b) Hacer que el robot siga una trayectoria deseada**: el controlador necesita la pose estimada `x̂`
  para calcular el error `e = x_ref − x̂`. Si `x̂` es mala, el control también lo es.

### 2.1 Receta general

1. **Elegir el estado.** Posición y, si importa, velocidad, ángulo o tamaño.
2. **Elegir el modelo de movimiento.**
   * *Velocidad constante (CV)*: `p_k = p_{k-1} + v·Δt`. Es el modelo típico para objetos en video.
   * *Aceleración constante (CA)*: para objetos que frenan o aceleran.
   * *Cinemática del robot diferencial* (uniciclo), con entrada `u = (v, ω)`:

     ```
     x_k = x + v·Δt·cos θ
     y_k = y + v·Δt·sin θ
     θ_k = θ + ω·Δt
     ```
     Como es no lineal, se usa **EKF**, con
     `F = [[1, 0, −vΔt·sinθ], [0, 1, vΔt·cosθ], [0, 0, 1]]`.
3. **Elegir el modelo de medición `h(x)`** y su `R`:
   * Ultrasónico contra una pared conocida: `h(x) =` distancia del rayo del sensor a la pared.
   * Landmark visto por la cámara (ArUco o una detección): rango `r = √(Δx²+Δy²)` y ángulo
     `φ = atan2(Δy, Δx) − θ`.
   * Detección en imagen: `z = [cx, cy]` o `[cx, cy, w, h]` del bounding box.
4. **Sintonizar Q y R**. R se mide con el sensor quieto: es la varianza de 100 lecturas. Q se saca
   de qué tan repetible es el movimiento (sección 6.4).
5. **Manejar los casos reales**: mediciones faltantes (solo predecir), outliers (compuerta), y el
   **retraso** del video (predecir hacia adelante el tiempo de latencia).

### 2.2 Trayectoria del robot SIN encoders (nuestro caso)

En la práctica B de la P2, el robot avanzaba **por tiempo**:
`T_CELDA_MS = T_MUERTO_MS + CELDA_CM / CM_POR_SEGUNDO`, con giros de `T_GIRO90_MS`. Eso es *odometría por
tiempo* (dead reckoning). Funciona, pero el error **se acumula sin límite**: si cada giro de 90° se pasa
un 6 %, después de 8 giros el robot cree que va al norte y en realidad va casi 45° desviado.

El EKF usa exactamente ese modelo por tiempo como **predicción** y los ultrasónicos contra las paredes
como **corrección**:

![EKF de pose y mapa](img/C_ekf_pose_y_mapa.png)

En la simulación (dos vueltas a un rectángulo; el robot real avanza 8 % menos y gira 6 % de más):

| | Error final de posición | Error final de rumbo |
|---|---|---|
| Odometría por tiempo | 86 cm | 45° |
| EKF + 3 ultrasónicos | **10 cm** | **4°** |

Además, la compuerta descartó 38 lecturas que venían del obstáculo (la caja del centro), que el EKF
no conoce como pared. Así el obstáculo no "empuja" la pose.

### 2.3 Trayectoria de un objeto en video

El ESP32-CAM entrega ~10–15 fps y YOLO a veces no detecta, detecta con jitter de varios píxeles o pierde
el objeto cuando algo lo tapa. Un Kalman de velocidad constante sobre el centro del bounding box:

* **suaviza** el jitter: en la simulación bajó el error de 7.3 px a 4.9 px,
* **sigue dando posición** cuando no hay detección, por predicción (los puntos rojos),
* **predice** dónde buscar en el siguiente frame, lo que sirve para asociar detecciones (sección 4).

![Kalman en video](img/B_kalman_video.png)

Ojo: durante una oclusión de 1 s el error crece hasta ~77 px porque el modelo CV extrapola en línea
recta y el objeto iba en curva. Por eso, si pasan muchos frames sin detección, se **da de baja** la
pista. SORT, por ejemplo, la borra después de unos cuantos frames.

En OpenCV ya existe `cv2.KalmanFilter`, y en Python está la librería `filterpy` (`KalmanFilter`,
`ExtendedKalmanFilter`, `UnscentedKalmanFilter`).

---

## 3. ¿Cuál es su relevancia en robótica móvil?

En robótica móvil **ningún sensor es suficiente por sí solo**:

| Sensor | Bueno para | Malo para |
|---|---|---|
| Odometría (tiempo o encoders) | Corto plazo, alta frecuencia | El error se acumula sin límite |
| IMU / giroscopio | Rumbo a corto plazo | Deriva (bias) |
| Ultrasónico (HC-SR04) | Distancia absoluta a superficies planas, barato | Cono ancho de ~15°, rebotes en ángulo, ecos cruzados, depende de la temperatura |
| Cámara | Mucha información (qué objeto es, landmarks) | No mide distancia directa (monocular), le afectan la luz y la latencia |
| GPS (exteriores) | Posición absoluta | ±2–5 m; en interiores no sirve |

El filtro de Kalman es la herramienta estándar de **fusión sensorial**: junta sensores
complementarios en una sola estimación con su incertidumbre. Aparece en:

* **Localización**: odometría + IMU + sensores externos. En ROS, el paquete `robot_localization`
  es un EKF/UKF para eso.
* **SLAM**: EKF-SLAM, FastSLAM (que usa un EKF por landmark) y los sistemas visual-inerciales
  (MSCKF, VINS).
* **Navegación y control**: el controlador (PID, pure pursuit, MPC) trabaja sobre la pose estimada.
* **Seguimiento de objetos y personas**: evasión de obstáculos dinámicos y robots que siguen a
  alguien.
* **Vehículos autónomos y drones**: navegación inercial y fusión de radar, lidar y cámara. El
  filtro se usó en el programa Apollo para estimar la trayectoria.

También da cosas que un filtro de mediana o promedio no:

1. **Incertidumbre explícita (P).** El robot sabe cuándo *no* sabe dónde está. Ejemplo: si P es
   grande, no marcar celdas del mapa con mucha confianza.
2. **Manejo natural de sensores a distintas frecuencias** (predice a 10 Hz y corrige cuando llega
   cada sensor) y de **mediciones faltantes**.
3. **Detección de fallas**: si la innovación normalizada `y²/S` es grande muchas veces seguidas,
   un sensor está fallando o el modelo está mal.
4. **Costo bajo**: un 1D corre en el UNO y un EKF de 3 estados sobra en la PC.

**Limitaciones que hay que mencionar:**

* Supone ruido de **media cero**. Un error **sistemático** no se corrige: el HC-SR04 calibrado a
  otra temperatura, porque `c ≈ 331.3 + 0.606·T m/s`, o un motor siempre más débil. Eso se
  **calibra** antes, o se mete como estado extra (estimar el bias).
* EKF puede **divergir** si la linealización es mala (errores grandes en θ) o si Q es muy chica
  (el filtro se vuelve "terco").
* Solo representa **una hipótesis** (gaussiana unimodal). Para ambigüedades, como "¿estoy en esta
  esquina o en la de enfrente?", se necesita un filtro de partículas.

---

## 4. ¿Cómo se complementa con algoritmos de IA?

Kalman e IA no compiten, se complementan. La IA (redes neuronales) es buena para **interpretar**
datos complejos, como imágenes. Kalman es bueno para **razonar en el tiempo con incertidumbre**, con
un modelo físico. Las formas típicas de combinarlos:

### 4.1 La IA como "sensor" y Kalman como filtro temporal (la más útil para la práctica)

La red procesa cada frame por separado y no tiene memoria. Kalman le agrega la continuidad
temporal.

* **Tracking multi-objeto** (*tracking-by-detection*):
  * **SORT** (Bewley et al., 2016): YOLO detecta, un Kalman CV por objeto con estado
    `[u, v, s, r, u̇, v̇, ṡ]` (centro, área, proporción) predice, y se **asocian** predicciones con
    detecciones por IoU y el algoritmo húngaro.
  * **DeepSORT** (Wojke et al., 2017): igual, más un *embedding* de apariencia (otra red) para no
    confundir objetos cuando se cruzan.
  * **ByteTrack** (2022) y **OC-SORT** (2023): también usan Kalman y aprovechan detecciones de baja
    confianza. Ultralytics ya trae `model.track(..., tracker="bytetrack.yaml")`, o sea, YOLO +
    Kalman en una línea.
* **Profundidad monocular** (MiDaS, Depth Anything): una red estima la profundidad de cada pixel
  del ESP32-CAM. Es ruidosa y con escala incierta, pero se puede **fusionar con el ultrasónico
  frontal** en un Kalman: el ultrasónico da la escala absoluta en el centro y la red da la forma.
* **Distancia a objetos detectados**: con el modelo pinhole, `Z ≈ f · H_real / h_bbox`, YOLO da una
  distancia aproximada a una silla o persona de tamaño conocido. Esa medición ruidosa entra al
  Kalman.
* **Segmentación de piso / espacio libre** (por ejemplo YOLO-seg): marca qué partes de la imagen
  son piso transitable y da celdas *libres* para el mapa.

### 4.2 Kalman para que la IA sea más estable o más barata

* Suavizar las salidas de la red (cajas que "tiemblan", clases que parpadean).
* **Predecir la región de interés** del siguiente frame para correr la red solo ahí, y saltarse
  frames: correr YOLO cada 3 frames y predecir con Kalman los otros 2. Es importante cuando la PC va
  justa.
* **Compensar la latencia** del stream WiFi (100–300 ms): predecir con Kalman dónde estará el
  objeto *ahora* y no donde estaba cuando se tomó el frame.

### 4.3 IA para mejorar al Kalman

* **Aprender Q y R** a partir de datos, o hacerlas adaptativas según el contexto. Ejemplo: subir R
  del ultrasónico cuando la cámara ve que la pared está en ángulo.
* **KalmanNet** (Revach et al., 2022): una red recurrente aprende la *ganancia* K cuando el modelo
  de ruido no se conoce bien, pero conserva la estructura predicción/corrección.
* **Filtros diferenciables** (Backprop KF, Haarnoja et al., 2016; filtros de partículas
  diferenciables): se entrena la red de percepción *junto* con el filtro.
* **Odometría aprendida**: una red estima el movimiento entre frames (odometría visual) y lo usa
  como entrada `u` del EKF.

### 4.4 IA para decidir con lo que estima Kalman

El estado estimado y el mapa son la entrada de la parte de decisión:

* Exploración por **fronteras** (ir a la frontera entre lo conocido y lo desconocido), A* o D*
  sobre la rejilla.
* **Aprendizaje por refuerzo**, con la pose y el mapa estimados como observación.
* **Mapas semánticos**: cada celda guarda *qué* hay (mesa, silla, persona) según YOLO. Los objetos
  dinámicos, como las personas seguidas con Kalman, **no** se agregan al mapa de ocupación.

### 4.5 ¿Por qué no solo IA (por ejemplo una LSTM) en lugar de Kalman?

Una red recurrente puede aprender a filtrar, pero necesita muchos datos etiquetados y no da una
incertidumbre calibrada. Además, se puede comportar raro fuera de lo que vio en el entrenamiento.
Kalman es interpretable, no necesita entrenamiento, corre en un microcontrolador y tiene garantías
si el modelo es razonable. Lo común es lo **híbrido**: la red percibe y Kalman da la continuidad
temporal.

---

## 5. ¿Cómo se implementa para hacer mapas con robots móviles?

Para hacer un mapa se necesitan dos cosas: **dónde está el robot** (pose) y **qué ve desde ahí**.
Si la pose está mal, el mapa sale "embarrado": la misma pared aparece en varios lugares. En la gráfica
de la sección 2.2, compara el mapa con la pose de odometría (la caja está corrida y deformada) contra el
mapa con la pose del EKF (la caja sale en su lugar).

Hay tres formas de usar Kalman para mapear, de menor a mayor complejidad:

### 5.1 Mapeo con pose filtrada + rejilla de ocupación (la recomendada para la práctica)

1. Un **EKF de pose** (sección 2.2) estima `(x, y, θ)` con odometría por tiempo + ultrasónicos (+ cámara).
2. Con esa pose, cada lectura actualiza una **rejilla de ocupación** (Elfes, 1989; Moravec y Elfes,
   1985, que la propusieron justamente para sonares) en forma de **log-odds**:

   ```
   l(celda) ← l(celda) + log( p(ocupada | z) / (1 − p(ocupada | z)) ) − l₀
   p(celda) = 1 − 1 / (1 + e^l)
   ```
   * Celdas **antes** del eco, dentro del cono del sensor: se restan (libres).
   * Celdas **en el arco** a la distancia medida: se suman (ocupadas).
   * Se limita `l` a ±L para que el mapa pueda cambiar si algo se mueve.

   El mapa de la práctica B de la P2 (−1 libre, +3 ocupada, límite ±10) **ya era una rejilla de
   log-odds** con valores enteros. Lo que cambia ahora es que la pose viene del EKF y no solo de
   contar celdas.
3. **Modelo inverso del HC-SR04**: el cono es de ~15°, así que una lectura de 100 cm dice "hay algo en
   un arco de ~26 cm de ancho a 1 m", no un punto. Lo correcto es repartir la evidencia sobre el arco.
   Además, si la incidencia es muy oblicua (más de ~30–40°), el eco rebota y el sensor no ve la pared.
4. **Bonus**: se puede pesar la actualización por la incertidumbre de la pose. Si `P` es grande, se
   suma menos.

Esta forma **no es SLAM completo** (el mapa no corrige la pose), pero en un salón rectangular las
paredes son conocidas o fáciles de estimar al inicio y funciona muy bien.

### 5.2 EKF-SLAM (localización y mapeo simultáneos)

El mapa se mete **dentro del estado** del Kalman, como landmarks:

```
x = [x_r, y_r, θ_r,  m1x, m1y,  m2x, m2y, ...]       P de (3+2N) × (3+2N)
```

* **Predicción**: solo cambia la parte del robot (los landmarks no se mueven).
* **Corrección** al ver el landmark *j* con rango-ángulo `z = [r, φ]`:

  ```
  Δx = mjx − x_r,  Δy = mjy − y_r,  q = Δx² + Δy²
  h  = [ √q ,  atan2(Δy, Δx) − θ_r ]

  H (filas, columnas robot | columnas landmark j):
     [ −Δx/√q  −Δy/√q   0 |  Δx/√q   Δy/√q ]
     [  Δy/q   −Δx/q   −1 | −Δy/q    Δx/q  ]
  ```
* **Landmark nuevo**: se inicializa con `mx = x_r + r·cos(φ+θ_r)`, `my = y_r + r·sin(φ+θ_r)` y se
  agranda P.
* **Clave**: P guarda la **correlación** entre la pose y los landmarks. Al **volver a ver** un landmark
  viejo (cerrar el lazo), se corrigen la pose *y todos los landmarks* a la vez.
* **Costo**: O(N²) por actualización. Sirve para decenas de landmarks, no para miles.

¿Qué usar como landmarks en el salón?

* **Marcadores ArUco** pegados en las paredes. OpenCV los detecta y da distancia y ángulo con la
  cámara calibrada. No son IA, pero son el landmark más confiable con un ESP32-CAM.
* **Objetos detectados por YOLO** que no se mueven (pizarrón, puerta, escritorio), con la distancia
  por tamaño del bounding box o por profundidad monocular.
* **Paredes como líneas** `(ρ, α)` estimadas con los ultrasónicos laterales cuando el robot va
  paralelo a una pared.

### 5.3 Otras formas

* **FastSLAM** (Montemerlo et al., 2002): un filtro de partículas para la trayectoria y **un EKF
  pequeño de 2×2 por landmark** en cada partícula. Escala mejor que EKF-SLAM.
* **GraphSLAM / optimización de grafos** (g2o, GTSAM; ORB-SLAM usa *bundle adjustment*): no es
  Kalman, pero es lo que usan los sistemas modernos de lidar y cámara.
* **Kalman por celda**: en mapas de elevación o distancia, cada celda guarda una media y una
  varianza y se actualiza con un Kalman 1D. Es literalmente el mismo filtro del ejemplo 1.4, pero
  aplicado a cada celda.
* **Visual-inertial (MSCKF, VINS-Mono)**: EKF con cámara + IMU. Es lo que usan drones y celulares
  (ARCore, ARKit).

---

## 6. De la investigación a la práctica

> *"Que el robot pueda mapear el salón usando cámara y sensores ultrasónicos, implementando un modelo de
> IA a definir y corrigiendo sus mediciones con el filtro de Kalman tanto para video como para
> seguimiento de trayectoria."*

### 6.1 Arquitectura propuesta (sobre lo que ya funciona de la P2)

```
 ┌──────────── Arduino UNO ────────────┐  UART  ┌──────── ESP32-CAM ────────┐  WiFi  ┌──────────────── PC (Python) ───────────────────┐
 │ Motores (MotoresFreno)              │ ─────▶ │ video MJPEG / WebSocket   │ ─────▶ │ 1. YOLO (+ ByteTrack/SORT = Kalman en video)    │
 │ 3×HC-SR04 → mediana → Kalman1D      │        │ /telemetry  /cmd          │        │ 2. ArUco / distancia por bbox → landmarks       │
 │ Envía: t, d_F, d_I, d_D, v, ω, Δt   │ ◀───── │ (ya hecho en Práctica C)  │ ◀───── │ 3. EKF de pose (predicción: v, ω del UNO;       │
 │ Movimiento por tiempo (Movimiento.*)│  cmd   └───────────────────────────┘  cmd   │    corrección: ultrasónicos + landmarks)        │
 └─────────────────────────────────────┘                                              │ 4. Rejilla de ocupación log-odds con pose EKF   │
                                                                                       │ 5. Capa semántica (qué detectó YOLO y dónde)    │
                                                                                       │ 6. Exploración (fronteras) → comandos al robot  │
                                                                                       └─────────────────────────────────────────────────┘
```

* **En el UNO** (2 KB de RAM): solo el Kalman 1D por sensor y el control de motores. La
  telemetría debe llevar **marca de tiempo** (`millis()`) y el **comando realmente ejecutado**
  `(v, ω, Δt)`, porque esa es la entrada `u` del EKF.
* **En la PC**: el EKF de pose, el mapa y la IA. El EKF de 3 estados cabría en el UNO, pero la
  rejilla grande y la fusión con video no.
* **Sincronización**: frame y lecturas deben compartir marca de tiempo, o al menos se debe medir la
  latencia del stream para compensarla con la predicción.

### 6.2 "Modelo de IA a definir": opciones

| Opción | Qué aporta al mapa | Costo | Comentario |
|---|---|---|---|
| **YOLOv8n / YOLO11n** (detección) | Obstáculos con clase (silla, mesa, persona, mochila) | Bajo en PC | **Ya lo tienen funcionando** (P2 `Robot_YOLO`). Con `model.track()` sale el Kalman de video casi gratis |
| **YOLO-seg** (segmentación) | Piso libre vs obstáculo por pixel | Medio | Mejor para marcar celdas *libres* |
| **Depth Anything V2 Small / MiDaS small** | Profundidad por pixel (relativa) | Medio-alto | Fusionar con el ultrasónico frontal para escala absoluta |
| **Clasificador de celdas / escenas** | "Pasillo", "esquina", "puerta" | Bajo | Útil si el profe pide reconocer zonas |

**Propuesta mínima viable**: YOLO + ByteTrack (Kalman en video), distancia a objetos por tamaño
del bounding box o con ArUco, y EKF de pose con ultrasónicos. Depth Anything queda como mejora.

### 6.3 Dónde va cada Kalman (para el reporte)

| # | Filtro | Estado | Predicción | Corrección | Dónde corre |
|---|---|---|---|---|---|
| 1 | Kalman 1D por ultrasónico | `[d, ḋ]` | velocidad constante | lectura HC-SR04 (+ compuerta) | UNO |
| 2 | Kalman por objeto en video | `[cx, cy, w, h, ċx, ċy, ẇ, ḣ]` | velocidad constante | bounding box de YOLO | PC |
| 3 | EKF de pose | `[x, y, θ]` | comandos `(v, ω)` calibrados (`CM_POR_SEGUNDO`, `T_GIRO90_MS`) | ultrasónicos vs paredes, landmarks | PC |
| 4 | (Opcional) EKF-SLAM | pose + landmarks ArUco | igual que 3 | rango-ángulo de cada ArUco | PC |

### 6.4 Experimentos para sintonizar (hacerlos antes de la práctica)

1. **R de cada HC-SR04**: robot quieto frente a una pared a 30, 60, 100 y 150 cm, con 100 lecturas
   cada vez. La *media* contra la cinta métrica da el **bias** (calibrar) y la *varianza* da **R**.
   Repetir con la pared a 0°, 20° y 40° para ver a partir de qué ángulo se pierde el eco.
2. **Q del movimiento**: avanzar "1 m" por tiempo 10 veces y medir con cinta la dispersión
   (`σ_v`). Girar 90° 10 veces y medir el ángulo real (`σ_θ`). Hacerlo con batería llena y baja.
3. **Cámara**: calibrar con tablero de ajedrez (`cv2.calibrateCamera`) para tener la focal `f`
   (necesaria para distancia por tamaño y para ArUco). Medir la **latencia**: mostrar un cronómetro
   frente a la cámara y comparar.
4. **Consistencia del filtro**: guardar la innovación normalizada `NIS = y²/S`. Si el filtro está
   bien sintonizado, su promedio debe andar cerca de 1 (para mediciones 1D). Mucho más grande:
   R o Q muy chicas. Mucho más chica: muy grandes.

### 6.5 Recomendaciones de hardware (si se puede)

* Un **giroscopio MPU6050** (barato, I²C en A4/A5, verificar que estén libres en el shield)
  mediría ω directamente. El rumbo es lo que más rápido se pierde sin encoders y es lo que más
  deforma el mapa.
* **Encoders** en las ruedas, si el kit lo permite, cambiarían la predicción de "por tiempo" a
  odometría real.
* **Pegar 4–8 marcadores ArUco** en las paredes del salón da landmarks confiables para la cámara.

### 6.6 Preguntas para el profe

* ¿El mapa debe hacerse en tiempo real (robot autónomo) o puede reconstruirse después en la PC
  con la telemetría guardada?
* ¿El modelo de IA lo elegimos nosotros? ¿Se puede usar uno preentrenado (YOLO) o debe ser
  entrenado por el equipo?
* "Kalman para video": ¿se refiere a seguir objetos detectados o a estimar distancia con la cámara?
* ¿Se permite agregar marcadores (ArUco) o sensores (IMU) al robot o al salón?

---

## 7. Referencias

1. R. E. Kalman, "A New Approach to Linear Filtering and Prediction Problems," *Journal of Basic
   Engineering*, vol. 82, pp. 35–45, 1960.
2. G. Welch y G. Bishop, *An Introduction to the Kalman Filter*, TR 95-041, UNC Chapel Hill, 2006.
3. S. Thrun, W. Burgard y D. Fox, *Probabilistic Robotics*, MIT Press, 2005. Caps. 3 (Kalman/EKF/UKF),
   7 (localización), 9 (rejillas de ocupación) y 10 (EKF-SLAM).
4. R. Siegwart, I. Nourbakhsh y D. Scaramuzza, *Introduction to Autonomous Mobile Robots*, 2.ª ed.,
   MIT Press, 2011. Cap. 5 (localización).
5. R. Labbe, *Kalman and Bayesian Filters in Python* (libro abierto con Jupyter y la librería `filterpy`).
6. A. Elfes, "Using Occupancy Grids for Mobile Robot Perception and Navigation," *Computer*,
   vol. 22, n.º 6, 1989. H. Moravec y A. Elfes, "High Resolution Maps from Wide Angle Sonar,"
   ICRA, 1985.
7. H. Durrant-Whyte y T. Bailey, "Simultaneous Localization and Mapping: Part I," *IEEE Robotics &
   Automation Magazine*, 2006.
8. M. Montemerlo, S. Thrun, D. Koller y B. Wegbreit, "FastSLAM: A Factored Solution to the SLAM
   Problem," AAAI, 2002.
9. A. Bewley et al., "Simple Online and Realtime Tracking (SORT)," ICIP, 2016. N. Wojke et al.,
   "DeepSORT," ICIP, 2017. Y. Zhang et al., "ByteTrack," ECCV, 2022.
10. G. Revach et al., "KalmanNet: Neural Network Aided Kalman Filtering for Partially Known Dynamics,"
    *IEEE Trans. Signal Processing*, 2022. T. Haarnoja et al., "Backprop KF," NeurIPS, 2016.
11. T. Moore y D. Stouch, "A Generalized Extended Kalman Filter Implementation for the Robot Operating
    System" (`robot_localization`), 2014.
