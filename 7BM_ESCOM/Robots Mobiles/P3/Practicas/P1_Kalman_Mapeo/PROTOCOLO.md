# Protocolo PC ↔ ESP32-CAM ↔ UNO (práctica 1, parcial 3)

```
PC (mision.py / robot_link.py)            ESP32-CAM (CameraWebServer_P3)             UNO (Robot_Mapeo)
  GET :83/enviar?t=A3          ───────▶   Serial2 "%A3#"                ───────▶   ejecuta la primitiva
  GET :83/consola?desde=N      ◀───────   anillo de 400 lineas          ◀───────   "K,..." "E,..." "H,..."
  ws://:82/ws  (video JPEG)    ◀───────   camara
```

- **Una orden a la vez.** La PC manda una orden de movimiento y espera su `E` final antes de mandar otra.
  `S` (alto) se puede mandar en cualquier momento.
- **Todas las primitivas terminan solas** (por tiempo, distancia o tope). Si se cae el WiFi, el robot
  se queda quieto: no hay "avanzar hasta nueva orden".
- **La seguridad la hace el UNO:** una lectura frontal **cruda** válida menor que `UMBRAL_FRENO`
  durante un movimiento hacia adelante frena con contragolpe y cancela la primitiva, sin esperar a la
  PC, a YOLO ni al filtro (apunte pp. 17 y 42).
- El ESP32 también manda `%S#` cuando se cierra el último cliente de video (ya estaba en la P2).

## Órdenes PC → UNO (`%orden#`)

| Orden | Acción | Termina con |
|---|---|---|
| `A<p>` | Avanzar **un bloque** (20 cm por tiempo) con Kp lateral. `p`: 0 sin pared, 1 izquierda, 2 derecha, 3 la más cercana válida | `ok` (bloque completo) o `cancelado` con la fracción avanzada |
| `GL` `GR` `GU` | Giro de 90° izq. / der. / 180° sobre su eje, por tiempo calibrado. Reinicia los 3 filtros | `ok` |
| `T<grados>` | Giro corto con signo (+ izquierda), p. ej. `T-12.5`. Alineación visual y estaciones | `ok` |
| `M<cm>` | Avance corto con signo (− atrás), por tiempo | `ok` o `cancelado` con los cm |
| `H<cm>` | Acercarse en lazo cerrado hasta que el frontal lea `cm` (± 1.5) | `ok` con la lectura final, `sin_eco` o `tope` |
| `O<n>` | Observar detenido: `n` rondas F, I, D (cada muestra sale como línea `K`) | `ok` |
| `Z` | Reiniciar los tres filtros | `ok` |
| `P<nombre><valor>` | Cambiar un parámetro, p. ej. `PKP2`, `PQ1`, `PRF0.5`, `PDREF20` (lista abajo) | `ok` o `error` |
| `S` | Alto inmediato (aborta la primitiva) | `abortado` (la primitiva) + `ok` |
| `V` | Versión y parámetros actuales (líneas `#`) | `ok` |

Parámetros (`P`): `Q`, `RF`, `RI`, `RD` (Kalman), `KP`, `LIM` (corrección máx. PWM), `DREF` (cm desde el
sensor lateral), `BASE` (PWM de avance), `GIRO` (PWM de giro), `ADER` (PWM extra rueda derecha), `CMS`
(cm/s a `BASE`), `TMU` (tiempo muerto ms), `T90` (ms para 90° a `GIRO`), `FRENO` (umbral frontal cm),
`FMS` (contragolpe ms), `PARED` (cm máx. para considerar pared lateral).

## Líneas UNO → PC

| Línea | Campos | Cuándo |
|---|---|---|
| `K,seq,t_ms,sensor,z,valida,x,P,K,pwmL,pwmR` | Una muestra de un sensor (`z` crudo, `x/P/K` del Kalman escalar) | Cada muestra mientras hay una primitiva activa. Es el registro del inciso A |
| `E,seq,t_ms,orden,resultado,dato` | Fin de una orden (`ok`, `cancelado`, `sin_eco`, `tope`, `abortado`, `error`, `ocupado`) | Una por orden |
| `E,seq,t_ms,-,PELIGRO,z` | El freno frontal actuó | Asíncrona |
| `E,seq,t_ms,-,INICIO,version` | El UNO arrancó (o se reinició) | Al encender |
| `H,t_ms,estado` | Latido (`LIBRE` o el nombre de la primitiva) | Cada 1 s |
| `#...` | Texto informativo (respuesta de `V`) | — |
