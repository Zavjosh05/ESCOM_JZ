// ============================================================
//  PRÁCTICAS XBEE CON ARDUINO
//  Compatible: XBee Serie 1 (802.15.4) y Serie 2 (ZigBee/S2C)
//  Librería API: XBee-Arduino (Andrew Rapp)
//    https://github.com/andrewrapp/xbee-arduino
// ============================================================
//
//  CONEXIÓN FÍSICA (igual para todas las prácticas):
//
//    XBee Pin 1 (VCC)  → Arduino 3.3V
//    XBee Pin 2 (DOUT) → Arduino Pin 2 (SoftwareSerial RX)
//    XBee Pin 3 (DIN)  → Arduino Pin 3 (SoftwareSerial TX)
//    XBee Pin 10 (GND) → Arduino GND
//
//  NOTA: Usa un divisor de voltaje (1kΩ + 2kΩ) en el pin DIN
//        si tu Arduino opera a 5V, para no dañar el XBee.
//
// ============================================================


// ============================================================
// PRÁCTICA 1 — CONFIGURACIÓN PUNTO A PUNTO (AT)
// ============================================================
/*
  OBJETIVO: Verificar que los dos XBee se comunican.

  CONFIGURACIÓN PREVIA EN XCTU (hacer en ambos módulos):
  ┌─────────────┬──────────┬──────────┐
  │ Parámetro   │ XBee A   │ XBee B   │
  ├─────────────┼──────────┼──────────┤
  │ PAN ID      │ 1234     │ 1234     │
  │ CH (canal)  │ C        │ C        │
  │ MY (mi dir) │ 0001     │ 0002     │
  │ DL (destino)│ 0002     │ 0001     │
  │ AP          │ 0        │ 0        │ ← modo AT transparente
  │ BD          │ 9600     │ 9600     │
  └─────────────┴──────────┴──────────┘
  Serie 2 extra: CE=1 en coordinador, CE=0 en end device

  CARGA ESTE SKETCH EN EL ARDUINO CONECTADO AL XBee A.
  Abre el Monitor Serial a 9600 baud.
  Si el XBee B está conectado a otro Arduino (también con este
  sketch), verás los mensajes ping/pong.
*/

// -- Descomentar solo UNA práctica a la vez --
// #define PRACTICA_1
// #define PRACTICA_2
// #define PRACTICA_3_EMISOR
// #define PRACTICA_3_RECEPTOR
// #define PRACTICA_4_RECEPTOR
// #define PRACTICA_5
// #define PRACTICA_6
// #define PRACTICA_7
// #define PRACTICA_8
// #define PRACTICA_9
// #define PRACTICA_10

#include <SoftwareSerial.h>

SoftwareSerial xbeeSerial(2, 3); // RX=pin2, TX=pin3

// ─────────────────────────────────────────────────────────────
#ifdef PRACTICA_1
// ─────────────────────────────────────────────────────────────
void setup() {
  Serial.begin(9600);
  xbeeSerial.begin(9600);
  Serial.println("=== PRACTICA 1: Prueba de comunicacion ===");
  Serial.println("Enviando 'PING' cada 2 segundos...");
}

void loop() {
  // Envía PING
  xbeeSerial.println("PING");
  Serial.println("[TX] PING enviado");

  // Espera respuesta por 1 segundo
  unsigned long t = millis();
  String recibido = "";
  while (millis() - t < 1000) {
    if (xbeeSerial.available()) {
      char c = xbeeSerial.read();
      recibido += c;
    }
  }
  if (recibido.length() > 0) {
    Serial.print("[RX] Recibido: ");
    Serial.println(recibido);
  } else {
    Serial.println("[RX] Sin respuesta (verifica configuracion)");
  }
  delay(2000);
}
#endif


// ─────────────────────────────────────────────────────────────
#ifdef PRACTICA_2
// ─────────────────────────────────────────────────────────────
/*
  OBJETIVO: Chat en tiempo real entre dos Arduinos vía XBee.
  Escribe en el Monitor Serial → se transmite al otro XBee.
  Lo que llega del otro XBee → se imprime en el Monitor Serial.

  Misma configuración AT que práctica 1.
  Carga este mismo sketch en AMBOS Arduinos.
*/
void setup() {
  Serial.begin(9600);
  xbeeSerial.begin(9600);
  Serial.println("=== PRACTICA 2: Chat en tiempo real ===");
  Serial.println("Escribe un mensaje y presiona Enter:");
}

void loop() {
  // PC → XBee (lo que escribes en Monitor Serial)
  if (Serial.available()) {
    char c = Serial.read();
    xbeeSerial.print(c);
    Serial.print(c); // eco local
  }

  // XBee → PC (lo que llega del otro nodo)
  if (xbeeSerial.available()) {
    char c = xbeeSerial.read();
    Serial.print(c);
  }
}
#endif


// ─────────────────────────────────────────────────────────────
#ifdef PRACTICA_3_EMISOR
// ─────────────────────────────────────────────────────────────
/*
  OBJETIVO: Encender/apagar un LED en el XBee remoto.

  ESTE SKETCH va en el Arduino EMISOR (envía comandos).

  Comandos disponibles en Monitor Serial:
    '1' → enciende LED remoto
    '0' → apaga LED remoto

  NOTA: En modo AT transparente el XBee no puede cambiar sus
  pines de I/O directamente desde el aire en S1 básico.
  La solución más práctica es: el receptor lee el byte y
  controla el LED con su propio Arduino.
*/
void setup() {
  Serial.begin(9600);
  xbeeSerial.begin(9600);
  Serial.println("=== PRACTICA 3: Control LED remoto ===");
  Serial.println("Envía '1' para encender, '0' para apagar");
}

void loop() {
  if (Serial.available()) {
    char cmd = Serial.read();
    if (cmd == '1') {
      xbeeSerial.print("LED_ON");
      Serial.println("[TX] Comando: LED_ON");
    } else if (cmd == '0') {
      xbeeSerial.print("LED_OFF");
      Serial.println("[TX] Comando: LED_OFF");
    }
  }
}
#endif


// ─────────────────────────────────────────────────────────────
#ifdef PRACTICA_3_RECEPTOR
// ─────────────────────────────────────────────────────────────
/*
  ESTE SKETCH va en el Arduino RECEPTOR (controla el LED).

  CONEXIÓN:
    LED (+) → Resistencia 220Ω → Arduino Pin 13
    LED (-) → GND
*/
#define LED_PIN 13

void setup() {
  Serial.begin(9600);
  xbeeSerial.begin(9600);
  pinMode(LED_PIN, OUTPUT);
  Serial.println("=== PRACTICA 3: Receptor LED ===");
  Serial.println("Esperando comandos...");
}

void loop() {
  if (xbeeSerial.available()) {
    String msg = xbeeSerial.readString();
    msg.trim();
    Serial.print("[RX] Recibido: ");
    Serial.println(msg);

    if (msg == "LED_ON") {
      digitalWrite(LED_PIN, HIGH);
      Serial.println("LED encendido");
    } else if (msg == "LED_OFF") {
      digitalWrite(LED_PIN, LOW);
      Serial.println("LED apagado");
    }
  }
}
#endif


// ─────────────────────────────────────────────────────────────
#ifdef PRACTICA_4_RECEPTOR
// ─────────────────────────────────────────────────────────────
/*
  OBJETIVO: Detectar pulsador en nodo remoto y notificar.

  CONEXIÓN del pulsador en el Arduino REMOTO:
    Pin 7 → Pulsador → 5V
    Pin 7 → Resistencia 10kΩ → GND  (pull-down)

  Cuando se presiona el pulsador, envía "BTN_PRESSED" al otro nodo.
  Carga PRACTICA_2 en el nodo receptor para ver el mensaje.
*/
#define BTN_PIN 7

bool estadoAnterior = LOW;

void setup() {
  Serial.begin(9600);
  xbeeSerial.begin(9600);
  pinMode(BTN_PIN, INPUT);
  Serial.println("=== PRACTICA 4: Lectura pulsador remoto ===");
}

void loop() {
  bool estadoActual = digitalRead(BTN_PIN);

  // Detecta flanco de subida (pulsador presionado)
  if (estadoActual == HIGH && estadoAnterior == LOW) {
    xbeeSerial.println("BTN_PRESSED");
    Serial.println("[TX] Pulsador presionado - enviado");
    delay(50); // debounce
  }

  // Detecta flanco de bajada (pulsador soltado)
  if (estadoActual == LOW && estadoAnterior == HIGH) {
    xbeeSerial.println("BTN_RELEASED");
    Serial.println("[TX] Pulsador soltado - enviado");
    delay(50);
  }

  estadoAnterior = estadoActual;
}
#endif


// ─────────────────────────────────────────────────────────────
#ifdef PRACTICA_5
// ─────────────────────────────────────────────────────────────
/*
  OBJETIVO: Indicar intensidad de señal RSSI con LED en PWM0.

  CONFIGURACIÓN EN XCTU (módulo receptor):
    P0  → 1  (habilita pin PWM0 como RSSI)
    RP  → FF (mantiene el PWM activo continuamente)

  CONEXIÓN:
    XBee Pin 6 (PWM0) → Resistencia 220Ω → LED (+)
    LED (-) → GND

  NO necesita sketch especial — el XBee maneja el PWM
  automáticamente. Este sketch solo sirve para enviar
  paquetes continuos y ver cómo varía el LED según distancia.

  Carga PRACTICA_2 en ambos lados y envía texto constantemente.
  Observa cómo el LED cambia con la distancia entre módulos.

  También puedes leer el RSSI por comando AT:
*/
void setup() {
  Serial.begin(9600);
  xbeeSerial.begin(9600);
  Serial.println("=== PRACTICA 5: Indicador RSSI ===");
  Serial.println("Enviando paquetes para generar trafico RF...");
}

void loop() {
  xbeeSerial.println("RSSI_TEST");

  // Leer RSSI actual con comando AT
  delay(100);
  xbeeSerial.print("+++");  // entra modo comando
  delay(1100);              // espera "OK"
  xbeeSerial.println("ATDB"); // pide último RSSI en dBm
  delay(100);

  // Leer respuesta
  String rssi = "";
  unsigned long t = millis();
  while (millis() - t < 500) {
    if (xbeeSerial.available())
      rssi += (char)xbeeSerial.read();
  }
  Serial.print("RSSI (hex dBm): -");
  Serial.println(rssi);

  xbeeSerial.println("ATCN"); // sale de modo comando
  delay(2000);
}
#endif


// ============================================================
// PRÁCTICAS 6–10: MODO API
// ============================================================
/*
  INSTALACIÓN DE LIBRERÍA:
  En Arduino IDE: Sketch → Include Library → Manage Libraries
  Busca: "XBee" de Andrew Rapp → Instalar

  CONFIGURACIÓN PREVIA EN XCTU:
    AP → 2  (API con escape — recomendado)
    BD → 9600

  Para Series 2: configura un módulo como Coordinator API
  y el otro como Router AT o End Device API.
*/

#include <XBee.h>
XBee xbee = XBee();


// ─────────────────────────────────────────────────────────────
#ifdef PRACTICA_6
// ─────────────────────────────────────────────────────────────
/*
  OBJETIVO: Enviar trama 0x10 (Transmit Request) en modo API.

  Envía el texto "Hola XBee" al destino broadcast.
  DIRECCIÓN BROADCAST 64-bit: 0x000000000000FFFF
*/
void setup() {
  Serial.begin(9600);
  xbeeSerial.begin(9600);
  xbee.setSerial(xbeeSerial);
  Serial.println("=== PRACTICA 6: Transmit Request 0x10 ===");
}

void loop() {
  // Payload: "Hola XBee"
  uint8_t payload[] = {'H','o','l','a',' ','X','B','e','e'};

  // Dirección broadcast 64-bit
  XBeeAddress64 addr64 = XBeeAddress64(0x00000000, 0x0000FFFF);

  // Crea trama ZBTxRequest (Serie 2) o Tx16Request (Serie 1)
  // --- Para Serie 2 (S2C): usa ZBTxRequest ---
  ZBTxRequest txReq = ZBTxRequest(addr64, payload, sizeof(payload));
  xbee.send(txReq);

  // --- Para Serie 1: descomenta estas líneas y comenta las de arriba ---
  // Tx16Request txReq = Tx16Request(0xFFFF, payload, sizeof(payload));
  // xbee.send(txReq);

  Serial.println("[TX] Trama 0x10 enviada: 'Hola XBee'");
  delay(3000);
}
#endif


// ─────────────────────────────────────────────────────────────
#ifdef PRACTICA_7
// ─────────────────────────────────────────────────────────────
/*
  OBJETIVO: Enviar datos y leer confirmación con trama 0x8B.

  El XBee responde con un Tx Status (0x8B) indicando si
  el paquete fue entregado o falló.
*/
void setup() {
  Serial.begin(9600);
  xbeeSerial.begin(9600);
  xbee.setSerial(xbeeSerial);
  Serial.println("=== PRACTICA 7: Confirmacion Tx Status 0x8B ===");
}

void loop() {
  uint8_t payload[] = {'T','e','s','t'};
  XBeeAddress64 addr64 = XBeeAddress64(0x00000000, 0x0000FFFF);
  ZBTxRequest txReq = ZBTxRequest(addr64, payload, sizeof(payload));

  // Frame ID automático (no-cero) para recibir confirmación
  xbee.send(txReq);
  Serial.println("[TX] Paquete enviado, esperando 0x8B...");

  // Espera respuesta hasta 5 segundos
  if (xbee.readPacket(5000)) {
    if (xbee.getResponse().getApiId() == ZB_TX_STATUS_RESPONSE) {
      ZBTxStatusResponse txStatus;
      xbee.getResponse().getZBTxStatusResponse(txStatus);

      Serial.print("[RX] Trama 0x8B recibida. Status: ");
      if (txStatus.getDeliveryStatus() == SUCCESS) {
        Serial.println("ENTREGADO OK ✓");
      } else {
        Serial.print("FALLO - Codigo: 0x");
        Serial.println(txStatus.getDeliveryStatus(), HEX);
      }
      Serial.print("     Reintentos: ");
      Serial.println(txStatus.getTxRetryCount());
    }
  } else {
    if (xbee.getResponse().isError()) {
      Serial.print("[ERR] Error de lectura: ");
      Serial.println(xbee.getResponse().getErrorCode());
    } else {
      Serial.println("[TIMEOUT] No se recibio 0x8B");
    }
  }
  delay(3000);
}
#endif


// ─────────────────────────────────────────────────────────────
#ifdef PRACTICA_8
// ─────────────────────────────────────────────────────────────
/*
  OBJETIVO: Leer el estado del pin D1 de un XBee remoto.
  Usa Remote AT Command (0x17) y espera respuesta (0x97).

  CONFIGURACIÓN del XBee REMOTO en XCTU:
    D1 → 3  (entrada digital)

  CONEXIÓN en el XBee remoto:
    Pin D1 (pin 19) → Pulsador → 3.3V
    Pin D1          → Resistencia 10kΩ → GND

  REEMPLAZA addr64 con la dirección real de tu XBee remoto
  (se ve en XCTU como "MAC Address" o "SH+SL").
*/

// *** CAMBIA ESTOS VALORES con la dirección de tu XBee remoto ***
#define REMOTE_SH 0x0013A200   // parte alta de la dirección 64-bit
#define REMOTE_SL 0x12345678   // parte baja — reemplaza con la real

void setup() {
  Serial.begin(9600);
  xbeeSerial.begin(9600);
  xbee.setSerial(xbeeSerial);
  Serial.println("=== PRACTICA 8: Remote AT - Leer pin D1 ===");
  Serial.println("Recuerda reemplazar REMOTE_SH y REMOTE_SL");
}

void loop() {
  XBeeAddress64 addr64 = XBeeAddress64(REMOTE_SH, REMOTE_SL);

  // Comando AT: "D1" (sin valor = lectura)
  RemoteAtCommandRequest remoteReq(
    addr64,
    (uint8_t*)"D1",
    NULL, 0
  );
  xbee.send(remoteReq);
  Serial.println("[TX] Remote AT 'D1' enviado (0x17)");

  if (xbee.readPacket(5000)) {
    if (xbee.getResponse().getApiId() == REMOTE_AT_COMMAND_RESPONSE) {
      RemoteAtCommandResponse remoteResp;
      xbee.getResponse().getRemoteAtCommandResponse(remoteResp);

      Serial.print("[RX] Trama 0x97 recibida. Estado: ");
      if (remoteResp.isOk()) {
        uint8_t val = remoteResp.getValue()[0];
        Serial.print("Pin D1 = ");
        Serial.println(val == 1 ? "HIGH (pulsador presionado)" : "LOW");
      } else {
        Serial.print("Error: 0x");
        Serial.println(remoteResp.getStatus(), HEX);
      }
    }
  } else {
    Serial.println("[TIMEOUT] No se recibio respuesta 0x97");
  }
  delay(2000);
}
#endif


// ─────────────────────────────────────────────────────────────
#ifdef PRACTICA_9
// ─────────────────────────────────────────────────────────────
/*
  OBJETIVO: Encender/apagar LED en XBee remoto con tramas API.
  Envía Remote AT Command "D0" con valor 5 (HIGH) o 4 (LOW).

  CONEXIÓN en el XBee remoto:
    Pin D0 (pin 20) → Resistencia 220Ω → LED (+)
    LED (-) → GND

  CONFIGURACIÓN del XBee REMOTO en XCTU:
    D0 → 5  (salida digital, inicialmente HIGH)
    — o —
    D0 → 4  (salida digital, inicialmente LOW)

  Desde el Monitor Serial: envía '1' o '0' para controlar el LED.
*/
bool ledState = false;

void sendLedCommand(XBeeAddress64 addr, bool encender) {
  uint8_t valor = encender ? 0x05 : 0x04;  // 5=HIGH, 4=LOW
  RemoteAtCommandRequest cmd(
    addr,
    (uint8_t*)"D0",
    &valor, 1,
    true   // apply changes immediately
  );
  xbee.send(cmd);

  // Espera confirmación 0x97
  if (xbee.readPacket(3000)) {
    if (xbee.getResponse().getApiId() == REMOTE_AT_COMMAND_RESPONSE) {
      RemoteAtCommandResponse resp;
      xbee.getResponse().getRemoteAtCommandResponse(resp);
      if (resp.isOk()) {
        Serial.print("[OK] LED ");
        Serial.println(encender ? "ENCENDIDO" : "APAGADO");
      }
    }
  }
}

void setup() {
  Serial.begin(9600);
  xbeeSerial.begin(9600);
  xbee.setSerial(xbeeSerial);
  Serial.println("=== PRACTICA 9: Control LED remoto con API ===");
  Serial.println("Envía '1' para encender, '0' para apagar");
}

void loop() {
  // *** CAMBIA con la dirección real de tu XBee remoto ***
  XBeeAddress64 addr64 = XBeeAddress64(0x0013A200, 0x12345678);

  if (Serial.available()) {
    char cmd = Serial.read();
    if (cmd == '1') sendLedCommand(addr64, true);
    if (cmd == '0') sendLedCommand(addr64, false);
  }
}
#endif


// ─────────────────────────────────────────────────────────────
#ifdef PRACTICA_10
// ─────────────────────────────────────────────────────────────
/*
  OBJETIVO: Leer canal analógico AD0 del XBee remoto.

  CONFIGURACIÓN del XBee REMOTO en XCTU:
    D0 → 2   (entrada analógica AD0)
    IR → 3E8 (muestreo automático cada 1000 ms = 0x3E8)
    IT → 1   (número de muestras por trama)

  CONEXIÓN en el XBee remoto:
    Pin AD0 (pin 20) → Potenciómetro central
    Potenciómetro extremo 1 → 3.3V
    Potenciómetro extremo 2 → GND

  El XBee remoto enviará automáticamente tramas 0x92 (I/O Sample)
  cada 1 segundo. Este sketch las recibe y muestra el valor.

  Rango: 0–1023 (10 bits) → proporcional a 0–1.2V
*/
void setup() {
  Serial.begin(9600);
  xbeeSerial.begin(9600);
  xbee.setSerial(xbeeSerial);
  Serial.println("=== PRACTICA 10: Lectura ADC remoto ===");
  Serial.println("Esperando tramas 0x92 (I/O Sample)...");
}

void loop() {
  xbee.readPacket();

  if (xbee.getResponse().isAvailable()) {
    uint8_t apiId = xbee.getResponse().getApiId();

    // Trama 0x92: ZB I/O Sample (Serie 2)
    if (apiId == ZB_IO_SAMPLE_RESPONSE) {
      ZBRxIoSampleResponse ioSample;
      xbee.getResponse().getZBRxIoSampleResponse(ioSample);

      // Lee el canal analógico 0 (AD0)
      if (ioSample.isAnalogEnabled(0)) {
        uint16_t adcVal = ioSample.getAnalog(0);
        float voltaje = adcVal * (1.2f / 1023.0f);

        Serial.print("[RX] ADC0 = ");
        Serial.print(adcVal);
        Serial.print(" / 1023  →  ");
        Serial.print(voltaje, 3);
        Serial.println(" V");
      }
    }

    // Trama 0x83: 16-bit I/O (Serie 1)
    else if (apiId == RX_16_IO_RESPONSE) {
      Rx16IoSampleResponse ioS1;
      xbee.getResponse().getRx16IoSampleResponse(ioS1);

      if (ioS1.isAnalogEnabled(0)) {
        uint16_t adcVal = ioS1.getAnalog(0, 0);
        float voltaje = adcVal * (1.2f / 1023.0f);
        Serial.print("[RX-S1] ADC0 = ");
        Serial.print(adcVal);
        Serial.print("  →  ");
        Serial.print(voltaje, 3);
        Serial.println(" V");
      }
    }
  }

  if (xbee.getResponse().isError()) {
    Serial.print("[ERR] Codigo: ");
    Serial.println(xbee.getResponse().getErrorCode());
  }
}
#endif
