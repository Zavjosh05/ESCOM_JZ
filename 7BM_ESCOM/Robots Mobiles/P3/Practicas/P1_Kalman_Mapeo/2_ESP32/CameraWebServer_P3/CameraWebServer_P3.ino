// P3 practica 1 - ESP32-CAM: video por WebSocket (puerto 82) y puente con el UNO (puerto 83)
// Basado en CameraWebServer_Telemetria (P2, practica C). Cambios para la P3 (ver PROTOCOLO.md):
//   - /consola?desde=N y /enviar?t=orden tambien en el puerto 83 (sin video)
//   - anillo de la consola de 300 lineas (las K del Kalman llegan a ~40 por segundo)
//   - ordenes nuevas del UNO (A, GL/GR/GU, T, M, H, O, P...) aceptadas por USB y WebSocket
//   - las lineas K no se repiten en el Monitor Serie del ESP32 (solo E, H y texto)
// UNO D1 -> 1k -> GPIO15, 2k a GND (3.3 V). GPIO13 -> UNO D0.
#include <Arduino.h>
#include "esp_camera.h"
#include <WiFi.h>
#include <ESPmDNS.h>

#include "board_config.h"

// 0: se conecta al hotspot. 1: crea su propia red.
#define USE_AP_MODE 0

// Servidores originales de Espressif (puertos 80 y 81)
#define ENABLE_LEGACY_HTTP_SERVERS 0

// Ordenes al UNO desde el Monitor Serie del ESP32
#define ENABLE_ORDENES_USB 1
#define USB_REPETIR_MS 300
#define USB_DURACION_MAX_MS 10000

// http://robotcam.local:82
#define NOMBRE_RED "robotcam"

// Redes WiFi: credenciales_wifi.h NO se sube a git (ver .gitignore). Copien
// credenciales_wifi.h.ejemplo como credenciales_wifi.h y pongan su hotspot.
//   WIFI_SSID / WIFI_PASSWORD        hotspot (modo 0)
//   AP_SSID / AP_PASSWORD            red propia (modo 1), contrasena de 8+ caracteres
#include "credenciales_wifi.h"
const char *ssid = WIFI_SSID;
const char *password = WIFI_PASSWORD;
const char *ap_ssid = AP_SSID;
const char *ap_password = AP_PASSWORD;

// UART con el UNO
#define UNO_RX_PIN 15
#define UNO_TX_PIN 13

void startCameraServer();   // app_httpd.cpp, puertos 80 y 81
void startWsStream();       // ws_stream.cpp, puerto 82
void startTelemetriaServer();  // telemetria.cpp, puerto 83
void setupLedFlash();
void printUrls();
IPAddress currentIP();
const char *motivo_reinicio();
void enviarAlUno(const char *orden);
bool orden_valida(const char *o);
extern volatile uint32_t contadorOrdenesWs;
void atenderUsb();
void imprimirAyudaUsb();
void leerUART();
void reportarEnlaceUno();

// Sin camara sigue funcionando la telemetria
bool camaraOk = false;

#if !USE_AP_MODE
// Diagnostico de conexion al hotspot
static const char *estadoWifi() {
  switch (WiFi.status()) {
    case WL_NO_SSID_AVAIL: return "no encuentra una red con ese nombre";
    case WL_CONNECT_FAILED: return "la red rechazo la conexion: revisen la contrasena";
    case WL_CONNECTION_LOST: return "se perdio la conexion";
    case WL_CONNECTED: return "conectado, esperando IP";
    default: return "intentando";
  }
}

// Solo letras y numeros en minusculas
static String simplificar(const String &t) {
  String r;
  for (size_t i = 0; i < t.length(); i++) {
    char c = t[i];
    if (isalnum((unsigned char)c)) r += (char)tolower((unsigned char)c);
  }
  return r;
}

// Lista las redes visibles y busca la del ssid
static void diagnosticarWifi() {
  Serial.println("\n--- Redes WiFi que ve el ESP32 (solo ve 2.4 GHz) ---");
  WiFi.disconnect();
  delay(100);
  int n = WiFi.scanNetworks();
  bool exacta = false, parecida = false;
  for (int i = 0; i < n; i++) {
    String nombre = WiFi.SSID(i);
    Serial.printf("  \"%s\"  senal %d dBm\n", nombre.c_str(), WiFi.RSSI(i));
    if (nombre == ssid) exacta = true;
    else if (simplificar(nombre) == simplificar(ssid)) parecida = true;
  }
  if (n <= 0) Serial.println("  (ninguna)");
  if (exacta) {
    Serial.println("-> La red SI aparece: el problema es la contrasena o la seguridad del hotspot (usen WPA2).");
  } else if (parecida) {
    Serial.println("-> Hay una red con nombre PARECIDO pero no igual (ojo con el apostrofo ' contra ’,");
    Serial.println("   espacios o mayusculas). Copien el nombre exacto en ssid o cambien el nombre del hotspot.");
  } else {
    Serial.printf("-> No aparece \"%s\": el hotspot esta apagado, lejos, o en 5 GHz.\n", ssid);
    Serial.println("   En el celular: Zona Wi-Fi > Configurar > Banda: 2.4 GHz.");
  }
  Serial.println("   Otra opcion: USE_AP_MODE 1 (el ESP32 crea su propia red, sin hotspot).");
  Serial.println("----------------------------------------------------");
  WiFi.scanDelete();
  WiFi.begin(ssid, password);
}
#endif

void setup() {
  Serial.begin(115200);
  Serial2.setRxBufferSize(1024);
  Serial2.begin(115200, SERIAL_8N1, UNO_RX_PIN, UNO_TX_PIN);
  delay(500);
  Serial.setDebugOutput(true);
  Serial.println();
  Serial.println("------ Flag 1/////");
  Serial.printf("Motivo del ultimo reinicio: %s\n", motivo_reinicio());

  camera_config_t config;
  config.ledc_channel = LEDC_CHANNEL_0;
  config.ledc_timer = LEDC_TIMER_0;
  config.pin_d0 = Y2_GPIO_NUM;
  config.pin_d1 = Y3_GPIO_NUM;
  config.pin_d2 = Y4_GPIO_NUM;
  config.pin_d3 = Y5_GPIO_NUM;
  config.pin_d4 = Y6_GPIO_NUM;
  config.pin_d5 = Y7_GPIO_NUM;
  config.pin_d6 = Y8_GPIO_NUM;
  config.pin_d7 = Y9_GPIO_NUM;
  config.pin_xclk = XCLK_GPIO_NUM;
  config.pin_pclk = PCLK_GPIO_NUM;
  config.pin_vsync = VSYNC_GPIO_NUM;
  config.pin_href = HREF_GPIO_NUM;
  config.pin_sccb_sda = SIOD_GPIO_NUM;
  config.pin_sccb_scl = SIOC_GPIO_NUM;
  config.pin_pwdn = PWDN_GPIO_NUM;
  config.pin_reset = RESET_GPIO_NUM;
  config.xclk_freq_hz = 20000000;
  config.frame_size = FRAMESIZE_UXGA;
  config.pixel_format = PIXFORMAT_JPEG;
  config.grab_mode = CAMERA_GRAB_WHEN_EMPTY;
  config.fb_location = CAMERA_FB_IN_PSRAM;
  config.jpeg_quality = 12;
  config.fb_count = 1;

  Serial.println("------ Flag 2/////");
  Serial.printf("PSRAM: %s (%u bytes)\n", psramFound() ? "SI" : "NO", (unsigned)ESP.getPsramSize());
  if (psramFound()) {
    config.jpeg_quality = 15;
    config.fb_count = 3;
    config.grab_mode = CAMERA_GRAB_LATEST;
  } else {
    // Sin PSRAM solo cabe un cuadro chico
    Serial.println("AVISO: no se detecto PSRAM -> video en 320x240. Revisen Herramientas > Placa / PSRAM.");
    config.frame_size = FRAMESIZE_QVGA;
    config.fb_location = CAMERA_FB_IN_DRAM;
    config.fb_count = 1;
    config.grab_mode = CAMERA_GRAB_WHEN_EMPTY;
  }

  Serial.println("------ Flag 3/////");
  esp_err_t err = esp_camera_init(&config);
  if (err != ESP_OK) {
    Serial.printf("Camera init failed with error 0x%x -> se sigue SIN video (mapa y telemetria si funcionan)\n", err);
  } else {
    camaraOk = true;
    sensor_t *s = esp_camera_sensor_get();
    if (s->id.PID == OV3660_PID) {
      s->set_vflip(s, 1);
      s->set_brightness(s, 1);
      s->set_saturation(s, -2);
    }
    s->set_framesize(s, FRAMESIZE_QVGA);
  }

#if defined(LED_GPIO_NUM)
  setupLedFlash();
#endif

  Serial.println("------ Flag 4/////");
#if USE_AP_MODE
  WiFi.mode(WIFI_AP);
  WiFi.softAP(ap_ssid, ap_password);
  WiFi.setSleep(false);
  for (int i = 0; i < 50 && WiFi.softAPIP() == IPAddress(0, 0, 0, 0); i++) delay(100);
  Serial.printf("Red propia creada: \"%s\"  (contrasena: %s)\n", ap_ssid, ap_password);
#else
  WiFi.setHostname(NOMBRE_RED);
  WiFi.mode(WIFI_STA);
  WiFi.setAutoReconnect(true);
  WiFi.begin(ssid, password);
  WiFi.setSleep(false);
  Serial.printf("WiFi conectando a \"%s\"...\n", ssid);
  Serial.println("(Mientras tanto ya se pueden mandar ordenes al UNO por aqui: L, R, F, M...)");
  unsigned long t0 = millis();
  unsigned long tAviso = millis();
  bool diagnosticado = false;
  // Espera conexion e IP; mientras, atiende el USB y la UART
  while (WiFi.status() != WL_CONNECTED || WiFi.localIP() == IPAddress(0, 0, 0, 0)) {
#if ENABLE_ORDENES_USB
    atenderUsb();
#endif
    leerUART();
    reportarEnlaceUno();
    delay(10);
    if (millis() - tAviso >= 3000) {
      tAviso = millis();
      Serial.printf("WiFi: %s (%lu s)\n", estadoWifi(), (unsigned long)((millis() - t0) / 1000));
    }
    if (!diagnosticado && millis() - t0 > 15000) {
      diagnosticado = true;
      diagnosticarWifi();
    }
  }
  Serial.println("WiFi connected");
#endif

#if ENABLE_LEGACY_HTTP_SERVERS
  startCameraServer();
#endif
  startWsStream();
  startTelemetriaServer();

  if (MDNS.begin(NOMBRE_RED)) {
    MDNS.addService("http", "tcp", 80);
  } else {
    Serial.println("mDNS no se pudo iniciar (usa la IP)");
  }

  printUrls();
#if ENABLE_ORDENES_USB
  imprimirAyudaUsb();
#endif
}

IPAddress currentIP() {
#if USE_AP_MODE
  return WiFi.softAPIP();
#else
  return WiFi.localIP();
#endif
}

void printUrls() {
  IPAddress ip = currentIP();
  Serial.println("==============================================");
#if !USE_AP_MODE
  if (WiFi.status() != WL_CONNECTED || ip == IPAddress(0, 0, 0, 0)) {
    Serial.println(" WiFi desconectado del hotspot, reconectando...");
    Serial.println("==============================================");
    return;
  }
#endif
#if ENABLE_LEGACY_HTTP_SERVERS
  Serial.printf(" Pagina original (MJPEG):  http://%s\n", ip.toString().c_str());
#endif
  Serial.printf(" Stream por WebSocket:     http://%s:82\n", ip.toString().c_str());
  Serial.printf(" Telemetria (JSON):        http://%s:83/telemetry  (tambien en :82)\n", ip.toString().c_str());
  Serial.printf(" Calibracion (consola UNO): http://%s:82/calibrar\n", ip.toString().c_str());
  Serial.printf(" Sin IP (mDNS):            http://%s.local:82\n", NOMBRE_RED);
  Serial.println("==============================================");
}

void loop() {
  leerUART();
  reportarEnlaceUno();
#if ENABLE_ORDENES_USB
  atenderUsb();
#endif
  // Direcciones cada 30 s
  static unsigned long tUrls = millis();
  if (millis() - tUrls >= 30000) {
    tUrls = millis();
    printUrls();
  }
  delay(5);
}

// Ordenes escritas en el Monitor Serie -> UNO
#if ENABLE_ORDENES_USB
static char usbBuf[24];
static uint8_t usbLen = 0;
static bool usbDescartar = false;
static unsigned long usbUltimoByte = 0;

static char ordenManual[16] = "";
static unsigned long tManualInicio = 0;
static unsigned long tManualEnvio = 0;
static uint32_t wsAlIniciarManual = 0;

void imprimirAyudaUsb() {
  Serial.println(" Ordenes por USB: escribe en el Monitor Serie (115200) y presiona Enter");
  Serial.println("   G explorar | S alto | M medir | F avanzar celda | L / R girar 90 | B media vuelta");
  Serial.println("   Z borrar mapa | I imprimir mapa | K / K87 / Q650 calibrar | ? ayuda");
  Serial.println("==============================================");
}

static void procesarLineaUsb(char *s) {
  while (*s == ' ' || *s == '\t') s++;
  size_t n = strlen(s);
  while (n > 0 && (s[n - 1] == ' ' || s[n - 1] == '\t')) s[--n] = '\0';

  // Acepta "F", "cmd=F" y "%F#"
  if (strncmp(s, "cmd=", 4) == 0) s += 4;
  if (*s == '%') s++;
  n = strlen(s);
  if (n > 0 && s[n - 1] == '#') s[--n] = '\0';
  for (char *p = s; *p; p++) *p = toupper((unsigned char)*p);

  if (n == 0) return;
  if (strcmp(s, "?") == 0) {
    imprimirAyudaUsb();
    return;
  }
  if (!orden_valida(s)) {
    Serial.printf("USB: orden invalida: \"%s\" (escribe ? para ver la ayuda)\n", s);
    return;
  }

  enviarAlUno(s);
  if (false) {  // las ordenes no se repiten en la practica C
    strncpy(ordenManual, s, sizeof(ordenManual) - 1);
    ordenManual[sizeof(ordenManual) - 1] = '\0';
    tManualInicio = tManualEnvio = millis();
    wsAlIniciarManual = contadorOrdenesWs;
    Serial.printf("USB: orden al UNO -> %%%s# (se repite cada %d ms; S para detener)\n", s, USB_REPETIR_MS);
  } else {
    ordenManual[0] = '\0';
    Serial.printf("USB: orden al UNO -> %%%s#\n", s);
  }
}

void atenderUsb() {
  while (Serial.available()) {
    char c = Serial.read();
    usbUltimoByte = millis();
    if (c == '\n' || c == '\r') {
      if (usbLen > 0 && !usbDescartar) {
        usbBuf[usbLen] = '\0';
        procesarLineaUsb(usbBuf);
      }
      usbLen = 0;
      usbDescartar = false;
    } else if (usbLen < sizeof(usbBuf) - 1) {
      usbBuf[usbLen++] = c;
    } else if (!usbDescartar) {
      usbDescartar = true;
      Serial.println("USB: linea demasiado larga, se ignora");
    }
  }
  // Sin fin de linea: se procesa tras 100 ms
  if (usbLen > 0 && millis() - usbUltimoByte > 100) {
    if (!usbDescartar) {
      usbBuf[usbLen] = '\0';
      procesarLineaUsb(usbBuf);
    }
    usbLen = 0;
    usbDescartar = false;
  }

  if (ordenManual[0] == '\0') return;
  unsigned long ahora = millis();
  if (contadorOrdenesWs != wsAlIniciarManual) {
    ordenManual[0] = '\0';
    Serial.println("USB: llego una orden por WiFi; se deja de repetir la orden manual");
  } else if (USB_DURACION_MAX_MS > 0 && ahora - tManualInicio >= USB_DURACION_MAX_MS) {
    enviarAlUno("S");
    ordenManual[0] = '\0';
    Serial.printf("USB: pasaron %d s -> %%S# (alto de seguridad)\n", USB_DURACION_MAX_MS / 1000);
  } else if (ahora - tManualEnvio >= USB_REPETIR_MS) {
    enviarAlUno(ordenManual);
    tManualEnvio = ahora;
  }
}
#endif
