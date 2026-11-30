// telemetria.cpp - lineas del UNO por UART (Serial2, GPIO15) y su publicacion HTTP
//   T,seq,x,y,dir,f,i,d   telemetria       M,y,????..#..   fila del mapa
//   N,n,celda,largo,ancho tamano           Z               mapa borrado
// Endpoints (puertos 82 y 83): /telemetry  /historial?desde=N  /mapa  /cmd?c=G
// El 83 no tiene video, asi que responde aunque el 82 este enviando cuadros.

#include "Arduino.h"
#include "esp_http_server.h"
#include "esp_random.h"
#include "driver/gpio.h"
#include "lwip/sockets.h"

void enviarAlUno(const char *orden);
void consola_agregar(const char *linea);
void registrarConsola(httpd_handle_t server);
bool orden_valida(const char *o);
const char *motivo_reinicio();
extern volatile uint32_t contadorOrdenesWs;

// Numero al azar de este arranque: si cambia, Python sabe que el ESP32 se
// reinicio (y que su /mapa se perdio) aunque el UNO siga igual.
static uint32_t arranqueId = 0;
// Tras reiniciarse el ESP32 se le pide al UNO su mapa completo (orden I)
static bool mapaPedidoAlUno = false;

typedef struct {
  int seq;
  int x;
  int y;
  int dir;
  float frente;
  float izquierda;
  float derecha;
  uint32_t ms;       // millis() al llegar
} Telemetria;

#define TEL_HIST 64

static Telemetria historial[TEL_HIST];
static int histCant = 0;
static int histSig = 0;
static Telemetria ultima;
static bool hayUltima = false;
static uint32_t mapaId = 1;  // cambia al borrar el mapa o reiniciar el UNO
static uint32_t lineasMalas = 0;
static portMUX_TYPE telMux = portMUX_INITIALIZER_UNLOCKED;

// Mapa del UNO
#define MAPA_MAX 25
static char mapaFilas[MAPA_MAX][MAPA_MAX + 1];
static int mapaN = 0;
static float mapaCelda = 0;
static float robotLargo = 0, robotAncho = 0;
static uint32_t mapaVersion = 0;   // sube con cada fila recibida

static void limpiarMapaUno() {
  for (int y = 0; y < MAPA_MAX; y++) {
    memset(mapaFilas[y], '?', MAPA_MAX);
    mapaFilas[y][MAPA_MAX] = '\0';
  }
}

// UART
static void nuevoMapa() {
  portENTER_CRITICAL(&telMux);
  limpiarMapaUno();
  mapaVersion++;
  mapaId++;
  histCant = 0;
  histSig = 0;
  hayUltima = false;
  portEXIT_CRITICAL(&telMux);
}

static void procesarLinea(char *linea) {
  if (linea[0] == 'T' && linea[1] == ',') {
    Telemetria t;
    int n = sscanf(linea, "T,%d,%d,%d,%d,%f,%f,%f", &t.seq, &t.x, &t.y, &t.dir, &t.frente, &t.izquierda, &t.derecha);
    if (n != 7 || t.dir < 0 || t.dir > 3) {
      lineasMalas++;
      Serial.printf("TEL: linea incompleta ignorada: \"%s\"\n", linea);
      return;
    }
    t.ms = millis();
    // seq menor: el UNO se reinicio
    if (hayUltima && t.seq < ultima.seq) {
      Serial.println("TEL: seq bajo (el UNO se reinicio) -> mapa nuevo");
      nuevoMapa();
    }
    portENTER_CRITICAL(&telMux);
    bool repetido = hayUltima && t.seq == ultima.seq;  // latido
    ultima = t;
    hayUltima = true;
    if (!repetido) {
      historial[histSig] = t;
      histSig = (histSig + 1) % TEL_HIST;
      if (histCant < TEL_HIST) histCant++;
    }
    portEXIT_CRITICAL(&telMux);
    if (!repetido) {
      Serial.printf("TEL: seq=%d pose=(%d,%d,%d) F=%.1f I=%.1f D=%.1f\n", t.seq, t.x, t.y, t.dir, t.frente, t.izquierda, t.derecha);
    }
    if (!mapaPedidoAlUno) {
      // Primer T desde que arranco el ESP32: si el UNO ya llevaba un mapa
      // (el ESP32 se reinicio solo), que lo mande completo otra vez.
      mapaPedidoAlUno = true;
      enviarAlUno("I");
      Serial.println("TEL: se pide al UNO su mapa completo (%I#)");
    }
    return;
  }
  if (linea[0] == 'M' && linea[1] == ',') {
    int y = atoi(linea + 2);
    const char *fila = strchr(linea + 2, ',');
    if (!fila || y < 0 || y >= MAPA_MAX) return;
    fila++;
    int n = strlen(fila);
    if (n < 1 || n > MAPA_MAX) return;
    for (int i = 0; i < n; i++)
      if (fila[i] != '?' && fila[i] != '.' && fila[i] != '#') { lineasMalas++; return; }
    portENTER_CRITICAL(&telMux);
    memcpy(mapaFilas[y], fila, n);
    if (n > mapaN) mapaN = n;
    mapaVersion++;
    portEXIT_CRITICAL(&telMux);
    return;
  }
  if (linea[0] == 'N' && linea[1] == ',') {
    int n = 0;
    float celda = 0, largo = 0, ancho = 0;
    sscanf(linea, "N,%d,%f,%f,%f", &n, &celda, &largo, &ancho);
    portENTER_CRITICAL(&telMux);
    if (n > 0 && n <= MAPA_MAX) mapaN = n;
    if (celda > 0) mapaCelda = celda;
    robotLargo = largo;
    robotAncho = ancho;
    limpiarMapaUno();
    mapaVersion++;
    portEXIT_CRITICAL(&telMux);
    Serial.printf("TEL: mapa del UNO de %dx%d celdas de %.0f cm\n", mapaN, mapaN, mapaCelda);
    return;
  }
  if (strcmp(linea, "Z") == 0) {
    nuevoMapa();
    Serial.println("TEL: el UNO borro su mapa (Z)");
    return;
  }
  // P3: las muestras K (~40/s) no se repiten por USB; si van a la consola
  if (!(linea[0] == 'K' && linea[1] == ',')) Serial.printf("UNO> %s\n", linea);
  consola_agregar(linea);
}

// Diagnostico del cable UNO -> IO15
static uint32_t bytesDelUno = 0;
static uint32_t lineasDelUno = 0;
static uint8_t primerosBytes[12];

// Mientras no llegue ninguna linea, indica si no llega nada o llega basura
void reportarEnlaceUno() {
  static unsigned long tUltimo = 0;
  static uint32_t muestras = 0, enBajo = 0;
  if (lineasDelUno > 0) return;
  // Con el reset del UNO presionado, IO15 debe bajar a 0
  muestras++;
  if (gpio_get_level(GPIO_NUM_15) == 0) enBajo++;
  if (millis() - tUltimo < 5000) return;
  tUltimo = millis();
  Serial.printf("IO15: en 0 el %lu%% del tiempo en los ultimos 5 s. Mantengan presionado el reset del UNO\n",
                (unsigned long)(muestras ? enBajo * 100 / muestras : 0));
  Serial.println("   3 s: si el cable llega a IO15, debe subir a ~100%. Si se queda en 0%, el cable NO llega al pin.");
  muestras = enBajo = 0;
  if (bytesDelUno == 0) {
    Serial.println("ENLACE UNO->ESP32: 0 bytes por IO15. No llega nada: revisen D1 -> 1k -> IO15, 2k a GND");
    Serial.println("   (3.3 V en IO15 NO prueba nada: el ESP32 lo sube solo. Con el reset del UNO presionado debe bajar a ~0 V.)");
  } else {
    Serial.printf("ENLACE UNO->ESP32: llegan %lu bytes pero ninguna linea valida. Primeros:", (unsigned long)bytesDelUno);
    for (uint32_t i = 0; i < bytesDelUno && i < sizeof(primerosBytes); i++) Serial.printf(" %02X", primerosBytes[i]);
    Serial.println("\n   Si son 00 o FF: voltaje bajo en IO15 (resistencias al reves?). Si son letras raras: ruido o baudios.");
  }
}

void leerUART() {
  static char linea[128];
  static int pos = 0;
  static unsigned long tUltimoByte = 0;
  // Texto sin fin de linea: se muestra tras 300 ms
  if (pos > 0 && millis() - tUltimoByte > 300) {
    linea[pos] = '\0';
    if (!(linea[0] == 'T' && linea[1] == ',')) {
      Serial.printf("UNO> %s\n", linea);
      consola_agregar(linea);
      pos = 0;
    }
  }
  while (Serial2.available()) {
    char c = Serial2.read();
    tUltimoByte = millis();
    if (bytesDelUno < sizeof(primerosBytes)) primerosBytes[bytesDelUno] = (uint8_t)c;
    bytesDelUno++;
    if (c == '\n') lineasDelUno++;
    if (c == '\n') {
      linea[pos] = '\0';
      if (pos > 0 && linea[pos - 1] == '\r') linea[pos - 1] = '\0';
      if (linea[0] != '\0') procesarLinea(linea);
      pos = 0;
    } else if (pos < (int)sizeof(linea) - 1) {
      linea[pos++] = c;
    }
  }
}

// HTTP
static int telAJson(const Telemetria &t, char *buf, size_t n) {
  return snprintf(buf, n,
                  "{\"seq\":%d,\"x\":%d,\"y\":%d,\"dir\":%d,"
                  "\"front\":%.1f,\"left\":%.1f,\"right\":%.1f,\"ms\":%lu}",
                  t.seq, t.x, t.y, t.dir, t.frente, t.izquierda, t.derecha, (unsigned long)t.ms);
}

static void cabecerasJson(httpd_req_t *req) {
  // Sin Nagle: el servidor manda cabeceras y cuerpo en send() separados y, con
  // Nagle + el ACK retardado de Windows, cada respuesta tardaba ~200 ms de mas.
  int fd = httpd_req_to_sockfd(req);
  int uno = 1;
  if (fd >= 0) setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &uno, sizeof(uno));
  httpd_resp_set_type(req, "application/json");
  httpd_resp_set_hdr(req, "Access-Control-Allow-Origin", "*");
  httpd_resp_set_hdr(req, "Cache-Control", "no-store");
}

// snprintf que avanza 'pos' sin pasarse del buffer
static void agregar(char *buf, size_t cap, size_t &pos, const char *fmt, ...) {
  if (pos >= cap) return;
  va_list ap;
  va_start(ap, fmt);
  int n = vsnprintf(buf + pos, cap - pos, fmt, ap);
  va_end(ap);
  if (n > 0) pos += ((size_t)n < cap - pos) ? (size_t)n : cap - pos - 1;
}

// /telemetry: ultimo paquete
static esp_err_t telemetry_handler(httpd_req_t *req) {
  Telemetria t;
  bool hay;
  uint32_t id;
  portENTER_CRITICAL(&telMux);
  t = ultima;
  hay = hayUltima;
  id = mapaId;
  portEXIT_CRITICAL(&telMux);

  char json[220];
  if (!hay) {
    snprintf(json, sizeof(json), "{\"seq\":-1,\"mapa\":%lu}", (unsigned long)id);
  } else {
    int n = telAJson(t, json, sizeof(json));
    snprintf(json + n - 1, sizeof(json) - n + 1, ",\"mapa\":%lu}", (unsigned long)id);
  }
  cabecerasJson(req);
  return httpd_resp_send(req, json, HTTPD_RESP_USE_STRLEN);
}

// /historial?desde=N: paquetes con seq > N
// Toda la respuesta se arma en un buffer y se manda de un jalon (antes eran
// decenas de pedacitos "chunked", cada uno un send() aparte).
#define HIST_JSON_CAP (256 + TEL_HIST * 112)
static esp_err_t historial_handler(httpd_req_t *req) {
  // Copia por peticion: los dos servidores pueden atender a la vez
  Telemetria *copiaHist = (Telemetria *)malloc(sizeof(Telemetria) * TEL_HIST);
  char *json = (char *)malloc(HIST_JSON_CAP);
  if (!copiaHist || !json) {
    free(copiaHist);
    free(json);
    return httpd_resp_send_500(req);
  }
  int desde = -1;
  char query[48], val[16];
  if (httpd_req_get_url_query_str(req, query, sizeof(query)) == ESP_OK &&
      httpd_query_key_value(query, "desde", val, sizeof(val)) == ESP_OK) {
    desde = atoi(val);
  }

  int cant, sig, ultimoSeq;
  uint32_t id;
  portENTER_CRITICAL(&telMux);
  cant = histCant;
  sig = histSig;
  for (int i = 0; i < cant; i++) copiaHist[i] = historial[(sig - cant + i + TEL_HIST) % TEL_HIST];
  ultimoSeq = hayUltima ? ultima.seq : -1;
  id = mapaId;
  portEXIT_CRITICAL(&telMux);

  cabecerasJson(req);
  size_t pos = 0;
  agregar(json, HIST_JSON_CAP, pos,
          "{\"mapa\":%lu,\"ultimo\":%d,\"malas\":%lu,\"mv\":%lu,\"boot\":%lu,\"up\":%lu,\"rst\":\"%s\",\"paquetes\":[",
          (unsigned long)id, ultimoSeq, (unsigned long)lineasMalas, (unsigned long)mapaVersion,
          (unsigned long)arranqueId, (unsigned long)(millis() / 1000), motivo_reinicio());
  bool primero = true;
  char uno[120];
  for (int i = 0; i < cant; i++) {
    if (copiaHist[i].seq <= desde) continue;
    telAJson(copiaHist[i], uno, sizeof(uno));
    agregar(json, HIST_JSON_CAP, pos, "%s%s", primero ? "" : ",", uno);
    primero = false;
  }
  free(copiaHist);
  agregar(json, HIST_JSON_CAP, pos, "]}");
  esp_err_t r = httpd_resp_send(req, json, pos);
  free(json);
  return r;
}

// /mapa: filas del UNO, filas[0] es y = 0
#define MAPA_JSON_CAP (256 + MAPA_MAX * (MAPA_MAX + 4))
static esp_err_t mapa_handler(httpd_req_t *req) {
  char (*copia)[MAPA_MAX + 1] = (char (*)[MAPA_MAX + 1])malloc(sizeof(mapaFilas));
  char *json = (char *)malloc(MAPA_JSON_CAP);
  if (!copia || !json) {
    free(copia);
    free(json);
    return httpd_resp_send_500(req);
  }
  uint32_t v, id;
  int n;
  float celda, largo, ancho;
  portENTER_CRITICAL(&telMux);
  memcpy(copia, mapaFilas, sizeof(mapaFilas));
  largo = robotLargo;
  ancho = robotAncho;
  v = mapaVersion;
  id = mapaId;
  n = mapaN;
  celda = mapaCelda;
  portEXIT_CRITICAL(&telMux);

  cabecerasJson(req);
  size_t pos = 0;
  agregar(json, MAPA_JSON_CAP, pos,
          "{\"version\":%lu,\"mapa\":%lu,\"boot\":%lu,\"n\":%d,\"celda\":%.1f,\"largo\":%.1f,\"ancho\":%.1f,\"filas\":[",
          (unsigned long)v, (unsigned long)id, (unsigned long)arranqueId, n, celda, largo, ancho);
  for (int y = 0; y < n; y++) {
    agregar(json, MAPA_JSON_CAP, pos, "%s\"%.*s\"", y ? "," : "", n, copia[y]);
  }
  free(copia);
  agregar(json, MAPA_JSON_CAP, pos, "]}");
  esp_err_t r = httpd_resp_send(req, json, pos);
  free(json);
  return r;
}

// /cmd?c=G -> %G# al UNO
static esp_err_t cmd_handler(httpd_req_t *req) {
  char query[48], orden[16] = "";
  if (httpd_req_get_url_query_str(req, query, sizeof(query)) == ESP_OK) {
    httpd_query_key_value(query, "c", orden, sizeof(orden));
  }
  for (char *p = orden; *p; p++) *p = toupper((unsigned char)*p);
  cabecerasJson(req);
  if (!orden_valida(orden)) {
    httpd_resp_set_status(req, "400 Bad Request");
    return httpd_resp_send(req, "{\"ok\":false}", HTTPD_RESP_USE_STRLEN);
  }
  enviarAlUno(orden);
  contadorOrdenesWs = contadorOrdenesWs + 1;
  Serial.printf("HTTP: orden al UNO -> %%%s#\n", orden);
  return httpd_resp_send(req, "{\"ok\":true}", HTTPD_RESP_USE_STRLEN);
}

static void registrarSoloTelemetria(httpd_handle_t server) {
  httpd_uri_t u4 = {};
  u4.uri = "/mapa";
  u4.method = HTTP_GET;
  u4.handler = mapa_handler;
  httpd_register_uri_handler(server, &u4);

  httpd_uri_t u1 = {};
  u1.uri = "/telemetry";
  u1.method = HTTP_GET;
  u1.handler = telemetry_handler;
  httpd_register_uri_handler(server, &u1);

  httpd_uri_t u2 = {};
  u2.uri = "/historial";
  u2.method = HTTP_GET;
  u2.handler = historial_handler;
  httpd_register_uri_handler(server, &u2);

  httpd_uri_t u3 = {};
  u3.uri = "/cmd";
  u3.method = HTTP_GET;
  u3.handler = cmd_handler;
  httpd_register_uri_handler(server, &u3);

}

// Puerto 82: telemetria y consola
void registrarTelemetria(httpd_handle_t server) {
  limpiarMapaUno();
  while (arranqueId == 0) arranqueId = esp_random() & 0x7FFFFFFF;
  registrarSoloTelemetria(server);
  Serial.println("TEL: /telemetry, /historial, /mapa y /cmd listos en el puerto 82");
  registrarConsola(server);
}

// Puerto 83: telemetria sin video
void startTelemetriaServer() {
  static httpd_handle_t tel_httpd = NULL;
  httpd_config_t config = HTTPD_DEFAULT_CONFIG();
  config.server_port = 83;
  config.ctrl_port = 32771;
  config.max_open_sockets = 3;
  config.lru_purge_enable = true;
  config.stack_size = 6144;   // 4096 iba justo con snprintf de floats
  config.send_wait_timeout = 2;
  if (arranqueId == 0) arranqueId = esp_random() & 0x7FFFFFFF;
  if (httpd_start(&tel_httpd, &config) != ESP_OK) {
    Serial.println("TEL: no se pudo iniciar el servidor del puerto 83 (se usa el 82)");
    return;
  }
  registrarSoloTelemetria(tel_httpd);
  registrarConsola(tel_httpd);   // P3: /consola y /enviar sin depender del puerto del video
  Serial.println("TEL: /telemetry, /historial, /mapa, /cmd, /consola y /enviar en el puerto 83 (sin video, para Python)");
}
