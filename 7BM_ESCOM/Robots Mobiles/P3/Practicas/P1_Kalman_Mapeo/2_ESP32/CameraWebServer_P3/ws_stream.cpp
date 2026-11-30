// ws_stream.cpp - video por WebSocket en el puerto 82 (ws://<IP>:82/ws)
// Cada cuadro JPEG va como un mensaje binario. El mismo servidor publica la
// telemetria (telemetria.cpp) y la consola (consola.cpp).
#include "Arduino.h"
#include "esp_http_server.h"
#include "esp_camera.h"
#include "esp_timer.h"
#include "img_converters.h"
#include "lwip/sockets.h"
#include "esp_system.h"
#include <WiFi.h>
#include <errno.h>

extern bool camaraOk;

#ifndef CONFIG_HTTPD_WS_SUPPORT
#error "Este core de ESP32 no trae soporte WebSocket en esp_http_server (usa el core 3.x)"
#endif

#define WS_MAX_CLIENTS 4

static httpd_handle_t ws_httpd = NULL;

void registrarTelemetria(httpd_handle_t server);

// Pagina en http://<IP>:82/
static const char WS_PAGE[] = R"rawliteral(<!doctype html>
<html lang="es"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>ESP32-CAM WebSocket</title>
<style>
 body{margin:0;background:#111;color:#eee;font-family:system-ui,sans-serif;text-align:center}
 header{padding:10px;font-weight:600}
 #v{display:block;margin:0 auto;max-width:100%;width:640px;aspect-ratio:4/3;object-fit:contain;background:#000}
 .bar{display:flex;flex-wrap:wrap;gap:12px;justify-content:center;align-items:center;padding:10px}
 .st{font-family:monospace;font-size:15px;padding:6px;color:#7fdc7f}
 select,input,button{font-size:15px}
</style></head><body>
<header>ESP32-CAM &middot; Stream por WebSocket</header>
<img id="v" alt="">
<div class="st" id="st">Conectando...</div>
<div class="bar">
 <label>Resolucion
  <select id="fs">
   <option value="5">QVGA 320x240</option>
   <option value="6">CIF 400x296</option>
   <option value="8">VGA 640x480</option>
   <option value="9">SVGA 800x600</option>
   <option value="10">XGA 1024x768</option>
  </select></label>
 <label>Calidad JPEG (10 = mejor, 40 = mas rapido)
  <input id="q" type="range" min="10" max="40" value="15"><span id="qv">15</span></label>
</div>
<div class="bar">
 <span>Robot (una orden por clic):</span>
 <button data-c="L" title="girar 90 izq">&#8630;</button><button data-c="F" title="avanzar una celda">&#8593;</button>
 <button data-c="B" title="media vuelta">&#8595;</button><button data-c="R" title="girar 90 der">&#8631;</button>
 <button data-c="M">Medir</button><button data-c="G">Explorar</button><button data-c="S">Alto</button>
 <button data-c="Z">Borrar mapa</button>
</div>
<div class="st" id="tel">Telemetria: esperando...</div>
<script>
const img=document.getElementById('v'), st=document.getElementById('st');
let rssi=null, ws, busy=false, prevUrl=null, frames=0, dropped=0, bytes=0, total=0, t0=performance.now();

function connect(){
  ws=new WebSocket(`ws://${location.host}/ws`);
  ws.binaryType='blob';
  ws.onopen = ()=>{ st.textContent='Conectado, esperando cuadros...'; sendCfg(); };
  ws.onclose= ()=>{ st.textContent='Desconectado, reintentando...'; setTimeout(connect,1000); };
  ws.onmessage=e=>{
    if(typeof e.data==='string'){
      const m=/rssi=(-?\d+)/.exec(e.data); if(m && m[1]!=='0') rssi=+m[1];
      return;
    }
    bytes+=e.data.size; total++;
    if(busy){ dropped++; return; }
    busy=true;
    const url=URL.createObjectURL(e.data);
    img.onload=img.onerror=()=>{ if(prevUrl) URL.revokeObjectURL(prevUrl); prevUrl=url; busy=false; frames++; };
    img.src=url;
  };
}
function sendCfg(){
  if(ws && ws.readyState===1){
    ws.send('framesize='+document.getElementById('fs').value);
    ws.send('quality='+document.getElementById('q').value);
  }
}
document.getElementById('fs').onchange=sendCfg;
document.getElementById('q').oninput=e=>{ document.getElementById('qv').textContent=e.target.value; };
document.getElementById('q').onchange=sendCfg;

function orden(c){ fetch('/cmd?c='+c).catch(()=>{}); }
document.querySelectorAll('button[data-c]').forEach(b=>{ b.onclick=()=>orden(b.dataset.c); });
const DIRS=['N','E','S','O'], tel=document.getElementById('tel');
setInterval(()=>{
  fetch('/telemetry').then(r=>r.json()).then(t=>{
    tel.textContent = t.seq<0 ? 'Telemetria: sin datos del UNO (revisa el divisor y el cable TX)' :
      `seq ${t.seq} | pose (${t.x},${t.y},${DIRS[t.dir]}) | frente ${t.front} | izq ${t.left} | der ${t.right} cm`;
  }).catch(()=>{ tel.textContent='Telemetria: sin respuesta'; });
},700);

setInterval(()=>{
  const dt=(performance.now()-t0)/1000;
  if(ws && ws.readyState===1){
    ws.send('ping');
    if(total===0) st.textContent='Conectado, esperando cuadros... (revisa el Monitor Serie)';
    else {
      const kbFrame = frames+dropped ? (bytes/1024/(frames+dropped)).toFixed(1) : 0;
      const senal = rssi===null ? '' : ` | senal ${rssi} dBm${rssi < -75 ? ' (DEBIL)' : ''}`;
      st.textContent=`${(frames/dt).toFixed(1)} fps mostrados | ${dropped} descartados | ${kbFrame} KB/cuadro | ${(bytes*8/1000/dt).toFixed(0)} kbit/s${senal}`;
    }
  }
  frames=0; dropped=0; bytes=0; t0=performance.now();
},1000);
connect();
</script></body></html>)rawliteral";

static esp_err_t page_handler(httpd_req_t *req) {
  httpd_resp_set_type(req, "text/html");
  return httpd_resp_send(req, WS_PAGE, HTTPD_RESP_USE_STRLEN);
}

// "cmd=F150" del cliente -> "%F150#" al UNO
void enviarAlUno(const char *orden) {
  Serial2.printf("%%%s#", orden);
}

// Ordenes recibidas por WiFi
volatile uint32_t contadorOrdenesWs = 0;

bool orden_valida(const char *o) {
  size_t n = strlen(o);
  if (n == 0 || n > 12 || !strchr("FBLRSC12GMZIEOPQVAWHKT", o[0])) return false;
  // P3: tambien letras y punto (GL, T-12.5, PRF0.5, PKP2...)
  for (size_t i = 1; i < n; i++) {
    if (!isalnum((unsigned char)o[i]) && o[i] != ',' && o[i] != '-' && o[i] != '.') return false;
  }
  return true;
}

// Cliente que pidio "pausa=1": sigue conectado (asi no se manda S al robot)
// pero no se le envian cuadros. Se olvida cuando ese socket se cierra.
static volatile int fdPausado = -1;

// Texto del cliente: "framesize=8", "quality=12", "cmd=F150", "pausa=1"
static void apply_command(const char *cmd, int fd) {
  int pausa;
  if (sscanf(cmd, "pausa=%d", &pausa) == 1) {
    if (pausa) fdPausado = fd;
    else if (fdPausado == fd) fdPausado = -1;
    Serial.printf("WS: video %s para el socket %d\n", pausa ? "en pausa" : "reanudado", fd);
    return;
  }
  if (strncmp(cmd, "cmd=", 4) == 0) {
    const char *orden = cmd + 4;
    if (orden_valida(orden)) {
      enviarAlUno(orden);
      contadorOrdenesWs = contadorOrdenesWs + 1;
      Serial.printf("WS: orden al UNO -> %%%s#\n", orden);
    } else {
      Serial.printf("WS: orden invalida ignorada: %s\n", orden);
    }
    return;
  }

  sensor_t *s = esp_camera_sensor_get();
  if (!s) return;
  int val;
  if (sscanf(cmd, "framesize=%d", &val) == 1) {
    if (val >= FRAMESIZE_QQVGA && val <= FRAMESIZE_UXGA) s->set_framesize(s, (framesize_t)val);
    Serial.printf("WS: resolucion -> %d\n", val);
  } else if (sscanf(cmd, "quality=%d", &val) == 1) {
    if (val >= 4 && val <= 63) s->set_quality(s, val);
    Serial.printf("WS: calidad -> %d\n", val);
  }
}

// /ws: handshake y mensajes del cliente
static esp_err_t ws_handler(httpd_req_t *req) {
  if (req->method == HTTP_GET) {
    int sockfd = httpd_req_to_sockfd(req);
    int nodelay = 1;
    setsockopt(sockfd, IPPROTO_TCP, TCP_NODELAY, &nodelay, sizeof(nodelay));
    Serial.printf("WS: handshake listo (socket %d, TCP_NODELAY activo)\n", sockfd);
    return ESP_OK;
  }

  httpd_ws_frame_t pkt;
  memset(&pkt, 0, sizeof(pkt));
  esp_err_t ret = httpd_ws_recv_frame(req, &pkt, 0);  // longitud
  if (ret != ESP_OK) return ret;
  if (pkt.len == 0) return ESP_OK;

  uint8_t buf[64];
  if (pkt.len >= sizeof(buf)) return ESP_FAIL;
  pkt.payload = buf;
  ret = httpd_ws_recv_frame(req, &pkt, pkt.len);
  if (ret != ESP_OK) return ret;
  buf[pkt.len] = 0;

  if (pkt.type == HTTPD_WS_TYPE_TEXT) apply_command((const char *)buf, httpd_req_to_sockfd(req));
  return ESP_OK;
}

// Sockets con handshake WebSocket completo
static size_t get_ws_clients(int *out) {
  int fds[WS_MAX_CLIENTS + 2];
  size_t n = WS_MAX_CLIENTS + 2;
  if (httpd_get_client_list(ws_httpd, &n, fds) != ESP_OK) return 0;
  size_t count = 0;
  for (size_t i = 0; i < n; i++) {
    if (httpd_ws_get_fd_info(ws_httpd, fds[i]) == HTTPD_WS_CLIENT_WEBSOCKET) out[count++] = fds[i];
  }
  return count;
}

// httpd_ws_send_frame_async() hace un solo send() y con WiFi lento se pierde
// parte del cuadro. Aqui se arma la cabecera y se repite send() hasta terminar.
#define WS_ENVIO_MAX_MS 4000

static bool send_all(int fd, const uint8_t *buf, size_t len, int64_t limite_us) {
  while (len > 0) {
    int r = send(fd, buf, len, 0);
    if (r > 0) {
      buf += r;
      len -= r;
      continue;
    }
    if (r < 0 && (errno == EAGAIN || errno == EWOULDBLOCK || errno == EINTR) && esp_timer_get_time() < limite_us) {
      vTaskDelay(1);
      continue;
    }
    return false;
  }
  return true;
}

typedef struct {
  uint8_t opcode;  // 0x2 binario, 0x1 texto
  int fd;
  const uint8_t *buf;
  size_t len;
  bool ok;
  SemaphoreHandle_t listo;
} envio_t;

// Corre en la tarea del servidor (httpd_queue_work)
static void envio_work(void *arg) {
  envio_t *e = (envio_t *)arg;
  uint8_t hdr[10];
  size_t hl;
  hdr[0] = 0x80 | e->opcode;
  if (e->len < 126) {
    hdr[1] = (uint8_t)e->len;
    hl = 2;
  } else if (e->len < 65536) {
    hdr[1] = 126;
    hdr[2] = (uint8_t)(e->len >> 8);
    hdr[3] = (uint8_t)(e->len);
    hl = 4;
  } else {
    hdr[1] = 127;
    uint64_t n = e->len;
    for (int i = 0; i < 8; i++) hdr[2 + i] = (uint8_t)(n >> (56 - 8 * i));
    hl = 10;
  }
  int64_t limite = esp_timer_get_time() + (int64_t)WS_ENVIO_MAX_MS * 1000;
  e->ok = send_all(e->fd, hdr, hl, limite) && send_all(e->fd, e->buf, e->len, limite);
  xSemaphoreGive(e->listo);
}

static SemaphoreHandle_t ws_envio_mutex = NULL;
static SemaphoreHandle_t ws_envio_listo = NULL;

static bool enviar_ws(int fd, uint8_t opcode, const uint8_t *buf, size_t len) {
  if (!ws_envio_mutex || !ws_envio_listo) return false;
  xSemaphoreTake(ws_envio_mutex, portMAX_DELAY);
  envio_t e = {opcode, fd, buf, len, false, ws_envio_listo};
  if (httpd_queue_work(ws_httpd, envio_work, &e) != ESP_OK) {
    xSemaphoreGive(ws_envio_mutex);
    return false;
  }
  xSemaphoreTake(ws_envio_listo, portMAX_DELAY);
  bool resultado = e.ok;
  xSemaphoreGive(ws_envio_mutex);
  return resultado;
}

static bool enviar_cuadro(int fd, const uint8_t *buf, size_t len) {
  return enviar_ws(fd, 0x2, buf, len);
}

static bool enviar_texto(int fd, const char *txt) {
  return enviar_ws(fd, 0x1, (const uint8_t *)txt, strlen(txt));
}

// Motivo del ultimo reinicio y senal WiFi
const char *motivo_reinicio() {
  switch (esp_reset_reason()) {
    case ESP_RST_POWERON:   return "ENCENDIDO (se conecto la alimentacion)";
    case ESP_RST_EXT:       return "BOTON RST";
    case ESP_RST_SW:        return "REINICIO POR SOFTWARE";
    case ESP_RST_PANIC:     return "ERROR DEL PROGRAMA (panic)";
    case ESP_RST_INT_WDT:
    case ESP_RST_TASK_WDT:
    case ESP_RST_WDT:       return "WATCHDOG (programa trabado)";
    case ESP_RST_BROWNOUT:  return "BROWNOUT (bajo voltaje: bateria o picos de los motores)";
    case ESP_RST_DEEPSLEEP: return "DEEP SLEEP";
    default:                return "DESCONOCIDO";
  }
}

static int rssi_actual() {
  return (WiFi.getMode() & WIFI_MODE_STA) ? WiFi.RSSI() : 0;
}

// El video va solo al cliente mas reciente
static int elegir_destino(const int *clients, size_t count) {
  static int previos[WS_MAX_CLIENTS + 2];
  static size_t nprev = 0;
  static int destino = -1;

  bool sigue = false;
  for (size_t i = 0; i < count; i++) if (clients[i] == destino) sigue = true;
  if (!sigue) destino = -1;

  for (size_t i = 0; i < count; i++) {
    bool estaba = false;
    for (size_t j = 0; j < nprev; j++) if (previos[j] == clients[i]) estaba = true;
    if (!estaba) destino = clients[i];
  }
  if (destino == -1 && count > 0) destino = clients[0];

  memcpy(previos, clients, count * sizeof(int));
  nprev = count;
  return destino;
}

// Tarea de captura y envio
static void ws_stream_task(void *arg) {
  uint32_t frames = 0, bytes = 0;
  int64_t t_stat = esp_timer_get_time();
  int clients[WS_MAX_CLIENTS + 2];
  size_t last_count = 0;
  int last_dest = -1;

  for (;;) {
    size_t count = get_ws_clients(clients);
    if (count != last_count) {
      Serial.printf("WS: %u cliente(s) conectado(s)\n", (unsigned)count);
      if (count == 0) {
        enviarAlUno("S");  // sin clientes: detener
        contadorOrdenesWs = contadorOrdenesWs + 1;
        Serial.println("WS: sin clientes -> robot detenido");
      }
      last_count = count;
    }
    // El video va al cliente mas nuevo que NO este en pausa
    int pausado = fdPausado;
    bool sigue = false;
    int activos[WS_MAX_CLIENTS + 2];
    size_t nActivos = 0;
    for (size_t i = 0; i < count; i++) {
      if (clients[i] == pausado) sigue = true;
      else activos[nActivos++] = clients[i];
    }
    if (pausado >= 0 && !sigue) fdPausado = -1;  // ese socket ya se cerro
    int dest = elegir_destino(activos, nActivos);
    if (dest != last_dest) {
      if (dest >= 0) {
        int nodelay = 1;
        setsockopt(dest, IPPROTO_TCP, TCP_NODELAY, &nodelay, sizeof(nodelay));
        Serial.printf("WS: video -> socket %d\n", dest);
        char info[160];
        snprintf(info, sizeof(info), "info reinicio=%s|encendido_hace=%lus|rssi=%d",
                 motivo_reinicio(), (unsigned long)(millis() / 1000), rssi_actual());
        enviar_texto(dest, info);
      }
      last_dest = dest;
    }
    if (dest < 0) {
      vTaskDelay(pdMS_TO_TICKS(100));
      continue;
    }

    if (!camaraOk) {
      vTaskDelay(pdMS_TO_TICKS(500));
      continue;
    }
    camera_fb_t *fb = esp_camera_fb_get();
    if (!fb) {
      Serial.println("WS: no se pudo capturar cuadro");
      vTaskDelay(pdMS_TO_TICKS(10));
      continue;
    }

    uint8_t *jpg = fb->buf;
    size_t jpg_len = fb->len;
    bool converted = false;
    if (fb->format != PIXFORMAT_JPEG) {
      converted = frame2jpg(fb, 80, &jpg, &jpg_len);
      if (!converted) {
        esp_camera_fb_return(fb);
        continue;
      }
    }

    bool ok = enviar_cuadro(dest, jpg, jpg_len);

    if (converted) free(jpg);
    esp_camera_fb_return(fb);

    if (!ok) {
      Serial.printf("WS: no se pudo enviar el cuadro al socket %d, se cierra (el cliente se reconecta)\n", dest);
      httpd_sess_trigger_close(ws_httpd, dest);
      vTaskDelay(pdMS_TO_TICKS(50));
      continue;
    }

    frames++;
    bytes += jpg_len;
    int64_t now = esp_timer_get_time();
    if (now - t_stat >= 2000000) {  // cada 2 s
      float dt = (now - t_stat) / 1e6f;
      float fps = frames / dt, kb = bytes / 1024.0f / (frames ? frames : 1);
      int rssi = rssi_actual();
      Serial.printf("WS: %.1f fps, %.1f KB/cuadro, %.0f kbit/s, senal %d dBm\n", fps, kb, bytes * 8 / 1000.0f / dt, rssi);
      char st[96];
      snprintf(st, sizeof(st), "stat fps=%.1f|kb=%.1f|rssi=%d|uptime=%lu", fps, kb, rssi, (unsigned long)(millis() / 1000));
      enviar_texto(dest, st);
      frames = 0;
      bytes = 0;
      t_stat = now;
    }
  }
}

void startWsStream() {
  if (!ws_envio_mutex) ws_envio_mutex = xSemaphoreCreateMutex();
  if (!ws_envio_listo) ws_envio_listo = xSemaphoreCreateBinary();
  httpd_config_t config = HTTPD_DEFAULT_CONFIG();
  config.server_port = 82;
  config.ctrl_port = 32770;
  config.max_open_sockets = WS_MAX_CLIENTS;
  config.lru_purge_enable = true;
  config.max_uri_handlers = 12;
  config.stack_size = 6144;
  config.send_wait_timeout = 2;

  httpd_uri_t page_uri = {};
  page_uri.uri = "/";
  page_uri.method = HTTP_GET;
  page_uri.handler = page_handler;

  httpd_uri_t ws_uri = {};
  ws_uri.uri = "/ws";
  ws_uri.method = HTTP_GET;
  ws_uri.handler = ws_handler;
  ws_uri.is_websocket = true;

  if (httpd_start(&ws_httpd, &config) != ESP_OK) {
    Serial.println("WS: no se pudo iniciar el servidor en el puerto 82");
    return;
  }
  httpd_register_uri_handler(ws_httpd, &page_uri);
  httpd_register_uri_handler(ws_httpd, &ws_uri);
  registrarTelemetria(ws_httpd);

  // Nucleo 1 (WiFi en el 0)
  if (xTaskCreatePinnedToCore(ws_stream_task, "ws_stream", 6144, NULL, 2, NULL, 1) != pdPASS) {
    Serial.println("WS: no se pudo crear la tarea de video");
    return;
  }
  Serial.println("WS: servidor listo en el puerto 82");
}
