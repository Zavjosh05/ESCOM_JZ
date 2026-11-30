// consola.cpp - Monitor Serie del UNO por WiFi
//   /calibrar          pagina
//   /consola?desde=N   lineas del UNO con id > N
//   /enviar?t=texto    manda %texto# al UNO (vacio = Enter)
#include "Arduino.h"
#include "esp_http_server.h"

void enviarAlUno(const char *orden);

// P3: 300 lineas de 80 (~24 KB). Las lineas K del UNO miden ~60 caracteres.
#define CONSOLA_N 300
#define CONSOLA_LARGO 80

static char consola[CONSOLA_N][CONSOLA_LARGO];
static uint32_t consolaId[CONSOLA_N];
static uint32_t consolaUltimo = 0;
static portMUX_TYPE consolaMux = portMUX_INITIALIZER_UNLOCKED;

void consola_agregar(const char *linea) {
  portENTER_CRITICAL(&consolaMux);
  consolaUltimo++;
  int i = consolaUltimo % CONSOLA_N;
  strncpy(consola[i], linea, CONSOLA_LARGO - 1);
  consola[i][CONSOLA_LARGO - 1] = '\0';
  consolaId[i] = consolaUltimo;
  portEXIT_CRITICAL(&consolaMux);
}

// Texto -> cadena JSON
static int aJson(const char *s, char *out, int n) {
  int k = 0;
  for (; *s && k < n - 7; s++) {
    unsigned char c = *s;
    if (c == '"' || c == '\\') {
      out[k++] = '\\';
      out[k++] = c;
    } else if (c < 32 || c > 126) {
      out[k++] = ' ';
    } else {
      out[k++] = c;
    }
  }
  out[k] = '\0';
  return k;
}

static esp_err_t consola_handler(httpd_req_t *req) {
  long desde = -1;
  char query[32], val[16];
  if (httpd_req_get_url_query_str(req, query, sizeof(query)) == ESP_OK &&
      httpd_query_key_value(query, "desde", val, sizeof(val)) == ESP_OK) {
    desde = atol(val);
  }
  httpd_resp_set_type(req, "application/json");
  httpd_resp_set_hdr(req, "Access-Control-Allow-Origin", "*");
  httpd_resp_set_hdr(req, "Cache-Control", "no-store");

  uint32_t ultimo;
  portENTER_CRITICAL(&consolaMux);
  ultimo = consolaUltimo;
  portEXIT_CRITICAL(&consolaMux);

  char buf[CONSOLA_LARGO * 2 + 40];
  snprintf(buf, sizeof(buf), "{\"ultimo\":%lu,\"lineas\":[", (unsigned long)ultimo);
  httpd_resp_send_chunk(req, buf, HTTPD_RESP_USE_STRLEN);
  bool primero = true;
  uint32_t inicio = (ultimo > CONSOLA_N) ? ultimo - CONSOLA_N + 1 : 1;
  for (uint32_t id = inicio; id <= ultimo && ultimo > 0; id++) {
    if ((long)id <= desde) continue;
    char texto[CONSOLA_LARGO];
    bool vale;
    portENTER_CRITICAL(&consolaMux);
    int i = id % CONSOLA_N;
    vale = (consolaId[i] == id);
    memcpy(texto, consola[i], CONSOLA_LARGO);
    portEXIT_CRITICAL(&consolaMux);
    if (!vale) continue;
    int n = snprintf(buf, sizeof(buf), "%s{\"id\":%lu,\"t\":\"", primero ? "" : ",", (unsigned long)id);
    n += aJson(texto, buf + n, sizeof(buf) - n - 3);
    strcpy(buf + n, "\"}");
    httpd_resp_send_chunk(req, buf, HTTPD_RESP_USE_STRLEN);
    primero = false;
  }
  httpd_resp_send_chunk(req, "]}", HTTPD_RESP_USE_STRLEN);
  return httpd_resp_send_chunk(req, NULL, 0);
}

static esp_err_t enviar_handler(httpd_req_t *req) {
  char query[48], t[24] = "";
  if (httpd_req_get_url_query_str(req, query, sizeof(query)) == ESP_OK) {
    httpd_query_key_value(query, "t", t, sizeof(t));
  }
  // Solo letras, numeros, punto y signo menos
  for (char *p = t; *p; p++) {
    if (!isalnum((unsigned char)*p) && *p != '.' && *p != '-') {
      httpd_resp_set_status(req, "400 Bad Request");
      return httpd_resp_send(req, "{\"ok\":false}", HTTPD_RESP_USE_STRLEN);
    }
  }
  enviarAlUno(t);
  char eco[32];
  snprintf(eco, sizeof(eco), "> %s", t[0] ? t : "(Enter)");
  consola_agregar(eco);
  Serial.printf("CONSOLA: al UNO -> %%%s#\n", t);
  httpd_resp_set_type(req, "application/json");
  httpd_resp_set_hdr(req, "Cache-Control", "no-store");
  return httpd_resp_send(req, "{\"ok\":true}", HTTPD_RESP_USE_STRLEN);
}

static const char PAGINA_CALIBRAR[] = R"HTML(<!doctype html>
<html lang="es"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Calibracion del robot</title>
<style>
body{margin:0;font-family:system-ui,sans-serif;background:#16181d;color:#e8e8e8}
header{padding:10px 14px;background:#20242c;font-weight:600}
#con{height:58vh;overflow-y:auto;background:#000;color:#8ef58e;font:13px/1.35 ui-monospace,Consolas,monospace;
white-space:pre-wrap;padding:8px 10px;margin:10px;border-radius:6px}
#con .yo{color:#ffd85c}#con .av{color:#ff8c8c}
.fila{display:flex;gap:6px;margin:0 10px 8px;flex-wrap:wrap}
input{flex:1;min-width:120px;font-size:17px;padding:8px;border-radius:6px;border:1px solid #555;background:#0e1014;color:#fff}
button{font-size:16px;padding:8px 12px;border-radius:6px;border:0;background:#3a4252;color:#fff;cursor:pointer}
button.alto{background:#c0392b;font-weight:700}button.ok{background:#2d7d46}
p{margin:4px 12px;color:#aab;font-size:13px}
</style></head><body>
<header>Calibracion del robot (por WiFi) <span id="estado" style="float:right;font-weight:400"></span></header>
<div id="con"></div>
<div class="fila"><input id="t" placeholder="numero u orden, Enter para enviar" autocomplete="off">
<button class="ok" onclick="env()">Enviar</button><button onclick="env('')">Enter</button></div>
<div class="fila">
<button onclick="env('1')">1 Sensores</button><button onclick="env('2')">2 Recto</button>
<button onclick="env('3')">3 Velocidad</button><button onclick="env('4')">4 Giro</button>
<button onclick="env('4I')">4I</button><button onclick="env('5')">5 Celdas</button>
<button onclick="env('6')">6 Freno</button><button onclick="env('7')">7 Config.h</button>
<button onclick="env('H')">Menu</button><button onclick="env('X')">X cancelar</button>
<button class="alto" onclick="env('S')">ALTO</button></div>
<p>Lo que el UNO imprime aparece arriba (lo que ustedes mandan, en amarillo). "Enter" sirve para "Enter para empezar".
ALTO detiene cualquier movimiento. Solo se pueden mandar letras, numeros, punto y signo menos (ej. 87, -20, A-5, V150).</p>
<script>
let desde=-1,fallas=0;const con=document.getElementById('con'),t=document.getElementById('t'),est=document.getElementById('estado');
function add(s,c){const d=document.createElement('div');if(c)d.className=c;d.textContent=s;con.appendChild(d);
while(con.childNodes.length>400)con.removeChild(con.firstChild);con.scrollTop=con.scrollHeight;}
async function poll(){try{const r=await fetch('/consola?desde='+desde,{cache:'no-store'});const j=await r.json();
if(j.ultimo<desde)desde=-1;for(const l of j.lineas){add(l.t,l.t.startsWith('> ')?'yo':'');desde=l.id;}
fallas=0;est.textContent='conectado';}catch(e){if(++fallas>3)est.textContent='sin conexion...';}
setTimeout(poll,350);}
async function env(v){if(v===undefined){v=t.value.trim();t.value='';}
try{const r=await fetch('/enviar?t='+encodeURIComponent(v),{cache:'no-store'});
if(!r.ok)add('(no se mando "'+v+'": solo letras, numeros, punto y signo menos)','av');}catch(e){add('(sin conexion con el robot)','av');}
t.focus();}
t.addEventListener('keydown',e=>{if(e.key==='Enter')env();});poll();t.focus();
</script></body></html>)HTML";

static esp_err_t calibrar_handler(httpd_req_t *req) {
  httpd_resp_set_type(req, "text/html; charset=utf-8");
  httpd_resp_set_hdr(req, "Cache-Control", "no-store");
  return httpd_resp_send(req, PAGINA_CALIBRAR, HTTPD_RESP_USE_STRLEN);
}

void registrarConsola(httpd_handle_t server) {
  httpd_uri_t a = {};
  a.uri = "/consola";
  a.method = HTTP_GET;
  a.handler = consola_handler;
  httpd_register_uri_handler(server, &a);

  httpd_uri_t b = {};
  b.uri = "/enviar";
  b.method = HTTP_GET;
  b.handler = enviar_handler;
  httpd_register_uri_handler(server, &b);

  httpd_uri_t c = {};
  c.uri = "/calibrar";
  c.method = HTTP_GET;
  c.handler = calibrar_handler;
  httpd_register_uri_handler(server, &c);

  Serial.println("CONSOLA: /calibrar, /consola y /enviar listos en el puerto 82");
}
