import socket
import threading
import random
import time
import itertools
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap

tamanio_cuadricula = 30
block_size = 5
home = (0, 0)
bid_timeout = 1.5

server = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
server.bind(("0.0.0.0", 5000))
server.listen()

print("Servidor listo...")
num_agentes = int(input("Introduzca el numero de agentes: "))
num_bomberos = 2 * num_agentes
num_fuegos = 10 * num_agentes
num_tesoros = 20

grid = np.zeros((tamanio_cuadricula, tamanio_cuadricula))

plt.ion()
fig, ax = plt.subplots()

colores = [
    "white",
    "orange",
    "gold",
    "blue",
    "red",
    "green",
    "purple",
    "cyan",
    "black",
    "black",
    "lime",
]

# Rellenar hasta 20
while len(colores) < 20:
    colores.append("black")

colores.extend([
    "darkred",
    "magenta",
    "brown",
    "pink",
    "navy",
])

cmap_personalizado = ListedColormap(colores)

img = ax.imshow(
    grid,
    cmap=cmap_personalizado,
    vmin=0,
    vmax=len(colores)-1
)

ax.set_title("Servidor")
ax.set_xticks(range(tamanio_cuadricula))
ax.set_yticks(range(tamanio_cuadricula))

fuegos = {}
tesoros = set()

celdas_exploradas = {}

while len(fuegos) < num_fuegos:
    x = random.randint(0, tamanio_cuadricula - 1)
    y = random.randint(0, tamanio_cuadricula - 1)
    if (x, y) != home:
        fuegos[(x, y)] = random.choice([1, 3])

while len(tesoros) < num_tesoros:
    x = random.randint(0, tamanio_cuadricula - 1)
    y = random.randint(0, tamanio_cuadricula - 1)
    if (x, y) not in fuegos and (x, y) != home:
        tesoros.add((x, y))

for (x, y), duracion in fuegos.items():
    grid[x][y] = 1 if duracion == 1 else 4

for (x, y) in tesoros:
    grid[x][y] = 2

bloques = []
for i in range(0, tamanio_cuadricula, block_size):
    for j in range(0, tamanio_cuadricula, block_size):
        bloques.append((i, j))

lock = threading.Lock()
server_running = True
vive_plot = True
objetivos_encontrados = set()
agent_color = {}

agents = {}
agents_by_sock = {}
agent_id_counter = itertools.count(1)
task_id_counter = itertools.count(1)
handler_threads = []
contract_threads = []

contract_responses = {}
active_awards = {}
contract_lock = threading.Lock()

estado_fuegos = {pos: "pending" for pos in fuegos}

bomberos_globales = {}

class AgentInfo:
    def __init__(self, agent_id, sock, addr):
        self.id = agent_id
        self.sock = sock
        self.addr = addr
        self.send_lock = threading.Lock()
        self.block_done = threading.Event()
        self.alive = True
        self.metricas = {
            "celdas": 0,
            "inicio": time.time(),
            "fin": 0,
            "bloquesitos": 0,
        }

    def send(self, linea):
        with self.send_lock:
            self.sock.sendall((linea + "\n").encode())


def broadcast(linea):
    for ag in list(agents.values()):
        if ag.alive:
            try:
                ag.send(linea)
            except OSError:
                ag.alive = False


def envia_objetos(agente):
    agente.send("Fuegos")
    for (x, y), duracion in fuegos.items():
        agente.send(f"{x},{y},{duracion}")
    agente.send("FinFuegos")

    agente.send("Tesoros")
    for x, y in tesoros:
        agente.send(f"{x},{y}")
    agente.send("FinTesoros")


def registrar_respuesta(task_id, respuesta):
    with contract_lock:
        info = contract_responses.get(task_id)
        if not info:
            return
        info["responses"].append(respuesta)
        if len(info["responses"]) >= info["expected"]:
            info["event"].set()


def manejar_fire(agent_id, fila, columna):
    pos = (fila, columna)
    with lock:
        if pos not in fuegos:
            broadcast(f"FIRE_CLEARED,{fila},{columna}")
            return

        estado = estado_fuegos.get(pos, "pending")
        if estado in ("assigned", "cleared"):
            return

        estado_fuegos[pos] = "assigned"
        duracion = fuegos[pos]

    print(f"CFP para incendio {fila},{columna} duracion={duracion}s")
    t = threading.Thread(target=contract_net_incendio, args=(fila, columna, duracion), daemon=True)
    contract_threads.append(t)
    t.start()


def contract_net_incendio(fila, columna, duracion):
    global server_running

    pos = (fila, columna)

    while server_running:
        with lock:
            if pos not in fuegos:
                return

        task_id = str(next(task_id_counter))
        evento = threading.Event()
        with contract_lock:
            contract_responses[task_id] = {
                "responses": [],
                "expected": len(agents),
                "event": evento,
            }

        for ag in list(agents.values()):
            if ag.alive:
                try:
                    ag.send(f"CFP,{task_id},{fila},{columna},{duracion}")
                except OSError:
                    ag.alive = False

        evento.wait(timeout=bid_timeout)

        with contract_lock:
            respuestas = contract_responses.pop(task_id, {"responses": []})["responses"]

        propuestas = [r for r in respuestas if r["tipo"] == "BID"]
        rechazos = [r for r in respuestas if r["tipo"] == "REJECT"]

        if propuestas:
            # Gana el menor costo: distancia Manhattan reportada por el bombero.
            ganador = min(propuestas, key=lambda r: r["distancia"])
            agente = agents.get(ganador["agent_id"])
            if agente and agente.alive:
                print(
                    f"AWARD fuego {fila},{columna} -> agente {ganador['agent_id']} "
                    f"bombero {ganador['bombero_id']} distancia {ganador['distancia']}"
                )
                try:
                    with contract_lock:
                        active_awards[task_id] = (fila, columna, duracion)
                    agente.send(
                        f"AWARD,{task_id},{ganador['bombero_id']},{fila},{columna},{duracion}"
                    )
                    return
                except OSError:
                    agente.alive = False

        motivos = [r.get("motivo", "sin_respuesta") for r in rechazos]
        print(f"Sin ganador para {fila},{columna}. Reintento. Rechazos={motivos}")
        with lock:
            if pos in fuegos:
                estado_fuegos[pos] = "pending"
        time.sleep(0.8)
        with lock:
            if pos in fuegos and estado_fuegos.get(pos) == "pending":
                estado_fuegos[pos] = "assigned"


def manejar_done(agent_id, task_id, fila, columna, bombero_id):
    global server_running
    pos = (fila, columna)
    with contract_lock:
        active_awards.pop(task_id, None)

    with lock:
        if pos in fuegos:
            del fuegos[pos]
        estado_fuegos[pos] = "cleared"
        grid[fila][columna] = 0
        print(f"Fuego apagado en {fila},{columna} por agente {agent_id}, bombero {bombero_id}")

        if not fuegos and len(objetivos_encontrados) == num_tesoros and not bloques:
            server_running = False

    limpiar_bombero_global(agent_id, bombero_id)
    broadcast(f"FIRE_CLEARED,{fila},{columna}")

def valor_base_celda(x, y):
    if (x, y) in fuegos:
        return 1 if fuegos[(x, y)] == 1 else 4

    if (x, y) in objetivos_encontrados:
        return 10

    if (x, y) in tesoros:
        return 2

    if (x, y) in celdas_exploradas:
        return celdas_exploradas[(x, y)]

    return 0

def manejar_ff_move(agent_id, task_id, bombero_id, fila, columna):
    clave = (agent_id, bombero_id)
    color = 20 + ((agent_id - 1) * 2) + bombero_id

    with lock:
        info = bomberos_globales.get(clave)

        if info:
            px, py = info["pos"]
            if 0 <= px < tamanio_cuadricula and 0 <= py < tamanio_cuadricula:
                if grid[px][py] == info["color"]:
                    grid[px][py] = valor_base_celda(px, py)

        if 0 <= fila < tamanio_cuadricula and 0 <= columna < tamanio_cuadricula:
            bomberos_globales[clave] = {"pos": (fila, columna), "color": color, "task_id": task_id}
            if (fila, columna) in fuegos:
                grid[fila][columna] = color
            elif (fila, columna) in tesoros and (fila, columna) not in objetivos_encontrados:
                grid[fila][columna] = color
            else:
                grid[fila][columna] = color


def limpiar_bombero_global(agent_id, bombero_id):
    clave = (agent_id, bombero_id)
    with lock:
        info = bomberos_globales.pop(clave, None)
        if not info:
            return
        x, y = info["pos"]
        if 0 <= x < tamanio_cuadricula and 0 <= y < tamanio_cuadricula:
            if grid[x][y] == info["color"]:
                if (x, y) in fuegos:
                    grid[x][y] = 1 if fuegos[(x, y)] == 1 else 4
                elif (x, y) in tesoros and (x, y) not in objetivos_encontrados:
                    grid[x][y] = 2
                elif (x, y) in objetivos_encontrados:
                    grid[x][y] = 10
                else:
                    grid[x][y] = 0


def procesar_linea(agente, line):
    global server_running

    partes = line.split(",")
    cmd = partes[0]

    if cmd == "MOVE":
        fila, columna = int(partes[1]), int(partes[2])
        with lock:
            celdas_exploradas[(fila, columna)] = agent_color[agente.id]

            if grid[fila][columna] == 0:
                grid[fila][columna] = agent_color[agente.id]
        agente.metricas["celdas"] += 1

    elif cmd == "FOUND":
        fila, columna = int(partes[1]), int(partes[2])
        with lock:
            if (fila, columna) in tesoros and (fila, columna) not in objetivos_encontrados:
                objetivos_encontrados.add((fila, columna))
                grid[fila][columna] = 10
                print(f"Tesoro encontrado por explorador {agente.id}: {fila},{columna}")

                if not fuegos and len(objetivos_encontrados) == num_tesoros and not bloques:
                    server_running = False
        agente.metricas["celdas"] += 1

    elif cmd == "FIRE":
        fila, columna = int(partes[1]), int(partes[2])
        manejar_fire(agente.id, fila, columna)

    elif cmd == "BID":
        task_id = partes[1]
        bombero_id = int(partes[2])
        distancia = int(partes[3])
        registrar_respuesta(
            task_id,
            {
                "tipo": "BID",
                "agent_id": agente.id,
                "bombero_id": bombero_id,
                "distancia": distancia,
            },
        )

    elif cmd == "REJECT":
        task_id = partes[1]
        motivo = partes[2]
        registrar_respuesta(
            task_id,
            {"tipo": "REJECT", "agent_id": agente.id, "motivo": motivo},
        )

    elif cmd == "FF_MOVE":
        task_id = partes[1]
        bombero_id = int(partes[2])
        fila, columna = int(partes[3]), int(partes[4])
        manejar_ff_move(agente.id, task_id, bombero_id, fila, columna)

    elif cmd == "DONE":
        task_id = partes[1]
        fila, columna = int(partes[2]), int(partes[3])
        bombero_id = int(partes[4])
        manejar_done(agente.id, task_id, fila, columna, bombero_id)

    elif cmd == "FAILED":
        task_id = partes[1]
        motivo = partes[2]
        with contract_lock:
            award = active_awards.pop(task_id, None)

        if award:
            fila, columna, duracion = award
            with lock:
                if (fila, columna) in fuegos:
                    estado_fuegos[(fila, columna)] = "pending"
            print(f"Award fallido para {fila},{columna}: agente {agente.id} reporto {motivo}")
            manejar_fire(agente.id, fila, columna)
        else:
            registrar_respuesta(
                task_id,
                {"tipo": "REJECT", "agent_id": agente.id, "motivo": motivo},
            )

    elif cmd == "Sobres":
        agente.block_done.set()


def lector_agente(agente):
    buffer = ""
    agente.sock.settimeout(1)

    while server_running or vive_plot:
        try:
            data = agente.sock.recv(1024).decode()
        except socket.timeout:
            continue
        except OSError:
            break

        if not data:
            break

        buffer += data
        while "\n" in buffer:
            line, buffer = buffer.split("\n", 1)
            line = line.strip()
            if line:
                procesar_linea(agente, line)

    agente.alive = False
    agente.metricas["fin"] = time.time()
    try:
        agente.sock.close()
    except OSError:
        pass


def asignador_bloques(agente):
    global vive_plot, server_running

    while server_running:
        with lock:
            if not bloques:
                break
            bloque_actual = bloques.pop(0)
            agente.metricas["bloquesitos"] += 1

        agente.block_done.clear()
        agente.send(f"Bloque,{bloque_actual[0]},{bloque_actual[1]}")

        while server_running and agente.alive and not agente.block_done.wait(timeout=0.2):
            pass

def aceptar_conexiones():
    global vive_plot

    print(f"Esperando {num_agentes} agentes...")
    while len(agents) < num_agentes:
        sock, addr = server.accept()
        agent_id = next(agent_id_counter)
        ag = AgentInfo(agent_id, sock, addr)
        agents[agent_id] = ag
        agents_by_sock[sock] = ag
        agent_color[agent_id] = 10 + agent_id

        print(f"Agente {agent_id} conectado: {addr}")
        envia_objetos(ag)

    for ag in list(agents.values()):
        t = threading.Thread(target=lector_agente, args=(ag,), daemon=True)
        handler_threads.append(t)
        t.start()

    for ag in list(agents.values()):
        t = threading.Thread(target=asignador_bloques, args=(ag,), daemon=True)
        handler_threads.append(t)
        t.start()


threading.Thread(target=aceptar_conexiones, daemon=True).start()

while True:
    with lock:
        img.set_data(grid)
        sin_bloques = len(bloques) == 0
        sin_fuegos = len(fuegos) == 0
        tesoros_listos = len(objetivos_encontrados) == num_tesoros

    fig.canvas.draw_idle()
    plt.pause(0.05)

    if len(agents) == num_agentes and sin_bloques and sin_fuegos and tesoros_listos:
        server_running = False
        break

    if len(agents) == num_agentes and sin_bloques and sin_fuegos:
        pass

    vivos = any(t.is_alive() for t in handler_threads + contract_threads)
    if len(agents) == num_agentes and not server_running and not vivos:
        break

vive_plot = False
broadcast("Fin")

for thread in handler_threads + contract_threads:
    thread.join(timeout=2)

with lock:
    img.set_data(grid)
fig.canvas.draw()
plt.pause(1)

server.close()
print("Servidor finalizado")
print(f"Fuegos apagados: {num_fuegos - len(fuegos)}/{num_fuegos}")
print(f"Tesoros encontrados: {len(objetivos_encontrados)}/{num_tesoros}")

plt.ioff()
plt.show()
