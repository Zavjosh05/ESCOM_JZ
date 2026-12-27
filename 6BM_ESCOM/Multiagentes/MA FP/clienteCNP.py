import socket
import threading
import time
import queue
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap

HOST = "26.106.113.115"
PORT = 5000

tamanio_cuadricula = 30
block_size = 5
num_bomberos = 2
cargas_maximas = 2
home = (0, 0)
bid_timeout_local = 3.0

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

ax.set_title("Cliente")
ax.set_xticks(range(tamanio_cuadricula))
ax.set_yticks(range(tamanio_cuadricula))

fuegos = {}
fuegos_lock = threading.Lock()
tesoros = set()

lock = threading.Lock()
send_lock = threading.Lock()
running = True

comandos = queue.Queue()
fuegos_apagados_eventos = {}

bomberos_lock = threading.Lock()
bomberos = [
    {
        "id": i,
        "pos": [0, 0],
        "busy": False,
        "charges": cargas_maximas,
        "color": 20 + i,
        "target": None,
        "reserved_task": None,
    }
    for i in range(num_bomberos)
]

sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
sock.connect((HOST, PORT))


def enviar(linea: str):
    with send_lock:
        sock.sendall((linea + "\n").encode())

def enviar_posicion_bombero(task_id, bombero_id, x, y):
    enviar(f"FF_MOVE,{task_id},{bombero_id},{x},{y}")


def distancia_manhattan(a, b):
    return abs(a[0] - b[0]) + abs(a[1] - b[1])

def escoger_movimiento(posicion_actual, fila, columna):
    mejor_movimiento = list(posicion_actual)
    mejor_distancia = abs(fila - posicion_actual[0]) + abs(columna - posicion_actual[1])

    for i in [-1, 0, 1]:
        for j in [-1, 0, 1]:
            if i == 0 and j == 0:
                continue

            nx = posicion_actual[0] + i
            ny = posicion_actual[1] + j
            if not (0 <= nx < tamanio_cuadricula and 0 <= ny < tamanio_cuadricula):
                continue

            distancia_actual = abs(fila - nx) + abs(columna - ny)
            if distancia_actual < mejor_distancia:
                mejor_distancia = distancia_actual
                mejor_movimiento = [nx, ny]

    return mejor_movimiento


def recibir_objetos():
    buffer = ""
    seccion = None

    global fuegos, tesoros

    while True:
        data = sock.recv(1024).decode()
        if not data:
            return

        buffer += data
        while "\n" in buffer:
            line, buffer = buffer.split("\n", 1)
            line = line.strip()
            if not line:
                continue

            if line == "Fuegos":
                seccion = "Fuegos"
                continue
            if line == "FinFuegos":
                seccion = None
                continue
            if line == "Tesoros":
                seccion = "Tesoros"
                continue
            if line == "FinTesoros":
                return

            if seccion == "Fuegos":
                partes = line.split(",")
                x, y = int(partes[0]), int(partes[1])
                duracion = int(partes[2]) if len(partes) >= 3 else 1
                with fuegos_lock:
                    fuegos[(x, y)] = duracion
                with lock:
                    grid[x][y] = 1 if duracion == 1 else 4

            elif seccion == "Tesoros":
                x, y = map(int, line.split(","))
                tesoros.add((x, y))
                with lock:
                    grid[x][y] = 2


def mejor_bombero_disponible(x, y):
    with bomberos_lock:
        disponibles = [
            b for b in bomberos
            if not b["busy"] and b["charges"] > 0 and b.get("reserved_task") is None
        ]

        if disponibles:
            elegido = min(disponibles, key=lambda b: distancia_manhattan(b["pos"], (x, y)))
            elegido["reserved_task"] = str(x) + ":" + str(y)
            return elegido.copy(), distancia_manhattan(elegido["pos"], (x, y))

        if any(b["busy"] for b in bomberos):
            return None, "busy"

        return None, "empty"


def liberar_reserva(task_id, bombero_id):
    time.sleep(bid_timeout_local)
    with bomberos_lock:
        b = bomberos[bombero_id]
        if b.get("reserved_task") == task_id and not b["busy"]:
            b["reserved_task"] = None

def recargar_bomberos_sin_cargas():
    with bomberos_lock:
        for b in bomberos:
            if (
                b["pos"] == [home[0], home[1]]
                and b["charges"] <= 0
                and not b["busy"]
                and b.get("reserved_task") is None
            ):
                b["charges"] = cargas_maximas
                print(
                    f"\nEl bombero {b['id']} se quedó sin awa, reabasteciendo...\n"
                    f"Cargas restauradas a {cargas_maximas}.\n"
                )

def responder_cfp(task_id, x, y, duracion):
    bombero, distancia_o_motivo = mejor_bombero_disponible(x, y)

    if bombero is None:
        print(f"Incendio en ({x},{y}) rechazado por: {distancia_o_motivo}\n")
        enviar(f"REJECT,{task_id},{distancia_o_motivo}")

        if distancia_o_motivo == "empty":
            recargar_bomberos_sin_cargas()

        return

    with bomberos_lock:
        bomberos[bombero["id"]]["reserved_task"] = task_id

    threading.Thread(
        target=liberar_reserva,
        args=(task_id, bombero["id"]),
        daemon=True
    ).start()

    enviar(f"BID,{task_id},{bombero['id']},{distancia_o_motivo}")


def mover_bombero(task_id, bombero_id, x, y, duracion):
    global running

    with bomberos_lock:
        b = bomberos[bombero_id]
        if b["busy"] or b["charges"] <= 0 or b.get("reserved_task") not in (None, task_id):
            motivo = "busy" if b["busy"] else "empty"
            enviar(f"FAILED,{task_id},{motivo}")
            return
        b["reserved_task"] = None
        b["busy"] = True
        b["target"] = (x, y)
        b["charges"] -= 1
        posicion = list(b["pos"])
        color = b["color"]

    enviar_posicion_bombero(task_id, bombero_id, posicion[0], posicion[1])

    estado_anterior = 0

    while running and posicion != [x, y]:
        with lock:
            grid[posicion[0]][posicion[1]] = estado_anterior

        posicion = escoger_movimiento(posicion, x, y)

        with lock:
            estado_anterior = grid[posicion[0]][posicion[1]]
            grid[posicion[0]][posicion[1]] = color

        with bomberos_lock:
            bomberos[bombero_id]["pos"] = list(posicion)

        enviar_posicion_bombero(task_id, bombero_id, posicion[0], posicion[1])

        time.sleep(0.15)

    time.sleep(duracion)

    with lock:
        grid[x][y] = 0
    with fuegos_lock:
        fuegos.pop((x, y), None)

    enviar(f"DONE,{task_id},{x},{y},{bombero_id}")

    estado_anterior = 0
    while running and posicion != [home[0], home[1]]:
        with lock:
            grid[posicion[0]][posicion[1]] = estado_anterior

        posicion = escoger_movimiento(posicion, home[0], home[1])

        with lock:
            estado_anterior = grid[posicion[0]][posicion[1]]
            grid[posicion[0]][posicion[1]] = color

        with bomberos_lock:
            bomberos[bombero_id]["pos"] = list(posicion)

        enviar_posicion_bombero(task_id, bombero_id, posicion[0], posicion[1])

        time.sleep(0.15)

    with lock:
        grid[home[0]][home[1]] = estado_anterior

    with bomberos_lock:
        bomberos[bombero_id]["pos"] = [home[0], home[1]]
        bomberos[bombero_id]["busy"] = False
        bomberos[bombero_id]["target"] = None
        bomberos[bombero_id]["reserved_task"] = None


def marcar_fuego_apagado(x, y):
    with fuegos_lock:
        fuegos.pop((x, y), None)
    with lock:
        grid[x][y] = 0

    evento = fuegos_apagados_eventos.get((x, y))
    if evento:
        evento.set()


def lector_servidor():
    global running
    buffer = ""

    while running:
        try:
            data = sock.recv(1024).decode()
        except OSError:
            break
        if not data:
            break

        buffer += data
        while "\n" in buffer:
            line, buffer = buffer.split("\n", 1)
            line = line.strip()
            if not line:
                continue

            partes = line.split(",")
            cmd = partes[0]

            if cmd == "Fin":
                running = False
                comandos.put(("Fin",))
                return

            if cmd == "Bloque":
                x, y = int(partes[1]), int(partes[2])
                comandos.put(("Bloque", x, y))

            elif cmd == "CFP":
                task_id = partes[1]
                x, y, duracion = int(partes[2]), int(partes[3]), int(partes[4])
                threading.Thread(target=responder_cfp, args=(task_id, x, y, duracion), daemon=True).start()

            elif cmd == "AWARD":
                task_id = partes[1]
                bombero_id = int(partes[2])
                x, y, duracion = int(partes[3]), int(partes[4]), int(partes[5])
                threading.Thread(target=mover_bombero, args=(task_id, bombero_id, x, y, duracion), daemon=True).start()

            elif cmd == "FIRE_CLEARED":
                x, y = int(partes[1]), int(partes[2])
                marcar_fuego_apagado(x, y)


def solicitar_apagado_y_esperar(x, y):
    evento = fuegos_apagados_eventos.setdefault((x, y), threading.Event())
    enviar(f"FIRE,{x},{y}")

    while running and not evento.is_set():
        evento.wait(timeout=0.5)


def explorar_bloque(base_x, base_y):
    for i in range(base_x, min(base_x + block_size, tamanio_cuadricula)):
        for j in range(base_y, min(base_y + block_size, tamanio_cuadricula)):
            if not running:
                return

            with fuegos_lock:
                es_fuego = (i, j) in fuegos

            if es_fuego:
                print(f"Explorador informa incendio en {i},{j}")
                solicitar_apagado_y_esperar(i, j)
                continue

            enviar(f"MOVE,{i},{j}")

            with lock:
                if grid[i][j] == 0:
                    grid[i][j] = 3

            time.sleep(0.01)

            if (i, j) in tesoros:
                enviar(f"FOUND,{i},{j}")
                with lock:
                    grid[i][j] = 10


def explorar():
    while running:
        comando = comandos.get()
        if comando[0] == "Fin":
            break

        if comando[0] == "Bloque":
            _, base_x, base_y = comando
            explorar_bloque(base_x, base_y)
            enviar("Sobres")

recibir_objetos()

threading.Thread(target=lector_servidor, daemon=True).start()
threading.Thread(target=explorar, daemon=True).start()

while running:
    with lock:
        img.set_data(grid)

    fig.canvas.draw_idle()
    plt.pause(0.05)

with lock:
    img.set_data(grid)
fig.canvas.draw()
plt.pause(1)

print("Cerrando cliente")

try:
    sock.close()
except OSError:
    pass

plt.ioff()
plt.show()
