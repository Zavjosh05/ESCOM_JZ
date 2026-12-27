import socket
import threading
import random
import time
import numpy as np
import matplotlib.pyplot as plt

## Parámetros
tamanio_cuadricula = 10
block_size = 5
num_agentes = 0

##############################################
## Parte gráfica (SOLO MAIN THREAD)
grid = np.zeros((tamanio_cuadricula, tamanio_cuadricula))

plt.ion()
fig, ax = plt.subplots()
img = ax.imshow(grid, cmap="viridis", vmin=0, vmax=10)

ax.set_title("Mapa de agentes")
ax.set_xticks(range(tamanio_cuadricula))
ax.set_yticks(range(tamanio_cuadricula))

##############################################
## Targets
num_objetivos = 20
objetivos_puestos = set()

while len(objetivos_puestos) < num_objetivos:
    x = random.randint(0, tamanio_cuadricula - 1)
    y = random.randint(0, tamanio_cuadricula - 1)
    objetivos_puestos.add((x, y))

##############################################
## Bloques
bloques = []

def bloques_cuadricula():
    global bloques
    bloques = []
    for i in range(0, tamanio_cuadricula, block_size):
        for j in range(0, tamanio_cuadricula, block_size):
            bloques.append((i, j))

bloques_cuadricula()

##############################################
lock = threading.Lock()
metrica = {}
objetivos_encontrados = set()
agent_color = {}
color_index = 1
server_running = True

##############################################
def envia_targets(sock):
    sock.send("Targets\n".encode())

    for t in objetivos_puestos:
        sock.send(f"{t[0]},{t[1]}\n".encode())
    sock.send("Fin\n".encode())

##############################################
def manejador_agentes(sock, addr):
    global color_index, server_running

    print(f"Agente conectado: {addr}")

    sock.settimeout(10)

    metrica[addr] = {
        "celdas": 0,
        "inicio": time.time(),
        "fin": 0,
        "bloquesitos": 0
    }

    agent_color[addr] = color_index
    color_index += 1

    envia_targets(sock)

    buffer = ""

    while server_running:

        with lock:
            if not bloques:
                sock.send("Fin\n".encode())
                break

            bloque_actual = bloques.pop(0)
            metrica[addr]["bloquesitos"] += 1

        sock.send("Bloque\n".encode())
        sock.send(f"{bloque_actual[0]},{bloque_actual[1]}\n".encode())

        while True:
            try:
                data = sock.recv(1024).decode()
            except socket.timeout:
                print("Timeout:", addr)
                return

            if not data:
                return

            buffer += data

            while "\n" in buffer:
                line, buffer = buffer.split("\n", 1)

                if line == "Sobres":
                    break

                fila, columna, status = line.split(",")
                fila = int(fila)
                columna = int(columna)

                if status == "MOVE":
                    with lock:
                        grid[fila][columna] = agent_color[addr]

                elif status == "FOUND":
                    print(f"Se recibió el Found de {addr}")
                    with lock:
                        if (fila, columna) not in objetivos_encontrados:
                            objetivos_encontrados.add((fila, columna))
                            grid[fila][columna] = 10
                            print("Objetivo encontrado:", fila, columna)
                            print(len(objetivos_encontrados))

                            if len(objetivos_encontrados) == num_objetivos:
                                print("Todos los objetivos encontrados")
                                server_running = False

                metrica[addr]["celdas"] += 1

            if line == "Sobres":
                break

    metrica[addr]["fin"] = time.time()
    sock.close()

##############################################
## Servidor socket
server = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
server.bind(("0.0.0.0", 5000))
server.listen()

print("Servidor listo...")

agentes = []

num_agentes = int(input("Introduzca el número de agentes: "))

threads = []

##############################################
## Hilo para aceptar conexiones
def aceptar_conexiones():
    while server_running:

        if len(agentes) < num_agentes:

            estado, addr = server.accept()
            agentes.append((estado, addr))

        else:
            for agente in agentes:
                estado, addr = agente
                thread = threading.Thread(target=manejador_agentes, args=(estado, addr), daemon=True)
                threads.append(thread)

            for thread in threads:
                thread.start()

            for thread in threads:
                thread.join()

            break

threading.Thread(target=aceptar_conexiones, daemon=True).start()

##############################################
## LOOP GRÁFICO (MAIN THREAD)
while server_running:
    with lock:
        img.set_data(grid)

    fig.canvas.draw_idle()
    plt.pause(0.05)

##############################################
server.close()
print("Servidor finalizado")


