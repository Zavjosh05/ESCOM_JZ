import socket
import threading
import time
import numpy as np
import matplotlib.pyplot as plt

## Parámetros
HOST = "10.100.82.237"
PORT = 5000

tamanio_cuadricula = 30
block_size = 5

##############################################
## Grid local
grid = np.zeros((tamanio_cuadricula, tamanio_cuadricula))

##############################################
## Visualización
plt.ion()
fig, ax = plt.subplots()
img = ax.imshow(grid, cmap="viridis", vmin=0, vmax=20)

ax.set_title("Cliente - Mapa")
ax.set_xticks(range(tamanio_cuadricula))
ax.set_yticks(range(tamanio_cuadricula))

##############################################
## Sets
fuegos = set()
tesoros = set()

##############################################
sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
sock.connect((HOST, PORT))

lock = threading.Lock()

def hayTesoro(x, y):
    for i in [-1, 0, 1]:
        for j in [-1, 0, 1]:
            nuevoX, nuevoY = x + i, y + j

            if 0 <= nuevoX < tamanio_cuadricula and 0 <= nuevoY < tamanio_cuadricula:
                if (nuevoX, nuevoY) in tesoros:
                    return True
    return False

##############################################
def recibir_objetos():
    buffer = ""

    global fuegos, tesoros

    while True:
        data = sock.recv(1024).decode()
        if not data:
            break

        buffer += data

        if len(buffer) == 0:
            return

        while "\n" in buffer:
            line, buffer = buffer.split("\n", 1)

            if line == "Fuegos":
                while True:
                    data = sock.recv(1024).decode()
                    buffer += data

                    while "\n" in buffer:
                        l, buffer = buffer.split("\n", 1)

                        if l == "FinFuegos":
                            break

                        x, y = map(int, l.split(","))
                        fuegos.add((x, y))
                        grid[x][y] = 1

                    if l == "FinFuegos":
                        break

            elif line == "Tesoros":
                while True:
                    data = sock.recv(1024).decode()
                    buffer += data

                    while "\n" in buffer:
                        l, buffer = buffer.split("\n", 1)

                        if l == "FinTesoros":
                            break

                        x, y = map(int, l.split(","))
                        tesoros.add((x, y))
                        grid[x][y] = 2

                    if l == "FinTesoros":
                        return  # ya terminamos inicialización

running = True

##############################################
def explorar():
    buffer = ""

    global running

    while True:
        data = sock.recv(1024).decode()
        if not data:
            break

        buffer += data

        while "\n" in buffer:
            line, buffer = buffer.split("\n", 1)

            if line == "Fin":
                print("Adios")
                running = False
                return

            elif line == "Bloque":
                # siguiente línea = coordenadas
                while "\n" not in buffer:
                    buffer += sock.recv(1024).decode()

                coords, buffer = buffer.split("\n", 1)
                base_x, base_y = map(int, coords.split(","))

                # recorrer bloque
                for i in range(base_x, min(base_x + block_size, tamanio_cuadricula)):
                    for j in range(base_y, min(base_y + block_size, tamanio_cuadricula)):

                        with lock:
                            valor = grid[i][j]

                        if valor == 1:
                            if hayTesoro(i, j):
                                print("TIO LLAMEN A LOS BOMBEROS")
                                sock.send(f"{i},{j},FIREFIGHTER\n".encode())

                                data = sock.recv(1024).decode()
                                buffer += data

                                while "\n" in buffer:
                                    line, buffer = buffer.split("\n", 1)

                                    if line == "YAMUEVETE":
                                        print("YA ME TENGO QUE MOVER")
                                        with lock:
                                            grid[i][j] = 0
                                        break

                                    print("ME TRABE W")
                                    time.sleep(1)
                            else:
                                time.sleep(2)
                                with lock:
                                    grid[i][j] = 0
                                sock.send(f"{i},{j},EXTINGUISH\n".encode())
                            continue

                        # mover
                        sock.send(f"{i},{j},MOVE\n".encode())

                        with lock:
                            if grid[i][j] == 0:
                                grid[i][j] = 3  # agente local

                        time.sleep(0.01)

                        # detectar tesoro
                        if (i, j) in tesoros:
                            sock.send(f"{i},{j},FOUND\n".encode())
                            grid[i][j] = 10  # tesoro encontrado

                sock.send("Sobres\n".encode())

##############################################
## Inicialización
recibir_objetos()

##############################################
## Hilo exploración
threading.Thread(target=explorar, daemon=True).start()

##############################################
## Loop gráfico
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

plt.ioff()
plt.show()