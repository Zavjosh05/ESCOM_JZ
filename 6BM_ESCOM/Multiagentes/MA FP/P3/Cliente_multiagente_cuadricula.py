import socket
import numpy as np
import matplotlib.pyplot as plt
import time

BLOCK_SIZE = 5

client = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
client.connect(("127.0.0.1", 5000))

########################################
## Recibir targets
targets = set()
buffer = ""

while True:
    data = client.recv(1024).decode()
    buffer += data

    while "\n" in buffer:
        line, buffer = buffer.split("\n", 1)

        if line == "Targets":
            continue

        if line == "Fin":
            break

        r, c = line.split(",")
        targets.add((int(r), int(c)))

    if line == "Fin":
        break

print("Targets:", targets)

########################################
## Exploración
buffer = ""

while True:
    data = client.recv(1024).decode()

    if not data:
        break

    buffer += data

    while "\n" in buffer:
        line, buffer = buffer.split("\n", 1)

        if line == "Fin":
            client.close()
            exit()

        if line == "Bloque":

            # Esperar coordenadas
            while "\n" not in buffer:
                buffer += client.recv(1024).decode()

            coords, buffer = buffer.split("\n", 1)
            r0, c0 = coords.split(",")
            r0 = int(r0)
            c0 = int(c0)

            local_grid = np.zeros((BLOCK_SIZE, BLOCK_SIZE))

            plt.figure()
            img = plt.imshow(local_grid, cmap="plasma", vmin=0, vmax=1)
            plt.ion()

            for i in range(BLOCK_SIZE):
                for j in range(BLOCK_SIZE):

                    fila = r0 + i
                    columna = c0 + j

                    local_grid[i][j] = 1
                    img.set_data(local_grid)
                    plt.draw()
                    plt.pause(0.05)

                    if (fila, columna) in targets:
                        print("Enviando target encontrado")
                        msg = f"{fila},{columna},FOUND\n"
                    else:
                        msg = f"{fila},{columna},MOVE\n"

                    client.send(msg.encode())
                    time.sleep(0.02)

            plt.close()

            client.send("Sobres\n".encode())