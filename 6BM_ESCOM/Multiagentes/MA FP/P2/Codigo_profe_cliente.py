import socket
import numpy as np
import matplotlib.pyplot as plt
import time

BLOCK_SIZE = 5

client = socket.socket(socket.AF_INET,socket.SOCK_STREAM)

client.connect(("localhost",5000))


########################################
## Recibir targets

targets = set()

buffer = ""

while True:

    data = client.recv(1024).decode()

    buffer += data


    while "\n" in buffer:

        line,buffer = buffer.split("\n",1)

        if line == "Targets":

            continue

        if line == "Fin":

            break

        r,c = line.split(",")

        targets.add((int(r),int(c)))


    if line == "Fin":

        break


print("Targets recibidos:",targets)


########################################
## Exploración

while True:

    msg = client.recv(1024).decode().strip()

    if msg == "Fin":

        break


    if msg == "Bloque":

        coords = client.recv(1024).decode().strip()

        r0,c0 = coords.split(",")

        r0 = int(r0)
        c0 = int(c0)


        local_grid = np.zeros((BLOCK_SIZE,BLOCK_SIZE))

        plt.figure()

        img = plt.imshow(local_grid,cmap="plasma",vmin=0,vmax=1)

        plt.ion()


        for i in range(BLOCK_SIZE):

            for j in range(BLOCK_SIZE):

                fila = r0 + i
                columna = c0 + j


                local_grid[i][j] = 1

                img.set_data(local_grid)

                plt.draw()

                plt.pause(0.05)


                if (fila,columna) in targets:

                    mensaje = str(fila)+","+str(columna)+",FOUND\n"

                else:

                    mensaje = str(fila)+","+str(columna)+",MOVE\n"


                client.send(mensaje.encode())

                time.sleep(0.02)


        client.send("Sobres\n".encode())


client.close()