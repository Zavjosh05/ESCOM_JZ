## Programa del agente

import socket
import time
import numpy as np
import matplotlib.pyplot as plt

block_size = 5
###
HOST = "0.0.0.0"
PUERTO = 5000
cliente = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
cliente.connect((HOST,PUERTO))

#Recepcion de los objetivos

targets = set()
buffer = ""

while True:
    data = cliente.recv(1024).decode()
    buffer += data
    while "\n" in buffer:
        line, buffer = buffer.split("\n", 1)
        if line == "Targets":
            continue
        if line == "Fin":
            break
        x,y = line.split(",")
        targets.add((int(x),int(y)))
    if line == "Fin":
        break
    print("Targets recibidos: ", targets)

    ## Recorrer cada bloque

    while True:
        mensaje = cliente.recv(1024).decode().strip()
        if mensaje == "Fin":
            break
        if mensaje == "Bloque":
            coordenadas = cliente.recv(1024).decode().strip()
            x0,y0 = coordenadas.split(",")
            x0 = int(x0)
            y0 = int(y0)

            local_grid = np.zeros((block_size,block_size))
            plt.figure(figsize=(10,10))
            img = plt.imshow(local_grid,cmap="viridis",vmin=0,vmax=1)
            plt.ion()

            ## Recorrer celda a celda