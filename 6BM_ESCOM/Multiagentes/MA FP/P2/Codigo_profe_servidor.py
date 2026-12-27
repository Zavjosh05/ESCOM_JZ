import socket
import threading
import random
import time
import numpy as np
import matplotlib.pyplot as plt

## Definición de parámetros
tamanio_cuadricula = 30

## Tamaño del área que el agente analizará
block_size = 5


##############################################
## Parte gráfica
grid = np.zeros((tamanio_cuadricula,tamanio_cuadricula))

plt.ion()

fig,ax = plt.subplots()

img = ax.imshow(grid, cmap="viridis", vmin=0, vmax=10)

ax.set_title("Mapa de agentes")

ax.set_xticks(range(tamanio_cuadricula))
ax.set_yticks(range(tamanio_cuadricula))


##############################################
## Cantidad de objetivos que habrá en la cuadricula

num_objetivos = 20

objetivos_puestos = set()

while len(objetivos_puestos) < num_objetivos:

    ## Valores aleatorios de fila y columna
    x = random.randint(1, tamanio_cuadricula-1)
    y = random.randint(1, tamanio_cuadricula-1)

    objetivos_puestos.add((x,y))


##############################################
## Crear una lista de los bloques disponibles

bloques = []

def bloques_cuadricula():

    global bloques

    for i in range(0,tamanio_cuadricula,block_size):

        for j in range(0,tamanio_cuadricula,block_size):

            bloques = bloques + [(i,j)]

    return bloques


## Generar bloques iniciales
bloques_cuadricula()


##############################################
## Inicializar hilos y gestor de memoria

lock = threading.Lock()

## Métrica de concurrencia
metrica = {}

## Tiempo inicial del servidor
t_ini = time.time()

## Targets encontrados
objetivos_encontrados = set()

## Colores de agentes
agent_color = {}

color_index = 1

## Control de ejecución del servidor
server_running = True


##############################################
## Actualización del mapa

def actualizacion_mapa():

    img.set_data(grid)

    fig.canvas.draw()

    fig.canvas.flush_events()


##############################################
## Enviar lista de targets al agente

def envia_targets(estado):

    estado.send("Targets\n".encode())

    for t in objetivos_puestos:

        msg = str(t[0]) + "," + str(t[1]) + "\n"

        estado.send(msg.encode())

    estado.send("Fin\n".encode())


##############################################
## Función que maneja cada agente conectado

def manejador_agentes(estado, addr):

    global color_index
    global server_running

    print(f"El agente {addr} se ha conectado")

    ## Inicializar métrica del agente
    metrica[addr] = {

        "celdas": 0,
        "inicio": time.time(),
        "fin": 0,
        "bloquesitos": 0

    }

    ## Asignar color al agente
    agent_color[addr] = color_index

    color_index += 1


    ## Enviar lista de objetivos al agente
    envia_targets(estado)


    ## Buffer para reconstrucción de mensajes TCP
    buffer = ""


    while server_running:

        with lock:

            if len(bloques) == 0:

                estado.send("Fin\n".encode())

                break


            ## Tomar bloque disponible
            bloque_actual = bloques.pop(0)

            metrica[addr]["bloquesitos"] += 1


        ## Avisar al agente que viene bloque
        estado.send("Bloque\n".encode())

        ## Enviar coordenadas del bloque
        mensaje = str(bloque_actual[0]) + "," + str(bloque_actual[1]) + "\n"

        estado.send(mensaje.encode())


        while True:

            ## Esperar respuesta del agente
            respuesta = estado.recv(1024).decode()

            buffer += respuesta


            while "\n" in buffer:

                line,buffer = buffer.split("\n",1)


                ## El agente terminó el bloque
                if line == "Sobres":

                    break


                fila,columna,status = line.split(",")

                fila = int(fila)
                columna = int(columna)


                if status == "MOVE":

                    grid[fila][columna] = agent_color[addr]


                if status == "FOUND":

                    with lock:

                        if (fila,columna) not in objetivos_encontrados:

                            objetivos_encontrados.add((fila,columna))

                            grid[fila][columna] = 10

                            print("Objetivo encontrado en:",fila,columna)


                            ## Verificar si todos los targets fueron encontrados
                            if len(objetivos_encontrados) == num_objetivos:

                                print("Todos los objetivos fueron encontrados")

                                server_running = False


                metrica[addr]["celdas"] += 1

                actualizacion_mapa()


            if line == "Sobres":

                break


    ## Registrar tiempo final del agente
    metrica[addr]["fin"] = time.time()

    estado.close()



##############################################
## Inicialización del servidor

server = socket.socket(socket.AF_INET, socket.SOCK_STREAM)

HOST = "0.0.0.0"

PUERTO = 5000

server.bind((HOST, PUERTO))

server.listen()

print("Todo listo, escuchando....")


while server_running:

    estado,addr = server.accept()

    thread = threading.Thread(target=manejador_agentes, args=(estado,addr))

    thread.start()


server.close()

print("Servidor finalizado")