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




## Cantidad de objetivos que hab´ra en la cuadricula
##def objetivos_aleatorios():
num_objetivos = 20
objetivos_puestos = set()
while len(objetivos_puestos) < num_objetivos:
    ## Valores aleatorios de fila y columna
    x = random.randint(1, tamanio_cuadricula-1)
    y = random.randint(1, tamanio_cuadricula-1)
    objetivos_puestos.add((x,y))
  ##  return objetivos_puestos

## Crear una lista de los bloques disponibles
bloques = []
def bloques_cuadricula():
    global bloques
    ## Recorrer la cuadricula en proporciones de los bloques
    for i in range(0,tamanio_cuadricula,block_size):
        for j in range(0,tamanio_cuadricula,block_size):
            bloques = bloques + [(i,j)]
    return bloques

bloques_cuadricula()

## Inicializar los hilos y el gestor de memoria
lock = threading.Lock()

## Metrica para evaluar la concurrencia (cuando quiero tener mas de un proceso andando al mismo tiempo)
metrica = {}

## Iniciar tiempo de ejecución
t_ini = time.time()

objetivos_encontrados = set()

agent_color = {}
color_index = 0


#################################3
##ActualizaciOn del mapa

def actualizacion_mapa():
    img.set_data(grid)
    fig.canvas.draw()
    fig.canvas.flush_events()

def envia_targets(estado):
    estado.send("Targets\n".encode())
    for t in objetivos_puestos:
        msg = str(t[0]) + "," + str(t[1]) + "\n"
        estado.send(msg.encode())
    estado.send("Fin\n".encode())

################################
def manejador_agentes(estado, addr):
    global color_index
    ## Server running ayudarA agestionar el guardado de los objetios encontrados por los agentes
    ## (FuncionarA como un semAforo
    global server_running

    print(f"El agente {addr} se ha conectado")
    metrica[addr] = \
        {
            "celdas": 0,
            "inicio": time.time(),
            "fin": 0,
            "bloquesitos": 0
        }

    ## Agent color
    agent_color[addr] = color_index
    color_index += 1
    ## Enviar al agente la lista de objetivos
    envia_targets(estado)

    buffer = ""

    while server_running:
        with lock:
            ## Ya no hay bloques que me asignen
            if len(bloques) == 0:
                estado.send("Fin\n".encode())
                break
            bloques = bloques.pop(0)
            estado.send("Bloque".encode())
            metrica[addr]["bloquesitos"] += 1
            ## Decirle a algún agente que resuelva o analice ese bloque
            mensaje = str(bloques[0]) + "," + str(bloques[1]) + "\n"
            estado.send(mensaje.encode())

            while True:

            ## Esperamos la respuesta del agente
             respuesta = estado.recv(1024).decode()
             buffer += respuesta
             while "\n" in buffer:
                 line,buffer = buffer.split("\n",1)
                 ## Si y terminE de recorrer todo el bloque
                 if line == "Sobres":
                     break
                 fila,columna, status = line.split(",")
                 fila = int(fila)
                 columna = int(columna)
                 ## Agente se mueve en una ceda y no encontro nada
                 if status == "Mov":
                     grid[fila][columna] = agent_color[addr]
                     if status == "Encontrado":
                         with lock:
                             if (fila,columna) not in objetivos_encontrados:
                                 objetivos_encontrados.add((fila,columna))
                                 grid[fila][columna] = 10
                                 print("Objetivo encontrado en: ",fila,columna)
                             if len(objetivos_encontrados) == num_objetivos:
                                 print("Se han encontrado todos los objetivos")
                                 server_running = False

                                 t_fin = time.time()
                                 t_total = t_fin - t_ini
                                 print(f"El tiempo total desde que inicio el servidor para el agente con ID: {addr}")
                                 print(f"El agente con ID {addr} encontro un objetivo")
                                 metrica[addr]["celdas"] += 1
                                 metrica[addr]["fin"] = t_fin
                            # else:
                            #     print("Por el momento todos los agentes estan ocupados XD")
                            # estado.close()

## Inicializacion del servidor
server = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
###
HOST = "0.0.0.0"
PUERTO = 5000
server.bind((HOST, PUERTO))
###server.bind(("localhost", PUERTO))
server.listen()
print("Todo listo, escuchando....")

while server_running:
    estado,addr = server.accept()
    thread = threading.Thread(target=manejador_agentes, args=(estado,addr))
    thread.start()

server.close()
print("Servidor finalizado")



