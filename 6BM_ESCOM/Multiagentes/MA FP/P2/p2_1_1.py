import socket
import threading
import random
import time
import matplotlib.pyplot as plt
import numpy as np

server_running = True

#Definicion de parametros
tamCuadricula = 30

#Tamaño del área que el agente analizara
blockTam = 5

########### PARTE GRAFICA ###########
grid = np.zeros((tamCuadricula, tamCuadricula))
plt.ion()
fig, ax = plt.subplots()

img = ax.imshow(grid, cmap='viridis', vmin = 0, vmax = 10)
ax.set_title("Mapa de agentes")

ax.set_xticks(range(tamCuadricula))
ax.set_yticks(range(tamCuadricula))

#Definicion de objetivos


#Cantidad de objetivos que habrá en la cuadrícula
#def objetivosAleatorios():
numObjetivos = 20
objetivosPuestos  = set()

while len(objetivosPuestos) < numObjetivos:
    x = random.randint(0, tamCuadricula-1)
    y = random.randint(0, tamCuadricula-1)

    objetivosPuestos.add((x,y))
#  return objetivosPuestos

#Crea una lista de los bloques disponibles
bloques = []

def bloquesCuadricula():
  global bloques

  #Recorrer la cuadrícula en proporciones de los bloques

  for i in range(0, tamCuadricula, blockTam):
    for j in range(0, tamCuadricula, blockTam):
      bloques = bloques + [(i,j)]

bloquesCuadricula()
#############################################
#Inicializar los hilos y el gestor de memoria
lock = threading.Lock()

#Metrica para evaluar la concurrencia
metrica = {}

#Iniciar tiempo de ejecucion
tIni = time.time()

objetivos_encontrados = set()

agent_color = {}
color_index = 0

#############################################
#Actualización del mapa

def actualizacion_mapa():
  img.set_data(grid)
  fig.canvas.draw()
  fig.canvas.flush_events()

def envia_targets(estado):
  estado.send("Targets \n".encode())
  for t in objetivosPuestos:
    msg = str(t[0]) + "," + str(t[1]) + "\n"
    estado.send(msg.encode())
  estado.send("Fin \n".encode())


#############################################
def manejadorAgentes(estado, addr):
  global color_index
  global server_running #ayudará a gestionar el guardado de los objetivos encontrados

  print(f"El agente {addr} se ha conectado")

  metrica[addr]= {
      "celdas": 0,
      "inicio": time.time(),
      "bloquecitos": 0,
      "fin": 0
  }

  #Agent color
  agent_color[addr] = color_index
  color_index += 1

  #Enviar al agente la lista de objetivos
  envia_targets(estado)

  buffer = ""


  while server_running:
    with lock:
      if(bloques) == 0:
        estado.send("Fin \n".encode())
        break

      bloques = bloques.pop(0)
      estado.send("Bloque".encode())
      metrica[addr]["bloquecitos"] += 1
      #Decirle a algún agente que resuelva o analice ese bloque
      mensaje = str(bloques[0]) + "," + str(bloques[1]) + "\n"
      estado.send(mensaje.encode())

      while True:
        #Esperar la respuesta del agente
        respuesta = estado.recv(1024).decode()
        buffer += respuesta
        while "\n" in buffer:
          linea, buffer = buffer.split("\n", 1)
          #Si ya se terminó de recorrer todo el bloque
          if linea == "Sobres":
            break
          fila, columna, status = linea.split(",")
          fila = int(fila)
          columna = int(columna)
          if status == "Mov":
            grid[fila][columna] = agent_color[addr]
          if status == "Encontrado":
            with lock:
              if (fila,columna) not in objetivos_encontrados:
                objetivos_encontrados.add((fila,columna))
                grid[fila][columna] = 10
                print("Objetivo encontrado en: ", fila, columna)

              if len(objetivos_encontrados) == numObjetivos:
                server_running = False

              tFin = time.time()
              tTotalServidor = tFin - tIni
              print(f"Tiempo total desde que inicio el servidor para el agente con ID: {addr} fue de {tTotalServidor}")
              print(f"El agente con ID {addr} encontró un objetivo")
              metrica[addr]["celdas"] += 1
              metrica[addr]["fin"] = tFin

##Inicializacion del servidor
server = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
server.bind(("0.0.0.0", 5000))
server.listen()
print("Todo listo, escuchando...")

while server_running:
  estado, addr = server.accept()
  thread = threading.Thread(target=manejadorAgentes, args=(estado, addr))
  thread.start()
server.close()
print("Servidor finalizado")