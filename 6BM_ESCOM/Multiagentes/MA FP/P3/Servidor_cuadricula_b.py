import socket
import threading
import random
import time
import numpy as np
import matplotlib.pyplot as plt

## Parámetros
tamanio_cuadricula = 30
block_size = 5
num_agentes = 0

##############################################
## Parte gráfica (SOLO MAIN THREAD)
grid = np.zeros((tamanio_cuadricula, tamanio_cuadricula))

plt.ion()
fig, ax = plt.subplots()
img = ax.imshow(grid, cmap="viridis", vmin=0, vmax=30)

ax.set_title("Mapa de agentes")
ax.set_xticks(range(tamanio_cuadricula))
ax.set_yticks(range(tamanio_cuadricula))

##############################################
## Fuegos y Tesoros
num_fuegos = 20
num_tesoros = 20

fuegos = set()
tesoros = set()

# Generar fuegos
while len(fuegos) < num_fuegos:
    x = random.randint(0, tamanio_cuadricula - 1)
    y = random.randint(0, tamanio_cuadricula - 1)
    fuegos.add((x, y))

# Generar tesoros (evitar colisión con fuego)
while len(tesoros) < num_tesoros:
    x = random.randint(0, tamanio_cuadricula - 1)
    y = random.randint(0, tamanio_cuadricula - 1)
    if (x, y) not in fuegos:
        tesoros.add((x, y))

# Pintar en el grid
for (x, y) in fuegos:
    grid[x][y] = 1

for (x, y) in tesoros:
    grid[x][y] = 2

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
color_index = 3  # 0,1,2 ya ocupados
server_running = True

handler_threads = []  #Manejador de todos los hilos activos

vive_plot = True
##############################################
def envia_objetos(sock):
    # Fuegos
    sock.send("Fuegos\n".encode())
    for f in fuegos:
        sock.send(f"{f[0]},{f[1]}\n".encode())
    sock.send("FinFuegos\n".encode())

    # Tesoros
    sock.send("Tesoros\n".encode())
    for t in tesoros:
        sock.send(f"{t[0]},{t[1]}\n".encode())
    sock.send("FinTesoros\n".encode())

##############################################
def manejador_agentes(sock, addr):
    global color_index, server_running

    global vive_plot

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

    envia_objetos(sock)

    buffer = ""

    while server_running or vive_plot:
        with lock:
            if not bloques:
                sock.send("Fin\n".encode())
                vive_plot = False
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
                        # No sobrescribir fuego o tesoro
                        if grid[fila][columna] == 0:
                            grid[fila][columna] = agent_color[addr]

                elif status == "FOUND":
                    with lock:
                        if (fila, columna) in tesoros and (fila, columna) not in objetivos_encontrados:
                            objetivos_encontrados.add((fila, columna))
                            grid[fila][columna] = 10
                            print("Tesoro encontrado:", fila, columna)
                            # print("Total:", len(objetivos_encontrados))

                            if len(objetivos_encontrados) == num_tesoros:
                                print("Todos los tesoros encontrados")
                                server_running = False

                elif status == "FIREFIGHTER":
                    print("Bombero requerido")
                    aux = threading.Thread(target=mover_fire_force, args = (fila, columna, sock), daemon=True)
                    aux.start()
                    aux.join()

                    # handler_threads.append(aux)
                    print(f"Bombero requerido en: {fila},{columna}")

                elif status == "EXTINGUISH":
                    with lock:
                        if grid[fila][columna] == 1:
                            grid[fila][columna] = 0
                            print(f"Fuego apagado en: {fila},{columna}")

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
## Funcionamiento de los bomberos

ocupados = np.zeros((1,num_agentes), dtype=bool)
incendios_pendientes = set()

def escoger_movimiento(posicion_actual, fila, columna):
    mejor_movimiento = np.copy(posicion_actual)

    mejor_distancia = abs(fila - posicion_actual[0]) + abs(columna - posicion_actual[1])

    for i in [-1,0,1]:
        for j in [-1,0,1]:
            if i == 0 and j == 0: continue

            distancia_actual = abs(fila - (posicion_actual[0] + i)) + abs(columna - (posicion_actual[1] + j))

            if distancia_actual <= mejor_distancia:

                mejor_distancia = distancia_actual
                mejor_movimiento = [posicion_actual[0] + i, posicion_actual[1] + j]

    return mejor_movimiento

def mover_fire_force(fila, columna, sock):

    global incendios_pendientes
    global ocupados
    global grid

    ## Comprobar que no haya pendientes
    if len(incendios_pendientes) == 0:

        ## Comprobar que haya bomberos disponibles
        if len(np.where(ocupados == False)[0]) == 0:
            print("Agregando a pendientes")
            incendios_pendientes.add((fila, columna))
        else:

            print(f"Hay bomberos disponibles:{len(np.where(ocupados == False)[0])}")

            ## Guardamos el estado actual de la celda
            estado_anterior = grid[fila][columna]

            ## Movemos el bombero
            posicion_bombero = np.array([0,0])

            ## Asignamos el primer bombero disponible
            bombero = np.where(ocupados == False)[1][0]

            print(f"Bombero {bombero + 1} en camino a: {fila},{columna}")

            ## Le damos el color al bombero
            grid[posicion_bombero[0]][posicion_bombero[1]] = 20 + bombero

            ## El bombero le damos chamba
            ocupados[0,bombero] = True

            print(f"Ahora hay {len(np.where(ocupados == False)[0])} bomberos disponibles")

            ## Movemos el bombero hasta la posición del fuego
            while not np.array_equal(posicion_bombero, [fila, columna]):

                ## Dejamos la celda donde estaba libre o en su estado anterior
                grid[posicion_bombero[0]][posicion_bombero[1]] = estado_anterior

                ## Escogemos el mejor movimiento
                posicion_bombero = np.copy(escoger_movimiento(posicion_bombero, fila, columna))

                ## Guardamos el estado de la nueva celda
                estado_anterior = grid[posicion_bombero[0]][posicion_bombero[1]]

                ## Movemos el bombero
                grid[posicion_bombero[0]][posicion_bombero[1]] = 20 + bombero

                time.sleep(0.2)

            ## Ya llego al fuego
            time.sleep(2)

            ## Lo apagamos y nos regresamos a casa
            regresar_a_casa(bombero, fila, columna, sock)
    else:
        print("Agregando a pendientes")
        incendios_pendientes.add((fila, columna))

def regresar_a_casa(bombero, fila, columna, sock):

    global incendios_pendientes
    global ocupados
    global grid

    ## Como ya no hay fuego, nos movemos y dejamos en 0.
    estado_anterior = 0
    posicion_actual = np.array([fila, columna])

    while not np.array_equal(posicion_actual, [0,0]):
        grid[posicion_actual[0]][posicion_actual[1]] = estado_anterior

        posicion_actual = np.copy(escoger_movimiento(posicion_actual, 0, 0))

        estado_anterior = grid[posicion_actual[0]][posicion_actual[1]]

        grid[posicion_actual[0]][posicion_actual[1]] = 20 + bombero

        time.sleep(0.2)

    grid[posicion_actual[0]][posicion_actual[1]] = estado_anterior

    ocupados[0,bombero] = False

    print(f"Bombero {bombero + 1} liberado")

    sock.send("YAMUEVETE\n".encode())

    print("Hola adios")

    if len(incendios_pendientes) > 0:
        print("BRO?")
        siguiente = incendios_pendientes.pop()
        mover_fire_force(siguiente[0], siguiente[1], sock)

##############################################
def aceptar_conexiones():
    while server_running:

        if len(agentes) < num_agentes:
            estado, addr = server.accept()
            agentes.append((estado, addr))

        else:
            for agente in agentes:
                estado, addr = agente
                thread = threading.Thread(target=manejador_agentes, args=(estado, addr), daemon=True)
                handler_threads.append(thread)  #Manejar cada hilo en la lista
                thread.start()

            break

threading.Thread(target=aceptar_conexiones, daemon=True).start()

##############################################
## LOOP GRÁFICO

## Checamos si el servidor sigue corriendo o si hay bomberos trabajando
while server_running or any(aux.is_alive() for aux in handler_threads) or vive_plot:
    with lock:
        img.set_data(grid)

    fig.canvas.draw_idle()
    plt.pause(0.05)

    ## Limpiamos y dejamos bomberos que sigan trabajando
    handler_threads = [aux for aux in handler_threads if aux.is_alive()]

## Última actualización para mostrar el estado final
with lock:
    img.set_data(grid)
fig.canvas.draw()
plt.pause(1)

#Espera a que todos los hilos terminen antes de cerrar el server
for thread in handler_threads:
    thread.join(timeout=10)

time.sleep(0.5)  # Small grace period for any final updates

with lock:
    img.set_data(grid)
fig.canvas.draw()

##############################################
server.close()
print("Servidor finalizado")

plt.ioff()
plt.show()