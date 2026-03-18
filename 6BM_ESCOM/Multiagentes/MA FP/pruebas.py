#Cliente

import socket
import threading
import time
import psutil

def rendimiento():
    print("Uso de memoria")
    mem = psutil.virtual_memory()
    print(f"Memoria usada: {round(mem.used / (1024**2), 2)} MB")
    print(f"Porcentaje en uso: {mem.percent}%")
    print()

async def imprimir_numeros_asyn(writer):
    rendimiento()

    for i in range(3):
        mensaje = f"Mensaje {i}"
        writer.write((mensaje + '\n').encode())
        await writer.drain()
        await asyncio.sleep(1)

    rendimiento()

    for i in range(6):
        mensaje = f"Mensaje {i}"
        writer.write((mensaje + '\n').encode())
        await writer.drain()
        await asyncio.sleep(.5)

    rendimiento()

    for i in range(30):
        mensaje = f"Mensaje {i}"
        writer.write((mensaje + '\n').encode())
        await writer.drain()
        await asyncio.sleep(.1)

    rendimiento()

    for i in range(300):
        mensaje = f"Mensaje {i}"
        writer.write((mensaje + '\n').encode())
        await writer.drain()
        await asyncio.sleep(.01)

    rendimiento()

    for i in range(3000):
        mensaje = f"Mensaje {i}"
        writer.write((mensaje + '\n').encode())
        await writer.drain()
        await asyncio.sleep(.001)

    rendimiento()

    for i in range(300000):
        mensaje = f"Mensaje {i}"
        writer.write((mensaje + '\n').encode())
        await writer.drain()
        await asyncio.sleep(.00001)

    rendimiento()
#%%
#CLIENTE
import asyncio

HOST = '26.126.144.41'
PORT = 5000

async def enviar_mensajes(writer):

    while True:
        mensaje = await asyncio.to_thread(input, "Tu: ")
        if mensaje == "break":
            break
        writer.write((mensaje + "\n").encode())
        await writer.drain()

    asyncio.create_task(imprimir_numeros_asyn(writer))

async def recibir_mensajes(reader):
    while True:
        data = await reader.readline()
        if not data:
            print("Servidor desconectado")
            break
        print(data.decode().strip())

async def main():
    reader, writer = await asyncio.open_connection(HOST, PORT)

    print("Conectado al servidor")

    await asyncio.gather(
        enviar_mensajes(writer),
        recibir_mensajes(reader)
    )

asyncio.run(main())