import asyncio

HOST = '0.0.0.0'
PORT = 5000

async def enviarMensaje(writer):
  while True:
    mensaje = await asyncio.to_thread(input, "Server: ")

    writer.write((mensaje + "\n").encode())

    await writer.drain()

async def recibir(reader, writer, addr):
    while True:

        data = await reader.readline()

        if not data:
            break
        mensaje = data.decode().strip()
        print(f"Cliente {addr}: {mensaje}")
        writer.write(f"Echo: {mensaje}\n".encode())
        await writer.drain()

async def manejar_cliente(reader, writer):

    addr = writer.get_extra_info('peername')

    print(f"Conexión desde {addr}")

    tasks = [
        asyncio.create_task(recibir(reader, writer, addr)),
        asyncio.create_task(enviarMensaje(writer))
    ]

    await asyncio.gather(
        *tasks, return_exceptions=True
    )

    writer.close()
    await writer.wait_closed()
    print(f"Conexión cerrada {addr}")

async def main():

    server = await asyncio.start_server(manejar_cliente, HOST, PORT)

    print(f"Servidor escuchando en puerto {PORT}")

    async with server:
        await server.serve_forever()

asyncio.run(main())