import socket
import threading

HOST = '0.0.0.0'
PORT = 5000

server = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
server.bind((HOST, PORT))
server.listen()

print(f"Servidor escuchando en puerto: {PORT}...")
conn, addr = server.accept()
print(f"Conectado con {addr}")

def recibir():
    while True:
        try:
            mensaje = conn.recv(1024).decode()
            if not mensaje:
                break
            print(f"Cliente: {mensaje}")
        except:
            break

threading.Thread(target=recibir, daemon=True).start()

while True:
    mensaje = input()
    conn.send(mensaje.encode())