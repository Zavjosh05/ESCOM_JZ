import socket
import threading
#Parametros de capa 4 y 3
HOST = '10.100.79.152'
PORT = 5000  #interfaz que permite recibir conexiones

#Crear socket
#Capa 4: TCP o UPC
cliente = socket.socket(socket.AF_INET, socket.SOCK_STREAM)#Socket que recibe IPv4 y usa el protocolo TCP
cliente.connect((HOST, PORT))#Al ser cliente, se utilza .connect(), aqui se conecta al servidor estableciendo el HOST y PORT


def recibir():
    while True:
        try:
            #capa 6
            mensaje = cliente.recv(1024).decode()#Recibe el mensaje en bytes, el no. indica el tamaño, y decode lo convierte a string
            if not mensaje:
                break
            print(f"Servidor: {mensaje}")
        except:
            break


threading.Thread(target=recibir, daemon=True).start()#Crea un hilo para recibir mensajes. Daemon indica que el hilo principal se cerrará cuando el proceso inicial acabe

while True:
    mensaje = input()
    #Capa 6
    cliente.send(mensaje.encode())#Envia el mensaje, enconde lo convierte a bytes