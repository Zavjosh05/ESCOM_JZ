"""Recibe y decodifica el video del robot en un proceso aparte (multiprocessing)."""
import io
import queue
import time


def proceso_video(url, cola, parar, activo=None):
    """url: ws://IP:82/ws; deja en la cola solo el cuadro mas nuevo.

    activo (mp.Event): con la camara oculta NO se cierra la conexion (al irse
    el ultimo cliente el ESP32 manda S y detiene el robot); se le pide
    "pausa=1" para que deje de mandar cuadros, y "pausa=0" al volver.
    """
    import numpy as np
    from PIL import Image
    import websocket  # websocket-client

    while not parar.is_set():
        ws = None
        try:
            ws = websocket.create_connection(url, timeout=5)
            # recv con limite corto: asi revisa 'parar', la pausa y el ping aunque no lleguen cuadros
            ws.settimeout(0.5)
            ws.send("framesize=5")  # QVGA
            t_ping = time.time()
            pausa_enviada = None
            while not parar.is_set():
                quiere = activo is None or activo.is_set()
                if quiere != pausa_enviada:
                    ws.send("pausa=0" if quiere else "pausa=1")
                    pausa_enviada = quiere
                try:
                    op, data = ws.recv_data()
                except websocket.WebSocketTimeoutException:
                    op, data = None, None
                if op == 2 and quiere:   # oculta: los cuadros que lleguen se tiran sin decodificar
                    try:
                        img = np.asarray(Image.open(io.BytesIO(data)).convert("RGB"))
                    except Exception:
                        img = None
                    if img is not None:
                        try:
                            cola.put_nowait(img)
                        except queue.Full:
                            try:
                                cola.get_nowait()
                            except queue.Empty:
                                pass
                            try:
                                cola.put_nowait(img)
                            except queue.Full:
                                pass
                elif op == 8:
                    break   # el ESP32 cerro la conexion
                if time.time() - t_ping > 1.0:
                    ws.send("ping")
                    t_ping = time.time()
        except Exception:
            parar.wait(1.0)
        finally:
            # Cerrar siempre: si no, el socket queda abierto en el ESP32 (solo tiene 4)
            if ws is not None:
                try:
                    ws.close(timeout=0.5)
                except Exception:
                    pass
