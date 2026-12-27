#!/usr/bin/env python3
# ============================================================
#  PRÁCTICAS XBEE CON RASPBERRY PI — Python 3
#  Compatible: XBee Serie 1 (802.15.4) y Serie 2 (ZigBee/S2C)
#  Librería: digi-xbee (Digi International)
#    pip install digi-xbee
# ============================================================
#
#  ┌─────────────────────────────────────────────────────┐
#  │  OPCIÓN A — Adaptador USB (recomendada para inicio) │
#  │                                                     │
#  │  XBee → Adaptador SparkFun/XCTU Explorer → USB Pi  │
#  │  Puerto: /dev/ttyUSB0  (o ttyUSB1, ttyUSB2...)     │
#  │  Verificar: ls /dev/ttyUSB*                         │
#  └─────────────────────────────────────────────────────┘
#
#  ┌─────────────────────────────────────────────────────┐
#  │  OPCIÓN B — GPIO UART directo                       │
#  │                                                     │
#  │  XBee VCC  (pin 1)  → Pi pin 1  (3.3V)             │
#  │  XBee GND  (pin 10) → Pi pin 6  (GND)              │
#  │  XBee DOUT (pin 2)  → Pi pin 10 (GPIO15 / RXD)     │
#  │  XBee DIN  (pin 3)  → Pi pin 8  (GPIO14 / TXD)     │
#  │                                                     │
#  │  Puerto: /dev/ttyS0 (Pi 3/4) o /dev/ttyAMA0 (Pi 0)│
#  │                                                     │
#  │  ACTIVAR UART en GPIO:                              │
#  │    sudo raspi-config →                              │
#  │    Interface Options → Serial Port →                │
#  │    "login shell over serial?" → No                  │
#  │    "serial port hardware enabled?" → Yes            │
#  └─────────────────────────────────────────────────────┘
#
#  INSTALACIÓN DE DEPENDENCIAS:
#    sudo apt update && sudo apt install python3-pip -y
#    pip3 install digi-xbee
#
# ============================================================

# ── Cambia este valor según tu conexión ──────────────────────
PUERTO_USB  = "/dev/ttyUSB0"   # Adaptador USB
PUERTO_GPIO = "/dev/ttyS0"     # GPIO UART (Pi 3/4)
# PUERTO_GPIO = "/dev/ttyAMA0" # GPIO UART (Pi Zero/Zero W)

BAUD = 9600

# ── Elige el puerto que uses ─────────────────────────────────
PUERTO = PUERTO_USB   # ← cambia a PUERTO_GPIO si usas GPIO


# ============================================================
# PRÁCTICA 1 — CONFIGURACIÓN PUNTO A PUNTO (AT)
# ============================================================
"""
OBJETIVO: Verificar que los dos XBee se comunican.

CONFIGURACIÓN PREVIA EN XCTU:
┌─────────────┬──────────┬──────────┐
│ Parámetro   │ XBee A   │ XBee B   │
├─────────────┼──────────┼──────────┤
│ PAN ID      │ 1234     │ 1234     │
│ CH          │ C        │ C        │
│ MY          │ 0001     │ 0002     │
│ DL          │ 0002     │ 0001     │
│ AP          │ 0        │ 0        │  ← modo AT
│ BD          │ 9600     │ 9600     │
│ CE (S2 only)│ 1        │ 0        │
└─────────────┴──────────┴──────────┘

Ejecutar con: python3 practicas_xbee_rpi.py --practica 1
"""

import serial
import time
import sys
import argparse
import threading

# ── Para modo API usamos la librería digi-xbee ───────────────
try:
    from digi.xbee.devices import XBeeDevice, RemoteXBeeDevice
    from digi.xbee.models.address import XBee64BitAddress
    from digi.xbee.io import IOLine, IOMode, IOValue
    DIGI_DISPONIBLE = True
except ImportError:
    DIGI_DISPONIBLE = False


# ============================================================
def practica_1():
    """Ping/pong para verificar enlace."""
    print("=" * 50)
    print("PRÁCTICA 1: Prueba de comunicación punto a punto")
    print("=" * 50)
    print(f"Puerto: {PUERTO} | Baud: {BAUD}")
    print("Enviando PING cada 2 segundos. Ctrl+C para salir.\n")

    ser = serial.Serial(PUERTO, BAUD, timeout=1)
    time.sleep(1)

    try:
        while True:
            ser.write(b"PING\n")
            print("[TX] PING enviado")

            time.sleep(0.5)
            respuesta = ser.read_all().decode(errors='ignore').strip()
            if respuesta:
                print(f"[RX] Recibido: {respuesta}")
            else:
                print("[RX] Sin respuesta — verifica configuración XCTU")

            time.sleep(1.5)
    except KeyboardInterrupt:
        print("\nDetenido.")
    finally:
        ser.close()


# ============================================================
def practica_2():
    """Chat en tiempo real bidireccional."""
    print("=" * 50)
    print("PRÁCTICA 2: Chat en tiempo real")
    print("=" * 50)
    print("Escribe mensajes y presiona Enter para enviar.")
    print("Los mensajes del otro nodo aparecen automáticamente.")
    print("Escribe 'salir' para terminar.\n")

    ser = serial.Serial(PUERTO, BAUD, timeout=0.1)
    time.sleep(1)

    # Hilo separado para recepción continua
    def receptor():
        while not stop_event.is_set():
            datos = ser.read_all()
            if datos:
                texto = datos.decode(errors='ignore').strip()
                if texto:
                    print(f"\n[REMOTO] {texto}")
                    print("[TÚ] ", end='', flush=True)

    stop_event = threading.Event()
    hilo_rx = threading.Thread(target=receptor, daemon=True)
    hilo_rx.start()

    try:
        while True:
            msg = input("[TÚ] ")
            if msg.lower() == 'salir':
                break
            ser.write((msg + "\n").encode())
    except KeyboardInterrupt:
        pass
    finally:
        stop_event.set()
        ser.close()
        print("\nChat terminado.")


# ============================================================
def practica_3_emisor():
    """Envía comandos LED_ON / LED_OFF."""
    print("=" * 50)
    print("PRÁCTICA 3: Control LED remoto (EMISOR)")
    print("=" * 50)
    print("Comandos: 'on' → enciende | 'off' → apaga | 'salir' → termina\n")

    ser = serial.Serial(PUERTO, BAUD, timeout=1)
    time.sleep(1)

    try:
        while True:
            cmd = input("Comando: ").strip().lower()
            if cmd == 'on':
                ser.write(b"LED_ON\n")
                print("[TX] LED_ON enviado")
            elif cmd == 'off':
                ser.write(b"LED_OFF\n")
                print("[TX] LED_OFF enviado")
            elif cmd == 'salir':
                break
            else:
                print("Comando no reconocido. Usa 'on', 'off' o 'salir'.")
    finally:
        ser.close()


def practica_3_receptor():
    """Recibe comandos y controla GPIO de la Raspberry Pi."""
    try:
        import RPi.GPIO as GPIO
    except ImportError:
        print("[ERROR] RPi.GPIO no disponible.")
        print("Instala con: pip3 install RPi.GPIO")
        print("O ejecuta en la Raspberry Pi real.\n")
        print("Simulando recepción sin GPIO...")
        _practica_3_receptor_sim()
        return

    LED_PIN = 18  # GPIO18 (pin físico 12)
    GPIO.setmode(GPIO.BCM)
    GPIO.setup(LED_PIN, GPIO.OUT)

    print("=" * 50)
    print("PRÁCTICA 3: Control LED remoto (RECEPTOR)")
    print("=" * 50)
    print(f"LED en GPIO{LED_PIN}. Esperando comandos... Ctrl+C para salir.\n")

    ser = serial.Serial(PUERTO, BAUD, timeout=0.5)
    time.sleep(1)

    try:
        while True:
            linea = ser.readline().decode(errors='ignore').strip()
            if linea:
                print(f"[RX] '{linea}'")
                if linea == "LED_ON":
                    GPIO.output(LED_PIN, GPIO.HIGH)
                    print("    → LED ENCENDIDO")
                elif linea == "LED_OFF":
                    GPIO.output(LED_PIN, GPIO.LOW)
                    print("    → LED APAGADO")
    except KeyboardInterrupt:
        print("\nDetenido.")
    finally:
        GPIO.cleanup()
        ser.close()


def _practica_3_receptor_sim():
    """Simulación del receptor sin GPIO físico."""
    ser = serial.Serial(PUERTO, BAUD, timeout=0.5)
    time.sleep(1)
    estado_led = False
    try:
        while True:
            linea = ser.readline().decode(errors='ignore').strip()
            if linea:
                print(f"[RX] '{linea}'")
                if linea == "LED_ON":
                    estado_led = True
                    print("    → LED ENCENDIDO [simulado]")
                elif linea == "LED_OFF":
                    estado_led = False
                    print("    → LED APAGADO [simulado]")
    except KeyboardInterrupt:
        ser.close()


# ============================================================
def practica_4():
    """Detecta pulsador y envía notificación."""
    try:
        import RPi.GPIO as GPIO
        tiene_gpio = True
    except ImportError:
        tiene_gpio = False

    print("=" * 50)
    print("PRÁCTICA 4: Lectura de pulsador remoto")
    print("=" * 50)

    if tiene_gpio:
        BTN_PIN = 17  # GPIO17 (pin físico 11)
        GPIO.setmode(GPIO.BCM)
        GPIO.setup(BTN_PIN, GPIO.IN, pull_up_down=GPIO.PUD_DOWN)

        ser = serial.Serial(PUERTO, BAUD, timeout=0.1)
        time.sleep(1)

        print(f"Pulsador en GPIO{BTN_PIN}. Ctrl+C para salir.\n")
        estado_anterior = GPIO.LOW

        try:
            while True:
                estado = GPIO.input(BTN_PIN)
                if estado == GPIO.HIGH and estado_anterior == GPIO.LOW:
                    ser.write(b"BTN_PRESSED\n")
                    print("[TX] BTN_PRESSED")
                    time.sleep(0.05)  # debounce
                elif estado == GPIO.LOW and estado_anterior == GPIO.HIGH:
                    ser.write(b"BTN_RELEASED\n")
                    print("[TX] BTN_RELEASED")
                    time.sleep(0.05)
                estado_anterior = estado
                time.sleep(0.01)
        except KeyboardInterrupt:
            print("\nDetenido.")
        finally:
            GPIO.cleanup()
            ser.close()
    else:
        # Sin GPIO: actúa como receptor de notificaciones
        print("Sin RPi.GPIO — actuando como RECEPTOR de notificaciones.")
        print("Esperando BTN_PRESSED / BTN_RELEASED...\n")
        ser = serial.Serial(PUERTO, BAUD, timeout=0.5)
        try:
            while True:
                linea = ser.readline().decode(errors='ignore').strip()
                if linea:
                    if "PRESSED" in linea:
                        print(f"[RX] 🔴 Pulsador PRESIONADO")
                    elif "RELEASED" in linea:
                        print(f"[RX] ⚪ Pulsador SOLTADO")
                    else:
                        print(f"[RX] {linea}")
        except KeyboardInterrupt:
            ser.close()


# ============================================================
def practica_5():
    """Envía tráfico y lee RSSI por comando AT."""
    print("=" * 50)
    print("PRÁCTICA 5: Indicador de señal RSSI")
    print("=" * 50)
    print("CONFIGURACIÓN XCTU requerida en el módulo receptor:")
    print("  P0 → 1   (activa PWM0/RSSI)")
    print("  RP → FF  (mantiene PWM activo)")
    print("\nEnviando tráfico y leyendo RSSI... Ctrl+C para salir.\n")

    ser = serial.Serial(PUERTO, BAUD, timeout=1)
    time.sleep(1)

    def leer_rssi():
        """Lee el RSSI usando comandos AT."""
        ser.write(b"+++")
        time.sleep(1.2)  # espera "OK"
        ser.read_all()   # limpia buffer

        ser.write(b"ATDB\r\n")
        time.sleep(0.3)
        resp = ser.read_all().decode(errors='ignore').strip()

        ser.write(b"ATCN\r\n")  # regresa a modo transparente
        time.sleep(0.3)
        ser.read_all()

        try:
            dbm = int(resp.split('\n')[0].strip(), 16)
            return -dbm  # el XBee devuelve el valor positivo
        except:
            return None

    try:
        while True:
            # Envía paquete para generar tráfico RF
            ser.write(b"RSSI_TEST\n")
            time.sleep(0.5)

            rssi = leer_rssi()
            if rssi is not None:
                barras = int((rssi + 100) / 10)  # escala aproximada
                barra_str = "█" * max(0, barras) + "░" * max(0, 6 - barras)
                print(f"[RSSI] {rssi} dBm  [{barra_str}]")
            else:
                print("[RSSI] No disponible (¿módulo en modo transparente?)")

            time.sleep(2)
    except KeyboardInterrupt:
        print("\nDetenido.")
    finally:
        ser.close()


# ============================================================
# PRÁCTICAS 6–10: MODO API con librería digi-xbee
# ============================================================
"""
INSTALACIÓN:
  pip3 install digi-xbee

CONFIGURACIÓN XCTU (ambos módulos):
  AP → 2  (API con escape)
  BD → 9600
"""

def _verificar_digi():
    if not DIGI_DISPONIBLE:
        print("[ERROR] Librería digi-xbee no instalada.")
        print("Ejecuta: pip3 install digi-xbee")
        sys.exit(1)


# ============================================================
def practica_6():
    """Envía trama 0x10 (Transmit Request) en modo API."""
    _verificar_digi()
    print("=" * 50)
    print("PRÁCTICA 6: Transmit Request (trama 0x10)")
    print("=" * 50)

    dispositivo = XBeeDevice(PUERTO, BAUD)
    try:
        dispositivo.open()
        print(f"Dispositivo abierto: {PUERTO}")
        print("Enviando 'Hola XBee' en broadcast cada 3s. Ctrl+C para salir.\n")

        while True:
            mensaje = "Hola XBee"
            # Broadcast: 000000000000FFFF
            dispositivo.send_data_broadcast(mensaje.encode())
            print(f"[TX] Enviado: '{mensaje}'")
            time.sleep(3)

    except KeyboardInterrupt:
        print("\nDetenido.")
    finally:
        if dispositivo.is_open():
            dispositivo.close()


# ============================================================
def practica_7():
    """Envía datos y verifica confirmación (Tx Status 0x8B)."""
    _verificar_digi()
    print("=" * 50)
    print("PRÁCTICA 7: Confirmación Tx Status (trama 0x8B)")
    print("=" * 50)
    print("La librería digi-xbee maneja automáticamente el 0x8B.")
    print("Si send_data_broadcast no lanza excepción → entregado OK.\n")

    # *** Cambia esta dirección con la del XBee remoto ***
    ADDR_REMOTO = "0013A20012345678"  # ← reemplaza con SH+SL real

    dispositivo = XBeeDevice(PUERTO, BAUD)
    try:
        dispositivo.open()
        remoto = RemoteXBeeDevice(
            dispositivo,
            XBee64BitAddress.from_hex_string(ADDR_REMOTO)
        )

        intentos = 0
        exitosos = 0

        while True:
            intentos += 1
            try:
                dispositivo.send_data(remoto, b"Test confirmacion")
                exitosos += 1
                print(f"[TX #{intentos}] ENTREGADO OK ✓  "
                      f"(Éxito: {exitosos}/{intentos})")
            except Exception as e:
                print(f"[TX #{intentos}] FALLO: {e}  "
                      f"(Éxito: {exitosos}/{intentos})")
            time.sleep(3)

    except KeyboardInterrupt:
        print("\nDetenido.")
    finally:
        if dispositivo.is_open():
            dispositivo.close()


# ============================================================
def practica_8():
    """Lee pin digital D1 del XBee remoto (Remote AT 0x17 → 0x97)."""
    _verificar_digi()
    print("=" * 50)
    print("PRÁCTICA 8: Lectura remota pin digital (0x17 / 0x97)")
    print("=" * 50)
    print("CONFIGURACIÓN del XBee remoto en XCTU:")
    print("  D1 → 3  (entrada digital)")
    print("  Conecta pulsador entre D1 y 3.3V con pull-down 10kΩ\n")

    # *** Cambia esta dirección ***
    ADDR_REMOTO = "0013A20012345678"

    dispositivo = XBeeDevice(PUERTO, BAUD)
    try:
        dispositivo.open()
        remoto = RemoteXBeeDevice(
            dispositivo,
            XBee64BitAddress.from_hex_string(ADDR_REMOTO)
        )

        print("Leyendo D1 cada 2 segundos. Ctrl+C para salir.\n")
        while True:
            try:
                valor = dispositivo.get_dio_value(remoto, IOLine.DIO1_AD1)
                estado = "HIGH (pulsador presionado)" \
                         if valor == IOValue.HIGH else "LOW"
                print(f"[RX] Pin D1 = {estado}")
            except Exception as e:
                print(f"[ERR] No se pudo leer D1: {e}")
            time.sleep(2)

    except KeyboardInterrupt:
        print("\nDetenido.")
    finally:
        if dispositivo.is_open():
            dispositivo.close()


# ============================================================
def practica_9():
    """Controla LED en pin D0 del XBee remoto vía tramas API."""
    _verificar_digi()
    print("=" * 50)
    print("PRÁCTICA 9: Control LED remoto con API")
    print("=" * 50)
    print("Comandos: 'on' → enciende | 'off' → apaga | 'salir' → termina")
    print("CONEXIÓN en el XBee remoto:")
    print("  Pin D0 (pin 20) → Resistencia 220Ω → LED(+) → LED(−) → GND\n")

    # *** Cambia esta dirección ***
    ADDR_REMOTO = "0013A20012345678"

    dispositivo = XBeeDevice(PUERTO, BAUD)
    try:
        dispositivo.open()
        remoto = RemoteXBeeDevice(
            dispositivo,
            XBee64BitAddress.from_hex_string(ADDR_REMOTO)
        )

        # Configura D0 como salida digital
        dispositivo.set_dio_value(remoto, IOLine.DIO0_AD0, IOValue.LOW)
        print("Pin D0 configurado como salida.\n")

        while True:
            cmd = input("Comando (on/off/salir): ").strip().lower()
            if cmd == 'on':
                dispositivo.set_dio_value(remoto, IOLine.DIO0_AD0, IOValue.HIGH)
                print("[OK] LED ENCENDIDO")
            elif cmd == 'off':
                dispositivo.set_dio_value(remoto, IOLine.DIO0_AD0, IOValue.LOW)
                print("[OK] LED APAGADO")
            elif cmd == 'salir':
                break
            else:
                print("Usa 'on', 'off' o 'salir'.")

    except KeyboardInterrupt:
        print("\nDetenido.")
    finally:
        if dispositivo.is_open():
            dispositivo.close()


# ============================================================
def practica_10():
    """Lee canal analógico AD0 remoto (trama 0x92 I/O Sample)."""
    _verificar_digi()
    print("=" * 50)
    print("PRÁCTICA 10: Lectura ADC remoto (trama 0x92)")
    print("=" * 50)
    print("CONFIGURACIÓN del XBee remoto en XCTU:")
    print("  D0 → 2    (entrada analógica AD0)")
    print("  IR → 3E8  (muestreo automático cada 1000 ms)")
    print("  IT → 1    (1 muestra por trama)")
    print("\nCONEXIÓN:")
    print("  Pin AD0 (pin 20) → cursor potenciómetro")
    print("  Extremos pot. → 3.3V y GND  (¡NO usar 5V, Vref = 1.2V!)\n")

    # *** Cambia esta dirección ***
    ADDR_REMOTO = "0013A20012345678"

    dispositivo = XBeeDevice(PUERTO, BAUD)
    try:
        dispositivo.open()
        remoto = RemoteXBeeDevice(
            dispositivo,
            XBee64BitAddress.from_hex_string(ADDR_REMOTO)
        )

        print("Escuchando tramas 0x92... Ctrl+C para salir.\n")

        # Callback: se ejecuta cada vez que llega una muestra I/O
        def callback_io(mensaje_io):
            muestra = mensaje_io.io_sample
            if muestra.has_analog_values():
                valores = muestra.analog_values
                if IOLine.DIO0_AD0 in valores:
                    raw = valores[IOLine.DIO0_AD0]
                    voltaje = raw * (1.2 / 1023.0)
                    barra = int(raw / 1023 * 20)
                    barra_str = "█" * barra + "░" * (20 - barra)
                    print(f"[ADC0] {raw:4d}/1023  {voltaje:.3f}V  [{barra_str}]")

        dispositivo.add_io_sample_received_callback(callback_io)

        # Mantiene el programa corriendo
        while True:
            time.sleep(0.1)

    except KeyboardInterrupt:
        print("\nDetenido.")
    finally:
        if dispositivo.is_open():
            dispositivo.close()


# ============================================================
# PUNTO DE ENTRADA
# ============================================================
PRACTICAS = {
    "1":  practica_1,
    "2":  practica_2,
    "3e": practica_3_emisor,
    "3r": practica_3_receptor,
    "4":  practica_4,
    "5":  practica_5,
    "6":  practica_6,
    "7":  practica_7,
    "8":  practica_8,
    "9":  practica_9,
    "10": practica_10,
}

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Prácticas XBee con Raspberry Pi"
    )
    parser.add_argument(
        "--practica", "-p",
        required=True,
        choices=PRACTICAS.keys(),
        help="Número de práctica: 1,2,3e,3r,4,5,6,7,8,9,10"
    )
    parser.add_argument(
        "--puerto",
        default=PUERTO,
        help=f"Puerto serial (default: {PUERTO})"
    )
    parser.add_argument(
        "--baud",
        type=int,
        default=BAUD,
        help=f"Baud rate (default: {BAUD})"
    )
    args = parser.parse_args()

    # Permite sobreescribir puerto desde línea de comandos
    PUERTO = args.puerto
    BAUD   = args.baud

    print(f"\nUsando puerto: {PUERTO} a {BAUD} baud\n")
    PRACTICAS[args.practica]()
