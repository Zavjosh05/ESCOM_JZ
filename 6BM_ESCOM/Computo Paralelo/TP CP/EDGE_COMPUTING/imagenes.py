#!/usr/bin/env python3
"""
Descargador de imágenes web del dron DJI Tello (v4).

Esta versión SIGUE BUSCANDO hasta reunir el número de imágenes pedido:
  * Recorre automáticamente muchas variantes de la búsqueda (vistas, fondos,
    modelos, usos... en español e inglés) y pagina cada una hasta agotarla.
  * Descarta duplicados exactos (MD5) y visuales (hash perceptual aHash),
    aunque vengan de otra URL o estén reescalados / recomprimidos.
  * Los intentos fallidos se omiten y NO cuentan para la meta.
  * Solo se detiene cuando alcanza la cantidad pedida, o cuando -tras probar
    todas las variantes- ya no aparecen imágenes nuevas (la web tiene un
    número finito de fotos distintas del Tello).

Uso:
    python descargar_tello.py --num 300
    python descargar_tello.py -n 200 -q "DJI Tello drone" -s dataset_tello
    python descargar_tello.py -n 500 --extra "tello nano" "ryze tech tello"

Requisitos (Python 3.10+):
    pip install ddgs requests pillow
"""

import argparse
import hashlib
import io
import os
import sys
import time

UMBRAL_DUPLICADO = 5         # distancia perceptual máx. para considerar "la misma"
POR_PAGINA = 50              # resultados por página del buscador
MAX_PAGINAS_VARIANTE = 50    # tope de páginas por variante (seguridad)
PAUSA = 0.15                 # segundos entre descargas

# Modificadores que se combinan con la consulta base para ampliar la búsqueda.
MODIFICADORES = [
    "", "white background", "isolated", "flying", "in flight", "front view",
    "side view", "top view", "camera", "propellers", "close up", "outdoor",
    "indoor", "in hand", "EDU", "Ryze Tech", "boost combo", "review", "unboxing",
    "photo", "dron blanco", "volando", "vista frontal",
]


def hash_perceptual(img) -> int:
    """Average hash (aHash) de 64 bits. Solo necesita Pillow."""
    g = img.convert("L").resize((8, 8))
    pixeles = list(g.getdata())
    promedio = sum(pixeles) / len(pixeles)
    bits = 0
    for p in pixeles:
        bits = (bits << 1) | (1 if p >= promedio else 0)
    return bits


def distancia(a: int, b: int) -> int:
    """Distancia de Hamming: número de bits distintos entre dos hashes."""
    return bin(a ^ b).count("1")


def construir_consultas(base: str, extra: list) -> list:
    """Genera la lista de variantes de búsqueda, sin repetidas."""
    consultas = []
    for m in MODIFICADORES:
        q = f"{base} {m}".strip()
        if q not in consultas:
            consultas.append(q)
    for e in (extra or []):
        if e and e not in consultas:
            consultas.append(e)
    return consultas


def iterar_urls(consultas: list):
    """Generador: entrega URLs recorriendo cada variante y todas sus páginas."""
    try:
        from ddgs import DDGS
    except ImportError:
        sys.exit("Falta 'ddgs'. Instálalo con:  pip install ddgs requests pillow")

    ddgs = DDGS()
    for consulta in consultas:
        print(f"\n>> Buscando: '{consulta}'")
        pagina = 1
        while pagina <= MAX_PAGINAS_VARIANTE:
            resultados = None
            for _ in range(2):                       # hasta 2 intentos por página
                try:
                    resultados = ddgs.images(
                        query=consulta,
                        max_results=POR_PAGINA,
                        safesearch="moderate",
                        type_image="photo",          # solo fotos: evita íconos/clipart
                        page=pagina,
                    )
                    break
                except Exception as e:
                    print(f"   (búsqueda con error: {type(e).__name__}; pausa y reintento)")
                    time.sleep(2)
            if not resultados:                       # variante agotada o sin respuesta
                break
            for r in resultados:
                if r.get("image"):
                    yield r["image"]
            pagina += 1
            time.sleep(0.3)


def descargar(base: str, cantidad: int, salida: str, extra: list) -> None:
    import requests
    from PIL import Image

    os.makedirs(salida, exist_ok=True)
    headers = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"}

    urls_vistas = set()      # evita reintentar la misma URL
    hashes_md5 = set()       # duplicados exactos (mismos bytes)
    hashes_perc = []         # duplicados visuales (misma imagen reescalada)
    guardadas = 0
    intentos = 0

    consultas = construir_consultas(base, extra)
    print(f"Meta: {cantidad} imágenes únicas. Variantes de búsqueda: {len(consultas)}.")

    for url in iterar_urls(consultas):
        if guardadas >= cantidad:                    # meta alcanzada -> terminamos
            break
        if url in urls_vistas:
            continue
        urls_vistas.add(url)
        intentos += 1
        try:
            resp = requests.get(url, headers=headers, timeout=10)
            resp.raise_for_status()
            datos = resp.content

            # 1) ¿Bytes idénticos a algo ya guardado?
            md5 = hashlib.md5(datos).hexdigest()
            if md5 in hashes_md5:
                continue

            # 2) Validar integridad y calcular hash perceptual.
            Image.open(io.BytesIO(datos)).verify()
            img = Image.open(io.BytesIO(datos))
            formato = (img.format or "JPEG").lower()
            ph = hash_perceptual(img)

            # 3) ¿Visualmente igual a alguna ya guardada?
            if any(distancia(ph, h) <= UMBRAL_DUPLICADO for h in hashes_perc):
                continue

            # Es nueva y única -> guardar.
            ext = "jpg" if formato == "jpeg" else formato
            ruta = os.path.join(salida, f"tello_{guardadas + 1:04d}.{ext}")
            with open(ruta, "wb") as f:
                f.write(datos)
            hashes_md5.add(md5)
            hashes_perc.append(ph)
            guardadas += 1
            print(f"   [{guardadas}/{cantidad}] {os.path.basename(ruta)}")

        except Exception as e:
            # Intento fallido: se omite y NO cuenta. Seguimos con la siguiente URL.
            print(f"   (omitida) {url[:50]}... -> {type(e).__name__}")
        finally:
            time.sleep(PAUSA)

    print(f"\nListo. {guardadas}/{cantidad} imágenes únicas en '{os.path.abspath(salida)}'")
    print(f"(Intentos realizados: {intentos})")
    if guardadas < cantidad:
        print("\nSe probaron todas las variantes y ya no aparecen imágenes nuevas.")
        print("Para conseguir más, añade términos con --extra, por ejemplo:")
        print('   --extra "tello drone 2024" "mini drone camera" "quadcopter tello"')


def main():
    parser = argparse.ArgumentParser(
        description="Descarga N imágenes ÚNICAS del DJI Tello, buscando hasta lograrlo."
    )
    parser.add_argument("-n", "--num", type=int, default=100,
                        help="Número de imágenes únicas a descargar (por defecto: 100)")
    parser.add_argument("-q", "--consulta", default="DJI Tello drone",
                        help="Consulta base (por defecto: 'DJI Tello drone')")
    parser.add_argument("-s", "--salida", default="imagenes_tello",
                        help="Carpeta de destino (por defecto: 'imagenes_tello')")
    parser.add_argument("-e", "--extra", nargs="*", default=[],
                        help="Consultas adicionales para ampliar la búsqueda")
    args = parser.parse_args()

    if args.num <= 0:
        sys.exit("El número de imágenes debe ser mayor que 0.")

    descargar(args.consulta, args.num, args.salida, args.extra)


if __name__ == "__main__":
    main()