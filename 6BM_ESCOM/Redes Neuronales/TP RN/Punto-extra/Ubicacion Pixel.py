import tkinter as tk
from tkinter import filedialog
from PIL import Image, ImageTk

class ImageViewerZoom:
    def __init__(self, root):
        self.root = root
        root.title("Visor con Zoom (sin alterar imagen original)")

        # Frame con scrollbars
        self.frame = tk.Frame(root)
        self.frame.pack(fill="both", expand=True)

        self.canvas = tk.Canvas(self.frame, bg="black")
        self.canvas.pack(side="left", fill="both", expand=True)

        self.scroll_y = tk.Scrollbar(self.frame, orient="vertical", command=self.canvas.yview)
        self.scroll_y.pack(side="right", fill="y")

        self.scroll_x = tk.Scrollbar(root, orient="horizontal", command=self.canvas.xview)
        self.scroll_x.pack(side="bottom", fill="x")

        self.canvas.configure(yscrollcommand=self.scroll_y.set, xscrollcommand=self.scroll_x.set)

        # Evento clic
        self.canvas.bind("<Button-1>", self.obtener_xy)

        # Eventos zoom
        self.canvas.bind("<MouseWheel>", self.zoom)        # Windows
        self.canvas.bind("<Button-4>", self.zoom)          # Linux scroll up
        self.canvas.bind("<Button-5>", self.zoom)          # Linux scroll down

        # Imagen
        self.img_original = None
        self.img_zoom = None
        self.zoom_factor = 1.0
        self.img_id = None

        # Menú
        menu = tk.Menu(root)
        root.config(menu=menu)
        archivo = tk.Menu(menu, tearoff=0)
        archivo.add_command(label="Abrir imagen", command=self.cargar)
        menu.add_cascade(label="Archivo", menu=archivo)

    def cargar(self):
        path = filedialog.askopenfilename(
            filetypes=[("Imágenes", "*.png;*.jpg;*.jpeg;*.bmp")]
        )
        if not path:
            return

        self.img_original = Image.open(path)
        self.zoom_factor = 1.0

        self.actualizar_imagen()

    def actualizar_imagen(self):
        """Renderiza la imagen actual con el zoom aplicado"""
        if self.img_original is None:
            return

        w = int(self.img_original.width * self.zoom_factor)
        h = int(self.img_original.height * self.zoom_factor)

        # Crear imagen escalada solo para visualización
        self.img_zoom = ImageTk.PhotoImage(self.img_original.resize((w, h)))

        self.canvas.delete("all")
        self.img_id = self.canvas.create_image(0, 0, anchor="nw", image=self.img_zoom)

        self.canvas.config(scrollregion=(0, 0, w, h))

    def zoom(self, event):
        """Control de zoom in / zoom out"""
        if event.delta > 0 or event.num == 4:
            self.zoom_factor *= 1.1  # Zoom in
        else:
            self.zoom_factor *= 0.9  # Zoom out

        # No permitir zoom demasiado pequeño o grande
        self.zoom_factor = max(0.1, min(self.zoom_factor, 10))

        self.actualizar_imagen()

    def obtener_xy(self, event):
        """Obtiene coordenadas reales del píxel (sin zoom)"""
        if self.img_original is None:
            return

        # Coordenada sobre el canvas
        canvas_x = self.canvas.canvasx(event.x)
        canvas_y = self.canvas.canvasy(event.y)

        # Coordenada real en la imagen original
        real_x = int(canvas_x / self.zoom_factor)
        real_y = int(canvas_y / self.zoom_factor)

        # Proteger límites
        real_x = max(0, min(real_x, self.img_original.width - 1))
        real_y = max(0, min(real_y, self.img_original.height - 1))

        print(f"Coordenadas reales: X={real_x}, Y={real_y}")
        self.root.title(f"X={real_x}, Y={real_y}")


root = tk.Tk()
ImageViewerZoom(root)
root.mainloop()
