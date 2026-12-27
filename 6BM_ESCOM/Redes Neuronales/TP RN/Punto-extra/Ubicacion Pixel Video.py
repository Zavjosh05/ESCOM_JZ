import tkinter as tk
from tkinter import filedialog
import cv2
from PIL import Image, ImageTk
import time


class VideoViewerFocus:
    def __init__(self, root):
        self.root = root
        self.root.title("Visor de Video con Enfoque Dinámico e Historial")
        self.root.geometry("950x750")

        # --- Variables de estado ---
        self.cap = None
        self.is_playing = False
        self.is_focused = False
        self.is_seeking = False
        self.real_x = 0
        self.real_y = 0

        self.vid_width = 0
        self.vid_height = 0
        self.current_ratio = 1.0
        self.x_offset = 0
        self.y_offset = 0
        self.fps = 30
        self.delay = 33

        # Variables de cámara y dibujo
        self.crop_start_x = 0
        self.crop_start_y = 0
        self.historial_puntos = []

        # --- Menú ---
        menu = tk.Menu(root)
        root.config(menu=menu)

        archivo = tk.Menu(menu, tearoff=0)
        archivo.add_command(label="Abrir Video", command=self.cargar_video)
        menu.add_cascade(label="Archivo", menu=archivo)

        # Menú Tamaño Enfoque
        self.tamano_var = tk.IntVar(value=300)
        tamano_menu = tk.Menu(menu, tearoff=0)
        for tam in [100, 200, 300, 400, 500]:
            tamano_menu.add_radiobutton(
                label=f"{tam}x{tam}",
                variable=self.tamano_var,
                value=tam,
                command=self.al_cambiar_tamano
            )
        menu.add_cascade(label="Tamaño Enfoque", menu=tamano_menu)

        # --- UI Principal ---
        self.canvas = tk.Canvas(root, bg="black")
        self.canvas.pack(fill="both", expand=True)
        self.canvas.bind("<Button-1>", self.al_hacer_click)

        self.canvas.bind("<MouseWheel>", self.cambiar_tamano_rueda)
        self.canvas.bind("<Button-4>", self.cambiar_tamano_rueda)
        self.canvas.bind("<Button-5>", self.cambiar_tamano_rueda)

        self.canvas.bind("<Configure>", lambda e: self.procesar_y_dibujar_frame() if not self.is_playing else None)

        self.root.bind("<Up>", self.mover_camara)
        self.root.bind("<Down>", self.mover_camara)
        self.root.bind("<Left>", self.mover_camara)
        self.root.bind("<Right>", self.mover_camara)

        # --- Panel de controles Inferior ---
        self.control_frame = tk.Frame(root, pady=10)
        self.control_frame.pack(fill="x", side="bottom")

        self.btn_play = tk.Button(self.control_frame, text="▶ Play", width=8, command=self.toggle_play)
        self.btn_play.pack(side="left", padx=10)

        self.lbl_time = tk.Label(self.control_frame, text="00:00 / 00:00", font=("Arial", 10, "bold"))
        self.lbl_time.pack(side="left", padx=5)

        self.btn_focus = tk.Button(self.control_frame, text="Quitar Enfoque Total",
                                   command=self.quitar_enfoque, state="disabled", fg="red")
        self.btn_focus.pack(side="right", padx=10)

        self.slider = tk.Scale(self.control_frame, from_=0, to=100, orient="horizontal", showvalue=0,
                               command=self.al_mover_slider)
        self.slider.pack(side="left", fill="x", expand=True, padx=10)

        self.slider.bind("<ButtonPress-1>", self.slider_press)
        self.slider.bind("<ButtonRelease-1>", self.slider_release)

    def cargar_video(self):
        path = filedialog.askopenfilename(filetypes=[("Videos", "*.mp4;*.avi;*.mkv;*.mov")])
        if not path: return

        if self.cap: self.cap.release()

        self.cap = cv2.VideoCapture(path)
        self.is_playing = False
        self.is_focused = False
        self.historial_puntos = []
        self.btn_play.config(text="▶ Play")
        self.btn_focus.config(state="disabled")

        self.fps = self.cap.get(cv2.CAP_PROP_FPS) or 30
        self.delay = int(1000 / self.fps)
        total_frames = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT))

        self.slider.config(to=total_frames)
        self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)

        self.root.title("Video Cargado - Pausado")
        self.procesar_y_dibujar_frame()

    def al_cambiar_tamano(self):
        if self.is_focused and not self.is_playing:
            self.procesar_y_dibujar_frame()

    def cambiar_tamano_rueda(self, event):
        if not self.is_focused: return
        paso = 30
        if event.num == 4 or getattr(event, 'delta', 0) > 0:
            nuevo_tamano = self.tamano_var.get() + paso
        else:
            nuevo_tamano = self.tamano_var.get() - paso

        nuevo_tamano = max(50, min(nuevo_tamano, 1000))
        self.tamano_var.set(nuevo_tamano)

        if not self.is_playing:
            self.procesar_y_dibujar_frame()

    def mover_camara(self, event):
        """Mueve el enfoque visual, pero NO modifica la posición del píxel seleccionado"""
        if not self.is_focused or not self.cap: return

        paso = 20

        if event.keysym == "Up":
            self.real_y -= paso
        elif event.keysym == "Down":
            self.real_y += paso
        elif event.keysym == "Left":
            self.real_x -= paso
        elif event.keysym == "Right":
            self.real_x += paso

        self.real_x = max(0, min(self.real_x, self.vid_width - 1))
        self.real_y = max(0, min(self.real_y, self.vid_height - 1))

        # Copiamos la nueva coordenada enfocada al portapapeles
        coordenadas_txt = f"{self.real_x},{self.real_y}"
        self.root.clipboard_clear()
        self.root.clipboard_append(coordenadas_txt)
        self.root.update()

        self.root.title(f"Cámara movida | Copiado: {coordenadas_txt}")

        if not self.is_playing:
            self.procesar_y_dibujar_frame()

    def procesar_y_dibujar_frame(self):
        if not self.cap or not self.cap.isOpened(): return

        current_frame = int(self.cap.get(cv2.CAP_PROP_POS_FRAMES))
        total_frames = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT))

        if current_frame >= total_frames - 1:
            self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            current_frame = 0

        ret, frame = self.cap.read()
        if not ret: return

        if not self.is_seeking:
            self.slider.set(current_frame)

        cur_sec = int(current_frame / self.fps)
        tot_sec = int(total_frames / self.fps)
        self.lbl_time.config(text=f"{cur_sec // 60:02d}:{cur_sec % 60:02d} / {tot_sec // 60:02d}:{tot_sec % 60:02d}")

        frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        h, w, _ = frame.shape
        self.vid_height, self.vid_width = h, w

        offset_x = 0
        offset_y = 0

        if self.is_focused:
            size = self.tamano_var.get()
            half_size = size // 2

            self.crop_start_x = max(0, min(self.real_x - half_size, max(0, w - size)))
            self.crop_start_y = max(0, min(self.real_y - half_size, max(0, h - size)))

            offset_x = self.crop_start_x
            offset_y = self.crop_start_y

            end_x = min(w, self.crop_start_x + size)
            end_y = min(h, self.crop_start_y + size)

            frame = frame[self.crop_start_y:end_y, self.crop_start_x:end_x]
            h, w = frame.shape[:2]

        # --- SE PINTA EL HISTORIAL SOLO SI EL VIDEO ESTÁ PAUSADO ---
        if self.historial_puntos and not self.is_playing:
            overlay = frame.copy()
            for px, py in self.historial_puntos:
                lx = px - offset_x
                ly = py - offset_y
                cv2.rectangle(overlay, (lx - 10, ly - 10), (lx + 10, ly + 10), (0, 255, 0), -1)

            cv2.addWeighted(overlay, 0.4, frame, 0.6, 0, frame)

        canvas_w = self.canvas.winfo_width()
        canvas_h = self.canvas.winfo_height()
        if canvas_w < 10: canvas_w, canvas_h = 800, 600

        ratio = min(canvas_w / w, canvas_h / h)
        new_w, new_h = int(w * ratio), int(h * ratio)

        self.current_ratio = ratio
        self.x_offset = (canvas_w - new_w) // 2
        self.y_offset = (canvas_h - new_h) // 2

        frame_resized = cv2.resize(frame, (new_w, new_h))
        self.img_tk = ImageTk.PhotoImage(image=Image.fromarray(frame_resized))

        self.canvas.delete("all")
        self.canvas.create_image(self.x_offset, self.y_offset, anchor="nw", image=self.img_tk)

    def loop_reproduccion(self):
        if self.is_playing:
            t_inicio = time.time()
            self.procesar_y_dibujar_frame()
            t_fin = time.time()
            tiempo_procesamiento_ms = int((t_fin - t_inicio) * 1000)
            espera_real = max(1, self.delay - tiempo_procesamiento_ms)
            self.root.after(espera_real, self.loop_reproduccion)

    def al_hacer_click(self, event):
        if not self.cap: return

        rel_x = event.x - self.x_offset
        rel_y = event.y - self.y_offset

        if rel_x < 0 or rel_y < 0 or rel_x > (self.canvas.winfo_width() - self.x_offset * 2) or rel_y > (
                self.canvas.winfo_height() - self.y_offset * 2):
            return

        click_rel_x = rel_x / self.current_ratio
        click_rel_y = rel_y / self.current_ratio

        if self.is_focused:
            self.real_x = int(self.crop_start_x + click_rel_x)
            self.real_y = int(self.crop_start_y + click_rel_y)
        else:
            self.real_x = int(click_rel_x)
            self.real_y = int(click_rel_y)

        self.real_x = max(0, min(self.real_x, self.vid_width - 1))
        self.real_y = max(0, min(self.real_y, self.vid_height - 1))

        self.historial_puntos.append((self.real_x, self.real_y))

        coordenadas_txt = f"{self.real_x},{self.real_y}"
        self.root.clipboard_clear()
        self.root.clipboard_append(coordenadas_txt)
        self.root.update()

        print(f"Coordenadas reales: X={self.real_x}, Y={self.real_y}")
        self.root.title(f"Enfocado | Copiado: {coordenadas_txt}")

        self.is_focused = True
        self.btn_focus.config(state="normal")

        if not self.is_playing:
            self.toggle_play()
        else:
            self.procesar_y_dibujar_frame()

    def quitar_enfoque(self):
        self.is_focused = False
        self.btn_focus.config(state="disabled")
        self.root.title("Video en Inicio - Seleccione un pixel")

        if self.is_playing:
            self.is_playing = False
            self.btn_play.config(text="▶ Play")

        if self.cap:
            self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            self.slider.set(0)
            self.procesar_y_dibujar_frame()

    def toggle_play(self):
        if not self.cap: return
        self.is_playing = not self.is_playing
        if self.is_playing:
            self.btn_play.config(text="⏸ Pause")
            self.loop_reproduccion()
        else:
            self.btn_play.config(text="▶ Play")
            # Forzamos redibujar al pausar para que vuelvan a aparecer los marcadores verdes
            self.procesar_y_dibujar_frame()

    def slider_press(self, event):
        self.is_seeking = True
        self.was_playing = self.is_playing
        self.is_playing = False
        self.procesar_y_dibujar_frame()  # Redibujar para mostrar puntos al arrastrar slider

    def slider_release(self, event):
        self.is_seeking = False
        if self.was_playing:
            self.is_playing = True
            self.loop_reproduccion()

    def al_mover_slider(self, val):
        if self.cap and self.is_seeking:
            self.cap.set(cv2.CAP_PROP_POS_FRAMES, int(val))
            self.procesar_y_dibujar_frame()


if __name__ == "__main__":
    root = tk.Tk()
    VideoViewerFocus(root)
    root.mainloop()