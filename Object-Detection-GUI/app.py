import time
import threading
import tkinter as tk
from tkinter import ttk, messagebox

import cv2
from PIL import Image, ImageTk
from ultralytics import YOLO


class ObjectDetectionApp:
    def __init__(self, root):
        self.root = root
        self.root.title("Object Detection GUI")
        self.root.geometry("1000x720")
        self.root.minsize(900, 650)

        self.model = None
        self.cap = None
        self.running = False
        self.last_time = time.time()
        self.fps = 0

        self.confidence = tk.DoubleVar(value=0.45)
        self.status_text = tk.StringVar(value="Status: Ready")
        self.fps_text = tk.StringVar(value="FPS: 0")

        self.build_ui()
        self.load_model_async()

    def build_ui(self):
        self.root.configure(bg="#101827")

        title = tk.Label(
            self.root,
            text="Real-Time Object Detection",
            font=("Segoe UI", 22, "bold"),
            fg="white",
            bg="#101827"
        )
        title.pack(pady=15)

        top_frame = tk.Frame(self.root, bg="#101827")
        top_frame.pack(fill="x", padx=20)

        self.start_btn = ttk.Button(top_frame, text="Start Camera", command=self.start_camera)
        self.start_btn.pack(side="left", padx=5)

        self.stop_btn = ttk.Button(top_frame, text="Stop Camera", command=self.stop_camera)
        self.stop_btn.pack(side="left", padx=5)

        ttk.Label(top_frame, text="Confidence").pack(side="left", padx=(30, 5))
        self.conf_slider = ttk.Scale(
            top_frame,
            from_=0.1,
            to=0.9,
            variable=self.confidence,
            orient="horizontal",
            length=200
        )
        self.conf_slider.pack(side="left")

        self.status_label = tk.Label(
            top_frame,
            textvariable=self.status_text,
            fg="#22c55e",
            bg="#101827",
            font=("Segoe UI", 11)
        )
        self.status_label.pack(side="right", padx=10)

        self.video_label = tk.Label(self.root, bg="#0b1220")
        self.video_label.pack(padx=20, pady=20, fill="both", expand=True)

        bottom_frame = tk.Frame(self.root, bg="#101827")
        bottom_frame.pack(fill="x", padx=20, pady=(0, 15))

        tk.Label(
            bottom_frame,
            textvariable=self.fps_text,
            font=("Segoe UI", 12, "bold"),
            fg="white",
            bg="#101827"
        ).pack(side="left")

        tk.Label(
            bottom_frame,
            text="Press Stop Camera before closing the app.",
            font=("Segoe UI", 10),
            fg="#94a3b8",
            bg="#101827"
        ).pack(side="right")

    def load_model_async(self):
        def task():
            try:
                self.status_text.set("Status: Loading YOLO model...")
                self.model = YOLO("yolov8n.pt")
                self.status_text.set("Status: Model loaded")
            except Exception as exc:
                self.status_text.set("Status: Model failed")
                messagebox.showerror("Model Error", str(exc))

        threading.Thread(target=task, daemon=True).start()

    def start_camera(self):
        if self.model is None:
            messagebox.showwarning("Please wait", "Model is still loading.")
            return

        if self.running:
            return

        self.cap = cv2.VideoCapture(0)
        if not self.cap.isOpened():
            messagebox.showerror("Camera Error", "Could not open camera.")
            return

        self.running = True
        self.status_text.set("Status: Camera running")
        self.update_frame()

    def stop_camera(self):
        self.running = False
        if self.cap:
            self.cap.release()
            self.cap = None
        self.status_text.set("Status: Camera stopped")
        self.video_label.configure(image="")

    def update_frame(self):
        if not self.running or self.cap is None:
            return

        ret, frame = self.cap.read()
        if not ret:
            self.stop_camera()
            return

        conf = float(self.confidence.get())
        results = self.model(frame, conf=conf, verbose=False)
        annotated = results[0].plot()

        now = time.time()
        dt = now - self.last_time
        self.last_time = now
        if dt > 0:
            self.fps = 1 / dt
        self.fps_text.set(f"FPS: {self.fps:.1f}")

        annotated = cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB)
        image = Image.fromarray(annotated)
        image.thumbnail((940, 560))
        photo = ImageTk.PhotoImage(image=image)

        self.video_label.configure(image=photo)
        self.video_label.image = photo

        self.root.after(10, self.update_frame)

    def on_close(self):
        self.stop_camera()
        self.root.destroy()


if __name__ == "__main__":
    root = tk.Tk()
    app = ObjectDetectionApp(root)
    root.protocol("WM_DELETE_WINDOW", app.on_close)
    root.mainloop()
