import cv2
import tkinter as tk
from tkinter import filedialog, messagebox
from PIL import Image, ImageTk
from detector import WireAnalysis

class WireApp:
    def __init__(self, window):
        self.window = window
        self.window.title("Industrial Wire Detection System")
        self.window.geometry("1000x700")
        
        self.detector = WireAnalysis(target_wire_count=4)
        self.cap = None
        self.camera_mode = False

        # --- UI Layout ---
        self.sidebar = tk.Frame(window, width=200, bg="#2c3e50")
        self.sidebar.pack(side="left", fill="y")

        self.main_area = tk.Frame(window, bg="#ecf0f1")
        self.main_area.pack(side="right", expand=True, fill="both")

        # Sidebar Buttons
        tk.Label(self.sidebar, text="CONTROLS", fg="white", bg="#2c3e50", font=("Arial", 14, "bold")).pack(pady=20)
        
        self.btn_load = tk.Button(self.sidebar, text="Load Image", command=self.load_image, width=15)
        self.btn_load.pack(pady=10)

        self.btn_cam = tk.Button(self.sidebar, text="Toggle Camera", command=self.toggle_camera, width=15)
        self.btn_cam.pack(pady=10)

        # Status Panel
        self.status_frame = tk.Frame(self.sidebar, bg="#2c3e50")
        self.status_frame.pack(side="bottom", fill="x", pady=20)
        
        self.lbl_result = tk.Label(self.status_frame, text="READY", font=("Arial", 20, "bold"), fg="white", bg="#2c3e50")
        self.lbl_result.pack(pady=10)

        # Main Display
        self.lbl_image = tk.Label(self.main_area, bg="#bdc3c7")
        self.lbl_image.pack(expand=True, padx=20, pady=20)

    def load_image(self):
        self.stop_camera()
        file_path = filedialog.askopenfilename(filetypes=[("Image files", "*.jpg *.jpeg *.png")])
        if not file_path:
            return
            
        frame = cv2.imread(file_path)
        if frame is not None:
            self.process_and_show(frame)

    def toggle_camera(self):
        if not self.camera_mode:
            self.cap = cv2.VideoCapture(0)
            if not self.cap.isOpened():
                messagebox.showerror("Error", "Could not open camera")
                return
            self.camera_mode = True
            self.btn_cam.config(text="Stop Camera", bg="#e74c3c", fg="white")
            self.update_camera()
        else:
            self.stop_camera()

    def stop_camera(self):
        self.camera_mode = False
        if self.cap:
            self.cap.release()
            self.cap = None
        self.btn_cam.config(text="Toggle Camera", bg="SystemButtonFace", fg="black")

    def update_camera(self):
        if self.camera_mode:
            ret, frame = self.cap.read()
            if ret:
                self.process_and_show(frame)
            self.window.after(30, self.update_camera)

    def process_and_show(self, frame):
        # Resize frame for UI if too large
        h, w = frame.shape[:2]
        max_size = 600
        if h > max_size or w > max_size:
            scale = max_size / max(h, w)
            frame = cv2.resize(frame, (int(w * scale), int(h * scale)))

        wire_count, output_img = self.detector.analyze(frame)
        
        # Update Status Label
        if wire_count.isdigit():
            self.lbl_result.config(text=f"Wires: {wire_count}", fg="#3498db")
        else:
            self.lbl_result.config(text=wire_count, fg="white")

        # Convert to PhotoImage
        img_rgb = cv2.cvtColor(output_img, cv2.COLOR_BGR2RGB)
        img_pil = Image.fromarray(img_rgb)
        img_tk = ImageTk.PhotoImage(image=img_pil)
        
        self.lbl_image.img_tk = img_tk # Keep reference
        self.lbl_image.config(image=img_tk)

if __name__ == "__main__":
    root = tk.Tk()
    app = WireApp(root)
    root.mainloop()
