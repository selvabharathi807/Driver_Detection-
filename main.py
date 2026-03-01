import cv2
import time
import pygame
import numpy as np
import csv
import os
import threading
import tkinter as tk
from tkinter import messagebox

# ---------- AUDIO ----------
pygame.mixer.init()
pygame.mixer.music.load("faah.mp3")

def play_faah():
    pygame.mixer.music.stop()
    pygame.mixer.music.play()

# ---------- LOGGING ----------
USER_FILE = "users.csv"
EVENT_FILE = "events.csv"

def log_user(name, phone):
    phone_clean = "".join(ch for ch in phone if ch.isdigit() or ch == "+")
    new_file = not os.path.exists(USER_FILE)
    with open(USER_FILE, "a", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        if new_file:
            w.writerow(["timestamp", "name", "phone"])
        w.writerow([time.strftime("%Y-%m-%d %H:%M:%S"), name.strip(), phone_clean])

def log_event(name, phone, event="EYES_CLOSED"):
    phone_clean = "".join(ch for ch in phone if ch.isdigit() or ch == "+")
    new_file = not os.path.exists(EVENT_FILE)
    with open(EVENT_FILE, "a", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        if new_file:
            w.writerow(["timestamp", "name", "phone", "event"])
        w.writerow([time.strftime("%Y-%m-%d %H:%M:%S"), name.strip(), phone_clean, event])

# ---------- IMAGE HELPERS ----------
def apply_gamma(gray, gamma=1.6):
    inv = 1.0 / gamma
    table = np.array([((i / 255.0) ** inv) * 255 for i in range(256)], dtype=np.uint8)
    return cv2.LUT(gray, table)

# ---------- DETECTION THREAD ----------
class Detector:
    def __init__(self, update_status_cb, update_count_cb):
        self.update_status_cb = update_status_cb
        self.update_count_cb = update_count_cb
        self.running = False
        self.thread = None

        self.name = ""
        self.phone = ""
        self.event_count = 0

        # detection params (same as your working code)
        self.EYES_MISSING_FRAMES = 10
        self.COOLDOWN_SECONDS = 2.0
        self.FACE_SCALE = 1.05

        self.face_cascade = cv2.CascadeClassifier(
            cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
        )
        self.eye_cascade = cv2.CascadeClassifier(
            cv2.data.haarcascades + "haarcascade_eye_tree_eyeglasses.xml"
        )

    def start(self, name, phone):
        if self.running:
            return

        self.name = name.strip()
        self.phone = phone.strip()
        self.event_count = 0
        self.update_count_cb(self.event_count)

        log_user(self.name, self.phone)

        self.running = True
        self.thread = threading.Thread(target=self.loop, daemon=True)
        self.thread.start()

    def stop(self):
        self.running = False

    def loop(self):
        cap = cv2.VideoCapture(0)
        if not cap.isOpened():
            self.update_status_cb("ERROR: Webcam not opening")
            self.running = False
            return

        eyes_missing = 0
        last_alert = 0.0

        self.update_status_cb("Running...")

        while self.running:
            ret, frame = cap.read()
            if not ret:
                break

            frame = cv2.flip(frame, 1)
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            gray = cv2.equalizeHist(gray)
            gray = apply_gamma(gray, gamma=1.6)

            faces = self.face_cascade.detectMultiScale(
                gray, scaleFactor=self.FACE_SCALE, minNeighbors=5, minSize=(120, 120)
            )

            # overlays
            cv2.putText(frame, f"Driver: {self.name}", (20, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2)
            cv2.putText(frame, f"Faces: {len(faces)}", (20, 65),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 0), 2)

            if len(faces) > 0:
                faces = sorted(faces, key=lambda f: f[2]*f[3], reverse=True)
                x, y, w, h = faces[0]
                cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 0), 2)

                roi_gray = gray[y:y + h//2, x:x + w]
                roi_color = frame[y:y + h//2, x:x + w]

                eyes = self.eye_cascade.detectMultiScale(
                    roi_gray, scaleFactor=1.1, minNeighbors=3, minSize=(25, 25)
                )

                cv2.putText(frame, f"Eyes: {len(eyes)}", (20, 100),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 0), 2)

                for (ex, ey, ew, eh) in eyes[:2]:
                    cv2.rectangle(roi_color, (ex, ey), (ex+ew, ey+eh), (255, 255, 0), 2)

                if len(eyes) == 0:
                    eyes_missing += 1
                    self.update_status_cb(f"EYES LOST ({eyes_missing})")
                    cv2.putText(frame, f"EYES LOST: {eyes_missing}", (20, 135),
                                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
                else:
                    eyes_missing = 0
                    self.update_status_cb("EYES OK")
                    cv2.putText(frame, "EYES OK", (20, 135),
                                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 200, 0), 2)

                now = time.time()
                if eyes_missing >= self.EYES_MISSING_FRAMES and (now - last_alert) >= self.COOLDOWN_SECONDS:
                    cv2.putText(frame, "FAAAH INTERESTING!", (20, 190),
                                cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 0, 255), 3)
                    play_faah()
                    log_event(self.name, self.phone, "EYES_CLOSED")
                    self.event_count += 1
                    self.update_count_cb(self.event_count)

                    last_alert = now
                    eyes_missing = 0

            else:
                eyes_missing = 0
                self.update_status_cb("NO FACE")
                cv2.putText(frame, "NO FACE", (20, 135),
                            cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 255), 2)

            cv2.imshow("Eye Closure -> FAAH (Press Q to quit window)", frame)

            # If user closes the OpenCV window / presses Q there, stop detection
            if cv2.waitKey(1) & 0xFF in (ord('q'), ord('Q')):
                self.running = False
                break

        cap.release()
        cv2.destroyAllWindows()
        self.update_status_cb("Stopped.")

# ---------- GUI ----------
def run_gui():
    root = tk.Tk()
    root.title("Driver Drowsiness Monitor (Eye Closure)")

    status_var = tk.StringVar(value="Idle.")
    count_var = tk.StringVar(value="0")

    def update_status(text):
        # thread-safe UI update
        root.after(0, lambda: status_var.set(text))

    def update_count(n):
        root.after(0, lambda: count_var.set(str(n)))

    detector = Detector(update_status, update_count)

    tk.Label(root, text="Driver Name").grid(row=0, column=0, padx=8, pady=6, sticky="e")
    name_entry = tk.Entry(root, width=28)
    name_entry.grid(row=0, column=1, padx=8, pady=6)

    tk.Label(root, text="Phone Number").grid(row=1, column=0, padx=8, pady=6, sticky="e")
    phone_entry = tk.Entry(root, width=28)
    phone_entry.grid(row=1, column=1, padx=8, pady=6)

    tk.Label(root, text="Status").grid(row=2, column=0, padx=8, pady=6, sticky="e")
    tk.Label(root, textvariable=status_var, width=28, anchor="w").grid(row=2, column=1, padx=8, pady=6)

    tk.Label(root, text="FAAAH Count").grid(row=3, column=0, padx=8, pady=6, sticky="e")
    tk.Label(root, textvariable=count_var, width=28, anchor="w").grid(row=3, column=1, padx=8, pady=6)

    def on_start():
        name = name_entry.get().strip()
        phone = phone_entry.get().strip()

        if not name:
            messagebox.showerror("Missing", "Enter Driver Name")
            return
        if not phone:
            messagebox.showerror("Missing", "Enter Phone Number")
            return

        # Basic check: at least 8 digits
        digits = "".join(ch for ch in phone if ch.isdigit())
        if len(digits) < 8:
            messagebox.showerror("Invalid", "Phone number looks too short")
            return

        detector.start(name, phone)
        messagebox.showinfo("Started", "Detection started.\nCamera window will open.")

    def on_stop():
        detector.stop()
        messagebox.showinfo("Stopped", "Detection stopping...")

    start_btn = tk.Button(root, text="START", width=14, command=on_start)
    stop_btn = tk.Button(root, text="STOP", width=14, command=on_stop)
    start_btn.grid(row=4, column=0, padx=8, pady=12)
    stop_btn.grid(row=4, column=1, padx=8, pady=12, sticky="w")

    def on_close():
        detector.stop()
        root.destroy()

    root.protocol("WM_DELETE_WINDOW", on_close)
    root.mainloop()

if __name__ == "__main__":
    run_gui()