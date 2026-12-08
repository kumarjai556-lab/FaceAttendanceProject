import cv2
import csv
import tkinter as tk
from tkinter import filedialog
from datetime import datetime
from pathlib import Path

# Trained model & Haar Cascade load pannum
recognizer = cv2.face.LBPHFaceRecognizer_create()
recognizer.read("trainer.yml")
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")

# names.txt-la irundhu ID & Name load pannum
names = {}
if Path("names.txt").exists():
    with open("names.txt", "r") as f:
        for line in f:
            if "," in line:
                uid, name = line.strip().split(",", 1)
                names[int(uid)] = name

# Photo file select panna dialog open pannum
root = tk.Tk()
root.withdraw()
photo_path = filedialog.askopenfilename(
    title="Select a Photo to Test",
    filetypes=[("Image Files", "*.jpg *.jpeg *.png *.bmp")]
)

if not photo_path:
    print("No photo selected.")
    exit()

img = cv2.imread(photo_path)
gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
faces = face_cascade.detectMultiScale(gray, 1.2, 5)

if len(faces) == 0:
    print("Indha photo-la face detect aagala!")
else:
    for (x, y, w, h) in faces:
        uid, confidence = recognizer.predict(gray[y:y+h, x:x+w])

        if confidence < 75:
            name = names.get(uid, f"User {uid}")
            label = f"{name} ({round(100 - confidence)}%)"
            color = (0, 255, 0)

            # Attendance CSV-layum mark pannum
            today = datetime.now().strftime("%Y-%m-%d")
            now_time = datetime.now().strftime("%H:%M:%S")
            with open("attendance.csv", "a", newline="") as f:
                csv.writer(f).writerow([uid, name, today, now_time])
            print(f"Recognized: {name} | Confidence: {round(100 - confidence)}% | Attendance Marked!")
        else:
            label = "Unknown"
            color = (0, 0, 255)
            print("Face detected, aana Unknown person!")

        cv2.rectangle(img, (x, y), (x+w, y+h), color, 3)
        cv2.putText(img, label, (x, y-10), cv2.FONT_HERSHEY_SIMPLEX, 0.9, color, 2)

# Periya photo-va irundha screen-ku fit aagura maari resize pannum
h, w = img.shape[:2]
if w > 800:
    scale = 800 / w
    img = cv2.resize(img, (int(w * scale), int(h * scale)))

cv2.imshow("Photo Face Recognition Result - Press any key to close", img)
cv2.waitKey(0)
cv2.destroyAllWindows()