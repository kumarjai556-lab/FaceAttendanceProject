import cv2
import csv
from datetime import datetime
from pathlib import Path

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

# CSV file header create pannum
csv_file = Path("attendance.csv")
if not csv_file.exists():
    with open(csv_file, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["ID", "Name", "Date", "Time"])

marked_today = set()

def mark_attendance(uid, name):
    today = datetime.now().strftime("%Y-%m-%d")
    if (uid, today) not in marked_today:
        now_time = datetime.now().strftime("%H:%M:%S")
        with open(csv_file, "a", newline="") as f:
            writer = csv.writer(f)
            writer.writerow([uid, name, today, now_time])
        marked_today.add((uid, today))
        print(f"Attendance marked: {name} at {now_time}")

cam = cv2.VideoCapture(0)
print("Live Attendance started! Press 'Q' to quit.")

while True:
    ret, frame = cam.read()
    if not ret:
        break
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, 1.2, 5)

    for (x, y, w, h) in faces:
        uid, confidence = recognizer.predict(gray[y:y+h, x:x+w])

        # Confidence < 65-na accurate match
        if confidence < 65:
            name = names.get(uid, f"User {uid}")
            label = f"{name} ({round(100 - confidence)}%)"
            color = (0, 255, 0)
            mark_attendance(uid, name)
        else:
            label = "Unknown"
            color = (0, 0, 255)

        cv2.rectangle(frame, (x, y), (x+w, y+h), color, 2)
        cv2.putText(frame, label, (x, y-10), cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)

    cv2.imshow("Face Recognition Attendance - Press Q to Quit", frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cam.release()
cv2.destroyAllWindows()