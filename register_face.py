import cv2
import os

# Folders create pannum
os.makedirs("dataset", exist_ok=True)

face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
cam = cv2.VideoCapture(0)

user_id = input("Enter Numeric ID (e.g., 1): ")
user_name = input("Enter Name (e.g., Nisha): ")

# ID and Name mapping save pannum
with open("names.txt", "a") as f:
    f.write(f"{user_id},{user_name}\n")

print("Camera paathu konjam head turn pannunga... 30 photos capture aagum.")
count = 0

while True:
    ret, frame = cam.read()
    if not ret:
        break
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, 1.3, 5)

    for (x, y, w, h) in faces:
        count += 1
        cv2.imwrite(f"dataset/User.{user_id}.{count}.jpg", gray[y:y+h, x:x+w])
        cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 0), 2)
        cv2.putText(frame, f"Captured: {count}/30", (x, y-10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

    cv2.imshow("Register Face - Press Q to Quit", frame)
    if cv2.waitKey(100) & 0xFF == ord('q') or count >= 30:
        break

cam.release()
cv2.destroyAllWindows()
print(f"Done! {count} face samples saved for {user_name}.")