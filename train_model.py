import cv2
import numpy as np
from pathlib import Path

recognizer = cv2.face.LBPHFaceRecognizer_create()
dataset_path = Path("dataset")

faces = []
ids = []

for img_path in dataset_path.glob("*.jpg"):
    # File name format: User.<id>.<count>.jpg
    user_id = int(img_path.stem.split(".")[1])
    img = cv2.imread(str(img_path), cv2.IMREAD_GRAYSCALE)
    faces.append(img)
    ids.append(user_id)

recognizer.train(faces, np.array(ids))
recognizer.save("trainer.yml")
print(f"Training complete! {len(faces)} faces trained and saved to trainer.yml.")