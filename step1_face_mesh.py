import cv2
import time
import urllib.request
import os
import numpy as np

import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

# 1. Model dosyasını indir (Eğer yoksa)
model_path = 'face_landmarker.task'
model_url = 'https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task'

if not os.path.exists(model_path):
    print("MediaPipe model dosyası indiriliyor (Lütfen bekleyin)...")
    urllib.request.urlretrieve(model_url, model_path)
    print("Model indirildi!")

# 2. Face Landmarker (Tasks API) ayarları
base_options = python.BaseOptions(model_asset_path=model_path)
options = vision.FaceLandmarkerOptions(
    base_options=base_options,
    output_face_blendshapes=True,
    output_facial_transformation_matrixes=True,
    num_faces=1
)

try:
    detector = vision.FaceLandmarker.create_from_options(options)
except Exception as e:
    print(f"Hata oluştu: {e}")
    exit(1)

# 3. Kamera başlatma
cap = cv2.VideoCapture(0)
pTime = 0

print("Kamera açılıyor... Çıkmak için 'q' tuşuna basın.")

while cap.isOpened():
    success, frame = cap.read()
    if not success:
        print("Kameradan görüntü alınamadı.")
        break

    # OpenCV Görüntüsünü MediaPipe formatına çevir
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)

    # Yüz tespiti yap
    detection_result = detector.detect(mp_image)

    # Sonuçları çiz
    if detection_result.face_landmarks:
        for face_landmarks in detection_result.face_landmarks:
            for landmark in face_landmarks:
                # Koordinatları piksel değerine çevir
                x = int(landmark.x * frame.shape[1])
                y = int(landmark.y * frame.shape[0])
                # Yüzdeki noktaları çiz
                cv2.circle(frame, (x, y), 1, (0, 255, 0), -1)

    # FPS hesaplama
    cTime = time.time()
    fps = 1 / (cTime - pTime) if pTime != 0 else 0
    pTime = cTime
    
    cv2.putText(frame, f'FPS: {int(fps)}', (20, 70), cv2.FONT_HERSHEY_PLAIN, 2, (0, 255, 0), 2)

    # Ekrana yansıt
    cv2.imshow('AI Mood Playlist - Step 1: Face Mesh', frame)

    if cv2.waitKey(5) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
