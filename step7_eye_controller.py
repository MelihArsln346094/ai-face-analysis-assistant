import cv2
import time
import webbrowser
import math
import pyautogui
import os

import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

# 1. MediaPipe Face Landmarker Ayarları (Sadece Gözler İçin)
# Emotion analizini tamamen kaldırdığımız için çok daha hafif ve hızlı!
mp_model_path = 'face_landmarker.task'

base_options = python.BaseOptions(model_asset_path=mp_model_path)
options = vision.FaceLandmarkerOptions(
    base_options=base_options,
    output_face_blendshapes=False,
    output_facial_transformation_matrixes=False,
    num_faces=1
)
detector = vision.FaceLandmarker.create_from_options(options)

# İki nokta arasındaki mesafeyi hesaplayan matematiksel fonksiyon
def calculate_distance(p1, p2):
    return math.hypot(p1.x - p2.x, p1.y - p2.y)

# Göz açıklık oranını (Eye Aspect Ratio - EAR) hesaplayan fonksiyon
def get_ear(landmarks):
    # Sol göz (MediaPipe referans indeksleri)
    left_v = calculate_distance(landmarks[159], landmarks[145]) # Dikey
    left_h = calculate_distance(landmarks[33], landmarks[133])  # Yatay
    ear_left = left_v / left_h if left_h > 0 else 0

    # Sağ göz
    right_v = calculate_distance(landmarks[386], landmarks[374])
    right_h = calculate_distance(landmarks[362], landmarks[263])
    ear_right = right_v / right_h if right_h > 0 else 0

    return (ear_left + ear_right) / 2.0

cap = cv2.VideoCapture(0)

# Durum (State) Değişkenleri
video_is_playing = False
consecutive_closed_frames = 0
consecutive_open_frames = 0

# Eşik Değerleri
EAR_THRESHOLD = 0.20 # Eğer senin göz yapına göre zor algılarsa burayı 0.22 veya 0.18 yapabilirsin.
FRAMES_TO_WAIT = 5   # Normal göz kırpmayı "gözünü kapattı" sanmaması için yarım saniye bekletiyoruz.

print("--- GÖZ KONTROLLÜ VİDEO OYNATICI ---")
print("Gözlerinizi kapattığınızda video açılır, açtığınızda kapanır.")
print("Çıkmak için 'q' tuşuna basın.")

while cap.isOpened():
    success, frame = cap.read()
    if not success:
        break
        
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
    
    detection_result = detector.detect(mp_image)
    
    if detection_result.face_landmarks:
        face_landmarks = detection_result.face_landmarks[0]
        
        # Gözlerin açık/kapalı durumunu (EAR) hesapla
        ear = get_ear(face_landmarks)
        
        # Ekrana anlık oranı yazdır
        cv2.putText(frame, f"EAR Orani: {ear:.3f}", (20, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 0), 2)
        
        if ear < EAR_THRESHOLD:
            # --- GÖZLER KAPALI ---
            consecutive_closed_frames += 1
            consecutive_open_frames = 0
            cv2.putText(frame, "Durum: KAPALI", (20, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
            
            # Gözler yeterince uzun süre kapalı kaldıysa ve video zaten ÇALMIYORSA
            if consecutive_closed_frames >= FRAMES_TO_WAIT and not video_is_playing:
                print("Gözler kapandı! Video açılıyor...")
                cv2.putText(frame, "Video Aciliyor...", (20, 150), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 3)
                cv2.imshow('Eye Controller', frame)
                cv2.waitKey(1) # Ekrana yazının hemen düşmesi için
                
                # Tarayıcıyı aç
                webbrowser.open("https://www.youtube.com/watch?v=PykZLy07v9s")
                video_is_playing = True
                
                # Tarayıcının açılıp yüklenmesi için 3 saniye zaman tanı. 
                # Yoksa açılır açılmaz yanlışlıkla kapanabilir.
                time.sleep(3) 
                
        else:
            # --- GÖZLER AÇIK ---
            consecutive_open_frames += 1
            consecutive_closed_frames = 0
            cv2.putText(frame, "Durum: ACIK", (20, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
            
            # Gözler yeterince uzun süre açık kaldıysa ve video ÇALIYORSA
            if consecutive_open_frames >= FRAMES_TO_WAIT and video_is_playing:
                print("Gözler açıldı! Sekme kapatılıyor...")
                cv2.putText(frame, "Video Kapatiliyor...", (20, 150), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 3)
                cv2.imshow('Eye Controller', frame)
                cv2.waitKey(1)
                
                # SİHİR BURADA: Tarayıcı aktifken CTRL+W tuş kombinasyonunu gönderiyoruz!
                pyautogui.hotkey('ctrl', 'w')
                video_is_playing = False
                
                # Sekmenin kapanması için biraz zaman tanı
                time.sleep(1)

    cv2.imshow('Eye Controller', frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
