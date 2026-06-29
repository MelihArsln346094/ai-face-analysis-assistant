import cv2
import time
import csv
import os

import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

# 1. Model dosyasını yolunu belirt (Zaten 1. Adımda inmişti)
model_path = 'face_landmarker.task'

# Eğer 1. adımı atlarsan diye önlem olarak model indirici
if not os.path.exists(model_path):
    import urllib.request
    print("MediaPipe model dosyası indiriliyor...")
    urllib.request.urlretrieve('https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task', model_path)

# 2. Face Landmarker (Tasks API) ayarları
base_options = python.BaseOptions(model_asset_path=model_path)
options = vision.FaceLandmarkerOptions(
    base_options=base_options,
    output_face_blendshapes=False,
    output_facial_transformation_matrixes=False,
    num_faces=1
)
detector = vision.FaceLandmarker.create_from_options(options)

# Veri setini kaydedeceğimiz CSV dosyası
csv_file = 'face_dataset.csv'
current_emotion = 'neutral' # Varsayılan duygu

# Eğer dosya yoksa başlık (Header) satırını oluştur
if not os.path.exists(csv_file):
    with open(csv_file, mode='w', newline='') as f:
        writer = csv.writer(f)
        # Sütun başlıkları: Önce duygu etiketi, sonra 478 noktanın x ve y koordinatları
        headers = ['emotion']
        for i in range(478):
            headers.extend([f'x_{i}', f'y_{i}'])
        writer.writerow(headers)

cap = cv2.VideoCapture(0)

print("--- YÜZ VERİSİ TOPLAMA ARACI ---")
print("Kaydetmek istediğiniz duyguyu klavyeden seçin:")
print("'h' -> Happy (Mutlu)")
print("'s' -> Sad (Üzgün)")
print("'a' -> Angry (Kızgın)")
print("'n' -> Neutral (Nötr)")
print("\nSeçimi yaptıktan sonra yüzünüzü o mimik şekline getirin ve veriyi kaydetmek için 'c' (Capture) tuşuna basılı tutun.")
print("Çıkmak için 'q' tuşuna basın.")

while cap.isOpened():
    success, frame = cap.read()
    if not success:
        break

    # OpenCV Görüntüsünü MediaPipe formatına çevir
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)

    # Yüz tespiti yap
    detection_result = detector.detect(mp_image)

    if detection_result.face_landmarks:
        for face_landmarks in detection_result.face_landmarks:
            # Ekranda yüz noktalarını görelim
            for landmark in face_landmarks:
                x_px = int(landmark.x * frame.shape[1])
                y_px = int(landmark.y * frame.shape[0])
                cv2.circle(frame, (x_px, y_px), 1, (0, 255, 0), -1)

            # --- KLAVYE KONTROLLERİ ---
            key = cv2.waitKey(1) & 0xFF
            
            # Duygu seçimi (Sadece ekrandaki yazıyı değiştirir)
            if key == ord('h'): current_emotion = 'happy'
            elif key == ord('s'): current_emotion = 'sad'
            elif key == ord('a'): current_emotion = 'angry'
            elif key == ord('n'): current_emotion = 'neutral'
            
            # 'c' tuşuna basılı tutuluyorsa veriyi kaydet!
            if key == ord('c'):
                # 1. Burun ucunu (Index 1) referans noktamız olarak alıyoruz.
                nose_x = face_landmarks[1].x
                nose_y = face_landmarks[1].y
                
                row = [current_emotion]
                for landmark in face_landmarks:
                    # Referans noktasına göre göreceli (relative) konum
                    rel_x = landmark.x - nose_x
                    rel_y = landmark.y - nose_y
                    row.extend([rel_x, rel_y])
                
                # CSV'ye yaz
                with open(csv_file, mode='a', newline='') as f:
                    writer = csv.writer(f)
                    writer.writerow(row)
                
                # Ekranda kayıt yapıldığını göster
                cv2.putText(frame, "KAYDEDILIYOR...", (200, 150), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 3)

    # Bilgi Ekranı Çizimleri
    cv2.putText(frame, f"Secili Duygu: {current_emotion.upper()}", (20, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 0, 0), 2)
    cv2.putText(frame, "Duygu sec: h(appy) s(ad) a(ngry) n(eutral)", (20, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2)
    cv2.putText(frame, "Kaydetmek icin 'c' tusuna basili tut", (20, 120), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

    cv2.imshow('AI Mood Playlist - Step 4: Data Collection', frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()

# Kapattıktan sonra toplam veri sayısını göster
import pandas as pd
if os.path.exists(csv_file):
    df = pd.read_csv(csv_file)
    print("\n--- VERİ SETİ ÖZETİ ---")
    print("Her bir duygudan kaç adet veri toplandı:")
    print(df['emotion'].value_counts())
    print("\nNot: Makine Öğrenmesi için her duygudan en az 300-400 veri (satır) toplamanız önerilir.")
