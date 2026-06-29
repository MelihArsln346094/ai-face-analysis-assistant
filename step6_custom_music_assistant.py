import cv2
import time
import webbrowser
import pyttsx3
import threading
import pickle
import pandas as pd
import os
import math

import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

# 1. KENDİ EĞİTTİĞİMİZ YAPAY ZEKA MODELİNİ YÜKLE
model_filename = 'my_emotion_model.pkl'
if not os.path.exists(model_filename):
    print("HATA: Model bulunamadı. Lütfen önce 5. Adımı tamamlayın.")
    exit()

with open(model_filename, 'rb') as f:
    emotion_model = pickle.load(f)

# 2. MediaPipe Face Landmarker Ayarları (Yüz Noktalarını Bulmak İçin)
mp_model_path = 'face_landmarker.task'
base_options = python.BaseOptions(model_asset_path=mp_model_path)
options = vision.FaceLandmarkerOptions(
    base_options=base_options,
    output_face_blendshapes=False,
    output_facial_transformation_matrixes=False,
    num_faces=1
)
detector = vision.FaceLandmarker.create_from_options(options)

# 3. Müzik ve Sesli Asistan (TTS) Ayarları
engine = pyttsx3.init()
engine.setProperty('rate', 160)

playlists = {
    'happy': 'https://www.youtube.com/watch?v=ZbZSe6N_BXs&list=PLrENz112H-e-fWlC2-W4lG7c_p5q_yY0B', 
    'sad': 'https://www.youtube.com/watch?v=kP_qA-w2y1Y&list=RDQMiH5Qk_eOqG8', 
    'angry': 'https://www.youtube.com/watch?v=1zxOa-hB51k&list=PL1B11DAEAA0CA85E8', 
    'neutral': 'https://www.youtube.com/watch?v=jfKfPfyJRdk' 
}

def speak(text):
    def run_speech():
        engine.say(text)
        engine.runAndWait()
    threading.Thread(target=run_speech, daemon=True).start()

def calculate_distance(p1, p2):
    return math.hypot(p1.x - p2.x, p1.y - p2.y)

def get_ear(landmarks):
    # Sol göz (MediaPipe indeksleri)
    left_v = calculate_distance(landmarks[159], landmarks[145])
    left_h = calculate_distance(landmarks[33], landmarks[133])
    ear_left = left_v / left_h if left_h > 0 else 0

    # Sağ göz
    right_v = calculate_distance(landmarks[386], landmarks[374])
    right_h = calculate_distance(landmarks[362], landmarks[263])
    ear_right = right_v / right_h if right_h > 0 else 0

    return (ear_left + ear_right) / 2.0

cap = cv2.VideoCapture(0)
current_emotion = "Analiz ediliyor..."

# Durum Değişkenleri
consecutive_emotion_count = 0
last_detected_emotion = None
suggestion_made = False

# Modelin beklediği sütun isimlerini bir kere oluşturalım (Hız için)
columns = []
for i in range(478):
    columns.extend([f'x_{i}', f'y_{i}'])

print("--- AI MOOD PLAYLIST (KİŞİSELLEŞTİRİLMİŞ YZ) ---")
print("Kamera açılıyor... Çıkmak için 'q' tuşuna basın.")

while cap.isOpened():
    success, frame = cap.read()
    if not success:
        break
        
    # Görüntüyü MediaPipe formatına çevir
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
    
    # 1. MediaPipe ile Yüzü Tespit Et
    detection_result = detector.detect(mp_image)
    
    if detection_result.face_landmarks and not suggestion_made:
        face_landmarks = detection_result.face_landmarks[0]
        
        # Ekranda ağ noktalarını görelim
        for landmark in face_landmarks:
            x_px = int(landmark.x * frame.shape[1])
            y_px = int(landmark.y * frame.shape[0])
            cv2.circle(frame, (x_px, y_px), 1, (0, 255, 0), -1)

        # ÖZEL İSTEK: Gözler Kapalı mı Kontrolü (Eye Aspect Ratio - EAR)
        ear = get_ear(face_landmarks)
        if ear < 0.20: # Gözler kapalı eşiği (0.20 altı kapalı kabul edilir)
            cv2.putText(frame, "Gozler Kapali! Ozel Video Aciliyor...", (20, 150), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 3)
            cv2.imshow('AI Mood Playlist - Kisisellestirilmis Asistan', frame)
            cv2.waitKey(1)
            
            print("ASİSTAN: Gözlerini kapattığını fark ettim, özel videoyu açıyorum!")
            speak("Özel videoyu açıyorum!")
            time.sleep(1)
            webbrowser.open("https://www.youtube.com/watch?v=PykZLy07v9s")
            
            time.sleep(5) # Arka arkaya sekmeler açmaması için 5 saniye uyut
            # Döngünün başına dön ve analiz değişkenlerini sıfırla
            consecutive_emotion_count = 0
            suggestion_made = False
            continue

        # 2. VERİYİ NORMALIZE ET (Eğitimde yaptığımız gibi burnu 0,0 kabul et)
        nose_x = face_landmarks[1].x
        nose_y = face_landmarks[1].y
        
        features = []
        for landmark in face_landmarks:
            rel_x = landmark.x - nose_x
            rel_y = landmark.y - nose_y
            features.extend([rel_x, rel_y])
            
        # Değerleri DataFrame'e dönüştür (Modelin anlayabilmesi için)
        features_df = pd.DataFrame([features], columns=columns)
        
        # 3. KENDİ MODELİMİZLE DUYGU TAHMİNİ YAP!
        prediction = emotion_model.predict(features_df)[0]
        
        # Anlık mimik değişimlerini göz ardı etmek için kontrol
        if prediction == last_detected_emotion:
            consecutive_emotion_count += 1
        else:
            consecutive_emotion_count = 0
            last_detected_emotion = prediction
            
        current_emotion = prediction
        
        # Model çok hızlı çalıştığı için üst üste 10 kere aynı duygu (yaklaşık 0.5 saniye) çıkarsa emin oluyoruz
        if consecutive_emotion_count >= 10:
            suggestion_made = True
            
            if current_emotion == 'happy':
                msg = "Çok mutlu görünüyorsun! Enerjini katlayacak neşeli bir şarkı açmamı ister misin?"
            elif current_emotion == 'sad':
                msg = "Biraz üzgün görünüyorsun. Keyfini yerine getirecek bir müzik açmamı ister misin?"
            elif current_emotion == 'angry':
                msg = "Gergin görünüyorsun. Seni rahatlatacak sakin bir müzik açmamı ister misin?"
            else: 
                msg = "Sakin ve odaklanmış görünüyorsun. Arka planda Lofi müzik açmamı ister misin?"
            
            print(f"ASİSTAN: {msg}")
            speak(msg)

    # --- EKRANA ÇİZİM İŞLEMLERİ ---
    if not suggestion_made:
        cv2.putText(frame, f"Senin Modelin -> Mood: {current_emotion.upper()}", (20, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)
    else:
        cv2.putText(frame, f"Duygu Tespit Edildi: {current_emotion.upper()}", (20, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 255), 2)
        cv2.putText(frame, "Muzik acilsin mi? (Y=Evet / N=Hayir)", (20, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)

    cv2.imshow('AI Mood Playlist - Kisisellestirilmis Asistan', frame)

    key = cv2.waitKey(1) & 0xFF
    if key == ord('q'):
        break
        
    # Kullanıcıdan Onay Alma
    if suggestion_made:
        if key == ord('y'):
            print("ASİSTAN: Harika, müziği tarayıcıda açıyorum!")
            speak("Harika, hemen açıyorum!")
            time.sleep(1) 
            url = playlists.get(current_emotion, playlists['neutral'])
            webbrowser.open(url)
            time.sleep(2)
            suggestion_made = False
            consecutive_emotion_count = 0
            current_emotion = "Analiz ediliyor..."
            
        elif key == ord('n'):
            print("ASİSTAN: Tamamdır, sessizlik bazen en iyisidir.")
            speak("Tamamdır, analize devam ediyorum.")
            suggestion_made = False
            consecutive_emotion_count = 0
            current_emotion = "Analiz ediliyor..."

cap.release()
cv2.destroyAllWindows()
