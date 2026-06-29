import cv2
from deepface import DeepFace
import time

# Kamerayı başlat (0 varsayılan kameradır)
cap = cv2.VideoCapture(0)

print("Kamera açılıyor... Çıkmak için 'q' tuşuna basın.")
print("NOT: İlk çalıştırmada DeepFace yüz ve duygu modellerini (yaklaşık 15-20 MB) indireceği için açılması birkaç saniye sürebilir.")

# FPS ve Zamanlama değişkenleri
pTime = 0
frame_count = 0

# Başlangıç değerleri
current_emotion = "Analiz ediliyor..."
current_score = 0

# Kasıntıyı önlemek için her karede (frame) değil, örneğin her 15 karede 1 duygu analizi yapacağız.
# Çünkü Derin Öğrenme modelleri çalışırken CPU/GPU'yu zorlar ve FPS'i çok düşürür.
analyze_frequency = 15 

while cap.isOpened():
    success, frame = cap.read()
    if not success:
        print("Kameradan görüntü okunamadı.")
        break

    frame_count += 1
    
    # Sadece belirlediğimiz frekansta (örn. her 15 karede bir) analizi çalıştır
    if frame_count % analyze_frequency == 0:
        try:
            # DeepFace ile kareyi (frame) analiz et.
            # Sadece duygu ('emotion') tespiti yapmasını istiyoruz.
            # enforce_detection=False -> Yüz tam net görülmese bile kodun çökmesini engeller.
            result = DeepFace.analyze(frame, actions=['emotion'], enforce_detection=False)
            
            # DeepFace birden fazla yüz bulursa sonuçları bir liste olarak döndürür
            # Biz sadece kameradaki ilk (ana) yüzü alıyoruz
            if isinstance(result, list):
                result = result[0]
                
            # En yüksek orana sahip duyguyu al (Örn: 'happy', 'sad', 'angry', 'neutral')
            dominant_emotion = result['dominant_emotion']
            # Bu duygunun güven skorunu (yüzde kaç emin olduğunu) al
            score = result['emotion'][dominant_emotion]
            
            # Ekrana yazdırmak için değişkenleri güncelle
            current_emotion = dominant_emotion
            current_score = score
            
        except Exception as e:
            # Eğer yüz bulamazsa veya başka bir hata olursa çökmek yerine mevcut duyguyu koru
            pass

    # FPS (Saniyedeki Kare Sayısı) Hesaplama
    cTime = time.time()
    fps = 1 / (cTime - pTime) if pTime != 0 else 0
    pTime = cTime
    
    # 1. Ekrana FPS'i yazdır (Sol üst köşe)
    cv2.putText(frame, f'FPS: {int(fps)}', (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 0), 2)
    
    # 2. Ekrana Duyguyu ve Oranını Yazdır (Örn: "Mood: Happy (98%)")
    text = f"Mood: {current_emotion.capitalize()} ({int(current_score)}%)"
    
    # Duyguya göre yazının rengini değiştirelim (Daha şık ve dinamik durması için)
    # OpenCV'de renkler BGR (Blue, Green, Red) formatındadır.
    color = (255, 255, 255) # Varsayılan: Beyaz
    if current_emotion == 'happy':
        color = (0, 255, 0) # Yeşil
    elif current_emotion == 'sad':
        color = (255, 0, 0) # Mavi
    elif current_emotion == 'angry':
        color = (0, 0, 255) # Kırmızı
    elif current_emotion == 'surprise':
        color = (0, 255, 255) # Sarı
        
    cv2.putText(frame, text, (20, 90), cv2.FONT_HERSHEY_SIMPLEX, 1.2, color, 3)

    # Görüntüyü ekrana yansıt
    cv2.imshow('AI Mood Playlist - Step 2: Emotion Recognition', frame)

    # 'q' tuşuna basıldığında çık
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# Kapanış ve temizlik
cap.release()
cv2.destroyAllWindows()
