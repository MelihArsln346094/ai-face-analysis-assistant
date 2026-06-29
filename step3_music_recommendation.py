import cv2
from deepface import DeepFace
import time
import webbrowser
import pyttsx3
import threading

# 1. Text-to-Speech (TTS) Motorunu Başlat
# Bu kütüphane bilgisayarın yerleşik ses sentezleyicisini kullanır (İnternet gerektirmez)
engine = pyttsx3.init()
# Sesin okuma hızını ayarlayalım (Normali bazen çok hızlı gelebiliyor)
engine.setProperty('rate', 160)

# 2. Duygulara Göre Çalınacak YouTube / Spotify Listeleri
playlists = {
    # Neşeli hissettiğinde hareketli müzikler
    'happy': 'https://www.youtube.com/watch?v=ZbZSe6N_BXs&list=PLrENz112H-e-fWlC2-W4lG7c_p5q_yY0B', 
    # Üzgün hissettiğinde modunu yükseltecek müzikler
    'sad': 'https://www.youtube.com/watch?v=kP_qA-w2y1Y&list=RDQMiH5Qk_eOqG8', 
    # Gergin/Kızgın hissettiğinde sakinleştirici klasik/doğa müzikleri
    'angry': 'https://www.youtube.com/watch?v=1zxOa-hB51k&list=PL1B11DAEAA0CA85E8', 
    # Nötr hissettiğinde çalışmaya odaklanmalık Lofi
    'neutral': 'https://www.youtube.com/watch?v=jfKfPfyJRdk' 
}

# 3. Asenkron (Arka Planda) Konuşma Fonksiyonu
# Eğer `engine.runAndWait()` komutunu ana döngüde çalıştırırsak, bilgisayar konuşurken
# video tamamen donar. Donmayı önlemek için konuşma işlemini ayrı bir "Thread" (İş Parçacığı) olarak başlatıyoruz.
def speak(text):
    def run_speech():
        engine.say(text)
        engine.runAndWait()
    threading.Thread(target=run_speech, daemon=True).start()

# Kamerayı başlat
cap = cv2.VideoCapture(0)

# Değişkenler
frame_count = 0
analyze_frequency = 15
current_emotion = "Analiz ediliyor..."
current_score = 0

# Durum (State) Yönetimi Değişkenleri
consecutive_emotion_count = 0
last_detected_emotion = None
suggestion_made = False # Asistan halihazırda bir öneri sundu mu? (Sürekli konuşmasını engellemek için)

print("Kamera açılıyor... Çıkmak için 'q' tuşuna basın.")
print("Duygunuz tespit edildiğinde klavyeden 'y' (Evet) veya 'n' (Hayır) tuşlarına basarak yanıt verebilirsiniz.")

while cap.isOpened():
    success, frame = cap.read()
    if not success:
        break
        
    frame_count += 1
    
    # EĞER HENÜZ BİR ÖNERİ YAPILMADIYSA DUYGU ANALİZİNE DEVAM ET
    if not suggestion_made and frame_count % analyze_frequency == 0:
        try:
            result = DeepFace.analyze(frame, actions=['emotion'], enforce_detection=False)
            if isinstance(result, list): result = result[0]
            
            dominant_emotion = result['dominant_emotion']
            current_score = result['emotion'][dominant_emotion]
            
            # Anlık hataları veya mimik değişimlerini önlemek için, 
            # aynı duygunun üst üste 3 kez (yaklaşık 1.5 saniye boyunca) aynı çıkmasını bekliyoruz.
            if dominant_emotion == last_detected_emotion:
                consecutive_emotion_count += 1
            else:
                consecutive_emotion_count = 0
                last_detected_emotion = dominant_emotion
                
            current_emotion = dominant_emotion
            
            # Üst üste 3 kez aynı duyguyu bulduk! (Eminiz)
            if consecutive_emotion_count >= 3:
                suggestion_made = True # Asistan moda girdi (Öneri yapıldı)
                
                # Duyguya göre sesli tepki oluştur
                if current_emotion == 'happy':
                    msg = "Çok mutlu görünüyorsun! Enerjini katlayacak neşeli bir şarkı açmamı ister misin?"
                elif current_emotion == 'sad':
                    msg = "Biraz üzgün görünüyorsun. Keyfini yerine getirecek bir müzik açmamı ister misin?"
                elif current_emotion == 'angry':
                    msg = "Gergin görünüyorsun. Seni rahatlatacak sakin bir müzik açmamı ister misin?"
                else: 
                    msg = "Sakin ve odaklanmış görünüyorsun. Arka planda Lofi müzik açmamı ister misin?"
                
                print(f"ASİSTAN: {msg}")
                speak(msg) # Sesi arka planda oynat
                
        except Exception as e:
            pass # Yüz bulunamazsa geç

    # --- EKRANA ÇİZİM İŞLEMLERİ ---
    
    if not suggestion_made:
        # NORMAL ANALİZ MODU (Sadece duyguyu yaz)
        text = f"Mood: {current_emotion.capitalize()} ({int(current_score)}%)"
        cv2.putText(frame, text, (20, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
    else:
        # ONAY BEKLEME MODU (Kullanıcıya soruyu sor)
        cv2.putText(frame, f"Duygu Tespit Edildi: {current_emotion.capitalize()}", (20, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 255), 2)
        cv2.putText(frame, "Muzik acilsin mi? (Y=Evet / N=Hayir)", (20, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)

    # Görüntüyü göster
    cv2.imshow('AI Mood Playlist - Step 3: Music & TTS', frame)

    # KLAVYE GİRDİLERİNİ (KEYBOARD INPUT) DİNLE
    key = cv2.waitKey(1) & 0xFF
    
    # 'q' ile programdan çıkış
    if key == ord('q'):
        break
        
    # Eğer asistan soruyu sorduysa, kullanıcının cevabını dinle
    if suggestion_made:
        if key == ord('y'): # YES (Evet) basıldıysa
            print("ASİSTAN: Harika, müziği tarayıcıda açıyorum!")
            speak("Harika, hemen açıyorum!")
            
            # 1 Saniye bekle (Sesin bitmesi için ufak bir boşluk)
            time.sleep(1) 
            
            # İlgili duyguyu listeden bul, bulamazsa 'neutral' olanı aç
            url = playlists.get(current_emotion, playlists['neutral'])
            webbrowser.open(url) # Varsayılan tarayıcıda yeni sekme açar
            
            # Programın amacına ulaştığını varsayıp döngüyü kırabiliriz 
            # veya analize devam etmesi için sistemi sıfırlayabiliriz.
            # Şimdilik tekrar başa sarması için değişkenleri sıfırlayalım:
            time.sleep(2)
            suggestion_made = False
            consecutive_emotion_count = 0
            current_emotion = "Analiz ediliyor..."
            
        elif key == ord('n'): # NO (Hayır) basıldıysa
            print("ASİSTAN: Tamamdır, sessizlik bazen en iyisidir. Analize devam ediyorum.")
            speak("Tamamdır, analize devam ediyorum.")
            
            # Sistemi sıfırla
            suggestion_made = False
            consecutive_emotion_count = 0
            current_emotion = "Analiz ediliyor..."

cap.release()
cv2.destroyAllWindows()
