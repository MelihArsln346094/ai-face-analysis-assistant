# 👁️ Yapay Zeka & Bilgisayarlı Görü ile Yüz ve Göz Analizi (AI Mood Playlist & Eye Controller)

Bu proje, bilgisayarlı görü (Computer Vision) ve makine öğrenmesi (Machine Learning) tekniklerini kullanarak yüz tespiti, duygu analizi, sesli asistan entegrasyonu, kişiselleştirilmiş model eğitimi ve göz hareketleriyle tarayıcı kontrolü gerçekleştiren **7 adımdan oluşan** kapsamlı bir uygulamadır.

Proje, temel düzeyde yüz noktalarını çizdirmekten başlayıp, kendi mimiklerimizle veri toplayarak eğittiğimiz özel bir yapay zeka modeliyle gerçek zamanlı asistan geliştirmeye ve göz kırpma hareketleriyle web tarayıcısını kontrol etmeye kadar uzanır.

---

## 🚀 Proje Adımları (Adım Adım Yol Haritası)

Proje, konunun daha iyi anlaşılması ve modüler geliştirme yapılması amacıyla 7 farklı aşamaya bölünmüştür:

### 📍 [Adım 1: Face Mesh (Yüz Ağı)](file:///c:/Users/nazme/OneDrive/Masaüstü/GİTHUB_Proje/YapayZekaCOMPUTERvısıonPROJECT_FACE/step1_face_mesh.py)
*   **Açıklama:** Google **MediaPipe Tasks API** kullanarak yüz üzerinde 478 adet 3 boyutlu landmark noktasını gerçek zamanlı tespit eder.
*   **Detay:** Gerekli olan `face_landmarker.task` model dosyası eğer dizinde yoksa Google sunucularından otomatik olarak indirilir. Tespit edilen noktalar OpenCV ile kamera görüntüsü üzerine yeşil noktalar olarak çizilir.

### 📍 [Adım 2: Duygu Tanımlama (Emotion Recognition)](file:///c:/Users/nazme/OneDrive/Masaüstü/GİTHUB_Proje/YapayZekaCOMPUTERvısıonPROJECT_FACE/step2_emotion.py)
*   **Açıklama:** Derin öğrenme tabanlı **DeepFace** kütüphanesini kullanarak kameradaki yüzün anlık duygu durumunu (Mutlu, Üzgün, Kızgın, Nötr vb.) analiz eder.
*   **Detay:** Performans kaybını ve kasmaları önlemek amacıyla duygu analizi her karede değil, her 15 karede bir yapılır. Tespit edilen duygu durumuna göre ekrandaki metin rengi dinamik olarak değişir.

### 📍 [Adım 3: Müzik Önerisi & Sesli Asistan (Music & TTS)](file:///c:/Users/nazme/OneDrive/Masaüstü/GİTHUB_Proje/YapayZekaCOMPUTERvısıonPROJECT_FACE/step3_music_recommendation.py)
*   **Açıklama:** Duygu analizi sonuçlarına göre kullanıcının moduna uygun Spotify/YouTube çalma listeleri önerir.
*   **Detay:** Çakışmaları ve FPS düşüşlerini önlemek için **pyttsx3** ile asenkron (Threading kullanılarak arka planda) sesli konuşma gerçekleştirilir. Kullanıcı klavyeden `y` (Evet) veya `n` (Hayır) tuşlarına basarak müziğin tarayıcıda otomatik açılmasını onaylayabilir.

### 📍 [Adım 4: Veri Toplama Aracı (Data Collection)](file:///c:/Users/nazme/OneDrive/Masaüstü/GİTHUB_Proje/YapayZekaCOMPUTERvısıonPROJECT_FACE/step4_data_collection.py)
*   **Açıklama:** Kendi özel duygu sınıflandırma modelimizi eğitmek amacıyla yüz özelliklerini kaydeden bir araçtır.
*   **Detay:** Kullanıcı klavyeden bir duygu seçer (`h`: happy, `s`: sad, `a`: angry, `n`: neutral) ve yüzünü bu mimiğe getirerek `c` tuşuna basılı tutar. Yüzün boyutu veya kameraya yakınlığından etkilenmemek için tüm yüz noktalarının koordinatları **burun ucu (Index 1)** referans noktasına göre bağıl (relative) olarak hesaplanır ve `face_dataset.csv` dosyasına yazılır.

### 📍 [Adım 5: Model Eğitme (Train Model)](file:///c:/Users/nazme/OneDrive/Masaüstü/GİTHUB_Proje/YapayZekaCOMPUTERvısıonPROJECT_FACE/step5_train_model.py)
*   **Açıklama:** Toplanan bağıl yüz noktası verileriyle Scikit-Learn kütüphanesindeki **Random Forest Classifier (Rastgele Orman Sınıflandırıcısı)** algoritmasını eğitir.
*   **Detay:** Verileri %80 eğitim ve %20 test olacak şekilde böler. Eğitilen modelin isabetlilik oranını (Accuracy) ve detaylı sınıflandırma raporunu (F1-score, Precision, Recall) yazdırır. Modeli daha sonra kullanabilmek için `my_emotion_model.pkl` olarak diske kaydeder.

### 📍 [Adım 6: Kişiselleştirilmiş Yapay Zeka Asistanı](file:///c:/Users/nazme/OneDrive/Masaüstü/GİTHUB_Proje/YapayZekaCOMPUTERvısıonPROJECT_FACE/step6_custom_music_assistant.py)
*   **Açıklama:** 5. adımda eğittiğimiz `.pkl` uzantılı makine öğrenmesi modelini yükleyerek tamamen kişiselleştirilmiş, gerçek zamanlı bir duygu asistanı çalıştırır.
*   **Detay:** Yüz mimiklerini analiz etmenin yanı sıra **Göz Açıklık Oranı (EAR - Eye Aspect Ratio)** kontrolü yapar. Eğer kullanıcı gözlerini kapatırsa (EAR < 0.20), duygu analizini duraklatıp özel bir rahatlatıcı video/müzik açar.

### 📍 [Adım 7: Göz Kontrollü Video Oynatıcı (Eye Controller)](file:///c:/Users/nazme/OneDrive/Masaüstü/GİTHUB_Proje/YapayZekaCOMPUTERvısıonPROJECT_FACE/step7_eye_controller.py)
*   **Açıklama:** Duygu analizini devreden çıkararak tamamen göz durumuna odaklanan hafif ve hızlı bir göz takip/kontrol sistemidir.
*   **Detay:** Gözlerinizi kapatıp belirli bir süre tuttuğunuzda (yarım saniyeden uzun) tarayıcıda bir video açar. Gözlerinizi tekrar açtığınızda ise **PyAutoGUI** kütüphanesini kullanarak bilgisayara `CTRL + W` kısayolunu gönderir ve açılan tarayıcı sekmesini otomatik olarak kapatır.

---

## 🛠️ Kurulum ve Gerekli Kütüphaneler

Projenin sorunsuz çalışabilmesi için Python 3.8+ sürümü önerilir. İhtiyaç duyulan tüm kütüphaneleri yüklemek için aşağıdaki adımları takip edebilirsiniz:

1.  **Sanal Ortam (Virtual Environment) Oluşturma ve Aktifleştirme (Önerilir):**
    ```bash
    # Sanal ortam oluşturma
    python -m venv .venv

    # Windows için aktifleştirme:
    .venv\Scripts\activate

    # macOS/Linux için aktifleştirme:
    source .venv/bin/activate
    ```

2.  **Gerekli Paketlerin Yüklenmesi:**
    ```bash
    pip install opencv-python mediapipe deepface pyttsx3 pyautogui pandas scikit-learn numpy
    ```

---

## 💡 Temel Algoritma ve Matematiksel Yaklaşımlar

### 1. Bağıl Koordinasyon Sistemi (Normalizasyon)
Yüzün kameraya olan mesafesi (yakınlaşıp uzaklaşma) koordinatların piksel cinsinden değerlerini değiştirir. Modelimizin bundan etkilenmemesi için veri toplarken (Adım 4) her landmark noktasının koordinatı, burun ucunun koordinatından çıkarılır:
$$\text{Rel\_}x_i = x_i - x_{\text{burun}}$$
$$\text{Rel\_}y_i = y_i - y_{\text{burun}}$$
Böylece yüz kameraya ne kadar yakın veya uzak olursa olsun mimik şekli korunduğu için model doğru tahmin yapmaya devam eder.

### 2. Göz Açıklık Oranı (EAR - Eye Aspect Ratio)
Göz kapaklarının açık veya kapalı olma durumu, gözün dikey ve yatay noktaları arasındaki uzaklıkların oranlanmasıyla hesaplanır:
$$EAR = \frac{||p_2 - p_6|| + ||p_3 - p_5||}{2 \cdot ||p_1 - p_4||}$$
*   **Yatay Noktalar:** Sol göz için (33, 133), Sağ göz için (362, 263)
*   **Dikey Noktalar:** Sol göz için (159, 145), Sağ göz için (386, 374)
*   EAR değeri `0.20` eşiğinin altına indiğinde gözler kapalı kabul edilir.

---

## 🧑‍💻 Nasıl Kullanılır?

1.  **Duygu Ağı Testi:** `python step1_face_mesh.py` çalıştırarak yüz noktalarının düzgün algılanıp algılanmadığını görün.
2.  **Hazır Model Testi:** `python step3_music_recommendation.py` çalıştırarak DeepFace'in hazır modelleriyle duygu tespiti ve çalma listesi yönlendirmesini deneyin.
3.  **Kendi Veri Setinizi Toplayın:** `python step4_data_collection.py` çalıştırın. Ekranda belirtilen tuşlarla duygu seçin ve `c` tuşuna basarak her bir mimik için en az 300-400 kare veri kaydedin.
4.  **Modelinizi Eğitin:** `python step5_train_model.py` dosyasını çalıştırarak verilerinizi eğitin ve başarı oranını kontrol edin. Eğitim sonrasında `my_emotion_model.pkl` dosyası oluşturulacaktır.
5.  **Kişisel Asistanı Deneyin:** `python step6_custom_music_assistant.py` dosyasını çalıştırarak kendi eğittiğiniz yapay zekanın performansını test edin.
6.  **Göz Kontrolü Deneyimi:** `python step7_eye_controller.py` dosyasını çalıştırarak gözlerinizi kapatıp açarak tarayıcı sekmesini yönetmeyi deneyimleyin.

---

## 📂 Git & Paylaşım Kuralları (`.gitignore`)

GitHub'a yükleme yaparken gereksiz kalabalık yapacak sanal ortam dosyaları, otomatik indirilen büyük MediaPipe model dosyaları (`face_landmarker.task`) ve sizin yerel olarak topladığınız kişisel veri setleri ile modeller repository'e yüklenmemelidir. Bunun için projede kapsamlı bir `.gitignore` dosyası oluşturulmuştur.
