import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
import pickle
import os

# 1. Veri Setini Yükleme
csv_file = 'face_dataset.csv'

if not os.path.exists(csv_file):
    print(f"HATA: {csv_file} bulunamadı! Lütfen önce 'step4_data_collection.py' ile veri toplayın.")
    exit()

print("Veri seti yükleniyor ve hazırlanıyor...")
# Veriyi Pandas kütüphanesi ile oku
df = pd.read_csv(csv_file)

# Eksik veya hatalı veriler varsa temizle
df = df.dropna()

# 2. X (Özellikler/Features) ve y (Etiket/Label) Ayrımı
# 'emotion' sütunu (mutlu, üzgün vb.) bizim tahmin etmeye çalıştığımız Etiket'tir (y)
# Geriye kalan tüm x_0, y_0, x_1, y_1 vb. koordinatlar Özellikler'dir (X)
X = df.drop('emotion', axis=1)
y = df['emotion']

# 3. Eğitim ve Test Verisinin Ayrılması
# Verimizin %80'ini modelin öğrenmesi için (Train), %20'sini ise ne kadar iyi öğrendiğini 
# test etmek için (Test) ayırıyoruz.
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

print(f"Toplam Veri Sayısı: {len(df)}")
print(f"Eğitim için ayrılan: {len(X_train)}")
print(f"Test için ayrılan: {len(X_test)}")

# 4. Modeli Eğitme (Makine Öğrenmesi)
print("\nModel eğitiliyor... (Yüzlerce karar ağacı şu an senin mimiklerini öğreniyor)")
# Random Forest (Rastgele Orman) Algoritması, bu tarz çok sütunlu verilerde mükemmel çalışır
model = RandomForestClassifier(n_estimators=100, max_depth=None, random_state=42)
model.fit(X_train, y_train)

# 5. Test ve Değerlendirme
# Hiç görmediği X_test verilerini modele verip duyguları tahmin etmesini istiyoruz
y_pred = model.predict(X_test)

# Gerçek duygular (y_test) ile tahminleri (y_pred) karşılaştırıp başarı oranını buluyoruz
accuracy = accuracy_score(y_test, y_pred)

print("\n--- EĞİTİM SONUCU ---")
print(f"Model İsabetlilik Oranı (Accuracy): %{accuracy * 100:.2f}")

print("\nHer bir duygu için başarı oranları (Detaylı Rapor):")
print(classification_report(y_test, y_pred))

# 6. Eğitilmiş Modeli Kaydetme
# Modelin ne öğrendiğini her seferinde baştan hesaplamamak için bir dosyaya (.pkl) kaydediyoruz.
model_filename = 'my_emotion_model.pkl'
with open(model_filename, 'wb') as f:
    pickle.dump(model, f)

print(f"\n✅ BAŞARILI: Model '{model_filename}' olarak kaydedildi!")
print("Sıradaki adıma geçebiliriz.")
