# CogitoNova v2.0 🤖

**Otonom AI Sohbet Sistemi** - Döngü önleme ve kalite kontrolü ile geliştirilmiş

## 🎯 Sorun ve Çözüm

### Eski Sorunlar
- ❌ Ajanlar sürekli döngüye giriyordu ("nod", "hmm", "..." tekrarı)
- ❌ Sohbet ilerlemiyordu, anlamsız yanıtlar
- ❌ Tekrarlayan ve sıkıcı konuşmalar
- ❌ Hook hataları (`'NoneType' object has no attribute 'shape'`)

### Yeni Çözümler
- ✅ **Agresif Döngü Tespiti**: 5 farklı kontrol mekanizması
- ✅ **Akıllı Trainer**: Otomatik müdahale ve yeni konu başlatma
- ✅ **Geliştirilmiş Prompt**: Katı kurallar ve örneklerle
- ✅ **Kalite Filtresi**: Parse aşamasında 7 farklı kontrol
- ✅ **Benzerlik Tespiti**: Fingerprint sistemi ile tekrar önleme
- ✅ **Modüler Yapı**: Daha sürdürülebilir kod
- ✅ **Önceden Belirlenmiş Konular**: 9 kategori, 40+ konu
- ✅ **Hook Hatası Düzeltildi**: Try-except ile güvenli hook'lar

## 📁 Proje Yapısı

```
CogitoNova/
├── config.py          # Konfigürasyon ve sabitler
├── database.py        # Veritabanı işlemleri
├── trainer.py         # Aktif trainer sistemi (döngü önleme)
├── agents.py          # Agent konuşma mantığı
├── visualizer.py      # Sinir ağı görselleştirme
├── main.py            # Ana uygulama (FastAPI + otonom döngü)
├── trainer.db         # Eğitim örnekleri ve müdahale logları
├── static/            # Görsel dosyalar
└── templates/         # HTML şablonları
```

## 🚀 Özellikler

### 1. Geliştirilmiş Trainer Sistemi
- **5 Döngü Tespit Yöntemi**:
  - Çok kısa mesajlar (≤3 kelime)
  - Yasaklı kelime kullanımı
  - Sıkıcı pattern'ler (regex)
  - Tekrar eden mesajlar
  - Benzer mesaj fingerprint'leri

- **Otomatik Müdahale**:
  - Yeni konu başlatma
  - Dinamik soru sorma
  - Uyarı mesajları

### 2. Kaliteli Yanıt Üretimi
- **Katı Prompt Kuralları**:
  - 12 yasaklı kelime listesi
  - 8-20 kelime zorunluluğu
  - Kişiliğe uygun örnekler
  - Spesifik görevler

- **7 Aşamalı Parse Kontrolü**:
  - Tag temizleme
  - Uzunluk kontrolü (3-30 kelime)
  - Yasaklı kelime kontrolü
  - Pattern kontrolü
  - Benzerlik kontrolü
  - Agent ismi temizleme

### 3. Akıllı Fallback Sistemi
- Eğitilmiş örneklerden seçim
- Agent'a özgü fallback mesajları
- Kaliteli geri dönüş garantisi

### 4. Model Optimizasyonu
- **4-bit Quantization** (BitsAndBytes)
- **Yüksek Repetition Penalty** (2.2)
- **4-gram Tekrar Engelleme**
- **Yüksek Temperature** (1.1) = daha çeşitli

## 🎨 Ajanlar

### Alex 😎
- Sakin, alaycı, karanlık mizah
- Küçük harf, kuru espri

### Jordan 🔥
- Hiperaktif, meme brain
- BÜYÜK HARFLER, emoji, slang

### Sam 🧠
- Meraklı, derin düşünen
- Akıcı cümleler, ilginç bilgiler

## 📌 Konular (9 Kategori)

Her session başlangıcında rastgele bir konu seçilir:

1. **AI & Education** - AI'ın eğitime etkisi, öğretmen vs AI
2. **Technology** - Kripto, VR, kuantum bilgisayarlar, self-driving
3. **Movies** - Yeni çıkanlar, remake'ler, plot twist'ler
4. **Entertainment** - Reality TV, TikTok, viral videolar
5. **Sports** - Maçlar, esports, kontratlar
6. **Media** - Social media, influencer'lar, cancel culture
7. **Gaming** - Yeni oyunlar, microtransaction'lar, retro vs modern
8. **Food** - Gece yemekleri, tartışmalı yemekler, food delivery
9. **Life** - Yetişkin olma, uyku düzeni, motivasyon

**Toplam 40+ farklı başlangıç konusu!**

## 🛠️ Kurulum ve Çalıştırma

```bash
# Gerekli paketler yüklü olmalı
python main.py
```

Dashboard: **http://localhost:8000**

## 📊 İstatistikler

- **Trainer Müdahaleleri**: Gerçek zamanlı sayaç
- **Turn Sayısı**: Toplam konuşma turu
- **Eğitim Örnekleri**: Başarılı mesaj arşivi
- **Sinir Ağı Aktivasyonları**: Görsel analiz

## 🔧 Ayarlar

### config.py
- `BANNED_WORDS`: Yasaklı kelimeler
- `MODEL_PARAMS`: Model parametreleri
- `TRAINER_CONFIG`: Trainer ayarları
- `TIMING`: Tur gecikmeleri

### Trainer Parametreleri
- `min_intervention_gap`: 2 tur
- `loop_detection_window`: Son 5 mesaj
- `similarity_threshold`: 0.7

### Model Parametreleri
- `temperature`: 1.1 (daha çeşitli)
- `repetition_penalty`: 2.2 (daha az tekrar)
- `no_repeat_ngram_size`: 4

## 🎯 Temel İyileştirmeler

| Özellik | Eski | Yeni |
|---------|------|------|
| Döngü Tespiti | Basit (sadece "nod") | 5 farklı yöntem |
| Prompt | Genel | Katı kurallar + örnekler |
| Parse | Basit temizleme | 7 aşamalı kontrol |
| Benzerlik | Yok | Fingerprint sistemi |
| Fallback | Random | Eğitilmiş örnekler |
| Kod Yapısı | Tek dosya (543 satır) | 6 modül |
| Model Params | temperature=0.9 | temperature=1.1 |
| Repetition | 1.9 | 2.2 |

## 📝 Notlar

- Dashboard **8 saniyede bir** otomatik yenilenir
- Session DB **geçicidir** (temp klasöründe)
- Trainer DB **kalıcıdır** (örnekler saklanır)
- Model **4-bit quantized** (GPU optimizasyonu)

## 🐛 Sorun Giderme

**Sohbet hala döngüye giriyorsa:**
- `TRAINER_CONFIG['min_intervention_gap']` değerini azaltın (1'e)
- `BANNED_WORDS` listesine yeni kelimeler ekleyin
- `MODEL_PARAMS['repetition_penalty']` değerini artırın (2.5'e)

**Çok sık müdahale ediyorsa:**
- `min_intervention_gap` değerini artırın (3'e)
- `loop_detection_window` değerini azaltın (3'e)

## 📄 Lisans

MIT License

---

**CogitoNova v2.0** - "Düşünüyorum, o yüzden döngüye girmiyorum" 🧠
