# Dönem Projesi Raporu

**Ad Soyad:** Harun Tamer Karacan  
**GitHub deposu:** https://github.com/HarunTamer/yz-insaat-arac  
**Streamlit uygulama bağlantısı:** https://projesuretahminaraci-lsgg7ypg98s6sqgc39zcce.streamlit.app  
**Tamamlanan modüller:** maliyet, sure, sehim, hasar, zemin, enerji (örnek modül)

## Her modül için (tamamladığınız her modülde bu bölümü çoğaltın)

### Modül: maliyet

**1. Nihai model.** Seçilen algoritma: `Gradient Boosting + log hedef`. Parametreler: `n_estimators = 200`, `learning_rate = 0.05`, `max_depth = 3`, `subsample = 0.8`, `min_samples_leaf = 5`; ön işleme: `OneHotEncoder(handle_unknown='ignore') + StandardScaler`; hedef dönüşümü: `log (TransformedTargetRegressor)`; doğrulama: `KFold(5, shuffle=True, random_state=42)` (`n_egitim = 400`).

**2. Sonuçlar.** `meta.json` içindeki değerler:

| | Taban model | Seçilen model |
|---|---|---|
| Çapraz doğrulama ölçütü (R² ya da doğruluk) | -0.0064 | 0.9372 |
| MAE (regresyon) / duyarlılık (sıvılaşma) | 59.439.874 TL | 12.697.485 TL |

**3. Sınırlar.**
- Eğitim verisinde yer almayan uç değerlerde (örneğin çok büyük metrekare, çok yüksek kat sayısı veya veri seti dışındaki inşaat yıllarında) yapılan ekstrapolasyon tahminleri yanıltıcı olabilir.
- Model yalnızca alan, kat sayısı, inşaat yılı, zemin sınıfı ve şehir bilgilerini kullanır; malzeme birim fiyatlarındaki ani değişimler, zemin etüdü/temel detayları, işçilik koşulları veya ruhsat/şantiye kaynaklı ek giderler tahmin sapmasına yol açabilir.

**4. Yapay zekâ kullanımı.** Asistandan aldığım en değerli yardım, sağa çarpık maliyet hedefinde logaritmik hedef dönüşümü (`TransformedTargetRegressor`) ile Gradient Boosting hiperparametrelerini birlikte kurgulayıp çapraz doğrulama R² ve MAE skorlarını kıyaslamak oldu. Ağaç derinliği ve yaprak parametrelerinde ezber eğilimi oluştuğunda eğitim-doğrulama farkını ve `test_modul.py` çıktılarını kontrol ederek daha dengeli parametreleri kendim seçtim.

---

### Modül: sure

**1. Nihai model.** Seçilen algoritma: `Ridge`. Parametreler: `alpha = 1.0`; ön işleme: `OneHotEncoder(handle_unknown='ignore') + StandardScaler`; hedef dönüşümü: `yok`; doğrulama: `KFold(5, shuffle=True, random_state=42)` (`n_egitim = 400`).

**2. Sonuçlar.** `meta.json` içindeki değerler:

| | Taban model | Seçilen model |
|---|---|---|
| Çapraz doğrulama ölçütü (R² ya da doğruluk) | -0.0039 | 0.8816 |
| MAE (regresyon) / duyarlılık (sıvılaşma) | 6.04 ay | 1.85 ay |

**3. Sınırlar.**
- Eğitim verisinde bulunmayan yeni şehir veya zemin sınıfı değerlerinde tek başına sayısal/kategorik örüntüler yanıltıcı süre tahminleri üretebilir.
- Eğitim veri setindeki alan, kat sayısı veya yapım yılı aralıklarının dışındaki uç projelerde (örneğin çok yüksek katlı ya da çok büyük metrekareli yapılar) tahmin güvenilirliği düşer.
- Şantiye lojistiği, ruhsat gecikmeleri, hava koşulları, malzeme tedariki ve yüklenici kapasitesi gibi tablodaki girdilerde yer almayan saha etkenleri model tarafından dikkate alınmaz.

**4. Yapay zekâ kullanımı.** Asistan, aynı proje girdilerinin maliyetten farklı olarak yapım süresinde doğrusal (`Ridge`) bir yapıyla daha düşük hata verdiğini çapraz doğrulama karşılaştırmasıyla netleştirmeme yardımcı oldu. Karmaşık modellerin küçük veri setinde gereksiz ezber yapabildiğini fark ederek `Ridge (alpha = 1.0)` seçimini doğruladım.

---

### Modül: sehim

**1. Nihai model.** Seçilen algoritma: `Ridge + log hedef`. Parametreler: `alpha = 2.5`; ön işleme: `OneHotEncoder(handle_unknown='ignore') + StandardScaler`; hedef dönüşümü: `log (TransformedTargetRegressor)`; doğrulama: `KFold(5, shuffle=True, random_state=42)` (`n_egitim = 400`).

**2. Sonuçlar.** `meta.json` içindeki değerler:

| | Taban model | Seçilen model |
|---|---|---|
| Çapraz doğrulama ölçütü (R² ya da doğruluk) | -0.0018 | 0.9194 |
| MAE (regresyon) / duyarlılık (sıvılaşma) | 20.99 mm | 4.37 mm |

**3. Sınırlar.**
- Eğitim verisindeki malzeme, kesit tipi, açıklık, kesit boyutları ve yük aralıklarının dışında kalan uç değerlerde sehimi hatalı tahmin edebilir.
- Kiriş mesnet koşulları, süreklilik, malzeme kusurları veya dinamik/burulma etkileri gibi tabloda yer almayan fiziksel koşullar değiştiğinde model yanıltıcı sonuç verebilir.

**4. Yapay zekâ kullanımı.** Asistan, kiriş sehimindeki açıklık ve kesit yüksekliği kaynaklı üstel/çarpımsal ilişkiyi doğrusal modelde yakalayabilmek için log hedef dönüşümü ile Ridge düzenlileştirmesini birleştirme fikrini sundu. Farklı `alpha` değerlerini çapraz doğrulama hatası ve negatif tahmin kontrolüyle test ederek nihai modeli teyit ettim.

---

### Modül: hasar

**1. Nihai model.** Seçilen algoritma: `Lojistik regresyon`. Parametreler: `C = 5.0`, `class_weight = None`, `max_iter = 1000`; ön işleme: `OneHotEncoder(handle_unknown='ignore') + StandardScaler`; doğrulama: `StratifiedKFold(5, shuffle=True, random_state=42)` (`n_egitim = 400`).

**2. Sonuçlar.** `meta.json` içindeki değerler:

| | Taban model | Seçilen model |
|---|---|---|
| Çapraz doğrulama ölçütü (R² ya da doğruluk) | 0.3450 | 0.8600 |
| Bir sınıf doğruluğu (±1 sınıf) | 0.5925 | 0.9975 |

**3. Sınırlar.**
- Eğitim setindeki yapı türü, deprem bölgesi, yer ivmesi (`pga_g`) veya deformasyon aralıklarının dışındaki uç senaryolarda hasar sınıfı tahminleri yanıltıcı olabilir.
- Gözle görünmeyen iç yapısal hasarlar, malzeme işçiliği kusurları veya çatlak yoğunluğu ölçümündeki (`catl_yogunluk`) görüntü/ölçüm hataları modelin sınıf ayrımını bozabilir.
- Sınıf dağılımının dengesiz olduğu veya ara hasar seviyelerinin (0–4 arası) birbirine çok yakın değerler aldığı durumlarda tam sınıf tutturma (accuracy) yerine komşu sınıf sapmaları görülebilir.

**4. Yapay zekâ kullanımı.** Asistan, çok sınıflı (0–4) hasar sınıflandırmasında düzenlileştirme katsayısı (`C`) ve ağaç modelleri arasındaki ezber farkını karşılaştırarak `Lojistik Regresyon (C = 5.0)` yapısına ulaşmamı sağladı. Kod düzenlemesi sırasında aday sözlüğünde oluşan söz dizimi hatasını (fazla virgül) tespit edip düzelttim ve `test_modul.py` kontrollerini doğruladım.

---

### Modül: zemin

**1. Nihai model.** Seçilen algoritma: `Lojistik regresyon`. Parametreler: `C = 1.0`, `class_weight = 'balanced'`, `max_iter = 1000`; ön işleme: `OneHotEncoder(handle_unknown='ignore') + StandardScaler`; doğrulama: `GroupKFold(5) [sondaj_no]` (`n_egitim = 252`).

**2. Sonuçlar.** `meta.json` içindeki değerler:

| | Taban model | Seçilen model |
|---|---|---|
| Çapraz doğrulama ölçütü (R² ya da doğruluk) | 0.6508 | 0.8690 |
| MAE (regresyon) / duyarlılık (sıvılaşma) | 0.0000 | 0.8750 |

**3. Sınırlar.**
- Eğitim setindeki yaklaşık 300 satırlık sondaj verisinin ve yerel yeraltı suyu/ivme koşullarının dışına çıkan sahalarda veya uç derinlik, yeraltı su seviyesi (`gwt_m`) ve düzeltilmiş SPT (`N1_60`) değerlerinde tahminler güvenilir olmayabilir.
- Model yalnızca `PGA_g`, `derinlik_m`, `gwt_m`, `N1_60`, `ince_dane_yuzde` ve `sigma_v_eff_kPa` girdi sütunlarını kullanır; deprem süresi/frekans içeriği, tabaka süreksizliği veya ince danelerin plastisite özellikleri gibi saha detaylarını dikkate almadığı için sınır durumlarda yanıltabilir.

**4. Yapay zekâ kullanımı.** Asistan, sondaj bazlı `GroupKFold` yapısını bozmadan sınıf dengesizliğini gidermek için `class_weight='balanced'` parametresini önererek pozitif sınıftaki duyarlılığı (recall) 0.8750 seviyesine çıkarmama yardımcı oldu. `GroupKFold` skorlarını inceleyerek aşırı öğrenme olmadan en yüksek genelleme başarısını veren modeli seçtim.

---

### Modül: enerji (Örnek Modül)

**1. Nihai model.** Seçilen algoritma: `Lineer + log hedef`. Parametreler: ön işleme: `OneHotEncoder + StandardScaler`; hedef dönüşümü: `log`; `lineer_log_hedef = true`; doğrulama: `KFold(5, shuffle, random_state=42)` (`n_egitim = 160`; altyapı paketinde hazır örnek modüldür, puana sayılmaz).

**2. Sonuçlar.** `meta.json` içindeki değerler:

| | Taban model | Seçilen model |
|---|---|---|
| Çapraz doğrulama ölçütü (R² ya da doğruluk) | -0.0314 | 0.9799 |
| MAE (regresyon) / duyarlılık (sıvılaşma) | 97.16 kWh/m² | 13.44 kWh/m² |

**3. Sınırlar.**
- Eğitim verisi yalnızca 160 yapay bina içerir; gerçek binalarda hata büyük olabilir.
- Eğitim aralığının dışındaki değerlerde (örn. çok kalın yalıtım, çok yüksek kat sayısı) tahmin güvenilmezdir.
- Yalnızca tabloda yer alan özellikleri görür; kullanıcı davranışı ve bakım durumu gibi etkiler modelde yoktur.

**4. Yapay zekâ kullanımı.** Alt yapı paketinde hazır sunulan örnek enerji modülü, diğer modüllerin `Pipeline`, `meta.json` ve test sözleşmesini doğru yapılandırmak için referans olarak incelendi.

---

## Genel değerlendirme

Farklı inşaat mühendisliği problemlerini tek bir Streamlit uygulamasında toplamak, her problemin veri yapısına, hedef değişkenine ve doğrulama stratejisine uygun standart bir boru hattı (`Pipeline` ve `meta.json`) kurmanın önemini gösterdi. Aynı veri büyüklüğünde bile maliyet gibi doğrusal olmayan problemlerde Gradient Boosting ve log dönüşümünün, süre ve sehim gibi ilişkilerde ise düzenlileştirilmiş Ridge regresyonunun daha iyi genelleme sağladığını uygulamalı olarak gördüm. Sınıflandırma modüllerinde (`hasar` ve `zemin`) katmanlı (`StratifiedKFold`) ve grup bazlı (`GroupKFold`) doğrulama kullanmanın veri sızıntısını önlemek ve mühendislik açısından güvenilir sonuç üretmek için kritik olduğunu deneyimledim. Bu aracı gerçek bir mühendislik ofisinde kullanabilmek için yapay/simüle eğitim verileri yerine sahadan ve laboratuvardan doğrulanmış kapsamlı gerçek proje verileriyle yeniden eğitilmesi gerekir. Yönetmelik sınırları, güvenlik katsayıları, belirsizlik aralıkları ve giriş verisi geçerlilik uyarıları sisteme eklenmeli; uygulama nihai tasarım kararı yerine mühendise ön değerlendirme desteği sunacak biçimde konumlandırılmalıdır.
