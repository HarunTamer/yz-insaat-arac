# -*- coding: utf-8 -*-
"""
HASAR MODÜLÜ — EĞİTİM BETİĞİ

Çalıştırma (depo klasöründen):   python modules/hasar/train.py
Üretir:                          modules/hasar/model/model.joblib ve meta.json
Sonra test edin:                  python tools/test_modul.py hasar
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # Depo kökünü içe aktarma yoluna ekle

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from core.yardimci import cv_olc, model_kaydet, taban_olc, veri_yukle

# ============================================================================
# PARAMETRELER — değiştirebileceğiniz tüm ayarlar burada toplanmıştır.
# Sayıları değiştirip dosyayı yeniden çalıştırın; kodun geri kalanına dokunmanız gerekmez.
# ============================================================================
PARAMETRELER = {
    "lojistik_regresyon": {
        "C": 5.0,                 # Çok sınıflı doğrusal ayrımda en yüksek CV Accuracy veren değer
        "class_weight": None,     # Sınıf dengesizliği için örn. "balanced" veya None
        "max_iter": 1000,         # Yakınsama için en fazla iterasyon sayısı
    },
    "rastgele_orman": {
        "n_estimators": 400,      # Ağaç sayısı
        "max_depth": 10,          # Ağaçların azami derinliği (None -> sınırsız)
        "min_samples_leaf": 2,    # Bir yaprak düğümde bulunması gereken en az örnek sayısı
        "max_features": 0.7,      # Her bölünmede değerlendirilecek özellik oranı
        "class_weight": None,     # Sınıf ağırlıklandırması ("balanced" veya None)
    },
    "gradient_boosting": {
        "aktif": True,            # Üçüncü esnek aday olarak GradientBoostingClassifier denensin mi?
        "n_estimators": 120,      # Aşama (ağaç) sayısı
        "learning_rate": 0.03,    # Ezberi azaltmak için daha düşük öğrenme hızı
        "max_depth": 2,           # Her bireysel ağacın azami derinliği
        "subsample": 0.8,         # Her ağacın eğitileceği eğitim verisi oranı (0.0 - 1.0 arası)
    },
}

MODUL = "hasar"
YASAKLI_SUTUNLAR = {"bina_no", "hasar_etiketi"}

X, y, gruplar = veri_yukle(MODUL)

# Güvenlik kontrolü: yasaklı sütunların X içinde olmadığından emin ol
if YASAKLI_SUTUNLAR.intersection(X.columns):
    raise ValueError(f"Yasaklı sütunlar girdi olarak kullanılamaz: {YASAKLI_SUTUNLAR.intersection(X.columns)}")

# 1) Ön işleme: metin/kategorik sütunlara OneHotEncoder, sayısal sütunlara StandardScaler uygula.
#    Pipeline içinde yer aldığı için model ham X DataFrame'ini doğrudan kabul eder.
kategori = X.select_dtypes(exclude="number").columns.tolist()
sayi = X.select_dtypes(include="number").columns.tolist()
on_isleme = ColumnTransformer([
    ("kategori", OneHotEncoder(handle_unknown="ignore"), kategori),
    ("sayi", StandardScaler(), sayi),
])

# 2) Aday modeller: basit (Lojistik Regresyon) ve daha esnek (Rastgele Orman, isteğe bağlı Gradient Boosting)
adaylar = {
    "Lojistik regresyon": Pipeline([
        ("on", on_isleme),
        ("model", LogisticRegression(**PARAMETRELER["lojistik_regresyon"], random_state=42)),
    ]),
    "Rastgele orman": Pipeline([
        ("on", on_isleme),
        ("model", RandomForestClassifier(**PARAMETRELER["rastgele_orman"], random_state=42)),
    ]),
}

if PARAMETRELER["gradient_boosting"]["aktif"]:
    gb_ayarlari = {k: v for k, v in PARAMETRELER["gradient_boosting"].items() if k != "aktif"}
    adaylar["Gradient boosting"] = Pipeline([
        ("on", on_isleme),
        ("model", GradientBoostingClassifier(**gb_ayarlari, random_state=42)),
    ])

# Önce taban modeli ölç, ardından aday modelleri 5 katlı StratifiedKFold ile karşılaştır
print("--- Taban ---")
taban = taban_olc(MODUL, X, y, gruplar)

sonuclar = {}
for ad, aday_model in adaylar.items():
    print(f"--- {ad} ---")
    sonuclar[ad] = cv_olc(MODUL, aday_model, X, y, gruplar)

# 3) Çapraz doğrulama accuracy değerine göre en iyi adayı seç, TÜM veriyle eğit ve kaydet
secilen = max(sonuclar, key=lambda a: sonuclar[a]["accuracy"])
print(f"\nSeçilen model: {secilen}")
model = adaylar[secilen].fit(X, y)

# Seçilen modele ait ayarları meta.json'a kaydetmek için hazırla
secilen_parametreler = {
    "on_isleme": "OneHotEncoder(handle_unknown='ignore') + StandardScaler",
    "cv": "StratifiedKFold(5, shuffle=True, random_state=42)",
}
if secilen == "Lojistik regresyon":
    secilen_parametreler.update(PARAMETRELER["lojistik_regresyon"])
elif secilen == "Rastgele orman":
    secilen_parametreler.update(PARAMETRELER["rastgele_orman"])
elif secilen == "Gradient boosting":
    secilen_parametreler.update({k: v for k, v in PARAMETRELER["gradient_boosting"].items() if k != "aktif"})

model_kaydet(
    MODUL,
    model,
    X,
    y,
    cv=sonuclar[secilen],
    taban=taban,
    algoritma=secilen,
    parametreler=secilen_parametreler,
    sinirlar=[
        "Eğitim setindeki yapı türü, deprem bölgesi, yer ivmesi (pga_g) veya deformasyon aralıklarının dışındaki uç senaryolarda hasar sınıfı tahminleri yanıltıcı olabilir.",
        "Gözle görünmeyen iç yapısal hasarlar, malzeme işçiliği kusurları veya çatlak yoğunluğu ölçümündeki (catl_yogunluk) görüntü/ölçüm hataları modelin sınıf ayrımını bozabilir.",
        "Sınıf dağılımının dengesiz olduğu veya ara hasar seviyelerinin (0–4 arası) birbirine çok yakın değerler aldığı durumlarda tam sınıf tutturma (accuracy) yerine komşu sınıf sapmaları görülebilir.",
    ],
)
