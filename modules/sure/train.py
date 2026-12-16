# -*- coding: utf-8 -*-
"""
SÜRE MODÜLÜ — Yapım süresi (ay) tahmin modeli eğitim betiği.

Çalıştırma (depo klasöründen):   python modules/sure/train.py
Üretir:  modules/sure/model/model.joblib  ve  modules/sure/model/meta.json
Sonra test edin:                  python tools/test_modul.py sure
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from core.yardimci import cv_olc, model_kaydet, taban_olc, veri_yukle

# ============================================================================
# PARAMETRELER — değiştirebileceğiniz tüm ayarlar burada toplanmıştır.
# Sayıları değiştirip dosyayı yeniden çalıştırın; kodun geri kalanına dokunmanız gerekmez.
# ============================================================================
PARAMETRELER = {
    "lineer_log_hedef": False,     # Doğrudan hedefle çalışan Lineer aday daha yüksek CV R² verdiği için kapalı
    "ridge": {
        "aktif": True,             # Düzenlileştirilmiş lineer referans adayı aktif
        "alpha": 1.0,              # Düzenlileştirme katsayısı
    },
    "rastgele_orman": {
        "aktif": True,             # Rastgele orman adayı aktif
        "n_estimators": 300,       # Ağaç sayısı
        "max_depth": 8,            # Aşırı uyumu sınırlamak için maksimum ağaç derinliği
        "min_samples_leaf": 4,     # Yaprak düğümdeki en az örnek sayısı
        "max_features": "sqrt",    # Her bölünmede dikkate alınan özellik sayısı
    },
    "gradient_boosting": {
        "aktif": True,             # Gradient Boosting adayı aktif
        "n_estimators": 180,       # Boosting aşama (ağaç) sayısı
        "learning_rate": 0.03,     # Daha kararlı adımlar için düşük öğrenme hızı
        "max_depth": 3,            # Her zayıf öğrenicinin maksimum derinliği
        "subsample": 0.8,          # Her ağaçta kullanılan örnek alt kümesi oranı
        "min_samples_leaf": 4,     # Yaprak düğümdeki en az örnek sayısı
    },
}

MODUL = "sure"
X, y, gruplar = veri_yukle(MODUL)

# Sözleşmedeki girdi sütunlarını açıkça doğrula; yasaklı sütunları dışarıda tut.
BEKLENEN_GIRDILER = ["alan_m2", "kat_sayisi", "insaat_yili", "zemin_sinifi", "sehir"]
YASAKLI_SUTUNLAR = {"proje_no", "toplam_maliyet_TL"}
if list(X.columns) != BEKLENEN_GIRDILER or YASAKLI_SUTUNLAR.intersection(X.columns):
    raise ValueError(f"Girdi sütunları sözleşmeye uymuyor: {list(X.columns)}")

# 1) Ön işleme: kategorik sütunlara OneHotEncoder, sayısal sütunlara StandardScaler uygula.
kategori = X.select_dtypes(exclude="number").columns.tolist()
sayi = X.select_dtypes(include="number").columns.tolist()
on_isleme = ColumnTransformer([
    ("kategori", OneHotEncoder(handle_unknown="ignore"), kategori),
    ("sayi", StandardScaler(), sayi),
])

# 2) Aday modeller: basit (lineer) ve esnek (ağaç tabanlı / log dönüşümlü) modelleri kur.
adaylar = {
    "Lineer": Pipeline([
        ("on", on_isleme),
        ("model", LinearRegression()),
    ]),
}

if PARAMETRELER["lineer_log_hedef"]:
    adaylar["Lineer + log hedef"] = TransformedTargetRegressor(
        regressor=Pipeline([("on", on_isleme), ("model", LinearRegression())]),
        func=np.log,
        inverse_func=np.exp,
    )

if PARAMETRELER["ridge"]["aktif"]:
    ridge_ayar = {k: v for k, v in PARAMETRELER["ridge"].items() if k != "aktif"}
    adaylar["Ridge"] = Pipeline([
        ("on", on_isleme),
        ("model", Ridge(**ridge_ayar, random_state=42)),
    ])

if PARAMETRELER["rastgele_orman"]["aktif"]:
    rf_ayar = {k: v for k, v in PARAMETRELER["rastgele_orman"].items() if k != "aktif"}
    adaylar["Rastgele orman"] = Pipeline([
        ("on", on_isleme),
        ("model", RandomForestRegressor(**rf_ayar, random_state=42)),
    ])

if PARAMETRELER["gradient_boosting"]["aktif"]:
    gb_ayar = {k: v for k, v in PARAMETRELER["gradient_boosting"].items() if k != "aktif"}
    adaylar["Gradient boosting"] = Pipeline([
        ("on", on_isleme),
        ("model", GradientBoostingRegressor(**gb_ayar, random_state=42)),
    ])

print("--- Taban ---")
taban = taban_olc(MODUL, X, y, gruplar)

sonuclar = {}
for ad, aday_model in adaylar.items():
    print(f"--- {ad} ---")
    sonuclar[ad] = cv_olc(MODUL, aday_model, X, y, gruplar)

# 3) En iyi çapraz doğrulama R²'sine sahip adayı seç, TÜM veriyle eğit ve kaydet.
secilen = max(sonuclar, key=lambda a: sonuclar[a]["r2"])
print(f"\nSeçilen model: {secilen}")
model = adaylar[secilen].fit(X, y)

# Seçilen modelin ayarlarını derle ve model_kaydet'e aktar.
secilen_parametreler = {
    "on_isleme": "OneHotEncoder(handle_unknown='ignore') + StandardScaler",
    "hedef_donusumu": "log (TransformedTargetRegressor)" if "log" in secilen else "yok",
    "cv": "KFold(5, shuffle=True, random_state=42)",
}
if secilen == "Ridge":
    secilen_parametreler.update({k: v for k, v in PARAMETRELER["ridge"].items() if k != "aktif"})
elif secilen == "Rastgele orman":
    secilen_parametreler.update({k: v for k, v in PARAMETRELER["rastgele_orman"].items() if k != "aktif"})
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
        "Eğitim verisinde bulunmayan yeni şehir veya zemin sınıfı değerlerinde tek başına sayısal/kategorik örüntüler yanıltıcı süre tahminleri üretebilir.",
        "Eğitim veri setindeki alan, kat sayısı veya yapım yılı aralıklarının dışındaki uç projelerde (örneğin çok yüksek katlı ya da çok büyük metrekareli yapılar) tahmin güvenilirliği düşer.",
        "Şantiye lojistiği, ruhsat gecikmeleri, hava koşulları, malzeme tedariki ve yüklenici kapasitesi gibi tablodaki girdilerde yer almayan saha etkenleri model tarafından dikkate alınmaz.",
    ],
)
