# -*- coding: utf-8 -*-
"""
SEHİM MODÜLÜ — EĞİTİM BETİĞİ

Çalıştırma (depo klasöründen):   python modules/sehim/train.py
Üretir:  modules/sehim/model/model.joblib  ve  modules/sehim/model/meta.json
Sonra test edin:                  python tools/test_modul.py sehim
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
# Ayarları buradan değiştirip dosyayı yeniden çalıştırabilirsiniz.
# ============================================================================
PARAMETRELER = {
    "aktif_modeller": {
        "lineer": True,                 # Basit doğrusal model (Lineer regresyon)
        "ridge": True,                  # Düzenlileştirilmiş doğrusal model (Ridge)
        "rastgele_orman": True,         # Esnek ağaç topluluğu (RandomForestRegressor)
        "gradient_boosting": True,      # Esnek artırmalı ağaç modeli (GradientBoostingRegressor)
        "log_hedef_adaylari": True,     # Hedefin logaritmasıyla TransformedTargetRegressor adaylarını ekle
    },
    "ridge": {
        "alpha": 2.5,                   # Log hedefli sehim regresyonunda genellemeyi güçlendiren L2 katsayısı
    },
    "rastgele_orman": {
        "n_estimators": 300,            # Ağaç sayısı
        "max_depth": 12,                # Aşırı uyumu sınırlamak için maksimum ağaç derinliği
        "min_samples_leaf": 3,          # Yaprak düğümdeki en küçük örnek sayısı
        "max_features": 1.0,            # Her bölünmede dikkate alınan özellik oranı/sayısı
        "random_state": 42,             # Tekrarlanabilirlik için sabit tohum
    },
    "gradient_boosting": {
        "n_estimators": 250,            # Ardışık ağaç sayısı
        "learning_rate": 0.04,          # Daha dengeli adımlar için öğrenme hızı
        "max_depth": 4,                 # Her ağacın maksimum derinliği
        "subsample": 0.85,              # Her ağaçta kullanılan örnek alt kümesi oranı
        "min_samples_leaf": 3,          # Yaprak düğümdeki en küçük örnek sayısı
        "random_state": 42,             # Tekrarlanabilirlik için sabit tohum
    },
}

MODUL = "sehim"
BEKLENEN_GIRDILER = [
    "malzeme",
    "kesit_tipi",
    "aciklik_m",
    "yayili_yuk_kNm",
    "noktasal_yuk_kN",
    "kesit_genislik_m",
    "kesit_yukseklik_m",
]
YASAKLI_SUTUNLAR = {
    "kiris_no",
    "atalet_momenti_m4",
    "izin_verilen_sehim_mm",
    "sinir_asimi",
}

X, y, gruplar = veri_yukle(MODUL)

# Sözleşme ve yasaklı sütun güvenliği: yalnızca izin verilen girdi sütunlarını tut
yasakli_bulunan = [s for s in X.columns if s in YASAKLI_SUTUNLAR]
if yasakli_bulunan:
    raise ValueError(f"Yasaklı sütun(lar) girdide bulunamaz: {yasakli_bulunan}")
X = X[BEKLENEN_GIRDILER].copy()

# 1) Ön işleme: metin sütunlarını OneHotEncoder, sayısal sütunları StandardScaler ile işle
kategori_sutunlari = X.select_dtypes(exclude="number").columns.tolist()
sayi_sutunlari = X.select_dtypes(include="number").columns.tolist()

on_isleme = ColumnTransformer(
    transformers=[
        ("kategori", OneHotEncoder(handle_unknown="ignore"), kategori_sutunlari),
        ("sayi", StandardScaler(), sayi_sutunlari),
    ],
    remainder="drop",
)


def pipeline_olustur(estimator):
    """Ön işleme ve regresyon modelini tek bir sklearn Pipeline içinde birleştirir."""
    return Pipeline([
        ("on_isleme", on_isleme),
        ("model", estimator),
    ])


# 2) Aday modelleri tanımla (basit ve esnek modeller + TransformedTargetRegressor log-hedef adayları)
aktif = PARAMETRELER["aktif_modeller"]
adaylar = {}

if aktif["lineer"]:
    adaylar["Lineer regresyon"] = pipeline_olustur(LinearRegression())

if aktif["ridge"]:
    adaylar["Ridge"] = pipeline_olustur(Ridge(**PARAMETRELER["ridge"]))

if aktif["rastgele_orman"]:
    adaylar["Rastgele orman"] = pipeline_olustur(
        RandomForestRegressor(**PARAMETRELER["rastgele_orman"])
    )

if aktif["gradient_boosting"]:
    adaylar["Gradient Boosting"] = pipeline_olustur(
        GradientBoostingRegressor(**PARAMETRELER["gradient_boosting"])
    )

if aktif["log_hedef_adaylari"]:
    if aktif["lineer"]:
        adaylar["Lineer regresyon + log hedef"] = TransformedTargetRegressor(
            regressor=pipeline_olustur(LinearRegression()),
            func=np.log,
            inverse_func=np.exp,
        )
    if aktif["ridge"]:
        adaylar["Ridge + log hedef"] = TransformedTargetRegressor(
            regressor=pipeline_olustur(Ridge(**PARAMETRELER["ridge"])),
            func=np.log,
            inverse_func=np.exp,
        )
    if aktif["gradient_boosting"]:
        adaylar["Gradient Boosting + log hedef"] = TransformedTargetRegressor(
            regressor=pipeline_olustur(GradientBoostingRegressor(**PARAMETRELER["gradient_boosting"])),
            func=np.log,
            inverse_func=np.exp,
        )

if len(adaylar) < 2:
    raise ValueError("Karşılaştırma için en az iki aday model aktif olmalıdır.")

# Taban modeli ölç, ardından tüm adayları 5 katlı çapraz doğrulama ile karşılaştır
print("--- Taban ---")
taban = taban_olc(MODUL, X, y, gruplar)

sonuclar = {}
for ad, model_adayi in adaylar.items():
    print(f"--- {ad} ---")
    sonuclar[ad] = cv_olc(MODUL, model_adayi, X, y, gruplar)

# 3) Çapraz doğrulama R² skoruna göre en iyi adayı seç, TÜM veriyle eğit ve kaydet
secilen_ad = max(sonuclar, key=lambda ad: sonuclar[ad]["r2"])
print(f"\nSeçilen model: {secilen_ad}")

final_model = adaylar[secilen_ad].fit(X, y)

# Seçilen modelin ilgili parametrelerini topla
secilen_parametreler = {
    "on_isleme": "OneHotEncoder(handle_unknown='ignore') + StandardScaler",
    "hedef_donusumu": "log (TransformedTargetRegressor)" if "log hedef" in secilen_ad else "yok",
    "cv": "KFold(5, shuffle=True, random_state=42)",
}
if "Ridge" in secilen_ad:
    secilen_parametreler["ridge"] = PARAMETRELER["ridge"]
elif "Rastgele orman" in secilen_ad:
    secilen_parametreler["rastgele_orman"] = PARAMETRELER["rastgele_orman"]
elif "Gradient Boosting" in secilen_ad:
    secilen_parametreler["gradient_boosting"] = PARAMETRELER["gradient_boosting"]

sinirlar = [
    "Eğitim verisindeki malzeme, kesit tipi, açıklık, kesit boyutları ve yük aralıklarının dışında kalan uç değerlerde sehimi hatalı tahmin edebilir.",
    "Kiriş mesnet koşulları, süreklilik, malzeme kusurları veya dinamik/burulma etkileri gibi tabloda yer almayan fiziksel koşullar değiştiğinde model yanıltıcı sonuç verebilir.",
]

model_kaydet(
    modul=MODUL,
    model=final_model,
    X=X,
    y=y,
    cv=sonuclar[secilen_ad],
    taban=taban,
    algoritma=secilen_ad,
    parametreler=secilen_parametreler,
    sinirlar=sinirlar,
)
