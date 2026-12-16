# -*- coding: utf-8 -*-
"""
MALİYET MODÜLÜ — EĞİTİM BETİĞİ

Çalıştırma (depo klasöründen):   python modules/maliyet/train.py
Üretir:                          modules/maliyet/model/model.joblib ve meta.json
Sonra test edin:                 python tools/test_modul.py maliyet
"""
import sys
from pathlib import Path

# Depo kök dizinini sys.path başına ekleyerek `core.*` modüllerinin içe aktarılmasını sağlar.
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from core.yardimci import cv_olc, model_kaydet, taban_olc, veri_yukle

# ============================================================================
# PARAMETRELER — Değiştirilebilir tüm ayarlar tek bir yerde toplanmıştır.
# Ayarları buradan güncelleyip betiği yeniden çalıştırabilirsiniz.
# ============================================================================
PARAMETRELER = {
    "ridge": {
        "alpha": 5.0,                  # L2 düzenlileştirme katsayısı (büyüdükçe katsayılar küçülür)
    },
    "rastgele_orman": {
        "n_estimators": 300,           # Ağaç sayısı
        "max_depth": 10,               # Maksimum ağaç derinliği (None = sınırsız)
        "min_samples_leaf": 3,         # Yaprak düğümdeki en az örnek sayısı
        "max_features": 1.0,           # Her bölünmede bakılacak özellik sayısı/oranı
    },
    "gradient_boosting": {
        "n_estimators": 200,           # Ardışık güçlendirme aşama (ağaç) sayısı
        "learning_rate": 0.05,         # Öğrenme hızı (her ağacın katkısı)
        "max_depth": 3,                # Zayıf öğrenici (ağaç) derinliği
        "subsample": 0.8,              # Her ağaçta kullanılan rastgele örnek oranı
        "min_samples_leaf": 5,         # Yaprak düğümdeki en az örnek sayısı
    },
    "log_hedef_adayi": True,           # Hedefin logaritmasını alıp geri çeviren aday eklensin mi?
    "log_hedef_model": "gbr",          # Log hedefli adayda kullanılacak temel model: "ridge" veya "gbr"
}

MODUL = "maliyet"
YASAKLI_SUTUNLAR = {"proje_no", "sure_ay"}

# 1) Veriyi yükle ve yasaklı sütunların X içinde olmadığından emin ol.
X, y, gruplar = veri_yukle(MODUL)
if YASAKLI_SUTUNLAR.intersection(X.columns):
    raise ValueError(f"Yasaklı sütunlar X içinde bulunamaz: {YASAKLI_SUTUNLAR.intersection(X.columns)}")

# 2) Ön işleme boru hattı: kategorik sütunlara OneHotEncoder, sayısal sütunlara StandardScaler.
kategori_sutunlari = X.select_dtypes(exclude="number").columns.tolist()
sayi_sutunlari = X.select_dtypes(include="number").columns.tolist()

on_isleme = ColumnTransformer(
    transformers=[
        ("kategori", OneHotEncoder(handle_unknown="ignore"), kategori_sutunlari),
        ("sayi", StandardScaler(), sayi_sutunlari),
    ]
)


def pipeline_olustur(model_adi):
    """Verilen model adına göre ön işleme + regresyon Pipeline nesnesi üretir."""
    if model_adi == "ridge":
        reg = Ridge(alpha=PARAMETRELER["ridge"]["alpha"], random_state=42)
    elif model_adi == "rastgele_orman":
        rf_p = PARAMETRELER["rastgele_orman"]
        reg = RandomForestRegressor(
            n_estimators=rf_p["n_estimators"],
            max_depth=rf_p["max_depth"],
            min_samples_leaf=rf_p["min_samples_leaf"],
            max_features=rf_p["max_features"],
            random_state=42,
        )
    elif model_adi == "gbr":
        gb_p = PARAMETRELER["gradient_boosting"]
        reg = GradientBoostingRegressor(
            n_estimators=gb_p["n_estimators"],
            learning_rate=gb_p["learning_rate"],
            max_depth=gb_p["max_depth"],
            subsample=gb_p["subsample"],
            min_samples_leaf=gb_p["min_samples_leaf"],
            random_state=42,
        )
    else:
        raise ValueError(f"Bilinmeyen model adı: {model_adi}")

    return Pipeline([
        ("on_isleme", on_isleme),
        ("model", reg),
    ])


# 3) Aday modelleri tanımla (basit model + esnek modeller + log hedefli aday).
adaylar = {
    "Ridge": pipeline_olustur("ridge"),
    "Gradient Boosting": pipeline_olustur("gbr"),
    "Rastgele Orman": pipeline_olustur("rastgele_orman"),
}

if PARAMETRELER["log_hedef_adayi"]:
    log_temel = PARAMETRELER["log_hedef_model"]
    log_etiket = "Ridge" if log_temel == "ridge" else "Gradient Boosting"
    adaylar[f"{log_etiket} + log hedef"] = TransformedTargetRegressor(
        regressor=pipeline_olustur(log_temel),
        func=np.log,
        inverse_func=np.exp,
    )

# 4) Önce taban modeli, ardından her adayı 5 katlı çapraz doğrulama ile ölç.
print("--- Taban Model ---")
taban = taban_olc(MODUL, X, y, gruplar)

cv_sonuclari = {}
for ad, aday_model in adaylar.items():
    print(f"--- {ad} ---")
    cv_sonuclari[ad] = cv_olc(MODUL, aday_model, X, y, gruplar)

# 5) En yüksek çapraz doğrulama R² değerine sahip adayı seç ve TÜM veriyle eğit.
secilen_ad = max(cv_sonuclari, key=lambda ad: cv_sonuclari[ad]["r2"])
print(f"\nSeçilen model: {secilen_ad}")
final_model = adaylar[secilen_ad].fit(X, y)

# Seçilen adayın ilgili parametrelerini ve ortak ayarları birleştir.
secilen_parametreler = {
    "on_isleme": "OneHotEncoder(handle_unknown='ignore') + StandardScaler",
    "hedef_donusumu": "log (TransformedTargetRegressor)" if "log hedef" in secilen_ad else "yok",
    "cv": "KFold(5, shuffle=True, random_state=42)",
}
if "Ridge" in secilen_ad:
    secilen_parametreler["ridge"] = PARAMETRELER["ridge"]
elif "Gradient Boosting" in secilen_ad:
    secilen_parametreler["gradient_boosting"] = PARAMETRELER["gradient_boosting"]
elif "Rastgele Orman" in secilen_ad:
    secilen_parametreler["rastgele_orman"] = PARAMETRELER["rastgele_orman"]

# 6) Modeli ve meta veriyi kaydet.
model_kaydet(
    modul=MODUL,
    model=final_model,
    X=X,
    y=y,
    cv=cv_sonuclari[secilen_ad],
    taban=taban,
    algoritma=secilen_ad,
    parametreler=secilen_parametreler,
    sinirlar=[
        "Eğitim verisinde yer almayan uç değerlerde (örneğin çok büyük metrekare, çok yüksek kat sayısı veya veri seti dışındaki inşaat yıllarında) yapılan ekstrapolasyon tahminleri yanıltıcı olabilir.",
        "Model yalnızca alan, kat sayısı, inşaat yılı, zemin sınıfı ve şehir bilgilerini kullanır; malzeme birim fiyatlarındaki ani değişimler, zemin etüdü/temel detayları, işçilik koşulları veya ruhsat/şantiye kaynaklı ek giderler tahmin sapmasına yol açabilir.",
    ],
)
