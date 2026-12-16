# -*- coding: utf-8 -*-
"""
BETON MODÜLÜ — Basınç dayanımı (MPa) regresyon eğitim betiği.

Çalıştırma (depo klasöründen):   python modules/beton/train.py
Üretir:        modules/beton/model/model.joblib ve meta.json
Sonra test edin:                  python tools/test_modul.py beton
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from sklearn.compose import TransformedTargetRegressor
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from core.yardimci import cv_olc, model_kaydet, taban_olc, veri_yukle

# ============================================================================
# PARAMETRELER — değiştirebileceğiniz tüm ayarlar burada toplanmıştır.
# Sayıları değiştirip dosyayı yeniden çalıştırın; kodun geri kalanına dokunmanız gerekmez.
# ============================================================================
PARAMETRELER = {
    "ridge": {
        "alpha": 5.0,                # L2 düzenlileştirme katsayısı (büyüdükçe katsayılar küçülür)
    },
    "gradient_boosting": {
        "n_estimators": 300,         # Ardışık karar ağacı sayısı
        "learning_rate": 0.04,       # Aşırı öğrenmeyi azaltmak için daha dengeli öğrenme hızı
        "max_depth": 3,              # Ağaçların maksimum derinliği (aşırı öğrenmeyi sınırlar)
        "subsample": 0.8,            # Her ağaçta kullanılan rastgele örnek oranı
        "min_samples_leaf": 4,       # Yaprak düğümdeki minimum numune sayısı
        "random_state": 42,          # Tekrarlanabilirlik için sabit tohum
    },
    "mlp": {
        "aktif": True,               # MLPRegressor adayının denetlenip denenmeyeceği
        "hidden_layer_sizes": (32, 16),  # Daha dengeli kapasite için iki gizli katmandaki nöron sayıları
        "alpha": 0.1,                # Ağırlık bozunumu (L2 cezası)
        "learning_rate_init": 2e-3,  # Başlangıç öğrenme hızı
        "max_iter": 1000,            # Maksimum optimizasyon iterasyonu
        "early_stopping": True,      # Doğrulama kırılımında erken durdurma
        "random_state": 42,          # Tekrarlanabilirlik için sabit tohum
    },
}

MODUL = "beton"
X, y, gruplar = veri_yukle(MODUL)

# 1) Ön işleme: tüm girdi sütunları sayısaldır; StandardScaler Pipeline içindedir
#    böylece model ham X DataFrame'ini doğrudan kabul eder.
on_isleme = StandardScaler()

# 2) Aday modeller: basit doğrusal model (Ridge) ve esnek modeller (GradientBoosting, MLP).
#    MLPRegressor için hedef değişken StandardScaler ile standartlaştırılır (log alınmaz).
adaylar = {
    "Ridge": Pipeline([
        ("olcek", on_isleme),
        ("model", Ridge(**PARAMETRELER["ridge"])),
    ]),
    "Gradient Boosting": Pipeline([
        ("olcek", on_isleme),
        ("model", GradientBoostingRegressor(**PARAMETRELER["gradient_boosting"])),
    ]),
}

if PARAMETRELER["mlp"]["aktif"]:
    mlp_ayarlari = {k: v for k, v in PARAMETRELER["mlp"].items() if k != "aktif"}
    mlp_pipeline = Pipeline([
        ("olcek", on_isleme),
        ("model", MLPRegressor(**mlp_ayarlari)),
    ])
    adaylar["MLPRegressor"] = TransformedTargetRegressor(
        regressor=mlp_pipeline,
        transformer=StandardScaler(),
    )

print("--- Taban ---")
taban = taban_olc(MODUL, X, y, gruplar)

sonuclar = {}
for ad, model in adaylar.items():
    print(f"--- {ad} ---")
    sonuclar[ad] = cv_olc(MODUL, model, X, y, gruplar)

# 3) Çapraz doğrulama R² skoruna göre en iyi adayı seç, TÜM veriyle eğit ve kaydet.
secilen = max(sonuclar, key=lambda a: sonuclar[a]["r2"])
print(f"\nSeçilen model: {secilen}")
model = adaylar[secilen].fit(X, y)

if secilen == "Ridge":
    secilen_parametreler = {
        "on_isleme": "StandardScaler",
        "hedef_donusumu": "yok",
        **PARAMETRELER["ridge"],
    }
elif secilen == "Gradient Boosting":
    secilen_parametreler = {
        "on_isleme": "StandardScaler",
        "hedef_donusumu": "yok",
        **PARAMETRELER["gradient_boosting"],
    }
else:
    secilen_parametreler = {
        "on_isleme": "StandardScaler",
        "hedef_donusumu": "StandardScaler (TransformedTargetRegressor)",
        **{k: v for k, v in PARAMETRELER["mlp"].items() if k != "aktif"},
    }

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
        "Eğitim verisindeki karışım oranları (çimento, cüruf, kül, su, süperakışkanlaştırıcı, agrega) ve numune yaşı aralıklarının dışına çıkıldığında tahmin güvenilirliğini yitirebilir.",
        "Yalnızca karışımdaki bileşen miktarları ve numune yaşını dikkate alır; kür koşulları (sıcaklık, nem), sıkıştırma kalitesi, agrega granülometrisi veya numune geometrisi gibi sahadaki değişkenler modele yansımaz.",
    ],
)
