# -*- coding: utf-8 -*-
"""
ZEMİN MODÜLÜ — SIVILAŞMA RİSKİ SINIFLANDIRMA EĞİTİMİ.

Çalıştırma (depo klasöründen):   python modules/zemin/train.py
Üretir:  modules/zemin/model/model.joblib  ve  modules/zemin/model/meta.json
Sonra test edin:                  python tools/test_modul.py zemin
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # depo kökünü içe aktarma yoluna ekle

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
        "C": 0.4,                 # Düzenlileştirme ters katsayısı (küçük değer = daha güçlü düzenlileştirme)
        "class_weight": "balanced",  # Sınıf dengesizliğinde azınlık/sıvılaşma sınıfına ağırlık verir
        "max_iter": 2000,         # Yakınsama için azami yineleme sayısı
    },
    "rastgele_orman": {
        "n_estimators": 300,      # Ormandaki karar ağacı sayısı
        "max_depth": 6,           # Aşırı uyumu sınırlamak için azami ağaç derinliği (None da olabilir)
        "min_samples_leaf": 4,    # Bir yaprak düğümde bulunması gereken en az örnek sayısı
        "max_features": "sqrt",   # Her bölünmede değerlendirilecek özellik sayısı
        "class_weight": "balanced",  # Sıvılaşan tabakaların yakalanmasını (recall) destekler
    },
    "gradient_boosting": {
        "n_estimators": 120,      # Ardışık eklenecek zayıf öğrenici sayısı
        "learning_rate": 0.03,    # Her ağacın katkısını küçülten öğrenme oranı
        "max_depth": 3,           # Her zayıf ağacın derinliği
        "subsample": 0.75,         # Her ağaçta kullanılacak alt örneklem oranı
    },
}

MODUL = "zemin"
X, y, gruplar = veri_yukle(MODUL)

# 1) Ön işleme: metin sütunlarını one-hot'a, sayı sütunlarını standartlaştırmaya çevir.
#    Pipeline içinde yer aldığı için model ham X DataFrame'ini doğrudan alabilir.
kategori = X.select_dtypes(exclude="number").columns.tolist()
sayi = X.select_dtypes(include="number").columns.tolist()
on_isleme = ColumnTransformer([
    ("kategori", OneHotEncoder(handle_unknown="ignore"), kategori),
    ("sayi", StandardScaler(), sayi),
])

# 2) Aday modeller: basit doğrusal model (Lojistik Regresyon) ve esnek ağaç tabanlı modeller.
adaylar = {
    "Lojistik regresyon": Pipeline([
        ("on", on_isleme),
        ("model", LogisticRegression(**PARAMETRELER["lojistik_regresyon"], random_state=42)),
    ]),
    "Rastgele orman": Pipeline([
        ("on", on_isleme),
        ("model", RandomForestClassifier(**PARAMETRELER["rastgele_orman"], random_state=42)),
    ]),
    "Gradient boosting": Pipeline([
        ("on", on_isleme),
        ("model", GradientBoostingClassifier(**PARAMETRELER["gradient_boosting"], random_state=42)),
    ]),
}

print("--- Taban ---")
taban = taban_olc(MODUL, X, y, gruplar)

sonuclar = {}
for ad, model in adaylar.items():
    print(f"--- {ad} ---")
    sonuclar[ad] = cv_olc(MODUL, model, X, y, gruplar)


def _aday_skoru(metrik_sozlugu):
    """Doğruluk ve (varsa) pozitif sınıf duyarlılığını birlikte değerlendiren seçim puanı."""
    acc = metrik_sozlugu.get("accuracy", 0.0)
    rec = metrik_sozlugu.get("recall_pozitif")
    if rec is not None:
        return 0.5 * acc + 0.5 * rec
    return acc


# 3) Çapraz doğrulama sonucuna göre en iyi adayı seç, TÜM veriyle eğit, kaydet.
secilen = max(sonuclar, key=lambda a: _aday_skoru(sonuclar[a]))
print(f"\nSeçilen model: {secilen}")
model = adaylar[secilen].fit(X, y)

aday_anahtari = {
    "Lojistik regresyon": "lojistik_regresyon",
    "Rastgele orman": "rastgele_orman",
    "Gradient boosting": "gradient_boosting",
}[secilen]

secilen_parametreler = {
    "on_isleme": "OneHotEncoder(handle_unknown='ignore') + StandardScaler",
    "cv": "GroupKFold(5) [sondaj_no]",
    **PARAMETRELER[aday_anahtari],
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
        "Eğitim setindeki yaklaşık 300 satırlık sondaj verisinin ve yerel yeraltı suyu/ivme koşullarının dışına çıkan sahalarda veya uç derinlik, yeraltı su seviyesi (gwt_m) ve düzeltilmiş SPT (N1_60) değerlerinde tahminler güvenilir olmayabilir.",
        "Model yalnızca PGA_g, derinlik_m, gwt_m, N1_60, ince_dane_yuzde ve sigma_v_eff_kPa girdi sütunlarını kullanır; deprem süresi/frekans içeriği, tabaka süreksizliği veya ince danelerin plastisite özellikleri gibi saha detaylarını dikkate almadığı için sınır durumlarda yanıltabilir.",
    ],
)
