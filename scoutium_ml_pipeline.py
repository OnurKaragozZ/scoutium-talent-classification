################################################################
# YAPAY ÖĞRENME İLE YETENEK AVCILIĞI SINIFLANDIRMA
################################################################

################################################################
# İş Problemi:
################################################################
# Scoutlar tarafından izlenen futbolcuların özelliklerine verilen puanlara göre, oyuncuların hangi sınıf (average, highlighted) oyuncu olduğunu tahminleme.

################################################################
# Veriseti Hikayesi:
################################################################
# Veri seti Scoutium'dan maçlarda gözlemlenen futbolcuların özelliklerine göre scoutların değerlendirdikleri futbolcuların, maç içerisinde puanlanan özellikleri ve puanlarını içeren bilgilerden oluşmaktadır.
# attributes: Oyuncuları değerlendiren kullanıcıların bir maçta izleyip değerlendirdikleri her oyuncunun özelliklerine verdikleri puanları içeriyor. (bağımsız değişkenler)
# potential_labels: Oyuncuları değerlendiren kullanıcıların her bir maçta oyuncularla ilgili nihai görüşlerini içeren potansiyel etiketlerini içeriyor. (hedef değişken)
# 9 Değişken, 10730 Gözlem, 0.65 mb

# ---------------------------------------------------------------
# GEREKLİ KÜTÜPHANELERİN IMPORT EDİLMESİ
# ---------------------------------------------------------------
import numpy as np
from sklearn.model_selection import *
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import cross_val_predict
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, VotingClassifier, AdaBoostClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_validate, GridSearchCV
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier
from catboost import CatBoostClassifier
import seaborn as sns
import matplotlib.pyplot as plt

# Gereksiz uyarı mesajlarını gizle (özellikle deprecation uyarıları)
import warnings
warnings.filterwarnings("ignore")

pd.set_option('display.max_columns', None)

################################################################
# ADIM 1: scoutium_attributes.csv ve scoutium_potential_labels.csv dosyalarını okutunuz.
################################################################

df = pd.read_csv("scoutium_attributes.csv", sep=";")
df2 = pd.read_csv("scoutium_potential_labels.csv", sep=";")
df.head()
df2.head()

################################################################
# ADIM 2: Okutmuş olduğumuz csv dosyalarını merge fonksiyonunu kullanarak birleştiriniz.
# ("task_response_id", 'match_id', 'evaluator_id', "player_id" 4 adet değişken üzerinden)
#--###############################################################

dff = pd.merge(df, df2, how='left', on=["task_response_id", 'match_id', 'evaluator_id', "player_id"])
dff.head()


################################################################
# ADIM 3: position_id içerisindeki Kaleci (1) sınıfını veri setinden kaldırınız.
#--###############################################################

dff = dff.loc[dff["position_id"] != 1]

################################################################
# ADIM 4: potential_label içerisindeki below_average sınıfını veri setinden kaldırınız.
#--###############################################################

dff = dff[dff["potential_label"] != "below_average"]


################################################################
# ADIM 5: Oluşturduğunuz veri setinden "pivot_table" fonksiyonunu kullanarak bir tablo oluşturunuz.
#--###############################################################

# ADIM 5.1: İndekste "player_id","position_id" ve "potential_label", sütunlarda "attribute_id"
# ve değerlerde scout'ların oyunculara verdiği puan "attribute_value" olacak şekilde pivot table'ı oluşturunuz.
pt = pd.pivot_table(dff, values="attribute_value", columns="attribute_id", index=["player_id","position_id","potential_label"])
pt.head()

##########################
# BONUS - Memory Kontrolü
##########################
# del [df, df2, dff]
# import gc
# _ = gc.collect()

# ADIM 5.2: "reset_index" fonksiyonunu kullanarak indeksleri değişken olarak atayınız
# ve "attribute_id" sütunlarının isimlerini stringe çeviriniz.
pt = pt.reset_index(drop=False)
pt.head()

pt.columns = [str(col) for col in pt.columns]

################################################################
# ADIM 7: Sayısal değişken kolonlarını "num_cols" adıyla bir listeye atayınız.
################################################################

# İlk 3 sütun (player_id, position_id, potential_label) haricindekiler sayısal (attribute) puanlarıdır.
num_cols = pt.columns[3:]

################################################################
# [EKSTRA ADIM] - FEATURE EXTRACTION (ÖZELLİK ÇIKARIMI)
################################################################

# Temel İstatistiksel Özellikler
pt["min"] = pt[num_cols].min(axis=1)
pt["max"] = pt[num_cols].max(axis=1)
pt["sum"] = pt[num_cols].sum(axis=1)
pt["mean"] = pt[num_cols].mean(axis=1)
pt["median"] = pt[num_cols].median(axis=1)

# Mentality (Oyuncu Zihniyeti) Özelliği
pt["mentality"] = pt["position_id"].apply(lambda x: "defender" if (x == 2) | (x == 3) | (x == 4) | (x == 5) else "attacker")

# FLAG Değişkenleri (Ortalamanın üzerinde olan özelliklerin tespiti)
for i in pt.columns[3:-6]:
    threshold = pt[i].mean() + pt[i].std()
    lst = pt[i].apply(lambda x: 0 if x < threshold else 1)
    pt[str(i) + "_FLAG"] = lst

flagCols = [col for col in pt.columns if "_FLAG" in col]
pt["counts"] = pt[flagCols].sum(axis=1)
pt["countRatio"] = pt["counts"] / len(flagCols)


################################################################
# ADIM 6: Label Encoder fonksiyonunu kullanarak "potential_label"
# kategorilerini (average, highlighted) sayısal olarak ifade ediniz.
################################################################

def label_encoder(dataframe, binary_col):
    labelencoder = LabelEncoder()
    dataframe[binary_col] = labelencoder.fit_transform(dataframe[binary_col])
    return dataframe

labelEncoderCols = ["potential_label", "mentality"]
for col in labelEncoderCols:
    pt = label_encoder(pt, col)

pt.head()
################################################################
# ADIM 8: Kaydettiğiniz bütün "num_cols" değişkenlerindeki veriyi
# ölçeklendirmek için StandardScaler uygulayınız.
################################################################

# Adım 7'deki num_cols listemize, ekstra adımda ürettiğimiz yeni özellikleri de dahil ediyoruz.
lst_new_features = ["counts", "countRatio","min","max","sum","mean","median"]
num_cols = list(num_cols)
num_cols.extend(lst_new_features)

scaler = StandardScaler()
pt[num_cols] = scaler.fit_transform(pt[num_cols])

pt.head()
################################################################
# ADIM 9: Elimizdeki veri seti üzerinden minimum hata ile futbolcuların potansiyel
# etiketlerini tahmin eden bir makine öğrenmesi modeli geliştiriniz.
# (Roc_auc, f1, precision, recall, accuracy metriklerini yazdırınız.)
################################################################

y = pt["potential_label"]
X = pt.drop(["potential_label", "player_id"], axis=1)

models = [('LR', LogisticRegression()),
          #('KNN', KNeighborsClassifier()),
          #("SVC", SVC()),
          #("CART", DecisionTreeClassifier()),
          ("RF", RandomForestClassifier()),
          #('Adaboost', AdaBoostClassifier()),
          #('GBM', GradientBoostingClassifier()),
          ('XGBoost', XGBClassifier(use_label_encoder=False, eval_metric='logloss')),
          #('CatBoost', CatBoostClassifier(verbose=False)),
          ("LightGBM", LGBMClassifier(verbose=-1, random_state=46))]

print("--- BAZ MODELLERİN PERFORMANS DEĞERLENDİRMESİ ---")
for name, model in models:
    print(name)
    for score in ["roc_auc", "f1", "precision", "recall", "accuracy"]:
        cvs = cross_val_score(model, X, y, scoring=score, cv=10).mean()
        print(f"{score} score: {cvs}")
    print("##############################")


################################################################
# [EKSTRA ADIM] - HİPERPARAMETRE OPTİMİZASYONU
################################################################
# Modelleri ve her birine özel hiperparametre aralıklarını bir sözlükte (dictionary) tutuyoruz.
models_and_params = {
    "LR": (
        LogisticRegression(max_iter=1000),  # Iterasyon sayısını artırdık ki yakınsama (convergence) hatası almayalım
        {"C": [0.01, 0.1, 1.0, 10.0]}  # Ceza (Regularization) katsayıları
    ),

    "RF": (
        RandomForestClassifier(random_state=46),
        {"n_estimators": [100, 200, 500],  # Ağaç sayısı
         "max_depth": [None, 5, 8],  # Ağaçların maksimum derinliği
         "min_samples_split": [2, 5, 10]}  # Dallanma için gereken minimum örnek sayısı
    ),

    "XGBoost": (
        XGBClassifier(eval_metric='logloss', random_state=46),
        {"learning_rate": [0.01, 0.1],  # Öğrenme hızı
         "n_estimators": [100, 500],  # Ağaç sayısı
         "max_depth": [3, 5, 8]}  # Maksimum derinlik
    ),

    "LightGBM": (
        LGBMClassifier(verbose=-1, random_state=46),
        {"learning_rate": [0.01, 0.1],
         "n_estimators": [200, 500, 1000],
         "colsample_bytree": [0.5, 1],
         "max_depth": [5, 7, 8]}
    )
}

# Optimize edilmiş en iyi modelleri daha sonra kullanmak üzere saklayacağımız sözlük
best_models = {}

print("--- HİPERPARAMETRE OPTİMİZASYON SÜRECİ BAŞLIYOR ---\n")

for name, (model, params) in models_and_params.items():
    print(f"========== {name} ==========")

    # Optimizasyon öncesi (varsayılan ayarlarla) başarı skoru
    first_cvs = cross_val_score(model, X, y, scoring="accuracy", cv=10).mean()

    # GridSearchCV ile en iyi parametrelerin aranması
    # n_jobs=-1 tüm CPU çekirdeklerini kullanır, cv=5 modeli 5'e katlar.
    gs_best = GridSearchCV(model, params, cv=5, n_jobs=-1, verbose=False).fit(X, y)

    # Bulunan en iyi parametrelerin modele uygulanması ve eğitilmesi
    final_model = model.set_params(**gs_best.best_params_).fit(X, y)

    # Optimizasyon sonrası yeni başarı skoru
    final_cvs = cross_val_score(final_model, X, y, scoring="accuracy", cv=10).mean()

    print(f"İlk Skoru (Accuracy)  : {first_cvs:.4f}")
    print(f"Final Skoru (Accuracy): {final_cvs:.4f}")
    print(f"En İyi Parametreler   : {gs_best.best_params_}\n")

    # Final modelini sözlüğe kaydet
    best_models[name] = final_model

print("TÜM MODELLERİN OPTİMİZASYONU TAMAMLANDI.")


################################################################
# ADIM 10: Değişkenlerin önem düzeyini belirten feature_importance
# fonksiyonunu kullanarak özelliklerin sıralamasını çizdiriniz.
################################################################

def plot_importance(model, features, num=None, save=False):
    # Eğer num belirtilmemişse tüm değişkenleri al
    if num is None:
        num = len(features.columns)

    # Sadece ağaç tabanlı modellerin feature_importances_ niteliği vardır
    feature_imp = pd.DataFrame({"Value": model.feature_importances_, "Feature": features.columns})

    plt.figure(figsize=(10, 10))
    sns.set_theme(font_scale=1)  # sns.set() yerine daha güncel olan set_theme kullanımı
    sns.barplot(x="Value", y="Feature", data=feature_imp.sort_values(by="Value", ascending=False)[0:num])

    # Başlığa modelin adını dinamik olarak ekleyelim
    model_name = type(model).__name__
    plt.title(f"Features Importance - {model_name}")
    plt.tight_layout()

    # Kaydetme işlemi HER ZAMAN show() işleminden önce yapılmalıdır!
    if save:
        plt.savefig("importances.png")

    plt.show()


# Önceki adımda optimize edip kaydettiğimiz en iyi LightGBM modelinin özellik önemini çizdiriyoruz.
# İstediğin zaman "XGBoost" veya "RF" yazarak onların da nelere önem verdiğini görebilirsin.
plot_importance(best_models["LightGBM"], X)
pt.head()
