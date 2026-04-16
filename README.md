# Scoutium Talent Classification (Yetenek Avcılığı Sınıflandırma)

Bu proje, Scoutium'daki scoutlar tarafından maçlarda gözlemlenen futbolcuların özelliklerine verilen puanlara dayanarak oyuncuların sınıfını (average, highlighted) tahmin etmeyi amaçlayan bir makine öğrenmesi çalışmasıdır.

## Veri Seti Hikayesi

Veri seti, scoutların değerlendirdikleri futbolcuların maç içerisinde puanlanan özelliklerini ve bu puanları içermektedir.
*   **scoutium_attributes.csv:** Oyuncuları değerlendiren kullanıcıların bir maçta izleyip değerlendirdikleri her oyuncunun özelliklerine verdikleri puanları içerir (Bağımsız değişkenler).
*   **scoutium_potential_labels.csv:** Oyuncuları değerlendiren kullanıcıların her bir maçta oyuncularla ilgili nihai görüşlerini içeren "potansiyel" etiketlerini içerir (Hedef değişken).

## Kurulum

Projeyi çalıştırmak için gerekli kütüphaneleri yüklemeniz gerekmektedir:

```bash
pip install -r requirements.txt
```

## Proje Adımları

1.  **Veri Okuma ve Birleştirme:** `scoutium_attributes.csv` ve `scoutium_potential_labels.csv` dosyaları okunup uygun değişkenler üzerinden birleştirilmiştir.
2.  **Veri Temizleme:** Kaleci (1) pozisyonundaki oyuncular ve 'below_average' sınıfı veri setinden çıkarılmıştır.
3.  **Veri Manipülasyonu:** `pivot_table` kullanılarak veri seti makine öğrenmesi modellerine uygun hale getirilmiştir.
4.  **Özellik Çıkarımı (Feature Engineering):** 
    *   Temel istatistiksel metrikler (min, max, sum, mean, median) hesaplanmıştır.
    *   Oyuncunun mevkisine göre "mentality" (Zihniyet: attacker/defender) özelliği eklenmiştir.
    *   Oyuncunun ortalamanın üzerinde puan aldığı özellikler için FLAG değişkenleri oluşturulmuştur.
5.  **Veri Ön İşleme (Data Preprocessing):** Kategorik değişkenlere Label Encoding ve sayısal değişkenlere Standard Scaling uygulanmıştır.
6.  **Modelleme:** Logistic Regression, Random Forest, XGBoost ve LightGBM gibi çeşitli algoritmalar ile baz modeller kurulup değerlendirilmiştir.
7.  **Hiperparametre Optimizasyonu:** `GridSearchCV` kullanılarak modellerin hiperparametreleri optimize edilmiş ve performansları artırılmıştır.
8.  **Model Yorumlanabilirliği:** Olası modeller içinde öne çıkan özelliklerin (Feature Importance) grafiği çizdirilmiştir.

## Kullanım

Veri hazırlığı, model eğitimi ve değerlendirmesi süreçlerini baştan sona incelemek için ana python dosyasını çalıştırabilirsiniz:

```bash
python scoutium_ml_pipeline.py
```
