# YOLOv8 ile İnsan ve Taşıt Tespit ve Segmentasyon Projesi

Bu projede görüntü ve videolardaki **insan** (`0: insan`) ve **taşıt** (`1: tasit`) nesnelerini tespit etmek ve segmentasyon ile göstermek için sıfırdan veri hazırlığı, model eğitimi ve OpenCV tabanlı canlı tespit/sayım uygulamaları geliştirdim.

## Proje Yolculuğu: Baştan Sona Ne Yaptım?

1. **CMD ile Videodan Frame Ayırma:** Çalışmaya ham videoyu doğrudan vermek yerine önce CMD üzerinden videoyu karelerine (`frame`) ayırdım; böylece modelin eğitileceği net ve işlenebilir görseller elde ettim.
2. **AnyLabeling ile Poligon Etiketleme:** Ayırdığım karelerden **122 karelik** ilk veri setini **AnyLabeling** aracıyla açıp insan ve taşıt nesnelerinin etrafına poligon çizerek etiketledim. Poligon kullanmak, modelin sadece dikdörtgen kutu değil nesnenin gerçek şekline/sınırlarına göre segmentasyon öğrenmesini sağladı.
3. **İlk Eğitim ve Eksik Tespit Analizi:** 122 karelik ilk veri setiyle eğittiğim modelin bulduğu nesnelerde isabetli olmasına rağmen (`Precision` yüksek) sahnedeki bazı nesneleri kaçırdığını (`Recall` düşük) fark ettim. Güven eşiğini (`conf`) düşürüp `results.csv` metriklerini inceleyerek sorunun modelden değil, veri miktarı ve çeşitliliğinin yetersiz olduğundan kaynaklandığını tespit ettim.
4. **Yeni Veri Ekleme ve Birleştirme (`src/veri_birlestir.py`):** Mevcut 122 karelik veri setine ek olarak arkadaşımdan gelen **457 karelik** `.json` poligon etiket setini aldım. İçindeki `Insan` ve `Tasit` etiketlerini kendi sınıf düzenimle (`0: insan`, `1: tasit`) YOLO segmentasyon `.txt` formatına çevirip mevcut veri setimle birleştirdim.
5. **Sıfırdan YOLOv8 Segmentasyon Eğitimi:** 122 karelik başlangıç setine 457 karelik yeni verinin eklenmesiyle oluşan birleştirilmiş veri setiyle, Google Colab üzerinde `yolov8n-seg.pt` tabanlı, `imgsz=960` ve `40 epoch` eğitim gerçekleştirdim. Yeni verinin eklenmesiyle nesne kaçırma sorunu büyük oranda çözüldü ve başarı metrikleri belirgin şekilde yükseldi.
6. **Canlı Tespit, Sayım ve Bölge Kontrolü (`src/canli_tespit.py`):** Eğittiğim modeli OpenCV ile birleştirerek video ve kamera akışında anlık `insan` / `tasit` sayımı ve opsiyonel tanımlı bölge (`BOLGE_AKTIF`) içi tespit yapan uygulama yazdım.
7. **Farklı Sahne Testleri ve Hata Gözlemleri:**
   - Kendi test videolarında başarılı çalışan modeli farklı bir açıdaki şantiye dron görüntüsünde denediğimde binaların pencere/balkon kısımlarının ve bazı yazıların zaman zaman `tasit` olarak algılandığını gözlemledim. Bu durumun dikdörtgen/kontrast benzerliği ve dron açısındaki veri eksikliğinden kaynaklandığını analiz ettim.
   - Modelin **insan** sınıfını yakın ve orta açılarda iyi tanıdığını, ancak **çok yüksek açıdan** bakıldığında insan silüetinin küçülmesi nedeniyle tanımakta zorlandığını gözlemledim.

## Öğrenme ve Çalışma Notu
Bu geliştirme ve test sürecinde **Precision, Recall, mAP50 ve mAP50-95** gibi başarı metriklerini okumayı ve sonuçları yorumlamayı Gemini'den destek alarak öğrendim; karşılaştığım hata durumlarını ve veri birleştirme adımlarını birlikte değerlendirerek ilerledim.

## Başarı Metrikleri (Birleştirilmiş Doğrulama Seti)

- **Box mAP50:** `0.9716` | **Box Recall:** `0.9694` | **Box Precision:** `0.9597`
- **Mask mAP50:** `0.9693` | **Mask Recall:** `0.9857` | **Mask Precision:** `0.9365`
- **Sınıf Bazlı mAP50:** `tasit` `~0.99` | `insan` `~0.95`
- **Sınır Hassasiyeti (`mAP50-95`):** Box `0.6296` / Mask `0.5909` (nesneler yüksek oranda yakalanıyor; poligon sınırlarının daha sıkı etiketlenmesiyle bu değerler daha da artırılabilir).

## Tespit Örnekleri

![Tespit Örneği 1](assets/tespit_ornek_1.jpg)

![Tespit Örneği 2](assets/tespit_ornek_2.jpg)
NOT:Google Gemini Pro AI modelinden yardım alınarak yapılmıştır.
