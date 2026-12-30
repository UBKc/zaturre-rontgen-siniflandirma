# Göğüs Röntgeninde Zatürre Tespiti

*Pneumonia vs. normal classification on pediatric chest X-rays (PneumoniaMNIST, 224 px) with an ImageNet-pretrained ResNet18 fine-tuned on my RTX 3050 Ti. Test AUROC 0.996; with a threshold chosen on the validation set, sensitivity is 99.7% and specificity 88.5%. Includes temperature scaling, Grad-CAM and a second seed to show run-to-run variance.*

Dermatrix ve beyin tümörü projelerinden sonra tıbbi görüntüde üçüncü bir problem denemek istedim. Bu sefer asıl merak ettiğim modelin doğruluğundan çok şunlardı: **eşik nasıl seçilmeli, modelin verdiği olasılıklara güvenilir mi, ve aynı eğitimi tekrar yapınca sonuç ne kadar değişiyor?**

## Veri

[PneumoniaMNIST](https://medmnist.com/) (MedMNIST v2, CC BY 4.0), 224x224 piksel sürümü. Kaynağı Kermany ve arkadaşlarının çocuk göğüs röntgeni veri seti. Bölme veri setiyle birlikte geliyor, ben değiştirmedim.

| | Eğitim | Doğrulama | Test |
|---|---|---|---|
| Görüntü | 4.708 | 524 | 624 |
| Zatürre oranı | %74,2 | %74,2 | %62,5 |

Eğitime başlamadan önce görüntüleri birebir aynı olanlara karşı kontrol ettim (MD5 özeti ile). Eğitim ile test arasında ortak görüntü yok. Eğitim ile doğrulama arasında 8 birebir aynı görüntü var. Sayısı az olduğu için bıraktım, ama doğrulama sonuçlarının biraz iyimser olmasının bir sebebi bu olabilir.

## Yöntem

- **Model:** ImageNet ağırlıklı ResNet18, son katmanı 2 sınıflık yaptım. Gri görüntüyü 3 kanala kopyalıyorum.
- **Veri artırma:** ±10 derece döndürme, %5 kaydırma, %10 ölçek, parlaklık/kontrast. **Yatay çevirme yapmadım**, çünkü röntgende kalp solda durur, çevirince gerçekte olmayan bir görüntü elde edilir.
- **Eğitim:** AdamW (3e-4), OneCycle, FP16, batch 32, 12 epoch. En iyi epoch'u doğrulama kaybına göre seçtim. Doğrulama AUROC'u ilk epoch'ta 0,994'e çıktığı için seçim yapmaya yetmiyordu.
- **Eşik:** 0,5 yerine eşiği **doğrulama setinde Youden J** (duyarlılık + özgüllük - 1) en büyük olacak şekilde seçtim. Test setine eşik seçerken hiç bakmadım.
- **Kalibrasyon:** Doğrulama setinde tek bir sıcaklık parametresi öğrendim (temperature scaling) ve ECE'yi (beklenen kalibrasyon hatası) ölçtüm.
- **Grad-CAM:** ResNet18'in son bloğu (layer4) üzerinden, zatürre sınıfı için.

## Sonuçlar

Test setinde (624 görüntü, 390 zatürre), seed 0:

| Eşik | Doğruluk | Duyarlılık | Özgüllük | Yanlış alarm | Kaçan |
|---|---|---|---|---|---|
| 0,5 | %96,15 | %98,72 | %91,88 | 19 | 5 |
| **Doğrulamada seçilen (0,25)** | **%95,51** | **%99,74** | **%88,46** | 27 | **1** |

- Test AUROC: **0,996**
- ECE: ham 0,029, sıcaklık sonrası 0,023 (sıcaklık 1,30)
- Eğitim süresi: 4,1 dakika

![karışıklık matrisi](sonuclar/karisiklik_matrisi.png)

**Aynı eğitimi farklı seed ile tekrarladım** (seed 1, başka hiçbir şey değişmedi):

| | Seed 0 | Seed 1 |
|---|---|---|
| En iyi epoch | 11 | 3 |
| Test AUROC | 0,996 | 0,988 |
| Doğruluk (seçilen eşik) | %95,51 | %94,07 |
| Duyarlılık / özgüllük | %99,74 / %88,46 | %99,49 / %85,04 |
| Seçilen eşik | 0,25 | 0,62 |
| ECE ham → sıcaklıklı | 0,029 → 0,023 | 0,037 → 0,039 |

![grad-cam](sonuclar/gradcam.png)

![kalibrasyon](sonuclar/kalibrasyon.png)

## Çıkardığım sonuçlar

- **Doğrulama ile test arasında belirgin bir fark var.** Doğrulamada 0,5 eşikte özgüllük %98,5, testte %91,9. Test setinin zatürre oranı da farklı (%62,5 ve %74,2). Doğrulama seti eğitimle aynı havuzdan, test seti ise kaynakta ayrı verilmiş. Bu yüzden doğrulamaya bakıp "%98 doğru" demek yanıltıcı olurdu.
- **Hatalar neredeyse hep aynı yönde: sağlıklı çocuğa zatürre demek.** Seçilen eşikte 390 zatürreden sadece 1'i kaçıyor, ama 234 normal görüntünün 27'si yanlış alarm. Tarama amaçlı bir araç için bu tercih edilen yön, ama yanlış alarm oranı %11,5 hâlâ yüksek.
- **Seed değişince sonuç birkaç puan oynuyor.** Seed 1'de doğrulama kaybı 3. epoch'ta en düşük çıktı, model erken seçildi ve özgüllük 3,4 puan düştü. Eşik de 0,25'ten 0,62'ye kaydı. Tek bir çalıştırmanın sonucunu kesin bir rakam gibi raporlamamak gerektiğini burada açıkça gördüm.
- **Sıcaklık ölçekleme her zaman işe yaramıyor.** Seed 0'da ECE'yi 0,029'dan 0,023'e indirdi. Seed 1'de ise biraz kötüleştirdi (0,037 → 0,039), çünkü sıcaklığı doğrulama setinde öğreniyor ve doğrulama ile test dağılımı farklı.
- **Grad-CAM görselindeki örneklerde model yanlış alarmlarda da akciğer ve kalp bölgesine bakıyor.** Ama bu haritalar kaba (7x7'den büyütülüyor). Modelin doğru nedenle karar verdiğini kanıtlamıyor. Doğru normal örneklerde harita boş, çünkü Grad-CAM sadece zatürre skorunu artıran bölgeleri gösteriyor (ReLU) ve bu iki görüntüde öyle bir bölge yok.

## Sınırlar

- Veri setinde hasta numarası yok. Bu yüzden aynı hastanın birden fazla görüntüsünün eğitim ve doğrulamaya dağılıp dağılmadığını kontrol edemedim. Test seti kaynakta ayrı verildiği için asıl rakam olarak test sonuçlarını veriyorum.
- Bu bir tanı aracı değil, bir eğitim ve deney projesi.

## Dosyalar

| Dosya | Ne işe yarıyor |
|---|---|
| `veri.py` | npz dosyasını okuma, veri artırma |
| `egitim.py` | ResNet18 ince ayarı |
| `degerlendir.py` | eşik seçimi, sıcaklık ölçekleme, ECE, karışıklık matrisi, Grad-CAM |
| `sonuclar/egitim.json`, `egitim_s1.json` | epoch epoch kayıp ve AUROC |
| `sonuclar/test.json`, `test_s1.json` | test sonuçları |
| `sonuclar/tahmin_test.csv` | her test görüntüsü için gerçek etiket ve olasılık |

## Çalıştırma

Eğitim ve değerlendirme NVIDIA ekran kartı istiyor. Windows'ta normal kurulum PyTorch'un işlemci sürümünü getirdiği için önce CUDA sürümünü kurmak gerekiyor.

```
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt
# pneumoniamnist_224.npz dosyasini https://zenodo.org/records/10519652 adresinden data/ klasorune indir
python egitim.py
python degerlendir.py --gorsel
python egitim.py --seed 1 --kayit model/resnet18_s1.pt --ek _s1
python degerlendir.py --kayit model/resnet18_s1.pt --ek _s1
```

## Lisans

Kod MIT. PneumoniaMNIST CC BY 4.0 (Yang ve ark., MedMNIST v2, 2023; kaynak veri Kermany ve ark., 2018).
