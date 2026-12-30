# Pixora — GTSRB: sıfırdan CNN ile MobileNetV2 aktarım öğrenmesinin karşılaştırılması

**FET312 Derin Öğrenme · Final projesi** · Grup: **Pixora**
Assia Abo Shar (23040301135) · Hala Jnad (23040301005)

**Araştırma sorusu:** ImageNet üzerinde önceden eğitilip GTSRB’ye uyarlanan bir MobileNetV2 (B), aynı veri ve karşılaştırılabilir bütçeyle sıfırdan eğitilen küçük bir CNN’e (A) göre trafik işaretlerini temiz ve bozulmuş test görüntülerinde daha doğru sınıflandırır mı?

- **Veri:** GTSRB (German Traffic Sign Recognition Benchmark), 43 sınıf. `torchvision.datasets.GTSRB` ile otomatik indirilir (eğitim 26.640, resmî test 12.630 görüntü).
- **Bölünme:** track (iz) bazlı, sınıf bazında katmanlı; eğitim 22.530 / doğrulama 4.110 (`splits.json`, MD5 `08120ecf7c5bb5966ebe5a9ba547fe20`). Test kümesi yalnızca not defteri 3’te bir kez kullanılır.
- **Girdi:** 64 × 64 RGB. **Ana metrik:** makro-F1; ayrıca doğruluk.
- **Modeller:** temel modeller (çoğunluk sınıfı, lojistik regresyon); **A** — 3 bloklu CNN, 99.243 parametre; **B** — ImageNet ağırlıklı MobileNetV2: B1 yalnızca baş, B2 son üç blok + baş, B3 tüm katmanlar (B2 ve B3 aynı tohumun B1 modelinden başlar).

## Hızlı başlangıç (Google Colab)

1. Not defterini GitHub’dan açın, örneğin:
   `https://colab.research.google.com/github/Asia2327/Pixora-FET312-GTSRB/blob/main/AssiaAboShar_23040301135_HalaJnad_23040301005_Pixora_FET312_1.ipynb`
2. **Runtime → Run all.** İlk hücre Google Drive’ı bağlar; `MyDrive/Pixora_FET312` klasörü varsa onunla çalışır (sonuçlar Drive’a kaydedilir), yoksa depoyu `/content/Pixora-FET312-GTSRB` klasörüne klonlar. Veri ilk çalıştırmada otomatik indirilir.
3. Not defteri 3 için GPU önerilir: **Runtime → Change runtime type → T4 GPU.**

Colab’da PyTorch hazır kurulu olduğundan ek kurulum gerekmez. Yerel kurulum için:

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows  (Linux/macOS: source .venv/bin/activate)
pip install -r requirements.txt
jupyter notebook
```

## Çalıştırma sırası

| Sıra | Not defteri | İçerik | Yaklaşık süre (sonuçlar varken) |
|---|---|---|---|
| 1 | `…_FET312_1.ipynb` | Bölünme, veri keşfi, ön işleme, temel modeller, A modeli (tasarım adımları, LR aralık testi, rastgele arama, 3 tohum), A veri verimliliği | ~15 dk |
| 2 | `…_FET312_2.ipynb` | B modeli: B1, B2, B3 (3 tohum) — eğitim kodu. B’nin özgün eğitim, test ve bozulma çıktıları `…_FET312_4.ipynb` içindedir | B ağırlıkları yoksa ~2.5 saat (GPU) |
| 3 | `…_FET312_3.ipynb` | A ve temel modellerin test değerlendirmesi, karşılaştırma tablosu, öğrenme eğrileri, bozulma deneyi (4 tür × 3 şiddet), karışıklık matrisi, hata analizi. `checkpoints/` içinde B ağırlıkları varsa B de değerlendirilir | GPU ile ~10 dk |

Bütün uzun eğitimler sonucu `results/` klasörüne kaydeder ve **sonuç dosyası varsa atlanır**; bu yüzden not defterleri baştan sona hızlıca yeniden çalıştırılabilir. Sıfırdan eğitmek için ilgili `results/*.json` dosyalarını silin (A: CPU’da tohum başına ~43 dk; B: dizüstü GPU’da tohum başına 9–24 dk).

## Tekrar üretilebilirlik

- **Tohumlar:** 0, 1, 2 (`common.set_seed`: Python, NumPy, PyTorch; cuDNN deterministik). Bölünme tohumu 0.
- **Ortam:** A — Python 3.15, Windows, CPU, PyTorch 2.15.0 / torchvision 0.29.2. B — Python 3.11.9, dizüstü NVIDIA GPU, PyTorch 2.14.1+cu130 / torchvision 0.29.1. Sürümler `requirements.txt` dosyasındadır.
- **Önceden eğitilmiş ağırlıklar:** `torchvision.models.MobileNet_V2_Weights.DEFAULT` (= `IMAGENET1K_V2`).
- **Ortak eğitim protokolü (`common.fit`):** en fazla 25 epoch, doğrulama makro-F1’ine göre sabır 5 ile erken durdurma, en iyi epoch ağırlıklarının geri yüklenmesi.
- **A ile B arasındaki farklar (bilinçli olarak belgelenmiştir):** A: AdamW + kosinüs takvimi, yığın 128, RandomAffine + ColorJitter artırması. B: Adam (ağırlık azaltma yok, takvim yok), yığın 16, yalnızca RandomRotation(10); omurgadaki BatchNorm katmanları değerlendirme modunda tutulur.

## Sonuçlar (resmî test kümesi, 3 tohum, ort. ± SS)

| Model | Test makro-F1 | Test doğruluk |
|---|---|---|
| Çoğunluk sınıfı | 0.0025 | 0.0570 |
| Lojistik regresyon | 0.7481 | 0.8130 |
| **A. Sıfırdan CNN** | **0.7617 ± 0.0161** | **0.8409 ± 0.0217** |
| B1. Yalnızca baş | 0.4509 ± 0.0068 | 0.5325 ± 0.0099 |
| B2. Kısmi ince ayar | 0.5747 ± 0.0246 | 0.6617 ± 0.0164 |
| B3. Tam ince ayar | 0.7038 ± 0.0188 | 0.7920 ± 0.0168 |

Bozulmuş test görüntülerinde (3 şiddetin ortalaması) B3 her bozulmada daha az düşer ve bulanıklık (0.4990’a karşı A 0.4669) ile gürültüde (0.3469’a karşı 0.2940) A’yı geçer. Ayrıntılar: `figures/final_comparison.csv`, `figures/corruption_all_runs.csv` (A), `figures/B_test_results.csv`, `figures/B_corruption_summary.csv` (B) ve rapor §9–§10.

## Depo içeriği

```
├─ AssiaAboShar_23040301135_HalaJnad_23040301005_Pixora_FET312_1.ipynb   veri, temel modeller, A
├─ AssiaAboShar_23040301135_HalaJnad_23040301005_Pixora_FET312_2.ipynb   B (B1, B2, B3)
├─ AssiaAboShar_23040301135_HalaJnad_23040301005_Pixora_FET312_3.ipynb   test, bozulmalar, hata analizi (A ve temel modeller)
├─ common.py          ortak kod: bölünme, eğitim döngüsü, metrikler, sonuç kaydı (değiştirilmemeli)
├─ models_a.py        A modeli (SmallCNN)
├─ models_b.py        B modeli (MobileNetV2, B1/B2/B3)
├─ corruptions.py     bozulma fonksiyonu: parlaklık (karartma), bulanıklık, gürültü, düşük çözünürlük
├─ splits.json        eğitim/doğrulama indeksleri      ├─ stats.json   A için normalleştirme (yalnızca eğitimden)
├─ requirements.txt   ├─ configs/   seçilen A ayarları
├─ results/           her eğitimin JSON sonucu (results/test/ not defteri 3 çalışınca oluşur)
├─ checkpoints/       A ve B model ağırlıkları (.pt)
├─ figures/           şekiller ve tablolar (CSV); B_*.csv / B_*.png: B’nin test sonuçları (Hala’nın günlüğünden)
├─ AssiaAboShar_23040301135_HalaJnad_23040301005_Pixora_FET312_4.ipynb   B’nin özgün eğitim, test ve bozulma çalıştırması (Hala; çıktılarıyla)
├─ …_Pixora_FET312_ProjectReport.pdf   rapor (PDF)
├─ …_Pixora_FET312_Presentation.pptx  PowerPoint sunumu
└─ …_Pixora_FET312_Presentation.mp4   sunum videosu (≤ 10 dk)
```

## Veri seti

GTSRB dosyaları bu deponun **Releases** bölümünde (`v1.0-data`) yayımlanmıştır, çünkü GitHub 100 MB’tan büyük dosyaları depoya kabul etmez:

- `GTSRB-Training_fixed.zip` (eğitim, 26.640 görüntü)
- `GTSRB_Final_Test_Images.zip` ve `GTSRB_Final_Test_GT.zip` (resmî test, 12.630 görüntü)

Not defterleri veriyi `torchvision.datasets.GTSRB(root="data", download=True)` ile kendiliğinden indirir; elle kurmak için üç ZIP dosyasını `data/gtsrb/` klasörüne koymak yeterlidir. Kaynak: Ruhr-Universität Bochum, https://benchmark.ini.rub.de/ (araştırma amaçlı serbest).

## Notlar

- B’nin ilk sürümlerinden birinde dondurulmuş BatchNorm katmanları tohumlar arasında tutarsızdı ve bu sürüm test kümesinde de değerlendirilmişti. Hata düzeltildi, B yeniden eğitildi; hiçbir ayar test sonucuna göre seçilmedi (rapor §9.3).
- B sonuç dosyalarının ilk sürümünde `config` alanına yanlışlıkla `"batch_size": 128` yazılmıştı; gerçek değer 16’dır. Not defteri 2’deki “Record correction” hücresi bu alanı düzeltir, metriklere dokunmaz.
- B1’in veri verimliliği deneyi (%10, %25) zaman yetmediği için yapılamadı; not defteri 2 bu deneyin kodunu içerir.

**Sunum videosu (YouTube):** https://youtu.be/7ZrEQNQ98Bk  
**Video dosyası:** `AssiaAboShar_23040301135_HalaJnad_23040301005_Pixora_FET312_Presentation.mp4`
