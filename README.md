# Makine sesinden arıza tespiti

Bir fanın sesinden arızalı olup olmadığını anlamaya çalışan, adım adım kurulmuş küçük bir Keras projesi.

Model yalnızca normal fan seslerini kopyalamayı öğrenir. Arızalı bir ses geldiğinde onu iyi kopyalayamaz. Kopyalama hatası bir eşiği aşarsa ses "arızalı" sayılır. Eğitim için arızalı ses gerekmez. Bu önemlidir, çünkü gerçek hayatta arıza kaydı bulmak zordur.

## Sonuç

Tek bir fanın (`id_02`) en az gürültülü kayıtlarında (6 dB), modelin hiç görmediği 200 seste:

| Ölçü | Sonuç |
|---|---|
| Yakalanan arızalı ses | 100 / 100 |
| Normal seste yanlış alarm | 8 / 100 |
| AUC (0,5 yazı tura, 1,0 kusursuz) | 0,985 |

![Normal ve arızalı seslerde modelin hatası](gorseller/hata_dagilimi.png)

[MIMII makalesindeki](https://arxiv.org/abs/1909.09347) referans model aynı fanda ve aynı gürültü düzeyinde 0,99 AUC almıştır. Bu fan kolay bir örnektir. Makalede `id_00` fanı 6 dB'de 0,75'te kalır, en gürültülü kayıtlarda (-6 dB) 0,57'ye düşer.

## Çalıştırma

[uv](https://docs.astral.sh/uv/) ve yaklaşık 4 GB boş disk gerekir.

```powershell
git clone https://github.com/inciyigitmehmet/Keras_voiceanomaly.git
cd Keras_voiceanomaly
uv venv --python 3.12
uv pip install -r requirements.txt --torch-backend=auto
.venv\Scripts\python 1_veri_indir.py
.venv\Scripts\python 2_mel_spektrogram.py
.venv\Scripts\python 3_egit.py
.venv\Scripts\python 4_esik_ve_test.py
```

`--torch-backend=auto`, ekran kartına uygun PyTorch sürümünü seçer. Keras burada TensorFlow yerine PyTorch üzerinde çalışır, çünkü TensorFlow 2.11'den beri Windows'ta GPU'yu doğrudan desteklemiyor.

## Adımlar: ne yapılıyor, neden

### 1. Veriyi indirme (`1_veri_indir.py`)

**Ne:** 10 GB'lık `6_dB_fan.zip` dosyasının içinden tek bir fana (`id_02`) ait 500 ses seçilip indirilir. Zip'in tamamı inmez. Her ses 10 saniyedir ve 8 mikrofondan yalnızca ilki saklanır.

| Klasör | İçerik | Ne işe yarar |
|---|---|---|
| `egitim` | 200 normal ses | Modelin gördüğü tek veri |
| `esik` | 100 normal ses | Eşiği seçmek |
| `test_normal` | 100 normal ses | Son sınav: yanlış alarm veriyor mu? |
| `test_arizali` | 100 arızalı ses | Son sınav: arızayı yakalıyor mu? |

**Neden dört grup:** Model eğitimde gördüğü sesleri daha iyi kopyalar. Eşiği o seslerle seçersek eşik fazla düşük çıkar. Test seslerine erken bakarsak da sonuç olduğundan iyi görünür.

### 2. Sesi mel spektrograma çevirme (`2_mel_spektrogram.py`)

![Normal ve arızalı fanın mel spektrogramı](gorseller/mel.png)

Koyu renk güçlü ses demektir. Bu örnekte arızalı fanın 1000 Hz üstü daha zayıftır.

**Ne:** 160.000 sayılık ses dalgası bir resme dönüşür: hangi anda, hangi frekans, ne kadar güçlü. Resim 64 frekans bandı ve 313 zaman karesinden oluşur. Yan yana 5 kare (yaklaşık 0,2 saniye) birleştirilince 320 sayılık bir vektör çıkar. Her sesten 309 vektör elde edilir.

**Neden:** Sürtünme veya tıkırtı gibi arızalar ham dalgada zor, frekanslarda kolay görülür. Mel ölçeği bantların çoğunu alçak frekanslara ayırır. Desibel, zayıf seslerin güçlülerin yanında kaybolmasını önler. 5 kareyi birleştirmek, sesin kısa süredeki değişimini de modele gösterir.

Son olarak bütün sayılar aynı ölçeğe getirilir. Bu ölçek yalnızca eğitim seslerinden hesaplanır, yoksa test verisinin bilgisi eğitime sızar.

### 3. Autoencoder'ı kurma ve eğitme (`3_egit.py`)

**Ne:** Katmanlar 320, 64, 64, **8**, 64, 64, 320 şeklindedir. Modelin girdisi ile hedefi aynı vektördür.

**Neden:** Ortadaki 8 sayılık darboğaz, girdinin olduğu gibi geçmesini engeller. Model 320 sayıyı 8 sayıdan geri kurmak için normal fan sesinin genel yapısını öğrenmek zorunda kalır. Arızalı ses bu yapıya uymadığı için hatası büyür.

### 4. Eşiği belirleme (`4_esik_ve_test.py`)

**Ne:** Her ses için tek bir sayı hesaplanır: girdi ile modelin çıktısı arasındaki ortalama kare fark. `esik` klasöründeki 100 normal sesin %95'i hangi değerin altında kalıyorsa eşik odur.

**Neden:** %95 seçmek, normal seslerin yaklaşık %5'inde yanlış alarmı kabul etmek demektir. Eşik yükselirse yanlış alarm azalır, kaçan arıza artar.

### 5. Test (`4_esik_ve_test.py`)

**Ne:** Eşik, modelin hiç görmediği 100 normal ve 100 arızalı sese uygulanır.

**Neden iki ölçü:** Yakalama ve yanlış alarm sayıları seçilen eşiğe bağlıdır. AUC ise eşikten bağımsızdır: rastgele bir arızalı sesin hatasının rastgele bir normal sesinkinden büyük olma olasılığıdır. 0,5 yazı tura, 1,0 kusursuz demektir.

## Veri seti

Harsh Purohit, Ryo Tanabe, Kenji Ichige, Takashi Endo, Yuki Nikaido, Kaori Suefusa ve Yohei Kawaguchi, [MIMII Dataset](https://doi.org/10.5281/zenodo.3384388) (sürüm: public 1.0), [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). Ses dosyaları bu repoda yoktur, `1_veri_indir.py` onları Zenodo'dan indirir.
