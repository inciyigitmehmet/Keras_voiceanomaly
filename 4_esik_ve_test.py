"""Adım 4 ve 5: Eşiği belirle, sonra normal ve arızalı seslerin ayrılıp ayrılmadığını test et."""
import os

os.environ["KERAS_BACKEND"] = "torch"  # keras yüklenmeden önce ayarlanmalı

from pathlib import Path

import keras
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import LogFormatter

KLASOR = Path(__file__).parent
veri = np.load(KLASOR / "data" / "mel.npz")
model = keras.models.load_model(KLASOR / "data" / "autoencoder.keras")


def klip_hatasi(ad):
    """Her 10 saniyelik klip için tek sayı: girdi ile modelin çıktısı arasındaki ortalama kare fark."""
    x = veri[ad]
    cikti = model.predict(x.reshape(-1, x.shape[-1]), batch_size=4096, verbose=0).reshape(x.shape)
    return ((x - cikti) ** 2).mean(axis=(1, 2))


# Eşik: modelin eğitimde görmediği normal seslerin %95'i bu hatanın altında kalıyor.
esik = np.percentile(klip_hatasi("esik"), 95)

normal, arizali = klip_hatasi("test_normal"), klip_hatasi("test_arizali")
# AUC: rastgele bir arızalı sesin hatasının rastgele bir normal sesinkinden büyük olma olasılığı.
auc = (arizali[:, None] > normal).mean()

print(f"Eşik: {esik:.3f}")
print(f"Normal sesler:  ortanca hata {np.median(normal):.3f}, {(normal > esik).sum()}/{len(normal)} yanlış alarm")
print(f"Arızalı sesler: ortanca hata {np.median(arizali):.3f}, {(arizali > esik).sum()}/{len(arizali)} yakalandı")
print(f"AUC: {auc:.3f} (0.5 = yazı tura, 1.0 = kusursuz)")

hepsi = np.concatenate([normal, arizali])
araliklar = np.geomspace(hepsi.min(), hepsi.max(), 40)
fig, eksen = plt.subplots(figsize=(8, 4), layout="constrained")
eksen.hist(normal, araliklar, color="#257de0", alpha=0.8, edgecolor="white", label="Normal")
eksen.hist(arizali, araliklar, color="#f47230", alpha=0.8, edgecolor="white", label="Arızalı")
eksen.axvline(esik, color="#191919", linestyle="--", linewidth=1.5, label=f"Eşik ({esik:.2f})")
eksen.set_xscale("log")
eksen.xaxis.set_major_formatter(LogFormatter())
eksen.xaxis.set_minor_formatter(LogFormatter())
eksen.set(title="Modelin geri üretme hatası", xlabel="Klip başına hata (log ölçek)", ylabel="Klip sayısı")
eksen.spines[["top", "right"]].set_visible(False)
eksen.legend(frameon=False)
fig.savefig(KLASOR / "gorseller" / "hata_dagilimi.png", dpi=150)
