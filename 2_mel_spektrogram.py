"""Adım 2: Sesleri log-mel spektrograma çevir ve autoencoder'a girecek vektörlere böl."""
from pathlib import Path

import librosa
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap

KLASOR = Path(__file__).parent
N_FFT, HOP, N_MELS = 1024, 512, 64  # 64 ms'lik pencere, 32 ms'lik adım, 64 frekans bandı
KARE = 5  # yan yana 5 kare, yaklaşık 0,2 saniye


def log_mel(wav):
    ses, hiz = librosa.load(wav, sr=None)
    mel = librosa.feature.melspectrogram(y=ses, sr=hiz, n_fft=N_FFT, hop_length=HOP, n_mels=N_MELS)
    return librosa.power_to_db(mel)  # (64 bant, 313 kare)


def pencerele(spek):
    """(64, 313) spektrogramı 309 vektöre çevirir; her vektör 5 kare x 64 bant = 320 sayı."""
    return np.stack([spek[:, i : i + KARE].T.ravel() for i in range(spek.shape[1] - KARE + 1)])


parcalar = {}
for ad in ("egitim", "esik", "test_normal", "test_arizali"):
    wavlar = sorted((KLASOR / "data" / ad).glob("*.wav"))
    parcalar[ad] = np.stack([pencerele(log_mel(w)) for w in wavlar]).astype("float32")
    print(f"{ad:13} (klip, pencere, sayı) = {parcalar[ad].shape}")

# Bantları aynı ölçeğe getir. Ortalama ve yayılım yalnızca eğitim seslerinden hesaplanır,
# yoksa test verisinin bilgisi eğitime sızar.
ort, std = parcalar["egitim"].mean((0, 1)), parcalar["egitim"].std((0, 1))
np.savez(KLASOR / "data" / "mel.npz", **{ad: (x - ort) / std for ad, x in parcalar.items()})

# Bir normal ve bir arızalı sesi aynı renk ölçeğiyle yan yana çiz.
ornekler = {
    baslik: log_mel(min((KLASOR / "data" / ad).glob("*.wav")))
    for ad, baslik in (("test_normal", "Normal fan"), ("test_arizali", "Arızalı fan"))
}
en_az, en_cok = min(s.min() for s in ornekler.values()), max(s.max() for s in ornekler.values())
mavi = LinearSegmentedColormap.from_list("mavi", ["#cce3fd", "#338ced", "#0e3d7e"])
fig, eksenler = plt.subplots(1, 2, figsize=(10, 3.6), sharey=True, layout="constrained")
for eksen, (baslik, spek) in zip(eksenler, ornekler.items()):
    resim = librosa.display.specshow(
        spek, sr=16000, hop_length=HOP, x_axis="time", y_axis="mel", ax=eksen, cmap=mavi, vmin=en_az, vmax=en_cok
    )
    eksen.set(title=baslik, xlabel="Zaman (saniye)", ylabel="Frekans (Hz)")
eksenler[1].set_ylabel("")
fig.colorbar(resim, ax=eksenler, label="Ses gücü (dB)")
(KLASOR / "gorseller").mkdir(exist_ok=True)
fig.savefig(KLASOR / "gorseller" / "mel.png", dpi=150)
