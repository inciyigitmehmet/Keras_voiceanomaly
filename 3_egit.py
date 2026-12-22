"""Adım 3: Autoencoder'ı kur ve yalnızca normal seslerle eğit."""
import os

os.environ["KERAS_BACKEND"] = "torch"  # keras yüklenmeden önce ayarlanmalı

from pathlib import Path

import keras
import numpy as np
import torch
from keras import layers

KLASOR = Path(__file__).parent
keras.utils.set_random_seed(0)
print("Cihaz:", torch.cuda.get_device_name() if torch.cuda.is_available() else "CPU")

x = np.load(KLASOR / "data" / "mel.npz")["egitim"]
x = x.reshape(-1, x.shape[-1])  # tüm kliplerin pencereleri tek listede

model = keras.Sequential(
    [
        keras.Input((x.shape[1],)),
        layers.Dense(64, activation="relu"),
        layers.Dense(64, activation="relu"),
        layers.Dense(8, activation="relu"),  # darboğaz: 320 sayı 8 sayıya sıkışır
        layers.Dense(64, activation="relu"),
        layers.Dense(64, activation="relu"),
        layers.Dense(x.shape[1]),
    ]
)
model.compile(optimizer="adam", loss="mse")
model.summary()

# Girdi de hedef de x: model kendi girdisini geri üretmeyi öğrenir.
# validation_split son %10'u, yani hiç eğitilmeyen 20 klibi ayırıp ezberlemeyi izler.
model.fit(x, x, epochs=30, batch_size=512, validation_split=0.1, verbose=2)
model.save(KLASOR / "data" / "autoencoder.keras")
