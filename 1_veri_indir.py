"""Adım 1: MIMII veri setinden küçük bir parça indir.

Zip'in tamamı 10 GB. Zenodo bir dosyanın istenen bayt aralığını verebildiği için
önce zip'in sonundaki içindekiler listesini, sonra yalnızca seçilen sesleri indiriyoruz.
"""
import http.client
import io
import random
import struct
import time
import urllib.request
import zipfile
import zlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import soundfile as sf

URL = "https://zenodo.org/records/3384388/files/6_dB_fan.zip?download=1"
MAKINE = "id_02"  # zip'te dört ayrı fan var: id_00, id_02, id_04, id_06
VERI = Path(__file__).parent / "data"


def indir(bas, son):
    """Zip'in [bas, son) baytlarını indirir."""
    istek = urllib.request.Request(URL, headers={"Range": f"bytes={bas}-{son - 1}"})
    for bekle in (5, 20, 60, 60, None):
        try:
            with urllib.request.urlopen(istek, timeout=60) as yanit:
                if yanit.status != 206:
                    raise RuntimeError("Sunucu parça yerine dosyanın tamamını gönderiyor")
                return yanit.read()
        except (OSError, http.client.HTTPException):  # kopan bağlantı veya dakikalık istek sınırı
            if bekle is None:
                raise
            time.sleep(bekle)


class UzakZip(io.RawIOBase):
    """zipfile modülü uzaktaki zip'i yerel dosya gibi okuyabilsin diye."""

    def __init__(self):
        with urllib.request.urlopen(urllib.request.Request(URL, method="HEAD"), timeout=60) as yanit:
            self.boyut = int(yanit.headers["Content-Length"])
        self.konum = 0

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.konum

    def seek(self, kayma, nereden=io.SEEK_SET):
        self.konum = kayma + (0, self.konum, self.boyut)[nereden]
        return self.konum

    def readinto(self, tampon):
        son = min(self.konum + len(tampon), self.boyut)
        if son <= self.konum:
            return 0
        parca = indir(self.konum, son)
        tampon[: len(parca)] = parca
        self.konum = son
        return len(parca)


def kaydet(gorev):
    bilgi, klasor = gorev
    hedef = VERI / klasor / Path(bilgi.filename).name
    if hedef.exists():
        return
    # Zip içinde her dosyanın önünde 30 bayt + dosya adı + ek alan uzunluğunda bir başlık durur.
    ham = indir(bilgi.header_offset, bilgi.header_offset + bilgi.compress_size + 1024)
    ad, ek = struct.unpack("<HH", ham[26:30])
    wav = zlib.decompress(ham[30 + ad + ek :][: bilgi.compress_size], -15)
    if zlib.crc32(wav) != bilgi.CRC:
        raise ValueError(f"{bilgi.filename} bozuk indi")
    ses, hiz = sf.read(io.BytesIO(wav), dtype="int16")
    sf.write(hedef, ses[:, 0], hiz)  # kayıt 8 mikrofonlu, ilki yeterli


with zipfile.ZipFile(io.BufferedReader(UzakZip(), 1 << 20)) as z:
    sesler = [b for b in z.infolist() if f"/{MAKINE}/" in b.filename and b.filename.endswith(".wav")]
normal = [b for b in sesler if "/normal/" in b.filename]
arizali = [b for b in sesler if "/abnormal/" in b.filename]
print(f"{MAKINE}: {len(normal)} normal, {len(arizali)} arızalı ses var", flush=True)

rastgele = random.Random(0)  # sabit tohum: her çalıştırmada aynı sesler seçilir
normal = rastgele.sample(normal, 400)
gorevler = (
    [(b, "egitim") for b in normal[:200]]
    + [(b, "esik") for b in normal[200:300]]
    + [(b, "test_normal") for b in normal[300:]]
    + [(b, "test_arizali") for b in rastgele.sample(arizali, 100)]
)
for klasor in ("egitim", "esik", "test_normal", "test_arizali"):
    (VERI / klasor).mkdir(parents=True, exist_ok=True)

with ThreadPoolExecutor(12) as havuz:
    for i, _ in enumerate(havuz.map(kaydet, gorevler), 1):
        if i % 50 == 0:
            print(f"{i}/{len(gorevler)} ses indi", flush=True)
