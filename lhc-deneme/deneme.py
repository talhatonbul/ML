import h5py
import numpy as np
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler

with h5py.File("background_for_training.h5", "r") as dosya:
    print("Dosyadaki alanlar:", list(dosya.keys()))
    veri = dosya["Particles"]
    print("Verinin tam boyutu:", veri.shape)
    olaylar = veri[:5000, :, :3].astype("float32")

if olaylar.shape != (5000, 19, 3):
    raise ValueError(f"Beklenmeyen örnek boyutu: {olaylar.shape}")

x = olaylar.reshape(5000, 57)
olcek = StandardScaler().fit(x[:4000])
egitim = olcek.transform(x[:4000])
test = olcek.transform(x[4000:])

# Otoenkoder, girdiyi yeniden oluşturmayı öğrenir.
model = MLPRegressor(
    hidden_layer_sizes=(24, 8, 24),
    max_iter=50,
    early_stopping=True,
    random_state=42,
)
model.fit(egitim, egitim)

tahmin = model.predict(test)
kare_hata = ((test - tahmin) ** 2).reshape(-1, 19, 3)
skorlar = kare_hata.mean(axis=(1, 2))

gruplar = {
    "Eksik enine momentum": slice(0, 1),
    "Elektronlar": slice(1, 5),
    "Müonlar": slice(5, 9),
    "Jetler": slice(9, 19),
}

print(f"İlk test olayının skoru: {skorlar[0]:.6f}")
for ad, aralik in gruplar.items():
    katki = kare_hata[0, aralik].sum() / 57
    print(f"  {ad}: {katki:.6f}")


from pathlib import Path

# Arka plan test olaylarının ilk yarısıyla eşiği belirle.
# Kalan yarısında arka planın ne kadarının geçtiğini ölç.
orta = len(skorlar) // 2
esik = np.quantile(skorlar[:orta], 0.95)
arka_plan_kabul = (skorlar[orta:] > esik).mean()

sinyal_yolu = Path(__file__).with_name("Ato4l_lepFilter_13TeV_filtered.h5")
with h5py.File(sinyal_yolu, "r") as dosya:
    sinyal = dosya["Particles"][:, :, :3].astype("float32")

# Eğitimde öğrendiğimiz ölçeği ve aynı modeli kullan.
sinyal_x = olcek.transform(sinyal.reshape(len(sinyal), 57))
sinyal_tahmin = model.predict(sinyal_x)
sinyal_hata = ((sinyal_x - sinyal_tahmin) ** 2).reshape(-1, 19, 3)
sinyal_skor = sinyal_hata.mean(axis=(1, 2))

secilen = sinyal_skor > esik
kacirilan = ~secilen

print(f"\nKarar eşiği: {esik:.6f}")
print(f"Ayrı arka plan örneğinde kabul oranı: {arka_plan_kabul:.1%}")
print(f"Seçilen sinyal: {secilen.sum()} / {len(sinyal)} ({secilen.mean():.1%})")
print(f"Kaçırılan sinyal: {kacirilan.sum()}")

for grup_adi, maske in [("Seçilen", secilen), ("Kaçırılan", kacirilan)]:
    if not maske.any():
        continue
    print(f"\n{grup_adi} sinyallerde skora ortalama katkı")
    for ad, aralik in gruplar.items():
        katki = sinyal_hata[maske, aralik, :].sum(axis=(1, 2)) / 57
        print(f"  {ad}: {katki.mean():.6f}")