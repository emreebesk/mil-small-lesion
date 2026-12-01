# Önceden yazılmış öngörüler

Deney koşulmadan önce yazılır ve commit edilir; sonuç geldikten sonra değiştirilmez.

## P1 — Komşu sayısının etkisi lezyon boyutuna göre doyar (1 Aralık 2026)

Dayanak (`src/lesion_stats.py`, tümör ağırlıklı yama = en az %25'i tümör, medyan [IQR]):
ITC 1 [0-2], mikro 23 [9-52], makro 1222 [364-3546] yama.

Öngörü: WiKG'de k, bir lezyonun tümör yama sayısını aştığında komşu kümesine artık tümör
yaması eklenemez; tümör-negatif AUC'deki kayıp o noktadan sonra düzleşir.

- ITC: kırılma k≈2-6 arasında; k=12 ve üstü k=6 ile aynı düzeyde (≈0,69-0,72).
- Mikro: k=12'ye kadar etkilenmez (gözlendi); k=32'de düşmeye başlar (k=6'ya göre ≥0,01 kayıp).
- Makro: k=32'de de değişmez.

Yanlışlama: k=32'de mikro AUC k=6'dan düşük değilse, komşu sayısı üzerinden seyrelme
mikro için geçerli değildir ve ITC'deki k=2 kazancı başka bir nedene (ör. dikkat formülü) bağlanmalıdır.
