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

### P1 sonucu (2 Aralık 2026, öngörü metni değiştirilmedi)

Tümör-negatif AUC, seed ortalaması, %95 bootstrap GA (`summary2_k.txt`, `diag_summary.csv`):

| k | seed | ITC | mikro | makro | etkin komşu (exp entropi) |
|---|---|---|---|---|---|
| 2 | 3 | 0,736 | 0,931 | 0,990 | 1,28 |
| 6 | 3 | 0,687 | 0,935 | 0,988 | 2,04 |
| 12 | 3 | 0,740 | 0,938 | 0,990 | 2,52 |
| 32 | 1 | 0,662 | 0,936 | 0,990 | 14,7 |

- Mikro kısmı **yanlışlandı**: k=32'de mikro k=6'dan düşük değil (+0,001 [-0,019; +0,022]).
- ITC kısmı tutarsız: k=12 (3 seed) k=2 ile aynı düzeyde; k ile tek yönlü bir ilişki yok.
- Ek gözlem (sonradan): k=2-12 arasında etkin komşu sayısı yalnızca 1,3-2,5; dikkat, resmi koddaki
  formül nedeniyle neredeyse tek komşuya kilitli. Nominal k bu aralıkta karışım miktarını belirlemiyor.
  Bu açıklama sonuca bakılarak üretildi; ayrı bir öngörüyle (P2) sınanmalı.
