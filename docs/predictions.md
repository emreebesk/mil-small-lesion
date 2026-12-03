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

## P0 — Ana bulgu epoch seçim kuralına bağlı değil (3 Aralık 2026)

Bağlam: Önceki koşularda epoch, val macro-F1 ile seçildi. Val katında ~10 ITC slaytı olduğu için
bu kural gürültülü; WiKG bazı katlarda epoch 0-1'i seçti. Yeni protokol: erken durdurma yok,
50 epoch, her epoch val ve test olasılıkları kaydediliyor (`--patience 0 --save-epoch-preds`).
Epoch'u yalnızca val'e bakan kurallar seçer (`src/select_epoch.py`, eşitlikte en erken epoch):

- `auc` (**birincil**): val makro OvR AUC en yüksek. Gerekçe: test metriğimiz gibi eşiksiz,
  sınıflara eşit ağırlık veriyor; macro-F1 gibi ITC eşiğine aşırı duyarlı değil.
- `nll`: val çapraz entropi en düşük.
- `f1`: val macro-F1 en yüksek (eski kural).
- `f1_floor5`: val macro-F1 en yüksek, epoch >= 5.
- `last`: son epoch.

Kurallar ve birincil kural sonuçlar görülmeden sabitlendi. Sonradan eklenen bir kural olursa
"sonradan" diye etiketlenir.

Koşular (seed 0, 5 bölünme): ABMIL ve WiKG k=6 (resmi formül, attn okuma, mean_mix açık).
Klasörler: `p0_abmil_s{k}`, `p0_wikg6_s{k}`.

Öngörü (tümör-negatif AUC, OOF birleştirilmiş, WiKG − ABMIL):
1. Birincil kuralda ITC farkı <= -0,03.
2. Beş kuralın en az dördünde ITC farkı < 0.
3. Birincil kuralda mikro ve makro için |fark| < 0,02.
4. Kat içi AUC'de (`src/checks.py`) birincil kuralın ITC farkı da < 0.

Yanlışlama: Birincil kuralda ITC farkı > -0,01 ise ya da en az üç kuralda fark >= 0 ise ana bulgu
seçim kuralına bağlıdır. O durumda "WiKG ITC'de geride kalıyor" iddiası geri çekilir ve yerine
seçim kararlılığı tartışılır.
Not: Tek seed; GA'nın geniş olması ve 0'ı kapsaması beklenir. Bu tek başına yanlışlama sayılmaz;
nokta tahmini ve yön değerlendirilir, kesinlik için seed eklenir.

## P2 — Karıştırmanın hangi parçası ITC'yi seyreltiyor? (3 Aralık 2026)

Her koşu P0'daki WiKG k=6'dan tek bir şeyi değiştirir. Karşılaştırma birincil kuralla
(`auc`), WiKG k=6 (P0) referans alınarak yapılır. Seed 0.

**P2a — mean_mix kapalı** (`--no-mean-mix`, klasör `p0_wikg6_nomix_s{k}`).
Resmi kodda her yama, komşu hesabından önce slayt ortalamasıyla yarı yarıya karıştırılıyor:
x <- (x + ortalama) / 2. Bu, bağlamın en kaba biçimi: her yamaya aynı slayt ortalaması ekleniyor
ve yamalar arasındaki fark yarıya iniyor.
- Öngörü: ITC AUC artar, fark >= +0,02. Mikro ve makro için |fark| < 0,02.
  Etkin komşu sayısı belirgin değişmez (|fark| < 0,5).
- Yanlışlama: ITC artışı < +0,01 ise küresel ortalama karışımı ITC kaybının kaynağı değildir;
  aday olarak komşu toplama katmanı kalır (P2b ve kapı deneyleri).

**P2b — makaledeki dikkat formülü** (`--fix-einsum`, klasör `p0_wikg6_fix_s{k}`).
Resmi kod dikkat skorunu iç çarpım yerine (Σ Nb)·(Σ kapı) ile hesaplıyor; dikkat 1-3 komşuya
kilitleniyor (P1 sonucu).
- Mekanizma öngörüsü: k=6'da etkin komşu sayısı artar (2,04'ten en az 2,5'e).
- Sonuç öngörüsü: ITC iyileşmez (fark <= +0,01). Gerekçe: dikkat daha çok komşuya yayılırsa
  karışım artar; seyrelme hipotezine göre bu ITC'ye yaramaz.
- Yanlışlama: ITC farkı >= +0,03 ise koddaki kilitlenme ITC'yi bizzat bozuyor demektir.
- Koddaki formül farkının (iddia C) makalede ayrı bir bulgu sayılması için ölçüt:
  |ITC farkı| >= 0,03 (yön ne olursa olsun). Altında kalırsa yalnızca dipnot.

## P4 — Yazarların okuma katmanı: mean pooling (3 Aralık 2026)

WiKG yazarları son modelde mean pooling kullandıklarını söylüyor (GitHub issue #5); biz attn
kullandık (ABMIL ile aynı türden okuma, fark yalnızca çizge katmanı olsun diye). Koşu:
`--pool mean`, WiKG k=6, seed 0, klasör `p0_wikg6_mean_s{k}`. Referans: P0'daki WiKG k=6 (attn).
- Öngörü: ITC AUC (mean) <= ITC AUC (attn) - 0,03. Gerekçe: ortalamada tek bir ITC yaması
  slayt vektörünün ~1/6.400'ü kadar yer tutar. Mikro için fark <= +0,01 (iyileşmez).
  Makro için |fark| < 0,02.
- Yanlışlama: ITC (mean) >= ITC (attn) ise okuma katmanı seyrelmenin kaynağı değildir ve
  yazarların ayarı ITC için bizimkinden iyi demektir; ana karşılaştırma mean ile tekrarlanır.

## K1 — ITC karar metrikleri (sonradan kontrol, öngörü değil)

RLT (ICLR 2027 başvurusu) ve Dual-HGNet (CVPR 2026) ITC'yi argmax F1 ile raporluyor; RLT'de
WiKG ITC F1'de ABMIL'in önünde (15,1'e 0). Bizim tahminlerimizde ITC argmax F1/recall/precision,
ITC OvR AUC ve ITC slaytlarının atandığı sınıflar `src/checks.py` ile raporlanır. Karışıklık
matrisleri daha önce ekrana basıldığı için bu bir öngörü değildir.

## K1 ve ek kontrollerin sonucu (3 Aralık 2026, eski koşular, 3 seed; `checks_eski.txt`)

Bunlar öngörü değil, sonradan yapılan kontroller.

- **ITC argmax F1:** ABMIL 0,012 (koşu başına toplam ~1 ITC tahmini), WiKG k=6 0,119
  (~13 ITC tahmini, 54 ITC slaytının ~4'ü doğru). RLT'deki desenle aynı (WiKG 15,1'e ABMIL 0).
  Aynı tahminlerde ITC OvR AUC ABMIL 0,767, WiKG 0,715; tümör-negatif AUC de ABMIL lehine.
  Yani bizim veride karar (argmax F1) ve ayırt etme (AUC) ters yönde. İki model de ITC
  slaytlarının ~42'sini negatif sanıyor.
- **Kat içi tümör-negatif AUC (ITC, WiKG − ABMIL):** k=2 -0,009 [-0,067, +0,043];
  k=6 -0,054 [-0,101, -0,006]; k=12 +0,009 [-0,036, +0,051]; k=32 -0,016 [-0,069, +0,036].
  Birleştirilmiş OOF'ta her k'da görülen farkın (-0,03 ile -0,11) bir kısmı, katların farklı
  kalibre olmuş modellerini birleştirmekten geliyor. P1 sonucundaki "WiKG her k'da geride"
  ifadesi kat içi ölçümde yalnızca k=6 için geçerli. Mikro ve makroda fark yok.
- **Yama sayısı <= 12.000 olan slaytlar (birleştirilmiş OOF):** ITC farkı k=6 -0,086
  [-0,151, -0,021], k=32 -0,111 [-0,191, -0,037], k=2 -0,036, k=12 -0,026; tüm veridekine
  benzer. Eğitim (en fazla 12.000 yama) ile test arasındaki çizge yoğunluğu farkı ITC farkını
  açıklamıyor.
- **Seçilen epoch (val macro-F1):** WiKG'de 50 koşu-bölünmenin 4'ünde epoch 0-1
  (k=12 s3, k=32 s1 ve s3, k=6 seed2 s1); ABMIL'de 15'in hiçbirinde (en erken epoch 4).
