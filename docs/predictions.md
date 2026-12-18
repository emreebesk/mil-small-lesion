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

## P0, P2a, P2b, P4 sonuçları (4 Aralık 2026; seed 0, 50 sabit epoch; `results/sel/`)

Bütün farklar tümör-negatif AUC, OOF birleştirilmiş, %95 bootstrap GA. Tek seed olduğu için GA'lar geniş.

**P0 — WiKG k=6 − ABMIL, ITC**

| kural | ITC farkı |
|---|---|
| auc (birincil) | -0,030 [-0,112, +0,052] |
| nll | -0,017 [-0,081, +0,047] |
| f1 | -0,050 [-0,139, +0,033] |
| f1_floor5 | -0,050 (f1 ile aynı epoch'lar seçildi) |
| last | -0,067 [-0,146, +0,017] |

- Ölçüt 1 (birincil <= -0,03): tam eşikte (-0,030); yuvarlamaya bağlı, açıkça sağlandı denemez.
- Ölçüt 2 (en az 4 kuralda < 0): sağlandı (5/5).
- Ölçüt 3 (mikro ve makro |fark| < 0,02): makro sağlandı (-0,000); mikro sağlanmadı
  (-0,027 [-0,047, -0,009]).
- Ölçüt 4 (kat içi < 0): sağlandı (-0,037 [-0,092, +0,018]).
- Yanlışlama koşulu tetiklenmedi. Farkın yönü kuraldan bağımsız; büyüklüğü küçük ve tek seed'de
  GA 0'ı kapsıyor. Yeni: temiz protokolde mikroda da fark var (kat içi -0,022 [-0,043, -0,003]);
  eski koşularda yoktu.

**P2a — mean_mix kapalı − WiKG k=6 (birincil kural)**: ITC -0,020 [-0,101, +0,057].
Öngörü (>= +0,02) tutmadı, yanlışlama eşiğinin (< +0,01) altında kaldı: **yanlışlandı**.
Slayt ortalamasıyla karıştırma ITC kaybının kaynağı değil. Etkin komşu 1,19 -> 1,10 (öngörüldüğü
gibi belirgin değişmedi). Mikro +0,001, makro -0,001.
Sonradan not: nll ve f1 kurallarında fark pozitif (+0,020, +0,061). Birincil kural önceden
seçildiği için hüküm değişmez.

**P2b — makaledeki dikkat formülü − WiKG k=6 (birincil kural)**
- Mekanizma: etkin komşu 1,19 -> 5,97; dikkat k=6 komşuya neredeyse eşit dağılıyor (maks dikkat
  0,94 -> 0,19). Öngörü (>= 2,5) sağlandı.
- Sonuç: ITC +0,019 [-0,057, +0,091]. Öngörülen "<= +0,01" sağlanmadı; yanlışlama eşiğine
  (>= +0,03) de ulaşmadı: **kararsız**. Kat içi nokta tahminleri 0,796'ya 0,760 (+0,036;
  eşleştirilmiş GA hesaplanmadı).
- İddia C ölçütü (|fark| >= 0,03, birincil kural) karşılanmadı: formül farkı makalede dipnot.
- Sonradan yorum: dikkat 1 komşudan 6 komşuya yayıldığı halde ITC kötüleşmedi. "Komşu karışımı
  ITC'yi seyreltir" hipotezinin basit hali desteklenmiyor.
- Etkin komşu ölçümü, eski kurala (val macro-F1) göre kaydedilen checkpoint'ten.

**P4 — mean pooling − attn, WiKG k=6 (birincil kural)**: ITC -0,052 [-0,144, +0,038]
(öngörü <= -0,03: sağlandı), mikro -0,025 (<= +0,01: sağlandı), makro -0,000 (sağlandı).
Yanlışlama tetiklenmedi: **desteklendi** (tek seed, GA 0'ı kapsıyor). ABMIL'e karşı mean pooling:
ITC -0,082 [-0,152, -0,011], kat içi -0,089 [-0,151, -0,032]; ITC slaytlarının 52/54'ü negatif
tahmin ediliyor.

**K1 tekrarı (sonradan, birincil kural)**: ITC argmax F1 ABMIL 0,036, WiKG k=6 0,030, mean_mix
kapalı 0,092, mean pooling 0,031, formül düzeltilmiş 0,121. Eski koşulardaki "WiKG F1'de ABMIL'in
önünde" deseni (0,119'a 0,012) bu seed'de tekrarlanmadı. ITC F1 bütün modellerde 0-0,12 arasında
ve bir-iki slayta bağlı.

## P5 — Öznitelik tavanı: CONCH yama özniteliğinde ITC sinyali var mı? (4 Aralık 2026, koşudan önce)

Neden: P2b ve P4'ten sonra kayıp mesaj geçişinde değil, okuma katmanında ve eğitim süresinde
görünüyor. Okuma tarafında bir yöntem önermeden önce, düzeltilecek bir boşluk olup olmadığını
bilmek gerekiyor. Öznitelik ITC yamasını zaten ayıramıyorsa hiçbir okuma yöntemi (ne seyrek
dikkat ne de XML ile dikkat denetimi; öznitelikler dondurulmuş) bunu düzeltemez.

Ölçüm (`src/oracle_probe.py`, `meta/patch_labels.csv.gz`):
- Oracle: her bölünmenin yalnızca eğitim slaytlarıyla eğitilen piksel etiketli yama sınıflandırıcısı.
  Pozitif = tümörlü eğitim slaytlarının çekirdek yamaları (merkezi tümörde ya da >= %25 tümör),
  slayt başına en çok 200. Negatif = negatif eğitim slaytlarından rastgele 200 yama. Birincil:
  lojistik regresyon; ikincil: MLP. Slayt skoru = en yüksek yama skoru.
- Zayıf denetim varsayımını bilerek çiğner; yöntem değil, üst sınır ölçümü. Test katının XML'i
  yalnızca sıra ölçümünde kullanılır, hiçbir eğitimde kullanılmaz.
- Δ = oracle LR (maks) − ABMIL (auc kuralı, seed 0), kat içi ITC-negatif AUC; bölünme içinde
  sınıfa göre tabakalı eşleştirilmiş bootstrap.

Öngörü: Δ >= +0,10. Alt kümelerde: çekirdek yaması olan ITC slaytlarında (33/47) oracle AUC
>= 0,90; çekirdek yaması olmayanlarda (14/47) oracle ile ABMIL farkı < 0,05.

Karar kuralı (sonuçtan önce yazıldı):
- Δ >= 0,10 ve GA alt sınırı > 0: boşluk MIL tarafında; yöntem okuma/eğitim tarafında aranır.
- Δ < 0,05: öznitelik tavanı. MIL tarafında yöntem önerilmez; öznitelik ya da çözünürlük değişir.
- Arada: karar P6'ya kalır.

Yanlışlama: Δ < 0,05.

## P6 — Model tümör yamasını buluyor mu? (4 Aralık 2026, koşudan önce)

Ölçüm: annotasyonlu ITC test slaytlarında tümöre değen yamalardan en iyisinin sırası; oracle
skoruna göre ve eğitilmiş modelin okuma dikkatine göre (ABMIL, WiKG formül düzeltilmiş).
Not: dikkat, eski kurala (val macro-F1) göre kaydedilen best.pt'den; birincil kuralın epoch'u değil.

Öngörü: en iyi tümör yamasını ilk %1'e koyan slayt oranı oracle'da >= %60, ABMIL'de <= %40.
WiKG ile ABMIL arasındaki fark 15 puandan az.

Karar kuralı: oracle oranı − ABMIL oranı >= 20 puan ise "model, özniteliğin ayırabildiği yamayı
bulamıyor" (okuma sorunu). 10 puandan az ise model bulunabileni buluyor; sorun özniteliktedir.

### P6 eki (4 Aralık 2026, 15:40; teşhis sonuçları görülmeden)

Sorun: seed 0 koşularında dikkat, eski kuralın (val macro-F1) kaydettiği best.pt'den ölçülüyor.
Bu epoch, birincil kuralın (auc) seçtiği epoch'tan çok uzak olabiliyor (`secilen_epochlar.txt`'de
bazı bölünmelerde auc 1-14, best.pt 46-49). Geç epoch'lar aşırı öğrenmiş ve ITC farkının büyüdüğü
bölge, dolayısıyla P6 o haliyle birincil kuralın modelini ölçmüyor.

Değişiklik: `train.py` artık kural epoch'larının ağırlıklarını `ckpt_{kural}.pt` olarak saklıyor.
- P6'nın birincil ölçümü: seed 1 ve 2 koşularının `ckpt_auc.pt` ağırlıkları (`--attn-ckpt ckpt_auc.pt`).
- Seed 0 best.pt ölçümü ikincil; "geç epoch" koşulu olarak raporlanır.
- Öngörü ve karar kuralı değişmedi.

## P5 ve P6 sonuçları (4 Aralık 2026; `results/oracle/summary.txt`, 8 dk)

**P5 — yanlışlandı.** Δ ITC (oracle LR maks − ABMIL, kat içi) = -0,024 [-0,086, +0,032].
Karar kuralı: **öznitelik tavanı**. Oracle MLP de aynı yerde (0,778; ABMIL 0,798).
- Mikro: Δ -0,020 [-0,041, -0,001]; ABMIL piksel etiketli oracle'dan iyi.
- Çekirdek yaması olan 33 ITC: oracle 0,804, ABMIL 0,821 (öngörü >= 0,90: tutmadı).
- Çekirdek yaması olmayan 14 ITC: oracle 0,752, ABMIL 0,797 (fark 0,045; öngörü < 0,05: sınırda tuttu).

**P6 — ikincil koşul (best.pt, geç epoch); birincil ölçüm seed 1-2 ckpt_auc ile bekleniyor.**
Tümör yamasını ilk %1'e koyan annotasyonlu ITC slaytı: oracle %91 (öngörü >= %60: tuttu),
ABMIL %74 (<= %40: tutmadı), WiKG k=6 %89, WiKG fix %81 (WiKG−ABMIL < 15 puan: k=6'da 15, tutmadı).
Oracle − ABMIL = 17 puan: iki eşiğin arasında, karar yok.

Sonradan yorum (öngörü değil):
- Tümör yaması kendi slaytında çoğunlukla en üstte (oracle'da %62 ilk sırada; WiKG k=6 dikkatinin
  tümör yamalarına düşen payı medyan 0,12, düzgün dağılımda 0,001). Buna rağmen slayt düzeyinde ITC
  AUC herkeste ~0,77-0,80. Darboğaz yamayı bulmak değil: ITC yamasının skoru, negatif slaytlardaki
  en şüpheli normal yamanın skorundan ayrışmıyor.
- WiKG ITC yamasına ABMIL'den fazla dikkat veriyor; "bağlam ITC'yi dikkatte bastırır" hipotezi
  dikkat düzeyinde desteklenmiyor. WiKG'nin ITC kaybı, varsa, dikkatten sonra.
- Sınırlamalar: oracle negatifleri rastgele çekildi (zor negatif yok); MIL tek seed; yalnızca merkez
  bilgisiyle ITC-negatif AUC 0,61 (sonradan kontrol), ABMIL'in bir kısmı kestirme olabilir.

## P7a — Tavan zor negatiflerle de sağlam mı? (4 Aralık 2026, koşudan önce)

Neden: P5'in oracle'ı negatifleri rastgele çekti. ITC'yi bozan şey negatif slaytlardaki tümöre
benzeyen yamalarsa, oracle bunları neredeyse hiç görmemiş olabilir; "öznitelik tavanı" hükmü
oracle'ın zayıflığından gelebilir.

Ölçüm: aynı oracle, tek tur zor negatif madenciliği (`--hard-neg 50`: her eğitim negatif slaytından
o bölünmenin LR yoklamasının en yüksek skor verdiği 50 yama eklenir, yoklamalar yeniden eğitilir).
Δ, P5'teki tanımla.

Öngörü: Δ ITC < +0,05 (tavan sağlam).

Karar kuralı:
- Δ < +0,05: tavan kabul; öznitelik karşılaştırmasına geçilir (aynı oracle farklı temel modellerle).
- Δ >= +0,10 ve alt sınır > 0: P5 hükmü oracle'ın zayıflığından. Yöntem MIL tarafında, negatif
  slaytlardaki benzer yamaları bastırma yönünde aranır.
- Arada: ikisi birlikte sürdürülür.

## P7a sonucu (4 Aralık 2026; `results/oracle_hn50/summary.txt`, 16 dk)

**Tuttu.** Δ ITC (zor negatifli oracle LR maks − ABMIL, kat içi) = +0,029 [-0,027, +0,081] < +0,05.
Karar kuralı: tavan kabul; öznitelik karşılaştırmasına geçilir.
- Zor negatifler oracle'ı yükseltti: ITC 0,773 -> 0,827. Artış çekirdek yaması olan 33 slaytta
  (0,804 -> 0,866; ABMIL 0,821); çekirdeksiz 14 slaytta oracle ABMIL'le aynı (0,788'e 0,797).
- Mikro: Δ -0,010 [-0,029, +0,007]; mikroda da tavanda.
- Tümör yamasını ilk %1'e koyma: %91 -> %96; ilk sıraya: %62 -> %70.

Sonradan yorum (öngörü değil): CONCH 20x'te piksel etiketi ve zor negatifle bile ITC'de ABMIL'in
üstünde en fazla ~0,03-0,05 yer var. Bu, 54 ITC slaytıyla elde ettiğimiz GA genişliği kadar
(±0,05-0,08). MIL tarafında bir yöntemin ITC kazancı bu veri ve öznitelikle istatistiksel olarak
gösterilemeyecek kadar küçük kalır. Tek tur madencilik yapıldı; ek turlar önceden planlanmadı.

## Merkez kontrolü (sonradan, 4 Aralık 2026; `results/center_check.txt`)

ITC tümör-negatif AUC (birleşik | merkez içi | merkez içi, 'unknown' hariç | kaynak içi):
- ABMIL 0,760 | 0,779 | 0,784 | 0,741
- oracle zor neg 0,819 | 0,843 | 0,822 | 0,798
- WiKG k=6 0,730 | 0,787 | 0,698 | 0,710; WiKG fix 0,750 | 0,734 | 0,742 | 0,722

Sonuçlar:
- Merkez kestirmesi ABMIL'in ITC başarısını şişirmiyor: merkez içi AUC birleşikten düşük değil.
  Birleşik AUC'yi merkezler arası skor kayması aşağı çekiyor gibi görünüyor.
- Zor negatiflerin oracle'a katkısı merkez içinde de anlamlı: +0,046 [0,015, 0,079].
- Merkez içi oracle zor neg − ABMIL: +0,063 [-0,020, +0,162].
- ITC alt grupları (birleşik, bütün negatiflere karşı; çekirdekli 33 | çekirdeksiz 14 | annotasyonsuz 7):
  ABMIL 0,823 | 0,654 | 0,677; WiKG k=6 0,810 | 0,606 | 0,603; WiKG fix 0,822 | 0,633 | 0,640;
  oracle zor neg 0,869 | 0,716 | 0,789.
- Gözlem: WiKG'nin ABMIL'e göre ITC kaybı çekirdekli slaytlarda küçük (k=6: -0,013; fix: -0,001),
  zayıf ITC'de (çekirdeksiz + annotasyonsuz) büyük (k=6: -0,048 ve -0,074; fix: -0,021 ve -0,037).
  Tek seed, n = 21; P8 ile sınanacak.

## P8 — WiKG'nin ITC kaybı zayıf lezyonlarda mı? (4 Aralık 2026, seed 1-2 sonuçlarından önce)

Tanım: zayıf ITC = çekirdek yaması olmayan annotasyonlu (14) + annotasyonsuz (7) = 21 slayt;
belirgin ITC = çekirdekli 33 slayt. Her grup bütün negatiflere karşı, birleşik AUC, birincil kural (auc).
Fark-farkı = (WiKG k=6 − ABMIL)_zayıf − (WiKG k=6 − ABMIL)_belirgin.

Öngörü: seed 1 ve seed 2'nin her birinde fark-farkı < 0; iki seed'in ortalamasında <= -0,03.
Yanlışlama: iki seed'in ortalamasında fark-farkı >= 0.
Not: aynı slaytlar, yeni eğitim tohumları; yeni veri değil. Sonuç "tohuma dayanıklı" diye raporlanır.

## P7b — Hangi temel model ITC'yi görüyor? (4 Aralık 2026, öznitelikler inmeden önce)

Ölçüm: P7a'daki zor negatifli oracle (`--hard-neg 50`, LR maks), her temel model için ayrı;
`--check-counts` ile yama sırası CONCH etiketleriyle aynı değilse o model ölçülmez.
Ana ölçüt: kat içi ITC-negatif AUC; ikincil: merkez içi AUC (`center_check`).
Referans: CONCH 0,827.

Öngörü:
- UNI, GigaPath ve Virchow'un her biri CONCH'tan en fazla 0,05 farklı (0,78-0,88 arası).
- ResNet-50 (ImageNet) CONCH'un en az 0,05 altında.

Karar kuralı:
- Bir model >= 0,88 (CONCH + 0,05) ise yöntem o model üzerinde geliştirilir.
- Hiçbiri CONCH'u 0,05 geçmezse: en iyi iki modelin öznitelikleri yan yana eklenmiş oracle'ı ölçülür.
  Birleşim en iyi tek modeli >= 0,03 geçerse yöntem yönü çok modelli birleşim; geçmezse
  "20x ITC tavanı modelden bağımsız" bulgusu raporlanır ve yöntem zor negatif bastırma yönünde aranır.

### P6 eki 2 (6 Aralık 2026; dikkat ölçümü yapılmadan)

Seed 1 ABMIL koşularının 0, 1 ve 4. bölünmeleri ağırlık saklama kodundan önce başladı;
`ckpt_auc.pt` yalnızca 2. ve 3. bölünmede var. P6'nın birincil ölçümü bu yüzden `ckpt_auc.pt`
bulunan bütün koşular üzerinden yapılır: seed 2'nin 5 bölünmesi (ABMIL ve WiKG) ve seed 1'de
ağırlığı olan bölünmeler. P0 koşuları yeniden eğitilmez. Öngörü ve karar kuralı değişmedi.

### P7b eki (6 Aralık 2026, 22:40; GigaPath, CONCH-V1.5 ve CTransPath sonuçları görülmeden)

- CONCH-V1.5 ve CTransPath zip'lerinde Camelyon16 eğitim slaytları (260) özgün adlarıyla
  (normal_xxx, tumor_xxx) duruyor. `meta/name_convert.csv` ile Camelyon+ adlarına çevrilir; sapma değil.
- GigaPath'te 4 slaytın yama sayısı CONCH'unkiyle tutmuyor: test_092 (mikro), patient_116_node_4
  (negatif), patient_124_node_2 (negatif), patient_094_node_4 (makro). P7b metni "sayısı tutmayan model
  ölçülmez" diyordu. Değişiklik: bu 4 slayt yalnızca GigaPath analizinden çıkarılır (`--drop-mismatch`);
  ITC kümesi değişmez. Merkez kontrolünde bütün modeller ortak slayt kümesinde karşılaştırılır. Kalan
  1346 slaytta sayılar tutuyor; yama sırasının aynı olduğu sayı eşitliğine dayanarak varsayılıyor.
- ResNet-50 Drive'a tam yüklenemedi, FTP de kapandı: ölçülemiyor. ResNet-50 öngörüsü sınanamaz.

## P0 sonucu, 3 seed (7 Aralık 2026; `results/sel/ozet_auc_3seed.txt`)

Birincil kural (auc), tümör-negatif AUC, OOF, seed ortalaması; fark WiKG k=6 − ABMIL:
- ITC: -0,031 [-0,099, +0,033]; seed'ler -0,030, -0,056, -0,007 (üçü de negatif).
- Mikro: -0,014 [-0,029, -0,000]. Makro: -0,002 [-0,005, +0,000].

Ölçütler: (1) ITC <= -0,03: sınırda tuttu (-0,031). (3) mikro ve makro |fark| < 0,02: tuttu
(seed 0'da tutmamıştı). (2) ve (4) için 3 seed'lik kural duyarlılığı ve kat içi sonuç bekleniyor.
Yanlışlama koşulu (birincil > -0,01) gerçekleşmedi. Yorum: yön üç seed'de de aynı, büyüklük
küçük, güven aralığı sıfırı kapsıyor. "WiKG ITC'de küçük ama tutarlı biçimde geride" denebilir;
"anlamlı kayıp" denemez.

## P7b ara durum (7 Aralık 2026)

Zor negatifli oracle, LR maks, kat içi ITC AUC: UNI 0,857; CONCH 0,827; CONCH-V1.5 0,807;
CTransPath 0,784. UNI+CONCH birleşimi 0,870 (UNI'ye göre +0,013). Merkez içi fark UNI − CONCH
+0,044 [0,010, 0,083]. GigaPath bellek yetmediği için yarım kaldı; Virchow ad dönüşümünden önceki
kodla çalıştığı için ölçülmedi; ikisi yeniden koşulacak. Şimdilik hiçbir model 0,88'e ulaşmadı;
birleşim kazancı 0,03'ün altında.

## P9 — UNI üzerinde MIL tavana ne kadar yakın? (7 Aralık 2026, koşudan önce)

Neden: Yöntemin MIL tarafında gösterilebilir bir kazanç üretip üretemeyeceği, en iyi temel modelde
MIL ile oracle arasındaki boşluğa bağlı. Şimdilik en iyi model UNI.

Ölçüm: ABMIL, UNI öznitelikleri, seed 0, P0 protokolüyle aynı ayarlar (50 sabit epoch, birincil
kural auc). Klasör `p0uni_abmil_s{k}`. Boşluk B = UNI zor negatifli oracle (LR maks) − UNI-ABMIL;
kat içi ITC-negatif AUC, kat×sınıf tabakalı eşleştirilmiş bootstrap (`center_check`).

Öngörü: UNI-ABMIL, CONCH-ABMIL'den (seed 0, kat içi 0,798) en az +0,01 iyi; B 0,02 ile 0,06 arasında.

Karar kuralı:
- B >= 0,05 ve GA alt sınırı > 0: MIL tarafında boşluk var; yöntem UNI üzerinde, negatif slaytların
  zor yamalarını zayıf denetimle bastırma yönünde geliştirilir.
- 0,03 <= B < 0,05: aynı yön; yöntem sonuçları görülmeden birincil ölçüt ITC + mikro birlikte
  (küçük lezyon) olarak sabitlenir, seed eklenir.
- B < 0,03: UNI'de de MIL tavanda. Katkı temsil tarafında kalır (model seçimi); MIL tarafında
  yöntem kazancı iddia edilmez.

## P0 ölçüt 2 ve 4, P8 sonucu (7 Aralık 2026; 3 seed, `ozet_{kural}_3seed`, `center_check_seeds`)

WiKG k=6 − ABMIL, ITC tümör-negatif AUC (OOF, seed ortalaması):

| kural | fark [%95 GA] |
|---|---|
| auc (birincil) | -0,031 [-0,099, +0,033] |
| nll | +0,004 [-0,047, +0,053] |
| f1 | -0,025 [-0,094, +0,041] |
| f1_floor5 | -0,025 [-0,094, +0,041] |
| last | -0,019 [-0,093, +0,052] |

- P0 ölçüt 2 (en az 4 kuralda < 0): tam sınırda tuttu (4/5; nll'de +0,004).
- P0 ölçüt 4 (kat içi fark < 0): seed'ler -0,037, -0,011, +0,007; ortalama -0,014. Zayıf biçimde tuttu.
- P0 genel: dört ölçüt de teknik olarak tuttu, yanlışlama koşulu gerçekleşmedi. Ama etki küçük
  (0 ile -0,03 arası), hiçbir kuralda anlamlı değil ve en erken epoch'ları seçen nll kuralında
  kayboluyor. Raporlanacak cümle: "WiKG ITC'de çoğu kuralda biraz geride; anlamlı bir kayıp yok."

P8 — tutmadı. Fark-farkı (zayıf ITC farkı − belirgin ITC farkı): seed 0 -0,045, seed 1 -0,117,
seed 2 +0,080; seed 1-2 ortalaması -0,019 (öngörü: ikisi de < 0 ve ortalama <= -0,03).
Yanlışlama eşiğine (ortalama >= 0) de ulaşmadı: kararsız. 21 zayıf ITC slaytıyla seed'den seed'e
fark ±0,1 oynuyor. "Bağlam zayıf lezyonu seyreltir" iddiası desteklenmiyor; makaleye girmez.

Sonradan gözlemin geri çekilmesi: seed 0'da ITC farkı geç epoch'larda büyüyordu (last -0,067).
3 seed'de büyümüyor (auc -0,031, last -0,019). "Fark eğitim uzadıkça büyür" gözlemi tekrarlanmadı.
WiKG'nin doğrulama NLL'inin geç epoch'larda ABMIL'den çok daha fazla şiştiği gözlemi duruyor, ama
bu ITC farkına yansımıyor.

## P7b sonucu (7 Aralık 2026; birleşim bekleniyor)

Zor negatifli oracle, LR maks, kat içi ITC AUC: GigaPath 0,872 (4 slayt çıkarıldı), UNI 0,857,
Virchow 0,831 (1 slayt çıkarıldı: patient_146_node_2, makro), CONCH 0,827, CONCH-V1.5 0,807,
CTransPath 0,784.
- Öngörü (UNI, GigaPath, Virchow CONCH'un ±0,05 içinde): tuttu. ResNet-50 ölçülemedi.
- Karar: hiçbir model 0,88'e ulaşmadı. En iyi iki model (GigaPath + UNI) birleşimi ölçülüyor;
  0,902'yi geçmezse birleşim yönü yok.
- Sonradan gözlem: en büyük ölçekli model (Virchow) CONCH düzeyinde; CONCH-V1.5 CONCH'tan düşük.
  Ölçek ya da sürüm ITC tavanını belirlemiyor.

### P9 eki (7 Aralık 2026, 13:40; P9 ölçütü görülmeden)

İlk P9 koşusu epoch başına ~2 dk sürdü: UNI öznitelikleri (~42 GB) disk önbelleğine sığmıyor, her
epoch diskten okunuyor. Değişiklik: öznitelikler ilk okumada RAM'de float16 tutulur (`--cache-f16`);
P9'un 5 bölünmesi yeni klasörde (`p9uni_abmil_s{k}`) baştan koşulur. Önceki yavaş koşunun tamamlanan
bölünmesi (`p0uni_abmil_s0`) yalnızca tutarlılık kontrolü olarak kullanılır. Ölçüm, öngörü ve karar
kuralı değişmedi. P9 UNI üzerinde kalır; GigaPath'in UNI'den farkı küçük, gerekirse ayrıca ölçülür.

## P7b sonucu, tamam (7 Aralık 2026; `results/center_check_fm.txt`, ortak 1345 slayt)

Birleşim GigaPath+UNI: kat içi ITC 0,860; GigaPath tek başına 0,872. Birleşim yardım etmiyor.
Karar kuralına göre: hiçbir model 0,88'e ulaşmadı, birleşim kazancı yok -> "20x ITC tavanı modelden
büyük ölçüde bağımsız" raporlanır, yöntem zor negatif bastırma yönünde aranır.

Ancak karar kuralı bu sonucu tam yansıtmıyor; raporda ikisi birlikte verilecek:
- Merkez içi fark CONCH'a göre: GigaPath +0,059 [0,021, 0,101], UNI +0,044 [0,011, 0,081] (anlamlı);
  Virchow +0,025, CONCH-V1.5 -0,003, CTransPath -0,021 (anlamsız).
- Kat içi fark: GigaPath +0,046 [-0,004, +0,096], UNI +0,031 [-0,015, +0,074] (sınırda / anlamsız).

Sonradan gözlem (öngörü değil): Kazanç belirgin ITC'de. Çekirdekli 33 slayt: CONCH 0,869, UNI 0,912,
GigaPath 0,924. Zayıf 21 slayt (çekirdeksiz + annotasyonsuz): CONCH 0,740, UNI 0,755, GigaPath 0,755,
Virchow 0,769; iyi modellerin hepsi ~0,75-0,77'de. Daha iyi temsil belirgin ITC'yi iyileştiriyor,
zayıf ITC'nin tavanını değiştirmiyor.

## P9 sonucu (7 Aralık 2026; `results/p9.txt`, seed 0, `--cache-f16`)

Kat içi ITC-negatif AUC: UNI oracle 0,857; ABMIL-UNI 0,842; ABMIL-CONCH 0,798.
- B = UNI oracle − ABMIL-UNI = +0,015 [-0,030, +0,061] (kat içi). Merkez içi +0,035 [-0,012, +0,083];
  birleşik 0,851'e 0,799.
- Öngörü 1 (ABMIL-UNI, ABMIL-CONCH'tan >= +0,01 iyi): tuttu, +0,044.
- Öngörü 2 (B 0,02-0,06): tutmadı, B 0,015.
- Karar kuralı: B < 0,03 -> UNI'de de MIL tavanda. MIL tarafında yöntem kazancı iddia edilmez;
  katkı temsil tarafında.
- Mikro: ABMIL-UNI kat içi 0,970, oracle 0,959; MIL oracle'ın üstünde.
- Not: MIL'in birleşik AUC'si kat içinden belirgin düşük (0,799 / 0,842); bölünme modelleri
  arasında ölçek farkı. Birincil ölçüt kat içi olduğu için karar onunla verildi.

## P6 sonucu, asıl ölçüm (7 Aralık 2026; `results/oracle_p6`, ckpt_auc ağırlıkları)

Annotasyonlu ITC slaytlarında en iyi tümör yamasını dikkatte ilk %1'e koyma oranı:
oracle %91; ABMIL seed 2 %89, seed 1 %95 (n=19, yalnızca ağırlığı olan bölünmeler); WiKG seed 2 %89,
seed 1 %94. İlk sıraya koyma: ABMIL %45-47, WiKG %62-64. Tümör yamalarına düşen dikkat payı
(medyan): ABMIL 0,11-0,18, WiKG 0,22-0,27 (düzgün 0,001).
- Öngörüler: oracle >= %60 tuttu; ABMIL <= %40 tutmadı (yanlışlandı); WiKG−ABMIL < 15 puan tuttu.
- Karar kuralı: oracle − ABMIL = 2 puan < 10 -> model bulunabilen yamayı buluyor; sorun öznitelikte.
- WiKG, ITC yamasına ABMIL'den daha fazla dikkat veriyor; ikincil ölçümdeki sonuç asıl ölçümde de
  tekrarlandı. "Bağlam ITC'yi dikkatte bastırır" hipotezi desteklenmiyor.

## P10 — Evreleme kapısı: 4 sınıflı hata eşikte mi, boyutta mı? (7 Aralık 2026, koşudan önce)

Neden: Tümör-negatif sıralama tavanda (P9), ama 4 sınıflı karar zayıf (bölünme loglarında ITC
duyarlılığı %0-17, mikro %42-76, Macro-F1 0,57-0,66). İki açıklama: (a) eşik/kalibrasyon sorunu;
(b) normalize dikkat lezyon boyutunu siliyor, mikro ve makro karışıyor. Seçenek 2 (boyuta duyarlı
MIL) yalnızca (b) doğruysa anlamlı.

Ölçüm (`src/stage_gate.py`): UNI, ABMIL seed 0 (`p9uni_abmil_s{k}`), birincil kural auc, `ckpt_auc.pt`.
- Kollar aynı ikinci aşamayı kullanır: StandardScaler + çok sınıflı lojistik regresyon (C=1, sınıf
  dengeli ağırlık). Bölünme k'da doğrulama katında eğitilir, test katında uygulanır.
  A0 ham ABMIL argmax | A1 ABMIL'in 4 log-olasılığı | A2 = A1 + oracle boyut öznitelikleri |
  A3 = A1 + ABMIL boyut öznitelikleri.
- Oracle: UNI zor negatifli LR, P7b/P9 kurulumuyla yeniden eğitilir (kat içi ITC 0,857 yeniden
  üretilmeli; tutmazsa raporlanır). Bölünme k'nın oracle'ı yalnızca k'nın eğitim slaytlarını görür.
  Piksel etiketi kullandığı için A2 yalnızca boyut bilgisinin üst sınırıdır, yöntem değildir.
- ABMIL yama skoru: softmax öncesi dikkat logit'i (ABMIL yamaları birbirinden bağımsız puanlar).
- Boyut öznitelikleri (yama skoru + yama koordinatı): τ1, τ2 = o bölünmenin doğrulama katındaki
  negatif slaytların yama skorlarının %99,9 ve %99,99 yüzdeliği. log(1+#{s>τ1}), log(1+#{s>τ2}),
  τ1 üstü yamaların en büyük 8-komşu bağlı bileşeni log(1+yama sayısı), bileşenlerin sınırlayıcı
  kutularının en uzun kenarı (mm).
- Birincil ölçü: 5 test katının havuzlanmış 4 sınıflı Macro-F1'i; fark için kat×sınıf tabakalı
  eşleştirilmiş bootstrap (2000), %95 GA.
- Mekanizma: mikro-makro AUC (yalnızca mikro ve makro slaytlar, log p_makro − log p_mikro, kat içi
  ortalama) ve mikro↔makro karışma sayısı.
- QWK, sınıf duyarlılıkları ve karışıklık matrisleri raporlanır, karara girmez.
- İkincil, karara girmez: A2d/A3d (+ en yüksek skor ve ilk 5 ortalaması), A3i (ABMIL örnek düzeyi
  tümör skoru), A1u (sınıf ağırlıksız kalibrasyon), çapraz uydurma (ikinci aşama diğer 4 katın test
  tahminleriyle eğitilir).

Öngörüler:
1. A0: ITC duyarlılığı ≤ 0,20; yanlış sınıflanan gerçek mikroların çoğu makroya değil negatife gider.
2. A0 mikro-makro AUC (kat içi) ≥ 0,90.
3. A1 − A0 Macro-F1 ≥ +0,02.
4. Senaryolar (Δ_O = A2 − A1, Δ_M = A3 − A1, Macro-F1): A %40, B %30, C %15, D %15.

Karar kuralı:
- A: Δ_O < +0,01. Boyut körlüğü desteklenmiyor; Seçenek 2 kapanır.
- D: Δ_O ≥ +0,01 ama GA alt sınırı ≤ 0. Kararsız; Seçenek 2'ye zaman yatırılmaz.
- A*: Δ_O'nun GA alt sınırı > 0 ama mikro-makro AUC A2'de A1'den yüksek değil. Kazanç boyuttan
  gelmiyor; Seçenek 2 için A gibi.
- B: Δ_O'nun GA alt sınırı > 0, mikro-makro AUC artıyor, Δ_M'nin GA alt sınırı > 0 ve Δ_M ≥ Δ_O/2.
  Seçenek 2: zayıf denetimli dikkat haritası geometrisi başlığı.
- C: Δ_O anlamlı ve mekanizma tutuyor, ama B değil. Seçenek 2: yöntem, MIL'in boyut bilgisini
  çıkaramamasını kapatmak.
- A, A* ya da D çıkarsa 10 Aralık'ta hocaya sorulacak: güçlendirilmiş teşhis makalesi mi, aynı
  tahminler üzerinde belirsizlikle seçici triyaj mı.

Oracle sağlamlık kontrolleri (P9'u sınar; aynı koşuda, kapıdan sonra): okuma kuralı (ilk 3/5/10
ortalaması), slayt-dengeli ağırlık, 2. tur zor negatif, MLP. Kural: herhangi bir varyant kat içi ITC
AUC'de ABMIL-UNI'yi ≥ 0,05 geçerse "UNI'de MIL tavanda" cümlesi geri çekilir, boşluk raporlanır.
Öngörü: hiçbiri ≥ 0,05 geçmez.

Sınırlar: tek seed; ikinci aşama doğrulama katında ~11 ITC ile eğitiliyor; 54 ITC ile Macro-F1
gürültülü.

### P7b sonradan gözleminin düzeltilmesi (7 Aralık 2026, 22:20; P10 sonucu görülmeden)

Zayıf ITC (21) iki alt gruba ayrıldı (`center_check_fm.csv`, birleşik AUC, bütün negatiflere karşı):
- Maskeli ama çekirdek yaması olmayan 14 slayt: CONCH 0,716, UNI 0,809, GigaPath 0,787, Virchow 0,768,
  CONCH-V1.5 0,619, CTransPath 0,655.
- Maskesiz 7 slayt: sıra tersine dönüyor; CONCH 0,789, Virchow 0,771, GigaPath 0,692, UNI 0,649.
"Daha iyi temsil zayıf ITC tavanını değiştirmiyor" cümlesi geri çekilir. 21 slaytlık düz görüntü kısmen
iki alt grubun ters yönlü hareketinden geliyor. Ama hiçbir fark sınanabilir değil: n=14'te AUC'nin %95
GA'sı ~±0,14, n=7'de ~±0,22. Raporlanacak cümle: "Zayıf ITC'de temel modeller arasında fark
saptanamıyor; maskeli alt grupta yön UNI/GigaPath lehine."

## P10 sonucu (7 Aralık 2026; `results/p10`, sağlamlık kontrolleri bekleniyor)

Yeniden üretim: oracle kat içi ITC 0,858 (P9: 0,857), ABMIL-UNI 0,842 (P9: 0,842). Kayıtlı ve yeniden
hesaplanan olasılıklar aynı (%95 fark 0,0000). Seçilen epoch'lar: 4, 3, 1, 3, 27.

| kol | Macro-F1 | duyarlılık ITC / mikro / makro | mikro↔makro karışma | mikro-makro AUC |
|---|---|---|---|---|
| A0 ham | 0,619 | 0,11 / 0,56 / 0,86 | 86 | 0,881 |
| A1 kalibre | 0,625 | 0,43 / 0,61 / 0,79 | 84 | 0,881 |
| A2 + oracle boyut | 0,702 | 0,48 / 0,79 / 0,93 | 26 | 0,976 |
| A3 + ABMIL dikkat boyutu | 0,691 | 0,46 / 0,74 / 0,90 | 36 | 0,959 |

Farklar (eşleştirilmiş bootstrap): A1 − A0 +0,006 [-0,025, +0,037]; A2 − A1 +0,077 [+0,056, +0,097],
mikro-makro AUC +0,096 [+0,068, +0,126]; A3 − A1 +0,066 [+0,046, +0,086], mikro-makro AUC +0,078
[+0,052, +0,107].

- Öngörü 1: yarısı tuttu. ITC duyarlılığı 0,11 (≤ 0,20), ama yanlış mikroların çoğu makroya gidiyor
  (52; negatife 20). Tutmadı.
- Öngörü 2 (A0 mikro-makro AUC ≥ 0,90): tutmadı, 0,881.
- Öngörü 3 (A1 − A0 ≥ +0,02): tutmadı, +0,006. Kalibrasyon tek başına bir şey kazandırmıyor.
- Öngörü 4 (en olası senaryo A): tutmadı. Karar kuralına göre senaryo B: Δ_O anlamlı, mekanizma tutuyor
  (mikro↔makro karışma 86 → 26), Δ_M anlamlı ve Δ_O'nun %86'sı. Seçenek 2 açık: zayıf denetimli dikkat
  haritası geometrisi.
- Hata eşikte değil, boyutta. "Sorun eşikte" beklentim yanlışlandı.

Duyarlılık analizi (karara girmez, raporlanır): çapraz uydurmada Macro-F1 kazancı anlamsız (A2xf − A1xf
+0,024 [-0,003, +0,054]; A3xf − A1xf +0,017 [-0,011, +0,044]), mikro-makro AUC kazancı anlamlı kalıyor
(+0,094; +0,062). Olası neden: bölünme modelleri çok farklı epoch'larda (1-27) ve olasılık ölçekleri
farklı; ikinci aşama başka modellerin çıktısıyla eğitilince karar eşikleri taşınmıyor. Sıralama
(mekanizma) sağlam, eşiklenmiş karar aynı model içinde uydurmaya bağlı.

Sonradan gözlem: ITC F1 bütün kollarda 0,15-0,26. Boyut öznitelikleri ITC'yi çözmüyor; ITC'nin sınırı
temsilde kalıyor (P5-P9). QWK neredeyse hiç oynamıyor (A0 0,895, A3 0,905): QWK bu kazancı göstermezdi.

### P10 sağlamlık sonucu: P9'un sınanması (7 Aralık 2026)

Kat içi ITC-negatif AUC, test slaytları. ABMIL-UNI 0,842. Oracle varyantları: P9 kurulumu 0,858; ilk
3 / 5 / 10 ortalaması 0,843 / 0,827 / 0,794; slayt-dengeli ağırlık 0,881; 2. tur zor negatif 0,881;
MLP 0,845.
- Öngörü (hiçbir varyant ABMIL-UNI'yi ≥ 0,05 geçmez): tuttu, en büyük fark +0,039. P9 cümlesi kurala
  göre durur.
- Ama referans oynuyor: slayt-dengeli ağırlık ve 2. tur zor negatif oracle'ı ayrı ayrı +0,023
  yükseltiyor; oracle yakınsamış değil. Raporlanacak cümle "UNI'de MIL, denediğimiz en iyi piksel
  denetimli referansın ~0,04 altında" olur, "tavanda" değil. İki iyileştirmenin birleşimi denenmedi;
  denenirse sonradan analiz olarak etiketlenir.
- Dış itirazlar: "en yüksek skor okuması kırılgan, ilk-k ortalaması daha iyi" yanlışlandı (ilk-k hep
  daha düşük). "Doğrusal sınıflandırıcı tavanı düşük gösteriyor" desteklenmedi (MLP +0,003). "Makro
  baskınlığı" ve "tek tur zor negatif yetmez" desteklendi (+0,023'er).

## P11 — P10 tekrarlanıyor mu, dikkat çapı gerçek çapı izliyor mu? (7 Aralık 2026, koşudan önce)

Neden: P10 tek seed ve tek temel model. Seçenek 2'ye haftalar yatırmadan önce sonucun tekrarlanması
ve dikkatten çıkan boyutun gerçek lezyon boyutunu izlediğinin gösterilmesi gerekiyor.

Ölçümler (`src/stage_gate.py`, P10 ile aynı ayarlar, sağlamlık kısmı yok):
a) UNI-ABMIL seed 1 ve 2: P0 ayarları, `--cache-f16`, klasör `p9uni_abmil_s{k}_seed{s}`.
b) CONCH-ABMIL seed 2: mevcut `p0_abmil_s{k}_seed2` ağırlıkları; oracle CONCH üzerinde yeniden eğitilir.
c) `src/diam_check.py`, P10 test slaytlarında (UNI seed 0): dikkatten (A3) ve oracle'dan (A2) çıkan
   çap ile XML'den ölçülen en büyük odak çapı (`meta/lesion_stats.csv`) arasında Spearman ρ; ayrıca
   yalnızca çapla mikro-makro AUC.

Öngörüler:
1. a ve b'deki üç koşunun üçünde de A3 − A1 Macro-F1'in GA alt sınırı > 0 ve mikro-makro AUC farkı > 0.
2. CONCH'ta kazanç UNI seed 0'dakinden küçük (A3 − A1 < +0,066).
3. c: ρ(dikkat çapı, gerçek çap) ≥ 0,60; ρ(oracle çapı, gerçek çap) ≥ 0,70 (annotasyonlu tümörlü test
   slaytları).

Karar kuralı:
- Üç koşunun en az ikisinde A3 − A1 alt sınırı > 0 ve mikro-makro AUC farkı > 0: Seçenek 2 kesinleşir.
  Yöntem bu iki aşamalı başlık üzerine kurulur; ana sonuç UNI (3 seed), CONCH ikincil.
- En fazla birinde tutarsa: P10 seed 0'a özgü. Makale teşhis makalesi olarak kalır, P10 keşif
  bulgusu olarak raporlanır.
- c'de ρ(dikkat) < 0,40 ise "model fiziksel boyutu izliyor" iddiası yazılmaz; kazanç yalnızca "boyutla
  ilişkili sinyal" olarak raporlanır.

### P11 eki (9 Aralık 2026; koşulmadı, sonuç yok)

P11, 10 Aralık sunumundan sonraya ertelendi; sunumda gelecek çalışma olarak raporlanır. Ön-kayıt
(ölçüm, öngörüler, karar kuralı) değişmedi. 40× öznitelikle ITC deneyi de gelecek çalışma olarak
listelenir; henüz ön-kaydı yok.

## P12 — Boyut sinyali sayımdan mı, geometriden mi geliyor? Dikkat tümörde ne kadar yoğunlaşıyor? (12 Aralık 2026, koşudan önce)

Neden: Yenilik iddiası "piksel etiketi olmadan, dikkatten lezyon geometrisi". Ağırlıkları normalize etmeden
saymak bilinen bir fikir (Additive MIL, toplam havuzlama); geometri sayımın üstüne bir şey katmıyorsa iddia
"sayım"a iner. İkinci olarak, boyut körlüğü açıklamasının dayanağı ölçülmedi: softmax ağırlığının tümörde
toplandığı ve tümöre düşen toplam payın tümör yaması sayısıyla neredeyse değişmediği varsayılıyor. P6 bunu
yalnızca ITC'de ölçtü. Bu ölçümlerin hiçbiri henüz yapılmadı; P10 seed 0'ın ablasyon sonuçları görülmedi.

Ölçümler (P11'in koşuları ve P10 seed 0: UNI seed 0, 1, 2 ve CONCH seed 2; stage_gate'in slides.csv'si;
ikinci aşama P10'daki gibi, bölünme k'nın doğrulama katında eğitilir, test katında uygulanır;
`src/size_ablation.py`):
a) Ablasyon kolları: A3c = A1 + {n1, n2} (sayım), A3g = A1 + {cc, diam} (geometri: τ1 üstü yamaların en
   büyük 8-komşu grubu ve çapı), A3 = dördü (P10). Oracle için aynı üçlü (A2c, A2g, A2) yalnızca üst sınır
   olarak raporlanır. Karşılaştırmalar: A3 − A3c (geometrinin sayıma katkısı, birincil), A3g − A3c.
   Ölçüler: mikro-makro AUC (birincil; soru doğrudan mikro/makro ayrımı), Macro-F1 ve mikro↔makro karışma
   (ikincil). Eşleştirilmiş bootstrap, P10 ile aynı (kat×sınıf tabakalı, 2000 tekrar).
b) Dikkat payı: annotasyonlu mikro ve makro test slaytlarında softmax dikkatinin çekirdek tümör yamalarına
   (merkezi tümörde ya da en az %25'i tümör) düşen toplamı M ve çekirdek yama sayısı n. Sınıf başına medyan
   M ve n, medyanların makro/mikro oranı, mikro+makroda Spearman ρ(M, n). stage_gate bu iki sütunu
   slides.csv'ye ekler; seed 0 için stage_gate yeniden koşulur (P10 sonuçları yeniden üretilmeli).
c) Çapraz uydurma kırılımı (açıklayıcı, karar yok): A1xf, A3xf ile A1, A3 arasında sınıf başına F1.

Öngörüler:
1. Geometri sayıma az şey katar: A3 − A3c mikro-makro AUC farkı < +0,02 ve GA'sı 0'ı kapsar
   (3 UNI koşusunun en az ikisinde).
2. A3g ile A3c arasında mikro-makro AUC farkı |Δ| < 0,02 (3 UNI koşusunun en az ikisinde).
3. Medyan M mikroda ≥ 0,40, makroda ≥ 0,80; M oranı (makro/mikro) < 3, n oranı > 20.

Karar kuralı:
- 3 UNI koşusunun en az ikisinde A3 − A3c mikro-makro AUC GA alt sınırı > 0: geometri sayımın üstüne katkı
  yapıyor. Yöntemin yenilik iddiası "geometri" olur; uçtan uca dalda bağlı grup ve çap çekirdek bileşendir.
- Aksi halde: iddia "normalize edilmemiş sayım boyutu geri getiriyor"a daralır. Uçtan uca yöntem sayım dalı
  olarak kurulur, Additive MIL / toplam havuzlama doğrudan kıyas olur, geometri yalnızca ablasyonda
  raporlanır.
- b: M oranı < 3 ve n oranı > 20 ise "softmax boyutu sıkıştırıyor" cümlesi ölçümle yazılır. Mikroda medyan
  M < 0,20 ise dikkat tümörde toplanmıyor demektir; boyut körlüğü "sıkıştırma" olarak yazılmaz, açıklama
  yeniden kurulur. İkisinin arasında kalırsa sayılar olduğu gibi raporlanır, mekanizma cümlesi yumuşatılır.
- CONCH koşusu ikincil, karara girmez.

## P11c sonucu (12 Aralık 2026; `results/p11_diam_s0.txt`, UNI seed 0, P10 test slaytları)

Annotasyonlu tümörlü test slaytı 460 (ITC 47, mikro 165, makro 248).

| skorlayıcı | ρ (hepsi) | ρ (mikro+makro) | yalnızca çapla mikro-makro AUC | medyan tahmini çap mm (ITC / mikro / makro) |
|---|---|---|---|---|
| oracle | 0,913 | 0,915 | 0,981 | 0,25 / 0,75 / 4,67 |
| ABMIL dikkati | 0,838 | 0,835 | 0,957 | 0,25 / 0,75 / 4,23 |
| ABMIL yama sınıflandırıcısı | 0,806 | 0,799 | 0,947 | 0,25 / 0,62 / 3,98 |

Gerçek çap medyanı: 0,15 / 0,83 / 5,15 mm.

- Öngörü 3 tuttu: ρ(dikkat) 0,838 ≥ 0,60, ρ(oracle) 0,913 ≥ 0,70. Karar kuralına göre "model fiziksel boyutu
  izliyor" cümlesi yazılabilir (eşik 0,40).
- Çekince (sonradan): ρ büyük ölçüde sınıflar arası farktan geliyor (mikro ile makro arasında 6 kat çap
  farkı). Sınıf içi ρ ölçülmedi. ITC çapı fazla tahmin ediliyor (0,25'e karşı 0,15 mm): yama 0,124 mm, ölçü
  en az bir yama genişliği verir. Makro çapı az tahmin ediliyor (4,2'ye karşı 5,2 mm).

### P12 eki (12 Aralık 2026, 18:45; yalnızca UNI seed 0 görüldü, seed 1, 2 ve CONCH seed 2 henüz koşulmadı)

UNI seed 0 ön izlemesi (`results/p12_s0_onizleme.txt`; P12'nin kararı üç UNI koşusuyla verilecek):
A3 − A3c mikro-makro AUC +0,006 [-0,000, +0,013], Macro-F1 +0,009 [-0,001, +0,019]; A3c − A1 mikro-makro
AUC +0,072 (sayım tek başına A3 kazancının ~%90'ı). Oracle'da A2 − A2c mikro-makro AUC +0,009
[+0,003, +0,017] anlamlı.

Sonradan gözlem (ön-kayıtta yoktu): çapraz uydurmada geometri sayımdan belirgin iyi. A3gxf Macro-F1 0,646,
A3cxf 0,598, A1xf 0,616; A3xf − A3cxf Macro-F1 +0,035 [+0,016, +0,054]. Sayım öznitelikleri çapraz uydurmada
A1xf'in bile altında. Olası açıklama: eşik üstü yama sayısı her modelin skor dağılımına bağlı, çap ise mm
cinsinden fiziksel bir büyüklük; bu yüzden geometri bir modelden ötekine taşınıyor, sayım taşınmıyor.
Çapraz uydurma kaybı (A3 − A1, aynı modele göre −0,049 Macro-F1) çoğunlukla negatif ve ITC'den geliyor
(sınıf F1 kaybı N +0,064, ITC +0,073, mikro +0,042, makro +0,019): mikro/makro kazancı büyük ölçüde korunuyor.

Bu desen tek koşudan çıktığı için bağımsız koşularda sınanır (koşulardan önce yazıldı):
- Hipotez: A3gxf − A3cxf Macro-F1 GA alt sınırı > 0, kalan üç koşunun (UNI seed 1, UNI seed 2, CONCH seed 2)
  en az ikisinde.
- Tutarsa: "fiziksel birimli geometri modeller arasında taşınıyor, sayım taşınmıyor" bulgu olarak yazılır ve
  P12a kararının yanında raporlanır (P12a'nın kararını değiştirmez; P12a aynı model içindeki katkıyı soruyor).
- Tutmazsa: seed 0'a özgü gözlem olarak kalır.
- Çapraz uydurma kırılımı bütün koşularda raporlanır; kayıp yine negatif ve ITC'de toplanırsa yöntemde boyut
  dalının yalnızca mikro/makro kararına girmesi (koşullu ayrıştırma) gerekçelenir.

## P11 sonucu (13 Aralık 2026; `results/p11_p12_rapor.txt`, `results/p11_*/summary.txt`)

| koşu | A3 − A1 Macro-F1 [GA] | A3 − A1 mikro-makro AUC | mikro↔makro karışma A1 → A3 | kat içi ITC AUC (ABMIL) | hüküm |
|---|---|---|---|---|---|
| UNI seed 1 | +0,062 [+0,043, +0,081] | +0,086 | 79 → 34 | 0,861 | tuttu |
| UNI seed 2 | +0,061 [+0,041, +0,081] | +0,089 | 74 → 30 | 0,826 | tuttu |
| CONCH seed 2 | +0,037 [+0,017, +0,059] | +0,059 | 78 → 44 | 0,787 | tuttu |
| (UNI seed 0, P10; `p12_uni_s0` birebir yeniden üretti) | +0,066 [+0,046, +0,086] | +0,078 | 84 → 36 | 0,842 | — |

- KARAR: 3/3 → Seçenek 2 kesinleşir. Ana sonuç UNI (3 seed), CONCH ikincil.
- Öngörü 1 tuttu (3/3). Öngörü 2 tuttu (CONCH +0,037 < UNI +0,061–0,066). Öngörü 3 tuttu (P11c, UNI seed 0:
  ρ dikkat 0,838, oracle 0,913). Diğer koşularda da: ρ dikkat UNI seed 1 0,824, seed 2 0,854, CONCH 0,872;
  oracle CONCH 0,897.
- Çapraz uydurmada (ikinci aşama diğer katların modelleriyle) A3xf − A1xf Macro-F1: UNI seed 0 +0,017 [-0,011,
  +0,044], seed 1 +0,004 [-0,021, +0,029], seed 2 +0,041 [+0,018, +0,064], CONCH +0,030 [+0,009, +0,052];
  mikro-makro AUC kazancı dördünde de anlamlı (+0,062 … +0,094). İki aşamalı başlığın sınıf kararı modeller
  arasında taşınırken kırılgan, mikro/makro sıralaması taşınıyor. Uçtan uca yöntemin gerekçelerinden biri.

## P12 sonucu (13 Aralık 2026; `results/p11_p12_rapor.txt`)

a) Sayım mı geometri mi:

| koşu | A3 − A3c mikro-makro AUC [GA] | A3 − A3c Macro-F1 [GA] | A3g − A3c mikro-makro AUC [GA] | karışma A3c → A3 |
|---|---|---|---|---|
| UNI seed 0 | +0,006 [-0,000, +0,013] | +0,009 [-0,001, +0,019] | +0,004 [-0,003, +0,012] | 42 → 36 |
| UNI seed 1 | +0,010 [+0,004, +0,018] | +0,023 [+0,008, +0,038] | +0,007 [+0,000, +0,017] | 48 → 34 |
| UNI seed 2 | +0,014 [+0,007, +0,024] | +0,012 [-0,003, +0,027] | +0,016 [+0,006, +0,027] | 41 → 30 |
| CONCH seed 2 (ikincil) | +0,002 [-0,002, +0,006] | +0,006 [-0,001, +0,014] | -0,002 [-0,012, +0,008] | 49 → 44 |

- KARAR a: 2/3 UNI koşusunda alt sınır > 0 → geometri sayımın üstüne katkı yapıyor; yenilik iddiası "geometri".
- Etki küçük: sayım tek başına A3'ün mikro-makro AUC kazancının %84–92'sini sağlıyor; geometri buna +0,006 …
  +0,014 ekliyor ve karışmayı 6–14 slayt daha azaltıyor. Oracle'da da aynı yön: A2 − A2c +0,009 / +0,011 / +0,012,
  üçünde de anlamlı. CONCH'ta geometrinin katkısı yok.
- Öngörü 1 tutmadı (1/3): geometrinin sayıma bir şey katmayacağını öngörmüştüm. Öngörü 2 tuttu (3/3, fark
  < 0,02).

b) Dikkat payı (çekirdek tümör yamalarına düşen softmax dikkati M; çekirdek yama sayısı medyanı mikro 23, makro 1227):

| koşu | medyan M mikro | medyan M makro | oran M | oran n | ρ(M, n) mikro+makro | medyan M ITC |
|---|---|---|---|---|---|---|
| UNI seed 0 | 0,882 | 0,991 | 1,12 | 53,3 | 0,693 | 0,445 |
| UNI seed 1 | 0,891 | 0,993 | 1,12 | 53,3 | 0,673 | 0,514 |
| UNI seed 2 | 0,860 | 0,989 | 1,15 | 53,3 | 0,618 | 0,373 |
| CONCH seed 2 | 0,930 | 0,996 | 1,07 | 53,3 | 0,582 | 0,238 |

- Öngörü 3 tuttu (3/3). KARAR b: "softmax boyutu sıkıştırıyor" ölçümle yazılır: makroda mikroya göre 53 kat fazla
  tümör yaması var, tümöre düşen dikkat payı yalnızca ~%12 fazla. Çanta temsili iki durumda da neredeyse
  tamamen tümörden oluşuyor; boyut bilgisi normalizasyonda kayboluyor.

c) Çapraz uydurma kırılımı (açıklayıcı): seed 0'daki desen (kayıp negatif ve ITC'de) tekrarlanmadı. Seed 1'de
kayıp en çok mikroda (+0,132) ve ITC'de (+0,068), seed 2'de mikroda (+0,084; negatif F1 artıyor), CONCH'ta
kayıp küçük (+0,007). Boyutun yalnızca mikro/makro kararına girmesi (P13 taslağı) bir tasarım tercihi olarak
kalır; "kayıp N/ITC'de toplanıyor" gerekçesi yazılmaz.

### P12 eki sonucu

Hipotez (A3gxf − A3cxf Macro-F1 GA alt sınırı > 0, kalan üç koşunun en az ikisinde) tutmadı. Rapor ek
karşılaştırmadan önceki kodla koştu (GA yok), ama nokta tahminleri belirleyici: UNI seed 1 0,618 − 0,618 =
0,000, UNI seed 2 0,609 − 0,594 = +0,015, CONCH 0,626 − 0,628 = −0,002. İki koşuda fark ≤ 0, alt sınır 0'ı
geçemez → en fazla 1/3. "Fiziksel birimli geometri modeller arasında taşınıyor" yazılmaz; seed 0'a özgü gözlem.

### P13 dalı

P11 tuttu, P12a evet, P12 eki hayır → `docs/p13_taslak.md` tablosuna göre E2E-G; E2E-S kıyas olarak her durumda
koşulur. Taşınma testi T ana bulgu değil (isteğe bağlı).

## P13 — Uçtan uca boyut dalı: E2E-G (geometri) ve E2E-S (sayım) (13 Aralık 2026, koşudan önce)

Neden: P11 iki aşamalı boyut başlığının tekrarlandığını, P12 boyutun sayım ve (küçük ama tutarlı) geometriyle
geri alınabildiğini gösterdi. Başlık eğitilmiş modelin üstüne sonradan ekleniyor ve sınıf kararı modeller arasında
kırılgan (P11, çapraz uydurma). Soru: boyutu modelin içine almak aynı kazancı veriyor mu, geometri uçtan uca
eğitimde de sayımın üstüne bir şey katıyor mu? Taslak: `docs/p13_taslak.md`; buradaki hâli bağlayıcıdır.

Model (`src/models/size_mil.py`), UNI öznitelikleri, P9 eğitim protokolü (50 sabit epoch, AdamW 1e-4, wd 1e-5,
eğitimde en çok 12.000 yama, 5 kat, epoch seçimi `auc` kuralı), seed 0, 1, 2:
- ABMIL kolu değişmez (taban logit'ler ℓ).
- Kanıt başı: e_i = σ(w·h_i + b), dikkatten ayrı.
- Zayıf denetim kayıpları, ağırlık 1 (ayarlanmaz): tümörsüz eğitim slaytlarında bütün yamalar için BCE(e_i, 0);
  tümörlü eğitim slaytlarında BCE(max_i e_i, 1).
- Boyut öznitelikleri: E2E-S: log(1 + Σ e_i) / 5. E2E-G: buna ek olarak e_i yama koordinatlarıyla 2B ızgaraya konur
  (bir hücre = bir yama, 0,124 mm), 3, 9, 17 hücrelik (≈ 0,37 / 1,1 / 2,1 mm) pencerelerde ortalama kanıtın en yüksek
  değeri.
- Koşullu bağlantı: δ = MLP(boyut öznitelikleri), son katmanı sıfırla başlar (model ABMIL olarak başlar);
  mikro logit'i ℓ − δ/2, makro ℓ + δ/2; negatif ve ITC logit'leri değişmez.

Kollar (aynı bölünmeler ve seed'ler): ABMIL (mevcut `p9uni_abmil_s{k}[_seed{s}]`), E2E-S, E2E-G; iki aşamalı A3
(P10–P12) yalnızca açıklayıcı referans. AceMIL bu ön-kaydın dışında.

Ölçüler (`src/p13_eval.py`; her seed için 5 katın test tahminleri birleşik, her model kendi `auc` epoch'unda):
4 sınıflı Macro-F1, kat içi mikro-makro AUC, mikro↔makro karışma, kat içi ITC-negatif AUC (zarar kontrolü);
E2E kollarında kanıt haritasından çap (e_i > 0,5 yamaların en büyük 8-komşu grubu, P10 ölçüsüyle) ile XML çapı
arasında Spearman ρ. Belirsizlik: hasta kümeli bootstrap (CAMELYON17 hastasının slaytları birlikte, kat içinde
örneklenir; 2000 tekrar) birincil; P10–P12'deki slayt düzeyi kat×sınıf tabakalı bootstrap ikincil olarak raporlanır.

Koşu sırası: önce seed 0'ın iki dalı, sonra seed 1, sonra seed 2. Karar yalnızca üç seed bitince verilir. Seed 0'da
bir hata (NaN, δ'nın hiç öğrenmemesi gibi kod kaynaklı) bulunursa düzeltilir, bütün koşular baştan yapılır ve
değişiklik buraya yazılır; sonuca bakarak tasarım değiştirilmez.

Öngörüler:
1. E2E-G ABMIL'den iyi: Macro-F1 farkının GA alt sınırı > 0 ve mikro-makro AUC farkı > 0 (3 seed'in en az ikisinde).
   Ama iki aşamalı A3'ten küçük: E2E-G − ABMIL Macro-F1 +0,03 … +0,05.
2. E2E-G − E2E-S mikro-makro AUC farkı |Δ| < 0,02 ve GA'sı 0'ı kapsar (en az ikisinde): uçtan uca eğitimde
   geometrinin sayıma katkısı ayırt edilemez.
3. Zarar yok: E2E-G − ABMIL kat içi ITC-negatif AUC farkı > −0,02 (üçünde de).
4. Kanıt çapı gerçek çapı izler: ρ ≥ 0,70 (annotasyonlu tümörlü test slaytları, üç seed'in ortalaması).

Karar kuralı:
- Yöntem çalışıyor: E2E-G − ABMIL Macro-F1 GA alt sınırı > 0 ve mikro-makro AUC farkı > 0, 3 seed'in en az ikisinde.
  Aynı koşul E2E-S için ayrıca değerlendirilir.
- Zarar: ITC-negatif AUC farkı ≤ −0,02 olan seed sayısı ikiyi bulursa yöntem "ITC'ye zararlı" diye raporlanır.
- Geometri: E2E-G − E2E-S mikro-makro AUC GA alt sınırı > 0, 3 seed'in en az ikisinde → uçtan uca eğitimde de
  geometri iddiası. Aksi halde geometri iddiası yalnızca iki aşamalı başlık için (P12) yazılır.
- E2E-G Macro-F1, iki aşamalı A3'ün altında kalırsa (3 seed'in en az ikisinde) bildirinin yöntemi iki aşamalı
  başlıktır; E2E denenmiş ve raporlanmış alternatif olur.
- Yöntem çalışmıyorsa (iki dal da ABMIL'i geçemezse): bildiri teşhis + iki aşamalı başlık olarak yazılır.

## P13 sonucu (13 Aralık 2026; `results/p13_rapor.txt`)

Test, 5 katın birleşimi, her model kendi `auc` epoch'unda. Macro-F1 / kat içi mikro-makro AUC / mikro↔makro karışma /
kat içi ITC-negatif AUC:

| seed | ABMIL | E2E-S | E2E-G | iki aşamalı A3 |
|---|---|---|---|---|
| 0 | 0,619 / 0,881 / 86 / 0,842 | 0,633 / 0,869 / 91 / 0,868 | 0,611 / 0,879 / 94 / 0,869 | 0,691 / 0,959 / 36 / 0,839 |
| 1 | 0,650 / 0,870 / 73 / 0,861 | 0,649 / 0,866 / 74 / 0,865 | 0,632 / 0,870 / 80 / 0,842 | 0,702 / 0,958 / 34 / 0,852 |
| 2 | 0,630 / 0,878 / 70 / 0,826 | 0,628 / 0,872 / 77 / 0,877 | 0,631 / 0,873 / 75 / 0,871 | 0,699 / 0,962 / 30 / 0,835 |

Farklar (hasta kümeli bootstrap, %95 GA):

| seed | E2E-G − ABMIL Macro-F1 | E2E-S − ABMIL Macro-F1 | E2E-G − E2E-S mikro-makro AUC | E2E-G − ABMIL ITC AUC | E2E-S − ABMIL ITC AUC |
|---|---|---|---|---|---|
| 0 | -0,007 [-0,035, +0,020] | +0,014 [-0,017, +0,048] | +0,009 [-0,006, +0,025] | +0,027 [+0,001, +0,060] | +0,026 [-0,003, +0,052] |
| 1 | -0,018 [-0,055, +0,017] | -0,001 [-0,043, +0,036] | +0,003 [-0,010, +0,018] | -0,019 [-0,049, +0,012] | +0,004 [-0,030, +0,035] |
| 2 | +0,001 [-0,018, +0,025] | -0,002 [-0,025, +0,022] | +0,000 [-0,007, +0,008] | +0,045 [+0,005, +0,084] | +0,050 [+0,014, +0,089] |

Kanıt haritasından çap (e > 0,5) ile XML çapı, Spearman ρ: E2E-S 0,928 / 0,395 / 0,086; E2E-G 0,884 / 0,391 / 0,061
(seed 0 / 1 / 2). Kayıtlı ile yeniden hesaplanan olasılık farkı en çok 0,0000.

- KARAR: Yöntem çalışmıyor (E2E-G 0/3, E2E-S 0/3). ITC zararı yok (0/3). Geometri iddiası yalnızca iki aşamalı
  başlık için (0/3). E2E-G üç seed'de de iki aşamalı A3'ün altında → bildirinin yöntemi iki aşamalı başlık; uçtan uca
  deneme raporlanan negatif sonuç.
- Öngörü 1 tutmadı (ortalama E2E-G − ABMIL Macro-F1 −0,008; +0,03 … +0,05 beklemiştim). Öngörü 2 tuttu, ama ikisi de
  etkisiz olduğu için. Öngörü 3 tuttu. Öngörü 4 tutmadı (ortalama ρ 0,445; seed'den seed'e 0,06 … 0,93).
- Boyut dalı mikro/makro kararını fiilen değiştirmiyor: mikro-makro AUC'ler ABMIL'inkiyle aynı düzeyde, karışma
  azalmıyor. Neden sorusu sonradan tanıda (`src/p13_diag.py`, `results/p13_tani.txt`): δ'nın büyüklüğü, eğitim kaybı,
  epoch kuralı, kanıt haritasının yayılımı.

Sonradan gözlem (ön-kayıtta yalnızca zarar kontrolü vardı, iyileşme sorulmadı): yardımcı zayıf denetim kayıpları
(negatif slaytta bütün kanıt 0, tümörlü slaytta en yüksek kanıt 1) ITC'yi iyileştiriyor gibi. Ortalama kat içi ITC AUC
ABMIL 0,843, E2E-S 0,870, E2E-G 0,861; E2E-S farkı iki seed'de anlamlı ya da sınırda. 0,870, P9'daki piksel etiketli
referansın (0,858) üstünde, sağlamlık kontrolündeki en iyi referansın (0,881) altında. Tek koşu ailesinden çıkan bir
desen; sınanmadan bulgu olarak yazılmaz. Sınamak için yeni eğitim gerekir (ör. yalnızca yardımcı kayıplı ABMIL,
boyut dalı olmadan, yeni seed'ler ya da CONCH); yapılırsa önce ön-kayda alınır.

### P13 sonradan tanı (13 Aralık 2026; `results/p13_tani.txt`, `ddbaf0e` ile; kararı değiştirmez)

Açıklayıcı analiz, ön-kayıtta yoktu. Kanıt yayılımı kısmı (`d578d10`) bu koşuda yok.

1. **Kod hatası yok.** δ sıfır değil ve eğitimle büyüyor: ortalama |δ| `auc` → `last` E2E-S 0,034 → 0,098, E2E-G 0,018 →
   0,071. Son epoch'ta makroda doğru yöne kayıyor (medyan δ E2E-S +0,19, E2E-G +0,07), gerçek çapla ilişkisi artıyor
   (ρ E2E-S 0,15 → 0,36, E2E-G 0,36 → 0,54). Ön-kayıttaki "δ her yerde 0 → hata, yeniden koş" koşulu tetiklenmedi.
2. **Seçilen epoch'ta dal fiilen kapalı.** `auc` ckpt'de sınıf logit'lerine kayma ±0,01–0,02; mikro+makro slaytların
   %53 / %59'unda doğru yöne itiyor (yazı tura düzeyi).
3. **Epoch kuralı kurtarmıyor.** Üç seed ortalaması, Macro-F1 / mikro-makro AUC / karışma:

   | kural | ABMIL | E2E-S | E2E-G |
   |---|---|---|---|
   | auc | 0,633 / 0,876 / 76 | 0,637 / 0,869 / 81 | 0,625 / 0,874 / 83 |
   | nll | 0,626 / 0,891 / 77 | 0,612 / 0,890 / 78 | 0,612 / 0,891 / 77 |
   | last | 0,621 / 0,865 / 80 | 0,630 / 0,855 / 85 | 0,624 / 0,861 / 84 |

   Hiçbir kuralda E2E mikro-makro AUC'yi artırmıyor ya da karışmayı azaltmıyor. `last`'ta E2E-S'nin küçük Macro-F1 artısı
   (+0,009) mikro/makro ayrımından gelmiyor (AUC −0,010, karışma +5).
4. **Eğitim kümesi hızla ezberleniyor.** Eğitim kaybı (CE + yardımcı) epoch 0 / 4 / 10 / 49: ABMIL 0,63 / 0,18 / 0,04 /
   0,004; E2E'ler benzer. `auc` epoch'undaki kayıp 0,17–0,23, yani seçim ~4. epoch civarında.

Yorum (sonradan, sınanmadı): ABMIL dalı eğitim slaytlarında mikro/makroyu birkaç epoch'ta ayırıyor. Sıfırdan başlayan δ'ya
düzeltecek eğitim hatası kalmıyor; δ ancak eğitim kümesi ezberlendikten sonra büyüyor ve o noktada genelleme sinyali
taşımıyor. İki aşamalı başlık ise temel modelin görmediği kat (val) üzerinde kuruluyor; boyut öznitelikleri tam da temel
modelin yanıldığı slaytlarda öğreniliyor. Bildirideki "neden iki aşamalı" cümlesinin adayı bu, bulgu olarak değil
açıklama olarak yazılır.

Yan gözlem: ABMIL'in mikro-makro AUC'si `nll` kuralında 0,891, `auc` kuralında 0,876. A3 − A1 kazancı `auc` ckpt'leri
üzerinde ölçüldü. Sağlamlık için `stage_gate --rule nll` ile tekrarlanmalı (UNI açılan bir sonraki Colab oturumuna,
kanıt yayılımı tanısıyla birlikte).

## P14 — Sayımı koruyan taban: softmax'ı kaldırmak boyut körlüğünü düzeltir mi? (17 Aralık 2026, koşudan önce)

**Neden.** Kazancın %84–92'si sayımdan geliyor (P12a). Hakem "toplamı koruyan bir MIL'le kıyasladın mı?" diye
sorar. Not: Additive MIL (Javed ve ark., NeurIPS 2022) bu taban değil; dikkat ağırlıkları yine softmax ile
normalize ediliyor (makale kontrol edildi). Slaytlardaki "Additive MIL, toplam havuzlama" ifadesi bildiride
kullanılmayacak.

**Model (ABMIL-Σ, `abmil_sig`).** ABMIL ile aynı katmanlar ve ham skor s_i. Tek fark toplama: ağırlık σ(s_i),
slayt temsili z = Σ σ(s_i) h_i / 1000 (sabit ölçek; torba başına normalizasyon yok). Dikkat çıkışının yanlılığı −4
ile başlar. Protokol P9 ile aynı (bölünmeler, 50 epoch, `auc` kuralı, eğitimde en çok 12.000 yama). 3 seed (0, 1, 2).
Not: eğitimde 12.000 yamalık alt örnekleme, büyük slaytlarda eğitimdeki toplamı testtekinden küçük tutar.

**Karşılaştırma.** ABMIL (softmax), ABMIL-Σ, iki aşamalı A3. Hasta kümeli bootstrap (birincil), seed başına.

**Öngörüler (olasılıklar kaba).**
1. ABMIL-Σ − ABMIL mikro-makro AUC alt sınırı > 0, 3 seed'in en az 2'sinde (%55).
2. A3 − ABMIL-Σ Macro-F1 alt sınırı > 0, en az 2'sinde (%70).
3. ABMIL-Σ ITC'de kötü: ITC AUC farkı ≤ −0,02, en az 2'sinde (%50; tek yamanın katkısı binlerce normal yamanın
   toplamında kaybolabilir).

**Karar kuralları.**
- a) ABMIL-Σ − ABMIL mi-ma AUC alt sınırı > 0 ve mikro↔makro karışması azalıyor, en az 2/3 → bildiride "softmax
  nedensel" (müdahale kanıtı). Değilse → "toplamı korumak tek başına yetmiyor; boyut dikkatten açıkça ölçülünce geri
  geliyor".
- b) A3 − ABMIL-Σ Macro-F1 alt sınırı > 0, en az 2/3 → A3 bildirinin yöntemi, ABMIL-Σ taban. Üst sınır < 0, en az
  2/3 → ana katkı teşhis + nedensellik; A3 "yeniden eğitimsiz, mm çıktılı alternatif". Arada → eşdeğer; A3'ün farkı
  yeniden eğitimsiz olması ve mm çıktısı.
- Seed 0 tek başına karar vermez (ara sonuç).

## P15 — Hasta düzeyinde pN (17 Aralık 2026, koşudan önce)

**Neden.** Mikro↔makro hatası klinikte pN1mi ile pN1 karışmasına dönüşür. Eğitim gerektirmez.

**Kurulum (`src/pn_stage.py`).** CAMELYON17 hastaları, yalnızca 5 nodu da veride olanlar (170). Gerçek pN,
Camelyon+ slayt etiketlerinden CAMELYON17 kurallarıyla (pN0, pN0(i+), pN1mi, pN1, pN2; pozitif nod = mikro ya da
makro); resmi pN etiketleri kullanılmıyor. Tahmini pN aynı kurallarla slayt tahminlerinden. Kollar: ABMIL, A1, A3,
(tamamsa) ABMIL-Σ. Ölçüler: kuadratik kappa, doğruluk, pN1mi↔pN1 karışma. Hasta bootstrap'ı.

**Öngörüler.**
1. pN1mi↔pN1 karışması A3'te ABMIL'e göre en az %30 az, 3 seed'in en az 2'sinde.
2. QWK artışı küçük: ortalama A3 − ABMIL < +0,03 (slayt düzeyinde de QWK neredeyse oynamamıştı: 0,895 → 0,905).

**Karar.** Öngörü 1 tutarsa bildiride hasta düzeyi klinik karşılık paragrafı; tutmazsa pN yalnızca sınırlılıklarda.

## P16 — Sağlamlık kontrolleri (17 Aralık 2026, koşudan önce)

**(a) Hasta kümeli bootstrap ile A3 − A1** (UNI s0, s1, s2, CONCH s2). Öngörü: dördünde de Macro-F1 alt sınırı > 0
kalır. Kural: tutmayan olursa bildiride hasta kümeli aralıklar ve "x/4" yazılır.

**(b) Sınıf içi çap ρ** (dikkat çapı ile XML çapı; yalnız mikro, yalnız makro; ITC bilgi amaçlı). Öngörü: UNI
ortalamasında makro içi ρ ≥ 0,40, mikro içi ρ bundan düşük (mikro lezyon 1–16 yama, çözünürlük sınırlı). Kural:
makro içi ρ < 0,30 → bildiride "çap sınıfı izliyor, sınıf içi boyutu zayıf izliyor"; "çap gerçek boyutu izliyor"
iddiası yalnızca sınıflar arası kalır.

**(c) Başka epoch kuralı** (`stage_gate --rule nll`, UNI seed 0, 1, 2; ABMIL'in mi-ma AUC'si bu kuralda 0,891). Öngörü:
A3 − A1 kazancı küçülür ama en az 2/3'te Macro-F1 alt sınırı > 0 ve mi-ma AUC kazancı ≥ +0,04. Kural: tutmazsa
kazancın epoch kuralına bağlı olduğu yazılır, ana sonuç iki kuralla birlikte raporlanır.

**Ertelenenler.** ITC sınaması (yalnız yardımcı kayıplı ABMIL) bildiri dışına, teze bırakıldı. Kanıt yayılımı
tanısı isteğe bağlı (`--diag`).

### P16 eki (17 Aralık 2026, 10:30; koşudan önce, P14–P16 sonuçlarından hiçbiri görülmedi)

**(d) Doğrulamaya hiç bakmadan seçilen taban** (`stage_gate --rule last`, UNI seed 0, 1, 2; son epoch). Neden: `nll`
kuralı da doğrulama kümesine bakıyor; "doğrulama kümesi hem epoch seçiminde hem ikinci aşamada kullanıldı" itirazına
karşı temiz kontrol son epoch. (Test kümesi hiçbir adımda kullanılmadığı için iyimser yanlılık söz konusu değil; soru,
kazancın belirli bir checkpoint seçimine bağlı olup olmadığı.) Öngörü: en az 2/3'te A3 − A1 Macro-F1 alt sınırı > 0 ve
mi-ma AUC kazancı ≥ +0,04 (son epoch'ta ABMIL'in mi-ma AUC'si 0,865, `auc` kuralından düşük; kazancın küçülmesini
beklemiyorum). Kural: tutmazsa kazancın epoch seçimine bağlı olduğu yazılır, ana sonuç kurallarla birlikte raporlanır.
Sınıf içi ρ eşikleri (b) değişmedi.

## P16 (a, b) sonucu (17 Aralık 2026; `results/p16_ab.txt`)

**(a) Hasta kümeli bootstrap, A3 − A1** (Macro-F1 [%95 GA] / mi-ma AUC):
UNI s0 +0,066 [+0,047, +0,088] / +0,078; UNI s1 +0,062 [+0,042, +0,084] / +0,086; UNI s2 +0,061 [+0,039, +0,083] / +0,089;
CONCH s2 +0,037 [+0,017, +0,057] / +0,059. **4/4 → öngörü tuttu**; hasta kümeli aralıklar bildiride birincil (slayt
düzeyi aralıklarla neredeyse aynı). Ham ABMIL'e göre (A3 − A0) de 4/4 anlamlı: +0,072, +0,052, +0,069, +0,050.

**(b) Sınıf içi Spearman ρ, dikkat çapı ile XML çapı** [slayt bootstrap %95 GA]:

| | ITC (n=47) | mikro (n=165) | makro (n=248) |
|---|---|---|---|
| UNI s0 | +0,54 [+0,29, +0,75] | +0,54 [+0,39, +0,67] | +0,78 [+0,70, +0,85] |
| UNI s1 | +0,54 | +0,50 | +0,79 |
| UNI s2 | +0,56 | +0,52 | +0,81 |
| CONCH s2 | +0,34 | +0,57 | +0,78 |
| oracle (UNI) | +0,58 | +0,57 | +0,91 |

UNI ortalaması makro içi +0,794, mikro içi +0,521. **Öngörü tuttu** (makro ≥ 0,40, mikro daha düşük). Karar: "çap sınıf
içinde de boyutu izliyor" yazılabilir. Mikro ve ITC içinde dikkat çapı piksel etiketli üst sınıra çok yakın.

## P15 sonucu (17 Aralık 2026; `results/p15_pn_ara.txt`; ABMIL-Σ olmadan, karar bunda verilir)

170 hasta (pN0 49, pN0(i+) 16, pN1mi 35, pN1 49, pN2 21).

| seed | QWK ABMIL / A1 / A3 | pN1mi↔pN1 karışma ABMIL / A1 / A3 | A3 − ABMIL karışma [%95 GA] |
|---|---|---|---|
| 0 | 0,892 / 0,868 / 0,903 | 16 / 19 / 6 | −10 [−18, −3] |
| 1 | 0,898 / 0,870 / 0,884 | 16 / 13 / 9 | −7 [−14, −1] |
| 2 | 0,874 / 0,869 / 0,887 | 15 / 15 / 8 | −7 [−14, +0] |

**Öngörü 1 tuttu** (≥ %30 azalma 3/3) → bildiride hasta düzeyi klinik karşılık paragrafı. **Öngörü 2 tuttu** (QWK
ortalama farkı +0,003; anlamlı değil 0/3). Yalnız eşik ayarı (A1) pN1mi↔pN1 karışmasını azaltmıyor; azalma boyuttan geliyor.

Sonradan gözlem (karar değiştirmez): A3'te gerçek pN0 hastaların yarıya yakını pN0(i+) tahmin ediliyor (seed 0'da 25/49);
yanlış ITC çağrıları. Klinikte pN0 ile pN0(i+) arasında tedavi farkı küçük, ama bildiride sınırlılık olarak anılmalı.

## P14 sonucu (18 Aralık 2026; `results/p14_rapor.txt`, hasta kümeli bootstrap)

| seed | Macro-F1 ABMIL / ABMIL-Σ / A3 | mi-ma AUC | Mi↔Ma karışma | ITC AUC |
|---|---|---|---|---|
| 0 | 0,619 / 0,560 / 0,691 | 0,881 / 0,917 / 0,959 | 86 / 42 / 36 | 0,842 / 0,636 / 0,839 |
| 1 | 0,650 / 0,548 / 0,702 | 0,870 / 0,927 / 0,958 | 73 / 40 / 34 | 0,861 / 0,615 / 0,852 |
| 2 | 0,630 / 0,534 / 0,699 | 0,878 / 0,917 / 0,962 | 70 / 51 / 30 | 0,826 / 0,627 / 0,835 |
| ort. | 0,633 / 0,547 / 0,697 | 0,876 / 0,920 / 0,960 | 76 / 44 / 33 | 0,843 / 0,626 / 0,842 |

Farklar [%95 GA]: ABMIL-Σ − ABMIL mi-ma AUC +0,037 [−0,001, +0,075], +0,057 [+0,020, +0,092], +0,039 [+0,003, +0,075];
ITC AUC −0,21 / −0,25 / −0,20 (hepsi anlamlı); Macro-F1 −0,06 / −0,10 / −0,10. A3 − ABMIL-Σ Macro-F1 +0,131 / +0,154 /
+0,165, mi-ma AUC +0,041 / +0,031 / +0,045 (hepsi anlamlı).

**Kararlar.** a) 2/3 → bildiride "softmax nedensel" (müdahale kanıtı); dürüst ifade: mi-ma AUC artışı 3 seed'in 2'sinde
anlamlı, üçüncüde sınırda; karışma üçünde de azalıyor (ortalama 76 → 44). b) A3 − ABMIL-Σ 3/3 → A3 bildirinin yöntemi,
ABMIL-Σ taban. **Öngörü 1, 2, 3 tuttu.**

Yorum: softmax boyutu siliyor (normalizasyonu kaldırınca mikro↔makro düzeliyor), toplam ise küçük lezyonu siliyor (ITC
çöküyor, mikroların bir kısmı tümörsüz sanılıyor). A3 ikisini birden koruyan tek kol. Sonradan gözlem: ABMIL-Σ'nın `auc`
epoch'ları geç (8–47), ABMIL'inki erken (1–7, birkaç istisna); toplama eğitim dinamiğini de değiştiriyor.

## P15 son hâli (ABMIL-Σ dahil; `results/p15_pn.txt`)

| | QWK (3 seed ort.) | pN1mi↔pN1 karışma (ort.) |
|---|---|---|
| ABMIL | 0,888 | 15,7 |
| A1 | 0,869 | 15,7 |
| ABMIL-Σ | 0,802 | 6,7 |
| A3 | 0,891 | 7,7 |

Karar değişmedi (öngörü 1 ve 2 tuttu). Ek: ABMIL-Σ pN1mi↔pN1 karışmasını A3 kadar azaltıyor ama küçük metastazları kaçırıp
hastaları düşük evrelendiriyor; QWK düşüşü 3/3 anlamlı (−0,110, −0,059, −0,090). A3 − ABMIL-Σ QWK +0,121, +0,044, +0,103
(2/3 anlamlı). Slayt düzeyindeki ikilem hasta düzeyinde de geçerli.

## P16 (c, d) sonucu (`results/p16_rapor.txt`)

**(c) `nll`:** A3 − A1 Macro-F1 +0,067 [+0,046, +0,087], +0,068 [+0,050, +0,088], +0,054 [+0,033, +0,074]; mi-ma AUC
+0,082 / +0,080 / +0,081. 3/3 → **öngörü tuttu**; kazancın küçüleceği tahmini tutmadı, kazanç aynı kaldı. Bu kuralda taban
mi-ma AUC 0,880–0,903, A3 0,965–0,979.

**(d) `last` (doğrulamaya bakmadan):** A3 − A1 Macro-F1 +0,038 [+0,014, +0,063], +0,061 [+0,040, +0,083], +0,064 [+0,041,
+0,087]; mi-ma AUC +0,088 / +0,087 / +0,093. 3/3 → **öngörü tuttu**. Kazanç checkpoint seçimine bağlı değil.

**Durum:** P14–P16'nın bütün ön-kayıtlı soruları kapandı. Bildiri için zorunlu deney kalmadı; P13 kanıt yayılımı tanısı
ve ITC sınaması bildiri dışında (teze).

## Şekil verisi (18 Aralık 2026, sonradan, betimleyici)

`src/fig_export.py` (Colab) ve `src/figures.py` (yerel) bildiri şekillerini üretir. Yeni karar yok; yalnız bir ek betimleme:
maskeli bütün tümörlü test slaytlarında (UNI seed 0) ABMIL-Σ'nın sigmoid ağırlık toplamında tümör çekirdeğinin payı ve A3'ün
τ₁ üstü yama sayısı, P12b'deki softmax payının yanına konur (sekil_ikilem b, c). Bunlar önceden kayıtlı değildir; bildiride
"sonradan, betimleyici" olarak verilir ve hiçbir hipotez testi bunlara dayanmaz. Harita slaytları elle değil fig_export'taki
kuralla seçilir. Colab kontrolü: 17 harita slaytının 17'sinde yeniden hesaplanan sayım ve çap slides.csv ile birebir aynı.

### Şekil verisi sonuçları (18 Aralık 2026, sonradan, betimleyici)

- Ana tablo `preds.csv`'den yeniden hesaplandı; P14 ve P15 raporlarıyla birebir aynı (Macro-F1 0,633 / 0,547 / 0,697;
  pN QWK 0,888 / 0,802 / 0,891; pN1mi↔pN1 15,7 / 6,7 / 7,7). Sağlamlık aralıkları P16 raporuyla aynı.
- Tümöre düşen pay, medyan (UNI seed 0, maskeli tümörlü test slaytları; ITC 33, mikro 163, makro 248):
  softmax ITC 0,445 / mikro 0,882 / makro 0,991 (makro/mikro 1,12×); ABMIL-Σ sigmoid toplamında ITC 0,0008 /
  mikro 0,009 / makro 0,31 (34×); A3 τ₁ üstü yama sayısı ITC 9 / mikro 24 / makro 824 (33×; tümör yaması oranı 53×).
  Yorum: toplamda küçük lezyonun katkısı binlerce normal yamanın arasında %1'in altında kalıyor; ITC çöküşünün ölçülmüş
  karşılığı bu.
- pN0→pN0(i+) yanlış çağrıları: tümörsüz slayta ITC deme oranı ABMIL 0,013–0,016, A1 0,129–0,135, A3 0,124–0,133,
  ABMIL-Σ 0,029–0,041. 49 pN0 hastadan pN0(i+) denen: ABMIL 6 / 2 / 4, A1 25 / 30 / 28, A3 25 / 29 / 27.
  A1 ile A3 aynı → kaynak boyut öznitelikleri değil, ikinci aşamanın sınıf dengeli ağırlığı (54 ITC slaytı). A3'ün
  pN1mi↔pN1 kazancı A1'e göre de geçerli (A1 19 / 13 / 15 → A3 6 / 9 / 8), yani boyutun etkisi aynı ITC eğilimi altında
  ölçülüyor. Dengesiz ağırlıkla yeniden uydurma denenmedi; denenirse sonradan ve ayrı raporlanır.
