# P13 taslağı — yöntem (henüz ön-kayıt değil)

12 Aralık 2026, P11/P12 sonuçlarından önce yazıldı. P11, P12a ve P12 eki sonuçlanınca aşağıdaki dallardan
biri seçilir, eşikleriyle birlikte `predictions.md`'ye P13 olarak kopyalanır ve ancak ondan sonra koşulur.

## Hangi dal?

| P11 | P12a (aynı modelde geometri > sayım) | P12 eki (çapraz uydurmada geometri > sayım) | Dal |
|---|---|---|---|
| tutmadı | — | — | B planı: teşhis + belirsizlikle triyaj; P13 yok |
| tuttu | hayır | hayır | E2E-S (sayım dalı) |
| tuttu | evet | hayır | E2E-G (geometri dalı) |
| tuttu | hayır | evet | E2E-G + T (taşınma testi ana bulgulardan biri) |
| tuttu | evet | evet | E2E-G + T |

## Ortak tasarım (E2E-S ve E2E-G)

Omurga ve eğitim P9 ile aynı: donuk UNI öznitelikleri, ABMIL, 50 sabit epoch, AdamW 1e-4, wd 1e-5,
eğitimde en çok 12.000 yama, 5 kat, epoch seçimi `auc` kuralı, seed 0–2.

1. **ABMIL kolu değişmez:** h_i = fc(x_i), softmax dikkatiyle z, taban logit'ler ℓ (4 sınıf).
2. **Kanıt başı (yeni):** e_i = σ(w·h_i + b), her yama için normalize edilmemiş tümör kanıtı (0–1).
   Dikkatten ayrı tutulur; dikkatin görevi (sınıflandırma için seçmek) bozulmaz.
3. **Zayıf denetim kayıpları (piksel etiketi yok):**
   - L_neg: tümörsüz eğitim slaytlarında bütün yamalar için BCE(e_i, 0). MIL'in standart varsayımı:
     negatif slaytta tümörlü yama yoktur. Kanıt ölçeğini her modelde aynı yere sabitler.
   - L_pos: tümörlü slaytlarda BCE(max_i e_i, 1). En az bir yama tümörlüdür.
4. **Boyut öznitelikleri s (dal burada ayrışır):**
   - E2E-S: s = [log(1 + Σ e_i)] (yumuşak sayım).
   - E2E-G: yumuşak sayıma ek olarak, e_i yama koordinatlarıyla 2B ızgaraya konur, w ∈ {3, 9, 17} yamalık
     pencerelerde (≈ 0,37 / 1,1 / 2,1 mm) ortalama kanıt alınır, her pencere boyu için en yüksek değer
     (LogSumExp ile yumuşak maksimum) öznitelik olur: "bu boyda dolu bir bölge var mı". 17 yama ≈ 2 mm,
     mikro/makro sınırı. Fikir: "çok ölçekli kütle" önerisi (dış rapor); bağlı bileşenin türevlenebilir yaklaşığı.
5. **Koşullu bağlantı:** δ = küçük MLP(s), tek sayı. Son logit'ler: mikro ℓ − δ/2, makro ℓ + δ/2;
   negatif ve ITC logit'leri değişmez. Boyut yalnızca mikro/makro kararını kaydırır (P12c: çapraz uydurma
   kaybı negatif ve ITC'de toplanıyordu).
6. **Kayıp:** CE + L_neg + L_pos, ağırlıklar 1 (ayarlanmaz; test görülerek hiçbir şey seçilmez).

## Değerlendirme (taslak)

- Kollar, hepsi UNI, seed 0–2, aynı bölünmeler:
  ABMIL (mevcut `p9uni_abmil_s{k}[_seed{s}]`), E2E (seçilen dal), toplam havuzlama kıyası
  (softmax yerine σ(a_i) ile ağırlıklı toplam; Additive MIL'e en yakın basit kıyas), iki aşamalı başlık A3 (P10–P12),
  AceMIL (çalıştırılabilirse, ikincil).
- Ölçüler: 4 sınıflı Macro-F1 ve mikro-makro AUC (birincil), mikro↔makro karışma, ITC-negatif AUC
  (zarar kontrolü), kanıt haritasından çıkan çap ile XML çapı arasında ρ (P11c gibi).
- İstatistik: eşleştirilmiş bootstrap; CAMELYON17 hastaları için hasta düzeyinde küme bootstrap'ı
  (bir hastanın 5 slaytı birlikte örneklenir; şimdiki slayt düzeyi bootstrap güven aralıklarını daraltıyor olabilir).
- Karar kuralı (taslak):
  - Yöntem çalışıyor: E2E − ABMIL Macro-F1 GA alt sınırı > 0 ve mikro-makro AUC farkı > 0, üç seed'in en az ikisinde.
  - Zarar yok: ITC-negatif AUC farkı > −0,02, üç seed'in en az ikisinde.
  - E2E-G için ek: E2E-G − E2E-S mikro-makro AUC alt sınırı > 0, üç seed'in en az ikisinde; yoksa geometri iddiası
    yazılmaz (E2E-S de bu yüzden her durumda koşulur).
  - Toplam havuzlamayı geçemiyorsa yenilik iddiası "normalize edilmemiş sayım"ın ötesine geçmez.

## T — taşınma testi (P12 eki tutarsa; GPU gerekmez, dakikalar)

İki aşamalı başlık bir model grubunda eğitilip başka modellere yeniden eğitilmeden uygulanır:
UNI seed 0'ın 5 modelinin doğrulama satırlarında eğit → UNI seed 1, seed 2 ve CONCH seed 2'nin test satırlarına uygula.
Kollar: boyutsuz (A1), sayım (A3c), geometri (A3g). Soru: farklı seed'e ve farklı omurgaya geçerken hangisi ayakta kalıyor?
Tutarsa yöntemin ikinci yüzü olur: "eğitimsiz, modelden bağımsız, mm cinsinden boyut başlığı".

## Maliyet

E2E bir dal için 15 eğitim (5 kat × 3 seed) × ~20 dk ≈ 5 saat L4. E2E-S her durumda gerekli; E2E-G seçilirse +5 saat;
toplam havuzlama kıyası +5 saat. Kod ve sahte veri sınaması ~1 gün. T: dakikalar.
