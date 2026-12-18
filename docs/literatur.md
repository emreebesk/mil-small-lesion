# Literatür ve yenilik iddiası

Durum: 17 Aralık 2026. Kaynakların doğrulama durumu her satırda yazılı. "Doğrulandı" = birincil kaynak (makale, PDF ya da
resmi sayfa) açılıp ilgili iddia kontrol edildi. "İkinci el" = başka bir yapay zekâ özetinden, birincil kaynaktan teyit
edilmedi; bildiriye girmeden önce PDF'ten bakılacak.

---

## 1. Yenilik iddiası (şu anki hâli)

**Tek cümle:** Boyutun sınıfı tanımladığı küçük metastaz evrelemesinde (ITC ≤ 0,2 mm, mikro ≤ 2 mm, makro > 2 mm) softmax
dikkatli MIL'in boyut körlüğünü ölçen, bunu mikro↔makro hatasına bağlayan ve boyutu piksel etiketi olmadan, modelin ham
dikkat skorlarından milimetre cinsinden geri alan ilk çalışma (bulabildiğimiz kadarıyla).

**Katkılar:**
1. **Teşhis ve ölçüm.** Makroda mikroya göre 53 kat fazla tümör yaması var, tümöre düşen softmax dikkati yalnızca 1,12 kat
   fazla (P12b). Mikro↔makro karışmasının kaynağı bu sıkışma.
2. **Yöntem.** Eğitilmiş bir ABMIL'e sonradan eklenen iki aşamalı boyut başlığı: ham skorlardan şüpheli yama sayısı, en
   büyük bitişik grup ve mm çapı. Macro-F1 +0,06, karışma yarıya iniyor; 3 seed ve 2 temel modelde tekrarlandı (P11). Çap
   gerçek çapla ρ 0,84 (P11c).
3. **Negatif sonuç ve açıklaması.** Boyutu uçtan uca öğrenmek çalışmıyor; eğitim kümesi birkaç epoch'ta ezberlendiği için
   boyut dalına düzeltecek hata kalmıyor (P13). İki aşamalı tasarımın gerekçesi bu.

**İddia ETMEDİKLERİMİZ (bilinen ya da küçük):**
- Ortalama alan toplayıcının küme büyüklüğünü kaybetmesi genel olarak biliniyor (GIN). **Softmax dikkatin sayım bilgisini
  sildiği de açıkça gösterilmiş:** görsel soru yanıtlamada (Zhang, Hare, Prügel-Bennett, ICLR 2018) ve Transformer'larda
  (arXiv 2310.08661). Zhang ve ark. 2018 çözüm olarak sayımı dikkat haritasının kendisinden çıkarıyor; bizim yaklaşımımızın
  kavramsal öncülü bu. Biz bunu keşfetmiyoruz; tüm slayt MIL'inde, sınıfın boyutla tanımlandığı bir klinik görevde darboğaz
  olduğunu ölçüyor ve sayımın ötesinde mm cinsinden geometriye taşıyoruz.
- Dikkatin birkaç yamada yoğunlaşması biliniyor (ACMIL). Bizim katkımız, yoğunlaşmanın boyutu silmesi.
- Ham (softmax öncesi) skorların torbalar arası karşılaştırılabilir olması AttriMIL'de var. Biz bunu boyut ölçümü için
  kullanıyoruz.
- Geometrinin sayıma katkısı küçük (+0,006 … +0,014 mi-ma AUC, P12a). Kazancın çoğu sayımdan; büyüklüğüyle yazılacak.

**Bekleyen sonuçlar kapandı (18 Aralık 2026):**
- **P14:** Softmax'ı kaldırmak (ABMIL-Σ) mikro↔makro karışmasını 76'dan 44'e indiriyor (mi-ma AUC artışı 2/3 anlamlı) →
  softmax nedensel. Ama ITC AUC 0,84'ten 0,63'e çöküyor → toplam küçük lezyonu siliyor. A3 her ölçüde ikisinden iyi (3/3).
  Katkı 4 olarak eklenir: **softmax ile toplam arasındaki ikilem** ve onu çözen iki aşamalı başlık.
- **P16 (b):** Sınıf içi ρ makro 0,79, mikro 0,52 (piksel etiketli üst sınır 0,91 / 0,57) → "çap fiziksel boyutu izliyor"
  kısıtsız yazılır.
- **P16 (c, d):** Kazanç epoch seçimine bağlı değil (`nll` ve son epoch'ta 3/3).
- **P15:** Hasta düzeyinde pN1mi↔pN1 karışması 3/3 en az %30 az; ABMIL-Σ ise QWK'yi 3/3 düşürüyor (küçük metastazı kaçırıp
  düşük evrelendiriyor).

**SİU çerçevesi:** Boyut bilgisi skorların toplam genliğinde taşınıyor; softmax, otomatik kazanç kontrolü gibi bu genliği
sabitliyor. Giriş ve mekanizma şekli bu dille yazılabilir.

---

## 2. Kaynaklar

### 2.1 Veri ve görev tanımı

| Kaynak | Ne söylüyor / ne kullanıyoruz | Durum |
|---|---|---|
| **Camelyon+** — Ling ve ark., Scientific Data 2025, DOI 10.1038/s41597-025-05586-5 (PMC12331887) | 4 sınıflı yeniden etiketleme. 1.399 slayttan 49'u elendi (26 tedavi yanıtı, 12 bulanıklık, 4 kalite, 4 şüpheli bölge, 3 boyama), 1.350 kaldı. Tablo 9, UNI 20×: ABMIL Macro-F1 59,6 ± 2,12, Gate-ABMIL 59,7, CLAM-SB 56,4, **CLAM-MB 66,6 ± 5,70 (en iyi)**, TransMIL 60,0. Protokol: tabakalı 5 katlı; yalnızca aynı hastanın aynı etiketli slaytları birlikte tutuluyor (katı hasta düzeyi değil). Sınıf başına sayı yok, yalnızca karışıklık matrisleri; ITC en zayıf sınıf. **Bizimle kıyas:** ABMIL 0,633, A3 0,697; protokol farklı, referans olarak yazılır | Doğrulandı |
| **CAMELYON17** — Bándi ve ark., IEEE TMI 38(2):550–560, 2019, DOI 10.1109/TMI.2018.2867350 | Slayt kategorileri (makro > 2 mm; mikro > 0,2 mm ve/veya > 200 hücre, ≤ 2 mm; ITC ≤ 0,2 mm ve < 200 hücre). pN: pN0, pN0(i+) yalnız ITC, pN1mi mikro var makro yok, pN1 1–3 pozitif nod ve en az bir makro, pN2 4–9 pozitif nod ve en az bir makro. P15 kurallarımızla aynı. Merkezlere göre piksel aralığı 0,226–0,25 µm (Radboud ~0,243, Utrecht ~0,226, LabPON 0,25): mm dönüşümünde en fazla ~%7 sapma (0,226 / 0,243; patient_162_node_2 slaytında okunan 0,2274), sınırlılıklara bir cümle. Yarışmada kappa 0,89 ile −0,13 arası (özet) | Künye ve kappa aralığı doğrulandı (özet); tanımlar ve piksel aralığı PDF'ten teyit edilecek |
| **ABMIL** — Ilse ve ark., ICML 2018 | Taban model; kapılı dikkat, softmax ağırlıklı ortalama | Bilinen |

### 2.2 Toplama, sayım ve dikkat yoğunlaşması (yenilik sınırı)

| Kaynak | Ne yapıyor | Bizden farkı | Durum |
|---|---|---|---|
| **Learning to Count Objects in Natural Images for VQA** — Zhang, Hare, Prügel-Bennett, ICLR 2018, arXiv 1802.05766 | Softmax ile normalize edilmiş yumuşak dikkatin sayımı engellediğini gösteriyor; sayım özelliklerini dikkat haritasının kendisinden çıkaran türevlenebilir bir bileşen öneriyor. Zhang'ın tezinde (arXiv 2103.04957): ağırlıklar toplamı 1'e normalize edilince ağırlıklı toplam iki görüntüde aynı çıkıyor ve sayım bilgisi tamamen kayboluyor | **En yakın kavramsal öncül.** Doğal görüntülerde nesne sayımı; patoloji, fiziksel boyut, evreleme yok. Bildiride mutlaka atıf | Doğrulandı (arama özeti) |
| **Counting and Algorithmic Generalization with Transformers** — arXiv 2310.08661 | Katman normalizasyonu ve softmax'ı, standart Transformer'ın sayımı genellenebilir biçimde öğrenememesinin iki ana nedeni olarak gösteriyor; softmax'la ağırlıklar 1/d oluyor | Genel teori ve oyuncak görevler; atıf | Doğrulandı (arama özeti) |
| **Limitations of Normalization in Attention Mechanism** — Mudarisov ve ark., arXiv 2508.17821 | Softmax ve uzunluktan bağımsız her normalizasyonun içsel bir kapasite sınırı olduğu; seçilen token sayısı arttıkça ayırt etme gücünün düştüğü | Genel teori; isteğe bağlı atıf | Doğrulandı (arama özeti) |
| **GIN** — Xu ve ark., ICLR 2019 | Ortalama ve maksimum toplayıcılar eleman sayısı farklı kümeleri ayırt edemez; toplam edebilir | Genel ilke; patoloji ya da boyut yok. Bizim teşhisimizin teorik dayanağı | Bilinen; atıf ayrıntısı yazımda kontrol |
| **ACMIL** — Zhang ve ark., ECCV 2024, arXiv 2311.07125 | Dikkatin birkaç yamada yoğunlaştığını gösteriyor (Top-K birikimli dikkat; ikinci ele göre Camelyon16'da en yüksek 10 yamanın toplamı 0,87); bunu aşırı öğrenmeye bağlıyor, dikkati yaymaya çalışıyor | Boyuta ya da sayıma bağlamıyor; ikinci ele göre küçük tümörlerde dikkati yaymanın yerelleştirmeyi bozduğunu kısıt olarak yazıyorlar | Kavram doğrulandı; rakamlar ikinci el |
| **AttriMIL** — Cai ve ark., Medical Image Analysis 2025, DOI 10.1016/j.media.2025.103631, arXiv 2404.00351 | Öznitelik skoru s_i = u_i h_i c, u_i normalize edilmemiş dikkat (Denk. 7); gerekçe: örnek sayısının etkisini kaldırıp torbalar arası karşılaştırma. Torba tahmini Ŷ = b + Σ a_i h_i c, a_i = u_i / Σu_j ile normalize (Denk. 6). Sıralama kısıtı torbaların en yüksek skorlarını karşılaştırıyor (Denk. 10–11). Veri: Camelyon16 (ikili), TCGA-NSCLC, UniToPatho | Ham skor kullanımının öncülü (yöntem bölümünde atıf). Boyut, sayım, evreleme yok | Doğrulandı (arXiv v1, Denk. 6–7 18 Aralık'ta yeniden okundu) |
| **Additive MIL** — Javed ve ark., NeurIPS 2022 | g(x) = Σ_i p(α_i f(x_i)), α_i = softmax_i(m(x)): yama katkılarını topluyor, ama dikkat ağırlıkları softmax ile toplamı 1 olacak biçimde ölçekleniyor; tümör büyüdükçe yama başı ağırlık küçülür | **Sayımı korumuyor.** Yazımda: "yama çıktılarını toplasa da dikkat ağırlıklarını softmax ile ölçekler". "Toplamı koruyan yöntem" diye atıf yapılmayacak | Doğrulandı |
| **ASMIL** — arXiv 2603.06658 | "Normalize sigmoid": σ(z_i)/Σσ(z_j); toplam yine 1. Amaç dikkat yoğunlaşmasını yumuşatmak | Sayımı korumuyor; ABMIL-Σ tabanımızın yerini tutmaz | İkinci el |

### 2.3 Küçük lezyon, boyut ve uzamsal nicelleştirme

| Kaynak | Ne yapıyor | Bizden farkı | Durum |
|---|---|---|---|
| **SMMILe** — Gao ve ark., Nature Cancer 2025, DOI 10.1038/s43018-025-01060-8 | Süper-yama tabanlı uzamsal nicelleştirme (yama düzeyinde tümör oranı, harita) | mm çapı yok; ITC/mikro/makro yok (Camelyon16 ikili); softmax | İkinci el + ilk tarama |
| **D'Amato ve ark.** — Scientific Reports 2025 | Zayıf denetimli tümör yüzdesi regresyonu | Eğitimde yüzde etiketi gerekiyor; mm çapı yok | İlk tarama |
| **CASiiMIL** — Su ve ark., IEEE JBHI 2024, DOI 10.1109/JBHI.2024.3439499, arXiv 2309.09412 | Küçük tümörlerin (< %1 alan) MIL'de kaybolması; negatif anahtarlarla çapraz dikkat | İkili tespit; boyut ayrımı yok | İkinci el |
| **Small-lesion evidence under budgeted acquisition** — arXiv 2611.38045 (CBM'ye gönderilmiş, hakem sürecinde) | CAMELYON+ ve UNI; bütçeli taramada (SASHA) ITC kaybı. İkinci ele göre tam slayt ABMIL ITC-negatif AUROC 0,779 | Farklı soru (yama seçimi); boyut ölçümü yok. İlgili çalışma olarak atıf | Varlığı doğrulandı; rakamlar ikinci el |
| **Spatial Blindness in WSI MIL** — Li ve Su, arXiv 2605.17449 | Kompozisyon ile topoloji ayrımı; koordinat karıştırmaya duyarsız MIL | Sayım ya da boyut yok. "Spatial blindness" terimi alınmış; biz "boyut körlüğü / size blindness" diyoruz | İkinci el |

### 2.4 4 sınıflı lenf nodu ve evreleme

| Kaynak | Ne yapıyor | Bizden farkı | Durum |
|---|---|---|---|
| **Reward-Guided Distillation** — Jia ve ark., MICCAI 2026 (paper 1020) | Kendi NIMM veri setleri (231 negatif, 40 ITC, 76 mikro, 282 makro; CAMELYON17 değil); Shapley sıralamalı sahte-torba arıtma. F1 77,73, ITC F1 54,55, mikro F1 62,29 | Boyut ya da çap yok; farklı veri, rakamlar kıyaslanmaz | Doğrulandı (PDF) |
| **HiLA-MIL / MambaMIL+** — Sun, Yao, Jia, Zhu ve ark., "Weakly supervised artificial intelligence for multi-cancer detection of lymph node metastasis on whole slide images", Nature Communications, Ağustos 2026, DOI 10.1038/s41467-026-76410-w | Çok kanserli lenf nodu metastazı, 4 sınıf, NIMM; Vision Mamba, yüksek-düşük dikkat ayrıştırması | İkinci ele göre boyut, çap ya da sayım yok | **Doğrulanmadı.** Başlık, yazarlar ve DOI ikinci elden (iki ayrı yapay zekâ çıktısı tutarlı); nature.com ve PubMed sayfası buradan açılmadı. Açık erişim; tarayıcıda açılıp teyit edilecek |
| **MinEMIL** — Yao, Jia, Liu, Sun, Zhang, Bo, Wang, Zhu, "MinEMIL: Minority-aware MIL for Fine-Grained Whole Slide Image Classification", IEEE ICME 2026, DOI 10.1109/ICME66108.2026.11791859 | 4 sınıf (negatif, ITC, mikro, makro). ABMIL/TransMIL/MambaMIL ile ön eğitim → yüksek dikkatli yamalar sınıf prototipi → istem güdümlü VAE ile ITC/mikro öznitelik sentezi; dikkatin epoch'lar arası ortalaması ve varyansıyla Top-K yama süzme; öğretmen-öğrenci (EMA). NIMM (629 slayt) ve yeniden etiketlenmiş CAMELYON17 (619 negatif, 47 ITC, 126 mikro, 208 makro; 1.000 slayt), 3 katlı çapraz doğrulama. CAMELYON17'de ABMIL F1 49,51, ITC F1 41,06, mikro F1 47,85; en iyisi MinEMIL (MambaMIL) F1 58,83 | Sorunu azınlık sınıf seyrekliği olarak ele alıyor. Lezyon boyutu yalnızca girişteki AJCC tanımında geçiyor; çap, sayım, bağlı bileşen ya da softmax normalizasyonu analizi yok. Dikkati yalnızca yama seçmek ve prototip için kullanıyor. **Çakışma yok; doğrudan ilgili çalışma, mutlaka atıf.** Rakamları farklı veri ve protokol, kıyaslanmaz | **Doğrulandı (tam metin, YTÜ IEEE erişimi, 18 Aralık)** |
| **AceMIL** — Li ve ark., CVPR 2026 Findings | Sıralı (ordinal) MIL; CAMELYON17 pN QWK 0,4809 | Boyut mekanizması yok. pN rakamı P15 ile yan yana konmaz (bizim pN slayt etiketlerinden türetiliyor) | İkinci el |
| **Lee ve Paeng 2018** — arXiv 1805.12067 | Piksel denetimli pN evrelemesi; CAMELYON17 testinde QWK 0,9203 (yarışma sonrası) | Piksel etiketi kullanıyor | Doğrulandı (arXiv özeti) |
| **From Patches to Patients** — Boutaj ve ark., arXiv 2606.10778 | Hasta düzeyi toplama | Yazımda içerik tekrar kontrol edilecek | Bağlantı doğrulandı (ilk tarama) |

### 2.5 SİU ve yayın kuralları

| Kaynak | İçerik | Durum |
|---|---|---|
| **SİU 2027 yazarlar sayfası** (siu2027.medipol.edu.tr/yazarlar) | En fazla 4 sayfa; Türkçe (İngilizce yalnızca hiçbir yazarın anadili Türkçe değilse); çift kör, kimlik açan bildiri reddedilir, kendi çalışmaya üçüncü şahıs atıf; IEEE iki sütun A4, şablon değiştirilemez; yalnızca CMT, PDF; IEEE üretken yapay zekâ kuralları geçerli. Tarihler: 1 Şubat 2027 gönderim, 30 Nisan bildirim, 24 Mayıs son sürüm | Doğrulandı |
| **IEEE üretken yapay zekâ politikası** | Yapay zekâ yazar ya da kaynak olamaz; kod, betik ya da metin taslağı için kullanım Teşekkür bölümünde araç adı, bölüm ve kapsamla beyan edilir; yalnız dil düzeltmesi muaf. Bu projede kodun tamamı ve deney tasarımına katkılar yapay zekâ ile; beyan bunu doğru yansıtmalı | İkinci el (kütüphane rehberleri); IEEE sayfasından teyit edilecek |
| **Gönderim anonimliği** | GitHub bağlantısı anonimleştirilmeli | Not |
| **Yerel atıf adayı:** Gökçen, Eğriboz, Bilgin, SİU 2020, "Meme Kanseri Histopatoloji Görüntülerinin Hücre Merkezli Derin Öğrenme Yaklaşımı ile Sınıflandırılması" | Histopatoloji; MIL ya da boyut yok | Doğrulanmadı |

---

## 3. İlgili çalışmalar paragrafı (taslak, Türkçe)

Dikkat tabanlı MIL'de (ABMIL) slayt temsili, softmax ile normalize edilmiş ağırlıklarla alınan bir ortalamadır. Ortalama
alan toplayıcıların küme büyüklüğünü taşıyamadığı [GIN] ve softmax ile normalize edilen dikkatin sayım bilgisini sildiği
[Zhang 2018; Transformer sayımı] bilinmektedir; görsel soru yanıtlamada sayım, dikkat haritasının kendisinden
çıkarılarak geri kazanılmıştır [Zhang 2018]. Patolojide dikkatin birkaç yamada
yoğunlaştığı gösterilmiş ve aşırı öğrenme açısından ele alınmıştır [ACMIL]; softmax öncesi skorların torbalar arasında
karşılaştırılabilirliği örnek düzeyinde atıf için kullanılmıştır [AttriMIL]. Küçük tümörlerin MIL'de kaybolması ikili
tespit için [CASiiMIL], uzamsal tümör oranı ise yama ya da yüzde düzeyinde [SMMILe, D'Amato] çalışılmıştır. Negatif, ITC,
mikro ve makro ayrımı yapan güncel çalışmalar [Reward-Guided Distillation, HiLA-MIL, MinEMIL] ve sıralı evreleme [AceMIL]
sorunu azınlık sınıf seyrekliği olarak ele alır ve mimari, öznitelik sentezi ya da eğitim stratejisine odaklanır
[MinEMIL]; hiçbiri sınıf tanımının dayandığı fiziksel lezyon boyutunu modellemez. Bu
çalışma, softmax normalizasyonunun boyut bilgisini evreleme açısından nasıl sıkıştırdığını ölçer ve boyutu piksel etiketi
olmadan, ham dikkat skorlarından milimetre cinsinden geri alır.

---

## 4. Açık doğrulamalar

- HiLA-MIL (Nature Communications): açık erişim, tarayıcıda açılıp başlık, yazar, DOI ve yöntem teyit edilecek.
- Bándi 2019: piksel aralığı tablosu ve pN tanımları PDF'ten. Özetten doğrulanan: yarışmada 23 takım, 37 algoritma;
  kappa 0,89 ile −0,13 arasında. İkinci elde geçen "en iyi topluluk 0,93" doğrulanmadı, kullanılmayacak.
- Camelyon+ Tablo 9: CLAM-MB 66,6 değerinin Macro-F1 mi, ağırlıklı F1 mi olduğu PDF'ten teyit edilecek.
- ACMIL: Top-10 rakamları ve küçük tümör kısıtı PDF'ten.
- IEEE yapay zekâ politikası: IEEE'nin kendi sayfasından.
- GIN: ilgili teorem/önerme numarası.
- Zhang ve ark. 2018: sayım bileşeninin dikkat haritasından nasıl çalıştığı (bizim eşik + bağlı bileşen yaklaşımımızla farkı).
