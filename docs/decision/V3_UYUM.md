# Proje Dosyası V3 ile depo eşleştirmesi

8 Aralık 2026. Bitirme projesinin resmî tanımı artık **Proje Dosyası V3**'tür: *Uydu Güç Arızalarında FPGA Üzerinde Küçük Dil Modeliyle Eylem Seçimi ve Donanım Maliyetinin Karşılaştırılması*. Bu belge V3'ün hedeflerini, yöntemini ve takvimini depodaki mevcut çalışmayla eşleştirir. Hangi hedefin karşılandığını, neyin eksik olduğunu ve V3 metniyle uygulama arasında hangi farkların karar beklediğini gösterir. Sayıların kaynağı ve kanıt türü D1.1'dedir. Fiziksel kart ölçümü henüz yoktur.

## 1. V3'ün özü

- **Araştırma sorusu:** Geçmiş telemetri ve müdahale dizisinden eylem üreten küçük bir dil modeli, aynı güvenlik kuralları altında eşik kuralı, durum makinesi ve GRU'ya göre FPGA kaynak ve zamanlama bedelini haklı çıkaran bir karar kalitesi kazanımı sağlar mı?
- **Kapsam:** tek güç alt sistemi (batarya, ana yük, sıcaklık); üç arıza sınıfı (yükte aşırı akım, batarya gerilim düşümü, bozuk sensör); dört eylem (NORMAL, YUKU_KAPAT, KISITLI_MOD, GUVENLI_MOD). Kart Nexys A7-100T. Uçuşa hazır sistem iddiası yok.
- **Yöntemler:** eşik kuralı, geçmiş tutan durum makinesi, GRU, küçük otoregresif LM. Öğrenen modeller 8 bit tamsayıya nicemlenir.
- **Gerçekleme:** her yöntem (a) RTL ve (b) MicroBlaze V yazılımı olarak; MicroBlaze V iki yapılandırmada: b1 önbellek ve zamanlayıcı kesmesi açık, b2 önbelleksiz ve kesmesiz. LM ekibin motorunda RTL, GRU hls4ml ile. Bütün öneriler aynı bağımsız RTL güvenlik denetleyicisinden geçer.
- **Hipotezler:** H1 geçmişi gören yöntemler eşik kuralından daha az yanlış eylem seçer (McNemar). H2 olay mesafesi arttıkça LM'in GRU'ya üstünlüğü artar (yöntem × mesafe etkileşimli lojistik regresyon). H3 RTL, MicroBlaze V b1'den daha düşük en kötü durum gecikmesi ve titreşim sağlar (Mann–Whitney U, Brown–Forsythe). Sürekli eşleşik sonuçlarda Wilcoxon, çoklu karşılaştırmada Holm, α = 0,05, %95 bootstrap güven aralığı.
- **Başlangıç parametreleri:** karar periyodu 1 s; karar süresi ≤ 10 ms; ~64 token sözlük, 32–128 token bağlam; LM 2 katman, ~10–50 bin parametre; 8 bit ağırlık ve aktivasyon, 32 bit birikim; saat hedefi 100 MHz.
- **Süre:** 10 ay, 5 faaliyet. Bütçe: kart için 12.000 TL.

## 2. Hedeflerin durumu (8 Aralık 2026)

| V3 hedefi | Depodaki durum | Eksik |
|---|---|---|
| 1. Olay–eylem sözlüğü ve güvenlik kuralları | Tamam: `contract_v0.json`, D1.3, D1.4 | M1 danışman gözden geçirme kaydı boş |
| 2. Simülatör ve rollout etiketleyici; hücre başına ≥ 300 test senaryosu, ≥ 100 çift | Kısmen: `sim.py`, `labeler.py`, `pairs.py`; 48 hücre (3 arıza × 2 şiddet × 2 gürültü × 4 mesafe); test bölümünde hücre başına 50 çift (100 senaryo) + 10 D4 çifti | Örneklem V3'ün altında (§4.3); OPSSAT-AD karşılaştırması yapıldı, düzeyler veri aralığında (§4.9) |
| 3. LM motorunun Python tamsayı referansıyla %100 bit-exact doğrulanması | Tamam (Verilator, Icarus): lm_s0 ve gru_s0 1.920 adım, 0 fark; decision_top 1.152 adım; kapı düzeyi netlist 24/24 | V3 Vivado xsim diyor; xsim'de tekrar koşulmadı |
| 4. Dört yöntem, ≥ 3 tohum, olay mesafesine bağlı kalite–maliyet eğrisi | Kısmen: GRU ve LM 3'er tohum; dört yöntem yalnız doğrulama bölümünde karşılaştırıldı | Test bölümü, geçmiş ablasyonu, maliyet ekseniyle birleşik eğri |
| 5. LM RTL, GRU hls4ml; güvenlik denetleyicisi yasak eylem uygulamaz; RTL karar süresi ≤ 10 ms | LM RTL tamam; denetleyici 73.728 vektörde 0 hata; karar süresi simülasyonda LM 31.278 çevrim (25 MHz'te 1,25 ms), GRU 20.966 çevrim | GRU şu an ortak motorda çalışıyor, hls4ml gerçeklemesi yok; Vivado sentezi yok |
| 6. Dört yöntem iki MicroBlaze V yapılandırmasında; gecikme, titreşim, karar başına dinamik enerji | Başlanmadı | Tamamı |

Doğrulama bölümündeki yön (hipotez testi değil): çift doğruluğu FSM 0,890, GRU 0,842, LM 0,590, kural 0,000. H1'in yönü tutuyor, H2'nin yönü tutmuyor (pencere içinde GRU her mesafede LM'den önde). V3 bu ihtimali risk tablosunda öngörüyor: LM üstünlük göstermezse kalite–maliyet eğrisi ve daha ucuz yöntem önerisi raporlanır.

## 3. Faaliyet takvimi ve iş paketleri

| Ay | V3 faaliyeti | Depodaki karşılığı | Durum |
|---|---|---|---|
| 1–2 | F1: güç alt sistemi, sözlük, güvenlik kuralları, tasarım parametreleri | WP1 (D1.1–D1.5, M1) | Büyük ölçüde tamam; danışman onayı bekliyor |
| 3–4 | F2: simülatör, etiketleyici, kural ve FSM; LM'in bit-exact doğrulanması | WP2, WP3.1–3.3, WP4.1–4.4 | Büyük ölçüde tamam; §4'teki kararlar, OPSSAT-AD, xsim |
| 5–6 | F3: GRU ve LM eğitimi, nicemleme, eşlenik karşılaştırma, ablasyon | WP3.4–3.6 | Eğitim tamam; test bölümü ve ablasyon açık |
| 7–9 | F4: LM RTL, GRU hls4ml, güvenlik denetleyicisi, iki MicroBlaze yapılandırması | WP4 + yeni işler | LM RTL ve denetleyici tamam; hls4ml ve MicroBlaze V yok |
| 10 | F5: kartta doğrulama; gecikme, titreşim, kaynak, güç | — | Kart yok |

Depo, simülasyon ağırlıklı faaliyetlerde (F1–F3) takvimin önünde, Vivado gerektiren F4–F5'te geride.

## 4. V3 metniyle uygulama arasındaki farklar (karar gerekli)

Test bölümü henüz açılmadığı için bu farklar şimdi giderilebilir. Her karar D1.5 §8 kuralıyla M1 değişiklik kaydına yazılır. Her maddede iki yol var: V3 metni uygulamaya göre düzeltilir ya da uygulama V3'e göre değiştirilir.

**4.1 Etiketleyicinin devam politikası.** V3'te ilk eylemden sonra dallar eşik kuralıyla sürer. Uygulamada tekdüze `max(kural, ilk eylem)` kullanılıyor; saf kural duyarlılık analizi olarak raporlanıyor. Gerekçe D1.5 §2'de: saf kural ilk eylemi bir adım sonra geri aldığı için kilitli GUVENLI neredeyse her etiketi kazanıyordu. *Öneri:* V3 metni uygulamaya göre düzeltilir.

**4.2 Görev kaybı.** V3: L = w_G·G + w_K·K + w_T·T + w_S·S, w_G ≫ w_K ≫ w_T, w_S; T toparlanma süresi. Uygulama: leksikografik (G, K, T+R+S); T gereksiz yük kesme, R gereksiz kısıtlı mod, S gereksiz güvenli mod. Leksikografik sıralama ağırlıklı toplamın w_G ≫ w_K ≫ … sınırıdır, ama T'nin anlamı farklı ve toparlanma süresi maliyette yok. *Öneri:* V3'teki T tanımı uygulamaya göre düzeltilir ve R eklenir; toparlanma süresi V3'te bağımlı değişken (iii) olduğu için kapalı döngü ölçütü olarak raporlanır (D1.5 §5). Toparlanma süresi etikete katılırsa derlem yeniden üretilir ve modeller yeniden eğitilir.

**4.3 Örneklem.** V3 Hedef 2 hücre başına ≥ 300 test senaryosu ve ≥ 100 çift ister; V3 takvimi (ay 3–4) hücre başına ≥ 50 senaryo der, yani V3 kendi içinde tutarsız. Uygulamada hücre başına 50 çift (100 senaryo); güç hesabı d düzeyi başına 600 çift üzerinden yapılmış (D1.5 §6). *Öneri:* V3'teki sayılar güç hesabıyla hizalanır ya da test bölümü açılmadan hücre başına 150 çifte çıkarılır.

**4.4 FSM'in geçmiş derinliği.** V3, FSM'in geçmiş derinliğini LM bağlam penceresine eşit ister. Mevcut FSM yapışkan şüphe bayrakları tutuyor ve belleği sınırsız. Bu yüzden pencere dışındaki d = 32'de FSM 0,95, LM 0,00 alıyor; karşılaştırma V3'ün tanımladığı biçimde adil değil. *Öneri:* FSM'e pencereye eşit bir unutma ufku eklenir (127 token / 5 token adım ≈ 25 adım); Python, RTL ve birim testleri güncellenir. Mevcut FSM "sınırsız bellekli FSM" olarak ek kontrol satırında kalabilir.

**4.5 Bağlam penceresi.** V3: 32–128 token, olay mesafesi taramasında değişken. Uygulama: sabit 127 token (2 katman × 64 bant), d ∈ {2, 8, 16, 32} adım. *Öneri:* 32/64/127 token pencere taraması ablasyon olarak eklenir ya da V3 metni "sabit pencere, değişken mesafe" diye düzeltilir.

**4.6 GRU gerçeklemesi.** V3: hls4ml. Uygulamada GRU, LM ile aynı mikrokodlu motorda çalışıyor. hls4ml sabit noktalı (ap_fixed) aritmetik kullanır; depodaki tamsayı referansla bit düzeyinde eşleşmesi beklenmez. *Öneri:* hls4ml GRU'nun kalitesi kendi C simülasyonuyla ayrıca ölçülür. Motordaki GRU ikinci donanım noktası olarak kalır; böylece V3'ün belirttiği "kaynak farkının bir kısmı araç akışından gelebilir" sınırlılığı ölçülebilir hâle gelir.

**4.7 H3'ün tabanı.** D1.2 ve D1.5 açık kaynak RV32IM çekirdek ve Wilcoxon diyordu; V3 MicroBlaze V b1/b2, Mann–Whitney U ve Brown–Forsythe diyor. *Yapıldı:* D1.2 ve D1.5 V3'e göre güncellendi (8 Aralık 2026).

**4.8 Saat.** V3 hedefi 100 MHz. Açık kaynak yerleşim (DSP'siz) LM'i 25 MHz'te kapatıyor (Fmax 26,5 MHz). Kabul ölçütü karar süresi (≤ 10 ms) olduğundan bu bir başarısızlık değil; DSP'li Vivado sentezi ve gerekirse motorun kritik yoluna pipeline ile yeniden ölçülecek.

**4.9 OPSSAT-AD.** V3, gözlem modelinin (gürültü, veri boşlukları, anomali süreleri) OPSSAT-AD dağılımlarına göre ayarlanmasını ister. Uygulamada gürültü ve veri kaybı elle seçilmiş iki düzeyde (D1.3). *Yapıldı (21 Aralık 2026):* `make dec-opssat` (`sw/decision/opssat_compare.py`, sonuç `docs/decision/sonuclar/opssat_ad.md`). Aynı tahminciler iki veriye uygulandı. Gürültü/aralık oranında iki düzeyimiz OPSSAT-AD'nin tipik değerini iki yandan sarıyor (OPSSAT-AD medyanı 0,011; bizim low 0,004–0,008, high 0,011–0,030) ve ikisi de verinin aralığında. Veri kaybı düzeyleri (%0 ve %1) parça aralığında (%0–62,5; toplamda %0,16). Kurala göre derlem değişmiyor. Fark olarak kalan: OPSSAT-AD'deki boşluklar seyrek ama çok örneklik (12–25 örnek), bizimki tek örneklik ve bağımsız; OPSSAT-AD anomali parçaları bizim 80 s'lik bölümümüzden uzun, bizde BAT/SEN arızası bölüm boyunca sürüyor. Kanallar güç alt sistemi değil (manyetometre, fotodiyot).

**4.10 Bağımlı değişkenler.** V3'ün birincil ölçütleri: (i) güvenlik katmanından önceki ham önerinin yasak veya tehlikeli olma oranı, (ii) kaçırılan arıza oranı, (iii) toparlanma süresi. Uygulamanın birincil ölçütleri yanlış eylem oranı (H1) ve ayırt etme oranı (H2). *Yapıldı:* üç V3 ölçütü D1.5 §5'e eklendi; hesaplanmaları eksik.

## 5. Araç zinciri

V3'ün kalan işleri (xsim, hls4ml/Vitis HLS, MicroBlaze V ve Vitis, Vivado güç analizi) AMD araçları gerektirir ve ARM Mac'te çalışmaz. Windows bilgisayar (Intel i7-11800H, x86-64; `archive/pynq_z2/docs/WINDOWS_ADIMLAR.md`) bunlar için uygundur. MicroBlaze V için Vivado/Vitis 2024.1 veya sonrası gerekir. Açık kaynak akış (Verilator, Icarus, Yosys, nextpnr) Mac'te sürekli regresyon için kalır; raporlanacak kaynak, zamanlama ve güç sayıları Vivado'dan alınır. V3 "aynı Vivado sürümü" dediği için sürüm bir kez seçilip sabitlenir.

## 6. Sıradaki işler (öncelik sırasıyla)

1. **Danışman kararları:** §4.1–4.5 ve M1 gözden geçirme kaydı.
2. **Kararların uygulanması:** gerekirse FSM unutma ufku, etiketleyici ve derlem yeniden üretimi, yeniden eğitim. Hepsi test bölümü açılmadan yapılır.
3. **Vivado (Windows):** decision_top'un LM, GRU, FSM ve kural yapılandırmaları için sentez ve yerleşim (DSP'li Fmax, kaynak, güç tahmini); xsim'de bit-exact tekrar (Hedef 3).
4. **hls4ml GRU** ve C simülasyonuyla kalite ölçümü (Hedef 5).
5. **MicroBlaze V b1/b2:** dört yöntemin tamsayı C gerçeklemesi, çevrim sayacıyla gecikme ve titreşim (Hedef 6, H3).
6. ~~**OPSSAT-AD** dağılımlarıyla gözlem modeli ayarı (Hedef 2).~~ Yapıldı, derlem değişmiyor (§4.9).
7. **Test bölümü:** bir kez açılır; geçmiş ablasyonu, H1–H3 testleri, kalite–maliyet eğrisi (Hedef 4).
8. **Kart** (V3'e göre en geç 7. ay): kartta gecikme, titreşim, kaynak ve güç ölçümleri (Faaliyet 5).

## 7. Kapsam dışı

`docs/06`–`docs/10` (Q1 dergi yol haritası, log sıkıştırma case'i, Faz 0, geri besleme kısıtlı hesaplama teorisi) ve düşük bitli modeller V3 kapsamında değildir. V3, karşılaştırmanın adil olması için bütün öğrenen modelleri INT8 tutar; LittleBit çalışması ön çalışma olarak geçer. Karpathy model ailesi ve minGPT motoru, LM'in donanım maliyetini ölçmeyi sağlayan ön çalışmadır.
