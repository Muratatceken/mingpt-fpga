# OPSSAT-AD ile gözlem modeli karşılaştırması (V3 §4.9)

Üretici: `sw/decision/opssat_compare.py`. Veri: OPSSAT-AD (Ruszczak vd., zenodo 15108715, CC-BY-4.0), 2123 parça, 9 kanal (3 manyetometre, 6 fotodiyot), örnekleme 1, 5 s; 434 parça anomali. Bizim veri: ayrı bir tohum ad alanında (`opssat_cmp`) düzey başına 800 serbest bölüm × 80 adım, kural politikasıyla. Benchmark bölümleri (test dahil) okunmadı.

İki veri kümesine aynı tahminciler uygulandı. Gürültü: ardışık örneklerin farkının MAD'ı (σ = 1,4826·MAD/√2), kanalın çalışma aralığına (nominal değerlerin P1–P99 genişliği) bölünür; buna gürültü/aralık oranı (NRR) diyoruz. Veri boşluğu: beklenen örnek sayısına göre eksik oran ve her boşluğun örnek cinsinden uzunluğu. Anomali süresi: OPSSAT-AD'de anomali parçasının süresi; bizde arıza izinin bölümde görünür kaldığı süre (BAT/SEN bölüm sonunda kesilir).

## Gürültü/aralık oranı (NRR, medyan; parantezde P5–P95; iki tarafta da yalnız nominal veri)

| Kanal | Tür | parça | NRR medyan | P5–P95 |
|---|---|---|---|---|
| CADC0872 | magnetometer | 291 | 0,0117 | 0,0050–0,0586 |
| CADC0873 | magnetometer | 383 | 0,0203 | 0,0046–0,0825 |
| CADC0874 | magnetometer | 125 | 0,0127 | 0,0038–0,0488 |
| CADC0884 | photodiode | 127 | 0,0210 | 0,0043–0,0331 |
| CADC0886 | photodiode | 8 | 0,0296 | 0,0162–0,0419 |
| CADC0888 | photodiode | 152 | 0,0088 | 0,0000–0,0412 |
| CADC0890 | photodiode | 3 | 0,0141 | 0,0129–0,0215 |
| CADC0892 | photodiode | 177 | 0,0039 | 0,0000–0,0219 |
| CADC0894 | photodiode | 123 | 0,0042 | 0,0000–0,0380 |
| **OPSSAT-AD hepsi** | | 1389 | 0,0113 | 0,0000–0,0557 (min 0,0000, maks 0,1089) |
| bizim V, low (σ = 5) | simülatör | 198 | 0,0075 | 0,0060–0,0090 |
| bizim I, low (σ = 5) | simülatör | 198 | 0,0040 | 0,0032–0,0048 |
| bizim T, low (σ = 1) | simülatör | 198 | 0,0036 | 0,0036–0,0036 |
| bizim V, high (σ = 20) | simülatör | 188 | 0,0299 | 0,0239–0,0389 |
| bizim I, high (σ = 20) | simülatör | 188 | 0,0160 | 0,0127–0,0206 |
| bizim T, high (σ = 3) | simülatör | 188 | 0,0107 | 0,0071–0,0142 |

## Veri boşlukları

OPSSAT-AD: toplam eksik oran %0,16; 34/2123 parçada en az bir boşluk; 34 boşluk, uzunluk medyanı 12, P95 24, en uzun 25 örnek; tek örneklik boşluk 0.

Bizim low: ayarlanan kayıp olasılığı %0,0 (kanal başına bağımsız); ölçülen ortalama %0,00, boşluk yok.
Bizim high: ayarlanan kayıp olasılığı %1,0 (kanal başına bağımsız); ölçülen ortalama %1,02, 649 boşluk, en uzun 2 örnek.

## Anomali süreleri (s)

OPSSAT-AD anomali parçaları: medyan 270 s, P5–P95 132–674 s, min 50, maks 1120 s.

Bizim low: OC medyan 1 s (1–74); BAT medyan 48 s (21–75); SEN medyan 51 s (21–75).
Bizim high: OC medyan 1 s (1–75); BAT medyan 49 s (21–75); SEN medyan 50 s (21–75).

## Karar (V3 §4.9: derlem yalnız düzeylerimiz verinin aralığı dışındaysa değişir)

- Gürültü V/low: NRR 0,0075; OPSSAT-AD aralığında: evet; P5–P95 içinde: evet; kanal medyanları arasında: evet.
- Gürültü I/low: NRR 0,0040; OPSSAT-AD aralığında: evet; P5–P95 içinde: evet; kanal medyanları arasında: evet.
- Gürültü T/low: NRR 0,0036; OPSSAT-AD aralığında: evet; P5–P95 içinde: evet; kanal medyanları arasında: hayır.
- Gürültü V/high: NRR 0,0299; OPSSAT-AD aralığında: evet; P5–P95 içinde: evet; kanal medyanları arasında: hayır.
- Gürültü I/high: NRR 0,0160; OPSSAT-AD aralığında: evet; P5–P95 içinde: evet; kanal medyanları arasında: evet.
- Gürültü T/high: NRR 0,0107; OPSSAT-AD aralığında: evet; P5–P95 içinde: evet; kanal medyanları arasında: evet.
- Veri kaybı low (%0,0): OPSSAT-AD parça aralığında: evet.
- Veri kaybı high (%1,0): OPSSAT-AD parça aralığında: evet.
- Anomali süreleri bir gözlem düzeyi değil, kurala girmez. OPSSAT-AD anomali parçalarında bizim bütün bölümümüzden (80 s) uzun sürenlerin payı %99. Bizde BAT ve SEN arızaları bölüm sonuna kadar sürüyor (süre bölüm sonunda kesiliyor), yani karar penceresi boyunca kalıcı arıza varsayımı veriyle uyumlu. OC kilitlenme aralıkları kısa, çünkü doğru eylem (yükü kapatmak) onu bitiriyor; bu politikanın sonucu, sensör akışının özelliği değil. OPSSAT-AD'de parça, anomali içeren pencerenin tamamıdır; süre anomalinin kendisi için üst sınırdır.

**Derlem değişikliği gerekli mi:** hayır.

## Sınırlılıklar

- OPSSAT-AD'nin kanalları güç alt sistemi değil (manyetometre ve fotodiyot). Karşılaştırma gerilim/akım fiziğini değil, telemetrinin genel özelliklerini (gürültü düzeyi, boşluk ve anomali süresi) sınar.
- Fark tabanlı tahminci yavaş değişimi de gürültü sayar; 5 s örneklemeli kanallarda NRR üst sınırdır.
- OPSSAT-AD'deki boşluklar seyrek ama uzun (çok örneklik); bizim kayıp modeli tek örneklik ve bağımsız. Bu yapı farkı düzeylerin aralık içinde olmasından bağımsız bir sınırlılık olarak raporlanır.
