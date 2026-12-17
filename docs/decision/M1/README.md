# M1 — Şartname gözden geçirme paketi (WP1.6)

Tarih: 21 Kasım 2026 · Sözleşme sha256 `0b1ea82508605a72f9dfbb8c3f0e1ad9c8e463e5fa36c26b79e788067af99b6c`

Bu paket danışman gözden geçirmesi içindir. Gözden geçirme sonucu (kabul / açık maddeler) bu dosyanın sonundaki kayda işlenir; yalnız toplantı yapılması tamamlanma sayılmaz (WP1.6 tamamlanma ölçütü).

## İçerik

- `../D1.1_kanit_kaydi.md`: yeniden kullanılan her sayının kaynağı ve ölçüm sınırı
- `../D1.2_arastirma_sorusu_matrisi.md`: hipotezler, karşılaştırma tabanları, ölçütler, çürütme koşulları
- `../D1.3_alt_sistem_ve_ariza_tanimi.md`: kanallar, dinamikler, parametreler, arıza sınıfları (üretilmiş)
- `../D1.4_eylem_ve_guard_tablolari.md`: eylemler, modlar, guard öncelikleri, geçiş tablosu (üretilmiş)
- `../D1.5_degerlendirme_protokolu.md`: ön kayıt — d tanımı, etiketleyici, bölümler, istatistik, karar süresi
- `../V3_UYUM.md`: Proje Dosyası V3 hedefleri ile depo durumu, açık farklar
- `fig_directed.png`: arıza sınıflarının yönlendirilmiş testleri
- `fig_pairs.png`, `labeler_costs.md`: eşlenik çift örnekleri ve dal maliyetleri
- `../../../sw/decision/manifests/*.json`: bölüm manifestleri (sha256, kabul oranları)

## Derlem özeti

| Bölüm | Çift | Senaryo / bölüm | Not |
|---|---|---|---|
| val | 480 | 960 | hücre başına 10 çift (D2) |
| test | 2880 | 5760 | 48 hücre × (30 D2 + 20 D3) + 480 D4; Proje I'de açılmaz |
| train | — | 20630 | 1513070 etiket |

## Açık maddeler (danışman kararı gereken)

1. **Bağlam:** etkin pencere 127 token (2 katman × 64 bant). 2209 metnindeki “C = 128” ile tutarlı; 1 katman × 128 B planı ablasyon olarak tutuluyor.
2. **Etiketleyici devam politikası:** saf eşik kuralı ilk eylemi bir adım sonra geri aldığından kilitli GUVENLI neredeyse her etiketi kazanıyordu; tekdüze kural `max(kural, ilk eylem)` seçildi, saf kural duyarlılık olarak raporlanacak (D1.5).
3. **Kısıtlı mod maliyeti:** gereksiz KISITLI/GUVENLI moda R maliyeti eklendi; yoksa YUKU_KAPAT ile KISITLI eşit kalıp eşitlik kuralı hep KISITLI seçiyordu.
4. **Düşük kabul oranlı hücreler** (test, < %70): {'SEN/low/high/d32/D2': 0.683, 'SEN/low/high/d32/D3': 0.321, 'SEN/high/high/d32/D2': 0.634, 'SEN/high/high/d32/D3': 0.375, 'OC/low/low/d2/D3': 0.679}. Yüksek gürültü + d = 32 SEN hücrelerinde yüklü gerilim SoC ile kayarken takılı okuma sabit kalıyor; parametre seçim yanlılığı manifestte kayıtlı. Şablon revizyonu ya da kabul eşiği kararı gerekli.
5. **Kart üzerinde kapalı döngü:** pilot ROM'dan açık döngü yeniden oynatmadır; kart üzerinde tesis modeli (RTL'de basit güç modeli) Proje II kararıdır.
6. **RTL halka tamponu:** kayan pencere Python'da; RTL'de bant başlangıcı (j0) var, T = 256 ile 48 adımlık senaryolar sığıyor; uzun akış için halka tampon Proje II.
7. **Proje Dosyası V3 ile farklar:** etiketleyici kaybı ve devamı, örneklem, FSM geçmiş derinliği, bağlam taraması (`../V3_UYUM.md` §4).

## Değişiklik kaydı

Kaynak: `sw/decision/spec/changelog.json`. Test bölümü açıldıktan sonra protokol değişmez.

| Tarih | Sürüm | Değişiklik | Veri/model etkisi |
|---|---|---|---|
| 21.11.2026 | v0.1 | ilk sözleşme | derlem v1 |
| 08.12.2026 | v0.1 (belge) | Proje Dosyası V3'e uyum: D1.2 (H3), D1.5 (gerçekleme, ölçütler, istatistik, saat); açık farklar V3_UYUM.md | yok |
| 09.12.2026 | v0.2 | M3 seçim kuralı, ablasyon sonuçları görülmeden yazıldı. (1) Mimari ön kayıtta sabittir: LM 2 katman × 64 bant (etkin bağlam 127 token), GRU e = 48, H = 82. lm1, lmw32 ve gru_h56 yalnız ablasyon olarak raporlanır, aday değildir. (2) Aynı mimaride iki iyileştirme adaydır: OC ağırlıklı eğitim derlemiyle yeniden eğitim (v2) ve GRU'da 16 bit gizli durumla dışa aktarma. (3) v2, v1'in yerine ancak üç koşul birlikte sağlanırsa geçer: doğrulama çift doğruluğunun 3 tohum ortalaması en az 2 yüzde puan yüksek; hiçbir şablon × d hücresinde ortalama 2 yüzde puandan fazla düşüş yok (LM için d = 32 negatif kontrol hücreleri hariç); üç tohumda da float–INT8 karar uyuşması ≥ 0,99. (4) GRU 16 bit durumla dondurulur, ancak üç tohumda da uyuşma ≥ 0,99 ve INT8 doğruluğu float'tan en çok 0,5 yüzde puan düşükse; aksi halde v1 dışa aktarması kullanılır. (5) Her ailede üç tohumun hepsi dondurulur, çalıştırmanın son adımındaki kontrol noktası kullanılır (v1 ile aynı); seçimde test verisi kullanılmaz. | model seçimi; derlem değişmez |
| 17.12.2026 | v0.3 | v2 eğitim derlemi tanımlandı, v2 sonuçları görülmeden. Tanı: etiketler ufka (30/120) ve toleransa (0/3) karşı doğrulama kümesinde birebir aynı (label_sensitivity.json); OC/A hatası etiketten gelmiyor. Eğitim derleminde tek bir OC olayının YUKU_KAPAT ile karşılandığı bağlamda NORMAL etiketi payı 0,58; OC şablon bölümleri her aralıklı üyenin ilk olayını da içerdiği için bu bağlamı 50/50 öğretiyor (oc_diagnosis.json). v2 derlemi = v1 derlemi + sözleşme dağılımından (geçici %70, aralıklı %30) 8.000 serbest koşu OC bölümü, yeni tohum ad alanı train_v2_oc; davranış karışımı, eğitim tarifi (lr 1e-3, batch 64, 6.000 adım) ve mimari v1 ile aynı; LM ve GRU 3'er tohum. Kabul, v0.2'deki üç koşulla. | eğitim derlemi v2 (aday); doğrulama ve test bölümleri değişmez |
| 17.12.2026 | v0.4 | Kapalı döngü ölçütlerinin işlemsel tanımı (D5.1 v1, docs/decision/D5.1_metrikler.md): 1.200 eşleşmemiş bölüm (5 arıza sınıfı × 2 gürültü, 80 adım, değerlendirme parametreleri), tohumlar küme adından (val_cl kuru çalıştırma, test_cl yalnız final_eval). Kaçırılan arıza = K_miss > 0 (K'den aşırı akım olayının kaçınılmaz ilk adımı çıkarılır); toparlanma süresi = hoşgörüsüz gereksinimin başlangıcından ilk karşılandığı adıma, bölüm sonunda sansürlü; ham öneri ihlali = gerekçe kodu ≠ OK olan bölüm. | ölçüt tanımı; derlem ve modeller değişmez |
| 17.12.2026 | v0.5 | Derlem üretecinin tekrarlanabilirliği (WP2.6 benchmark dondurma). İlk yeniden üretim denemesinde val ve test birebir aynı çıktı, eğitim derlemleri farklı çıktı. Neden: v1 eğitim derlemi (21.11.2026 19:43) FSM, 5261fcb'de (21.11.2026 20:14; düşük şiddetli OC için akım sıçraması, 2 adımlı gerilim yanıtı) güncellenmeden önce toplandı, davranış karışımı FSM'i keşif politikası olarak kullanıyor. Düzeltme: FSMPolicy(v0=True) eski FSM'i yeniden üretir (5dd5d91'deki FSM ile 1,6 milyon kararda birebir); dataset.Mix v1 derlemi için v0'ı, v2 OC eki (17.12.2026, güncel FSM ile toplandı) için güncel FSM'i kullanır. Değerlendirilen FSM (kural, FSM, öğrenen modellerle karşılaştırılan) güncel FSM'dir. | derlemler, modeller ve sonuçlar değişmez; yeniden üretim artık birebir (manifests/benchmark_v1.json) |

## Gözden geçirme kaydı

Kaynak: `sw/decision/spec/m1_review.json` (danışmanın yazılı kararından işlenir). Kayıtta “kabul” olmadan `final_eval.py` test bölümünü açmaz.

| Tarih | Gözden geçiren | Karar | Açık maddeler |
|---|---|---|---|
|  |  |  |  |