# D4.1–D4.5 Model dışa aktarma, sayısal sözleşme, RTL arayüzü ve guard

21 Kasım 2026 (eğitilmiş modellerle 22 Kasım 2026'da güncellendi). Kod: `sw/decision/{export_dec,hw_ref,gen_rtl_pkg,gen_rtl_vectors}.py`, `sw/zoo/{ir,quant,export_hw}.py`, `rtl/zoo/zoo_core.sv`, `rtl/decision/*.sv`.

## D4.1 Dışa aktarma sözleşmesi

| Öğe | Anlam | Kaynak |
|---|---|---|
| Sözlük | 64 token: 0–3 eylem, 4–6 mod, 7 BOS, 8–25 V binleri, 26 V_INV, 27–40 I binleri, 41 I_INV, 42–53 T binleri, 54 T_INV, 63 PAD | `contract_v0.json` `vocab` |
| Akış | BOS, sonra adım başına V I T MODE ACT; MODE = karardan önceki mod, ACT = uygulanan eylem | `tokenizer.py`, `decision_top.sv` |
| Karar okuma | MODE tokenından sonra logit 0..3; maskeli argmax, eşitlikte büyük indeks (daha ağır eylem) | `train_policy.decide`, `dec_action_select` |
| Motor bağlamı | T = 256 (periyodik RoPE tablosunun satır sayısı); 48 adımlık senaryo 241 token | `models_dec.periodic_rope`, `compile_decision` |
| ATTN komutu | `e32` alanı = bant genişliği `win` (64); 0 ise tam nedensel aralık | `export_hw.py`, `zoo_core.sv` (`att_j0`) |
| RoPE | serpiştirilmiş çiftler, θ_k = 2π·m_k/256, m = (32, 8, 2, 1); tablo indeksi t mod 256 | `models_dec.py`, `ir.FloatRunner`, `quant.IntRunner` |
| Ağırlık / program dosyaları | `mem/decision/<model>/{prog,weights,params,tables,luts,exp}.mem`, `zoo_pkg.sv`, `dims.json` | `export_hw.export` |
| Altın vektörler | `tv.txt`: doğrulama senaryolarının karar adımına kadar öğretmen zorlamalı 64 logit | `export_dec.py` |
| Sürüm | sözleşme sha256, kalibrasyon indekslerinin sha256'sı, eğitim derleminin sha256'sı | `export.json`, eğitim `*.json` |

Desteklenmeyen işlem sessizce atlanmaz: `compile_model` bilinmeyen modelde hata verir, `export_hw` her işlemi bir komut sözcüğüne çevirir.

## D4.2 Sayısal sözleşme ve kalibrasyon

| Tensör | Biçim | Not |
|---|---|---|
| Ağırlıklar | INT8, çıktı başına ölçek (m0·2^−sh, m0 ∈ [2^15, 2^16)) | `quant.qmul` |
| Aktivasyonlar | INT8, tampon başına statik ölçek | %99,99 yüzdelik, ikinci geçişte histogramla (`quant.CALIB`) |
| Kalıntı (R) | INT16, 2'nin kuvveti ölçek | |
| NORM çıkışı | INT8, kanıtlanmış sınırdan ya da kalibrasyondan (hangisi daha ince değilse) | |
| tanh / sigmoid / GRU durumu | INT8 Q0.7 | GRU güncellemesi tamsayı |
| Logitler | INT16, kalibre ölçek | |
| Birikim | INT32 (aşım `assert` ile denetlenir) | |
| RoPE cos/sin | Q1.14; giriş çift normuna göre kalibre | |
| Softmax | maksimum çıkarma, 256 girişli 2^(−k/256) tablosu, tamsayı bölme | `attn_int` |

Kalibrasyon yalnız **eğitim** bölümünden yapılır: 300 bölüm, rastgele tohum 12345, motor bağlamına (256 token) kırpılmış. İndekslerin sha256'sı `export.json` içindedir; doğrulama ve test verisi ölçekleri belirlemez. Float→INT8 karar uyuşması doğrulama kümesinde ölçülür ve `export.json` içindeki `agreement_val` alanında, float ve INT8 doğruluğuyla birlikte raporlanır (eğitilmiş modellerin değerleri `docs/decision/sonuclar/val_results.md`).

Nicemleme hatasının akış boyunca nasıl değiştiği `sw/decision/int8_drift.py` ile ölçülür (`docs/decision/sonuclar/int8_drift.json`). Bantlı LM'de logit hatasının %95'lik değeri ilk adımlardan sonra aynı düzeyde kalıyor (ilk 8 adımdan son 8 adıma 1,1–1,3 kat). GRU'da ise adım sayısıyla büyüyor (2,6–6,3 kat). En olası neden, INT8 Q0.7 durumun her adımın nicemleme hatasını sonraki adıma taşımasıdır. Proje II'de (S4) motora isteğe bağlı 16 bit durum eklendi (aşağıda D4.5): uyuşma her tohumda arttı ve s1/s2'de kayma belirgin azaldı, ama kayma tamamen kalkmadı; kalan birikim kapı çıkışlarının Q0.7 nicemlemesinden geliyor. Önceden kayıtlı kurala göre (değişiklik kaydı v0.2, madde 4) karar `docs/decision/D3.6_ablasyon_raporu.md` §6'dadır.

Doygunluk ile iki'nin tümleyeni sarması aynı değildir: bütün dönüşümler `sat()` ile doyurulur, RTL'de de aynı.

## D4.3 RTL arayüzü ve pilot yol

`rtl/decision/decision_top.sv`:

- Gözlem ROM'u (64 bit sözcük: V, I, T, geçerlilik bitleri, yer komutu, öneri bastırma).
- Tokenlaştırıcı (`dec_tokenizer`).
- Politika: `POLICY` 0 ise `zoo_core` üzerinde tamsayı LM/GRU; 1 kural, 2 FSM.
- Guard (`dec_guard`) ve iz RAM'i (16 bit sözcük, FNV-1a tarzı hash).
- El sıkışmalar: `start` (bölüm), `zoo_core.start/done` (token adımı), `l_addr/l_data` (logit okuma), `dec_guard.start/prop_valid/done`.
- Sıfırlama: bölüm başında guard modu NORMAL, geçersiz sayacı 0, FSM yazmaçları temiz; motor durumu pos = 0'da sıfırlanır.

Doğrulama: `scripts/dec_top.sh <model> all` her politika için Python `hw_ref.py` ile iz sözcüğü ve hash karşılaştırır. Senaryolarda geçersiz örnek dizisi, FORCE_SAFE ve RESUME, bastırılmış öneri (zaman aşımı) ve sınırın tam üstü/altı kodlar bulunur.

| Politika | Adım | Hata | Karar süresi (çevrim) |
|---|---|---|---|
| LM (rastgele ağırlık, pilot) | 1.152 | 0 | 27.406 – 31.278 |
| LM, eğitilmiş (lm_s0) | 1.152 | 0 | 27.406 – 31.278 |
| GRU, eğitilmiş (gru_s0) | 1.152 | 0 | 20.966 (her kararda aynı) |
| kural | 1.152 | 0 | 2 |
| FSM | 1.152 | 0 | 2 |

Kart öz-testi, yerleşim ve kapı düzeyi netlist sonuçları `docs/decision/proje1_raporu.md` dosyasındadır.

Kart üzerinde bağımsız öz-test (`dec_board_top.sv`): BTNC bütün senaryoları çalıştırır, her bölümün hash'ini Python'ın beklediği değerle karşılaştırır; LED'ler çalışan/eşleşen senaryo sayısını, LED16 yeşil/kırmızı sonucu gösterir. UART ya da host protokolü yoktur.

## D4.4 Guard RTL'i ve test takımı

- `dec_guard_comb`: tek karar (kombinasyonel). Öncelik: FORCE_SAFE > V/T sınırı > RESUME > {zaman aşımı geri dönüşü, I sınırı, kalıcı geçersiz örnek, geçiş tablosu}.
- `dec_guard`: mod yazmacı, geçersiz sayacı ve bekçi zamanlayıcı (WDT çevrim). Aynı çevrimde gelen öneriye karşı zaman aşımı kazanır. Politika iç durumuna bağlı değildir (aynı yongada ortak saat, reset ve güç bağımlılığı vardır).
- Testler (`make dec-units`): 73.728 vektörün tamamı, 400 sıralı bekçi zamanlayıcı kenar durumu. Verilator ve Icarus (4 durumlu, X denetimi) ile 0 hata. `tests/decision` önceliklerin yazılı kurallarını ayrıca sınar.
- Sentez (Yosys, xc7): 61 LUT, 44 FF.

## D4.5 Uzun akış ve 16 bit GRU durumu (Proje II, S4)

Kapalı döngüde karar akışı bir bölümün 48 adımıyla sınırlı değildir; token akışı motor bağlamını (T = 256) aşar.

- **Konum:** `zoo_core` artık `pos` = konum mod T ve `wrap` (akış T'yi geçti) girişlerini alır. `decision_top` konumu mod T sayar ve bölüm uzunluğu sınırı kalkar (`nsteps` ≤ 255 adım = 1.276 token).
- **Bantlı dikkat (e32 = pencere > 0):** KV önbelleği T satırlık bir halkadır (satır t mod T). Dikkat satırları (t − pencere + 1) mod T'den t'ye kadar okunur; j sayacı mod T ilerler. Periyodik RoPE tablosu zaten t mod 256 ile indekslenir. Python `IntRunner` mutlak t ile çalışır ve K/V'yi `[-win:]` ile dilimler; bu, halka tamponla tanım gereği eşdeğerdir.
- **Durum sıfırlama:** HRESET ve BOW yalnız akışın ilk tokeninde çalışır (`pos` = 0 ve `wrap` = 0).
- **Mutlak konum gerektiren işlemler:** bantsız dikkat, öğrenilmiş konum gömmesi ve BOW, sarma sonrasında benzetimde `assert` ile yakalanır. Eski zoo modelleri hep `wrap` = 0 ile çalışır.
- **GRU 16 bit durum:** `HRESET`/`GRUUPD` `mode[0]` = 1 iken durum Q0.15 tutulur: `h16 ← sat16(h16 + ((z·(h̃·256 − h16) + 64) >> 7))`. GEMV'ler `sat8((h16 + 128) >> 8)` görünümünü okur. Ağırlıklar ve ölçekler değişmez; `export_dec.py --hs16` ile dışa aktarılır (`quant.enable_hs16`).
- **Doğrulama** (`make dec-long`, `scripts/dec_long.sh` → `docs/decision/sonuclar/long_stream.json`):
  - doğrulama senaryolarından 1.000 tokenlik akış (T'yi üç kez sarar);
  - Python, C (`sw/c/zoo_run.c --tv`) ve RTL (Verilator, Icarus'ta X denetimiyle) 64 logitin hepsinde bit düzeyinde aynı;
  - `decision_top` 8 sürekli senaryo × 200 adımda (senaryo başına 1.001 token) iz ve hash'te `hw_ref.py` ile aynı;
  - eski zoo modelleri (gru, rnn, llama, nanochat, gpt2, bow, mlp, bigram, microgpt, stories260k; özelleştirilmiş, yüklenebilir ve evrensel çekirdek) ile `fuzz.py` 10/10 yine 0 hata;
  - 16 bit kip, 8 bitlik GRU ile aynı çevrim sayısını verir.
