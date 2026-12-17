# Yumuşak çekirdek tabanı (WP4.5, H3)

*Üreten: `sw/riscv/sc_report.py` (`make dec-softcore`); sayıların hepsi `model/decision/softcore.json`'dan.*

**Ne ölçüldü.** Karar yolu (gözlem okuma, tokenlaştırıcı, politika, maskeli argmax, guard) bare-metal RV32IM C olarak PicoRV32'de koşar (`sw/riscv/fw.c`; motor politikaları C referansıyla aynı `step()`'i kullanır). Verilator'da her iz sözcüğü ve bölüm hash'i `hw_ref.py` ile karşılaştırılır. Karar çevrimi, gözlemin okunmasından guard'ın eylemine kadar `rdcycle` farkıdır; `decision_top`'un `dec_cycles` sayacı donanımda aynı aralığı ölçer. Kesmesiz yapılandırma MicroBlaze V b2'nin, 1 ms zamanlayıcı kesmeli yapılandırma b1'in açık kaynak vekilidir (önbellek yok; tek bekleme durumlu RAM). MicroBlaze V ölçümünün kendisi Vivado/Vitis gerektirir ve Mac'te yapılamaz.

| Yapılandırma | Senaryo × adım | hw_ref ile aynı | Karar çevrimi (ort.) | En kötü | Komut (ort.) | CPI | 25 MHz en kötü (ms) | 100 MHz en kötü (ms) | ≤ 10 ms (100 MHz) |
|---|---|---|---|---|---|---|---|---|---|
| rule_irq0 | 24 × 48 | evet | 1.662 | 1.696 | 348 | 4.769 | 0.0678 | 0.017 | evet |
| rule_irq1 | 24 × 48 | evet | 1.666 | 1.757 | 349 | 4.77 | 0.0703 | 0.0176 | evet |
| fsm_irq0 | 24 × 48 | evet | 2.708 | 2.902 | 539 | 5.028 | 0.1161 | 0.029 | evet |
| fsm_irq1 | 24 × 48 | evet | 2.715 | 2.961 | 540 | 5.028 | 0.1184 | 0.0296 | evet |
| gru_gru_v2_s0_irq0 | 2 × 48 | evet | 4.767.594 | 4.768.426 | 853.630 | 5.585 | 190.737 | 47.6843 | hayır |
| gru_gru_v2_s0_irq1 | 2 × 48 | evet | 4.779.998 | 4.780.841 | 856.111 | 5.583 | 191.2336 | 47.8084 | hayır |
| lm_lm_s0_irq0 | 2 × 48 | evet | 10.936.702 | 11.345.063 | 1.984.189 | 5.512 | 453.8025 | 113.4506 | hayır |
| lm_lm_s0_irq1 | 2 × 48 | evet | 10.965.152 | 11.374.573 | 1.989.879 | 5.51 | 454.9829 | 113.7457 | hayır |

**Donanım karar yolu ile karşılaştırma** (`decision_top`, aynı politika; en kötü durum çevrimi):

| Politika | RTL en kötü | RTL aralık (maks − min) | Yumuşak çekirdek en kötü | Aralık | Oran |
|---|---|---|---|---|---|
| rule_irq0 | 2 | 0 | 1.696 | 597 | 848.0× |
| rule_irq1 | 2 | 0 | 1.757 | 658 | 878.5× |
| fsm_irq0 | 2 | 0 | 2.902 | 789 | 1451.0× |
| fsm_irq1 | 2 | 0 | 2.961 | 848 | 1480.5× |
| gru_irq0 | 20.966 | 0 | 4.768.426 | 2.543 | 227.4× |
| gru_irq1 | 20.966 | 0 | 4.780.841 | 2.543 | 228.0× |
| lm_irq0 | 31.278 | 3.872 | 11.345.063 | 2.971.766 | 362.7× |
| lm_irq1 | 31.278 | 3.872 | 11.374.573 | 2.979.501 | 363.7× |

**Kesmenin etkisi** (irq1 − irq0, aynı adımlar; Mann–Whitney U ve Brown–Forsythe, çift yönlü):

| Politika | Medyan farkı | En kötü farkı | Std irq0 | Std irq1 | MWU p | BF p |
|---|---|---|---|---|---|---|
| rule | 2 | 61 | 88.28 | 90.0 | 0.00383 | 0.313 |
| fsm | 0 | 59 | 95.53 | 97.08 | 0.00117 | 0.155 |
| gru | 12415 | 12415 | 670.75 | 672.53 | 5.1e-33 | 0.964 |
| lm | 29510 | 29510 | 823188.43 | 825330.38 | 1.28e-10 | 0.993 |

**Konum tablosu.** Motor politikalarında karar çevrimi adım indeksine göre neredeyse sabittir; aynı adım indeksinde senaryolar arası en büyük göreli fark: rule_irq0 3.77e-01, rule_irq1 4.04e-01, fsm_irq0 2.74e-01, fsm_irq1 2.73e-01, gru_gru_v2_s0_irq0 5.00e-04, gru_gru_v2_s0_irq1 4.80e-04, lm_lm_s0_irq0 3.10e-04, lm_lm_s0_irq1 3.10e-04. Bu yüzden test senaryolarının H3 değerleri ölçülen konum tablosundan (`runs.*.by_step`) hesaplanabilir; binlerce senaryonun çekirdek simülasyonu gerekmez.

**Sınırlılıklar.** (i) PicoRV32 boru hatlı değildir (CPI yaklaşık 4–6); MicroBlaze V'in 5 aşamalı boru hattı ve önbelleği çevrim sayısını birkaç kat düşürebilir, bu yüzden oranlar MicroBlaze V için üst sınır niteliğindedir. (ii) Motor politikaları genel bir mikro program yorumlayıcısıyla koşar (C referansı, bit düzeyinde aynı); GEMV iç döngüsü dört çıkışı yazmaçta tutar, elle yazılmış birleştirici yoktur. (iii) RTL sayıları Verilator'daki `decision_top` koşusundandır (25 MHz'te yerleşimi kapanan tasarım).
