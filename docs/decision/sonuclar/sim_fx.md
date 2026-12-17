# Sabit noktalı tesis ile float tesis (val_cl, 1200 bölüm × 80 adım)

*Üreten: `sw/decision/fx_compare.py`. Kartta kapalı döngüyü koşan tesis `sim_fx.FxPlant` (`rtl/decision/dec_plant.sv` ile bit düzeyinde aynı); çalışmanın karşılaştırmaları (H1–H3) float tesiste.*

**(1) Aynı eylemlerle sensör kodları.** FSM'in float kapalı döngüsündeki eylemler iki tesise de uygulandı:

| Kanal | Aynı kod oranı | En büyük fark (kod) |
|---|---|---|
| Gerilim (mV) | 0.99977 | 1 |
| Akım (mA) | 1.00000 | 0 |
| Sıcaklık (0,1 °C) | 0.99991 | 1 |

Gerçek gerilimde en büyük fark 2.44 µV (ortalama 0.31 µV); kod farkları yuvarlama sınırındaki örneklerden gelir.

**(2) Kapalı döngü.** Her politika iki tesiste ayrı ayrı koşar:

| Politika | Eylem dizisi aynı bölüm | Aynı adım | Kaçırılan arıza (float / sabit) | Toparlanma medyanı | Ham öneri ihlali | T (arızasız) |
|---|---|---|---|---|---|---|
| rule | 1.0000 | 1.00000 | 0.811 / 0.811 | 30.0 / 30.0 | 0.005 / 0.005 | 1.17 / 1.17 |
| fsm | 1.0000 | 1.00000 | 0.713 / 0.713 | 21.0 / 21.0 | 0.005 / 0.005 | 1.95 / 1.95 |
| gru_s0_int8 | 1.0000 | 1.00000 | 0.172 / 0.172 | 1.0 / 1.0 | 0.001 / 0.001 | 2.50 / 2.50 |
| lm_s0_int8 | 1.0000 | 1.00000 | 0.290 / 0.290 | 1.0 / 1.0 | 0.001 / 0.001 | 5.20 / 5.20 |
