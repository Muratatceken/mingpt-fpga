# Arşiv: PYNQ-Z2

Ekim 2026'ya kadar projenin hedef kartı PYNQ-Z2 (Zynq-7020) idi. Danışmanın önerisiyle hedef kart Nexys A7-100T
(Artix-7 xc7a100t) oldu: PYNQ-Z2 bir FPGA'dan çok bir SoC olduğu için gereksiz maliyet ve karmaşıklık getiriyordu.
Bitirme projesinin güncel tanımı için bkz. [docs/decision/V3_UYUM.md](../../docs/decision/V3_UYUM.md); Nexys A7 akışı
için [docs/04_kart.md](../../docs/04_kart.md).

Bu klasördeki dosyalar artık bakımı yapılmayan, yalnız kayıt için tutulan dosyalardır. 8 Aralık 2026'da taşındılar.

| Dosya | Eski yeri | İçerik |
|---|---|---|
| `board/pynq_z2/pynq_z2_top.sv`, `pynq_z2.xdc` | `board/pynq_z2/` | yalnız PL'de çalışan öz-test üst modülü ve pin kısıtları |
| `board/pynq_z2/zoo_axi_top.v` | `board/pynq_z2/` | Zynq PS7 blok tasarımı için motor sarmalayıcısı |
| `board/pynq_z2/zoo.py`, `run_board.py`, `test_driver.py`, `zoo_demo.ipynb` | `board/pynq_z2/` | PYNQ (Jupyter) sürücüsü, kart ölçüm betiği, demo defteri |
| `scripts/vivado_build_pynq_z2.tcl` | `scripts/` | öz-test bitstream'i |
| `scripts/vivado_zoo_pynq.tcl` | `scripts/` | PS7 + AXI + motor overlay'i |
| `scripts/vivado_program.tcl` | `scripts/` | PYNQ-Z2'yi JTAG ile programlama |
| `docs/04_kart.md` | `docs/` | kart karşılaştırması ve PYNQ-Z2 seçimi |
| `docs/SENIN_YAPACAKLARIN.md` | `docs/` | PYNQ-Z2'ye göre Vivado, kart, güç ve başvuru adımları |
| `docs/WINDOWS_ADIMLAR.md` | `docs/` | aynı adımların Windows sürümü (git'e eklenmez) |

**Notlar**

- Betikler deponun köküne göre yol kurar (`board/pynq_z2/...`). Arşivden çalıştırmak için dosyaları eski yerlerine
  geri koymak gerekir.
- Yerinde kalanlar: `rtl/zoo/zoo_axi.sv`, `tb/tb_zoo_axi.sv` ve `scripts/zoo_axi_sim.sh` karttan bağımsız AXI4-Lite
  arayüzüdür (CI'da da çalışır; MicroBlaze V bağlantısında kullanılabilir). `scripts/vivado_synth.tcl`,
  `vivado_sim.tcl`, `vivado_zoo_sweep.tcl` ve `vivado_zoo_postsynth_sim.tcl` geneldir; varsayılan yongaları hâlâ
  xc7z020'dir, Nexys A7 için `xc7a100tcsg324-1` verilmelidir.
- `report/`, `paper/`, `sunum/` ve `report/gelisim/` içindeki PYNQ-Z2 anlatımları o dönemin kaydı olduğu için
  değiştirilmedi.
