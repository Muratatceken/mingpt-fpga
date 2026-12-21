# minGPT -> FPGA : local flow (Python + Verilator). Vivado flow: see scripts/*.tcl
PYTHON    ?= python3
DEC_GRU   ?= gru_v2_s0
SPLIT     ?= val
VERILATOR ?= verilator
NSEQ      ?= 729

VFLAGS = --binary --timing --timescale 1ns/1ps -j 0 -Wall -Wno-fatal \
         -Wno-WIDTHEXPAND -Wno-WIDTHTRUNC -Wno-UNUSEDSIGNAL -Wno-UNUSEDPARAM
RTL    = $(shell cat scripts/files.f)

.PHONY: all model train quantize eval export sim test-arith selftest lint synth report gelisim clean \
        zoo-train zoo-quant zoo-sim zoo-synth zoo-pipeline zoo-fuzz zoo-arith zoo-dse paper \
        nexys nexys-sim nexys-all nexys-fuzz nexys-icarus nexys-netlist nexys-synth nexys-bit nexys-prog nexys-pnr xc7-toolchain lowbit sunum-yerel cpu-baseline \
        dec-test dec-data dec-train dec-pkg dec-units dec-export dec-sim dec-long dec-top dec-synth dec-pnr dec-netlist dec-eval dec-drift dec-finalize dec-m1 \
        dec-benchmark dec-coverage dec-closed-loop dec-ablation dec-freeze dec-softcore dec-fx dec-closed dec-diffverify dec-hw dec-final el-kitabi defter dec-opssat

all: test-arith sim selftest

# ---------------- software (golden model) ----------------
model: train quantize export

train:
	cd sw && $(PYTHON) train.py

quantize:
	cd sw && $(PYTHON) quantize.py

eval:
	cd sw && $(PYTHON) evaluate.py

export:
	cd sw && $(PYTHON) export.py

# ---------------- RTL simulation (Verilator) ----------------
build/obj_top/Vtb_top: $(RTL) tb/tb_gpt_top.sv mem/tv.txt
	$(VERILATOR) $(VFLAGS) $(RTL) tb/tb_gpt_top.sv --top-module tb_gpt_top -Mdir build/obj_top -o Vtb_top

build/obj_arith/Vtb_arith: rtl/requant.sv rtl/div_seq.sv rtl/isqrt_seq.sv tb/tb_arith.sv
	$(VERILATOR) $(VFLAGS) $^ --top-module tb_arith -Mdir build/obj_arith -o Vtb_arith

build/obj_selftest/Vtb_selftest: $(RTL) tb/tb_selftest.sv
	$(VERILATOR) $(VFLAGS) $(RTL) tb/tb_selftest.sv --top-module tb_selftest -Mdir build/obj_selftest -o Vtb_selftest

sim: build/obj_top/Vtb_top
	./build/obj_top/Vtb_top +NSEQ=$(NSEQ)

test-arith: build/obj_arith/Vtb_arith
	./build/obj_arith/Vtb_arith

selftest: build/obj_selftest/Vtb_selftest
	./build/obj_selftest/Vtb_selftest

# ---------------- açık kaynak sentez (Yosys, kaynak tahmini) ----------------
synth:
	scripts/yosys_synth.sh gpt_top

# ---------------- Karpathy model ailesi (sw/zoo, rtl/zoo) ----------------
zoo-train:
	cd sw/zoo && $(PYTHON) train.py

zoo-quant:
	cd sw/zoo && $(PYTHON) check_ir.py && $(PYTHON) evaluate.py && $(PYTHON) stories.py && $(PYTHON) export_hw.py

zoo-sim:
	cd sw/zoo && $(PYTHON) hw_run.py

zoo-synth:
	cd sw/zoo && $(PYTHON) hw_run.py --synth

zoo-pipeline:      # every trained run: INT8 + bit-exact RTL on the test set -> model/zoo/pipeline.json
	cd sw/zoo && $(PYTHON) pipeline.py

zoo-fuzz:          # randomized differential tests RTL vs integer reference -> model/zoo/fuzz.json
	cd sw/zoo && $(PYTHON) fuzz.py 60

zoo-arith:         # exhaustive / random tests of the divider and square root
	mkdir -p build/zoo/obj_zarith && $(VERILATOR) --binary --timing --assert --timescale 1ns/1ps -j 0 -Wno-fatal \
	  -Wno-WIDTHEXPAND -Wno-WIDTHTRUNC rtl/zoo/zdiv.sv rtl/isqrt_seq.sv tb/tb_zarith.sv --top-module tb_zarith \
	  -Mdir build/zoo/obj_zarith -o Vtb && build/zoo/obj_zarith/Vtb

zoo-dse:           # GEMV lane count P = 8, 16, 32 -> model/zoo/dse.json
	cd sw/zoo && $(PYTHON) dse.py

# ---------------- Nexys A7-100T: the model runs on the FPGA (board/nexys_a7, docs/04_kart.md) ----------------
MODEL ?= stories260k
NEXYS_MODELS = bigram mlp rnn gru bow gpt2 microgpt llama nanochat stories260k ts_gpt2 ts_gru ts_llama ts_microgpt ts_nanochat
MHZ ?= 50

nexys:             # model images in BRAM form: mem/nexys/$(MODEL)/
	cd sw/zoo && $(PYTHON) board.py export $(MODEL)

nexys-sim: nexys  # whole board design in Verilator, bit-exact vs sw/zoo/board.py, VGA frame -> build/nexys/$(MODEL)/frame.png
	cd sw/zoo && $(PYTHON) board_sim.py $(MODEL) --press CUD --sw1 1 --frame

nexys-all:         # every model of the family
	for m in $(NEXYS_MODELS); do (cd sw/zoo && $(PYTHON) board.py export $$m && $(PYTHON) board_sim.py $$m --press CUD --sw1 1) || exit 1; done

nexys-fuzz:        # random switches + key sequences (incl. presses during a run, CPU_RESET), directed corner cases
	cd sw/zoo && $(PYTHON) board_fuzz.py && $(PYTHON) board_fuzz.py --directed && $(PYTHON) board_fuzz.py --race

nexys-icarus:      # 4-state (sv2v + Icarus) board simulation with X checks on every output pin
	scripts/nexys_icarus.sh $(MODEL)

nexys-netlist:     # Yosys netlist of the real top (MMCM, BRAM; multipliers in LUTs) simulated cycle-exactly vs the RTL
	scripts/nexys_netlist_sim.sh $(MODEL)

nexys-synth: nexys # Yosys resource estimate of the board design (no timing)
	scripts/nexys_synth.sh $(MODEL)

nexys-bit: nexys   # Vivado (Linux/Windows): bitstream -> build/nexys/$(MODEL)/vivado/nexys_$(MODEL).bit
	vivado -mode batch -source scripts/vivado_nexys_a7.tcl -tclargs $(MODEL) $(MHZ)

nexys-pnr: nexys   # open-source on the Mac (Yosys + nextpnr-himbaechel + Project X-Ray): Fmax + bitstream -> build/nexys/$(MODEL)/pnr/
	scripts/nexys_pnr.sh $(MODEL) $(or $(MHZ),50)

xc7-toolchain:     # build nextpnr-himbaechel (xc7a100t), xc7frames2bit and fasm2frames in ~/tools/xc7 (once)
	scripts/xc7_toolchain.sh

nexys-prog:        # program the board over USB-JTAG (Vivado); without Vivado: openFPGALoader -b nexys_a7_100 <bit>
	vivado -mode batch -source scripts/vivado_program_nexys.tcl -tclargs $(MODEL)

cpu-baseline:      # Karpathy's llama2.c (run.c) on this CPU: stories260K, 256 token, greedy, 1 thread -> model/zoo/cpu_baseline.json
	bash scripts/cpu_baseline.sh

lowbit:            # low-bit weights study (Larq-style binary/ternary, LittleBit): QAT on the Mac
	cd sw/zoo && $(PYTHON) lowbit.py sweep gpt2 llama nanochat gru mlp && $(PYTHON) lowbit.py table

# ---------------- makale (İngilizce, IEEE) ----------------
paper:
	cd sw/zoo && $(PYTHON) paper_data.py
	cd paper && latexmk -pdf -interaction=nonstopmode main.tex

# ---------------- PDF rapor (XeLaTeX) ----------------
report:
	cd sw && $(PYTHON) report_data.py
	cd sw/zoo && $(PYTHON) report_zoo.py
	cd report && latexmk -xelatex -interaction=nonstopmode -outdir=build rapor.tex && cp build/rapor.pdf rapor.pdf

gelisim:           # tarihsel gelişim raporu -> report/gelisim/gelisim_raporu.pdf (tablolar model/zoo/*.json ve git log'dan)
	cd report/gelisim && $(PYTHON) veri.py && latexmk -xelatex -interaction=nonstopmode -outdir=build gelisim_raporu.tex \
	  && cp build/gelisim_raporu.pdf gelisim_raporu.tmp.pdf && mv gelisim_raporu.tmp.pdf gelisim_raporu.pdf

dec-opssat:        # V3 §4.9: gözlem modeli (gürültü, boşluk, anomali süresi) ile OPSSAT-AD karşılaştırması
	scripts/get_opssat_ad.sh && $(PYTHON) sw/decision/opssat_compare.py

defter:            # tek kararın baştan sona sayıları -> report/defter/defter.pdf (RTL=1: C ve RTL ile de koşturur)
	cd report/defter && $(PYTHON) defter.py $(if $(RTL),--rtl) && latexmk -xelatex -interaction=nonstopmode -outdir=build defter.tex \
	  && cp build/defter.pdf defter.tmp.pdf && mv defter.tmp.pdf defter.pdf

el-kitabi:         # LLM/FPGA çalışma el kitabı -> report/el_kitabi/el_kitabi.pdf (şekil ve sayılar figs.py ile repodan)
	cd report/el_kitabi && $(PYTHON) figs.py && latexmk -xelatex -interaction=nonstopmode -outdir=build el_kitabi.tex \
	  && cp build/el_kitabi.pdf el_kitabi.tmp.pdf && mv el_kitabi.tmp.pdf el_kitabi.pdf

lint:
	$(VERILATOR) --lint-only -Wall -Wno-fatal -Wno-WIDTHEXPAND -Wno-UNUSEDSIGNAL $(RTL) --top-module gpt_top

clean:
	rm -rf build/obj_* build/xsim build/vivado* report/build

sunum-yerel:       # implementasyon sunumu yerelde: sunum/uygulama/{sunum.html, sunum.pdf, konusma_metni.md, .pdf}
	python3 sunum/yerel_sunum.py sunum/uygulama --pdf

# ---------------- satellite decision stack (sw/decision, rtl/decision; docs/decision) ----------------
DEC_MODEL ?= lm_s0
dec-test:          # Python unit tests (tokenizer, simulator, guard, labeler, pairs, band, IR)
	$(PYTHON) -m pytest -q tests/decision
dec-data:          # val + frozen test + training corpus -> data/decision, manifests -> sw/decision/manifests
	cd sw/decision && $(PYTHON) dataset.py all
dec-benchmark:     # WP2.6 freeze: regenerate all splits in a temp tree, compare checksums -> manifests/benchmark_v1.json
	PYTHON=$(PYTHON) scripts/dec_benchmark.sh
dec-coverage:      # D2.6 coverage report (manifests, corpora, directed suites, guard paths)
	cd sw/decision && $(PYTHON) coverage.py
dec-closed-loop:   # D5.1 closed-loop metrics on the validation set val_cl (rule, FSM, GRU/LM float, INT8)
	cd sw/decision && $(PYTHON) closed_loop.py --split val_cl --int8 lm_s0,lm_s1,lm_s2,gru_s0,gru_s1,gru_s2
dec-ablation:      # D3.6 ablation report + the M3 selection rule of changelog v0.2 -> docs/decision/D3.6_ablasyon_raporu.md
	cd sw/decision && $(PYTHON) ablation_report.py
dec-freeze:        # M3: frozen policy set and hashes -> model/decision/frozen_v1/policies_v1.json (re-export check)
	cd sw/decision && $(PYTHON) freeze.py --check
dec-softcore:      # H3 soft-core baseline: RV32IM firmware on PicoRV32 (Verilator) vs hw_ref, cycles per decision
	PYTHON=$(PYTHON) scripts/sc_all.sh
dec-fx:            # S7 fixed-point plant vs the float simulator (sensor codes, closed-loop decisions) -> sonuclar/sim_fx.md
	cd sw/decision && $(PYTHON) fx_compare.py --int8 lm_s0
dec-closed:        # S7 closed loop on the FPGA: dec_closed_top (fixed-point plant + decision path) vs cl_ref, every policy
	PYTHON=$(PYTHON) scripts/dec_closed.sh lm_s0 lm && PYTHON=$(PYTHON) scripts/dec_closed.sh lm_s0 rule && \
	PYTHON=$(PYTHON) scripts/dec_closed.sh lm_s0 fsm && PYTHON=$(PYTHON) scripts/dec_closed.sh $(DEC_GRU) gru
dec-diffverify:    # D4.6 differential verification, Python = C = RTL on the frozen networks
	cd sw/decision && $(PYTHON) diffverify.py
dec-hw:            # D4.7 every final configuration: RTL check, Yosys, nextpnr 25 MHz, netlist sim -> D4.7_donanim_raporu.md
	PYTHON=$(PYTHON) scripts/dec_hw_all.sh
dec-final:         # WP5.2-5.4: make dec-final SPLIT=val (dry run) | SPLIT=test (after M1 approval; one opening)
	cd sw/decision && $(PYTHON) final_eval.py --split $(SPLIT) $(if $(filter test,$(SPLIT)),--confirm-open-test,)
dec-train:         # 3 seeds per model, lr 1e-3 (best for llama and GRU in the names zoo sweep)
	cd sw/decision && $(PYTHON) train_policy.py --model lm --lrs 1e-3 --seeds 0,1,2 --steps 6000 --device mps
	cd sw/decision && $(PYTHON) train_policy.py --model gru --lrs 1e-3 --seeds 0,1,2 --steps 6000 --jobs 3
dec-pkg:           # rtl/decision/dec_pkg.sv from the contract
	cd sw/decision && $(PYTHON) gen_rtl_pkg.py
dec-units:         # guard (exhaustive), tokenizer, rule, FSM, watchdog RTL vs Python  (SIM=icarus for 4-state)
	scripts/dec_units.sh
dec-export:        # INT8 export of a promoted model: make dec-export DEC_MODEL=lm_s0
	cd sw/decision && $(PYTHON) export_dec.py --run model/decision/$(DEC_MODEL) --name $(DEC_MODEL)
dec-sim:           # engine-level bit-exactness of the exported model (all 64 logits)
	scripts/zoo_sim.sh mem/decision/$(DEC_MODEL)
dec-long:          # S4: 1000-token streams past T (ring-buffer KV) and the 16-bit GRU state, Python = C = RTL
	PYTHON=$(PYTHON) scripts/dec_long.sh lm_s0 gru_s0_h16
dec-top:           # decision_top (ROM replay -> engine -> argmax -> guard) vs Python hw_ref
	scripts/dec_top.sh $(DEC_MODEL)
dec-synth:         # Yosys resource numbers: guard alone, decision_top with rule / FSM / the engine of DEC_MODEL
	scripts/dec_synth.sh guard
	scripts/dec_synth.sh rule $(DEC_MODEL)
	scripts/dec_synth.sh fsm $(DEC_MODEL)
	scripts/dec_synth.sh engine $(DEC_MODEL)
DEC_POL ?= lm
DEC_MHZ ?= 25
dec-pnr:           # board self-test place & route (+ bitstream when timing is met): DEC_POL=lm|gru|rule|fsm
	scripts/dec_pnr.sh $(DEC_MODEL) $(DEC_POL) $(DEC_MHZ)
dec-netlist:       # gate-level simulation of the netlist dec-pnr placed (LED16_G = every trace hash matched)
	scripts/dec_netlist_sim.sh $(DEC_MODEL) $(DEC_POL)
dec-eval:          # validation-set comparison of the four methods (test split stays closed in Project I)
	cd sw/decision && $(PYTHON) evaluate_dec.py
dec-drift:         # float vs INT8 logit error along the stream, every exported model -> docs/decision/sonuclar/int8_drift.json
	cd sw/decision && $(PYTHON) int8_drift.py
dec-finalize:      # after dec-train: promote, export, RTL, board, synthesis, PnR, netlist, evaluation, report
	scripts/dec_finalize.sh
dec-m1:            # M1 specification review package -> docs/decision/M1
	cd sw/decision && $(PYTHON) m1_package.py
