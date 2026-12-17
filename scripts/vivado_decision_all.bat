@echo off
rem All decision-stack configurations through Vivado (S8) and the MicroBlaze V hardware (H3), from the package root.
rem Vivado 2024.1 or later in PATH (settings64.bat).  Logs: out\<config>.log.  Board runs: mbv\xsdb_mbv_run.tcl.
if not exist out mkdir out
for %%c in (open_rule open_fsm open_gru open_lm sc_irq0 sc_irq1 cl_rule cl_fsm cl_gru cl_lm) do (
  call vivado -mode batch -nojournal -log out\%%c.log -source vivado_decision.tcl -tclargs %%c 100 rtlsim
)
for %%b in (b1 b2) do (
  call vivado -mode batch -nojournal -log out\mbv_%%b.log -source mbv\vivado_mbv.tcl -tclargs %%b 100
)
findstr /b "RESULT" out\*.log
