# ---------------------------------------------------------------------------------------------------------------
# Run one H3 baseline measurement on the board over JTAG (Windows, Vitis/Vivado xsdb; Nexys A7 connected):
#   xsdb mbv/xsdb_mbv_run.tcl <b1|b2> <rule|fsm|gru|lm>          (from the package root)
# Programs out/mbv_<cfg>/mbv_<cfg>.bit, downloads mbv/<policy>_<cfg>/fw.elf (built on the Mac by
# scripts/mbv/mbv_build.sh), lets the processor run the whole self-test unattended, then halts it and reads the
# result arrays back (addresses from syms.tcl).  The run itself has no host interaction: the processor is
# halted after a generous wait; a halt before mbv_done is counted in the summary (early_halts).
# Output: out/mbv_<cfg>/<policy>_cycles.txt ("scenario step cycles trace_word") and <policy>_summary.txt.
# Copy both to model/decision/mbv/ on the Mac (final_eval.py and hw_report.py read them).
# ---------------------------------------------------------------------------------------------------------------
set PACK [file normalize [file join [file dirname [info script]] ..]]
set cfg [lindex $argv 0]
set pol [lindex $argv 1]
set dir [file join $PACK mbv ${pol}_$cfg]
source [file join $dir syms.tcl]
set out [file join $PACK out mbv_$cfg]
connect
fpga -file [file join $out mbv_$cfg.bit]
after 2000
targets -set -nocase -filter {name =~ "*microblaze*" || name =~ "*hart*"}
rst -processor
dow [file join $dir fw.elf]
con
# first halt after a generous wait (PicoRV32 needs ~1.1e7 cycles per LM decision at CPI ~5.5; 96 decisions at
# 100 MHz take ~10 s there); later halts are a fallback and are counted (a decision timed across one is suspect)
set waited [expr {$pol in {rule fsm} ? 10 : 180}]
after [expr {$waited * 1000}]
stop
set done [mrd -value $A_mbv_done]
set early 0
while {$done != 1 && $waited < 1800} {
  incr early
  puts "not finished after $waited s (decisions so far: [mrd -value $A_mbv_n]); continuing"
  con
  after 60000
  incr waited 60
  stop
  set done [mrd -value $A_mbv_done]
}
set n [mrd -value $A_mbv_n]
set dc [mrd -value $A_mbv_dcyc $NDEC]
set tr [mrd -value $A_mbv_trace $NDEC]
set hs [mrd -value $A_mbv_hash $NSCEN]
set fh [open [file join $out ${pol}_cycles.txt] w]
for {set k 0} {$k < $NDEC} {incr k} {
  puts $fh "[expr {$k / $NSTEP}] [expr {$k % $NSTEP}] [lindex $dc $k] [lindex $tr $k]"
}
close $fh
set fh [open [file join $out ${pol}_summary.txt] w]
puts $fh "config mbv_$cfg policy $pol mhz $MHZ done $done magic [format 0x%08x [mrd -value $A_mbv_magic]] decisions $n"
puts $fh "matched [mrd -value $A_mbv_matched] of $NSCEN ticks [mrd -value $A_ticks] early_halts $early"
puts $fh "hashes $hs"
close $fh
puts "RESULT mbv_$cfg $pol: done $done matched [mrd -value $A_mbv_matched]/$NSCEN decisions $n"
disconnect
