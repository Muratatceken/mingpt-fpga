# ---------------------------------------------------------------------------------------------------------------
# Vivado flow of one decision-stack configuration (S8, D4.7 second flow): DSP-enabled synthesis, place & route at
# the V3 clock target, utilisation / timing / vectorless power, bitstream, optional xsim of the RTL or of the routed
# netlist with the board testbench (LED16_G = every episode hash matched the Python reference).
# Runs from the package scripts/vivado_pack.sh builds on the Mac (this file is copied into it):
#
#   vivado -mode batch -nojournal -source vivado_decision.tcl -tclargs <config> [MHz] [rtlsim|netsim]
#     config  a directory under cfg/ (open_lm, open_gru, open_rule, open_fsm, cl_*, sc_irq0, sc_irq1)
#     MHz     100 (default), 50 or 25; when timing fails the design is rebuilt at the next lower clock
#
# Output: out/<config>/ result.json, utilization.rpt, utilization_hier.rpt, timing.rpt, power.rpt, <config>.bit,
#         sim.log (rtlsim / netsim)
# Power: report_power, vectorless (default switching activity 12.5 %, static probability 0.5); an estimate, not a
#        measurement.  Energy per decision = dynamic power x decision time (sw/decision/hw_report.py).
# ---------------------------------------------------------------------------------------------------------------
set PACK [file normalize [file dirname [info script]]]
if {[llength $argv] < 1} { error "usage: -tclargs <config> \[MHz\] \[rtlsim|netsim\]" }
set cfgname [lindex $argv 0]
set mhz     [expr {[llength $argv] > 1 ? [lindex $argv 1] : 100}]
set simmode [expr {[llength $argv] > 2 ? [lindex $argv 2] : ""}]
set cdir [file join $PACK cfg $cfgname]
if {![file exists [file join $cdir cfg.tcl]]} { error "$cdir/cfg.tcl not found" }
source [file join $cdir cfg.tcl]              ;# top model params roms srcs tbdef
set part xc7a100tcsg324-1
set out  [file join $PACK out $cfgname]
file mkdir $out

# engine package with an absolute MEM_PATH ($readmemh runs from Vivado's own directories)
set allsrc {}
if {$model ne ""} {
  set mem [file join $PACK mem $model]
  set fh [open [file join $mem zoo_pkg.sv] r]; set txt [read $fh]; close $fh
  if {[regsub {localparam string MEM_PATH   = "[^"]*";} $txt "localparam string MEM_PATH   = \"$mem\";" txt] != 1} {
    error "MEM_PATH not found in $mem/zoo_pkg.sv"
  }
  set pkg [file join $out zoo_pkg.sv]
  set fh [open $pkg w]; puts -nonewline $fh $txt; close $fh
  lappend allsrc $pkg
}
foreach s $srcs { lappend allsrc [file join $PACK $s] }

proc generics {mhz} {
  global params roms cdir
  set g [list -generic CLK_MHZ=$mhz]
  foreach {k v} $params { lappend g -generic $k=$v }
  foreach {k f} $roms   { lappend g -generic "$k=\"[file join $cdir $f]\"" }
  return $g
}

proc build {mhz} {
  global allsrc part top PACK
  close_project -quiet
  create_project -in_memory -part $part
  set v {}; set sv {}
  foreach s $allsrc { if {[file extension $s] eq ".v"} { lappend v $s } else { lappend sv $s } }
  if {[llength $v]} { read_verilog $v }
  read_verilog -sv $sv
  read_xdc [file join $PACK rtl nexys_a7.xdc]
  synth_design -top $top -part $part {*}[generics $mhz]
  opt_design
  place_design
  phys_opt_design
  route_design
  return [get_property SLACK [get_timing_paths -max_paths 1 -nworst 1 -setup]]
}

set wns [build $mhz]
while {$wns < 0 && $mhz > 25} {
  puts "WARNING: timing not met at $mhz MHz (WNS $wns ns), building again at a lower clock"
  set mhz [expr {$mhz > 50 ? 50 : 25}]
  set wns [build $mhz]
}

set_switching_activity -default_toggle_rate 12.5 -default_static_probability 0.5
report_utilization                -file [file join $out utilization.rpt]
report_utilization -hierarchical  -file [file join $out utilization_hier.rpt]
report_timing_summary -max_paths 10 -file [file join $out timing.rpt]
report_power                      -file [file join $out power.rpt]
set ut [report_utilization -return_string]
set pw [report_power -return_string]
proc grab {re txt} { if {[regexp $re $txt -> v]} { return $v } ; return null }
set lut  [grab {\|\s*Slice LUTs\*?\s*\|\s*(\d+)} $ut]
set ff   [grab {\|\s*Slice Registers\s*\|\s*(\d+)} $ut]
set bram [grab {\|\s*Block RAM Tile\s*\|\s*([\d.]+)} $ut]
set dsp  [grab {\|\s*DSPs\s*\|\s*(\d+)} $ut]
set ptot [grab {Total On-Chip Power \(W\)\s*\|\s*([\d.]+)} $pw]
set pdyn [grab {Dynamic \(W\)\s*\|\s*([\d.]+)} $pw]
set psta [grab {Device Static \(W\)\s*\|\s*([\d.]+)} $pw]
set per  [expr {1000.0 / $mhz}]
set fmax [format %.2f [expr {1000.0 / ($per - $wns)}]]
set bit  [file join $out $cfgname.bit]
if {$wns >= 0} { write_bitstream -force $bit } else { set bit null }
set fh [open [file join $out result.json] w]
puts $fh "{\"config\": \"$cfgname\", \"top\": \"$top\", \"model\": \"$model\", \"part\": \"$part\", \"vivado\": \"[version -short]\","
puts $fh " \"clock_mhz\": $mhz, \"wns_ns\": $wns, \"fmax_mhz\": $fmax, \"met\": [expr {$wns >= 0 ? "true" : "false"}],"
puts $fh " \"lut\": $lut, \"ff\": $ff, \"bram_tiles\": $bram, \"dsp\": $dsp,"
puts $fh " \"power_total_w\": $ptot, \"power_dynamic_w\": $pdyn, \"power_static_w\": $psta, \"power_mode\": \"vectorless 12.5 %\","
puts $fh " \"bitstream\": [expr {$bit eq "null" ? "null" : "\"$cfgname.bit\""}]}"
close $fh
puts "RESULT vivado $cfgname: $mhz MHz WNS $wns ns LUT $lut FF $ff BRAM $bram DSP $dsp power $ptot W (dynamic $pdyn W)"

# ---------------------------------------------------------------- xsim
proc tool {name} {
  set t [auto_execok $name]
  if {$t eq ""} { set t [auto_execok $name.bat] }
  if {$t eq ""} { error "$name not found in PATH" }
  return $t
}
if {$simmode ne ""} {
  set sd [file join $out xsim]
  file mkdir $sd
  cd $sd
  set defs {}
  foreach d $tbdef { lappend defs -d $d }
  set tb [file join $PACK rtl tb_dec_board.sv]
  if {$simmode eq "rtlsim"} {
    # board testbench on the RTL (4-cycle debounce); the tops read their ROMs from their default relative paths,
    # so the configuration's images are copied there inside the simulation directory
    set defaults [dict create \
      dec_board_top    {OBS_FILE build/decision/obs.mem HASH_FILE build/decision/exp_hash.mem} \
      dec_board_cl_top {PAR_FILE build/decision/cl/params.mem NOISE_FILE build/decision/cl/noise.mem
                        HASH_FILE build/decision/cl/exp_hash.mem} \
      sc_board_top     {FW build/softcore/fsm_irq0/fw.hex OBS_FILE build/softcore/fsm_irq0/ref/obs.mem
                        HASH_FILE build/softcore/fsm_irq0/ref/exp_hash.mem}]
    foreach {k rel} [dict get $defaults $top] {
      file mkdir [file dirname [file join $sd $rel]]
      file copy -force [file join $cdir [dict get $roms $k]] [file join $sd $rel]
    }
    set v {}; set sv {}
    foreach s $allsrc { if {[file extension $s] eq ".v"} { lappend v $s } else { lappend sv $s } }
    if {[llength $v]} { exec {*}[tool xvlog] {*}$v >@ stdout 2>@ stderr }
    exec {*}[tool xvlog] -sv -d SIM {*}$defs {*}$sv $tb >@ stdout 2>@ stderr
    set gen {}
    if {[dict exists $params POLICY]} { lappend gen -generic_top "POLICY=[dict get $params POLICY]" }
    if {[dict exists $params IRQ]}    { lappend gen -generic_top "IRQ=[dict get $params IRQ]" }
    exec {*}[tool xelab] -debug off -timescale 1ns/1ps tb_dec_board -s tb {*}$gen >@ stdout 2>@ stderr
  } else {
    write_verilog -mode funcsim -force [file join $sd funcsim.v]
    set glbl [file join $::env(XILINX_VIVADO) data verilog src glbl.v]
    exec {*}[tool xvlog] [file join $sd funcsim.v] $glbl >@ stdout 2>@ stderr
    exec {*}[tool xvlog] -sv -d NETLIST {*}$defs $tb >@ stdout 2>@ stderr
    exec {*}[tool xelab] -debug off -timescale 1ns/1ps -L unisims_ver -L secureip tb_dec_board glbl -s tb \
      >@ stdout 2>@ stderr
  }
  set log [file join $out sim.log]
  catch { exec {*}[tool xsim] tb -R -log $log >@ stdout 2>@ stderr }
  set fh [open $log r]; set s [read $fh]; close $fh
  if {[regexp {PASS: stand-alone self-test green} $s]} { puts "RESULT xsim $cfgname $simmode: PASS" } \
  else { puts "RESULT xsim $cfgname $simmode: FAIL (see $log)" }
}
