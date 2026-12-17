# ---------------------------------------------------------------------------------------------------------------
# MicroBlaze V hardware of the H3 baselines (V3: b1 cache + timer interrupt, b2 neither) on the Nexys A7-100T.
# Not runnable on the ARM Mac: prepared there, run on Windows with Vivado 2024.1 or later (MicroBlaze V).
#
#   vivado -mode batch -nojournal -source mbv/vivado_mbv.tcl -tclargs <b1|b2> [MHz]      (from the package root)
#
#   b1  MicroBlaze V (RV32IM), 8 KB instruction and data caches over a 128 KB AXI BRAM at 0x80000000 (the image),
#       8 KB local memory, AXI Timer 0 -> processor interrupt (1 ms tick)
#   b2  MicroBlaze V (RV32IM), 128 KB local-memory (LMB) BRAM at 0 (the image), no cache, no interrupt
#   both: AXI Timer 1 free-running cycle counter (the decision latency), AXI GPIO -> LED[15:0], LED16 RGB,
#         MDM debug (the image is downloaded and read back with xsdb_mbv_run.tcl), clock from the MMCM at MHz.
# Fixed addresses (sw/mbv/mbv_platform.h): GPIO 0x40000000, timer 0x41C00000.
# Output: out/mbv_<cfg>/ mbv_<cfg>.bit, mbv_<cfg>.xsa, utilization.rpt, timing.rpt, power.rpt, cpu_config.txt,
#         result.json.  The processor parameters actually set are written to cpu_config.txt; if a property name
#         differs in the installed Vivado version the script stops with its name (fix it in setp_list below).
# ---------------------------------------------------------------------------------------------------------------
set PACK [file normalize [file join [file dirname [info script]] ..]]
if {[llength $argv] < 1} { error "usage: -tclargs <b1|b2> \[MHz\]" }
set cfg [lindex $argv 0]
set mhz [expr {[llength $argv] > 1 ? [lindex $argv 1] : 100}]
if {$cfg ne "b1" && $cfg ne "b2"} { error "config must be b1 or b2" }
set part xc7a100tcsg324-1
set out  [file join $PACK out mbv_$cfg]
file mkdir $out
create_project -force mbv_$cfg [file join $out proj] -part $part
create_bd_design mbv

proc setp {cell plist} {
  foreach {k v} $plist {
    if {[catch {set_property CONFIG.$k $v $cell} e]} { error "MicroBlaze V property CONFIG.$k: $e" }
  }
}

# ---- clock and reset
create_bd_port -dir I -type clk -freq_hz 100000000 CLK100MHZ
create_bd_port -dir I -type rst CPU_RESETN
set_property CONFIG.POLARITY ACTIVE_LOW [get_bd_ports CPU_RESETN]
set clk [create_bd_cell -type ip -vlnv xilinx.com:ip:clk_wiz:6.0 clk_wiz_0]
set_property -dict [list CONFIG.PRIM_IN_FREQ 100.000 CONFIG.CLKOUT1_REQUESTED_OUT_FREQ $mhz \
                         CONFIG.USE_LOCKED true CONFIG.USE_RESET false] $clk
connect_bd_net [get_bd_ports CLK100MHZ] [get_bd_pins clk_wiz_0/clk_in1]

# ---- processor, local memory, debug, reset (block automation)
set cpu [create_bd_cell -type ip -vlnv xilinx.com:ip:microblaze_riscv:1.0 microblaze_riscv_0]
set cache [expr {$cfg eq "b1" ? "8KB" : "None"}]
set lmem  [expr {$cfg eq "b1" ? "8KB" : "128KB"}]
apply_bd_automation -rule xilinx.com:bd_rule:microblaze_riscv \
  -config [list axi_intc 0 axi_periph Enabled cache $cache clk /clk_wiz_0/clk_out1 debug_module {Debug Only} \
                ecc None local_mem $lmem preset None] $cpu
setp $cpu {C_USE_MULDIV 1}                               ;# M extension (the image is rv32im)
if {$cfg eq "b1"} { setp $cpu {C_USE_INTERRUPT 1} }
set rst [get_bd_cells -filter {VLNV =~ "*proc_sys_reset*"}]
connect_bd_net [get_bd_ports CPU_RESETN] [get_bd_pins $rst/ext_reset_in]
connect_bd_net [get_bd_pins clk_wiz_0/locked] [get_bd_pins $rst/dcm_locked]

# ---- peripherals
set tmr  [create_bd_cell -type ip -vlnv xilinx.com:ip:axi_timer:2.0 axi_timer_0]
set gpio [create_bd_cell -type ip -vlnv xilinx.com:ip:axi_gpio:2.0 axi_gpio_0]
set_property -dict [list CONFIG.C_GPIO_WIDTH 16 CONFIG.C_ALL_OUTPUTS 1 CONFIG.C_IS_DUAL 1 \
                         CONFIG.C_GPIO2_WIDTH 3 CONFIG.C_ALL_OUTPUTS_2 1] $gpio
foreach s {axi_timer_0/S_AXI axi_gpio_0/S_AXI} {
  apply_bd_automation -rule xilinx.com:bd_rule:axi4 \
    -config {Clk_master {Auto} Clk_slave {Auto} Clk_xbar {Auto} Master {/microblaze_riscv_0 (Periph)} Slave {Auto} \
             intc_ip {Auto} master_apm {0}} [get_bd_intf_pins $s]
}
create_bd_port -dir O -from 15 -to 0 LED
create_bd_port -dir O -from 2 -to 0 LED16
connect_bd_net [get_bd_pins axi_gpio_0/gpio_io_o]  [get_bd_ports LED]
connect_bd_net [get_bd_pins axi_gpio_0/gpio2_io_o] [get_bd_ports LED16]
if {$cfg eq "b1"} {
  connect_bd_net [get_bd_pins axi_timer_0/interrupt] [get_bd_pins microblaze_riscv_0/Interrupt]
  set bc [create_bd_cell -type ip -vlnv xilinx.com:ip:axi_bram_ctrl:4.1 axi_bram_ctrl_0]
  set_property CONFIG.SINGLE_PORT_BRAM 1 $bc
  apply_bd_automation -rule xilinx.com:bd_rule:bram_cntlr -config {BRAM "Auto"} [get_bd_intf_pins axi_bram_ctrl_0/BRAM_PORTA]
  apply_bd_automation -rule xilinx.com:bd_rule:axi4 \
    -config {Clk_master {Auto} Clk_slave {Auto} Clk_xbar {Auto} Master {/microblaze_riscv_0 (Cached)} Slave {Auto} \
             intc_ip {Auto} master_apm {0}} [get_bd_intf_pins axi_bram_ctrl_0/S_AXI]
}

# ---- addresses (fixed: the image is linked against them)
foreach {seg off rng} {axi_timer_0/S_AXI/Reg 0x41C00000 64K axi_gpio_0/S_AXI/Reg 0x40000000 64K} {
  assign_bd_address -offset $off -range $rng -target_address_space [get_bd_addr_spaces microblaze_riscv_0/Data] \
    [get_bd_addr_segs $seg] -force
}
if {$cfg eq "b1"} {
  foreach sp {Data Instruction} {
    assign_bd_address -offset 0x80000000 -range 128K -target_address_space [get_bd_addr_spaces microblaze_riscv_0/$sp] \
      [get_bd_addr_segs axi_bram_ctrl_0/S_AXI/Mem0] -force
  }
  setp $cpu {C_ICACHE_BASEADDR 0x0000000080000000 C_ICACHE_HIGHADDR 0x000000008001FFFF
             C_DCACHE_BASEADDR 0x0000000080000000 C_DCACHE_HIGHADDR 0x000000008001FFFF}
}
assign_bd_address
validate_bd_design
set fh [open [file join $out cpu_config.txt] w]
foreach p [lsort [list_property $cpu CONFIG.*]] { puts $fh "$p [get_property $p $cpu]" }
close $fh
save_bd_design

# ---- top, constraints, implementation
make_wrapper -files [get_files mbv.bd] -top
add_files -norecurse [glob [file join $out proj mbv_$cfg.gen sources_1 bd mbv hdl mbv_wrapper.v]]
add_files -norecurse [file join $PACK rtl mbv_top.sv]
add_files -fileset constrs_1 -norecurse [file join $PACK rtl nexys_a7.xdc]
set_property top mbv_top [current_fileset]
launch_runs synth_1 -jobs 4
wait_on_run synth_1
launch_runs impl_1 -to_step write_bitstream -jobs 4
wait_on_run impl_1
open_run impl_1
set_switching_activity -default_toggle_rate 12.5 -default_static_probability 0.5
report_utilization               -file [file join $out utilization.rpt]
report_timing_summary -max_paths 10 -file [file join $out timing.rpt]
report_power                     -file [file join $out power.rpt]
set wns [get_property SLACK [get_timing_paths -max_paths 1 -nworst 1 -setup]]
set bit [lindex [glob [file join $out proj mbv_$cfg.runs impl_1 *.bit]] 0]
file copy -force $bit [file join $out mbv_$cfg.bit]
write_hw_platform -fixed -include_bit -force [file join $out mbv_$cfg.xsa]
set ut [report_utilization -return_string]
set pw [report_power -return_string]
proc grab {re txt} { if {[regexp $re $txt -> v]} { return $v } ; return null }
set fh [open [file join $out result.json] w]
puts $fh "{\"config\": \"mbv_$cfg\", \"part\": \"$part\", \"vivado\": \"[version -short]\", \"clock_mhz\": $mhz,"
puts $fh " \"wns_ns\": $wns, \"met\": [expr {$wns >= 0 ? "true" : "false"}],"
puts $fh " \"lut\": [grab {\|\s*Slice LUTs\*?\s*\|\s*(\d+)} $ut], \"ff\": [grab {\|\s*Slice Registers\s*\|\s*(\d+)} $ut],"
puts $fh " \"bram_tiles\": [grab {\|\s*Block RAM Tile\s*\|\s*([\d.]+)} $ut], \"dsp\": [grab {\|\s*DSPs\s*\|\s*(\d+)} $ut],"
puts $fh " \"power_total_w\": [grab {Total On-Chip Power \(W\)\s*\|\s*([\d.]+)} $pw],"
puts $fh " \"power_dynamic_w\": [grab {Dynamic \(W\)\s*\|\s*([\d.]+)} $pw], \"power_mode\": \"vectorless 12.5 %\"}"
close $fh
puts "RESULT vivado mbv_$cfg: $mhz MHz WNS $wns ns -> [file join $out mbv_$cfg.bit]"
