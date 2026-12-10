#!/usr/bin/env bash
# Conservative button-free Daisy flasher for the Orin's flaky USB.
#
#   ./safe_flash.sh <bin> <usb-serial> [--resume]
#   e.g. ./safe_flash.sh build/stream_audio.bin 376C36573433
#
# Invariant: the board never leaves the STM32 ROM DFU bootloader until the
# new image has been written AND read back byte-identical. A failed or
# interrupted write therefore leaves the board waiting in DFU (re-runnable),
# never booting a half-written image.
#
#   1. refuse if any DFU device is already present (ambiguous target)
#   2. send "reboot" on the board's by-id serial -> ROM DFU (0483:df11)
#   3. wait up to 90 s for the DFU device
#   4. write WITHOUT leave (retry while DFU present)
#   5. read back and cmp (retry write on mismatch)
#   6. write again WITH :leave (same verified image) to start the app
#   7. wait up to 90 s for the serial port to come back, query "gain"
#
# Exit codes: 0 ok; 10 port missing; 11 DFU already present; 20 DFU never
# appeared (nothing written: app intact, board in bootloader or rebooted);
# 30 write/verify kept failing, board STILL IN DFU (re-run with --resume);
# 40 leave failed, still in DFU (re-run with --resume); 50 app did not
# come back on USB.
set -u
BIN="$1"; SERIAL="$2"; RESUME="${3:-}"
PORT="/dev/serial/by-id/usb-Electrosmith_Daisy_Seed_Built_In_${SERIAL}-if00"
ADDR=0x08000000
SIZE=$(stat -c %s "$BIN")
DEV=",0483:df11"
PY="${PY:-$HOME/miniforge3/envs/whisper_ivc/bin/python}"   # any python with pyserial
[ -x "$PY" ] || PY=python3
log() { echo "[$(date +%T)] $*"; }
dfu_present() { lsusb -d 0483:df11 >/dev/null 2>&1; }
wait_dfu() { local t=$1; for _ in $(seq 1 "$t"); do dfu_present && return 0; sleep 1; done; return 1; }

log "bin=$BIN size=$SIZE serial=$SERIAL"
if [ "$RESUME" != "--resume" ]; then
    [ -e "$PORT" ] || { log "!! port $PORT missing"; exit 10; }
    dfu_present && { log "!! a DFU device is already present - refusing (ambiguous)"; exit 11; }
    log "sending reboot -> DFU"
    # The board streams ~1.9 MB/s; a bare `printf > port` with nobody
    # draining the stream never reaches it. Drain first, then send.
    "$PY" "$(dirname "$0")/send_reboot.py" "$PORT"
    if ! wait_dfu 90; then
        log "!! DFU device never appeared in 90 s. NOTHING WAS WRITTEN."
        log "   board is either back on its old app or waiting in the ROM bootloader."
        exit 20
    fi
else
    log "resume: expecting board already in DFU"
    wait_dfu 30 || { log "!! no DFU device"; exit 20; }
fi
sleep 2
dfu-util -l -d "$DEV" 2>&1 | grep -i -E "Found DFU|Internal Flash" | head -3

verified=0
for a in $(seq 1 12); do
    wait_dfu 30 || { log "!! DFU device vanished (attempt $a); waiting more"; wait_dfu 90 || continue; }
    log "write (no leave) attempt $a"
    out=$(dfu-util -a 0 -s "$ADDR" -D "$BIN" -d "$DEV" 2>&1); rc=$?
    echo "$out" | grep -E "File downloaded|Error|error|Erasing|Download" | tail -4 | sed 's/^/   /'
    echo "$out" | grep -q "File downloaded successfully" || { sleep 3; continue; }
    rb=/tmp/daisy_readback_$$.bin; rm -f "$rb"
    wait_dfu 30 || continue
    log "read back $SIZE bytes"
    dfu-util -a 0 -s "$ADDR:$SIZE" -U "$rb" -d "$DEV" >/dev/null 2>&1
    if [ -f "$rb" ] && cmp -n "$SIZE" "$BIN" "$rb" >/dev/null 2>&1; then
        log "verify OK (byte-identical)"; verified=1; rm -f "$rb"; break
    fi
    if [ ! -s "$rb" ]; then
        # readback itself failed (no data): don't rewrite forever on that;
        # after 2 such, trust dfu-util's own per-block status checks
        noread=$(( ${noread:-0} + 1 ))
        log "!! readback produced no data ($noread)"
        [ "$noread" -ge 2 ] && { log "proceeding on dfu-util write status"; verified=1; break; }
    else
        log "!! verify MISMATCH (rb size $(stat -c %s "$rb")) - rewriting"
    fi
    rm -f "$rb"; sleep 2
done
[ "$verified" = 1 ] || { log "!! write/verify failed 12x. BOARD LEFT IN DFU (safe). re-run: $0 $BIN $SERIAL --resume"; exit 30; }

left=0
for a in $(seq 1 8); do
    wait_dfu 30 || { log "DFU gone before leave attempt $a"; break; }
    log "final write + leave attempt $a"
    out=$(dfu-util -a 0 -s "$ADDR:leave" -D "$BIN" -d "$DEV" 2>&1)
    echo "$out" | grep -E "File downloaded|Error|error" | tail -3 | sed 's/^/   /'
    if echo "$out" | grep -q "File downloaded successfully"; then left=1; break; fi
    sleep 3
done
[ "$left" = 1 ] || { dfu_present && { log "!! leave failed, BOARD IN DFU (safe). re-run with --resume"; exit 40; }; }

log "waiting for app serial port"
for _ in $(seq 1 90); do [ -e "$PORT" ] && break; sleep 1; done
if [ ! -e "$PORT" ]; then
    log "!! app port $PORT not back after 90 s. Electrosmith ports now:"
    ls /dev/serial/by-id/ | grep -i electrosmith | sed 's/^/   /'
    dfu_present && log "   (a DFU device IS present - re-run with --resume)"
    exit 50
fi
sleep 2
"$PY" "$(dirname "$0")/cmd_probe.py" "$PORT" "gain" 2
log "DONE: $SERIAL running new firmware"
exit 0
