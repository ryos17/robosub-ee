#!/usr/bin/env python3
"""Hold the vertical thrusters at a fixed level for a fixed time, then stop.

    thruster_hold.py <level> [minutes]      (default 10 minutes)

    level:  0db | -5db | -10db      calibrated SNR levels vs max speech
            off                     send the stop line once and exit
            <pwm>                   raw vertical PWM, 1180..1500

Calibration (2026-11-16 sub clock, max speaker volume, 4-channel mean SNR,
300 Hz-8 kHz): 1367 -> +0.1 dB, 1313 -> -5.6 dB, 1272 -> -10.7 dB.

The Teensy keeps the last PWM forever (no watchdog), so this script re-sends
the line once a second and ALWAYS sends the stop line on exit: normal end,
Ctrl-C, kill, or a hang-up. On the sub: copy to ~/RoboSub/thruster_hold.py and run with the whisper_ivc
env python (needs pyserial). Run it inside tmux so a tether drop does not cut
the run short:  tmux new -s cpu_thruster_hold '~/RoboSub/thruster_hold.py -5db'

Close any other serial monitor on the Teensy (e.g. VS Code) first: two
writers on one port interleave bytes and the Teensy can mis-parse a line.
"""
import signal
import sys
import time

import serial

PORT = "/dev/ttyACM_teensy"
BAUD = 9600
HORIZ = 1496                  # horizontal thrusters 0-3 at neutral trim
STOP = "1500 1500 1500 1500 1500 1500 1500 1500"
LEVELS = {"0db": 1367, "-5db": 1313, "-10db": 1272}


def line_for(pwm):
    return " ".join([str(HORIZ)] * 4 + [str(pwm)] * 4)


def main():
    if len(sys.argv) < 2:
        print(__doc__); sys.exit(2)
    arg = sys.argv[1].lower()
    minutes = float(sys.argv[2]) if len(sys.argv) > 2 else 10.0

    ser = serial.Serial(PORT, BAUD, timeout=0.1, write_timeout=1.0)

    def send(text):
        ser.write((text + "\n").encode()); ser.flush()

    if arg == "off":
        send(STOP); print("sent stop"); return

    pwm = LEVELS.get(arg)
    if pwm is None:
        pwm = int(arg)
        if not 1180 <= pwm <= 1500:
            sys.exit("pwm must be 1180..1500 (up = below 1500)")
    cmd = line_for(pwm)

    stopping = {"done": False}

    def stop(*_):
        if stopping["done"]:
            return
        stopping["done"] = True
        for _ in range(3):              # repeat: a single line can be lost
            try:
                send(STOP)
            except Exception:
                pass
            time.sleep(0.1)
        print(f"\n[{time.strftime('%H:%M:%S')}] STOP sent")

    def on_signal(sig, _frame):
        stop()
        sys.exit(1)

    for s in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
        signal.signal(s, on_signal)

    total = minutes * 60.0
    print(f"[{time.strftime('%H:%M:%S')}] level {arg} -> '{cmd}' for "
          f"{minutes:g} min. Ctrl-C stops.")
    t0 = time.time()
    try:
        while True:
            el = time.time() - t0
            if el >= total:
                break
            send(cmd)
            rem = total - el
            print(f"\r  running {int(el)//60:02d}:{int(el)%60:02d}   "
                  f"left {int(rem)//60:02d}:{int(rem)%60:02d}  ", end="", flush=True)
            time.sleep(1.0)
    finally:
        stop()
        ser.close()


if __name__ == "__main__":
    main()
