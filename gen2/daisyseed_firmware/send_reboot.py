"""Drain a Daisy's PCM stream, then send 'reboot' (-> STM DFU). usage: send_reboot.py <port>"""
import sys, time, serial
s = serial.Serial(sys.argv[1], 115200, timeout=0.05)
t0 = time.time()
while time.time() - t0 < 1.0:
    s.read(65536)
s.write(b"reboot\n"); s.flush()
try:
    t1 = time.time()
    while time.time() - t1 < 1.0:
        s.read(65536)
except Exception:
    pass                     # port vanishes as the board resets: expected
try:
    s.close()
except Exception:
    pass
print("reboot sent")
