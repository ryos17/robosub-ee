"""Send one line to a Daisy while draining its stream; print any cfg: replies.
usage: cmd_probe.py <port> "<line>" [listen_s]"""
import sys, time, serial
port, line = sys.argv[1], sys.argv[2]
listen = float(sys.argv[3]) if len(sys.argv) > 3 else 2.0
s = serial.Serial(port, 115200, timeout=0.05)
t0 = time.time(); n = 0
while time.time() - t0 < 1.0:            # drain stale stream first
    n += len(s.read(65536))
s.write((line + "\n").encode()); s.flush()
buf = bytearray(); t1 = time.time()
while time.time() - t1 < listen:
    b = s.read(65536); n += len(b); buf += b
s.close()
replies = [l for l in buf.split(b"\n") if b"cfg:" in l]
print(f"read {n} bytes; replies: {[r[r.find(b'cfg:'):].decode(errors='replace').strip() for r in replies]}")
