#!/usr/bin/env python3
"""Phase 2: clay limits in mV. One grip per target: close -> HOLD for --hold-s -> open, prints the force numbers.

    /usr/bin/python3 sensor/phase2.py 40 60 80        # one grip per target, pause between them
Needs grip_daemon.py --live running (start it with a high enough --set f_max_n=..., targets are capped at 0.9 x f_max).
After each grip: look at the clay. First visible mark -> that target is mV_MAX.
"""
import argparse, json, socket, time

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("targets", type=float, nargs="+")
ap.add_argument("--hold-s", type=float, default=3.0)
ap.add_argument("--pause-s", type=float, default=8.0, help="time between grips to inspect / reposition the clay")
a = ap.parse_args()

r = socket.socket(socket.AF_INET, socket.SOCK_DGRAM); r.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
r.bind(("127.0.0.1", 47012)); r.settimeout(0.5)
s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
send = lambda m: s.sendto(json.dumps(m).encode(), ("127.0.0.1", 47011))  # noqa: E731
send({"own": True})

def status():
    try:
        return json.loads(r.recv(4096))
    except socket.timeout:
        return None

rows = []
for i, tgt in enumerate(a.targets):
    if i:
        print(f"   ... {a.pause_s:.0f} s: check the clay for marks, put it back against the pad")
        time.sleep(a.pause_s)
    send({"target": tgt}); time.sleep(0.2)
    send({"intent": "close"}); t0 = time.time()
    hold_t = contact_t = None; peak = 0.0; hold = []; res = None; m = None; opened = False
    while time.time() - t0 < 40:
        m = status()
        if not m:
            continue
        t, st, F = time.time() - t0, m["state"], m["force_n"]
        if st in ("SQUEEZE", "HOLD"):
            peak = max(peak, F); contact_t = contact_t or t
        if st == "HOLD":
            hold_t = hold_t or t; hold.append((F, m["goal_norm"]))
        if not opened and ((hold_t and t - hold_t >= a.hold_s) or st in ("RELEASE", "FAULT", "IDLE")):
            res = m["result"] or m["fault"]; send({"intent": "open"}); opened = True; t_open = t
        if opened and t - t_open > 2.5:
            break
    send({"intent": "open"})
    f = [x[0] for x in hold]
    row = dict(target=m["f_target_n"] if m else tgt, result=res, contact_s=contact_t, hold_s=hold_t, peak=peak,
               hold_mean=sum(f) / len(f) if f else None, hold_max=max(f) if f else None,
               goal=hold[-1][1] if hold else None)
    rows.append(row)
    fmt = lambda v, p=1: "-" if v is None else f"{v:.{p}f}"  # noqa: E731
    print(f"target {row['target']:5.0f} mV | {str(res):11} | contact {fmt(row['contact_s'])} s  HOLD {fmt(row['hold_s'])} s | "
          f"hold mean {fmt(row['hold_mean'])}  max {fmt(row['hold_max'])}  peak {fmt(peak)} mV | goal {fmt(row['goal'], 3)}")

print("\nsummary")
for row in rows:
    print(f"  {row['target']:5.0f} mV  {str(row['result']):11}  peak {row['peak']:6.1f} mV")
