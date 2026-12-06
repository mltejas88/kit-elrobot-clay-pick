"""
Soft PLA jaw with the UNMODIFIED KY-024 board turned 90 deg: board ALONG the finger, AH49E near the TIP.

Board model ref/KY-024_v6.stl (PCB 35 x 15 x 1.0, trimmer 11 mm, right-angle header, AH49E at the far end).
Local frame of elgrip_pla.py: x toward the other jaw (face x=0, tooth tops +0.8), y down the finger,
z across the jaw (finger z = -18..18).
  * board centred across the jaw (z -7.5..7.5), along y 6.1..41.1, component side facing back
  * AH49E bent ~1.6 mm past the board back into a window near the fingertip (y 41..44.2), 0.35 mm proud
    of the tooth tops -> touches the other jaw when closed
  * header pins point UP (toward the gripper base) and end inside a pocket in the rigid upper part (y ~0.6);
    4 wires are SOLDERED to the pins (no room for jumper plugs) and leave through a hole in the lid
  * the finger's middle band (z -10..10) becomes a closed box from the rigid part to the tip; the Fin Ray
    strips at |z| > 10, all teeth except one short interruption, the nail, rack and carriage are unchanged
  * lid slides in from the TIP end under two lips and stops at the top
Run: ~/KIT/cad/.venv/bin/python ~/KIT/cad_pla/elgrip_pla_ky024v.py
"""
import numpy as np
import trimesh
import elgrip_pla as E

REF = E.HERE / "ref" / "KY-024_v6.stl"
TAG = "ky024v"

# model (Xm, Ym, Zm) -> local:  x = -Ym + CX,  y = Xm + OY,  z = -Zm + OZ   (det -1, real board after L2G mirror)
CX, OY, OZ = -2.53, 21.51, -0.85
SENS_M = dict(x=(19.49, 22.69), z=(-2.93, 1.17))
SENS_T, PROUD, CLR = 1.50, 0.35, 0.15
TOP = E.RIB_H
S_X = (TOP + PROUD - SENS_T, TOP + PROUD)
S_Y = (SENS_M["x"][0] + OY, SENS_M["x"][1] + OY)                         # 41.00 .. 44.20
S_Z = tuple(sorted((-SENS_M["z"][0] + OZ, -SENS_M["z"][1] + OZ)))       # -2.02 .. 2.08

CAV = dict(x=(-14.35, -0.70), y=(0.0, 42.0), z=(-8.0, 8.0))           # board cavity (open at the back)
SPOCK = dict(x=(-4.0, -0.70), y=(40.0, 44.6), z=(-2.6, 2.6))           # legs + sensor pocket in the tip block
WIN = dict(x=(-0.75, TOP + 1.0), y=(S_Y[0] - CLR, S_Y[1] + CLR), z=(S_Z[0] - CLR, S_Z[1] + CLR))
OUT = dict(x=(-15.55, 0.0), y=(-1.0, 43.0), z=(-10.0, 10.0))           # box; y -1..0 = stop for the lid
SEAT = dict(x=(-15.65, -14.35), y=(0.0, 44.0), z=(-8.8, 8.8))          # lid groove, open at the tip end
LID = dict(x=(-15.55, -14.35), y=(0.1, 43.0), z=(-8.7, 8.7))
LIPS = [dict(x=(-16.35, -15.0), y=(-1.0, 43.0), z=(-10.0, -8.0)), dict(x=(-16.35, -15.0), y=(-1.0, 43.0), z=(8.0, 10.0))]
WIRE_HOLE = dict(x=(-16.5, -13.0), y=(0.6, 4.6), z=(-4.6, 4.6))        # 9.2 x 4 mm, behind the pin tips


def B(d):
    return E.box(d["x"][0], d["x"][1], d["y"][0], d["y"][1], d["z"][0], d["z"][1])


def finray_v():
    body, tip = E.finray_with_nail(E.ROOT_LEN, *E.VARIANTS["soft"], flange=False)
    for lp in LIPS:
        body = body.union(B(lp))
    return body.union(B(OUT))


def build_jaw():
    """cuts AFTER joining, so the pocket also goes through the rigid root block (pins end there)."""
    jaw = E.rigid_jaw(with_inserts=False).union(E.to_global(finray_v()))
    for c in (CAV, SPOCK, SEAT, WIN):
        jaw = jaw.cut(E.to_global(B(c)))
    return jaw


def lid_local():
    return B(LID).cut(B(WIRE_HOLE))


def board_local():
    m = trimesh.load(REF)
    T = np.array([[0, -1, 0, CX], [1, 0, 0, OY], [0, 0, -1, OZ], [0, 0, 0, 1.0]])
    out = {"pcb": [], "trimmer": [], "sensor": [], "header": [], "other": []}
    for p in m.split(only_watertight=False):
        e, b = p.extents, p.bounds
        if np.allclose(e, [3.2, 1.5, 4.1], atol=0.1):
            key = "sensor"; p = p.copy(); p.apply_translation([0, (CX - S_X[1]) - b[0, 1], 0])
        elif np.allclose(e, [35, 1, 15], atol=0.1):
            key = "pcb"
        elif e[1] > 10:
            key = "trimmer"
        elif b[0, 0] < -13:
            key = "header"
        else:
            key = "other"
        q = p.copy(); q.apply_transform(T); out[key].append(q)
    return {k: trimesh.util.concatenate(v) for k, v in out.items() if v}


L2G = np.array([[-1, 0, 0, E.FACE_X], [0, 1, 0, E.CUT_Y], [0, 0, 1, E.MID_Z], [0, 0, 0, 1.0]])


def to_g(m):
    m = m.copy(); m.apply_transform(L2G)
    if m.volume < 0:
        m.invert()
    return m


if __name__ == "__main__":
    import elgrip_pla_hall as H
    print("building soft jaw with KY-024 along the finger ...")
    jaw = build_jaw()
    print("  jaw valid:", jaw.val().isValid())
    E.export(jaw, f"A_onepiece_jaw_PLA_soft_{TAG}_global")
    E.export(E.to_global(lid_local()), f"A_{TAG}_lid_global")
    a = E.tm(f"A_onepiece_jaw_PLA_soft_{TAG}_global"); lidm = E.tm(f"A_{TAG}_lid_global")
    plain = E.tm("A_onepiece_jaw_PLA_soft_global")
    assert a.is_watertight and lidm.is_watertight
    brd = {k: to_g(v) for k, v in board_local().items()}
    allb = trimesh.util.concatenate(list(brd.values()))
    pts = allb.sample(80000)
    print(f"  board points inside jaw: {int(a.contains(pts).sum())}, inside lid: {int(lidm.contains(pts).sum())} (must be 0)")
    print(f"  lid inside jaw: {a.intersection(lidm).volume:.2f} mm3")
    for dy in (5, 15, 30, 45):   # lid slides out toward the tip (+y)
        l = lidm.copy().apply_translation([0, dy, 0])
        print(f"    lid slid out {dy:2d} mm: vs jaw {a.intersection(l).volume:.2f} mm3, board points {int(l.contains(pts).sum())}")

    A_ = E.ASSETS
    s1r = trimesh.load(A_ / "Gripper_Jaw_01_v1_1.stl", process=False); s2r = trimesh.load(A_ / "Gripper_Jaw_02_v1_1.stl", process=False)
    M, _, _ = trimesh.registration.procrustes(s1r.triangles.reshape(-1, 3), s2r.triangles.reshape(-1, 3), reflection=False, scale=False)
    base, gear, servo = (trimesh.load(A_ / f) for f in ("Gripper_Base_v1_1.stl", "Gripper_Gear_v1_1.stl", "ST3215_8_v1_1.stl"))
    AX = np.array([-0.999697, 0.0173, 0.017525])
    iv = lambda p, q: p.intersection(q).volume
    print("\nFIT CHECK (overlap mm3)")
    ok = True
    for d in (0, 8, 16, 23):
        oj = plain.copy().apply_transform(M).apply_translation(-AX * d)
        ref = sum(iv(plain.copy().apply_translation(AX * d), f) for f in (base, gear, servo))
        new = sum(iv(a.copy().apply_translation(AX * d), f) for f in (base, gear, servo))
        lv = sum(iv(lidm.copy().apply_translation(AX * d), f) for f in (base, gear, servo, oj))
        bh = sum(int(f.contains(allb.sample(20000) + AX * d).sum()) for f in (base, gear, servo, oj))
        ok &= abs(ref - new) < 0.5 and lv < 0.5 and bh == 0
        print(f"  travel {d:2d}: plain {ref:6.1f}  new jaw {new:6.1f}  lid {lv:4.2f}  board points hitting {bh}")
    meet = next(d for d in np.arange(22.0, 25.6, 0.05)
                if iv(a.copy().apply_translation(AX * d), plain.copy().apply_transform(M).apply_translation(-AX * d)) > 0.5)
    print(f"  fingers meet at ~{meet:.2f} mm travel per jaw")
    sens = brd["sensor"]
    for d in (meet - 0.4, meet - 0.2, meet - 0.05):
        f = sens.vertices[sens.vertices[:, 0] < sens.vertices[:, 0].min() + 1e-3].mean(0) + AX * d
        loc = plain.copy().apply_transform(M).apply_translation(-AX * d).ray.intersects_location([f], [[-1, 0, 0]])[0]
        print(f"  travel {d:.2f}: sensor face -> other jaw {((f[0] - loc[:, 0]).min() if len(loc) else float('nan')):+.2f} mm")
    print("RESULT:", "PASS" if ok else "CHECK")

    name, r = H.orient_like(a, plain)
    r.export(E.OUT / f"PRINT_A_onepiece_jaw_PLA_soft_{TAG}.stl")
    _, rp = H.orient_like(plain, plain)
    x2 = trimesh.util.concatenate([r, rp.copy().apply_translation([r.bounds[1, 0] + 10.0, 0, 0])])
    x2.export(E.OUT / f"PRINT_A_onepiece_jaw_PLA_soft_{TAG}_x2.stl")
    lr = lidm.copy(); lr.apply_transform(trimesh.transformations.rotation_matrix(-np.pi / 2, [0, 1, 0])); lr.apply_translation(-lr.bounds[0])
    lr.export(E.OUT / f"PRINT_{TAG}_lid.stl")
    plate = trimesh.util.concatenate([x2, lr.copy().apply_translation([0, x2.bounds[1, 1] + 10.0, 0])])
    plate.export(E.OUT / f"PRINT_{TAG}_plate_all.stl")
    print(f"\nPRINT ({name}):\n  out/PRINT_{TAG}_plate_all.stl  {plate.extents.round(1)} mm  (both jaws + lid)\n"
          f"  out/PRINT_A_onepiece_jaw_PLA_soft_{TAG}_x2.stl, PRINT_A_onepiece_jaw_PLA_soft_{TAG}.stl\n"
          f"  out/PRINT_{TAG}_lid.stl  lid {lr.extents.round(2)} mm, wire hole 9.2 x 4.0 mm")
