"""
ElRobot compact jaw: ALL-PLA version (no TPU available).

Same stock interface as cad/elgrip_jaw.py (option 2): the stock jaw's rack + carriage are kept exactly
import os
from Gripper_Jaw_01_v1_1.stl (cut at y = 318.5, just outside the base), so it fits the existing base,
gear and motor 8. What changes for PLA:
  * Fin Ray flanks and crossbeams are THIN (0.7-0.9 mm) because PLA is ~100x stiffer than TPU 95A.
  * The fingernail is printed as part of the Fin Ray (same material): no slot, no M2 screw.
  * Two build styles are exported:
      A) ONE-PIECE jaw: rack + carriage + root + Fin Ray + nail in a single PLA print (no screws at all).
      B) TWO-PIECE: rigid PLA jaw (best orientation) + PLA Fin Ray-with-nail, joined by 2x M3 + heat-set inserts.
  * Two stiffness variants of the Fin Ray (FLANK in VARIANTS): print both, keep the one that grips best.

Print rule for any PLA Fin Ray: profile FLAT on the bed (layers parallel to the bending plane).
Bending across layers would split the layers.

ESTIMATES: flexure thickness, length and height are starting values. PLA can crack or creep if bent hard
and often. Print spares, and keep grip forces low (motor 8 torque cap).

Run: ~/KIT/cad/.venv/bin/python ~/KIT/cad_pla/elgrip_pla.py
"""
from pathlib import Path
import numpy as np
import cadquery as cq
import trimesh
from OCP.StlAPI import StlAPI_Reader
from OCP.TopoDS import TopoDS_Shape, TopoDS
from OCP.BRepBuilderAPI import BRepBuilderAPI_Sewing, BRepBuilderAPI_MakeSolid

HERE = Path(__file__).resolve().parent
ASSETS = Path(os.environ.get("NORMA_CORE", HERE.parent / "norma-core")) / "hardware/elrobot/simulation/assets"  # stock ElRobot gripper meshes
STOCK = ASSETS / "Gripper_Jaw_01_v1_1.stl"
OUT = HERE / "out"
OUT.mkdir(exist_ok=True)

# ---------------- stock geometry (measured from the STL) ----------------
CUT_Y, FACE_X, BACK_X, MID_Z, STOCK_TIP_Y, BASE_END_Y = 318.5, 29.2, 43.0, 220.0, 362.6, 316.3

# ---------------- PLA design parameters (estimates, tune by test) ----------------
ROOT_LEN = 7.5
ROOT_DEPTH = BACK_X - FACE_X          # 13.8
ROOT_H = 56.0
INSERT_D, INSERT_DEPTH, CLEAR_D, SCREW_Z = 4.2, 6.0, 3.4, 24.0   # two-piece only
FLANGE_T = 3.0                        # two-piece only

FR_LEN = 38.0          # Fin Ray length (Y)
FR_DEPTH = 13.8        # depth at root (X)
FR_H = 36.0            # height (Z): a bit lower than the TPU version -> softer
FR_TIP_W = 5.0
TIP_BLOCK = 5.0
BEAM_PITCH = 6.5
RIB_H, RIB_W, RIB_PITCH = 0.8, 1.0, 3.0   # separate teeth: add grip without stiffening the flank much
NAIL_T, NAIL_OUT, NAIL_W = 1.6, 8.0, 28.0

VARIANTS = {"soft": (0.7, 0.6), "medium": (0.9, 0.8)}   # name: (flank, crossbeam) thickness in mm


def box(x0, x1, y0, y1, z0, z1):
    return cq.Workplane("XY").box(x1 - x0, y1 - y0, z1 - z0, centered=False).translate((x0, y0, z0))


def cyl_y(x, y0, z, d, length):
    return cq.Workplane("XZ", origin=(x, y0, z)).circle(d / 2).extrude(-length)


def to_global(wp):
    """local design frame (X toward the other jaw, Y away from base, Z height) -> stock STL frame."""
    return wp.mirror("YZ").translate((FACE_X, CUT_Y, MID_Z))


def load_stock():
    shp = TopoDS_Shape()
    StlAPI_Reader().Read(shp, str(STOCK))
    sew = BRepBuilderAPI_Sewing(1e-3); sew.Add(shp); sew.Perform()
    return cq.Workplane("XY").add(cq.Solid(BRepBuilderAPI_MakeSolid(TopoDS.Shell_s(sew.SewedShape())).Solid()))


def rigid_jaw(with_inserts):
    keep = load_stock().intersect(box(-100, 100, 250, CUT_Y, 150, 300))
    root = box(-ROOT_DEPTH, 0, -1.0, ROOT_LEN, -ROOT_H / 2, ROOT_H / 2)
    if with_inserts:
        for z in (-SCREW_Z, SCREW_Z):
            root = root.cut(cyl_y(-ROOT_DEPTH / 2, ROOT_LEN - INSERT_DEPTH, z, INSERT_D, INSERT_DEPTH + 1))
    return keep.union(to_global(root))


def finray_with_nail(y0, flank, beam, flange):
    """Fin Ray starting at local y0 (+ optional bolt flange) with the nail fused to its tip."""
    parts = []
    y_fr0 = y0 + (FLANGE_T if flange else 0.0)
    if flange:
        f = box(-ROOT_DEPTH, 0, y0, y_fr0, -ROOT_H / 2, ROOT_H / 2)
        for z in (-SCREW_Z, SCREW_Z):
            f = f.cut(cyl_y(-ROOT_DEPTH / 2, y0 - 1, z, CLEAR_D, FLANGE_T + 2))
        parts.append(f)
    y_tip = y_fr0 + FR_LEN
    z0 = -FR_H / 2
    outline = [(-FR_DEPTH, y_fr0), (0, y_fr0), (0, y_tip), (-FR_TIP_W, y_tip)]
    tri = cq.Workplane("XY", origin=(0, 0, z0)).polyline(outline).close().extrude(FR_H)
    inner = (cq.Workplane("XY", origin=(0, 0, z0 - 1)).polyline(outline).close()
             .offset2D(-flank, kind="intersection").extrude(FR_H + 2))
    inner = inner.cut(box(-100, 100, y_tip - TIP_BLOCK, y_tip + 1, z0 - 2, z0 + FR_H + 2))
    inner = inner.cut(box(-100, 100, y_fr0 - 1, y_fr0 + flank, z0 - 2, z0 + FR_H + 2))   # root wall
    body = tri.cut(inner)
    y = y_fr0 + BEAM_PITCH
    while y < y_tip - TIP_BLOCK - beam - 1:
        body = body.union(box(-FR_DEPTH - 1, 0, y, y + beam, z0, z0 + FR_H).intersect(tri))
        y += BEAM_PITCH
    y = y_fr0 + 2.0
    while y + RIB_W < y_tip - 1.0:
        body = body.union(box(-0.01, RIB_H, y, y + RIB_W, z0, z0 + FR_H))
        y += RIB_PITCH
    # fused nail: blade flush with the rib tops, overlapping the tip block by 1 mm
    nail = box(RIB_H - NAIL_T, RIB_H, y_tip - 1.0, y_tip + NAIL_OUT, -NAIL_W / 2, NAIL_W / 2)
    nail = nail.union(box(-FR_TIP_W, RIB_H, y_tip - 1.0, y_tip + 1.0, -NAIL_W / 2, NAIL_W / 2))
    nail = nail.edges(cq.selectors.NearestToPointSelector((RIB_H - NAIL_T, y_tip + NAIL_OUT, 0))).chamfer(NAIL_T * 0.7)
    body = body.union(nail)
    for p in parts:
        body = body.union(p)
    return body, y_tip + NAIL_OUT


def export(wp, name):
    cq.exporters.export(wp, str(OUT / f"{name}.step"))
    cq.exporters.export(wp, str(OUT / f"{name}.stl"), tolerance=0.02, angularTolerance=0.1)


def tm(name):
    return trimesh.load(OUT / f"{name}.stl")


def overhang_best(m, prefer_axes=None):
    cands = {"+x down": ([0, 1, 0], np.pi / 2), "-x down": ([0, 1, 0], -np.pi / 2),
             "+y down": ([1, 0, 0], -np.pi / 2), "-y down": ([1, 0, 0], np.pi / 2),
             "+z down": ([1, 0, 0], np.pi), "-z down": ([1, 0, 0], 0.0)}
    res = []
    for n, (ax, ang) in cands.items():
        if prefer_axes and n not in prefer_axes:
            continue
        r = m.copy().apply_transform(trimesh.transformations.rotation_matrix(ang, ax))
        zc = r.face_normals[:, 2]
        bed = r.triangles_center[:, 2] < r.bounds[0, 2] + 0.2
        oh = r.area_faces[(zc < -0.7071) & ~bed].sum()
        res.append((oh - 0.5 * r.area_faces[bed & (zc < -0.99)].sum(), n, oh, r))
    res.sort(key=lambda t: t[0])
    _, n, oh, r = res[0]
    r.apply_translation(-r.bounds[0])
    return n, oh, r


if __name__ == "__main__":
    print("building rigid jaws ...")
    jaw_two = rigid_jaw(with_inserts=True)
    jaw_one = rigid_jaw(with_inserts=False)
    export(jaw_two, "B_jaw_PLA_global")
    tips = {}
    for v, (flank, beam) in VARIANTS.items():
        fr2, tip = finray_with_nail(ROOT_LEN, flank, beam, flange=True)
        export(to_global(fr2), f"B_finray_nail_PLA_{v}_global")
        fr1, _ = finray_with_nail(ROOT_LEN, flank, beam, flange=False)
        one = jaw_one.union(to_global(fr1))
        export(one, f"A_onepiece_jaw_PLA_{v}_global")
        tips[v] = tip
        print(f"  {v}: flank {flank} mm, beams {beam} mm  valid={one.val().isValid()}")

    # ---------------- fit check vs stock base / gear / servo over the travel ----------------
    s1 = trimesh.load(ASSETS / "Gripper_Jaw_01_v1_1.stl")
    s1r = trimesh.load(ASSETS / "Gripper_Jaw_01_v1_1.stl", process=False)
    s2r = trimesh.load(ASSETS / "Gripper_Jaw_02_v1_1.stl", process=False)
    s2 = trimesh.load(ASSETS / "Gripper_Jaw_02_v1_1.stl")
    M, _, _ = trimesh.registration.procrustes(s1r.triangles.reshape(-1, 3), s2r.triangles.reshape(-1, 3),
                                              reflection=False, scale=False)
    base, gear, servo = (trimesh.load(ASSETS / f) for f in
                         ("Gripper_Base_v1_1.stl", "Gripper_Gear_v1_1.stl", "ST3215_8_v1_1.stl"))
    AX = np.array([-0.999697, 0.0173, 0.017525])
    iv = lambda a, b: a.intersection(b).volume
    print("\nFIT CHECK one-piece PLA jaw vs stock jaw (overlap mm3 with base+gear+servo; must be equal)")
    ok = True
    for v in VARIANTS:
        a = tm(f"A_onepiece_jaw_PLA_{v}_global"); b = a.copy().apply_transform(M)
        assert a.is_watertight
        for d in (0, 8, 16, 23):
            st = sum(iv(s1.copy().apply_translation(AX * d), f) + iv(s2.copy().apply_translation(-AX * d), f)
                     for f in (base, gear, servo))
            nw = sum(iv(a.copy().apply_translation(AX * d), f) + iv(b.copy().apply_translation(-AX * d), f)
                     for f in (base, gear, servo))
            ok &= abs(st - nw) < 0.5
            print(f"  {v:6s} travel {d:2d} mm: stock {st:6.1f}  new {nw:6.1f}")
        for d in np.arange(22.0, 25.6, 0.25):
            if iv(a.copy().apply_translation(AX * d), b.copy().apply_translation(-AX * d)) > 0.5:
                print(f"  {v}: fingers meet at ~{d:.2f} mm travel per jaw (stock 25.5) -> re-calibrate motor 8")
                break
    fr = tm("B_finray_nail_PLA_soft_global"); jb = tm("B_jaw_PLA_global")
    print("  two-piece finray vs jaw overlap %.2f mm3, vs base/gear/servo %.2f mm3" %
          (iv(fr, jb), sum(iv(fr, f) for f in (base, gear, servo))))
    print("RESULT:", "PASS (fits the existing base, gear and motor 8 exactly like the stock jaw)" if ok else "CHECK")

    # ---------------- print-oriented files ----------------
    print("\nPRINT ORIENTATION")
    for v in VARIANTS:
        # one-piece: Fin Ray profile must lie flat -> only z-axis orientations allowed
        n, oh, r = overhang_best(tm(f"A_onepiece_jaw_PLA_{v}_global"), prefer_axes=("+z down", "-z down"))
        r.export(OUT / f"PRINT_A_onepiece_jaw_PLA_{v}.stl")
        print(f"  A one-piece {v}: {n} (Fin Ray flat), overhang needing support {oh:.0f} mm2")
        n, oh, r = overhang_best(tm(f"B_finray_nail_PLA_{v}_global"), prefer_axes=("+z down", "-z down"))
        r.export(OUT / f"PRINT_B_finray_nail_PLA_{v}.stl")
        print(f"  B finray+nail {v}: {n} (flat), overhang {oh:.0f} mm2")
    n, oh, r = overhang_best(jb)
    r.export(OUT / "PRINT_B_jaw_PLA.stl")
    print(f"  B rigid jaw: {n}, overhang {oh:.0f} mm2")

    tip = list(tips.values())[0]
    print(f"\nTool tip y {CUT_Y + tip:.1f} (stock {STOCK_TIP_Y}) -> TCP delta {CUT_Y + tip - STOCK_TIP_Y:+.1f} mm; "
          f"length below base {CUT_Y + tip - BASE_END_Y:.1f} mm; opening ~{51 - 2 * RIB_H:.1f} mm")
