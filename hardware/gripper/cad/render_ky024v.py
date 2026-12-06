"""Image of the KY-024 sensor jaw (real board model) -> out/render_ky024v.png"""
import subprocess
import numpy as np, trimesh
import elgrip_pla_ky024v as K

E = K.E
A, O = E.ASSETS, E.OUT
FX, CY, MZ = E.FACE_X, E.CUT_Y, E.MID_Z
r1 = trimesh.load(A / "Gripper_Jaw_01_v1_1.stl", process=False); r2 = trimesh.load(A / "Gripper_Jaw_02_v1_1.stl", process=False)
M, _, _ = trimesh.registration.procrustes(r1.triangles.reshape(-1, 3), r2.triangles.reshape(-1, 3), reflection=False, scale=False)
base, gear, servo = (trimesh.load(A / f) for f in ("Gripper_Base_v1_1.stl", "Gripper_Gear_v1_1.stl", "ST3215_8_v1_1.stl"))
jaw = trimesh.load(O / "A_onepiece_jaw_PLA_soft_ky024v_global.stl")
lid = trimesh.load(O / "A_ky024v_lid_global.stl")
plain = trimesh.load(O / "A_onepiece_jaw_PLA_soft_global.stl")
brd = {k: K.to_g(v) for k, v in K.board_local().items()}
AX = np.array([-0.999697, 0.0173, 0.017525])
SZ = (K.S_Z[0] + K.S_Z[1]) / 2                       # sensor centre across the jaw (local z)

GREEN, PALE, DARK, LIDC = (90, 170, 110), (160, 200, 172), (70, 75, 88), (240, 170, 60)
COL = {"pcb": (25, 110, 70), "trimmer": (40, 90, 200), "sensor": (220, 40, 40), "header": (45, 45, 45), "other": (175, 175, 175)}


def render(parts, view, up, w, h, scale, center):
    view = np.array(view, float); view /= np.linalg.norm(view); up = np.array(up, float)
    right = np.cross(up, view); right /= np.linalg.norm(right); up = np.cross(view, right)
    light = 0.6 * view + 0.5 * up + 0.3 * right; light /= np.linalg.norm(light)
    polys = []
    for m, col, op, top in parts:
        nrm = m.face_normals; vis = nrm @ view > 0 if op == 1.0 else np.ones(len(nrm), bool)
        for t, nn in zip(m.triangles[vis], nrm[vis]):
            s = 0.35 + 0.65 * abs(nn @ light)
            polys.append(((t @ view).mean() + top, t, tuple(int(min(255, c * s)) for c in col), op))
    polys.sort(key=lambda p: p[0]); out = []
    for _, t, c, op in polys:
        p = t - center; xs = w / 2 + scale * (p @ right); ys = h / 2 - scale * (p @ up)
        st = f'stroke="rgb{c}" stroke-width="0.3"' if op == 1.0 else 'stroke="none"'
        out.append(f'<polygon points="{" ".join(f"{x:.1f},{y:.1f}" for x, y in zip(xs, ys))}" fill="rgb{c}" fill-opacity="{op}" {st}/>')
    return out


at = lambda m, d: m.copy().apply_translation(AX * d)


def scene(d, mode):
    oj = plain.copy().apply_transform(M).apply_translation(-AX * d)
    bparts = [(at(m, d), COL[k], 1.0, 2e3 if (k == "sensor" and mode == "face") else 0) for k, m in brd.items()]
    if mode == "open":
        return ([(base, DARK, 1.0, 0), (gear, (120, 125, 135), 1.0, 0), (servo, (40, 40, 45), 1.0, 0), (oj, PALE, 1.0, 0)]
                + bparts + [(at(jaw, d), GREEN, 0.30, 1e3), (at(lid, d), LIDC, 0.35, 1.1e3)])
    if mode == "cut":
        z = MZ + SZ
        sl = lambda m: m.slice_plane([0, 0, z], [0, 0, -1], cap=True)
        items = [(sl(at(jaw, d)), GREEN, 1.0, 0), (sl(oj), PALE, 1.0, 0), (sl(at(lid, d)), LIDC, 1.0, 0)]
        for k, m in brd.items():
            mm = at(m, d)
            if mm.bounds[0, 2] < z:
                try:
                    cap = k in ("sensor", "pcb")
                    items.append((mm.slice_plane([0, 0, z], [0, 0, -1], cap=cap), COL[k], 1.0, 5e3 if k == "sensor" else 0))
                except Exception:
                    pass
        return items
    if mode == "side":
        return [(at(jaw, d), GREEN, 1.0, 0), (at(lid, d), LIDC, 1.0, 0)] + [(at(m, d), COL[k], 1.0, 0) for k, m in brd.items()]
    return [(at(jaw, d), GREEN, 1.0, 0), (at(brd["sensor"], d), COL["sensor"], 1.0, 2e3)]


W, H, PH = 1900, 1000, 830
pw = (W - 60 - 60) // 4
svg = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" font-family="Helvetica,Arial">', f'<rect width="{W}" height="{H}" fill="#fafafa"/>',
       '<text x="30" y="42" font-size="25" font-weight="bold" fill="#222">KY-024 turned 90 deg: board ALONG the finger, AH49E near the TIP (unmodified board, model g1-KY-024 v6)</text>',
       '<text x="30" y="68" font-size="15" fill="#555">AH49E (red) bent into a face window near the fingertip, 0.35 mm proud: touches the other jaw when the gripper closes. Header pins point up into a pocket in the rigid part.</text>',
       '<text x="30" y="90" font-size="15" fill="#555">4 wires SOLDERED to the pins leave through a 9.2 x 4 mm hole in the sliding lid (orange). Fit check: PASS (base, gear, servo, other jaw, travel 0-23 mm).</text>']
SZ = 1.5        # section plane: through the sensor and the trimmer
panels = [("Open gripper (jaw see-through)", scene(8.0, "open"), (-0.45, 0.35, 0.82), 4.0, np.array([12.0, 333.0, 220.0]),
           ["Board runs down the middle of the finger;", "the middle band is now a closed box,", "Fin Ray strips stay on both sides."]),
          ("Closed: section through the AH49E", scene(23.5, "cut"), (0, 0, 1), 7.6, np.array([20.0, 340.0, MZ + SZ]),
           ["Sensor (red) in the face window near the tip,", "touching the other jaw (pale) when closed.", "Pins (black) end in the pocket at the top."]),
          ("Gripping face (seen from the other jaw)", scene(0.0, "face"), (-1, 0.0, 0.25), 6.2, np.array([FX, CY + 26, MZ]),
           ["AH49E centred, near the fingertip.", "One tooth interrupted over 4.4 mm;", "all other teeth unchanged."]),
          ("Back: lid + wire hole", scene(0.0, "side"), (1.0, 0.15, 0.35), 6.5, np.array([FX + 15.0, CY + 21.0, MZ]),
           ["Lid slides in from the tip end under 2 lips.", "4 soldered wires exit the 9.2 x 4 mm hole", "near the top, then run up the jaw."])]
for i, (title, items, view, sc, ctr, notes) in enumerate(panels):
    x0 = 30 + i * (pw + 20)
    svg.append(f'<defs><clipPath id="c{i}"><rect width="{pw}" height="{PH}" rx="12"/></clipPath></defs>'
               f'<g transform="translate({x0},110)"><rect width="{pw}" height="{PH}" rx="12" fill="#fff" stroke="#ddd"/><g clip-path="url(#c{i})">')
    svg += render(items, view, (0, -1, 0), pw, PH, sc, ctr)
    svg.append(f'</g><rect width="{pw}" height="40" fill="#fff" opacity="0.92"/><text x="16" y="28" font-size="15" font-weight="bold" fill="#2e7d4f">{title}</text>')
    for k, t in enumerate(notes):
        svg.append(f'<text x="16" y="{PH - 70 + 20 * k}" font-size="14" fill="#333">{t}</text>')
    svg.append('</g>')
svg.append('</svg>')
(O / "render_ky024v.svg").write_text("\n".join(svg))
subprocess.run(["google-chrome", "--headless=new", "--disable-gpu", f"--window-size={W},{H}", f"--screenshot={O / 'render_ky024v.png'}",
                f"file://{O / 'render_ky024v.svg'}"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=120)
print("ok", O / "render_ky024v.png")
