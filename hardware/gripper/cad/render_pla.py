"""Preview render (flat-shaded SVG -> PNG) of the all-PLA gripper."""
import numpy as np, trimesh
from pathlib import Path
H = Path(__file__).resolve().parent; A = H.parent / "norma-core/hardware/elrobot/simulation/assets"; O = H / "out"
r1 = trimesh.load(A / "Gripper_Jaw_01_v1_1.stl", process=False); r2 = trimesh.load(A / "Gripper_Jaw_02_v1_1.stl", process=False)
M, _, _ = trimesh.registration.procrustes(r1.triangles.reshape(-1, 3), r2.triangles.reshape(-1, 3), reflection=False, scale=False)
base, gear, servo = (trimesh.load(A / f) for f in ("Gripper_Base_v1_1.stl", "Gripper_Gear_v1_1.stl", "ST3215_8_v1_1.stl"))
one = trimesh.load(O / "A_onepiece_jaw_PLA_soft_global.stl")
fr = trimesh.load(O / "PRINT_B_finray_nail_PLA_soft.stl")

def render(parts, view, up, w, h, scale, center, dy=0):
    view = np.array(view, float); view /= np.linalg.norm(view); up = np.array(up, float)
    right = np.cross(up, view); right /= np.linalg.norm(right); up = np.cross(view, right)
    light = 0.6 * view + 0.5 * up + 0.3 * right; light /= np.linalg.norm(light)
    polys = []
    for m, col in parts:
        n = m.face_normals; vis = n @ view > 0
        for t, nn in zip(m.triangles[vis], n[vis]):
            s = 0.35 + 0.65 * max(0, nn @ light)
            polys.append(((t @ view).mean(), t, tuple(int(min(255, c * s)) for c in col)))
    polys.sort(key=lambda p: p[0]); out = []
    for _, t, c in polys:
        p = t - center; xs = w / 2 + scale * (p @ right); ys = h / 2 + dy - scale * (p @ up)
        out.append('<polygon points="%s" fill="rgb%s" stroke="rgb%s" stroke-width="0.4"/>' % (" ".join(f"{x:.1f},{y:.1f}" for x, y in zip(xs, ys)), c, c))
    return out

GREEN = (90, 170, 110)
svg = ['<svg xmlns="http://www.w3.org/2000/svg" width="1500" height="860" font-family="Helvetica,Arial">', '<rect width="1500" height="860" fill="#fafafa"/>',
       '<text x="30" y="45" font-size="26" font-weight="bold" fill="#222">All-PLA compact jaw (one-piece, soft variant): rendered from the CAD</text>',
       '<text x="30" y="72" font-size="15" fill="#555">Stock base, gear and motor 8 unchanged. Each jaw = stock rack + carriage + thin PLA Fin Ray + fused nail, one print, no screws.</text>']
svg.append('<g transform="translate(30,95)"><rect width="705" height="740" rx="12" fill="#fff" stroke="#ddd"/><text x="20" y="32" font-size="19" font-weight="bold" fill="#2e7d4f">Assembled on the stock gripper</text>')
svg += render([(base, (70, 75, 88)), (gear, (120, 125, 135)), (servo, (40, 40, 45)), (one, GREEN), (one.copy().apply_transform(M), GREEN)],
              (0.55, -0.45, 0.70), (0, -1, 0), 705, 740, 4.6, np.array([3.5, 325.0, 220.0]), 45)
svg.append('</g><g transform="translate(765,95)"><rect width="705" height="740" rx="12" fill="#fff" stroke="#ddd"/><text x="20" y="32" font-size="19" font-weight="bold" fill="#2e7d4f">Fin Ray + fused nail, as it lies on the print bed (top view)</text>')
c = fr.bounds.mean(axis=0)
svg += render([(fr, GREEN)], (0, 0, 1), (0, 1, 0), 705, 740, 9.0, c, 20)
svg.append('<text x="20" y="715" font-size="14" fill="#555">0.7 mm flanks, 0.6 mm crossbeams: they bend inside the layer plane (strong direction for PLA).</text></g></svg>')
(O / "render_pla.svg").write_text("\n".join(svg)); print("ok")
