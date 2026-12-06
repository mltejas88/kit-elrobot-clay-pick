# PLA one-piece jaw with KY-024 Hall sensor pocket

A replacement jaw for the stock ElRobot gripper. The whole jaw (rack + carriage + finger) prints in **one piece**,
slides onto the existing gripper base and is driven by the unchanged motor 8, gear and rack. No screws.

| Printed jaws mounted on the gripper | Stock ElRobot jaw (left) vs. printed jaw (right) |
|---|---|
| ![](images/printed_jaws_mounted_top.jpg) | ![](images/stock_vs_printed_jaw.jpg) |

| Side view on the arm (wrist camera below) | KY-024 sensor jaw (CAD render) |
|---|---|
| ![](images/printed_jaw_side_wrist_camera.jpg) | ![](images/render_jaw_ky024.png) |

## Design
- **Material: PLA.** PLA is about 100× stiffer than TPU, so this is **not a soft gripper**. The finger uses a
  **Fin Ray-style profile with thin flexures** (0.7 mm flanks / 0.6 mm beams) and printed teeth, which gives only a
  little compliance. A soft TPU version was designed, but not built.
- **Sensor jaw:** a complete, unmodified **KY-024 linear Hall sensor board** sits in a closed pocket **along the
  finger**. The AH49E sensor is bent into a window in the gripping face **near the fingertip** (~43–46 mm below the
  gripper base, 0.35 mm proud), so it touches the other jaw when the fingers meet. A sliding lid closes the pocket;
  the 4 wires (AO, G, +, DO) are soldered to the header pins and leave through the lid hole.
- **Second jaw:** the same jaw without the sensor ("plain").
- **Fit (checked in CAD):** overlaps the stock base, gear and servo exactly like the stock jaw at travel 0/8/16/23 mm.
  The fingers meet at ~23.75 mm travel per jaw (stock 25.5), so **recalibrate motor 8** after fitting.
  Opening ≈ 49.4 mm. The sensor pocket makes the middle of the sensor finger stiff.

## Files
In the original CAD output, "soft" meant the **thin-flexure variant** (vs. "medium" = 0.9 / 0.8 mm), not a soft
material. The files were renamed here to avoid confusion:

| File in this repo | Original name | What |
|---|---|---|
| `stl/print_plate_all.stl` | `PRINT_ky024v_plate_all.stl` | **print this:** both jaws + lid on one plate (110.6 × 120.7 × 63.2 mm) |
| `stl/print_jaws_ky024_plus_plain.stl` | `PRINT_A_onepiece_jaw_PLA_soft_ky024v_x2.stl` | sensor jaw + plain jaw |
| `stl/print_jaw_PLA_thinflex_ky024.stl` | `PRINT_A_onepiece_jaw_PLA_soft_ky024v.stl` | sensor jaw only |
| `stl/print_jaw_PLA_thinflex_plain.stl` | `PRINT_A_onepiece_jaw_PLA_soft.stl` | plain jaw only |
| `stl/print_ky024_lid.stl` | `PRINT_ky024v_lid.stl` | sliding lid 42.9 × 17.4 × 1.2 mm with wire hole |
| `step/*_assembled.step` | `*_global.step` | the parts in their assembled position (for FreeCAD / Fusion / Onshape) |
| `cad/elgrip_pla.py`, `cad/elgrip_pla_ky024v.py` | | parametric source (CadQuery) |
| `cad/render_*.py` | | render scripts for the CAD images |

## Printing
- PLA, 0.2 mm layers. **The finger profile lies flat on the bed** so the flexures bend within the layers
  (bending across layers splits PLA). The carriage part needs supports.
- PLA is slippery: for better grip add a strip of rubber or grip tape on the teeth.
- PLA creeps and can crack after many large bends: print spares and keep the gripper torque low.

## Assembly (sensor jaw)
1. Set the KY-024 trimmer, then solder ~15 cm wires to the 4 header pins.
2. Bend the AH49E about 1.6 mm past the back of the board.
3. Drop the board in from the back, sensor first into the fingertip window; wires out through the open back.
4. Thread the wires through the lid hole and slide the lid in from the tip end until it stops.
5. Fit both jaws onto the gripper, then recalibrate motor 8.

## Rebuilding the CAD
Needs CadQuery, trimesh and numpy, a checkout of [norma-core](https://github.com/norma-core/norma-core) for the stock
gripper meshes (`hardware/elrobot/simulation/assets`; set `NORMA_CORE=/path/to/norma-core`), and a KY-024 board
model as `cad/ref/KY-024_v6.stl` (third-party model, not included).
```bash
cd hardware/gripper/cad && NORMA_CORE=/path/to/norma-core python elgrip_pla_ky024v.py
```
