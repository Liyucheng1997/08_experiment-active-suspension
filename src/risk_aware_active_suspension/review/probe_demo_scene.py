"""VS Visualizer scene for the friction-probing demonstration.

Everything here is animation only: three road surfaces (CarSim's own road textures),
a sign gantry at the start of each surface, and force arrows at the four tires that
CarSim draws from its own output variables (vertical load and longitudinal force).
The lines returned by :func:`scene_lines` go into the run parsfile; the solver only
takes the ``WRT_`` requests from them (extra output variables), the dynamics are untouched.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

DATA = Path(r"C:\Users\Public\Documents\CarSim2019.1_Data")
SKY = r"Animator\Groups\Group_4ccae742-4649-427a-8871-7b3629a730a2.par"       # "Partly Cloudy Sky with Light Grass"
ARROW = r"Animator\3D_Shape_Files\Geometric_Shapes\Arrows\3D_Arrow_Pyramid\arrow_3D.OSG"
TEX = "Animator/Road_Materials/"

X0, X1 = -120.0, 1100.0          # extent of the modelled road, m
Y_RIGHT, Y_LEFT = -2.0, 6.0      # two 4 m lanes; the car drives in the right lane (centre y = 0)
SIGN_Z0, SIGN_H, SIGN_W = 6.6, 1.9, 9.5
FZ_PER_M = 3500.0                # tire load per metre of arrow length
FX_PER_M = 1200.0
WHEELS = ("L1", "R1", "L2", "R2")


def _quads_obj(path: Path, rel: str, material: str | None, texture: str | None, quads: list[list[tuple]]) -> None:
    """Write quads [(x, y, z, u, v) * 4] as an OBJ (+ MTL when a texture is given)."""
    lines, n = [], 0
    for quad in quads:
        for x, y, z, u, v in quad:
            lines += [f"v {x:.3f} {y:.3f} {z:.3f}", f"vt {u:.4f} {v:.4f}"]
    if material:
        mtl = path.with_suffix(".mtl")
        mtl.write_text(f"newmtl {material}\n  d 1\n  Ns 100\n  illum 2\n  Kd 1 1 1\n  Ks 1 1 1\n  Ka 1 1 1\n  map_Kd {texture}\n", encoding="latin-1")
        lines += [f"mtllib {rel}\\{mtl.name}", f"usemtl {material}"]
    lines += ["g g1", "s 1"]
    for _ in quads:
        lines.append(f"f {n + 1}/{n + 1} {n + 2}/{n + 2} {n + 3}/{n + 3} {n + 4}/{n + 4}")
        n += 4
    path.write_text("\n".join(lines) + "\n", encoding="latin-1")


def _strip(x_a: float, x_b: float, y_left: float, y_right: float, z: float, tile: float, step: float = 10.0) -> list[list[tuple]]:
    """Ground strip facing up; the texture runs once across the width and repeats every ``tile`` metres."""
    quads, x = [], x_a
    while x < x_b - 1e-6:
        xe = min(x + step, x_b)
        quads.append([(x, y_left, z, 0.0, x / tile), (x, y_right, z, 1.0, x / tile), (xe, y_right, z, 1.0, xe / tile), (xe, y_left, z, 0.0, xe / tile)])
        x = xe
    return quads


def _box(x: float, y: float, z0: float, z1: float, half: float) -> list[list[tuple]]:
    a, b, c, d = (x - half, y - half), (x + half, y - half), (x + half, y + half), (x - half, y + half)
    sides = []
    for p, q in ((a, b), (b, c), (c, d), (d, a)):
        sides.append([(p[0], p[1], z0, 0, 0), (q[0], q[1], z0, 1, 0), (q[0], q[1], z1, 1, 1), (p[0], p[1], z1, 0, 1)])
    return sides


def _sign_texture(path: Path, title: str, value: str) -> None:
    from PIL import Image, ImageDraw, ImageFont

    w, h = 2048, int(2048 * SIGN_H / SIGN_W)
    im = Image.new("RGB", (w, h), (16, 58, 104))
    draw = ImageDraw.Draw(im)
    draw.rounded_rectangle((14, 14, w - 14, h - 14), radius=36, outline=(255, 255, 255), width=12)
    size = 200
    while True:      # largest type that leaves a gap between the two texts
        bold = ImageFont.truetype(r"C:\Windows\Fonts\arialbd.ttf", size)
        if draw.textlength(title, font=bold) + draw.textlength(value, font=bold) < w - 320 or size < 60:
            break
        size -= 6
    draw.text((90, h / 2), title, font=bold, fill=(255, 255, 255), anchor="lm")
    draw.text((w - 90, h / 2), value, font=bold, fill=(255, 214, 80), anchor="rm")
    im.save(path)


class _Straight:
    """Straight road along +x (used when no track is given)."""

    length = X1

    def pose(self, s: float) -> tuple[float, float, float]:
        return s, 0.0, 0.0


class _OnTrack:
    """Poses along a ``probe_curve.Track``; before its start the road runs straight back."""

    def __init__(self, track):
        self.t, self.length = track, float(track.length)

    def pose(self, s: float) -> tuple[float, float, float]:
        if s <= 0.0:
            return s, 0.0, 0.0
        if s >= self.length:      # straight on behind the modelled track
            x, y, psi = (float(np.interp(self.length, self.t.s, q)) for q in (self.t.x, self.t.y, self.t.psi))
            return x + (s - self.length) * np.cos(psi), y + (s - self.length) * np.sin(psi), psi
        return tuple(float(np.interp(s, self.t.s, q)) for q in (self.t.x, self.t.y, self.t.psi))


def _ribbon(line, s_a: float, s_b: float, left: float, right: float, z: float, tile: float, step: float = 4.0) -> list[list[tuple]]:
    """Ground strip along the road line, facing up; the texture runs once across and repeats every ``tile`` metres."""
    def edge(s: float, off: float) -> tuple[float, float]:
        x, y, psi = line.pose(s)
        return x - off * np.sin(psi), y + off * np.cos(psi)

    quads, s = [], s_a
    while s < s_b - 1e-6:
        e = min(s + step, s_b)
        (xl, yl), (xr, yr), (xre, yre), (xle, yle) = edge(s, left), edge(s, right), edge(e, right), edge(e, left)
        quads.append([(xl, yl, z, 0.0, s / tile), (xr, yr, z, 1.0, s / tile), (xre, yre, z, 1.0, e / tile), (xle, yle, z, 0.0, e / tile)])
        s = e
    return quads


def _surface(mu: float) -> tuple[str, str, str]:
    """CarSim road material, its texture and a tint for a friction level."""
    if mu >= 0.7:
        return "Road (Medium)", TEX + "Road_Surfaces/roadsurface_di.dds", "1 1 1"
    if mu >= 0.4:
        return "Road (Medium)", TEX + "Road_Surfaces/roadsurface_di.dds", "0.50 0.56 0.68"     # wet: the dry texture, darker and bluish
    return "Road (Snow)", TEX + "Road_Surfaces/snow_road_di.dds", "0.80 0.83 0.88"     # toned down: plain white washes out


def write_assets(run: str, zones: list[tuple[float, float, str]], track=None) -> tuple[str, list[str], bool]:
    """Create the shape files under Results/<run>/scene. Returns that folder (relative to the CarSim data folder),
    the tints of the road sections and whether there is snow-covered ground."""
    rel = f"Results\\{run}\\scene"
    out = DATA / "Results" / run / "scene"
    out.mkdir(parents=True, exist_ok=True)
    line = _OnTrack(track) if track is not None else _Straight()
    end = line.length + 250.0
    edges = [z[0] for z in zones] + [end]
    edges[0] = X0
    tints = []
    for k, (_, mu, _) in enumerate(zones):
        material, texture, tint = _surface(mu)
        tints.append(tint)
        _quads_obj(out / f"road_{k}.obj", rel, material, texture, _ribbon(line, edges[k], edges[k + 1], Y_LEFT, Y_RIGHT, 0.0, 10.0))
    # snow-covered ground from the first snow section onwards (the land bowl around the road is grass)
    snow_from = next((edges[k] for k, z in enumerate(zones) if z[1] < 0.4), None)
    snow = []
    if snow_from is not None:
        x_a = snow_from
        while x_a < 1400.0:
            x_b = x_a + 60.0
            for y_a in np.arange(-420.0, 480.0, 60.0):
                snow.append([(x_a, y_a + 60.0, -0.03, x_a / 30.0, (y_a + 60.0) / 30.0), (x_a, y_a, -0.03, x_a / 30.0, y_a / 30.0),
                             (x_b, y_a, -0.03, x_b / 30.0, y_a / 30.0), (x_b, y_a + 60.0, -0.03, x_b / 30.0, (y_a + 60.0) / 30.0)])
            x_a = x_b
        _quads_obj(out / "snow_ground.obj", rel, "Snow", TEX + "Hard_Surfaces/snow_di.dds", snow)
    posts = []
    for k, (s0, mu, name) in enumerate(zones):
        xs = max(s0, 45.0)        # zone starts are on the first straight
        _sign_texture(out / f"sign_{k}.png", name.upper(), f"\u03bc = {mu:.2f}")
        mid = 0.5 * (Y_LEFT + Y_RIGHT)
        yl, yr = mid + SIGN_W / 2, mid - SIGN_W / 2
        face = [(xs, yl, SIGN_Z0, 0, 0), (xs, yr, SIGN_Z0, 1, 0), (xs, yr, SIGN_Z0 + SIGN_H, 1, 1), (xs, yl, SIGN_Z0 + SIGN_H, 0, 1)]
        _quads_obj(out / f"sign_{k}.obj", rel, f"probe_sign_{k}", f"{rel}/sign_{k}.png".replace("\\", "/"), [face])
        posts += _box(xs + 0.2, yl + 0.4, 0.0, SIGN_Z0 + SIGN_H, 0.15) + _box(xs + 0.2, yr - 0.4, 0.0, SIGN_Z0 + SIGN_H, 0.15)
        posts.append([(xs + 0.05, yl + 0.4, SIGN_Z0 - 0.15, 0, 0), (xs + 0.05, yr - 0.4, SIGN_Z0 - 0.15, 1, 0),
                      (xs + 0.05, yr - 0.4, SIGN_Z0 + SIGN_H + 0.15, 1, 1), (xs + 0.05, yl + 0.4, SIGN_Z0 + SIGN_H + 0.15, 0, 1)])
    _quads_obj(out / "gantries.obj", rel, None, None, posts)
    return rel, tints, bool(snow)


def _obj(path: str, colour: str, detail: str | None = "Road", both: bool = False) -> list[str]:
    lines = [f"add_obj {path}", f"set_color {colour}", "show_front on", f"show_back {'on' if both else 'off'}", "compute_normals on", "set_specular 1 1 1"]
    if detail:
        lines.append(f"set_auto_detail_type {detail}")
    return lines + [""]


def _wrt(*names: str) -> list[str]:
    return [f"{kind}_{n}" for n in names for kind in ("WRT", "ANI")]


# colour of the load arrows by the share of the available friction in use (longitudinal and lateral force)
USE_BANDS = (("0.25 0.85 0.35", "{u}<0.5"), ("1.0 0.75 0.1", "({u}>=0.5)&({u}<0.8)"), ("0.95 0.15 0.1", "{u}>=0.8"))


def scene_lines(run: str, zones: list[tuple[float, float, str]], expand, track=None) -> list[str]:
    """Parsfile lines of the scene. ``expand`` inlines a CarSim dataset (see build_probe_fmu)."""
    rel, tints, snow = write_assets(run, zones, track)
    out = ["", "! ---- friction-probing demonstration: animation scene ----",
           "add_reference_frame probe_demo_sky", "reference_frame_ghosts off"]
    out += expand(SKY, animator=True)
    out += ["add_reference_frame probe_demo_road", "reference_frame_ghosts off", ""]
    for k, tint in enumerate(tints):
        out += _obj(f"{rel}\\road_{k}.obj", tint)
    if snow:
        out += _obj(f"{rel}\\snow_ground.obj", "0.72 0.77 0.84", detail=None)
    out += _obj(f"{rel}\\gantries.obj", "0.55 0.57 0.60", detail=None, both=True)
    for k in range(len(zones)):
        out += _obj(f"{rel}\\sign_{k}.obj", "1 1 1", detail=None, both=True)
        out.insert(-1, "set_lighting off")
    for w in WHEELS:
        side = 1.0 if w[0] == "L" else -1.0
        use = f"sqrt(Fx_{w}*Fx_{w}+Fy_{w}*Fy_{w})/(MuX_{w}*Fz_{w}+1)"
        # vertical load arrow, outboard of the wheel: length follows Fz, colour follows the friction in use
        for b, (colour, cond) in enumerate(USE_BANDS):
            out += [f"add_reference_frame probe_demo_fz_{w}_{b}", "reference_frame_ghosts off", "set_euler_angles yaw_pitch_roll",
                    f"set_x_name Xctc_{w}", f"set_y_name Yctc_{w}", f"set_z_name Zgnd_{w}", "set_yaw_name Yaw",
                    f"set_frame_scale_z_name Fz_{w}/{FZ_PER_M:.0f}", f"set_frame_visible_name {cond.format(u=use)}"]
            if b == 0:
                out += _wrt(f"Xctc_{w}", f"Yctc_{w}", f"Zgnd_{w}", "Yaw", f"Fz_{w}", f"Fx_{w}", f"Fy_{w}", f"MuX_{w}")
            # the arrow model points along -y from its tail; turned to point down, tail 1 m above the ground at FZ_PER_M of load
            out += [f"add_obj {ARROW}", f"set_color {colour}", "set_scale_x 0.25", "set_scale_y 0.5", "set_scale_z 0.25", "set_angle_x 90",
                    f"set_offset_y {0.62 * side:.2f}", "set_offset_z 1.0", "set_lighting on", ""]
        # longitudinal force arrow on the ground next to the wheel: length and direction follow Fx
        out += [f"add_reference_frame probe_demo_fx_{w}", "reference_frame_ghosts off", "set_euler_angles yaw_pitch_roll",
                f"set_x_name Xctc_{w}", f"set_y_name Yctc_{w}", f"set_z_name Zgnd_{w}", "set_yaw_name Yaw",
                f"set_frame_scale_x_name Fx_{w}/{FX_PER_M:.0f}"]
        out += [f"add_obj {ARROW}", "set_color 0.2 0.75 1.0", "set_scale_x 0.14", "set_scale_y 1.0", "set_scale_z 0.14", "set_angle_z -90", "set_angle_x -90",
                f"set_offset_y {1.05 * side:.2f}", "set_offset_z 0.12", "set_lighting on", ""]
    return out + ["! ---- end of animation scene ----", ""]


# chase camera: behind and above the car, turning with the direction of travel (not with the body, so a slide stays visible)
CAMERA = {"SET_LOOKPOINT_X": "-1.4", "SET_LOOKPOINT_Z": "0.7", "SET_AZIMUTH": "200", "SET_ELEVATION": "20", "SET_DISTANCE": "11.5",
          "SET_FIELD_OF_VIEW": "45"}
CAMERA_FRAME_EXTRA = ["SET_YAW_NAME Yaw+Beta", "WRT_Yaw", "ANI_Yaw", "WRT_Beta", "ANI_Beta"]


def animator_par(run: str) -> Path:
    """The small file VS Visualizer is started with (same layout as CarSim's Runs/animator.par)."""
    folder = DATA / "Results" / run
    path = folder / "animator_demo.par"
    path.write_text("\r\n".join([
        "PARSFILE", "search_path_append .", f"search_path_append {DATA}\\", "search_path_append D:\\Carsim_2019_1\\Resources\\",
        "search_path_append D:\\Carsim_2019_1\\", "search_path_append D:\\Carsim_2019_1\\Resources\\Animator\\Deprecated_Assets\\",
        "set_run_slot 0", f"DATASET {folder}\\LastRun.vs", f"PARSFILE {folder}\\LastRun_all.par", "LIVE_SERVER_REMOVE_ALL",
        "SET_PATH_COLOR 1 1 1", "DISPLAY OFF", "END", ""]), encoding="latin-1")
    return path
