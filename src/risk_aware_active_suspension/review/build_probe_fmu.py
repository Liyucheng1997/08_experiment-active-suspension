"""Build ``probe_FMI2.fmu``: the project's CarSim FMU plus wheel-torque imports.

The original ``event_FMI2.fmu`` only imports brake pressures, so a drive torque cannot
be applied. This script derives a second FMU from it without touching the original
or the CarSim datasets:

* the run parsfile is copied to ``Results/Run_probe_fmu/Run_all.par`` with extra
  IMPORT lines: ``IMP_MYUSM_*`` (moment applied to each wheel from the unsprung mass,
  i.e. a wheel-individual motor, both signs) and ``IMP_MY_OUT_D1_L/R`` in Replace mode
  (front differential output torque; held at zero it disconnects the engine), and
  extra EXPORT lines (effective rolling radius, drive moment), and the stop time is
  raised from 30 s to 600 s; the road of the original run (a hilly, curved scenic road whose
  grade and edges disturb runs longer than about 130 m) is replaced by CarSim's flat test pad;
* ``modelDescription.xml`` and ``resources/simfile.sim`` are rewritten accordingly.

Run::

    python -m risk_aware_active_suspension.review.build_probe_fmu
"""
from __future__ import annotations

import re
import zipfile
from pathlib import Path

import numpy as np

DATA = Path(r"C:\Users\Public\Documents\CarSim2019.1_Data")
SRC_FMU = DATA / "Extensions" / "FMU_FMI" / "event_FMI2.fmu"
DST_FMU = DATA / "Extensions" / "FMU_FMI" / "probe_FMI2.fmu"
SRC_RUN = "Run_74e134f6-dc2a-4f43-b660-3e8f9153ed20"
DST_RUN = "Run_probe_fmu"
DEMO_FMU = DATA / "Extensions" / "FMU_FMI" / "probe_demo_FMI2.fmu"       # same model + animation scene, for the demonstration video
DEMO_RUN = "Run_probe_demo"


def demo_fmu(name: str = "") -> Path:
    return DATA / "Extensions" / "FMU_FMI" / (f"probe_demo_{name}_FMI2.fmu" if name else DEMO_FMU.name)


def demo_run(name: str = "") -> str:
    return f"{DEMO_RUN}_{name}" if name else DEMO_RUN

NEW_IMPORTS = [
    ("IMP_MYUSM_L1", "Add"), ("IMP_MYUSM_R1", "Add"), ("IMP_MYUSM_L2", "Add"), ("IMP_MYUSM_R2", "Add"),
    ("IMP_MY_OUT_D1_L", "Replace"), ("IMP_MY_OUT_D1_R", "Replace"),
]
NEW_EXPORTS = ["RRE_L1", "RRE_R1", "RRE_L2", "RRE_R2", "My_Dr_L1", "My_Dr_R1"]
OLD_ROAD = r"Roads\3D_Road\Road_3c09687f-3630-4619-9c60-5cf045f4e0a5.par"      # "Alt 3 from FHWA": hills and curves
FLAT_ROAD = r"Roads\3D_Road\Road_ab537056-ed0a-4baf-a604-672fd56928e8.par"     # "2 km Square": flat, straight east


FZ_NOM = 4000.0      # N, load at which the load-sensitive tire keeps the friction of the original table


def tire_name(drop: float) -> str:
    return f"ls{100.0 * drop:02.0f}"


def _carpet(par: list[str], key: str) -> tuple[int, int, np.ndarray]:
    """First ``key`` table of a run file: (first row, ENDTABLE row, table with the loads in row 0 and the slips in column 0)."""
    i = next(k for k, ln in enumerate(par) if ln.startswith(key))
    j = next(k for k in range(i, len(par)) if par[k].strip() == "ENDTABLE")
    return i + 1, j, np.array([[float(v) for v in ln.split(",")] for ln in par[i + 1:j] if ln.strip()])     # written run files have blank lines


def _load_sensitive(par: list[str], drop: float) -> list[str]:
    """Fx and Fy tables whose peak friction falls by ``drop`` per FZ_NOM of load (linear in load).

    Each load column is rescaled by similarity, F(slip) -> g F(slip / g), which changes the peak and keeps the slip
    stiffness. Three columns are added below the first load of the table, where CarSim otherwise interpolates
    towards zero force at zero load, i.e. with a constant friction coefficient."""
    out, k = [], 0
    while k < len(par):
        out.append(par[k])
        if par[k].startswith(("FX_TIRE_CARPET", "FY_TIRE_CARPET")):
            a, b, tab = _carpet(par[k:], par[k].split()[0])
            fz, slip, f = tab[0, 1:], tab[1:, 0], tab[1:, 1:]
            low = np.array([0.25, 0.5, 0.75])
            fz_new = np.concatenate([low * fz[0], fz])
            f_new = np.column_stack([f[:, :1] * low, f])
            for c, load in enumerate(fz_new):
                g = 1.0 - drop * (load - FZ_NOM) / FZ_NOM
                f_new[:, c] = g * np.interp(slip / g, np.concatenate([[0.0], slip]), np.concatenate([[0.0], f_new[:, c]]))
            out.append(", ".join(["0"] + [f"{v:.2f}" for v in fz_new]))
            out += [", ".join([f"{x:g}"] + [f"{v:.2f}" for v in row]) for x, row in zip(slip, f_new)]
            k += b - 1
        k += 1
    return out


def tire_peak(run: str = "Run_probe_fmu", key: str = "FX_TIRE_CARPET"):
    """Peak force / load of a run file's tire table as a function of load (at the reference friction of the table)."""
    _, _, tab = _carpet((DATA / "Results" / run / "Run_all.par").read_text(encoding="latin-1").splitlines(), key)
    fz, peak = tab[0, 1:], tab[1:, 1:].max(axis=0)
    return lambda load: np.interp(load, np.concatenate([[0.0], fz]), np.concatenate([peak[:1] / fz[:1], peak / fz]))


def _expand(rel: str, animator: bool = False) -> list[str]:
    """A CarSim dataset with its linked datasets inlined (animator-only links are dropped unless ``animator``)."""
    out = [f"ENTER_PARSFILE {rel}"]
    for ln in (DATA / rel).read_text(encoding="latin-1").splitlines():
        word = ln.split(" ", 1)[0].upper() if ln.strip() else ""
        if ln.strip() in ("PARSFILE", "END") or ln.startswith(("#", "*")) and not ln.startswith("#FullDataName"):
            continue
        if word in ("PARSFILE", "SPECIAL_PARSFILE"):
            link = ln.split(" ", 1)[1].strip()
            if word == "SPECIAL_PARSFILE" and animator:
                continue
            if not animator and (link.startswith(("Animator", "Roads\\Shapes")) or link.endswith(".ani")):
                continue
            out += _expand(link, animator)
        elif not animator and word in ("ADD_REFERENCE_FRAME", "REFERENCE_FRAME_GHOSTS", "L_CAMERA_FRONT", "L_CAMERA_REAR"):
            continue
        else:
            out.append(ln)
    return out + [f"EXIT_PARSFILE {rel}", ""]


def build(scene_zones: list | None = None, name: str = "", track=None, speed: float | None = None, tire_drop: float = 0.0, clone: str = "") -> Path:
    """Build the FMU. With ``scene_zones`` a second FMU is built for a demonstration video:
    same model, plus a VS Visualizer scene and the output variables it needs (see probe_demo_scene).
    ``name`` keeps several such FMUs and run folders apart; ``track`` is the road line (default: straight).
    ``tire_drop`` > 0 builds a variant with a load-sensitive tire (see ``_load_sensitive``). ``clone`` builds an identical
    copy with its own run folder (CarSim writes there), so that several processes can run at the same time."""
    dst_fmu, dst_run = (DST_FMU, DST_RUN)
    if scene_zones:
        dst_fmu, dst_run = (demo_fmu(name), demo_run(name))
    elif speed is not None:      # the run file fixes the initial speed (SV_VXS, km/h): one FMU per speed
        dst_fmu, dst_run = DATA / "Extensions" / "FMU_FMI" / f"probe_v{speed:03.0f}_FMI2.fmu", f"Run_probe_v{speed:03.0f}"
    elif tire_drop > 0.0:
        dst_fmu, dst_run = DATA / "Extensions" / "FMU_FMI" / f"probe_{tire_name(tire_drop)}_FMI2.fmu", f"Run_probe_{tire_name(tire_drop)}"
    elif clone:
        dst_fmu, dst_run = DATA / "Extensions" / "FMU_FMI" / f"probe_clone{clone}_FMI2.fmu", f"Run_probe_clone{clone}"
    par = (DATA / "Results" / SRC_RUN / "Run_all.par").read_text(encoding="latin-1").splitlines()
    if tire_drop > 0.0:
        par = _load_sensitive(par, tire_drop)
    if speed is not None:
        i_speed = next(i for i, ln in enumerate(par) if ln.startswith("SV_VXS "))
        par[i_speed] = f"SV_VXS {speed:g}"
    imports = [ln.split()[1] for ln in par if ln.startswith("IMPORT ")]
    exports = [ln.split()[1] for ln in par if ln.startswith("EXPORT ")]
    last_imp = max(i for i, ln in enumerate(par) if ln.startswith("IMPORT "))
    par[last_imp + 1:last_imp + 1] = [f"IMPORT {name} {mode} 0.0" for name, mode in NEW_IMPORTS]
    first_imp = min(i for i, ln in enumerate(par) if ln.startswith("IMPORT "))
    par[first_imp:first_imp] = ["TSTOP 600", "SSTART 0"]     # the original procedure stops the solver at 30 s and starts at station 220 m
    a, b = par.index(f"ENTER_PARSFILE {OLD_ROAD}"), par.index(f"EXIT_PARSFILE {OLD_ROAD}")
    road = _expand(FLAT_ROAD)               # flat, straight road instead of the hilly scenic road of the original run
    if scene_zones:
        from risk_aware_active_suspension.review import probe_demo_scene as scene

        road += scene.scene_lines(dst_run, scene_zones, _expand, track)
    par[a:b + 1] = road
    if scene_zones:
        end_cam = next(i for i, ln in enumerate(par) if ln.startswith("EXIT_PARSFILE Animator\\Cameras"))
        for i in range(end_cam):
            key = par[i].split(" ", 1)[0]
            if key in scene.CAMERA:
                par[i] = f"{key} {scene.CAMERA[key]}"
            elif par[i].startswith("iprint "):
                par[i] = "iprint 20"            # 100 Hz output for a smooth animation
        z_name = next(i for i in range(end_cam) if par[i].startswith("SET_Z_NAME"))
        par[z_name + 1:z_name + 1] = scene.CAMERA_FRAME_EXTRA
    last_exp = max(i for i, ln in enumerate(par) if ln.startswith("EXPORT "))
    par[last_exp + 1:last_exp + 1] = [f"EXPORT {name}" for name in NEW_EXPORTS]
    imports += [name for name, _ in NEW_IMPORTS]
    exports += NEW_EXPORTS
    par = [f"PORTS_IMP 1,{len(imports)}" if ln.startswith("PORTS_IMP") else f"PORTS_EXP 1,{len(exports)}" if ln.startswith("PORTS_EXP") else ln for ln in par]
    run_dir = DATA / "Results" / dst_run
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "Run_all.par").write_text("\r\n".join(par) + "\r\n", encoding="latin-1")

    with zipfile.ZipFile(SRC_FMU) as src, zipfile.ZipFile(dst_fmu, "w", zipfile.ZIP_DEFLATED) as dst:
        for info in src.infolist():
            data = src.read(info.filename)
            if info.filename == "modelDescription.xml":
                data = _model_description(data.decode("latin-1"), imports, exports).encode("latin-1")
            elif info.filename.endswith("simfile.sim"):
                text = data.decode("latin-1").replace(SRC_RUN, dst_run)
                text = re.sub(r"PORTS_IMP 1,\d+", f"PORTS_IMP 1,{len(imports)}", text)
                text = re.sub(r"PORTS_EXP 1,\d+", f"PORTS_EXP 1,{len(exports)}", text)
                data = text.encode("latin-1")
            dst.writestr(info.filename, data)
    if scene_zones:
        scene.animator_par(dst_run)
    return dst_fmu


def _model_description(xml: str, imports: list[str], exports: list[str]) -> str:
    head = xml[:xml.index("<ModelVariables>")]
    tail = xml[xml.index("</ModelStructure>"):]
    body = ["<ModelVariables>"]
    for vr, name in enumerate(imports):
        body.append(f' <ScalarVariable name="{name}" valueReference="{vr}" description="Input variable" causality = "input">\n     <Real start="0"/>\n </ScalarVariable>')
    for k, name in enumerate(exports):
        body.append(f' <ScalarVariable name="{name}" valueReference="{len(imports) + k}" description="Output variable" causality = "output">\n     <Real />\n </ScalarVariable>')
    body.append("</ModelVariables>\n\n<ModelStructure>\n  <Outputs>")
    body += [f'    <Unknown index="{len(imports) + k + 1}" dependencies=""/>' for k in range(len(exports))]
    body.append("  </Outputs>\n")
    return head + "\n".join(body) + tail


if __name__ == "__main__":
    print(f"wrote {build()}")
