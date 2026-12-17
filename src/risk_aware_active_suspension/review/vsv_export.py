"""Export the 3D animation of a CarSim run with VS Visualizer (CarSim's own animator).

VS Visualizer has no command-line video export, only File > Export Video. This module
starts it on a run's animator file and operates that dialog with window messages
(pywinauto), so no mouse or keyboard input is needed. The animator renders the run frame
by frame at 30 frames per second into an uncompressed AVI, which is then converted to mp4.

Run::

    python -m risk_aware_active_suspension.review.vsv_export <Run folder name under CarSim Results> <out.mp4>
"""
from __future__ import annotations

import ctypes
import os
import subprocess
import sys
import time
from pathlib import Path

VSV = Path(r"D:\Carsim_2019_1\Programs\VsVisualizer\VsVisualizer64\VsVisualizer.exe")
DATA = Path(r"C:\Users\Public\Documents\CarSim2019.1_Data")
WM_COMMAND = 0x0111


def _dialogs(app):
    return [w for w in app.windows() if w.class_name() == "#32770" and w.window_text() != "User Preferences" and w.is_visible()]


def _child(w, cid=None, text=None):
    for c in w.descendants():
        if (cid is not None and c.control_id() == cid) or (text is not None and c.window_text() == text):
            return c
    raise LookupError((cid, text))


def _find(app, title: str, timeout: float = 15.0):
    t0 = time.time()
    while time.time() - t0 < timeout:
        for w in _dialogs(app):
            if w.window_text().startswith(title):
                return w
        time.sleep(0.2)
    raise TimeoutError(f"dialog {title!r} did not appear")


def _duration(animator_par: Path) -> float:
    """Length of the run in the VS file that the animator file names, s."""
    import json

    line = next(ln for ln in animator_par.read_text(encoding="latin-1").splitlines() if ln.startswith("DATASET "))
    vs = Path(line.split(" ", 1)[1].strip())
    group = json.loads(vs.read_text(encoding="latin-1"))["VsChannelGroup"]
    records = (vs.with_suffix(".vsb").stat().st_size - 24) // (4 * len(group["Channels"]))
    return (records - 1) * float(group["XStep"])


SEGMENT = 30.0       # s per AVI: the uncompressed writer stops at about 3.2 GB (1164 frames of 1280 x 720)


def slow_copy(run_dir: Path, factor: float) -> Path:
    """Animator file for the same run played ``factor`` times slower: a copy of the data file with a longer time step.
    The animator then renders ``factor`` times more frames per second of simulation (for slow motion without repeated frames)."""
    import json
    import shutil

    vs = json.loads((run_dir / "LastRun.vs").read_text(encoding="latin-1"))
    vs["VsChannelGroup"]["XStep"] = float(vs["VsChannelGroup"]["XStep"]) * factor
    vs["VsChannelGroup"]["Input File"] = str(run_dir / "LastRun_slow.vs")
    (run_dir / "LastRun_slow.vs").write_text(json.dumps(vs, indent=1), encoding="latin-1")
    shutil.copy2(run_dir / "LastRun.vsb", run_dir / "LastRun_slow.vsb")
    par = (run_dir / "animator_demo.par").read_text(encoding="latin-1").replace("LastRun.vs", "LastRun_slow.vs")
    (run_dir / "animator_slow.par").write_text(par, encoding="latin-1")
    return run_dir / "animator_slow.par"


def export(animator_par: Path, out_mp4: Path, width: int = 1280, height: int = 720, crf: int = 15, start: float = 0.0, end: float | None = None) -> Path:
    """``start``, ``end``: time window in the animator's time (default: the whole run)."""
    from pywinauto import Application

    subprocess.run(["taskkill", "/F", "/IM", "VsVisualizer.exe"], capture_output=True)
    time.sleep(1.0)
    subprocess.Popen([str(VSV), "-res", str(width), str(height), "-tb", "0", "-pos", "20", "20", str(animator_par)], cwd=str(DATA))
    app = Application(backend="win32").connect(title_re="VS Visualizer.*", timeout=40)
    win = app.window(title_re="VS Visualizer.*").wrapper_object()
    time.sleep(6.0)       # scene and textures load
    item = next(s for m in win.menu().items() if m.sub_menu() for s in m.sub_menu().items() if s.text().startswith("Export Video"))
    total = _duration(animator_par) if end is None else min(end, _duration(animator_par))
    parts = []
    while start < total - 1e-6:
        end = min(start + SEGMENT, total)
        avi = out_mp4.with_name(f"{out_mp4.stem}_part{len(parts)}.avi")
        if avi.exists():
            avi.unlink()
        ctypes.windll.user32.SendMessageTimeoutW(win.handle, WM_COMMAND, item.item_id(), 0, 2, 3000, None)     # returns when the modal dialog is up
        dlg = _find(app, "Export AVI File")
        _child(dlg, 1062).set_edit_text(str(avi))
        box = _child(dlg, 1064)       # "Set Video Time": without a range the export starts at the current playback time and wraps around
        if not box.get_check_state():
            box.click()
            time.sleep(0.3)
        _child(dlg, 1065).set_edit_text(f"{start:.4f}")
        _child(dlg, 1066).set_edit_text(f"{end:.4f}")
        _child(dlg, text="OK").click()
        comp = _find(app, "Video Compression")
        combo = _child(comp, 880)
        combo.select(combo.item_texts().index("Full Frames (Uncompressed)"))
        time.sleep(0.3)
        _child(comp, 1).click()
        done = _find(app, "AVI file exported", timeout=1800.0)
        try:
            _child(done, text="OK").click()
        except LookupError:
            pass
        time.sleep(1.0)
        parts.append(avi)
        start = end
    subprocess.run(["taskkill", "/F", "/IM", "VsVisualizer.exe"], capture_output=True)
    # each part holds the frames of [start, end] inclusive: drop the repeated first frame of the later parts
    inputs, chains = [], []
    for i, avi in enumerate(parts):
        inputs += ["-i", str(avi)]
        chains.append(f"[{i}:v]trim=start_frame={0 if i == 0 else 1},setpts=PTS-STARTPTS[v{i}]")
    graph = ";".join(chains) + ";" + "".join(f"[v{i}]" for i in range(len(parts))) + f"concat=n={len(parts)}:v=1:a=0[out]"
    subprocess.run(["ffmpeg", "-v", "error", "-y", *inputs, "-filter_complex", graph, "-map", "[out]", "-r", "30", "-c:v", "libx264", "-crf", str(crf),
                    "-preset", "medium", "-pix_fmt", "yuv420p", str(out_mp4)], check=True)
    for avi in parts:
        os.remove(avi)
    return out_mp4


if __name__ == "__main__":
    run_dir = DATA / "Results" / sys.argv[1]
    print(export(run_dir / "animator_demo.par", Path(sys.argv[2])))
