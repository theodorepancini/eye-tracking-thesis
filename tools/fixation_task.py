"""
Fixation task for the eye-camera recordings.

It starts with a full white screen (--white-s seconds, logged as target
"white"). Then a cross jumps between centre, right, left, up and down, a few
seconds per position, always returning to the centre in between:
  centre -> right -> centre -> left -> centre -> up -> centre -> down -> centre
The participant keeps their eyes on the cross. The known target positions and
times are the ground truth for estimating pupil centre -> gaze mapping.

Timing: every target onset is logged with time.perf_counter(), the same clock
tools/capture.py uses for t_s in cam<N>_frames.csv. Run both on the SAME
computer and the times line up directly (perf_counter is one system-wide
monotonic clock). time.time() is logged too, as a backup.

After the white screen the background is mid-grey and stays constant, so
screen luminance does not change pupil size during the cross targets. The
pupil constricts on white and needs a few seconds on grey to recover, so
expect a changing pupil size during the first centre target.

Usage (from the eye-tracking-thesis folder, venv with psychopy active):
  Task + recording in one go (or set CAPTURE = True at the top for the Run button):
                       python tools/fixation_task.py --participant p01 --capture
    capture.py starts after space is pressed, records 1 s before the first target
    to 2 s after the last, and saves into the same session folder. Afterwards
    the recording is checked for pupil-centre use (FFV1, ~60 fps, no lost frames).
  Or separately:
  1. start recording:  python tools/capture.py --devices 0 1 --seconds 120 --codec FFV1
  2. start the task:   python tools/fixation_task.py --participant p01
     options: --duration 3 --repeats 2 --shuffle --offset-x 0.35 --offset-y 0.35 --screen 1
              test in a window:  --windowed --size 640x480
  Before the task it checks the resolution: the window must match the screen's
  real size (catches display scaling) and all targets must fit. Then it shows
  all five crosses plus a frame at the screen edge; press space if everything
  is visible, Escape if not. --skip-checks turns both off.
  Space starts, Escape aborts (what was shown so far is still saved).

Output: data/own/<date_time>/fixation_<participant>.csv (+ cam<N>.* with --capture), one row per target:
  index, target, x, y (height units), onset_perf_s, offset_perf_s, onset_unix_s, shown_s
"""
import argparse
import csv
import json
import random
import subprocess
import sys
import threading
import time
from datetime import datetime
from pathlib import Path

# Windows display scaling (125 %, 150 % ...) makes the window bigger than the
# screen, so only the middle is visible. Ask Windows for real pixels instead.
# Must run before the window is created.
if sys.platform == "win32":
    try:
        import ctypes
        ctypes.windll.shcore.SetProcessDpiAwareness(2)   # per-monitor DPI aware
    except Exception:
        pass                                             # older Windows: no effect

from psychopy import core, event, visual

# ---- Settings for PsychoPy's Run button (it passes no command-line options) ----
# The eye-tracking-thesis folder. Works when this file is in eye-tracking-thesis/tools/;
# otherwise write the path, e.g. Path(r"C:\Users\lab\eye-tracking-thesis")
REPO_DIR = Path(__file__).resolve().parents[1]
CAPTURE = False                         # True = also record the eye cameras (same as --capture)
CAPTURE_SCRIPT = REPO_DIR / "tools" / "capture.py"
CAPTURE_PYTHON = sys.executable         # a Python that has OpenCV. If you get "No module named cv2",
                                        # use your venv, e.g. r"C:\...\eye-tracking-thesis\.venv\Scripts\python.exe"
CAPTURE_DEVICES = ["0", "1"]            # camera numbers (python tools/capture.py --list)
CAPTURE_CODEC = "FFV1"                  # lossless
CAPTURE_LEAD_S = 1.0                    # recording starts this long before the first target
CAPTURE_TAIL_S = 2.0                    # ...and ends this long after the last one
MAX_BAD_FRAME_SHARE = 0.005             # recording check: at most 0.5 % lost/repeated camera frames


def build_sequence(repeats, shuffle, seed):
    """Centre between every peripheral target; optionally shuffle their order per repeat."""
    rng = random.Random(seed)
    seq = []
    for _ in range(repeats):
        order = ["right", "left", "up", "down"]
        if shuffle:
            rng.shuffle(order)
        for name in order:
            seq += ["centre", name]
    seq.append("centre")
    return seq


def make_cross(win, size, thickness):
    """Two thin rectangles = a '+' that is exactly centred on its position."""
    kw = dict(units="height", fillColor="black", lineColor=None)
    return [visual.Rect(win, width=size, height=thickness, **kw),
            visual.Rect(win, width=thickness, height=size, **kw)]


def screen_resolution(index):
    """Real pixel size of monitor <index>, or None if it can't be read."""
    try:
        import pyglet
        if hasattr(pyglet, "canvas"):                    # pyglet 1.5 / 2.0
            display = pyglet.canvas.get_display()
        else:                                            # pyglet 2.1+
            display = pyglet.display.get_display()
        screen = display.get_screens()[index]
        return screen.width, screen.height
    except Exception:
        return None


def check_resolution(win, args):
    """Return a list of problems (empty = OK). Also prints what was found."""
    problems = []
    w, h = int(win.size[0]), int(win.size[1])
    aspect = w / h
    print(f"Window: {w}x{h} px (aspect {aspect:.2f}), frame rate ~{1 / win.monitorFramePeriod:.0f} Hz")

    if not args.windowed:
        real = screen_resolution(args.screen)
        if real is None:
            print("Could not read the screen resolution - only the visual check applies")
        else:
            print(f"Screen {args.screen}: {real[0]}x{real[1]} px")
            # a mismatch means display scaling or the wrong screen: part of the picture is cut off
            if abs(w - real[0]) > 2 or abs(h - real[1]) > 2:
                problems.append(f"window {w}x{h} px does not match screen {real[0]}x{real[1]} px "
                                "(display scaling not 100 %, or wrong --screen)")

    # targets must fit inside the window, with the whole cross visible
    max_x = aspect / 2 - args.cross_size
    max_y = 0.5 - args.cross_size
    if args.offset_x > max_x:
        problems.append(f"--offset-x {args.offset_x} puts left/right targets off screen (max {max_x:.2f})")
    if args.offset_y > max_y:
        problems.append(f"--offset-y {args.offset_y} puts up/down targets off screen (max {max_y:.2f})")
    return problems


def visual_check(win, cross, positions, aspect):
    """Show all five targets and a frame at the window edge. Space = OK, Escape = reject.

    Software can't see if a projector or the MRI mirror crops the image, so a
    person has to confirm it once per setup.
    """
    frame = visual.Rect(win, width=aspect - 0.01, height=0.99, units="height",
                        fillColor=None, lineColor="white", lineWidth=4)
    text = visual.TextStim(win, pos=(0, 0.17), height=0.03, wrapWidth=0.9 * aspect, color="white",
                           text="CHECK: 5 crosses and a white frame around the whole screen?\n"
                                "Space = yes, Escape = quit")
    frame.draw()
    text.draw()
    for x, y in positions.values():
        for part in cross:
            part.pos = (x, y)
            part.draw()
    win.flip()
    keys = event.waitKeys(keyList=["space", "escape"])
    win.flip()                                          # clear the check screen
    return "space" in keys


def start_capture(args, out_dir, seconds):
    """Start capture.py and wait until it is actually recording.

    Returns (process, None) or (None, error message). Its output is shown with a
    [capture] prefix. It stops by itself after `seconds`, so it never has to be
    killed (killing it would leave a broken video and no frame log).
    """
    cmd = [args.capture_python, "-u", str(CAPTURE_SCRIPT),   # -u: print lines immediately
           "--devices", *args.devices, "--seconds", f"{seconds:.1f}",
           "--codec", CAPTURE_CODEC, "--out-dir", str(out_dir)]
    print("[capture] starting:", " ".join(cmd))
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                            text=True, errors="replace", bufsize=1)
    ready = threading.Event()

    def relay():                                        # forward capture.py's output
        for line in proc.stdout:
            print("[capture]", line.rstrip())
            if line.startswith("Recording"):            # capture.py prints this when it starts
                ready.set()

    threading.Thread(target=relay, daemon=True).start()
    t0 = time.perf_counter()
    while not ready.is_set():
        if proc.poll() is not None:
            return None, "capture.py stopped before recording started (see the [capture] lines)"
        if time.perf_counter() - t0 > 20:
            proc.kill()                                 # nothing recorded yet, safe to kill
            return None, "capture.py did not start recording within 20 s"
        time.sleep(0.05)
    return proc, None


def check_recording(out_dir):
    """Is the video good enough to measure the pupil centre? Uses capture.py's summaries.

    Checks: lossless codec (MJPG artefacts blur the pupil edge), ~60 unique fps,
    no dropped, duplicated or unsaved frames (gaps break the frame <-> target
    alignment). Returns a list of problems (empty = OK).
    """
    summaries = sorted(out_dir.glob("cam*_summary.json"))
    if not summaries:
        return ["no cam*_summary.json found - capture.py did not save"]
    problems = []
    for f in summaries:
        s = json.loads(f.read_text())
        cam = f.name.replace("_summary.json", "")
        print(f"[check] {cam}: {s['frames']} frames, {s['unique_fps']:.1f} unique fps, "
              f"dropped {s['estimated_dropped']}, duplicates {s['duplicates_exact']}, "
              f"not saved {s['frames_not_saved_queue_full']}, codec {s['codec']}")
        if s["codec"] != "FFV1":
            problems.append(f"{cam}: codec {s['codec']} is lossy, use FFV1")
        if not s["unique_fps"] >= 58:                   # also catches NaN
            problems.append(f"{cam}: only {s['unique_fps']:.1f} unique fps (expected ~60)")
        # A few repeated/lost frames are harmless: gaze_calibrate.py skips duplicated
        # frames, and each target has ~150 frames. Only a larger share is a problem.
        bad = s["estimated_dropped"] + s["duplicates_exact"] + s["frames_not_saved_queue_full"]
        share = bad / max(s["frames"], 1)
        if share > MAX_BAD_FRAME_SHARE:
            problems.append(f"{cam}: {bad} frames lost or repeated ({share:.1%}, max "
                            f"{MAX_BAD_FRAME_SHARE:.1%}) - close other programs, check USB 3 ports")
        elif bad:
            print(f"[check] {cam}: {bad} frames lost or repeated ({share:.2%}) - OK, "
                  "duplicates are skipped by gaze_calibrate.py")
    return problems


def save(rows, path):
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["index", "target", "x", "y", "onset_perf_s",
                                          "offset_perf_s", "onset_unix_s", "shown_s"])
        w.writeheader()
        w.writerows(rows)


def main():
    ap = argparse.ArgumentParser(description="Fixation-cross task for gaze/pupil calibration")
    ap.add_argument("--participant", default="test")
    ap.add_argument("--duration", type=float, default=3.0, help="seconds per target")
    ap.add_argument("--white-s", type=float, default=3.0,
                    help="seconds of full white screen before the first target (0 = none)")
    ap.add_argument("--repeats", type=int, default=1, help="times through right/left/up/down")
    ap.add_argument("--shuffle", action="store_true", help="random order of the four directions")
    ap.add_argument("--seed", type=int, default=None, help="seed for --shuffle (reproducible order)")
    # 'height' units: screen is 1.0 high, (0, 0) = centre, top edge = +0.5
    ap.add_argument("--offset-x", type=float, default=0.35, help="left/right distance from centre")
    ap.add_argument("--offset-y", type=float, default=0.35, help="up/down distance from centre")
    ap.add_argument("--cross-size", type=float, default=0.04)
    ap.add_argument("--cross-thickness", type=float, default=0.006)
    ap.add_argument("--screen", type=int, default=0, help="which monitor (e.g. 1 = MRI projector)")
    ap.add_argument("--windowed", action="store_true", help="not fullscreen (for testing)")
    ap.add_argument("--size", default="640x480", help="window size WxH with --windowed")
    ap.add_argument("--skip-checks", action="store_true", help="skip the resolution and visual checks")
    ap.add_argument("--capture", action=argparse.BooleanOptionalAction, default=CAPTURE,
                    help="also start tools/capture.py and record the eye cameras")
    ap.add_argument("--devices", nargs="+", default=CAPTURE_DEVICES, help="camera numbers for --capture")
    ap.add_argument("--capture-python", default=CAPTURE_PYTHON, help="Python (with OpenCV) for capture.py")
    args = ap.parse_args()

    if args.capture and not CAPTURE_SCRIPT.exists():
        sys.exit(f"capture.py not found at {CAPTURE_SCRIPT} - set REPO_DIR at the top of this file")

    positions = {
        "centre": (0.0, 0.0),
        "right": (args.offset_x, 0.0),
        "left": (-args.offset_x, 0.0),
        "up": (0.0, args.offset_y),
        "down": (0.0, -args.offset_y),
    }
    seq = build_sequence(args.repeats, args.shuffle, args.seed)

    # one folder per session; with --capture the videos and frame logs land here too
    out_dir = REPO_DIR / "data" / "own" / datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"fixation_{args.participant}.csv"

    size = tuple(int(v) for v in args.size.split("x"))
    win = visual.Window(fullscr=not args.windowed, size=size, screen=args.screen,
                        color=(0, 0, 0), units="height", allowGUI=False)
    win.mouseVisible = False
    # PsychoPy's own frame logging also counts the intended pauses (waiting for a key,
    # starting the cameras) as dropped frames, so dropped frames are counted below,
    # only while targets are shown
    win.recordFrameIntervals = False

    aspect = win.size[0] / win.size[1]
    frame_s = win.monitorFramePeriod                    # e.g. 1/60 s
    cross = make_cross(win, args.cross_size, args.cross_thickness)

    # 1) automatic check: window = real screen size, all targets inside it
    problems = check_resolution(win, args)
    if problems and not args.skip_checks:
        for p in problems:
            print("Resolution check FAILED:", p)
        print("Fix it, or run with --skip-checks to ignore.")
        win.close()
        core.quit()

    # 2) visual check: the experimenter confirms all targets and the frame are visible
    if not args.skip_checks and not visual_check(win, cross, positions, aspect):
        print("Visual check rejected (Escape) - nothing recorded.")
        win.close()
        core.quit()

    # wrap at 90 % of the real window width, so the text fits on any aspect ratio
    visual.TextStim(win, height=0.04, wrapWidth=0.9 * aspect, color="white",
                    text="Look at the cross and keep your eyes on it.\n"
                         "It will move a few times.\n\nPress space to start.").draw()
    win.flip()
    if "escape" in event.waitKeys(keyList=["space", "escape"]):
        win.close()
        core.quit()

    # full white screen first (logged as target "white"); larger than the window so no grey edge
    white = visual.Rect(win, width=aspect + 0.1, height=1.1, units="height",
                        fillColor="white", lineColor=None)
    if args.white_s > 0:
        seq = ["white"] + seq

    # start the cameras now (after space), so the recording covers exactly the task
    proc = None
    if args.capture:
        task_s = max(args.white_s, 0) + (len(seq) - (args.white_s > 0)) * args.duration
        rec_s = CAPTURE_LEAD_S + task_s + CAPTURE_TAIL_S + 1.0    # +1 s margin
        visual.TextStim(win, height=0.04, color="white", text="Starting cameras...").draw()
        win.flip()
        proc, err = start_capture(args, out_dir, rec_s)
        if err:
            print("Capture FAILED:", err)
            win.close()
            core.quit()
        win.flip()                                      # grey screen while the lead-in runs
        core.wait(CAPTURE_LEAD_S)

    rows = []
    aborted = False
    dropped = 0                                         # display refreshes missed during the targets
    last_flip = None
    for i, name in enumerate(seq):
        if name == "white":
            x, y = "", ""                               # no position: whole screen
            stims, duration = [white], args.white_s
        else:
            x, y = positions[name]
            for part in cross:
                part.pos = (x, y)
            stims, duration = cross, args.duration
        t_on = None
        while True:
            for s in stims:
                s.draw()
            win.flip()                                  # blocks until the screen refresh
            now = time.perf_counter()
            if last_flip is not None and now - last_flip > 1.5 * frame_s:
                dropped += round((now - last_flip) / frame_s) - 1
            last_flip = now
            if t_on is None:                            # first frame of this target = onset
                t_on, t_on_unix = now, time.time()
            if event.getKeys(keyList=["escape"]):
                aborted = True
                break
            # stop half a frame early, so the next target lands on the right refresh
            if now - t_on >= duration - frame_s / 2:
                break
        if rows:                                        # previous target ended when this one appeared
            rows[-1]["offset_perf_s"] = t_on
            rows[-1]["shown_s"] = t_on - rows[-1]["onset_perf_s"]
        rows.append({"index": i, "target": name, "x": x, "y": y, "onset_perf_s": t_on,
                     "offset_perf_s": "", "onset_unix_s": t_on_unix, "shown_s": ""})
        if aborted:
            break

    win.flip()                                          # blank grey screen = end of last target
    t_end = time.perf_counter()
    rows[-1]["offset_perf_s"] = t_end
    rows[-1]["shown_s"] = t_end - rows[-1]["onset_perf_s"]
    save(rows, out_path)

    if not aborted:
        visual.TextStim(win, height=0.04, color="white", text="Done, thank you!").draw()
        win.flip()
        core.wait(1.5)
    print(f"{len(rows)} targets shown{' (aborted)' if aborted else ''}, "
          f"display dropped {dropped} frames during the targets")
    print(f"Saved to {out_path}")

    if proc is not None:                                # let capture.py finish and save by itself
        visual.TextStim(win, height=0.04, color="white",
                        text="Saving the recording, please wait...").draw()
        win.flip()
        proc.wait()
        print(f"Recording {'saved' if proc.returncode == 0 else 'FAILED'} - all files in {out_dir}")
        problems = check_recording(out_dir)
        for p in problems:
            print("Recording check FAILED:", p)
        print("Recording check:", "NOT good enough - record again" if problems
              else "OK for pupil-centre measurement")
    win.close()
    core.quit()


if __name__ == "__main__":
    main()