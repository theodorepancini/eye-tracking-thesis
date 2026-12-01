"""
Visual check of the reference CGF detection on our own recordings.

Draws the detected pupil ellipse and center on EVERY frame, so you can see
whether the detection is correct. No annotations needed.

Outputs (next to the video, or in --out-dir):
  <name>_overlay.avi   every frame with the detection drawn on it
                       (step frame by frame in VLC with the E key)
  <name>_sheet.png     a grid of evenly spaced frames for a quick spot check

Colours: green = traditional detection, red = RITNet fallback,
         yellow text "NOT FOUND" = no pupil detected.

Usage (from the eye-tracking-thesis folder):
  python tools/overlay.py data/own/20261106_theo_fixed/cam0.avi                    # their original parameters
  python tools/overlay.py data/own/20261106_theo_fixed/cam0.avi --downscale 2       # best so far
  python tools/overlay.py data/own/20261106_theo_fixed/cam0.avi --downscale 1.9 --threshold 0.7   # decimals work
  python tools/overlay.py data/own/20261106_theo_fixed/cam0.avi --downscale 2 --show-mask --sheet 48
  python tools/overlay.py data/own/.../cam0.avi --downscale 2 --pupil-diameter 141 --only prior
  python tools/overlay.py data/own/REC/cam0.avi --downscale 2 --fused results/own_data/fused_per_frame_REC_cam0_tau0.8_ds2.csv
  python tools/overlay.py data/own/REC/cam0.avi --downscale 2 --gaze data/own/REC/gaze_cam0.csv

--show-mask puts what the detector sees next to each frame: the traditional
branch's binary mask, with every region outlined in the colour of the filter
that kept or rejected it:
  green = candidate, red = circularity too low, blue = wrong area, orange = too elongated
and, on frames that fell back to RITNet, RITNet's pupil pixels filled red.
Works together with --fused.

--fused (a fused_*.csv from fuse_confidence.py, made from the SAME video with the
same --downscale/--threshold) also draws where each of our checks puts the centre:
  blue diamond    = inter-eye   (where the other eye says it is)
  cyan square     = temporal    (line between the healthy frames before and after)
  magenta triangle = prediction (Kalman prediction from the eye's motion)
and a second label line with the fused score and each check's score in the same
colours ("-" = no value). A marker missing = that check had no reference there.
Markers are drawn on frames where the detector found nothing too.

--gaze (gaze_<cam>.csv from gaze_calibrate.py, for the SAME camera) adds a
screen panel on the right: the screen as the participant saw it at that frame,
redrawn from the fixation_*.csv in the same folder (grey background, the cross,
the white screen - exactly what fixation_task.py drew, timed to the refresh),
with the estimated gaze on top:
  orange ring = gaze from this eye (light dashed ring = frame not valid for gaze:
                not found, low confidence or duplicated camera frame)
  label       = target, gaze position and its distance to the target (screen heights)
The screen is redrawn instead of screen-recorded: the log already says what was
shown and when, and a screen recording would add CPU load and a second clock.

File names include the downscale factor, and tau when it is not 0.8,
so runs with different settings don't overwrite each other.

This only shows WHERE the detector put the pupil. Measured accuracy needs
ground truth.
"""
import argparse
import csv
import math
import sys
from pathlib import Path

import cv2
import numpy as np
from tqdm import tqdm

REPO_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_DIR / "experiments" / "b_own_data"))
# Reuses the same detector setup and parameter scaling as evaluate_own.py
from evaluate_own import CGFDetector, CGF_DIR, scale_parameters   # noqa: E402

import config                                                     # noqa: E402  their parameters (already scaled, same module)
from traditional_methods import _to_pupil_mask                    # noqa: E402  their morphology step

GREEN, RED, YELLOW, WHITE = (0, 200, 0), (0, 0, 255), (0, 255, 255), (255, 255, 255)
BLUE, ORANGE, GRAY = (255, 120, 0), (0, 140, 255), (128, 128, 128)
CYAN, MAGENTA, BLACK = (255, 255, 0), (255, 0, 255), (0, 0, 0)
LIGHT = (220, 220, 220)

# Our checks (fuse_confidence.py): column name, short label, colour, marker
CHECKS = [("inter", "I", BLUE, cv2.MARKER_DIAMOND),
          ("temporal", "T", CYAN, cv2.MARKER_SQUARE),
          ("prediction", "P", MAGENTA, cv2.MARKER_TRIANGLE_UP)]

# Screen panel (--gaze): fixation_task.py's defaults, used for recordings made
# before it logged the screen size and cross size
DEFAULT_SCREEN_ASPECT = 1920 / 1200
DEFAULT_CROSS_SIZE = 0.04
CROSS_THICKNESS = 0.006                  # fixation_task.py --cross-thickness default
SCREEN_GREY = 128                        # PsychoPy colour (0, 0, 0) = mid-grey


def small_size(w, h, factor):
    """Size of the shrunk image the detector sees; factor may be a decimal (1.9)."""
    return max(1, round(w / factor)), max(1, round(h / factor))


def detect_scaled(detector, gray, factor):
    """Run THEIR detector on an image shrunk by `factor` (decimals allowed), scale the result back.

    Same as evaluate_own.detect_downscaled, but works for e.g. 1.9 too.
    Scaled back per axis, since rounding makes the shrink slightly different in x and y.
    """
    if factor == 1:
        return detector.detect(gray)
    h, w = gray.shape[:2]
    size = small_size(w, h, factor)
    small = cv2.resize(gray, size, interpolation=cv2.INTER_AREA)
    res = dict(detector.detect(small))                # copy, so we can change it

    fx, fy = w / size[0], h / size[1]
    if res["center"] is not None:
        x, y = res["center"]
        res["center"] = (x * fx, y * fy)
    if res["ellipse"] is not None:
        (cx, cy), (a, b), ang = res["ellipse"]
        res["ellipse"] = ((cx * fx, cy * fy), (a * fx, b * fy), ang)
    res["diameter"] = res["diameter"] * (fx + fy) / 2   # NaN stays NaN
    if res.get("mask") is not None:
        res["mask"] = cv2.resize(res["mask"], (w, h), interpolation=cv2.INTER_NEAREST)
    return res


def aspect_ratio(cnt):
    """Long axis / short axis of the ellipse fitted to a contour (needs >= 5 points)."""
    _, axes, _ = cv2.fitEllipse(cnt)
    return max(axes) / max(min(axes), 1e-6)       # 1e-6 avoids dividing by zero


def mask_view(frame_gray, detector, factor=1, res=None):
    """Show what the detector sees: the traditional branch's binary mask and why each
    region was kept or rejected, plus RITNet's pupil on frames that fell back to it.

    Repeats their steps exactly: preprocess (gamma + CLAHE) -> adaptive mean
    threshold -> morphology -> external contours -> the same filters as
    pupil_geometry.extract_pupil_from_mask. Contour colours:
      green  = passes all filters (a pupil candidate)
      red    = rejected: circularity below MIN_CIRCULARITY
      blue   = rejected: area outside MIN/MAX_PUPIL_AREA
      orange = rejected: ellipse aspect ratio above MAX_ASPECT_RATIO
    On RITNet frames (res["method"] == "RITNet") the pixels RITNet labelled as pupil
    are filled red (the same red as the RITNet ellipse in the frame).
    """
    full_h, full_w = frame_gray.shape[:2]
    if factor != 1:   # the mask is computed on the same shrunk image the detector sees
        frame_gray = cv2.resize(frame_gray, small_size(full_w, full_h, factor), interpolation=cv2.INTER_AREA)

    pre = detector.preprocess(frame_gray)
    binary = cv2.adaptiveThreshold(pre, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY_INV,
                                   blockSize=config.ADAPTIVE_BLOCK_SIZE, C=config.ADAPTIVE_C)
    mask = _to_pupil_mask(binary)                                  # 0/1 after open/close
    mask_u8 = (mask * 255).astype(np.uint8)                        # 0/255, what OpenCV expects
    vis = cv2.cvtColor(mask_u8, cv2.COLOR_GRAY2BGR) // 3           # dim white = dark pixels
    contours, _ = cv2.findContours(mask_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    for cnt in contours:
        area = cv2.contourArea(cnt)
        perim = cv2.arcLength(cnt, True)
        if area < config.MIN_PUPIL_AREA / 4 or perim == 0:
            continue                                               # tiny specks: don't clutter the view
        circ = 4 * np.pi * area / perim ** 2                       # 1 = perfect circle

        # Same filter order as theirs: the first one that fails decides the colour
        if not (config.MIN_PUPIL_AREA <= area <= config.MAX_PUPIL_AREA):
            colour, why = BLUE, "area"
        elif circ < config.MIN_CIRCULARITY:
            colour, why = RED, "circ"
        elif len(cnt) >= 5 and aspect_ratio(cnt) > config.MAX_ASPECT_RATIO:
            colour, why = ORANGE, "aspect"
        else:
            colour, why = GREEN, "ok"

        cv2.drawContours(vis, [cnt], -1, colour, 2)
        x, y, _, _ = cv2.boundingRect(cnt)
        cv2.putText(vis, f"{why} c{circ:.2f} a{area / 1000:.0f}k", (x, max(y - 4, 12)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, colour, 1, cv2.LINE_AA)

    title = f"mask: block {config.ADAPTIVE_BLOCK_SIZE}, C {config.ADAPTIVE_C}"
    if factor != 1:   # enlarge for display next to the full frame
        vis = cv2.resize(vis, (full_w, full_h), interpolation=cv2.INTER_NEAREST)
        title += f", input 1/{factor:g}"
    if res is not None and res.get("found") and res.get("method") == "RITNet" and res.get("mask") is not None:
        pupil = np.asarray(res["mask"]) > 0                        # RITNet's pupil, full size
        if pupil.shape != vis.shape[:2]:
            pupil = cv2.resize(pupil.astype(np.uint8), (vis.shape[1], vis.shape[0]),
                               interpolation=cv2.INTER_NEAREST) > 0
        vis[pupil] = (vis[pupil] // 2 + np.array(RED, np.uint8) // 2)
        cv2.putText(vis, "red fill = RITNet pupil (used)", (8, 44), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                    WHITE, 1, cv2.LINE_AA)
    cv2.putText(vis, title, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55, WHITE, 1, cv2.LINE_AA)
    return vis


def outlined_text(img, text, org, colour, scale=0.55):
    """Text with a thick black outline underneath (readable on any background).
    Returns the x position right after the text."""
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, BLACK, 3, cv2.LINE_AA)
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, colour, 1, cv2.LINE_AA)
    return org[0] + cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, 1)[0][0]


def load_fused(path):
    """fused_*.csv (fuse_confidence.py) -> {frame: {column: float}} for the columns we draw."""
    cols = ["pred_x", "pred_y", "fused_confidence"] + [f"f_{n}" for n, *_ in CHECKS] + \
           [f"ref_{n}_{c}" for n, *_ in CHECKS for c in "xy"]
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f))
    missing = [c for c in cols if c not in rows[0]]
    if missing:
        sys.exit(f"{path} has no {missing[0]} column - rerun fuse_confidence.py (new version)")
    return {int(r["frame"]): {c: float(r[c]) for c in cols} for r in rows}


def draw_checks(img, fused):
    """Where each of our checks puts the centre, plus the fused score and per-check scores."""
    for name, _, colour, marker in CHECKS:
        x, y = fused[f"ref_{name}_x"], fused[f"ref_{name}_y"]
        if not (math.isnan(x) or math.isnan(y)):
            cv2.drawMarker(img, (int(round(x)), int(round(y))), BLACK, marker, 16, 3, cv2.LINE_AA)
            cv2.drawMarker(img, (int(round(x)), int(round(y))), colour, marker, 16, 1, cv2.LINE_AA)

    # Second label line: fused score, then each check's score in its marker colour
    fused_score = fused["fused_confidence"]
    x = outlined_text(img, "fused " + ("-" if math.isnan(fused_score) else f"{fused_score:.2f}"),
                      (8, 44), WHITE)
    for name, short, colour, _ in CHECKS:
        v = fused[f"f_{name}"]
        x = outlined_text(img, f"  {short} " + ("-" if math.isnan(v) else f"{v:.2f}"), (x, 44), colour)

    # Legend, bottom left
    h = img.shape[0]
    x = 8
    for name, _, colour, marker in CHECKS:
        cv2.drawMarker(img, (x + 6, h - 14), BLACK, marker, 12, 3, cv2.LINE_AA)
        cv2.drawMarker(img, (x + 6, h - 14), colour, marker, 12, 1, cv2.LINE_AA)
        x = outlined_text(img, name, (x + 16, h - 9), colour, 0.45) + 14


def draw(frame_gray, res, idx, fused=None):
    """Return a colour image with the detection drawn on it (and our checks, if `fused`)."""
    img = cv2.cvtColor(frame_gray, cv2.COLOR_GRAY2BGR)
    colour = GREEN if res["method"] == "traditional" else RED
    if res["found"] and res["ellipse"] is not None:
        cv2.ellipse(img, res["ellipse"], colour, 1, cv2.LINE_AA)          # pupil boundary
        x, y = res["center"]
        center = (int(round(x)), int(round(y)))                           # pixel coordinates must be ints
        cv2.drawMarker(img, center, colour, cv2.MARKER_CROSS, 10, 1)      # pupil center
        label = f"#{idx} {res['method']} conf {res['confidence']:.2f} d {res['diameter']:.0f}px"
    else:
        label = f"#{idx} NOT FOUND (conf {res['confidence']:.2f})"
        colour = YELLOW
    # Draw the text twice: thick black outline first, then the colour on top (readable on any background)
    cv2.putText(img, label, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 3, cv2.LINE_AA)
    cv2.putText(img, label, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55, colour, 1, cv2.LINE_AA)
    if fused is not None:
        draw_checks(img, fused)
    return img


# ------------------------------------------------------ screen panel (--gaze) ----

def load_gaze(path):
    """gaze_<cam>.csv (gaze_calibrate.py) -> {video frame: (t_s, gaze_x, gaze_y, valid)}."""
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f))
    if not rows or "gaze_x" not in rows[0] or "frame" not in rows[0]:
        sys.exit(f"{path} is not a gaze_<cam>.csv from gaze_calibrate.py")
    return {int(r["frame"]): (float(r["t_s"]), float(r["gaze_x"]), float(r["gaze_y"]), r["valid"] == "True")
            for r in rows}


def load_screen_log(gaze_path, given):
    """What was on screen and when: rows of fixation_*.csv, plus screen aspect and cross size."""
    path = given
    if path is None:
        found = sorted(gaze_path.parent.glob("fixation_*.csv"))
        if len(found) != 1:
            sys.exit(f"Need exactly one fixation_*.csv next to {gaze_path.name} (found {len(found)}), "
                     "or give it with --fixation")
        path = found[0]
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f))
    first = rows[0]
    aspect, cross = DEFAULT_SCREEN_ASPECT, DEFAULT_CROSS_SIZE
    if first.get("screen_w_px"):                       # logged by newer fixation_task.py
        aspect = float(first["screen_w_px"]) / float(first["screen_h_px"])
        cross = float(first["cross_size"])
    else:
        print(f"{path.name} has no screen size (older recording): assuming {aspect:.2f} aspect, "
              f"cross {cross} - use --screen-aspect if that is wrong")
    shown = [{"target": r["target"],
              "xy": None if r["x"] == "" else (float(r["x"]), float(r["y"])),
              "onset": float(r["onset_perf_s"]),
              "offset": float(r["offset_perf_s"]) if r["offset_perf_s"] else math.inf}
             for r in rows]
    return shown, aspect, cross


def on_screen(shown, t):
    """The fixation_*.csv row shown at time t (None = before/after the task: grey)."""
    for s in shown:
        if s["onset"] <= t < s["offset"]:
            return s
    return None


def screen_panel(height, aspect, cross, shown_now, gaze):
    """The screen as the participant saw it, scaled to `height` px, with the gaze drawn on it.

    Height units (PsychoPy 'height', as in fixation_task.py): (0, 0) = centre,
    1 = screen height, +y = up. Image px: x = W/2 + x*H, y = H/2 - y*H.
    """
    W, H = int(round(height * aspect)), height
    to_px = lambda x, y: (int(round(W / 2 + x * H)), int(round(H / 2 - y * H)))   # noqa: E731
    img = np.full((H, W, 3), SCREEN_GREY, np.uint8)
    label = "screen: before/after task"
    xy = None
    if shown_now is not None:
        label = f"screen: {shown_now['target']}"
        xy = shown_now["xy"]
        if xy is None:                                 # the white screen
            img[:] = 255
        else:                                          # the cross, same size as fixation_task.py drew it
            cx, cy = to_px(*xy)
            half, thick = max(1, round(cross * H / 2)), max(1, round(CROSS_THICKNESS * H / 2))
            cv2.rectangle(img, (cx - half, cy - thick), (cx + half, cy + thick), BLACK, -1)
            cv2.rectangle(img, (cx - thick, cy - half), (cx + thick, cy + half), BLACK, -1)

    t, gx, gy, valid = gaze if gaze is not None else (math.nan, math.nan, math.nan, False)
    if math.isfinite(gx) and math.isfinite(gy):
        p = to_px(gx, gy)
        r = max(6, H // 30)
        if valid:
            cv2.circle(img, p, r, BLACK, 4, cv2.LINE_AA)
            cv2.circle(img, p, r, ORANGE, 2, cv2.LINE_AA)
        else:                                          # dashed light ring = not a valid gaze sample
            for a in range(0, 360, 40):                # (visible on the grey AND the white screen)
                cv2.ellipse(img, p, (r, r), 0, a, a + 20, BLACK, 4, cv2.LINE_AA)
                cv2.ellipse(img, p, (r, r), 0, a, a + 20, LIGHT, 2, cv2.LINE_AA)
        label += f"  gaze ({gx:+.2f}, {gy:+.2f})"
        if xy is not None:
            label += f"  off {math.hypot(gx - xy[0], gy - xy[1]):.3f} h"
        if not valid:
            label += "  [not valid]"
    else:
        label += "  gaze: none"
    cv2.rectangle(img, (0, 0), (W - 1, H - 1), WHITE, 1)   # screen edge
    outlined_text(img, label, (8, 22), WHITE, 0.5)
    outlined_text(img, "orange = gaze (h = screen heights)", (8, H - 9), ORANGE, 0.45)
    return img


def main():
    ap = argparse.ArgumentParser(description="Draw CGF detections on a video for visual checking")
    ap.add_argument("video", type=Path)
    ap.add_argument("--sheet", type=int, default=24, help="number of frames in the spot-check grid")
    ap.add_argument("--threshold", type=float, default=0.8)
    ap.add_argument("--pupil-diameter", type=float, default=None,
                    help="adjust size limits / expected size (see evaluate_own.py)")
    ap.add_argument("--only", choices=["area", "prior"], default="area",
                    help="with --pupil-diameter: 'area' (default) or 'prior' (see evaluate_own.py)")
    ap.add_argument("--downscale", type=float, default=1,
                    help="shrink input before detection, decimals allowed (2 worked best)")
    ap.add_argument("--show-mask", action="store_true",
                    help="show what the detector sees next to each frame: the traditional "
                         "branch's binary mask, and RITNet's pupil on fallback frames")
    ap.add_argument("--fused", type=Path, default=None,
                    help="fused_*.csv from fuse_confidence.py for this video: also draw where "
                         "our checks put the centre")
    ap.add_argument("--gaze", type=Path, default=None,
                    help="gaze_<cam>.csv from gaze_calibrate.py for this camera: add a panel with "
                         "the screen and where the eye looks on it")
    ap.add_argument("--fixation", type=Path, default=None,
                    help="with --gaze: fixation_*.csv (default: the one next to the gaze CSV)")
    ap.add_argument("--screen-aspect", type=float, default=None,
                    help="with --gaze: screen width/height, only for recordings that didn't log it")
    ap.add_argument("--max-frames", type=int, default=None)
    ap.add_argument("--out-dir", type=Path, default=None, help="default: next to the video")
    args = ap.parse_args()

    if not args.video.exists():
        sys.exit(f"Video not found: {args.video}")
    fused = load_fused(args.fused) if args.fused else None
    gaze = shown = None
    if args.gaze:
        if not args.gaze.exists():
            sys.exit(f"Gaze CSV not found: {args.gaze}")
        gaze = load_gaze(args.gaze)
        shown, screen_aspect, cross = load_screen_log(args.gaze, args.fixation)
        screen_aspect = args.screen_aspect or screen_aspect
        cam = args.gaze.stem.replace("gaze_", "")
        if cam != args.video.stem:
            print(f"WARNING: gaze file is for '{cam}' but the video is '{args.video.stem}'")
    if args.pupil_diameter:
        scale_parameters(args.pupil_diameter, args.only)
    detector = CGFDetector(weights_path=str(CGF_DIR / "best_model_finetune_v2_ep122_miou9524.pkl"),
                           threshold=args.threshold)

    out_dir = args.out_dir or args.video.parent
    out_dir.mkdir(parents=True, exist_ok=True)

    # File names describe the run, so runs don't overwrite each other
    stem = args.video.stem
    if args.downscale != 1:
        stem += f"_ds{args.downscale:g}"
    if args.threshold != 0.8:
        stem += f"_tau{args.threshold:g}"
    if args.pupil_diameter:
        stem += f"_d{args.pupil_diameter:g}_{args.only}"
    if args.show_mask:
        stem += "_mask"
    if fused:
        stem += "_fused"
    if gaze:
        stem += "_gaze"

    cap = cv2.VideoCapture(str(args.video))
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if args.max_frames:
        n = min(n, args.max_frames)
    fps = cap.get(cv2.CAP_PROP_FPS) or 60
    # Frame numbers for the spot-check grid: --sheet frames, evenly spread over the video
    sheet_idx = set(np.linspace(0, max(n - 1, 0), min(args.sheet, n)).astype(int).tolist())

    writer = None
    sheet_imgs = []
    counts = {"traditional": 0, "RITNet": 0, "not_found": 0}
    mismatched = 0                               # frames where the fused CSV saw a different centre
    frame_w = None                               # width of the eye image alone (for the sheet layout)
    for i in tqdm(range(n), desc=args.video.name):
        ok, frame = cap.read()
        if not ok:
            break
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if frame.ndim == 3 else frame
        frame_w = gray.shape[1]
        res = detect_scaled(detector, gray, args.downscale)

        outcome = res["method"] if res["found"] else "not_found"
        counts[outcome] += 1

        row = fused.get(i) if fused else None
        if row is not None and res["found"] and res["center"] is not None and \
                not math.isnan(row["pred_x"]) and \
                math.hypot(res["center"][0] - row["pred_x"], res["center"][1] - row["pred_y"]) > 1:
            mismatched += 1
        img = draw(gray, res, i, row)
        if args.show_mask:
            img = np.hstack([img, mask_view(gray, detector, args.downscale, res)])   # frame | mask side by side
        if gaze is not None:                     # ... | screen with the gaze on it
            g = gaze.get(i)
            now = on_screen(shown, g[0]) if g is not None else None
            img = np.hstack([img, screen_panel(img.shape[0], screen_aspect, cross, now, g)])
        if writer is None:                       # create on first frame, so size is the real one
            h, w = img.shape[:2]
            writer = cv2.VideoWriter(str(out_dir / f"{stem}_overlay.avi"),
                                     cv2.VideoWriter_fourcc(*"MJPG"), fps, (w, h))
        writer.write(img)
        if i in sheet_idx:
            sheet_imgs.append(img)
    cap.release()
    if writer:
        writer.release()

    # Spot-check grid: about 6 eye images wide (fewer columns when panels are added),
    # frames shrunk to half size
    if sheet_imgs:
        h, w = sheet_imgs[0].shape[:2]
        cols = max(1, round(6 * frame_w / w))
        tiles = [cv2.resize(t, (w // 2, h // 2)) for t in sheet_imgs]
        while len(tiles) % cols:
            tiles.append(np.zeros_like(tiles[0]))   # pad with black tiles so the last row is full
        rows = [np.hstack(tiles[r:r + cols]) for r in range(0, len(tiles), cols)]   # one image per grid row
        cv2.imwrite(str(out_dir / f"{stem}_sheet.png"), np.vstack(rows))

    total = sum(counts.values())
    print(f"\n{total} frames: traditional {counts['traditional']}, RITNet {counts['RITNet']}, "
          f"not found {counts['not_found']}")
    if mismatched:
        print(f"WARNING: on {mismatched} frames the detection differs from the one in {args.fused.name} "
              f"by > 1 px - was that CSV made from this video with the same --downscale/--threshold?")
    print(f"Saved {out_dir / (stem + '_overlay.avi')}")
    print(f"Saved {out_dir / (stem + '_sheet.png')}")


if __name__ == "__main__":
    main()