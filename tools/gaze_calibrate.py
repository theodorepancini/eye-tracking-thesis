"""
Pupil centre -> gaze on screen: calibrate, validate and apply (NumPy only).

Input per recording session (data/own/<date_time>/, as made by
tools/fixation_task.py --capture):
  fixation_<participant>.csv   where each target was, when, and its role
                               (calibration / validation), perf_counter clock
  cam<N>_frames.csv            video frame -> t_s (same clock), from capture.py
  + per camera: the pupil detector's per-frame CSV (evaluate_own.py output:
    columns frame, found, confidence, pred_x, pred_y). One video per file.

Method (2D regression, e.g. Blignaut 2014; Cerrolaza et al. 2012):
  1. label every frame with the target shown at its time t_s
  2. keep clean fixation samples:
       - skip the first --skip-s after each target appears (eye still moving)
       - drop not-found / low-confidence frames and duplicated camera frames
         (mean_abs_diff == 0 in cam<N>_frames.csv: an old image, new timestamp)
       - drop outliers per target: samples further than OUTLIER_MAD_K x the
         median distance from the target's median pupil centre (blinks, half-
         closed lids, small saccades away from the cross)
       - drop the white screen and (by default) the first target after it
         (pupil-size artefact: the pupil centre shifts while pupil size changes)
  3. one point per screen POSITION: median pupil centre over its samples
     (the centre is shown many times but counts once)
  4. fit per eye on the CALIBRATION positions, one function for screen x and one for y:
       affine  [1, u, v]                     needs >= 3 positions
       poly2   [1, u, v, uv, u^2, v^2]       needs >= 6, use >= 9 well spread
     u, v = normalised pupil centre. --model auto (default) picks the model and
     ridge strength with the lowest leave-one-position-out error (ridge often
     beats plain least squares on noisy data).
  5. evaluate (per target, then averaged):
       accuracy  = distance between mean gaze and the target
       precision = RMS of sample-to-sample distances (consecutive frames) and
                   STD = sqrt(var x + var y)
     fit: calibration targets (in-sample, optimistic), leave-one-position-out,
          and VALIDATION targets (never fitted: the number to report)
     apply on another recording = validation of the whole calibration.
  Sanity checks: camera and task clocks overlap; saccade latency (time from a
  target appearing to the eye being half-way there) is plausible - a negative
  or tiny latency means the timestamps are misaligned; centre drift over the
  recording (camera slipping relative to the eye).
  Both eyes are mapped separately; binocular gaze = mean of the two eyes,
  matched by time (nearest frame within half a frame).

Units: screen positions are in PsychoPy 'height' units (screen height = 1,
centre = 0, as in fixation_task.py). With --screen-height-cm and --distance-cm
errors are reported in degrees of visual angle (standard for eye trackers);
otherwise in height units (h).

Usage (from the eye-tracking-thesis folder):
  # calibrate on one session
  python tools/gaze_calibrate.py fit --session data/own/20261124_150000 \
      --pupil cam0=results/own_data/per_frame_20261124_150000_cam0_tau0.8_ds2.csv \
              cam1=results/own_data/per_frame_20261124_150000_cam1_tau0.8_ds2.csv \
      --min-conf 0.8 --screen-height-cm 30 --distance-cm 60
  # use the model on another session (validates too, if it has a fixation CSV)
  python tools/gaze_calibrate.py apply --model data/own/20261124_150000/gaze_model.json \
      --session data/own/20261124_151500 --pupil cam0=... cam1=...
Options: --model auto|affine|poly2, --ridge 0.01, --skip-s 0.5, --min-conf 0.8,
         --conf-column confidence, --keep-first-after-white

Output (in the session folder, or --out-dir):
  gaze_model.json         (fit) coefficients + settings, used by 'apply'
  gaze_report.json        accuracy/precision per eye, per target, binocular, checks
  gaze_<cam>.csv          per frame: t_s, pupil, confidence, valid, outlier, target, gaze x/y
  gaze_binocular.csv      per frame of the first eye: both eyes + mean gaze

Tests: python -m unittest discover -s tests -v
"""
import argparse
import csv
import json
import math
import sys
from datetime import datetime
from pathlib import Path

import numpy as np

MIN_SAMPLES_PER_TARGET = 10     # fewer clean frames than this -> position not used for fitting
PAIR_TOLERANCE_S = 0.5 / 60     # binocular: frames of the two eyes count as simultaneous within half a frame
OUTLIER_MAD_K = 5.0             # outlier: further than K x the median distance from the target's median
OUTLIER_MIN_PX = 3.0            # ...but never closer than this (very steady fixations have a tiny median)
RIDGE_CANDIDATES = (0.0, 0.01, 0.1, 1.0)   # tried for poly2 by --model auto
LATENCY_OK_S = (0.08, 0.6)      # plausible saccade latency (target onset -> eye half-way)
SACCADE_MARGIN_S = 0.15         # --skip-s should exceed latency + this (the saccade itself)
N_TERMS = {"affine": 3, "poly2": 6}


# ---------------------------------------------------------------- mapping ----

def design(uv, model):
    """Polynomial terms of the (normalised) pupil centre, one row per sample."""
    u, v = uv[:, 0], uv[:, 1]
    cols = [np.ones_like(u), u, v]
    if model == "poly2":
        cols += [u * v, u ** 2, v ** 2]
    return np.column_stack(cols)


def solve(A, b, ridge):
    """Least squares (ridge = 0) or ridge regression. The offset is not shrunk."""
    if ridge == 0:
        return np.linalg.lstsq(A, b, rcond=None)[0]
    P = np.eye(A.shape[1])
    P[0, 0] = 0.0
    return np.linalg.solve(A.T @ A + ridge * P, A.T @ b)


class EyeMap:
    """Maps pupil centre (image px) to screen position (height units) for one eye."""

    def __init__(self, model, mean, scale, coef_x, coef_y, ridge=0.0):
        self.model = model
        self.ridge = ridge
        self.mean = np.asarray(mean, float)
        self.scale = np.asarray(scale, float)
        self.coef_x = np.asarray(coef_x, float)
        self.coef_y = np.asarray(coef_y, float)

    @classmethod
    def fit(cls, pupil_xy, target_xy, model, ridge):
        # Normalise so the terms have similar size: better conditioned, and the
        # ridge penalty means the same for x and y
        mean = pupil_xy.mean(axis=0)
        scale = pupil_xy.std(axis=0)
        scale[scale == 0] = 1.0
        A = design((pupil_xy - mean) / scale, model)
        return cls(model, mean, scale, solve(A, target_xy[:, 0], ridge),
                   solve(A, target_xy[:, 1], ridge), ridge)

    def predict(self, pupil_xy):
        A = design((pupil_xy - self.mean) / self.scale, self.model)
        return np.column_stack([A @ self.coef_x, A @ self.coef_y])

    def to_dict(self):
        return {"model": self.model, "ridge": self.ridge, "mean": self.mean.tolist(),
                "scale": self.scale.tolist(), "coef_x": self.coef_x.tolist(), "coef_y": self.coef_y.tolist()}

    @classmethod
    def from_dict(cls, d):
        return cls(d["model"], d["mean"], d["scale"], d["coef_x"], d["coef_y"], d.get("ridge", 0.0))


# ---------------------------------------------------------------- loading ----

def read_csv(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def find_fixation_csv(session, given):
    if given:
        return given
    files = sorted(session.glob("fixation_*.csv"))
    if len(files) > 1:
        sys.exit(f"Several fixation_*.csv in {session}, choose one with --fixation")
    return files[0] if files else None


def load_targets(path, keep_first_after_white):
    """Cross targets with position, time window and role. The white screen is not a target."""
    targets = []
    prev = None
    for r in read_csv(path):
        name = r["target"]
        after_white = prev == "white"
        prev = name
        if name == "white" or r["x"] == "" or r["offset_perf_s"] == "":
            continue
        if after_white and not keep_first_after_white:
            continue                                   # pupil still changing size after white
        targets.append({"index": int(r["index"]), "name": name,
                        "xy": (float(r["x"]), float(r["y"])),
                        "onset": float(r["onset_perf_s"]), "offset": float(r["offset_perf_s"]),
                        # older fixation CSVs have no role column: all calibration
                        "role": r.get("role") or "calibration"})
    return targets


def load_eye(pupil_csv, frames_csv, conf_column):
    """Pupil detector output joined with capture.py's timestamps, as NumPy arrays."""
    t_of_frame, duplicate = {}, set()
    for r in read_csv(frames_csv):
        vf = int(r["video_frame"])
        if vf >= 0:                                    # -1 = frame not in the video file
            t_of_frame[vf] = float(r["t_s"])
            if r.get("mean_abs_diff") not in (None, "", "nan") and float(r["mean_abs_diff"]) == 0:
                duplicate.add(vf)                      # same image as the previous frame

    rows = read_csv(pupil_csv)
    if not rows:
        sys.exit(f"{pupil_csv} is empty")
    if conf_column not in rows[0]:
        sys.exit(f"{pupil_csv} has no column '{conf_column}'. Columns: {', '.join(rows[0])}")
    if len({r.get("video", "") for r in rows}) > 1:
        sys.exit(f"{pupil_csv} contains several videos - run the detector on one camera per file")
    frame, t, xy, conf, found, dup = [], [], [], [], [], []
    for r in rows:
        i = int(r["frame"])
        if i not in t_of_frame:
            continue
        frame.append(i)
        t.append(t_of_frame[i])
        xy.append((float(r["pred_x"]), float(r["pred_y"])))   # 'nan' parses to NaN
        conf.append(float(r[conf_column]))
        found.append(r.get("found", "True") == "True")
        dup.append(i in duplicate)
    if not frame:
        sys.exit(f"No frames of {pupil_csv} match {frames_csv} - wrong camera or session?")
    order = np.argsort(t)                              # time order (it normally already is)
    return {"frame": np.array(frame)[order], "t": np.array(t)[order],
            "xy": np.array(xy, float)[order], "conf": np.array(conf, float)[order],
            "found": np.array(found)[order], "duplicate": np.array(dup)[order]}


def parse_pupil_args(items, session):
    """'cam0=path' -> {'cam0': (pupil_csv, frames_csv)}"""
    eyes = {}
    for item in items:
        if "=" not in item:
            sys.exit(f"--pupil expects cam<N>=<per_frame.csv>, got '{item}'")
        cam, path = item.split("=", 1)
        frames = session / f"{cam}_frames.csv"
        for p in (Path(path), frames):
            if not p.exists():
                sys.exit(f"Not found: {p}")
        eyes[cam] = (Path(path), frames)
    return eyes


# ------------------------------------------------------------ preparation ----

def label_and_filter(eye, targets, skip_s, min_conf):
    """Which target each frame belongs to (-1 = none), which samples are valid
    (detector) and which are outliers within their target. 'use' = valid and not outlier."""
    eye["target"] = np.full(len(eye["t"]), -1)
    for k, tg in enumerate(targets):
        in_window = (eye["t"] >= tg["onset"] + skip_s) & (eye["t"] < tg["offset"])
        eye["target"][in_window] = k
    eye["valid"] = (eye["found"] & ~eye["duplicate"] & np.all(np.isfinite(eye["xy"]), axis=1)
                    & (eye["conf"] >= min_conf))

    # Per target: distance of each sample from the target's median pupil centre.
    # Steady fixation -> small spread; blinks / looking away -> far out.
    eye["outlier"] = np.zeros(len(eye["t"]), bool)
    for k in range(len(targets)):
        sel = np.flatnonzero((eye["target"] == k) & eye["valid"])
        if len(sel) < 3:
            continue
        xy = eye["xy"][sel]
        d = np.linalg.norm(xy - np.median(xy, axis=0), axis=1)
        limit = max(OUTLIER_MAD_K * np.median(d), OUTLIER_MIN_PX)
        eye["outlier"][sel[d > limit]] = True
    eye["use"] = eye["valid"] & ~eye["outlier"]


def position_medians(eye, targets, role=None):
    """{screen position: median pupil centre} over all targets at that position
    (optionally only targets with the given role) with enough clean samples."""
    by_position = {}
    for k, tg in enumerate(targets):
        if role is None or tg["role"] == role:
            by_position.setdefault(tg["xy"], []).append(k)
    out = {}
    for xy, ks in by_position.items():
        sel = np.isin(eye["target"], ks) & eye["use"]
        if sel.sum() >= MIN_SAMPLES_PER_TARGET:
            out[xy] = (np.median(eye["xy"][sel], axis=0), ks)
    return out


def calibration_points(eye, targets):
    """Arrays (pupil, screen) of the calibration positions, and the target indices used."""
    med = position_medians(eye, targets, role="calibration")
    pupil = np.array([m for m, _ in med.values()]).reshape(-1, 2)
    screen = np.array(list(med.keys()), float).reshape(-1, 2)
    used = sorted(k for _, ks in med.values() for k in ks)
    return pupil, screen, used


# ------------------------------------------------------------- evaluation ----

def to_units(xy, geometry):
    """Height units -> degrees (azimuth, elevation) if the screen geometry is known.

    Small differences in this space are angles of visual angle.
    """
    if geometry is None:
        return xy
    h_cm, d_cm = geometry["screen_height_cm"], geometry["distance_cm"]
    x_cm, y_cm = xy[:, 0] * h_cm, xy[:, 1] * h_cm
    az = np.degrees(np.arctan2(x_cm, d_cm))
    el = np.degrees(np.arctan2(y_cm, np.hypot(x_cm, d_cm)))
    return np.column_stack([az, el])


def precision(gaze_u, frames):
    """RMS of sample-to-sample distances (consecutive frames only) and STD."""
    consecutive = np.diff(frames) == 1
    rms = math.nan
    if consecutive.any():
        d = np.linalg.norm(np.diff(gaze_u, axis=0)[consecutive], axis=1)
        rms = float(np.sqrt(np.mean(d ** 2)))
    std = float(np.sqrt(gaze_u[:, 0].var() + gaze_u[:, 1].var()))
    return rms, std


def evaluate(gaze, target_idx, use, frames, targets, geometry, role=None):
    """Accuracy and precision per target (optionally only one role) and averaged.

    Also centre drift: how far the mean gaze on the centre target moves over the
    recording (the camera slipping relative to the eye shows up here).
    """
    per_target = []
    for k, tg in enumerate(targets):
        if role is not None and tg["role"] != role:
            continue
        sel = (target_idx == k) & use & np.all(np.isfinite(gaze), axis=1)
        if sel.sum() < 2:
            continue
        g = to_units(gaze[sel], geometry)
        t = to_units(np.array([tg["xy"]]), geometry)[0]
        rms, std = precision(g, frames[sel])
        per_target.append({"target": tg["name"], "index": tg["index"], "role": tg["role"],
                           "samples": int(sel.sum()), "mean_gaze_units": g.mean(axis=0).tolist(),
                           "accuracy": float(np.linalg.norm(g.mean(axis=0) - t)),
                           "precision_rms_s2s": rms, "precision_std": std})
    result = {"per_target": per_target, "accuracy_mean": math.nan, "accuracy_max": math.nan,
              "precision_rms_s2s": math.nan, "precision_std": math.nan, "centre_drift_max": math.nan}
    if per_target:
        acc = [p["accuracy"] for p in per_target]
        result.update({
            "accuracy_mean": float(np.mean(acc)), "accuracy_max": float(np.max(acc)),
            "precision_rms_s2s": float(np.nanmedian([p["precision_rms_s2s"] for p in per_target])),
            "precision_std": float(np.median([p["precision_std"] for p in per_target]))})
        centres = [np.array(p["mean_gaze_units"]) for p in per_target if p["target"] == "centre"]
        if len(centres) >= 2:
            result["centre_drift_max"] = float(max(np.linalg.norm(c - centres[0]) for c in centres[1:]))
    return result


def leave_one_position_out(pupil, screen, model, ridge, geometry):
    """Fit without one position, test on it - for every position. Honest error estimate."""
    if len(pupil) - 1 < N_TERMS[model]:
        return None                                    # too few positions left to fit
    errors = []
    for k in range(len(pupil)):
        keep = np.arange(len(pupil)) != k
        m = EyeMap.fit(pupil[keep], screen[keep], model, ridge)
        pred = to_units(m.predict(pupil[k:k + 1]), geometry)[0]
        errors.append(float(np.linalg.norm(pred - to_units(screen[k:k + 1], geometry)[0])))
    return {"accuracy_mean": float(np.mean(errors)), "accuracy_max": float(np.max(errors)),
            "per_position": errors}


def select_model(pupil, screen, requested, ridge, geometry):
    """Pick model and ridge strength. Returns (model, ridge, leave-one-out result, candidates).

    auto: every candidate that leave-one-position-out can test is scored; the
    lowest mean error wins (ties: the simpler one, which is listed first).
    """
    if requested != "auto":
        r = 0.0 if ridge is None else ridge
        return requested, r, leave_one_position_out(pupil, screen, requested, r, geometry), []
    candidates = [("affine", 0.0 if ridge is None else ridge)]
    candidates += [("poly2", r) for r in (RIDGE_CANDIDATES if ridge is None else (ridge,))]
    scored = []
    for model, r in candidates:
        loto = leave_one_position_out(pupil, screen, model, r, geometry)
        if loto is not None:
            scored.append({"model": model, "ridge": r, "loo_accuracy_mean": loto["accuracy_mean"],
                           "_loto": loto})
    if not scored:                                     # 3 positions: affine fits, nothing to compare
        return "affine", candidates[0][1], None, []
    best = min(scored, key=lambda c: c["loo_accuracy_mean"])
    table = [{k: v for k, v in c.items() if k != "_loto"} for c in scored]
    return best["model"], best["ridge"], best["_loto"], table


def saccade_latencies(eye, targets):
    """Time from each target appearing until the pupil is half-way to its new position.

    Uses back-to-back targets at different positions. The eye cannot react to a
    target before it appears, so latencies near zero or negative mean the camera
    and task timestamps are misaligned; ~0.15-0.4 s is normal.
    """
    med = {xy: m for xy, (m, _) in position_medians(eye, targets).items()}
    lat = []
    for k in range(1, len(targets)):
        prev, cur = targets[k - 1], targets[k]
        if abs(cur["onset"] - prev["offset"]) > 0.005:
            continue                                   # not shown right after each other
        a, b = prev["xy"], cur["xy"]
        if a == b or a not in med or b not in med:
            continue
        v = med[b] - med[a]
        if v @ v < 1.0:                                # pupil barely moves: can't time it
            continue
        win = (eye["t"] >= cur["onset"] - 0.3) & (eye["t"] <= cur["onset"] + 1.0) & eye["valid"]
        progress = (eye["xy"][win] - med[a]) @ v / (v @ v)      # 0 = old position, 1 = new
        crossed = np.flatnonzero(progress >= 0.5)
        if len(crossed):
            lat.append(float(eye["t"][win][crossed[0]] - cur["onset"]))
    return np.array(lat)


def latency_check(lat, skip_s):
    """Summary + warnings for the saccade latencies."""
    if len(lat) == 0:
        return {"n": 0}, ["no target jumps could be timed (too few clean samples?)"]
    summary = {"n": int(len(lat)), "median_s": float(np.median(lat)),
               "p05_s": float(np.percentile(lat, 5)), "p95_s": float(np.percentile(lat, 95))}
    warnings = []
    if summary["median_s"] < LATENCY_OK_S[0]:
        warnings.append(f"median saccade latency {summary['median_s'] * 1000:.0f} ms: the eye 'moves' "
                        "before/as the target appears -> task and camera timestamps are misaligned "
                        "(run both on the same computer, check capture.py timestamps)")
    elif summary["median_s"] > LATENCY_OK_S[1]:
        warnings.append(f"median saccade latency {summary['median_s'] * 1000:.0f} ms is long: "
                        "participant not following the cross, or a timestamp offset")
    if summary["p95_s"] + SACCADE_MARGIN_S > skip_s:
        warnings.append(f"slow saccades end ~{summary['p95_s'] + SACCADE_MARGIN_S:.2f} s after onset "
                        f"but --skip-s is {skip_s}: raise --skip-s")
    return summary, warnings


def binocular(eyes, gazes):
    """Pair each frame of the first eye with the nearest frame of the second eye in time."""
    cams = list(eyes)
    if len(cams) < 2:
        return None
    a, b = eyes[cams[0]], eyes[cams[1]]
    ga, gb = gazes[cams[0]], gazes[cams[1]]
    order = np.argsort(b["t"])
    tb = b["t"][order]
    if len(tb) == 1:
        nearest = np.zeros(len(a["t"]), int)
    else:
        pos = np.clip(np.searchsorted(tb, a["t"]), 1, len(tb) - 1)
        left, right = tb[pos - 1], tb[pos]
        nearest = np.where(np.abs(a["t"] - left) <= np.abs(a["t"] - right), pos - 1, pos)
    j = order[nearest]                                 # index into b for every frame of a
    paired = np.abs(b["t"][j] - a["t"]) <= PAIR_TOLERANCE_S
    ok_a = a["use"] if "use" in a else a["valid"]
    ok_b = (b["use"] if "use" in b else b["valid"])[j] & paired
    ga = np.where(ok_a[:, None], ga, np.nan)          # unusable frames -> no gaze
    g_b = np.where(ok_b[:, None], gb[j], np.nan)
    # both eyes -> mean; one eye -> that eye; none -> NaN
    mean = np.where((ok_a & ok_b)[:, None], (ga + g_b) / 2,
                    np.where(ok_a[:, None], ga, np.where(ok_b[:, None], g_b, np.nan)))
    both = ok_a & ok_b
    return {"cams": cams, "t": a["t"], "frame": a["frame"], "target": a["target"],
            "gaze_a": ga, "gaze_b": g_b, "gaze": mean, "valid": ok_a | ok_b, "both": both}


# ---------------------------------------------------------------- output -----

def write_eye_csv(path, eye, gaze, targets):
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["frame", "t_s", "pupil_x", "pupil_y", "confidence", "valid", "outlier", "target",
                    "role", "gaze_x", "gaze_y"])
        for i in range(len(eye["t"])):
            k = eye["target"][i]
            w.writerow([eye["frame"][i], f"{eye['t'][i]:.6f}", eye["xy"][i, 0], eye["xy"][i, 1],
                        eye["conf"][i], bool(eye["valid"][i]), bool(eye["outlier"][i]),
                        targets[k]["name"] if k >= 0 else "", targets[k]["role"] if k >= 0 else "",
                        gaze[i, 0], gaze[i, 1]])


def write_binocular_csv(path, bino, targets):
    a, b = bino["cams"]
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["frame_" + a, "t_s", "target", f"gaze_x_{a}", f"gaze_y_{a}",
                    f"gaze_x_{b}", f"gaze_y_{b}", "gaze_x", "gaze_y", "both_eyes", "inter_eye_h"])
        inter = np.linalg.norm(bino["gaze_a"] - bino["gaze_b"], axis=1)
        for i in range(len(bino["t"])):
            k = bino["target"][i]
            w.writerow([bino["frame"][i], f"{bino['t'][i]:.6f}", targets[k]["name"] if k >= 0 else "",
                        *bino["gaze_a"][i], *bino["gaze_b"][i], *bino["gaze"][i],
                        bool(bino["both"][i]), inter[i]])


def fmt(v):
    return "  n/a" if v is None or (isinstance(v, float) and math.isnan(v)) else f"{v:.3f}"


def print_eval(label, ev, unit, details=True):
    if not ev["per_target"]:
        print(f"  {label}: no targets with enough samples")
        return
    line = (f"  {label}: accuracy {fmt(ev['accuracy_mean'])} {unit} (max {fmt(ev['accuracy_max'])}), "
            f"precision RMS-S2S {fmt(ev['precision_rms_s2s'])}, STD {fmt(ev['precision_std'])}")
    if not math.isnan(ev["centre_drift_max"]):
        line += f", centre drift {fmt(ev['centre_drift_max'])}"
    print(line)
    if details:
        for p in ev["per_target"]:
            print(f"      #{p['index']:<3} {p['target']:15s} {p['samples']:4d} samples  "
                  f"accuracy {fmt(p['accuracy'])}  RMS-S2S {fmt(p['precision_rms_s2s'])}  "
                  f"STD {fmt(p['precision_std'])}")


# ---------------------------------------------------------------- commands ---

def prepare(args):
    """Shared by fit and apply: targets (may be empty for apply) and labelled eyes."""
    fixation = find_fixation_csv(args.session, args.fixation)
    targets = load_targets(fixation, args.keep_first_after_white) if fixation else []
    eyes = {}
    for cam, (pupil_csv, frames_csv) in parse_pupil_args(args.pupil, args.session).items():
        eye = load_eye(pupil_csv, frames_csv, args.conf_column)
        label_and_filter(eye, targets, args.skip_s, args.min_conf)
        if targets and not (eye["target"] >= 0).any():
            sys.exit(f"{cam}: no camera frame falls inside any target window. Camera times "
                     f"{eye['t'][0]:.1f}-{eye['t'][-1]:.1f} s, task {targets[0]['onset']:.1f}-"
                     f"{targets[-1]['offset']:.1f} s. Were the task and capture.py run on the same "
                     "computer, in the same recording?")
        eyes[cam] = eye
        during = eye["target"] >= 0
        print(f"{cam}: {len(eye['t'])} frames; during targets {int(during.sum())}, of which "
              f"{int((during & eye['use']).sum())} used ({int((during & ~eye['valid']).sum())} not found/"
              f"low confidence/duplicate, {int((during & eye['outlier']).sum())} outliers)")
    return fixation, targets, eyes


def run_checks(args, eyes, targets, report):
    """Timing (saccade latency) per eye; prints warnings and stores them in the report."""
    for cam, eye in eyes.items():
        summary, warnings = latency_check(saccade_latencies(eye, targets), args.skip_s)
        report["eyes"].setdefault(cam, {})["saccade_latency"] = summary
        report["warnings"] += [f"{cam}: {w}" for w in warnings]
        if summary["n"]:
            print(f"{cam}: saccade latency median {summary['median_s'] * 1000:.0f} ms "
                  f"(5-95 %: {summary['p05_s'] * 1000:.0f}-{summary['p95_s'] * 1000:.0f} ms, "
                  f"{summary['n']} jumps) - timing {'OK' if not warnings else 'CHECK'}")
        for w in warnings:
            print(f"WARNING {cam}: {w}")


def evaluate_all(eyes, gazes, targets, geometry, roles, report, unit, details):
    """Evaluate every eye and the binocular mean for each (label, role) in roles."""
    for label, role in roles:
        print(f"\n{label}, units: {unit}")
        for cam, eye in eyes.items():
            ev = evaluate(gazes[cam], eye["target"], eye["use"], eye["frame"], targets, geometry, role)
            report["eyes"][cam][label] = ev
            print_eval(f"{cam} {report['eyes'][cam].get('label', '')}".strip(), ev, unit, details)
        bino = binocular(eyes, gazes)
        if bino is not None:
            ev = evaluate(bino["gaze"], bino["target"], bino["valid"], bino["frame"], targets, geometry, role)
            report.setdefault("binocular", {})[label] = ev
            print_eval("binocular (mean of eyes)", ev, unit, details)


def finish(args, out_dir, targets, eyes, gazes, geometry, report):
    """Write CSVs and the report; binocular agreement."""
    unit = "deg" if geometry else "h"
    for cam, eye in eyes.items():
        write_eye_csv(out_dir / f"gaze_{cam}.csv", eye, gazes[cam], targets)
    bino = binocular(eyes, gazes)
    if bino is not None:
        write_binocular_csv(out_dir / "gaze_binocular.csv", bino, targets)
        both = bino["both"]
        inter = np.full(len(both), np.nan)
        if both.any():
            inter[both] = np.linalg.norm(to_units(bino["gaze_a"][both], geometry)
                                         - to_units(bino["gaze_b"][both], geometry), axis=1)
        report.setdefault("binocular", {}).update(
            {"frames_both_eyes": int(both.sum()),
             "inter_eye_median": float(np.nanmedian(inter)) if both.any() else math.nan})
        print(f"\nEyes disagree by median {fmt(report['binocular']['inter_eye_median'])} {unit} "
              f"({report['binocular']['frames_both_eyes']} frames with both eyes)")
    (out_dir / "gaze_report.json").write_text(json.dumps(report, indent=2))
    if report["warnings"]:
        print(f"\n{len(report['warnings'])} WARNING(S) - see above and gaze_report.json")
    print(f"Saved to {out_dir}: gaze_report.json, gaze_<cam>.csv"
          + (", gaze_binocular.csv" if bino is not None else ""))


def geometry_from(args, stored=None):
    if args.screen_height_cm and args.distance_cm:
        return {"screen_height_cm": args.screen_height_cm, "distance_cm": args.distance_cm}
    return stored


def cmd_fit(args):
    fixation, targets, eyes = prepare(args)
    if not targets:
        sys.exit(f"No fixation_*.csv with cross targets in {args.session}")
    geometry = geometry_from(args)
    unit = "deg" if geometry else "h"
    out_dir = args.out_dir or args.session
    out_dir.mkdir(parents=True, exist_ok=True)

    model_json = {"created": datetime.now().isoformat(timespec="seconds"),
                  "session": str(args.session), "fixation": str(fixation),
                  "settings": {"skip_s": args.skip_s, "min_conf": args.min_conf,
                               "conf_column": args.conf_column,
                               "keep_first_after_white": args.keep_first_after_white},
                  "geometry": geometry, "units_in": "pupil centre, image px",
                  "units_out": "screen position, PsychoPy height units", "eyes": {}}
    report = {"mode": "fit", "session": str(args.session), "units": unit, "eyes": {}, "warnings": []}
    has_validation = any(t["role"] == "validation" for t in targets)
    if not has_validation:
        report["warnings"].append("no validation targets: only in-sample and leave-one-out accuracy "
                                  "(record with fixation_task.py's default --validation)")
    run_checks(args, eyes, targets, report)

    gazes = {}
    print()
    for cam, eye in eyes.items():
        pupil, screen, used = calibration_points(eye, targets)
        if len(pupil) < N_TERMS["affine"]:
            sys.exit(f"{cam}: only {len(pupil)} calibration positions with >= {MIN_SAMPLES_PER_TARGET} "
                     "clean samples, need at least 3. Lower --min-conf or check the detection.")
        model, ridge, loto, table = select_model(pupil, screen, args.model, args.ridge, geometry)
        if len(pupil) < N_TERMS[model]:
            sys.exit(f"{cam}: only {len(pupil)} calibration positions with >= {MIN_SAMPLES_PER_TARGET} "
                     f"clean samples, '{model}' needs {N_TERMS[model]}. Use --model affine or auto, "
                     "lower --min-conf, or record with --layout 9.")
        m = EyeMap.fit(pupil, screen, model, ridge)
        gazes[cam] = m.predict(eye["xy"])
        model_json["eyes"][cam] = {**m.to_dict(), "targets_used": [targets[k]["index"] for k in used]}
        name = f"{model}" + (f", ridge {ridge:g}" if ridge else "")
        report["eyes"][cam].update({"label": f"({name}, {len(pupil)} positions)", "model": model,
                                    "ridge": ridge, "positions_used": len(pupil),
                                    "leave_one_position_out": loto, "model_candidates": table})
        if table:
            print(f"{cam}: leave-one-position-out error per candidate: " + ", ".join(
                f"{c['model']}{'/r' + format(c['ridge'], 'g') if c['ridge'] else ''} "
                f"{fmt(c['loo_accuracy_mean'])}" for c in table))
        print(f"{cam}: {name} fitted on {len(pupil)} calibration positions"
              + (f" - leave-one-position-out accuracy {fmt(loto['accuracy_mean'])} {unit} "
                 f"(max {fmt(loto['accuracy_max'])})" if loto else
                 " - too few positions for leave-one-position-out"))
    (out_dir / "gaze_model.json").write_text(json.dumps(model_json, indent=2))

    roles = [("calibration targets (in-sample, optimistic)", "calibration")]
    if has_validation:
        roles.append(("VALIDATION targets (not fitted - report these)", "validation"))
    evaluate_all(eyes, gazes, targets, geometry, roles, report, unit, args.details)
    finish(args, out_dir, targets, eyes, gazes, geometry, report)
    print(f"Model: {out_dir / 'gaze_model.json'}")
    return report


def cmd_apply(args):
    stored = json.loads(args.model.read_text())
    # use the calibration's settings unless given on the command line
    for key in ("skip_s", "min_conf", "conf_column"):
        if getattr(args, key) is None:
            setattr(args, key, stored["settings"][key])
    args.keep_first_after_white = args.keep_first_after_white or stored["settings"]["keep_first_after_white"]
    fixation, targets, eyes = prepare(args)
    geometry = geometry_from(args, stored.get("geometry"))
    unit = "deg" if geometry else "h"
    out_dir = args.out_dir or args.session
    out_dir.mkdir(parents=True, exist_ok=True)

    report = {"mode": "apply", "session": str(args.session), "model_file": str(args.model),
              "units": unit, "eyes": {}, "warnings": []}
    gazes = {}
    for cam in eyes:
        if cam not in stored["eyes"]:
            sys.exit(f"The model has no '{cam}' (has: {', '.join(stored['eyes'])})")
        d = stored["eyes"][cam]
        gazes[cam] = EyeMap.from_dict(d).predict(eyes[cam]["xy"])
        report["eyes"][cam] = {"label": f"({d['model']}{', ridge ' + format(d.get('ridge', 0), 'g') if d.get('ridge') else ''})"}
    if targets:
        run_checks(args, eyes, targets, report)
        evaluate_all(eyes, gazes, targets, geometry,
                     [(f"Validation on {fixation.name} (all targets, none were fitted)", None)],
                     report, unit, args.details)
    finish(args, out_dir, targets, eyes, gazes, geometry, report)
    return report


def build_parser():
    ap = argparse.ArgumentParser(description="Pupil centre -> screen gaze: calibrate and apply")
    sub = ap.add_subparsers(dest="command", required=True)
    for name in ("fit", "apply"):
        p = sub.add_parser(name)
        p.add_argument("--session", type=Path, required=True, help="data/own/<date_time> folder")
        p.add_argument("--pupil", nargs="+", required=True, metavar="CAM=CSV",
                       help="pupil detector per-frame CSV per camera, e.g. cam0=per_frame_....csv")
        p.add_argument("--fixation", type=Path, default=None, help="default: the fixation_*.csv in --session")
        p.add_argument("--screen-height-cm", type=float, default=None, help="visible screen height")
        p.add_argument("--distance-cm", type=float, default=None, help="eye to screen (via the mirror)")
        p.add_argument("--keep-first-after-white", action="store_true",
                       help="also use the target right after the white screen")
        p.add_argument("--details", action=argparse.BooleanOptionalAction, default=True,
                       help="print every target (--no-details: only the averages)")
        p.add_argument("--out-dir", type=Path, default=None, help="default: the session folder")
        dflt = (lambda v: v) if name == "fit" else (lambda v: None)   # apply: None = take from model
        p.add_argument("--skip-s", type=float, default=dflt(0.5),
                       help="seconds to skip after each target appears")
        p.add_argument("--min-conf", type=float, default=dflt(0.0), help="minimum detector confidence")
        p.add_argument("--conf-column", default=dflt("confidence"), help="confidence column in the pupil CSV")
        if name == "fit":
            p.add_argument("--model", choices=["auto", "affine", "poly2"], default="auto",
                           help="auto = lowest leave-one-position-out error (default)")
            p.add_argument("--ridge", type=float, default=None,
                           help="ridge strength; default: auto tries several, fixed models use 0")
        else:
            p.add_argument("--model", type=Path, required=True, help="gaze_model.json from 'fit'")
    return ap


def main(argv=None):
    args = build_parser().parse_args(argv)
    return cmd_fit(args) if args.command == "fit" else cmd_apply(args)


if __name__ == "__main__":
    main()