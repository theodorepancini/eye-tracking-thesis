"""
Fused confidence (0-1) for the pupil CENTRE of every frame, from three factors
that can each be switched off.

Input: per-frame CSVs from evaluate_own.py / sweep_downscale.py / evaluate_lpw.py
(columns [participant,] video, frame, found, method, confidence, pred_x, pred_y
[, error]). One CSV = one eye. A second CSV of the other eye (--other) enables
the inter-eye factor.

Principle (same for all three factors)
--------------------------------------
A centre is compared with a REFERENCE built only from healthy frames ("anchors":
traditional result with s >= tau, i.e. the frames CGF itself trusts). The distance
d to the reference becomes an agreement score

    f = exp(-0.5 * d^2 / (var_ref + var_tol))

  var_ref  how uncertain the reference itself is (estimated from the recording)
  var_tol  (tolerance / sqrt(2 ln 2))^2, so f = 0.5 when d == --tolerance and the
           reference is exact; f -> 1 for d -> 0, f ~ 0 for clear outliers.

f is the chi-square (2 dof) tail probability of the normalised distance, the
quantity used for validation gating in target tracking (Bar-Shalom et al. 2001).
It is an agreement score, not a calibrated probability: calibrate it on ground
truth (Platt scaling / isotonic regression, Niculescu-Mizil & Caruana 2005).

Factors
-------
1. inter-eye   (--no-inter)       Both eyes move together (Hering's law of equal
   innervation, King 2011). A second-order polynomial map eye A -> eye B is fitted
   on frames where BOTH eyes are anchors (least squares, residuals beyond median + 3 MAD dropped,
   Leys et al. 2013). A centre is scored against where the other eye's healthy frames
   put it AT THE SAME MOMENT: the delay between the cameras is estimated from the data
   (the shift that makes the eyes agree best while they move; 20261109_160504: ~46 ms,
   which the host timestamps do not show) and the other eye is interpolated between
   its frames. var_ref = map residual + half a frame of timing error x eye speed.
   Uses only the real other eye of the same recording (--other). Without it (one eye, e.g. LPW) the factor is off: it
   does not lower the score, but the `evidence` column and a NOTE in the output
   show that every frame rests on 2 of 3 factors. Not yet validated: needs
   binocular ground truth (our fixation-cross recordings).
2. temporal    (--no-temporal)    Lu et al. (2026, sec. 7.5) point to temporal
   continuity / multi-frame fusion for the frames a single-frame detector cannot
   judge. Reference = straight line between the nearest anchor before and after the
   frame (within --window frames); var_ref grows with the distance to those anchors
   (random walk pinned at both ends, a Brownian bridge), plus uncertainty ALONG the
   line when the anchors are far apart (a saccade in between). One side only:
   nearest anchor. An outlier (jump that comes back) lies off the line.
3. prediction  (--no-prediction)  Constant-velocity Kalman filter (Kalman 1960)
   updated only with anchors; every found centre is scored against the predicted
   position (the innovation), var_ref = predicted position variance. Runs forward
   AND backward and keeps the better score, because a one-directional
   position/velocity filter predicts fixations and pursuit well but saccades poorly
   (Komogortsev & Khan 2009). For the same reason it is left out (not counted as 0)
   on frames where the healthy frames around show the eye moving faster than
   --tolerance px per frame (column `moving`). Noise levels estimated per recording.

Fusion: weighted mean ("sum rule") or weighted geometric mean ("product rule")
(Kittler et al. 1998). A temporal/prediction factor without a value on a frame
counts as 0, because on LPW such frames are less often correct (share < 5 px:
89 % with both factors, 68 % with one, 56 % with none). A missing inter-eye value
(other eye not healthy at that moment) is left out of the average instead; it only
lowers `evidence`. No centre -> NaN.
Output per frame: f_inter, f_temporal, f_prediction, fused_confidence, n_factors,
evidence (share of the three factors' weight that had a value), and
ref_<factor>_x/_y: where each check put the centre (also on frames where the
detector found nothing; NaN = no reference). tools/overlay.py --fused draws these.
--causal: past side + forward filter only (no look-ahead, usable live).

If the CSV has ground truth (error column, e.g. LPW), the summary reports AUROC
per factor (good = error < --good-px; Mann-Whitney statistic, Hanley & McNeil
1982) next to CGF's own s, and accuracy with Lu et al.'s metrics (detection rate
over all frames, median error, < 5 / < 10 px) after dropping low-fused frames.

Results so far (2026-11-17, defaults; LPW, all 130,856 frames, tau 0.8, one eye
-> temporal + prediction only, real LPW ground truth):
  AUROC fused 0.81 (all found frames); traditional 0.77 (CGF s 0.69);
  RITNet 0.70 (CGF gives these no score).
                         detection  median   < 5 px  < 10 px
  CGF (= Lu Table 7)       74.8 %   1.40 px   86.8 %   95.4 %
  CGF traditional only     52.0 %   1.18 px   93.3 %   98.3 %
  fused >= 0.5             59.8 %   1.21 px   93.0 %   98.5 %
  fused >= 0.75            57.9 %   1.19 px   93.5 %   98.6 %
  Caveat: the temporal design and --window were chosen on all of LPW; for the
  paper, choose on Lu's validation subjects (14, 20, 21) and report on the rest.
  Own recording 20261109_160504 (two eyes, no ground truth): 12 correct saccade
  frames picked out by eye went from fused 0.27-0.50 to 0.41-0.94 after the delay
  estimate and leaving prediction out while moving; 4 clear errors stayed at 0.00.
  Known limitations: correct frames during fast movement still score lower (LPW's
  fastest 5 %: 18 % of the correct ones have fused < 0.5); long stretches where only
  RITNet finds the pupil (e.g. looking far down) are judged against the healthy
  frames before and after them (the temporal reference is then stale: own recording,
  median 37-59 px off when > 8 frames from a healthy frame) and score low even when
  RITNet is right. A shorter --window hides those references but scores worse on
  LPW (RITNet AUROC 0.70 at 30 frames, 0.62 at 8).

Usage (from the eye-tracking-thesis folder):
  python tools/fuse_confidence.py results/own_data/per_frame_REC_cam0_tau0.8_ds2.csv ^
      --other results/own_data/per_frame_REC_cam1_tau0.8_ds2.csv ^
      --frames data/own/REC/cam0_frames.csv data/own/REC/cam1_frames.csv
  python tools/fuse_confidence.py results/a1_reproduce/per_frame_tau0.8.csv     # LPW: AUROC
  python tools/fuse_confidence.py FILE.csv --no-prediction --fusion geometric    # ablation

Uses only numpy + the standard library (no OpenCV/scipy/sklearn).
"""
import argparse
import csv
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

SIGMA_PER_TOLERANCE = 1.0 / math.sqrt(2.0 * math.log(2.0))   # f = 0.5 at d = tolerance
MAD_TO_STD = 1.4826        # MAD -> standard deviation for normal data (Leys et al. 2013)
TRIM_MADS = 3.0            # inter-eye fit: drop residuals > median + 3 MAD
MIN_PAIRS = 50             # inter-eye fit needs at least this many both-anchor frames
GATE_P = 0.01              # Kalman: update only if f >= 0.01 (99 % chi-square gate)
MAX_GAP = 3                # Kalman: predict at most 3 frames past the last accepted healthy
                           # frame, then restart. Constant-velocity extrapolation drifts beyond
                           # that (own recording: median 3 px off at 1-3 frames, 52 px at 4-7,
                           # 180 px at 16-30); LPW AUROC 0.811 -> 0.809.
REINIT_AFTER = 3           # Kalman: restart on 3 rejected anchors that agree (saccade)
FPS = 60.0                 # frame rate assumed when no capture logs (--frames) are given
MAX_DELAY_FRAMES = 10      # inter-eye: search the camera delay within +-10 frames
DELAY_STEP = 0.25          # inter-eye: delay search step, in frames (4 ms at 60 fps)
MIN_MOVING = 20            # inter-eye: moving frames needed to estimate the delay
TIMING_SD_FRAMES = 0.5     # inter-eye: timing left after removing the delay (half a frame:
                           # each camera repeats a frame every 1001 frames, 59.94 Hz into 60 Hz)
FACTORS = ("inter", "temporal", "prediction")
MISSING_AS_ZERO = ("temporal",)   # see fuse(); a missing prediction / inter-eye value is left out


# --- Data -------------------------------------------------------------------
class Track:
    """One eye in one video, sorted by frame number."""

    def __init__(self, rows, row_ids, tau):
        row_ids = sorted(row_ids, key=lambda i: int(rows[i]["frame"]))
        sub = [rows[i] for i in row_ids]
        self.row_ids = np.array(row_ids)
        self.frame = np.array([int(r["frame"]) for r in sub])
        self.x = np.array([float(r["pred_x"]) for r in sub])
        self.y = np.array([float(r["pred_y"]) for r in sub])
        self.conf = np.array([float(r["confidence"]) for r in sub])
        self.trad = np.array([r["method"] == "traditional" for r in sub])
        self.error = np.array([float(r.get("error", "nan")) for r in sub])
        has_xy = np.isfinite(self.x) & np.isfinite(self.y)
        self.found = np.array([r["found"] == "True" for r in sub]) & has_xy
        # RITNet rows carry the TRADITIONAL score in `confidence`, so they are never anchors
        self.anchor = self.found & self.trad & (self.conf >= tau)

    def __len__(self):
        return len(self.frame)

    def xy(self):
        return np.column_stack([self.x, self.y])


def load_rows(path):
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f))
    need = {"video", "frame", "found", "method", "confidence", "pred_x", "pred_y"}
    if not rows or need - rows[0].keys():
        sys.exit(f"{path}: empty or missing columns {sorted(need - set(rows[0]) if rows else need)}")
    return rows


def split_tracks(rows, tau):
    """One Track per video (participant + video for LPW)."""
    groups = {}
    for i, r in enumerate(rows):
        groups.setdefault((r.get("participant", ""), r["video"]), []).append(i)
    return {key: Track(rows, ids, tau) for key, ids in groups.items()}


def robust_std(v):
    v = np.asarray(v, float)
    v = v[np.isfinite(v)]
    if v.size == 0:
        return math.nan
    return MAD_TO_STD * float(np.median(np.abs(v - np.median(v))))


def agreement(d2, var_ref, var_tol):
    return np.exp(-0.5 * d2 / (var_ref + var_tol))


# --- Factor 1: inter-eye ----------------------------------------------------
def load_frame_times(path):
    """camN_frames.csv (capture.py) -> {video_frame: t_s}; frames not saved (-1) skipped."""
    times = {}
    with open(path, newline="") as f:
        for r in csv.DictReader(f):
            vf = int(r["video_frame"])
            if vf >= 0:
                times[vf] = float(r["t_s"])
    return times


def frame_times(t, log_path):
    """Time of every frame in seconds: host timestamps from capture.py's camN_frames.csv
    if given (handles frames that were not saved), otherwise frame number / FPS."""
    if log_path is None:
        return t.frame / FPS
    times = load_frame_times(log_path)
    return np.array([times.get(int(f), math.nan) for f in t.frame])


def sample_eye(t, times, query):
    """Eye position at the times `query`, interpolated between the two consecutive frames
    around each time. Valid only if BOTH are anchors (the reference must be healthy) and
    they are neighbours. Returns positions, speed there (px per frame) and a valid mask."""
    n = len(t)
    dt = float(np.nanmedian(np.diff(times)))
    k = np.clip(np.searchsorted(times, query, "right") - 1, 0, max(n - 2, 0))
    t0, t1 = times[k], times[np.minimum(k + 1, n - 1)]
    ok = ((query >= t0) & (query <= t1) & t.anchor[k] & t.anchor[np.minimum(k + 1, n - 1)]
          & np.isfinite(t0) & np.isfinite(t1) & (t1 - t0 > 0) & (t1 - t0 <= 1.5 * dt))
    with np.errstate(invalid="ignore", divide="ignore"):
        w = np.where(ok, (query - t0) / (t1 - t0), 0.0)
    p = t.xy()
    p0, p1 = p[k], p[np.minimum(k + 1, n - 1)]
    pos = p0 + w[:, None] * (p1 - p0)
    with np.errstate(invalid="ignore", divide="ignore"):
        speed = np.linalg.norm(p1 - p0, axis=1) / ((t1 - t0) / dt)
    return pos, np.where(ok, speed, np.nan), ok


def estimate_delay(ta, tb, times_a, times_b, tolerance):
    """Camera delay d (s): eye B at time t + d shows the same moment as eye A at time t.
    Host timestamps are ARRIVAL times, and one capture path can be slower than the other
    (recording 20261109_160504: ~50 ms), so the delay is estimated from the data: the d
    that makes the eyes agree best while they MOVE (during fixation any d fits)."""
    dt = float(np.nanmedian(np.diff(times_a)))
    pa = ta.xy()
    best = (0.0, math.nan, 0)
    for d in np.arange(-MAX_DELAY_FRAMES, MAX_DELAY_FRAMES + DELAY_STEP / 2, DELAY_STEP) * dt:
        pb, speed, ok = sample_eye(tb, times_b, times_a + d)
        use = ta.anchor & ok
        moving = use & (speed > tolerance)
        if use.sum() < MIN_PAIRS or moving.sum() < MIN_MOVING:
            continue
        M = fit_map(pa[use], pb[use])[0]
        mismatch = float(np.median(np.linalg.norm(pb[moving] - map_terms(pa[moving]) @ M, axis=1)))
        if math.isnan(best[1]) or mismatch < best[1]:
            best = (float(d), mismatch, int(moving.sum()))
    return best


def map_terms(p):
    """Second-order polynomial terms [x, y, 1, x^2, y^2, xy] - the usual mapping order in
    head-mounted trackers (Mardanbegi et al. 2018; Cerrolaza et al. 2012). Higher orders
    misbehave at extreme gaze angles. On our recording 20261109_160504 the affine map left
    7.8 px residual on held-out time blocks, this one 5.6 px (wide horizontal gaze range)."""
    x, y = p[:, 0], p[:, 1]
    return np.column_stack([x, y, np.ones(len(p)), x * x, y * y, x * y])


def fit_map(src, dst):
    """dst ~ map_terms(src) @ M (6x2), refitted after trimming outliers. -> M, var_ref, n_inliers"""
    X = map_terms(src)
    keep = np.ones(len(src), bool)
    for _ in range(5):
        M = np.linalg.lstsq(X[keep], dst[keep], rcond=None)[0]
        res = np.linalg.norm(dst - X @ M, axis=1)
        new_keep = res <= np.median(res[keep]) + TRIM_MADS * robust_std(res[keep])
        if (new_keep == keep).all():
            break
        keep = new_keep
    resid = (dst - X @ M)[keep]
    var_ref = 0.5 * (robust_std(resid[:, 0]) ** 2 + robust_std(resid[:, 1]) ** 2)
    return M, var_ref, int(keep.sum())


def inter_eye_factor(ta, tb, times_a, times_b, var_tol, tolerance):
    """Score each eye against where the other eye's healthy frames put it, at the same
    moment (camera delay removed, other eye interpolated between its frames).
    var_ref = map residual + timing uncertainty x speed: when the eye moves fast, half a
    frame of timing error is many pixels, so the check gets more tolerant there.
    Also returns the reference positions (where the other eye puts the centre), for
    every frame where the other eye was healthy - also frames where this eye was lost."""
    fa, fb = np.full(len(ta), np.nan), np.full(len(tb), np.nan)
    ra, rb = np.full((len(ta), 2), np.nan), np.full((len(tb), 2), np.nan)
    delay, mismatch, n_moving = estimate_delay(ta, tb, times_a, times_b, tolerance)
    dt = float(np.nanmedian(np.diff(times_a)))
    info = {"delay_ms": 1000 * delay, "delay_frames": delay / dt,
            "moving_frames_used": n_moving, "moving_mismatch_px": mismatch}
    if n_moving == 0:
        info["delay_note"] = "too little eye movement to estimate the camera delay; assumed 0"
    # (scored eye, its times, reference eye, its times, time shift, output)
    for name, dst, t_dst, src, t_src, shift, f_out, r_out in (
            ("a", ta, times_a, tb, times_b, +delay, fa, ra),
            ("b", tb, times_b, ta, times_a, -delay, fb, rb)):
        p_ref, speed, ok = sample_eye(src, t_src, t_dst + shift)
        fit = dst.anchor & ok
        if fit.sum() < MIN_PAIRS:
            info["note"] = f"fewer than {MIN_PAIRS} frames with both eyes healthy, factor not used"
            return (np.full(len(ta), np.nan), np.full(len(tb), np.nan),
                    np.full((len(ta), 2), np.nan), np.full((len(tb), 2), np.nan), info)
        M, var_map, n_in = fit_map(p_ref[fit], dst.xy()[fit])
        # Only inside the area the map was fitted on: a second-order map extrapolates badly,
        # and the frames outside it are exactly the extreme gaze positions where CGF fails
        lo, hi = p_ref[fit].min(axis=0), p_ref[fit].max(axis=0)
        ok = ok & np.all((p_ref >= lo) & (p_ref <= hi), axis=1)
        r_out[ok] = map_terms(p_ref[ok]) @ M
        use = dst.found & ok
        d2 = ((dst.xy()[use] - r_out[use]) ** 2).sum(axis=1)
        var_ref = var_map + (TIMING_SD_FRAMES * speed[use]) ** 2
        f_out[use] = agreement(d2, var_ref, var_tol)
        info[f"score_{name}"] = {"map": M.tolist(), "residual_sd_px": math.sqrt(var_map),
                                 "inliers": n_in, "pairs": int(fit.sum())}
    return fa, fb, ra, rb, info


def moving_frames(t, window, tolerance, causal):
    """Frames where the healthy frames around them show the eye moving faster than
    `tolerance` px per frame (a saccade). Judged from the anchors before and after
    (--causal: the two before), not from the frame itself, which may be the error."""
    A = np.flatnonzero(t.anchor)
    if len(A) < 2:
        return np.zeros(len(t), bool)
    fa = t.frame[A]
    lo = np.searchsorted(fa, t.frame, "left") - 1
    hi = np.searchsorted(fa, t.frame, "right")
    a, b = (lo - 1, lo) if causal else (lo, hi)
    ok = (a >= 0) & (b < len(A)) & (b > a)
    a, b = np.clip(a, 0, len(A) - 1), np.clip(b, 0, len(A) - 1)
    gap = np.maximum(fa[b] - fa[a], 1)
    dist = np.hypot(t.x[A[b]] - t.x[A[a]], t.y[A[b]] - t.y[A[a]])
    return ok & (gap <= window) & (dist / gap > tolerance)


# --- Factor 2: temporal consistency -----------------------------------------
def temporal_factor(t, window, sigma_vel, var_tol, causal):
    """Reference = straight line between the nearest anchor BEFORE and AFTER the frame
    (each at most `window` frames away; the frame is never its own reference).

    Across the line, the eye drifts like a random walk pinned at both anchors (Brownian
    bridge): var = sigma_vel^2 * g_before * g_after / (g_before + g_after).
    Along the line, WHEN the eye passed is unknown if it moved fast (a saccade between the
    anchors), so its position is taken as uniform along the segment: extra variance
    d^2 / 12 in that direction (d = distance between the anchors; ~0 during fixation).
    Only one side within reach (or --causal): nearest anchor, var = sigma_vel^2 * gap.

    Tested on LPW (AUROC, good = error < 5 px): median of 5 anchors per side 0.66,
    this bridge 0.79. The along-line term costs 0.001 AUROC but fewer correct fast
    frames are flagged (LPW's fastest 5 % by ground-truth speed: 20.7 % -> 15.0 %
    below 0.5)."""
    f = np.full(len(t), np.nan)
    ref = np.full((len(t), 2), np.nan)               # where the line puts the centre
    A = np.flatnonzero(t.anchor)
    fa = t.frame[A]
    v = sigma_vel ** 2
    for i in range(len(t)):
        fi = t.frame[i]
        lo = np.searchsorted(fa, fi, "left") - 1      # nearest anchor before i
        hi = np.searchsorted(fa, fi, "right")         # nearest anchor after i
        before = lo >= 0 and fi - fa[lo] <= window
        after = not causal and hi < len(A) and fa[hi] - fi <= window
        if before and after:
            b, a = A[lo], A[hi]
            gb, ga = fi - t.frame[b], t.frame[a] - fi
            dx, dy = t.x[a] - t.x[b], t.y[a] - t.y[b]
            w = gb / (gb + ga)
            ref[i] = (t.x[b] + w * dx, t.y[b] + w * dy)
            if not t.found[i]:
                continue
            rx, ry = t.x[i] - ref[i, 0], t.y[i] - ref[i, 1]
            var_across = v * gb * ga / (gb + ga) + var_tol
            d2 = dx * dx + dy * dy
            along2 = (rx * dx + ry * dy) ** 2 / d2 if d2 > 0 else 0.0
            m2 = along2 / (var_across + d2 / 12) + (rx * rx + ry * ry - along2) / var_across
            f[i] = math.exp(-0.5 * m2)
        elif before or after:
            j = A[lo] if before else A[hi]
            ref[i] = (t.x[j], t.y[j])
            if not t.found[i]:
                continue
            d2 = (t.x[i] - t.x[j]) ** 2 + (t.y[i] - t.y[j]) ** 2
            f[i] = agreement(d2, v * abs(fi - t.frame[j]), var_tol)
    return f, ref


# --- Factor 3: prediction (Kalman) ------------------------------------------
def estimate_noise(t):
    """Measurement noise (px), process noise (px/frame^2) and velocity spread (px/frame)
    from consecutive anchors. Medians/MADs ignore the few saccade frames."""
    A = np.flatnonzero(t.anchor)
    xa, ya, fa = t.x[A], t.y[A], t.frame[A]
    step1 = np.flatnonzero(np.diff(fa) == 1)                     # anchor pairs i, i+1
    step2 = step1[:-1][np.diff(step1) == 1]                      # anchor triples i, i+1, i+2
    if len(step2) < 20:
        return {"sigma_meas": 1.0, "sigma_acc": 1.0, "sigma_vel": 1.0, "estimated": False}
    d = [np.diff(v)[step1] for v in (xa, ya)]
    a = [v[step2 + 2] - 2 * v[step2 + 1] + v[step2] for v in (xa, ya)]
    sd_d = float(np.mean([robust_std(v) for v in d]))
    sd_a = float(np.mean([robust_std(v) for v in a]))
    # first difference of white noise has variance 2 sigma^2; sd_a also contains noise,
    # which only makes the prediction more tolerant (conservative)
    return {"sigma_meas": max(sd_d / math.sqrt(2), 0.5), "sigma_acc": max(sd_a, 0.5),
            "sigma_vel": max(sd_d, 1.0), "estimated": True}


def kalman_pass(t, order, noise, var_tol, tolerance):
    """One direction. State (x, y, vx, vy); both axes share one 2x2 covariance
    [[a, b], [b, c]] because their noise models are identical.
    Returns scores, the predicted position for every frame the filter was running on
    (found or not), and its variance (inf where there was no prediction)."""
    f = np.full(len(t), np.nan)
    pred, pvar = np.full((len(t), 2), np.nan), np.full(len(t), np.inf)
    R = noise["sigma_meas"] ** 2
    qa = noise["sigma_acc"] ** 2
    v0 = noise["sigma_vel"] ** 2
    state, P = None, (R, 0.0, v0)                     # state (x, y, vx, vy), covariance (a, b, c)
    f_now = last_update = 0                           # frame of the state / of the last update
    rejected = []

    for i in order:
        fi = int(t.frame[i])
        if state is not None:
            if abs(fi - last_update) > MAX_GAP:
                state = None                          # too long without an accepted anchor
            else:
                dt = abs(fi - f_now)                  # predict: F = [[1, dt], [0, 1]]
                px, py, vx, vy = state
                state = (px + vx * dt, py + vy * dt, vx, vy)
                a, b, c = P                           # Q: piecewise-constant acceleration
                P = (a + 2 * dt * b + dt * dt * c + qa * dt ** 4 / 4,
                     b + dt * c + qa * dt ** 3 / 2,
                     c + qa * dt * dt)
                f_now = fi
                pred[i], pvar[i] = state[:2], P[0]
        if not t.found[i]:
            continue
        zx, zy = t.x[i], t.y[i]
        if state is None:
            if t.anchor[i]:                           # (re)start on a healthy frame
                state, P, f_now, last_update, rejected = (zx, zy, 0.0, 0.0), (R, 0.0, v0), fi, fi, []
            continue

        px, py, vx, vy = state
        a, b, c = P
        rx, ry = zx - px, zy - py
        score = math.exp(-0.5 * (rx * rx + ry * ry) / (a + var_tol))
        f[i] = score
        if not t.anchor[i]:
            continue                                  # only healthy frames update the filter
        if score >= GATE_P:
            k1, k2 = a / (a + R), b / (a + R)
            state = (px + k1 * rx, py + k1 * ry, vx + k2 * rx, vy + k2 * ry)
            P = ((1 - k1) * a, (1 - k1) * b, c - k2 * b)
            last_update, rejected = fi, []
        else:
            # Confident but unpredicted: an error, or a saccade. If the last few rejected
            # anchors agree with each other, the eye has moved -> restart there.
            rejected.append((zx, zy))
            if len(rejected) >= REINIT_AFTER:
                pts = np.array(rejected[-REINIT_AFTER:])
                if np.all(np.hypot(*(pts - np.median(pts, axis=0)).T) <= tolerance):
                    state, P, last_update, rejected = (zx, zy, 0.0, 0.0), (R, 0.0, v0), fi, []
    return f, pred, pvar


def prediction_factor(t, noise, var_tol, tolerance, causal):
    """Better of the forward and backward filter. Reference position: the prediction of
    the direction that scored higher; on frames without a centre, the more certain one."""
    f1, p1, v1 = kalman_pass(t, range(len(t)), noise, var_tol, tolerance)
    if causal:
        return f1, p1
    f2, p2, v2 = kalman_pass(t, range(len(t) - 1, -1, -1), noise, var_tol, tolerance)
    scored = np.isfinite(f1) | np.isfinite(f2)
    use_back = np.where(scored, np.nan_to_num(f2, nan=-1.0) > np.nan_to_num(f1, nan=-1.0), v2 < v1)
    return np.fmax(f1, f2), np.where(use_back[:, None], p2, p1)   # fmax: NaN only if both NaN


# --- Fusion and evaluation --------------------------------------------------
def fuse(factors, weights, rule, found, skip=None):
    """Weighted mean (sum rule) or weighted geometric mean (product rule).

    A missing temporal value (MISSING_AS_ZERO: no healthy frame within --window) counts
    as 0: on LPW those frames are less often correct. A missing prediction (more than
    MAX_GAP frames from the last healthy frame, or mid-saccade) or inter-eye value (other
    eye not healthy, or outside the map's range) means the check had nothing to compare
    with, so it is left out of the average (but lowers `evidence`). Factors not in use
    for the whole recording (one eye) never count.
    Returns fused (NaN where no centre was found), number of factors with a value, and
    evidence = their weight / the weight of all three factors (1 = full evidence).
    """
    names = list(factors)
    vals = np.column_stack([factors[n] for n in names])
    w = np.array([weights[n] for n in names])
    avail = np.isfinite(vals) & (w > 0)
    filled = np.where(avail, vals, 0.0)
    zero_if_missing = np.array([n in MISSING_AS_ZERO for n in names]) & (w > 0)
    counted = avail | zero_if_missing
    for j, n in enumerate(names):                  # factor does not apply here: leave it out
        if skip and n in skip:
            counted[:, j] &= ~skip[n]
    wsum = (counted * w).sum(axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        if rule == "mean":
            fused = (filled * w * counted).sum(axis=1) / wsum
        else:
            fused = np.exp((np.log(np.clip(filled, 1e-12, 1.0)) * w * counted).sum(axis=1) / wsum)
    fused[(wsum == 0) | ~found] = np.nan
    evidence = (avail * w).sum(axis=1) / max(sum(weights[n] for n in FACTORS), 1e-12)
    evidence[~found] = np.nan
    return fused, avail.sum(axis=1), evidence


def auroc(score, good):
    """Probability that a random good frame scores higher than a random bad one
    (Mann-Whitney U with tied ranks averaged; Hanley & McNeil 1982)."""
    n_pos, n_neg = int(good.sum()), int((~good).sum())
    if n_pos == 0 or n_neg == 0:
        return math.nan
    order = np.argsort(score, kind="mergesort")
    _, first, counts = np.unique(score[order], return_index=True, return_counts=True)
    ranks = np.empty(len(score))
    ranks[order] = np.repeat(first + (counts + 1) / 2.0, counts)
    return float((ranks[good].sum() - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def accuracy(err, kept, n_frames):
    """Lu et al.'s metrics (Table 7 / evaluate_lpw.py): detection rate over ALL frames,
    errors over kept frames that have ground truth."""
    e = err[kept & np.isfinite(err)]
    if e.size == 0:
        return {"detection_rate": float(kept.sum() / n_frames), "median_error_px": math.nan,
                "within_5px": math.nan, "within_10px": math.nan}
    return {"detection_rate": float(kept.sum() / n_frames), "median_error_px": float(np.median(e)),
            "within_5px": float(np.mean(e <= 5)), "within_10px": float(np.mean(e <= 10))}


def evaluate(tracks, results, good_px):
    """AUROC per factor and accuracy after filtering, where ground truth exists.
    None if there is no ground truth."""
    cat = lambda get: np.concatenate([get(key, t) for key, t in tracks])
    err = cat(lambda k, t: t.error)
    found = cat(lambda k, t: t.found)
    trad = cat(lambda k, t: t.trad)
    names = [n for n in FACTORS if n in results[tracks[0][0]]] + ["fused"]
    scores = {name: cat(lambda k, t, n=name: results[k][n]) for name in names}
    scores["cgf_s"] = np.where(trad, cat(lambda k, t: t.conf), np.nan)   # CGF's own score
    evidence = cat(lambda k, t: results[k]["evidence"])
    has_gt = found & np.isfinite(err)
    if not has_gt.any():
        return None
    good = err < good_px
    out = {}
    for subset, mask in (("all", has_gt), ("traditional", has_gt & trad), ("ritnet", has_gt & ~trad)):
        entry = {"frames": int(mask.sum()),
                 "share_good": float(good[mask].mean()) if mask.any() else math.nan}
        for name, s in scores.items():
            m = mask & np.isfinite(s)
            entry[name] = {"coverage": float(m.sum() / max(mask.sum(), 1)),
                           "auroc": auroc(s[m], good[m])}
        out[subset] = entry
    # Does less evidence mean less accurate? Share good per number of factors with a value
    out["share_good_by_evidence"] = {f"{ev:.2f}": float(good[has_gt & np.isclose(evidence, ev)].mean())
                                     for ev in np.unique(evidence[has_gt])}
    # Accuracy if frames below a fused threshold are dropped, next to CGF as it is
    out["accuracy"] = {"cgf": accuracy(err, found, len(err)),
                       "cgf_traditional_only": accuracy(err, found & trad, len(err))}
    for thr in (0.25, 0.5, 0.75):
        out["accuracy"][f"fused>={thr}"] = accuracy(err, found & (scores["fused"] >= thr), len(err))
    return out


# --- Main -------------------------------------------------------------------
def write_csv(path, rows, tracks, results):
    extra = (["anchor", "moving"] + [f"f_{n}" for n in FACTORS]
             + ["fused_confidence", "n_factors", "evidence"]
             + [f"ref_{n}_{c}" for n in FACTORS for c in "xy"])
    out = [dict(r) for r in rows]
    for key, t in tracks.items():
        res = results[key]
        for pos, rid in enumerate(t.row_ids):
            out[rid]["anchor"] = bool(t.anchor[pos])
            out[rid]["moving"] = bool(res["moving"][pos])
            for n in FACTORS:      # where each check put the centre (NaN = no reference)
                ref = res.get(f"ref_{n}")
                out[rid][f"ref_{n}_x"] = float(ref[pos, 0]) if ref is not None else math.nan
                out[rid][f"ref_{n}_y"] = float(ref[pos, 1]) if ref is not None else math.nan
            for n in FACTORS:
                out[rid][f"f_{n}"] = float(res[n][pos]) if n in res else math.nan
            out[rid]["fused_confidence"] = float(res["fused"][pos])
            out[rid]["n_factors"] = int(res["n_factors"][pos])
            out[rid]["evidence"] = float(res["evidence"][pos])
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()) + extra)
        w.writeheader()
        w.writerows(out)


def main():
    ap = argparse.ArgumentParser(description="Fuse inter-eye, temporal and prediction "
                                             "consistency into one 0-1 centre confidence")
    ap.add_argument("csv", type=Path, help="per-frame CSV of one eye (LPW: whole file is fine)")
    ap.add_argument("--other", type=Path, help="per-frame CSV of the OTHER eye, same recording "
                                               "(enables the inter-eye factor)")
    ap.add_argument("--frames", type=Path, nargs=2, metavar=("LOG_CSV", "LOG_OTHER"),
                    help="camN_frames.csv of both eyes (capture.py): frame times from the logs "
                         "(handles unsaved frames); the camera delay is estimated either way")
    ap.add_argument("--no-inter", action="store_true", help="switch off factor 1")
    ap.add_argument("--no-temporal", action="store_true", help="switch off factor 2")
    ap.add_argument("--no-prediction", action="store_true", help="switch off factor 3")
    ap.add_argument("--weights", type=float, nargs=3, default=[1.0, 1.0, 1.0],
                    metavar=("INTER", "TEMPORAL", "PREDICTION"),
                    help="fusion weights (0 = ignore that factor)")
    ap.add_argument("--fusion", choices=["mean", "geometric"], default="mean",
                    help="mean = sum rule, geometric = product rule (Kittler et al. 1998)")
    ap.add_argument("--tau", type=float, default=0.8,
                    help="anchor = traditional result with s >= tau (Lu et al. default 0.8)")
    ap.add_argument("--tolerance", type=float, default=5.0,
                    help="px; a deviation this large gives f = 0.5 (Lu et al. call < 5 px "
                         "'high quality')")
    ap.add_argument("--window", type=int, default=30,
                    help="temporal: reference anchors at most this many frames away "
                         "(30 = 0.5 s at 60 fps)")
    ap.add_argument("--causal", action="store_true",
                    help="no look-ahead: past side and forward filter only (live use)")
    ap.add_argument("--good-px", type=float, default=5.0,
                    help="evaluation: centre error below this counts as good")
    ap.add_argument("--out-dir", type=Path, default=None, help="default: next to the input CSV")
    args = ap.parse_args()

    enabled = [n for n, off in zip(FACTORS, (args.no_inter, args.no_temporal, args.no_prediction))
               if not off]
    info = {"inter": {"used": False, "reason": "switched off (--no-inter)"}, "noise": {}}
    if not args.other and "inter" in enabled:
        # One eye: the factor is not in use for this recording. It does not lower the
        # score, but `evidence` shows that every frame rests on fewer factors.
        enabled.remove("inter")
        info["inter"]["reason"] = "one eye only (no --other)"
    if not enabled:
        sys.exit("All factors are switched off (inter-eye also needs --other)")
    weights = dict(zip(FACTORS, args.weights))
    var_tol = (args.tolerance * SIGMA_PER_TOLERANCE) ** 2

    inputs = [args.csv] + ([args.other] if args.other else [])
    all_rows = [load_rows(p) for p in inputs]
    all_tracks = [split_tracks(rows, args.tau) for rows in all_rows]
    if args.other and (len(all_tracks[0]) != 1 or len(all_tracks[1]) != 1):
        sys.exit("--other needs exactly one video per CSV (one eye each)")

    t0 = time.perf_counter()
    results = [{key: {} for key in tracks} for tracks in all_tracks]

    if "inter" in enabled:
        (ka, ta), = all_tracks[0].items()
        (kb, tb), = all_tracks[1].items()
        logs = args.frames or (None, None)
        times_a, times_b = frame_times(ta, logs[0]), frame_times(tb, logs[1])
        fa, fb, ra, rb, info["inter"] = inter_eye_factor(ta, tb, times_a, times_b, var_tol,
                                                          args.tolerance)
        info["inter"]["used"] = "note" not in info["inter"]
        if info["inter"]["used"]:
            results[0][ka]["inter"], results[1][kb]["inter"] = fa, fb
            results[0][ka]["ref_inter"], results[1][kb]["ref_inter"] = ra, rb
        else:
            enabled.remove("inter")                   # too few healthy pairs to fit the map
            info["inter"]["reason"] = info["inter"].pop("note")
            if not enabled:
                sys.exit("Only the inter-eye factor was on, and it could not be fitted")

    for tracks, res in zip(all_tracks, results):
        for key, t in tracks.items():
            noise = estimate_noise(t)
            info["noise"]["/".join(str(k) for k in key if k)] = noise
            if "temporal" in enabled:
                res[key]["temporal"], res[key]["ref_temporal"] = temporal_factor(
                    t, args.window, noise["sigma_vel"],
                                                       var_tol, args.causal)
            if "prediction" in enabled:
                res[key]["prediction"], res[key]["ref_prediction"] = prediction_factor(
                    t, noise, var_tol, args.tolerance,
                                                           args.causal)
            # The Kalman prediction cannot foresee a saccade (Komogortsev & Khan 2009), so on
            # frames where the healthy frames around show fast movement it is left out of the
            # average (not counted as 0). Temporal and inter-eye still judge those frames.
            res[key]["moving"] = moving_frames(t, args.window, args.tolerance, args.causal)
            if "prediction" in enabled:
                res[key]["prediction"] = np.where(res[key]["moving"], np.nan, res[key]["prediction"])
                res[key]["ref_prediction"][res[key]["moving"]] = np.nan   # not used there
            factors = {n: res[key][n] for n in enabled}
            res[key]["fused"], res[key]["n_factors"], res[key]["evidence"] = fuse(
                factors, weights, args.fusion, t.found, skip={"prediction": res[key]["moving"]})
    elapsed = time.perf_counter() - t0

    # File names describe the run, so runs don't overwrite each other
    switched_off = (args.no_inter, args.no_temporal, args.no_prediction)
    tag = "".join(f"_no-{n}" for n, off in zip(FACTORS, switched_off) if off)
    tag += "_geo" if args.fusion == "geometric" else ""
    tag += "_causal" if args.causal else ""
    n_frames = sum(len(t) for tracks in all_tracks for t in tracks.values())
    for path, rows, tracks, res in zip(inputs, all_rows, all_tracks, results):
        out_dir = args.out_dir or path.parent
        out_dir.mkdir(parents=True, exist_ok=True)
        csv_out = out_dir / f"fused_{path.stem}{tag}.csv"
        json_out = out_dir / f"fused_{path.stem}{tag}.json"
        write_csv(csv_out, rows, tracks, res)

        found = np.concatenate([t.found for t in tracks.values()])
        fused = np.concatenate([res[k]["fused"] for k in tracks])
        evidence = np.concatenate([res[k]["evidence"] for k in tracks])
        summary = {
            "input": str(path),
            "other_eye": str(next((p for p in inputs if p != path), None)) if args.other else None,
            "factors": enabled, "weights": {n: weights[n] for n in enabled},
            "fusion": args.fusion, "tau": args.tau,
            "tolerance_px": args.tolerance, "window": args.window, "causal": args.causal,
            "frames": int(len(found)), "found": int(found.sum()),
            "anchors": int(sum(t.anchor.sum() for t in tracks.values())),
            "coverage": {n: float(np.isfinite(np.concatenate([res[k][n] for k in tracks]))[found].mean())
                         for n in enabled},
            "fused_mean": float(np.nanmean(fused[found])) if found.any() else math.nan,
            "evidence_mean": float(np.nanmean(evidence[found])) if found.any() else math.nan,
            "moving_share": float(np.concatenate([res[k]["moving"] for k in tracks])[found].mean())
                            if found.any() else math.nan,
            "inter_eye": info["inter"],
            "noise": dict(info["noise"]) if len(info["noise"]) <= 2 else
                            {stat: float(np.median([v[stat] for v in info["noise"].values()]))
                             for stat in ("sigma_meas", "sigma_acc", "sigma_vel")},
            "evaluation": evaluate(list(tracks.items()), res, args.good_px),
            "ms_per_frame": 1000 * elapsed / max(n_frames, 1),
        }
        json_out.write_text(json.dumps(summary, indent=2))

        print(f"\n--- {path.name} ({', '.join(enabled)}; {args.fusion}"
              f"{', causal' if args.causal else ''}) ---")
        print(f"  frames {summary['frames']}, found {summary['found']}, anchors {summary['anchors']}")
        print("  coverage of found frames: " +
              ", ".join(f"{n} {v:.1%}" for n, v in summary["coverage"].items()))
        inter = info["inter"]
        if inter["used"]:
            ms = inter["delay_ms"]
            print(f"  inter-eye: camera delay {ms:+.0f} ms ({inter['delay_frames']:+.2f} frames: "
                  f"{Path(args.other).name} at t{'+' if ms >= 0 else '-'}{abs(ms):.0f} ms shows the "
                  f"same moment as {Path(args.csv).name} at t)"
                  + (f" - {inter['delay_note']}" if "delay_note" in inter else ""))
            print("  inter-eye map residual sd: " + ", ".join(
                f"scoring {Path(p).name} {inter[k]['residual_sd_px']:.2f} px"
                for k, p in (("score_a", args.csv), ("score_b", args.other))))
        else:
            n_max = sum(weights[n] for n in enabled) / sum(weights.values())
            print(f"  NOTE inter-eye factor not used: {inter['reason']}. Scores rest on "
                  f"{len(enabled)} of 3 factors (evidence <= {n_max:.2f} on every frame).")
        print(f"  mean fused {summary['fused_mean']:.3f}, mean evidence {summary['evidence_mean']:.2f}, "
              f"moving (prediction left out) {summary['moving_share']:.1%}")
        ev = summary["evaluation"]
        if ev:
            names = [n for n in enabled] + ["fused", "cgf_s"]
            print(f"  AUROC (good = error < {args.good_px:g} px)   " +
                  "  ".join(f"{n:>10s}" for n in names))
            for subset in ("all", "traditional", "ritnet"):
                e = ev[subset]
                print(f"    {subset:12s} n={e['frames']:6d} good {e['share_good']:.1%}  " +
                      "  ".join(f"{e[n]['auroc']:10.3f}" for n in names))
            print("  good share by evidence: " +
                  ", ".join(f"{k} -> {v:.1%}" for k, v in ev["share_good_by_evidence"].items()))
            print("  accuracy (Lu et al. metrics)  detection  median px   <5 px   <10 px")
            for name, a in ev["accuracy"].items():
                print(f"    {name:26s} {a['detection_rate']:8.1%}  {a['median_error_px']:8.2f}"
                      f"  {a['within_5px']:6.1%}  {a['within_10px']:6.1%}")
        print(f"  {summary['ms_per_frame']:.3f} ms/frame  ->  {csv_out}")


if __name__ == "__main__":
    main()