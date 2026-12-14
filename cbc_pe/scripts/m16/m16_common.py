"""M16: shared signal transformations (numpy + scipy only; importable on the VM without pycbc).

No global state besides constants. Arrays of a network signal have shape (3, n), detectors in the order of
scripts.generate_m11_final_G1.DETECTORS (H1, L1, V1); n = 16384 samples at fs = 4096 Hz (final 4 s window).
Times are sample indices of that window unless the name says seconds.
"""
from __future__ import annotations

import numpy as np
from scipy.signal import hilbert

N_SAMPLES = 16384
FS = 4096.0

CONDITIONS = ["full", "AF256", "AF128", "TEMP0.25", "TEMP0.5", "TEMP1", "COH0.25", "COH0.5"]
NON_COH_CONDITIONS = [c for c in CONDITIONS if not c.startswith("COH")]
COH_CONDITIONS = [c for c in CONDITIONS if c.startswith("COH")]
# Zero-phase low-pass: (f_pass, f_stop) in Hz, cos^2 roll-off between them.
AF_BANDS = {"AF256": (240.0, 272.0), "AF128": (120.0, 136.0)}
# Seconds kept before the peak (per detector) by the temporal window.
TEMP_KEEP_S = {"TEMP0.25": 0.25, "TEMP0.5": 0.5, "TEMP1": 1.0}
# Segment length (s) of the piecewise phase rotation.
COH_SEG_S = {"COH0.25": 0.25, "COH0.5": 0.5}
# A TEMP condition is applied only if tau30 exceeds this (s); TEMP0.25 always.
TEMP_MIN_TAU30_S = {"TEMP0.25": None, "TEMP0.5": 0.6, "TEMP1": 1.1}
COH_SEED_TAG = 160303
T_SUN_S = 4.925490947e-6


def tau30_newtonian(mc_det):
    """Newtonian time to coalescence from 30 Hz (s); mc_det = detector-frame chirp mass in Msun."""
    return 5.0 / 256.0 * (mc_det * T_SUN_S) ** (-5.0 / 3.0) * (np.pi * 30.0) ** (-8.0 / 3.0)


def condition_applicable(condition, tau30):
    if condition in TEMP_MIN_TAU30_S:
        lim = TEMP_MIN_TAU30_S[condition]
        return lim is None or tau30 > lim
    return condition in CONDITIONS


def lowpass_weights(n=N_SAMPLES, fs=FS, f_pass=None, f_stop=None):
    """W(f) on the rfft grid: 1 up to f_pass, cos^2 down to 0 at f_stop, 0 above."""
    if f_pass is None or f_stop is None or not 0.0 < f_pass < f_stop:
        raise ValueError(f"Invalid low-pass band ({f_pass}, {f_stop})")
    f = np.fft.rfftfreq(n, 1.0 / fs)
    x = np.clip((f - f_pass) / (f_stop - f_pass), 0.0, 1.0)
    return np.cos(0.5 * np.pi * x) ** 2


def apply_lowpass(x, W):
    """Zero-phase filter per detector: irfft(rfft(x) W). x (3, n)."""
    x = np.asarray(x, dtype=np.float64)
    return np.fft.irfft(np.fft.rfft(x, axis=-1) * W, n=x.shape[-1], axis=-1)


def peak_time_index(x):
    """Per detector, the index of the maximum of |hilbert(x_d)|: int array (3,)."""
    return np.argmax(np.abs(hilbert(np.asarray(x, dtype=np.float64), axis=-1)), axis=-1).astype(np.int64)


def temporal_window(n, fs, t_peak_idx, keep_s, ramp_s=0.05):
    """w (3, n): 0 before t_peak - keep_s - ramp_s, raised-cosine ramp, 1 from t_peak - keep_s on."""
    t_peak_idx = np.atleast_1d(np.asarray(t_peak_idx))
    i = np.arange(n, dtype=np.float64)
    w = np.empty((len(t_peak_idx), n))
    ramp = ramp_s * fs
    for d, tp in enumerate(t_peak_idx):
        start1 = float(tp) - keep_s * fs
        u = np.clip((i - (start1 - ramp)) / ramp, 0.0, 1.0)
        w[d] = 0.5 * (1.0 - np.cos(np.pi * u))
    return w


def coh_boundaries(n, fs, t_peak_idx, seg_s):
    """Per detector, the boundaries t_peak - k seg (k >= 1, sample units) that lie inside (0, n)."""
    seg = seg_s * fs
    out = []
    for tp in np.atleast_1d(np.asarray(t_peak_idx)):
        b, k = [], 1
        while float(tp) - k * seg > 0.0:
            if float(tp) - k * seg < n:
                b.append(float(tp) - k * seg)
            k += 1
        out.append(b)
    return out


def coh_segment_weights(n, fs, t_peak_idx, seg_s, trans_s=0.02):
    """Weights w_k (3, n), k = 0..K-1, with sum_k w_k = 1.

    Segment 0 = [t_peak - seg_s, end]; segment k = [t_peak - (k+1) seg_s, t_peak - k seg_s]. Linear transitions
    of trans_s centred on each boundary. Only segments with some sample inside the window exist; K is the
    maximum over detectors and the missing segments of a detector have weight 0.
    """
    if trans_s >= seg_s:
        raise ValueError("Transition longer than a segment")
    i = np.arange(n, dtype=np.float64)
    tr = trans_s * fs
    bounds = coh_boundaries(n, fs, t_peak_idx, seg_s)
    K = 1 + max(len(b) for b in bounds)
    w = np.zeros((K, len(bounds), n))
    for d, b in enumerate(bounds):
        # s_k: 0 before boundary k, 1 after it (linear across it); s_0 = 0, s_{K_d} = 1.
        steps = [np.zeros(n)] + [np.clip((i - (bk - 0.5 * tr)) / tr, 0.0, 1.0) for bk in b] + [np.ones(n)]
        for k in range(len(b) + 1):
            w[k, d] = steps[k + 1] - steps[k]
    return [w[k] for k in range(K)]


def wrap_pi(d):
    """Map to (-pi, pi]."""
    return np.pi - np.mod(np.pi - np.asarray(d, dtype=np.float64), 2.0 * np.pi)


def coh_phase(weights, alphas):
    """phi(t) (3, n) = sum_k alpha'_k w_k(t); alpha'_0 = 0 and each jump alpha_{k+1} - alpha_k wrapped to (-pi, pi]."""
    alphas = np.asarray(alphas, dtype=np.float64)
    if len(alphas) != len(weights) or alphas[0] != 0.0:
        raise ValueError("alphas must have one value per segment and alphas[0] = 0")
    unwrapped = np.concatenate([[0.0], np.cumsum(wrap_pi(np.diff(alphas)))])
    return sum(a * w for a, w in zip(unwrapped, weights))


def coh_alphas(row_index, j, K):
    """alphas[0] = 0, alphas[1:] ~ U[0, 2 pi) from SeedSequence([row_index, 160303, j])."""
    rng = np.random.default_rng(np.random.SeedSequence([int(row_index), COH_SEED_TAG, int(j)]))
    alphas = np.zeros(int(K))
    alphas[1:] = rng.uniform(0.0, 2.0 * np.pi, int(K) - 1)
    return alphas


def apply_coh(x, x_hilbert_imag, phi):
    """Re[(x + i H x) e^{i phi}] = x cos(phi) - (H x) sin(phi)."""
    return np.asarray(x, dtype=np.float64) * np.cos(phi) - np.asarray(x_hilbert_imag, dtype=np.float64) * np.sin(phi)


def zscore_like_training(x, eps=1e-6):
    """Per-sample, per-detector z-score as scripts/m13/train_m13_3.py:264-268 (augment_on_gpu), in float32.

    There: x float32, mean over the last axis, std with unbiased=False (population), eps = AUG_ZSCORE_EPS = 1e-6
    (train_m13_3.py:88) added to the std, (x - mean) / (std + eps). torch and numpy reduce in a different order,
    so equality is to float32 rounding, not bitwise.
    """
    x = np.asarray(x, dtype=np.float32)
    mean = x.mean(axis=-1, keepdims=True, dtype=np.float32)
    std = x.std(axis=-1, keepdims=True, dtype=np.float32)
    return ((x - mean) / (std + np.float32(eps))).astype(np.float32)
