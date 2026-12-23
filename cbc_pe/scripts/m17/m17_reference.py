#!/usr/bin/env python3
"""M17: noise model Sigma, reduced marginal information of the input I_red, u = W ds_perp, piece profile b_T and
G-SIGMA per row and label (pre-registration M17 §3.3, §3.4, §4.1, §4.3, §6; amendment 5: band model; amendment 7:
I_red_eff), and E0b with the band model. Local CPU (gw-env), numpy only.

Noise model (§3.3): per PSD key (--noise-dir/noise_<key>.npy, (1024, 3, 16384) float16, m16_make_noise), P_k per
detector = mean over the realizations j < 512 (block A of B2) of |rfft(n_j)|^2, float64, rectangular window, no
normalization: the convention of m16_fisher.noise_power, which averages every realization of the file and so cannot be
called on block A; noise_power_block repeats its formula on a subset of j.
Band mask (amendment 5): bins k with BAND_HZ[0] <= f_k <= BAND_HZ[1], f_k = k fs / N (fs = 4096, N = 16384), i.e.
30 <= f <= 1024 Hz; no window. DC and Nyquist lie outside the band.
Inner product (same formula as m16_fisher.fisher_x, restricted to the mask): <a, b> = sum_det sum_{k in band}
2 Re[a^_k b^_k*] / P_k, a^ = rfft(a).
Whitening W (time domain): W a = sqrt(N) irfft(A), A_k = a^_k / sqrt(P_k) for k in band, A_k = 0 otherwise.
Parseval for real irfft with zero DC and Nyquist, sum_t x_t^2 = (2/N) sum_{0<k<N/2} |X_k|^2, gives
(W a).(W b) = <a, b>: the bins outside the band are dropped exactly as in the inner product.

Derivatives (points/row_<i>.npz of m17_make_points, float32 -> float64), parameters PARAMS = mc, chi, q, dchi, tc,
phic, lnd: centred (s_+ - s_-) / (delta_+ - delta_-) if both sides are available; one-sided (s_+- - s_c) / delta_+-
if only one; absent otherwise (left out of the marginalization of that row, flagged in deriv_scheme).

Per label e in {mc, chi}: N_e = the other available parameters, G = their derivatives, prior covariance P_N (§3.4):
q P_q; tc P_tc; phic P_phic; lnd P_lnd; mc P_mc; (chi, dchi) P_chi (2x2, central q). For e = mc the full (chi, dchi)
block (if one of them is absent, the marginal variance of the other); for e = chi, dchi with the conditional variance
Var(dchi | chi) = P_chi[1,1] - P_chi[0,1]^2 / P_chi[0,0] (rule given by the M17 implementation prompt as "amendment 1").
The target label has no prior.
  I_cond = <D_e, D_e>; A = <G, G>, b = <G, D_e>, M = A + P_N^-1, beta = M^-1 b (solved on the diagonally rescaled
  M as m16_fisher.marginals; cond recorded; not positive definite or cond > m16_fisher.COND_MAX -> NaN, solve_ok
  False); I_red = I_cond - b.beta (= D_e^T (Sigma + G P_N G^T)^-1 D_e by Woodbury); ds_perp = D_e - G beta;
  u = W ds_perp. Note |u|^2 = I_red - beta^T P_N^-1 beta <= I_red: equality only for a flat prior; the ratio
  |u|^2 / I_red is stored.
  Pieces per detector, relative to t_arrival_idx t_a of the M16 row (fs = 4096): T0 [t_a - 0.25 s, end),
  T1 [t_a - 0.5 s, t_a - 0.25 s), T2 [t_a - 1 s, t_a - 0.5 s), T3 [t_a - 2 s, t_a - 1 s), T4 [start, t_a - 2 s);
  b_T = |u_T|^2 / |u|^2 summed over detectors. For chi also b_T_cond_chi: the same with W D_chi (not projected).
G-SIGMA: z_j = <ds_perp, n_j> (= u . W n_j) for j >= 512 (block B), n_j float64; ratio Var_j(z_j) (ddof = 1) / |u|^2
(gsigma_ratio, per label); also for the central signal s (points central): Var_j(<s, n_j>) / <s, s> (gsigma_ratio_s).
I_red_eff (amendment 7), per label, empirical correction with gamma = gsigma_ratio: t = Sigma^-1 ds_perp is the optimal
filter of the model, t^T D_e = I_red; noise variance of its output |u|^2 in the model, gamma |u|^2 in the real noise;
prior term I_red - |u|^2 (nuisances, unchanged). Hence I_red_eff = I_red^2 / (I_red + (gamma - 1) |u|^2); equal to I_red
for gamma = 1; NaN if gamma, I_red or |u|^2 is not finite.
E0b (band model): F_X = <fisher_dX_a, fisher_dX_b> with the band inner product and the block-A P_k, fisher_dX of the
M16 row (signals_final_v2, 11 parameters of m16_fisher.FISHER_PARAMS); marginals of Mc and chi_eff with
m16_fisher.marginals (same prior I_prior and parameter set as m16_fisher for that row: reduced_set_dropped removed if
reduced_set, from fisher_final; theta0_intrinsic of the M16 row); e0b_band = I_marg,X / I_marg_PE of fisher_final;
e0b_m16 = E0b of fisher_final (for comparison).

Output: --out-dir (must not exist) with row_<i:06d>.npz, psd_<key>.npy ((3, N/2 + 1) float64) and manifest.json.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import sys
import time
import traceback

os.environ.setdefault("OMP_NUM_THREADS", "1")

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT / "scripts" / "m16"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import m16_common as mc  # noqa: E402
import m16_fisher as fs  # noqa: E402

PARAMS = ["mc", "chi", "q", "dchi", "tc", "phic", "lnd"]  # tags of the point names of m17_make_points
LABELS = ["mc", "chi"]
N_NOISE = 1024
SPLIT_B2 = 512  # block A: j < 512 (Sigma model); block B: j >= 512 (G-SIGMA)
BAND_HZ = (30.0, 1024.0)  # amendment 5: inner product and whitening restricted to these bins (inclusive)
PIECES = ["T0", "T1", "T2", "T3", "T4"]
# (start, end) in seconds relative to t_arrival; None = window edge.
PIECE_S = [(-0.25, None), (-0.5, -0.25), (-1.0, -0.5), (-2.0, -1.0), (None, -2.0)]

require = fs.require
sha256_file = fs.sha256_file
load_npz = fs.load_npz


def noise_power_block(noise, js):
    """m16_fisher.noise_power on the realizations js only: mean of |rfft(float64 n_j)|^2, (3, N/2 + 1)."""
    acc = np.zeros((noise.shape[1], noise.shape[2] // 2 + 1))
    for j in js:
        acc += np.abs(np.fft.rfft(np.asarray(noise[j], dtype=np.float64), axis=-1)) ** 2
    P = acc / len(js)
    require(np.all(np.isfinite(P[:, 1:-1])) and np.all(P[:, 1:-1] > 0), "non-positive P_k")
    return P


def band_mask(n=mc.N_SAMPLES, fs_hz=mc.FS):
    """Boolean (N/2 + 1,): BAND_HZ[0] <= k fs / N <= BAND_HZ[1]; DC and Nyquist must be outside."""
    f = np.arange(n // 2 + 1) * fs_hz / n
    m = (f >= BAND_HZ[0]) & (f <= BAND_HZ[1])
    require(not m[0] and not m[-1], "band mask contains DC or Nyquist")
    return m


def inner_band(D, P, mask):
    """m16_fisher.fisher_x restricted to the mask: sum_det sum_{k in mask} 2 Re[a^ b^*] / P_k; D (M, 3, N)."""
    A = np.fft.rfft(D, axis=-1)[..., mask] / np.sqrt(P[:, mask])
    A = A.reshape(A.shape[0], -1)
    return 2.0 * np.real(A @ A.conj().T)


def whiten(a, P, mask):
    """W a (..., 3, N): sqrt(N) irfft(rfft(a) / sqrt(P)) on the mask, other bins zeroed, so |W a|^2 = <a, a>_band."""
    n = a.shape[-1]
    A = np.fft.rfft(a, axis=-1)
    A[..., mask] /= np.sqrt(P[:, mask])
    A[..., ~mask] = 0.0
    return np.sqrt(n) * np.fft.irfft(A, n=n, axis=-1)


def piece_masks(t_arrival_idx, n=mc.N_SAMPLES, fs_hz=mc.FS):
    """Boolean (5, 3, n): piece T of each detector; the pieces partition the window."""
    masks = np.zeros((len(PIECES), len(t_arrival_idx), n), dtype=bool)
    for d, ta in enumerate(t_arrival_idx):
        for t, (a, b) in enumerate(PIECE_S):
            lo = 0 if a is None else int(np.clip(ta + int(round(a * fs_hz)), 0, n))
            hi = n if b is None else int(np.clip(ta + int(round(b * fs_hz)), 0, n))
            masks[t, d, lo:hi] = True
    require(np.all(masks.sum(axis=0) == 1), "pieces do not partition the window")
    return masks


def piece_fractions(x, masks):
    tot = float(np.sum(x ** 2))
    return np.array([float(np.sum(x[m] ** 2)) / tot for m in masks])


def derivatives(pts):
    """(D (7, 3, N) float64, NaN if absent, scheme (7,))."""
    names = [str(x) for x in pts["point_names"]]
    avail, delta = np.asarray(pts["available"], dtype=bool), np.asarray(pts["delta"], dtype=np.float64)
    sig = pts["signals"]
    require(names[0] == "central" and avail[0], "central point not available")
    s_c = np.asarray(sig[0], dtype=np.float64)
    D = np.full((len(PARAMS),) + s_c.shape, np.nan)
    scheme = []
    for a, tag in enumerate(PARAMS):
        kp, km = names.index(f"{tag}+"), names.index(f"{tag}-")
        if avail[kp] and avail[km]:
            D[a] = (np.asarray(sig[kp], dtype=np.float64) - np.asarray(sig[km], dtype=np.float64)) / (delta[kp] - delta[km])
            scheme.append("centred")
        elif avail[kp] or avail[km]:
            k = kp if avail[kp] else km
            D[a] = (np.asarray(sig[k], dtype=np.float64) - s_c) / delta[k]
            scheme.append("one_sided_plus" if avail[kp] else "one_sided_minus")
        else:
            scheme.append("absent")
    return D, np.array(scheme)


def prior_cov(pts, label):
    """Prior covariance (7, 7) over PARAMS for the nuisances of label (§3.4; the row and column of label unused)."""
    Pchi = np.asarray(pts["P_chi"], dtype=np.float64)
    C = np.diag([float(pts["P_mc"]), Pchi[0, 0], float(pts["P_q"]), Pchi[1, 1], float(pts["P_tc"]),
                 float(pts["P_phic"]), float(pts["P_lnd"])])
    ic, idc = PARAMS.index("chi"), PARAMS.index("dchi")
    if label == "mc":
        C[ic, idc] = C[idc, ic] = Pchi[0, 1]
    elif label == "chi":
        C[idc, idc] = Pchi[1, 1] - Pchi[0, 1] ** 2 / Pchi[0, 0]  # Var(dchi | chi_eff)
    else:
        raise ValueError(label)
    return C


def solve_rescaled(M, b):
    """beta = M^-1 b on A = D^-1/2 M D^-1/2 (m16_fisher.marginals); (beta, eig_min_A, cond_A, cond_M, ok)."""
    M = 0.5 * (M + M.T)
    evM = np.linalg.eigvalsh(M)
    cond_M = float(evM[-1] / evM[0]) if evM[0] > 0 else np.inf
    d = np.diag(M).copy()
    nan = np.full(len(b), np.nan)
    if not np.all(d > 0):
        return nan, np.nan, np.inf, cond_M, False
    s = 1.0 / np.sqrt(d)
    A = M * np.outer(s, s)
    A = 0.5 * (A + A.T)
    ev = np.linalg.eigvalsh(A)
    cond = float(ev[-1] / ev[0]) if ev[0] > 0 else np.inf
    ok = bool(ev[0] > 0 and cond <= fs.COND_MAX)
    beta = s * np.linalg.solve(A, s * b) if ok else nan
    return beta, float(ev[0]), cond, cond_M, ok


def e0b_band(sig, fz, P, mask):
    """E0b with the band model: (e0b (2,), I_marg_X (2,), conditioning [eig_min_A, eig_max_A, cond_A, cond_M], ok).

    F_X = inner_band(fisher_dX); marginals as m16_fisher.marginals over the parameter set of fisher_final for the row,
    prior I_prior of fisher_final; divided by I_marg_PE of fisher_final."""
    names = [str(x) for x in sig["fisher_params"]]
    require(names == fs.FISHER_PARAMS, f"M16 signals fisher_params {names}")
    require([str(x) for x in fz["fisher_params"]] == fs.FISHER_PARAMS, "fisher_final fisher_params")
    dX = np.asarray(sig["fisher_dX"], dtype=np.float64)
    require(dX.shape == (len(names), 3, mc.N_SAMPLES), f"fisher_dX shape {dX.shape}")
    theta0 = np.asarray(sig["theta0_intrinsic"], dtype=np.float64)
    drop = {str(x) for x in fz["reduced_set_dropped"]} if bool(fz["reduced_set"]) else set()
    keep = [i for i, n in enumerate(names) if n not in drop]
    sub = [names[i] for i in keep]
    I_x = inner_band(dX, P, mask)
    prior = np.asarray(fz["I_prior"], dtype=np.float64)[keep]  # = m16_fisher.prior_diag(sub, q_prior_var)
    im_x, cond, ok = fs.marginals(I_x[np.ix_(keep, keep)], sub, prior, theta0)
    return im_x / np.asarray(fz["I_marg_PE"], dtype=np.float64), im_x, np.array(cond), ok


def effective_information(I_red, u_norm2, gamma):
    """Amendment 7: I_red^2 / (I_red + (gamma - 1) |u|^2) per label; NaN where any input is not finite."""
    out = np.full(I_red.shape, np.nan)
    ok = np.isfinite(I_red) & np.isfinite(u_norm2) & np.isfinite(gamma)
    out[ok] = I_red[ok] ** 2 / (I_red[ok] + (gamma[ok] - 1.0) * u_norm2[ok])
    return out


def process_row(pts, t_arrival_idx, P, noise, mask):
    D, scheme = derivatives(pts)
    present = [a for a in range(len(PARAMS)) if scheme[a] != "absent"]
    masks = piece_masks(t_arrival_idx)
    nL, nN = len(LABELS), len(PARAMS) - 1
    n = D.shape[-1]
    out = dict(I_cond=np.full(nL, np.nan), I_red=np.full(nL, np.nan), u=np.zeros((nL, 3, n), dtype=np.float32),
               u_norm2=np.full(nL, np.nan), u_norm2_over_I_red=np.full(nL, np.nan),
               b_T=np.full((nL, len(PIECES)), np.nan), b_T_cond_chi=np.full(len(PIECES), np.nan),
               beta=np.full((nL, nN), np.nan), nuisance_names=np.full((nL, nN), "", dtype="<U8"),
               n_nuisance=np.zeros(nL, dtype=np.int64), prior_N=np.full((nL, nN, nN), np.nan),
               eig_min_A=np.full(nL, np.nan), cond_A=np.full(nL, np.nan), cond_M=np.full(nL, np.nan),
               solve_ok=np.zeros(nL, dtype=bool), label_available=np.zeros(nL, dtype=bool),
               gsigma_ratio=np.full(nL, np.nan), gsigma_var_z=np.full(nL, np.nan),
               gsigma_mean_z=np.full(nL, np.nan), gsigma_ratio_s=np.nan, gsigma_var_z_s=np.nan,
               gsigma_mean_z_s=np.nan, s_norm2=np.nan)
    perp = np.full((nL, 3, n), np.nan)
    for i, lab in enumerate(LABELS):
        e = PARAMS.index(lab)
        if scheme[e] == "absent":
            continue
        out["label_available"][i] = True
        N = [a for a in present if a != e]
        out["n_nuisance"][i] = len(N)
        out["nuisance_names"][i, :len(N)] = [PARAMS[a] for a in N]
        Gram = inner_band(np.concatenate([D[N], D[e][None]]), P, mask)
        out["I_cond"][i] = I_cond = Gram[-1, -1]
        if N:
            C = prior_cov(pts, lab)[np.ix_(N, N)]
            out["prior_N"][i, :len(N), :len(N)] = C
            b = Gram[:-1, -1]
            beta, ev0, cA, cM, ok = solve_rescaled(Gram[:-1, :-1] + np.linalg.inv(C), b)
            out["eig_min_A"][i], out["cond_A"][i], out["cond_M"][i], out["solve_ok"][i] = ev0, cA, cM, ok
            if not ok:
                continue
            out["beta"][i, :len(N)] = beta
            out["I_red"][i] = I_cond - float(b @ beta)
            perp[i] = D[e] - np.tensordot(beta, D[N], axes=1)
        else:
            out["solve_ok"][i] = True
            out["I_red"][i] = I_cond
            perp[i] = D[e]
        u = whiten(perp[i], P, mask)
        out["u"][i] = u.astype(np.float32)
        out["u_norm2"][i] = float(np.sum(u ** 2))
        out["u_norm2_over_I_red"][i] = out["u_norm2"][i] / out["I_red"][i]
        out["b_T"][i] = piece_fractions(u, masks)
        if lab == "chi":
            out["b_T_cond_chi"] = piece_fractions(whiten(D[e], P, mask), masks)

    # G-SIGMA: z_j = <ds_perp, n_j>_band, block B, one pass over the noise for both labels and the central s.
    s_c = np.asarray(pts["signals"][0], dtype=np.float64)
    out["s_norm2"] = float(inner_band(s_c[None], P, mask)[0, 0])
    done = [i for i in range(nL) if np.all(np.isfinite(perp[i]))]
    X = np.concatenate([perp[done], s_c[None]])  # last row: central signal s
    Y = np.conj(np.fft.rfft(X, axis=-1)[..., mask]) / P[:, mask]
    js = range(SPLIT_B2, noise.shape[0])
    z = np.empty((X.shape[0], len(js)))
    for c, j in enumerate(js):
        Nj = np.fft.rfft(np.asarray(noise[j], dtype=np.float64), axis=-1)[..., mask]
        z[:, c] = 2.0 * np.real(np.sum(Y * Nj[None], axis=(-2, -1)))
    for c, i in enumerate(done):
        out["gsigma_var_z"][i] = float(np.var(z[c], ddof=1))
        out["gsigma_mean_z"][i] = float(np.mean(z[c]))
        out["gsigma_ratio"][i] = out["gsigma_var_z"][i] / out["u_norm2"][i]
    out["I_red_eff"] = effective_information(out["I_red"], out["u_norm2"], out["gsigma_ratio"])
    out["gsigma_var_z_s"] = float(np.var(z[-1], ddof=1))
    out["gsigma_mean_z_s"] = float(np.mean(z[-1]))
    out["gsigma_ratio_s"] = out["gsigma_var_z_s"] / out["s_norm2"]
    out.update(params=np.array(PARAMS), labels=np.array(LABELS), deriv_scheme=scheme, pieces=np.array(PIECES),
               piece_s=np.array([[np.nan if x is None else x for x in ab] for ab in PIECE_S]),
               t_arrival_idx=np.asarray(t_arrival_idx, dtype=np.int64), n_gsigma=noise.shape[0] - SPLIT_B2)
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--rows-file", type=Path, required=True, help="rows_long.txt of M16")
    parser.add_argument("--points-dir", type=Path, required=True, help="m17_make_points output")
    parser.add_argument("--noise-dir", type=Path, required=True, help="m16_make_noise output (noise_val_k1024)")
    parser.add_argument("--m16-signals-dir", type=Path, required=True,
                        help="m16_make_signals output (t_arrival_idx, fisher_dX, theta0_intrinsic)")
    parser.add_argument("--m16-fisher-dir", type=Path, required=True,
                        help="m16_fisher output (fisher_final: I_prior, reduced_set, I_marg_PE, E0b)")
    parser.add_argument("--out-dir", type=Path, required=True, help="Must not exist; created")
    parser.add_argument("--data-root", type=Path,
                        help="If given, relative --points-dir, --noise-dir, --m16-signals-dir, --out-dir are under it")
    parser.add_argument("--only-row", type=int, help="Process only this row of --rows-file")
    args = parser.parse_args()
    if args.data_root is not None:
        for k in ("points_dir", "noise_dir", "m16_signals_dir", "m16_fisher_dir", "out_dir"):
            v = getattr(args, k)
            if not v.is_absolute():
                setattr(args, k, args.data_root / v)
    require(not args.out_dir.exists(), f"--out-dir exists: {args.out_dir}")
    row_ids = [int(x) for x in (l.split("#", 1)[0].strip() for l in args.rows_file.read_text().splitlines()) if x]
    selected = row_ids if args.only_row is None else [args.only_row]
    require(set(selected) <= set(row_ids), f"--only-row {args.only_row} not in {args.rows_file}")
    inputs = {i: dict(points=args.points_dir / f"row_{i:06d}.npz", m16_signals=args.m16_signals_dir / f"row_{i:06d}.npz",
                      m16_fisher=args.m16_fisher_dir / f"row_{i:06d}.npz")
              for i in selected}
    require(mc.FS == 4096 and mc.N_SAMPLES == 16384, f"fs {mc.FS}, N {mc.N_SAMPLES}")
    mask = band_mask()
    missing = [str(p) for d in inputs.values() for p in d.values() if not p.exists()]
    require(not missing, f"Missing inputs: {missing}")
    args.out_dir.mkdir(parents=True, exist_ok=False)

    P_cache, noise_files, records, failures = {}, {}, [], []
    t_all = time.perf_counter()
    for i in selected:
        t0 = time.perf_counter()
        try:
            pts = load_npz(inputs[i]["points"])
            require(int(pts["row_index"]) == i, f"points row_index {int(pts['row_index'])}")
            key = str(pts["psd_key"])
            with np.load(inputs[i]["m16_signals"], allow_pickle=False) as a:
                require(int(a["row_index"]) == i and str(a["psd_key"]) == key, "M16 signals row/psd_key mismatch")
                t_arrival = np.asarray(a["t_arrival_idx"], dtype=np.int64)
                sig = {k: a[k] for k in ("fisher_params", "fisher_dX", "theta0_intrinsic")}
            fz = load_npz(inputs[i]["m16_fisher"])
            require(int(fz["row_index"]) == i and str(fz["psd_key"]) == key, "M16 fisher row/psd_key mismatch")
            for k in ("I_prior", "reduced_set", "reduced_set_dropped", "I_marg_PE", "E0b"):
                require(k in fz, f"fisher_final has no {k}")
            npath = args.noise_dir / f"noise_{key}.npy"
            noise = np.load(npath, mmap_mode="r")
            require(noise.shape == (N_NOISE, 3, mc.N_SAMPLES), f"{npath}: shape {noise.shape}")
            if key not in P_cache:
                P_cache[key] = noise_power_block(noise, range(SPLIT_B2))
                dest = args.out_dir / f"psd_{key}.npy"
                with dest.open("xb") as f:
                    np.save(f, P_cache[key])
                noise_files[key] = dict(noise=str(npath), noise_sha256=sha256_file(npath), psd_file=dest.name,
                                        psd_sha256=sha256_file(dest))
            out = process_row(pts, t_arrival, P_cache[key], noise, mask)
            e0b, im_x, e0b_cond, e0b_ok = e0b_band(sig, fz, P_cache[key], mask)
            out.update(row_index=i, psd_key=np.array(key), e0b_band=e0b, e0b_m16=np.asarray(fz["E0b"], dtype=np.float64),
                       e0b_band_I_marg_X=im_x, e0b_band_conditioning=e0b_cond, e0b_band_ok=e0b_ok,
                       e0b_labels=np.array(fs.LABELS), e0b_reduced_set=bool(fz["reduced_set"]),
                       band_hz=np.array(BAND_HZ), n_band_bins=int(mask.sum()))
            dest = args.out_dir / f"row_{i:06d}.npz"
            with dest.open("xb") as f:
                np.savez_compressed(f, **out)
            records.append(dict(row_index=i, file=dest.name, sha256=sha256_file(dest), psd_key=key,
                                input_sha256={k: sha256_file(v) for k, v in inputs[i].items()},
                                deriv_scheme=dict(zip(PARAMS, out["deriv_scheme"].tolist())),
                                I_red=out["I_red"].tolist(), I_red_eff=out["I_red_eff"].tolist(),
                                u_norm2_over_I_red=out["u_norm2_over_I_red"].tolist(),
                                gsigma_ratio=out["gsigma_ratio"].tolist(), gsigma_ratio_s=float(out["gsigma_ratio_s"]),
                                e0b_band=out["e0b_band"].tolist(), e0b_m16=out["e0b_m16"].tolist(),
                                solve_ok=out["solve_ok"].tolist(),
                                cond_A=out["cond_A"].tolist(), time_s=time.perf_counter() - t0))
            print(f"row {i}: {time.perf_counter() - t0:.1f} s; schemes {out['deriv_scheme'].tolist()}; I_red "
                  f"{np.array2string(out['I_red'], precision=4)}; |u|^2/I_red "
                  f"{np.array2string(out['u_norm2_over_I_red'], precision=4)}; G-SIGMA "
                  f"{np.array2string(out['gsigma_ratio'], precision=4)}, s {out['gsigma_ratio_s']:.4f}; E0b band "
                  f"{np.array2string(out['e0b_band'], precision=4)} (M16 {np.array2string(out['e0b_m16'], precision=4)})",
                  flush=True)
        except Exception as exc:
            failures.append(dict(row_index=i, error=f"{type(exc).__name__}: {exc}", traceback=traceback.format_exc()))
            print(f"row {i} FAILED: {type(exc).__name__}: {exc}", flush=True)

    with (args.out_dir / "manifest.json").open("x") as f:
        json.dump(dict(
            created_utc=datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ"),
            args={k: str(v) for k, v in vars(args).items()}, row_ids=selected,
            rows_file_sha256=sha256_file(args.rows_file),
            scripts_sha256={Path(m.__file__).name: sha256_file(m.__file__) for m in (sys.modules[__name__], fs, mc)},
            params=PARAMS, labels=LABELS, pieces=dict(zip(PIECES, [list(x) for x in PIECE_S])),
            noise=dict(n=N_NOISE, block_A="j < 512 (P_k)", block_B="j >= 512 (G-SIGMA)", files=noise_files),
            conventions=dict(
                P_k="mean over block A of |rfft(float64 n_j)|^2 (m16_fisher.noise_power)",
                band_mask=dict(band_hz=list(BAND_HZ), rule="k with band_hz[0] <= k fs / N <= band_hz[1], inclusive; "
                               "fs = 4096, N = 16384; no window (amendment 5)", n_bins=int(mask.sum()),
                               k_min=int(np.flatnonzero(mask)[0]), k_max=int(np.flatnonzero(mask)[-1])),
                inner_product="m16_fisher.fisher_x formula on the band mask: sum_det sum_{k in band} 2 Re[a^ b^*] / P_k",
                whitening="sqrt(N) irfft(rfft(a)/sqrt(P_k)) on the band mask, other bins zeroed",
                prior_chi_label="Var(dchi | chi_eff) = P_chi[1,1] - P_chi[0,1]^2 / P_chi[0,0]",
                prior_mc_label="(chi_eff, dchi) full 2x2 block", solve="diagonal rescaling, cond_max "
                f"{fs.COND_MAX:g}", gsigma="Var_j(z_j), ddof = 1, / |u|^2; gsigma_ratio_s: same with the central s, / <s, s>",
                I_red_eff="amendment 7: I_red^2 / (I_red + (gamma - 1) |u|^2), gamma = gsigma_ratio, |u|^2 = u_norm2, "
                          "per row and label. t = Sigma^-1 ds_perp is the optimal filter of the model; t^T d_e s = "
                          "I_red; variance of the model |u|^2, real gamma |u|^2; prior term I_red - |u|^2. NaN if "
                          "gamma, I_red or u_norm2 is not finite",
                e0b_band="F_X = band inner product of fisher_dX (M16 signals row), block-A P_k; m16_fisher.marginals "
                         "with I_prior and parameter set (reduced_set) of fisher_final; / I_marg_PE of fisher_final; "
                         "e0b_m16 = E0b of fisher_final"),
            rows=records, failures=failures, wall_s=time.perf_counter() - t_all), f, indent=2)
    print(f"Done: {len(records)} rows, {len(failures)} failed; {args.out_dir / 'manifest.json'}", flush=True)
    if failures:
        sys.exit(2)


if __name__ == "__main__":
    main()
