#!/usr/bin/env python3
"""M17: the 19 points per row (pre-registration M17 §3.2, amendments 2, 3, 4 and 6) and the nuisance priors of §3.4.
Local CPU (gw-env).

Inputs per row i of --rows-file (rows_long.txt of M16): --m16-signals-dir/row_<i>.npz (m16_make_signals,
signals_final_v2), --m16-fisher-dir/row_<i>.npz (m16_fisher, fisher_final), --pe-dir/row_<i>.npz (m13_11_run_pe).
The Row is rebuilt with m16_make_signals (setup_g3, row_contexts over the same rows file, build_row, central_signal);
the rebuilt central L(s) and its rounding residual eps0 must reproduce net_signals[central, full] and
point_rounding_residual_s[central] of M16.

Coordinates theta' = (Mc, chi_eff, q, dchi), q = m2/m1, dchi = chi1z - chi2z; from (q, chi_eff, dchi):
chi1z = chi_eff + q dchi / (1 + q), chi2z = chi_eff - dchi / (1 + q); masses from m16_make_signals.masses_from_q.

Points (POINT_NAMES), around the S15 central of the network, condition "full", float32 L(s) without z-score:
  central                net_signals[central, full] of M16;
  mc+-, chi+-, q+-,      amendment 6: LINEAR points s +- delta_a d_a, s = S15 central, delta_a = 0.1 sigma_cond(a)
  dchi+-                 (below), symmetric, not bounded by the support; d_a = derivative along one coordinate of
                         theta', the other three fixed (chi: chi1z and chi2z shifted equally, as M16), from the
                         Fisher derivatives of M16 (below). Unavailable: "rom_align_failed", "rom_fd_failed" or
                         sigma_cond not available;
  mc2+-, chi2+-          the +-2 sigma_post points of M16 (mc+-2, chi+-2) copied, with their M16 deltas;
  tc+-, phic+-, lnd+-    amendment 2: exact transformations of s = S15 central, delta_a = 0.1 sigma_cond(a) (amendment
                         4; was 0.1 sigma_F(a)), +-:
                         t_c s(t - delta) (rfft * exp(-2 pi i f delta), Nyquist zeroed, same delta in the 3
                         detectors, + = later); phi_c s cos(2 delta) - H[s] sin(2 delta), H = net_hilbert_imag
                         [central]; ln d s exp(-delta). Check: (s+ - s-)/(2 delta) against -ds/dt (spectral), -2 H[s],
                         -s: cosine >= 0.999 and norm ratio in [0.99, 1.01] (extrinsic_check_cos, _norm_ratio), else
                         both points unavailable ("analytic_check_failed").
Intrinsic derivatives (amendment 6; replaces the S15 regeneration, the support bisection and G-FD17): rows ln Mc, q,
s1, s2 of fisher_dX of the M16 signals file. Alignment: with the analytic signals A of s and B of fisher_central_X
(scipy.signal.hilbert per detector), cc = sum_det ifft(fft(A) conj(fft(B))); the integer lag of max |cc| must be 0 and
|cc| / (|A| |B|) >= 0.9999 (rom_align_lag, _overlap); theta = angle(cc[0]) (rom_align_phase); amplitude: |Re[B exp(i
theta)]| / |s| over the 3 detectors in [0.99, 1.01] (rom_align_norm_ratio); else the four coordinates are unavailable.
Each derivative d -> Re[hilbert(d) exp(i theta)]. Check per Fisher parameter (rom_fd_names):
fisher_dX vs fisher_dX_half, cosine >= 0.999 and norm ratio in [0.99, 1.01] (rom_fd_cos, rom_fd_norm_ratio). To theta'
with the J of sigma_cond; a coordinate is unavailable if any Fisher derivative it uses (THETA_PRIME_USES) fails.
deriv (7, 3, n), order SIGMA_COND_NAMES: the derivatives per unit of each parameter; intrinsic NaN if the alignment or
the check fails; extrinsic = the analytic ones (always stored).
sigma_cond(a) (amendment 4): conditional std of F_PE without prior, 1/sqrt(I'_aa), I' = J^T I_PE J, I_PE (11x11) of
fisher_final over the Fisher parameters (ln Mc, q, s1, s2, ..., t_c, phi_c, ln d), a over theta' plus t_c, phi_c, ln d
(SIGMA_COND_NAMES); columns of J at the central point: Mc (q, chi_eff, dchi fixed) (1/Mc) e_lnMc; chi_eff (q, dchi
fixed) e_s1 + e_s2; q (Mc, chi_eff, dchi fixed) e_q + dchi/(1+q)^2 (e_s1 + e_s2); dchi (Mc, q, chi_eff fixed)
q/(1+q) e_s1 - 1/(1+q) e_s2; t_c, phi_c, ln d their own axes. The other Fisher parameters are held fixed.
sigma_F(a) (stored for comparison only, no longer a step scale): marginal std of F_PE with the M16 prior, Sigma =
(I_PE + diag(I_prior))^-1 over the parameter set m16_fisher used for that row (reduced_set_dropped removed if
reduced_set), solved on the rescaled matrix as m16_fisher.marginals. sigma_post_intrinsic (mc, chi, q from sigma_post
of M16; dchi = std of posterior_spin1z - posterior_spin2z of the PE) is stored for comparison only.
No new Fisher computation. delta is signed, in the units of its coordinate (Mc Msun; chi_eff, q, dchi, ln d
dimensionless; t_c s; phi_c rad).

Priors (§3.4): P_q = q_prior_var of m16_fisher; P_chi (2x2, (chi_eff, dchi), central q); P_tc = 0.1^2/3;
P_phic = pi^2/3; P_lnd = Var(ln SNR), SNR ~ U[10, 25) (analytic); P_mc = var of Mc of the G3T train rows with
Mc <= 21.342 Msun (y_train of m13_13_g3t/fp16_memmap, loaded and checked as m16_make_noise select-e3).

Output: --out-dir (must not exist) with row_<i:06d>.npz (compressed) and manifest.json.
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
from scipy.signal import hilbert

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / "scripts" / "m16"))
import m16_common as mc  # noqa: E402
import m16_make_signals as ms  # noqa: E402
import m16_fisher as fs  # noqa: E402
import m16_make_noise as mn  # noqa: E402  (G3_DATASET_ID)
from src.paths import dataset_processed_dir  # noqa: E402
from scripts.generate_m11_final_G1 import require, resolve_cached_psd_files  # noqa: E402
import scripts.m13.generate_m13_G3_whitening as g3  # noqa: E402
from scripts.m13.generate_m13_G2_band import read_g1_contract  # noqa: E402

POINT_NAMES = ["central", "mc+", "mc-", "chi+", "chi-", "q+", "q-", "dchi+", "dchi-",
               "tc+", "tc-", "phic+", "phic-", "lnd+", "lnd-", "mc2+", "mc2-", "chi2+", "chi2-"]
M16_COPY = {"central": "central", "mc2+": "mc+2", "mc2-": "mc-2", "chi2+": "chi+2", "chi2-": "chi-2"}
DELTA_UNITS = ["", "Msun", "Msun", "1", "1", "1", "1", "1", "1", "s", "s", "rad", "rad", "1", "1",
               "Msun", "Msun", "1", "1"]
THETA_PRIME_NAMES = ["chirp_mass", "chi_eff", "q", "delta_chi"]
INTRINSIC_DIRS = ["mc", "chi", "q", "dchi"]  # directions in theta' (index in THETA_PRIME_NAMES)
EXTRINSIC = [("t_c", "tc"), ("phi_c", "phic"), ("ln_distance", "lnd")]
LOCAL_STEP_K = 0.1  # mc, chi, q, dchi: linear points s +- delta d, delta = 0.1 sigma_cond (amendments 4, 6)
ROM_FISHER_NAMES = ["ln_chirp_mass", "q", "spin1z", "spin2z"]  # rows of fisher_dX used (amendment 6)
THETA_PRIME_USES = dict(mc=["ln_chirp_mass"], chi=["spin1z", "spin2z"], q=["q", "spin1z", "spin2z"],
                        dchi=["spin1z", "spin2z"])  # Fisher derivatives entering each coordinate of theta'
ROM_ALIGN = dict(lag=0, overlap_min=0.9999, norm_ratio=(0.99, 1.01))  # S15 central vs fisher_central_X
ROM_FD_CHECK = dict(cos_min=0.999, norm_ratio=(0.99, 1.01))  # fisher_dX vs fisher_dX_half
EXT_STEP_K = 0.1        # extrinsic: delta_a = 0.1 sigma_cond(a), symmetric (amendments 2, 4)
SIGMA_COND_NAMES = ["chirp_mass", "chi_eff", "q", "delta_chi", "t_c", "phi_c", "ln_distance"]
EXT_CHECK = dict(cos_min=0.999, norm_ratio=(0.99, 1.01))  # (s+ - s-)/(2 delta) vs the analytic derivative
MC_NUISANCE_MAX = 21.342  # Msun; G3T train rows equivalent to D9-D10
SNR_PRIOR = (10.0, 25.0)
P_TC = 0.1 ** 2 / 3.0
P_PHIC = np.pi ** 2 / 3.0
CENTRAL_RTOL = 1e-6   # rebuilt central L(s) (float32) vs net_signals[central, full], max |diff| / max |s|
EPS0_ATOL_S = 1e-12   # rebuilt eps0 vs point_rounding_residual_s[central]


def spins_from(q, chi_eff, dchi):
    return chi_eff + q * dchi / (1.0 + q), chi_eff - dchi / (1.0 + q)


def ln_snr_variance(a, b):
    """Var(ln X), X ~ U[a, b): E ln X = [x ln x - x]/(b - a), E ln^2 X = [x (ln^2 x - 2 ln x + 2)]/(b - a)."""
    f1 = lambda x: x * np.log(x) - x  # noqa: E731
    f2 = lambda x: x * (np.log(x) ** 2 - 2.0 * np.log(x) + 2.0)  # noqa: E731
    e1 = (f1(b) - f1(a)) / (b - a)
    e2 = (f2(b) - f2(a)) / (b - a)
    return float(e2 - e1 ** 2)


def p_chi(q):
    """Covariance of (chi_eff, dchi) for chi1z, chi2z ~ U[-1, 1] independent, at mass ratio q = m2/m1."""
    v_eff = (1.0 + q ** 2) / (3.0 * (1.0 + q) ** 2)
    cov = (1.0 - q) / (3.0 * (1.0 + q))
    return np.array([[v_eff, cov], [cov, 2.0 / 3.0]])


def time_derivative(s, fs_hz):
    """ds/dt per detector (s^-1): irfft(2 pi i f rfft(s)) over the window; Nyquist bin zeroed (even n)."""
    n = s.shape[-1]
    f = np.fft.rfftfreq(n, 1.0 / fs_hz)
    D = np.fft.rfft(s, axis=-1) * (2j * np.pi * f)
    if n % 2 == 0:
        D[..., -1] = 0.0
    return np.fft.irfft(D, n=n, axis=-1)


def time_shift(s, fs_hz, tau):
    """s(t - tau) per detector by FFT: rfft(s) exp(-2 pi i f tau), Nyquist bin zeroed (even n); tau > 0 = later."""
    n = s.shape[-1]
    f = np.fft.rfftfreq(n, 1.0 / fs_hz)
    S = np.fft.rfft(s, axis=-1) * np.exp(-2j * np.pi * f * tau)
    if n % 2 == 0:
        S[..., -1] = 0.0
    return np.fft.irfft(S, n=n, axis=-1)


def extrinsic_point(param, s, H, d):
    """Exact transformation of the central S15 signal s (3, n): t_c shift, phi_c rotation, ln d rescaling."""
    if param == "t_c":
        return time_shift(s, mc.FS, d)
    if param == "phi_c":
        return s * np.cos(2.0 * d) - H * np.sin(2.0 * d)  # d/d delta at 0: -2 H[s]
    if param == "ln_distance":
        return s * np.exp(-d)
    raise ValueError(param)


def theta_at(theta0, coord, t):
    """theta' = (Mc, chi_eff, q, dchi) moved by t along coord, the other three fixed. A move in chi_eff at fixed q and
    dchi shifts chi1z and chi2z equally (the chi definition of M16)."""
    th = list(theta0)
    th[INTRINSIC_DIRS.index(coord)] += t
    return tuple(th)


def physical_params(theta):
    """(mass_1, mass_2, spin_1z, spin_2z) of theta'; OutOfSupport from masses_from_q if q is outside (0, 1]."""
    mc_, chi_, q_, dchi_ = theta
    m1, m2 = ms.masses_from_q(np.log(mc_), q_)
    return (m1, m2) + tuple(spins_from(q_, chi_, dchi_))


def rom_alignment(s, b):
    """(lag, overlap, phase, norm_ratio) of the S15 central s against the M16 Fisher central b, both (3, n) real.

    cc[k] = sum_det sum_t A(t + k) conj(B(t)) with the analytic signals A, B; lag = signed argmax |cc| (samples),
    overlap = max |cc| / (|A| |B|), phase = angle(cc[0]), so that A ~ B exp(i phase) at lag 0;
    norm_ratio = |Re[B exp(i phase)]| / |s| over the 3 detectors (the overlap does not see the amplitude)."""
    A, B = hilbert(s, axis=-1), hilbert(b, axis=-1)
    cc = np.fft.ifft(np.fft.fft(A, axis=-1) * np.conj(np.fft.fft(B, axis=-1)), axis=-1).sum(axis=0)
    k = int(np.argmax(np.abs(cc)))
    lag = k - cc.size if k > cc.size // 2 else k
    overlap = float(np.abs(cc[k]) / (np.linalg.norm(A) * np.linalg.norm(B)))
    phase = float(np.angle(cc[0]))
    norm_ratio = float(np.linalg.norm(np.real(B * np.exp(1j * phase))) / np.linalg.norm(s))
    return lag, overlap, phase, norm_ratio


def rom_derivatives(sig16, s, theta0):
    """Amendment 6: derivatives along (Mc, chi_eff, q, dchi) from the Fisher derivatives of M16, rotated to s.

    Returns (deriv {coord: (3, n) or None}, why {coord: reason or ""}, info with the alignment and the FD check)."""
    names = [str(x) for x in sig16["fisher_params"]]
    dX, dXh, cX = (np.asarray(sig16[k]) for k in ("fisher_dX", "fisher_dX_half", "fisher_central_X"))
    require(np.isrealobj(dX) and np.isrealobj(dXh) and np.isrealobj(cX), "fisher_dX / central not real")
    require(cX.shape == s.shape, f"fisher_central_X shape {cX.shape} vs {s.shape}")
    require(dX.shape == dXh.shape == (len(names),) + s.shape,
            f"fisher_dX {dX.shape}, fisher_dX_half {dXh.shape} vs {(len(names),) + s.shape}")
    rows = [names.index(x) for x in ROM_FISHER_NAMES]
    dX, dXh = dX[rows].astype(np.float64), dXh[rows].astype(np.float64)

    lag, overlap, phase, norm_ratio = rom_alignment(s, cX.astype(np.float64))
    fd_cos, fd_ratio = np.full(len(rows), np.nan), np.full(len(rows), np.nan)
    fd_ok = {}
    lo, hi = ROM_FD_CHECK["norm_ratio"]
    for i, x in enumerate(ROM_FISHER_NAMES):
        if np.any(dX[i]) and np.any(dXh[i]):  # a null derivative leaves NaN: check failed
            fd_cos[i], fd_ratio[i] = cos_and_ratio(dX[i], dXh[i])
        fd_ok[x] = bool(fd_cos[i] >= ROM_FD_CHECK["cos_min"] and lo <= fd_ratio[i] <= hi)
    info = dict(rom_align_lag=lag, rom_align_overlap=overlap, rom_align_phase=phase,
                rom_align_norm_ratio=norm_ratio,
                rom_fd_cos=fd_cos, rom_fd_norm_ratio=fd_ratio)

    msg = ""
    if not (lag == ROM_ALIGN["lag"] and overlap >= ROM_ALIGN["overlap_min"]):
        msg = f"rom_align_failed: lag {lag} samples, overlap {overlap:.6f}"
    elif not ROM_ALIGN["norm_ratio"][0] <= norm_ratio <= ROM_ALIGN["norm_ratio"][1]:
        msg = f"rom_align_failed: amplitude ratio ROM/S15 {norm_ratio:.6f}"
    if msg:
        return {c: None for c in INTRINSIC_DIRS}, {c: msg for c in INTRINSIC_DIRS}, info

    d = dict(zip(ROM_FISHER_NAMES, np.real(hilbert(dX, axis=-1) * np.exp(1j * phase))))
    mc0, _, q0, dchi0 = theta0
    d_s = d["spin1z"] + d["spin2z"]
    # Same Jacobian columns as sigma_cond, at the central point.
    deriv = dict(mc=d["ln_chirp_mass"] / mc0, chi=d_s, q=d["q"] + dchi0 / (1.0 + q0) ** 2 * d_s,
                 dchi=q0 / (1.0 + q0) * d["spin1z"] - 1.0 / (1.0 + q0) * d["spin2z"])
    why = {}
    for c in INTRINSIC_DIRS:
        bad = [i for i, x in enumerate(ROM_FISHER_NAMES) if x in THETA_PRIME_USES[c] and not fd_ok[x]]
        why[c] = "" if not bad else "rom_fd_failed: " + "; ".join(
            f"{ROM_FISHER_NAMES[i]} cos {fd_cos[i]:.6f}, norm ratio {fd_ratio[i]:.6f}" for i in bad)
        if bad:
            deriv[c] = None
    return deriv, why, info


def cos_and_ratio(a, b):
    """Cosine and norm ratio |a| / |b| over the 3 detectors (flattened)."""
    a, b = a.ravel(), b.ravel()
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    return float(a @ b / (na * nb)), float(na / nb)


def sigma_F(fz):
    """Marginal std of F_PE + M16 prior for t_c, phi_c, ln d over m16_fisher's parameter set of the row.

    Same construction as m16_fisher.marginals: M = I + diag(prior), A = D^-1/2 M D^-1/2; NaN if A is not positive
    definite or cond(A) > m16_fisher.COND_MAX. Returns (sigma (3,), cond_A)."""
    names = [str(x) for x in fz["fisher_params"]]
    require(names == fs.FISHER_PARAMS, f"fisher_params {names}")
    drop = {str(x) for x in fz["reduced_set_dropped"]} if bool(fz["reduced_set"]) else set()
    keep = [i for i, n in enumerate(names) if n not in drop]
    sub = [names[i] for i in keep]
    M = np.asarray(fz["I_PE"], dtype=np.float64)[np.ix_(keep, keep)] + np.diag(
        np.asarray(fz["I_prior"], dtype=np.float64)[keep])
    M = 0.5 * (M + M.T)
    d = np.diag(M).copy()
    out = np.full(len(EXTRINSIC), np.nan)
    if not np.all(d > 0):
        return out, np.inf
    s = 1.0 / np.sqrt(d)
    A = M * np.outer(s, s)
    A = 0.5 * (A + A.T)
    ev = np.linalg.eigvalsh(A)
    cond = float(ev[-1] / ev[0]) if ev[0] > 0 else np.inf
    if ev[0] > 0 and cond <= fs.COND_MAX:
        S = np.linalg.solve(A, np.eye(len(sub))) * np.outer(s, s)
        out = np.array([np.sqrt(S[sub.index(a), sub.index(a)]) for a, _ in EXTRINSIC])
    return out, cond


def sigma_cond(fz, theta0):
    """Amendment 4: conditional std 1/sqrt(I'_aa), I' = J^T I_PE J (no prior), over SIGMA_COND_NAMES.

    I_PE (11x11) of fisher_final over m16_fisher.FISHER_PARAMS; theta0 = (Mc, chi_eff, q, dchi) of the central point.
    Returns (sigma (7,), I' (7, 7)); NaN where I'_aa <= 0 or not finite."""
    names = [str(x) for x in fz["fisher_params"]]
    require(names == fs.FISHER_PARAMS, f"fisher_params {names}")
    I = np.asarray(fz["I_PE"], dtype=np.float64)
    require(I.shape == (len(names), len(names)), f"I_PE shape {I.shape}")
    mc0, _, q0, dchi0 = theta0
    e = {n: np.eye(len(names))[i] for i, n in enumerate(names)}
    cols = [e["ln_chirp_mass"] / mc0,                                                   # Mc
            e["spin1z"] + e["spin2z"],                                                  # chi_eff
            e["q"] + dchi0 / (1.0 + q0) ** 2 * (e["spin1z"] + e["spin2z"]),             # q
            q0 / (1.0 + q0) * e["spin1z"] - 1.0 / (1.0 + q0) * e["spin2z"],             # dchi
            e["t_c"], e["phi_c"], e["ln_distance"]]
    J = np.stack(cols, axis=1)  # (11, 7)
    Ip = J.T @ I @ J
    Ip = 0.5 * (Ip + Ip.T)
    d = np.diag(Ip)
    ok = np.isfinite(d) & (d > 0)
    sig = np.full(len(SIGMA_COND_NAMES), np.nan)
    sig[ok] = 1.0 / np.sqrt(d[ok])
    return sig, Ip


def mc_nuisance_variance(data_root):
    """Var of Mc over the G3T train rows with Mc <= MC_NUISANCE_MAX: y_train[:, 0] of m13_13_g3t/fp16_memmap,
    loaded and checked against the G1 manifest as m16_make_noise.run_select_e3."""
    m13 = g3.load_m13_config(ms.m11.DEFAULT_CONFIG)
    require(m13["dataset_id"] == mn.G3_DATASET_ID, f"Unexpected G3 dataset_id {m13['dataset_id']}")
    root, _, _, _, manifest_path, df = read_g1_contract(argparse.Namespace(data_root=data_root, manifest=None), m13)
    g3t_mm = dataset_processed_dir(root, m13["dataset_id"]) / "m13_13_g3t" / "fp16_memmap"
    r = np.load(g3t_mm / "row_ids_train.npy")
    y = np.load(g3t_mm / "y_train.npy", mmap_mode="r")
    require(r.ndim == 1 and (np.diff(r) > 0).all(), "row_ids_train not strictly increasing")
    require(y.shape == (r.size, 3), f"y_train shape {y.shape} vs {r.size} row ids")
    require(bool((df.loc[r, "split"].astype(str) == "train").all()), "row_ids_train not all train in manifest")
    mc_true = np.asarray(y[:, 0], dtype=np.float64)  # labels [chirp_mass, total_mass, chi_eff], unstandardized
    rel = np.abs(mc_true / df.loc[r, "chirp_mass"].to_numpy(dtype=np.float64) - 1.0)
    require(float(rel.max()) < 1e-6, f"y_train[:, 0] is not the manifest chirp_mass (max rel {rel.max():.2e})")
    keep = mc_true <= MC_NUISANCE_MAX
    require(keep.sum() > 1, "No train rows with Mc <= MC_NUISANCE_MAX")
    return dict(variance=float(np.var(mc_true[keep])), n_kept=int(keep.sum()), n_train=int(r.size),
                mc_max=MC_NUISANCE_MAX, y_train=str(g3t_mm / "y_train.npy"), g1_manifest=str(manifest_path),
                row_ids_train_sha256=ms.sha256_bytes(g3t_mm / "row_ids_train.npy"),
                y_vs_manifest_max_rel=float(rel.max()), rule="np.var(y_train[:, 0][y_train[:, 0] <= mc_max])")


def process_row(r, sig16, fz, pe, psd_key, P_mc):
    p = r.params
    n = mc.N_SAMPLES
    pn16 = [str(x) for x in sig16["point_names"]]
    require(pn16 == ms.POINT_NAMES, f"Row {r.index}: M16 point_names {pn16}")
    kf = [str(x) for x in sig16["net_conditions"]].index("full")
    require(str(sig16["psd_key"]) == psd_key, f"Row {r.index}: psd_key {sig16['psd_key']} vs {psd_key}")
    require(int(fz["row_index"]) == r.index and str(fz["psd_key"]) == psd_key, f"Row {r.index}: fisher row mismatch")
    require(np.allclose(sig16["point_params"][0], [p.mass_1, p.mass_2, p.spin_1z, p.spin_2z], rtol=1e-12, atol=0.0),
            f"Row {r.index}: rebuilt parameters differ from point_params[central] of M16")
    require(bool(sig16["point_available"][0]) and bool(sig16["net_mask"][0, kf]), f"Row {r.index}: no M16 central")

    # Rebuilt central: only checks the rebuild (signal and eps0) against M16.
    _, _, _, central = ms.central_signal(r)
    s = np.asarray(sig16["net_signals"][0, kf], dtype=np.float64)
    chk_central = float(np.max(np.abs(central["L"].astype(np.float32) - s)) / np.max(np.abs(s)))
    require(chk_central <= CENTRAL_RTOL, f"Row {r.index}: rebuilt central vs M16 rel {chk_central:.2e}")
    chk_eps0 = abs(r.eps0 - float(sig16["point_rounding_residual_s"][0]))
    require(chk_eps0 <= EPS0_ATOL_S, f"Row {r.index}: eps0 vs M16 differs by {chk_eps0:.3e} s")

    q0 = p.mass_2 / p.mass_1
    mc0 = ms.chirp_mass(p.mass_1, p.mass_2)
    chi0 = (p.spin_1z + q0 * p.spin_2z) / (1.0 + q0)
    dchi0 = p.spin_1z - p.spin_2z
    sp_names = [str(x) for x in sig16["sigma_post_names"]]
    sigma_q = float(sig16["sigma_post"][sp_names.index("q")])
    sigma_dchi = float(np.std(np.asarray(pe["posterior_spin1z"], dtype=np.float64)
                              - np.asarray(pe["posterior_spin2z"], dtype=np.float64)))
    require(np.isfinite(sigma_dchi) and sigma_dchi > 0, f"Row {r.index}: sigma_post(dchi) {sigma_dchi}")

    nP = len(POINT_NAMES)
    signals = np.zeros((nP, len(ms.DETECTORS), n), dtype=np.float32)
    available = np.zeros(nP, dtype=bool)
    reason = [""] * nP
    delta = np.zeros(nP)
    params = np.full((nP, 4), np.nan)  # mass_1, mass_2, spin_1z, spin_2z of the intrinsic points

    for name, src in M16_COPY.items():
        k, j = POINT_NAMES.index(name), pn16.index(src)
        delta[k] = (float(sig16["point_delta_chirp_mass"][j]) if name.startswith("mc")
                    else float(sig16["point_delta_chi"][j]) if name.startswith("chi") else 0.0)
        params[k] = sig16["point_params"][j]
        if bool(sig16["point_available"][j]):
            require(bool(sig16["net_mask"][j, kf]), f"Row {r.index}: M16 {src} full not stored")
            signals[k] = sig16["net_signals"][j, kf]
            available[k] = True
        else:
            reason[k] = f"m16: {sig16['point_missing_reason'][j]}"

    theta0 = (mc0, chi0, q0, dchi0)
    sig_int = dict(mc=float(sig16["sigma_post"][sp_names.index("chirp_mass")]),
                   chi=float(sig16["sigma_post"][sp_names.index("chi_eff")]), q=sigma_q, dchi=sigma_dchi)
    # Amendment 4: step scale sigma_cond (conditional std of F_PE, no prior) for the 7 parameters.
    s_cond, I_prime = sigma_cond(fz, theta0)
    # mc, chi, q, dchi (amendment 6): linear points s +- delta d, with d from the M16 Fisher derivatives.
    # delta is symmetric and not bounded by the support: the points are not waveforms of the displaced parameters.
    deriv = np.full((len(SIGMA_COND_NAMES), len(ms.DETECTORS), n), np.nan, dtype=np.float32)
    d_int, why_int, rom = rom_derivatives(sig16, s, theta0)
    for ci, coord in enumerate(INTRINSIC_DIRS):  # SIGMA_COND_NAMES starts with the four directions of theta'
        if d_int[coord] is not None:
            deriv[ci] = d_int[coord]
        step = LOCAL_STEP_K * s_cond[ci]
        step_ok = bool(np.isfinite(step) and step > 0)
        for sgn in (1.0, -1.0):
            k = POINT_NAMES.index(f"{coord}{'+' if sgn > 0 else '-'}")
            delta[k] = sgn * step
            if d_int[coord] is None:
                reason[k] = why_int[coord]
                continue
            if not step_ok:
                reason[k] = f"sigma_cond unavailable: I'_aa = {I_prime[ci, ci]:.4g}"
                continue
            try:  # nominal parameters of the displaced theta'; NaN if q leaves (0, 1]
                params[k] = physical_params(theta_at(theta0, coord, delta[k]))
            except ms.OutOfSupport:
                pass
            signals[k] = (s + delta[k] * d_int[coord]).astype(np.float32)
            available[k] = True

    sF, cond_A = sigma_F(fz)
    H = np.asarray(sig16["net_hilbert_imag"][0], dtype=np.float64)
    derivs = {"t_c": -time_derivative(s, mc.FS), "phi_c": -2.0 * H, "ln_distance": -s}
    for param, _ in EXTRINSIC:
        deriv[SIGMA_COND_NAMES.index(param)] = derivs[param]
    # Amendments 2, 4: exact transformations of s with delta_a = 0.1 sigma_cond(a), +-; both points kept only if
    # (s+ - s-)/(2 delta) matches the analytic derivative (cosine and norm ratio over the 3 detectors).
    ext_cos, ext_ratio = np.full(len(EXTRINSIC), np.nan), np.full(len(EXTRINSIC), np.nan)
    for a, (param, tag) in enumerate(EXTRINSIC):
        kp, km = POINT_NAMES.index(f"{tag}+"), POINT_NAMES.index(f"{tag}-")
        ka = SIGMA_COND_NAMES.index(param)
        d = EXT_STEP_K * s_cond[ka]
        delta[kp], delta[km] = d, -d
        if not (np.isfinite(d) and d > 0):
            for k in (kp, km):
                reason[k] = f"sigma_cond unavailable: I'_aa = {I_prime[ka, ka]:.4g}"
            continue
        sp, sm = extrinsic_point(param, s, H, d), extrinsic_point(param, s, H, -d)
        fd, an = ((sp - sm) / (2.0 * d)).ravel(), derivs[param].ravel()
        ext_cos[a] = float(fd @ an / (np.linalg.norm(fd) * np.linalg.norm(an)))
        ext_ratio[a] = float(np.linalg.norm(fd) / np.linalg.norm(an))
        lo, hi = EXT_CHECK["norm_ratio"]
        if not (ext_cos[a] >= EXT_CHECK["cos_min"] and lo <= ext_ratio[a] <= hi):
            for k in (kp, km):
                reason[k] = f"analytic_check_failed: cos {ext_cos[a]:.6f}, norm ratio {ext_ratio[a]:.6f}"
            continue
        signals[kp], signals[km] = sp.astype(np.float32), sm.astype(np.float32)
        available[kp] = available[km] = True

    arrays = dict(
        row_index=r.index, psd_key=np.array(psd_key), point_names=np.array(POINT_NAMES), signals=signals,
        available=available, reason=np.array(reason), deriv=deriv, delta=delta, delta_units=np.array(DELTA_UNITS),
        point_params=params, point_params_names=np.array(["mass_1", "mass_2", "spin_1z", "spin_2z"]),
        detectors=np.array(ms.DETECTORS), theta_prime_names=np.array(THETA_PRIME_NAMES),
        theta_prime_central=np.array([mc0, chi0, q0, dchi0]),
        sigma_post_q=sigma_q, sigma_post_dchi=sigma_dchi,
        sigma_F=sF, sigma_F_names=np.array([a for a, _ in EXTRINSIC]), sigma_F_cond_A=cond_A,
        sigma_cond=s_cond, sigma_cond_names=np.array(SIGMA_COND_NAMES), I_prime=I_prime,
        fisher_reduced_set=bool(fz["reduced_set"]), excluded_lindblom=bool(fz["excluded_lindblom"]),
        P_q=float(fz["q_prior_var"]), P_chi=p_chi(q0), P_chi_names=np.array(["chi_eff", "delta_chi"]),
        P_tc=P_TC, P_phic=P_PHIC, P_lnd=ln_snr_variance(*SNR_PRIOR), P_mc=P_mc,
        check_central_rel=chk_central, check_eps0_abs_s=chk_eps0, eps0_s=r.eps0,
        sigma_post_intrinsic=np.array([sig_int[c] for c in INTRINSIC_DIRS]),
        rom_fd_names=np.array(ROM_FISHER_NAMES), **rom,
        extrinsic_check_cos=ext_cos, extrinsic_check_norm_ratio=ext_ratio)
    return arrays


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--rows-file", type=Path, required=True, help="rows_long.txt of M16")
    parser.add_argument("--m16-signals-dir", type=Path, required=True, help="m16_make_signals output (signals_final_v2)")
    parser.add_argument("--m16-fisher-dir", type=Path, required=True, help="m16_fisher output (fisher_final)")
    parser.add_argument("--pe-dir", type=Path, required=True, help="m13_11_run_pe output (row_<i>.npz)")
    parser.add_argument("--out-dir", type=Path, required=True, help="Must not exist; created")
    parser.add_argument("--data-root", type=Path, help="Default: CBC_PE_DATA_ROOT (src.paths.resolve_data_root)")
    parser.add_argument("--only-row", type=int, help="Process only this row of --rows-file")
    args = parser.parse_args()
    require(not args.out_dir.exists(), f"--out-dir exists: {args.out_dir}")
    row_ids = ms.read_rows_file(args.rows_file)
    selected = row_ids if args.only_row is None else [args.only_row]
    require(set(selected) <= set(row_ids), f"--only-row {args.only_row} not in {args.rows_file}")
    inputs = {i: dict(m16_signals=args.m16_signals_dir / f"row_{i:06d}.npz",
                      m16_fisher=args.m16_fisher_dir / f"row_{i:06d}.npz", pe=args.pe_dir / f"row_{i:06d}.npz")
              for i in selected}
    missing = [str(p) for d in inputs.values() for p in d.values() if not p.exists()]
    require(not missing, f"Missing inputs: {missing}")

    root, spec_g1, df, _, _, _ = ms.setup_g3(args, mode="m17_make_points")
    for i in row_ids:
        require(str(df.loc[i, "split"]) == "val", f"Row {i} is not a val row")
    # The frame holds every row of the rows file, as M16, so that row_contexts reads the long strains of the same
    # first row of each block; only the blocks of the selected rows are kept (whole blocks, order unchanged).
    frame = g3.adjust_processing_windows(df.loc[row_ids], spec_g1)
    frame = frame[frame.block_id.isin(frame.loc[selected, "block_id"].unique())]
    psd_files, raw_psd_files = resolve_cached_psd_files(root, frame)

    P_mc = mc_nuisance_variance(args.data_root)
    print(f"P_mc = {P_mc['variance']:.6e} Msun^2 ({P_mc['n_kept']} of {P_mc['n_train']} train rows with Mc <= "
          f"{MC_NUISANCE_MAX})", flush=True)
    args.out_dir.mkdir(parents=True, exist_ok=False)

    records, failures, p_q = [], [], set()
    t_all = time.perf_counter()
    for index, row, long_strains, psd_cache, injector in ms.row_contexts(frame, psd_files):
        if int(index) not in selected:
            continue
        t0 = time.perf_counter()
        try:
            paths = inputs[int(index)]
            r = ms.build_row(index, row, long_strains, psd_cache, injector)
            arrays = process_row(r, ms.load_npz(paths["m16_signals"]), ms.load_npz(paths["m16_fisher"]),
                                 ms.load_npz(paths["pe"]), str(row["block_id"]), P_mc["variance"])
            in_sha = {k: ms.sha256_bytes(v) for k, v in paths.items()}
            arrays["input_sha256_json"] = np.array(json.dumps(in_sha, sort_keys=True))
            out = args.out_dir / f"row_{int(index):06d}.npz"
            with out.open("xb") as f:
                np.savez_compressed(f, **arrays)
            p_q.add(float(arrays["P_q"]))
            records.append(dict(row_index=int(index), file=out.name, sha256=ms.sha256_bytes(out), input_sha256=in_sha,
                                available=dict(zip(POINT_NAMES, arrays["available"].tolist())),
                                reason={n: x for n, x in zip(POINT_NAMES, arrays["reason"].tolist()) if x},
                                sigma_F=arrays["sigma_F"].tolist(), sigma_cond=arrays["sigma_cond"].tolist(),
                                excluded_lindblom=bool(arrays["excluded_lindblom"]),
                                check_central_rel=float(arrays["check_central_rel"]),
                                rom_align_lag=int(arrays["rom_align_lag"]),
                                rom_align_overlap=float(arrays["rom_align_overlap"]),
                                rom_align_phase=float(arrays["rom_align_phase"]),
                                rom_align_norm_ratio=float(arrays["rom_align_norm_ratio"]),
                                rom_fd_cos=arrays["rom_fd_cos"].tolist(),
                                rom_fd_norm_ratio=arrays["rom_fd_norm_ratio"].tolist(),
                                time_s=time.perf_counter() - t0))
            print(f"row {index}: {time.perf_counter() - t0:.1f} s; points {int(arrays['available'].sum())}/"
                  f"{len(POINT_NAMES)}; sigma_cond {np.array2string(arrays['sigma_cond'], precision=4)}; "
                  f"central rel {arrays['check_central_rel']:.1e}; rom lag {arrays['rom_align_lag']}, "
                  f"overlap {arrays['rom_align_overlap']:.6f}, norm ratio {arrays['rom_align_norm_ratio']:.6f}",
                  flush=True)
        except Exception as exc:
            failures.append(dict(row_index=int(index), error=f"{type(exc).__name__}: {exc}",
                                 traceback=traceback.format_exc()))
            print(f"row {index} FAILED: {type(exc).__name__}: {exc}", flush=True)
    require(len(p_q) <= 1, f"P_q differs between rows: {sorted(p_q)}")

    with (args.out_dir / "manifest.json").open("x") as f:
        json.dump(dict(
            created_utc=datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ"),
            args={k: str(v) for k, v in vars(args).items()}, row_ids=selected,
            rows_file_sha256=ms.sha256_bytes(args.rows_file), raw_psd_files=raw_psd_files,
            library_versions=ms.library_versions(),
            scripts_sha256={str(Path(m.__file__).resolve().relative_to(PROJECT_ROOT)): ms.sha256_bytes(m.__file__)
                            for m in (sys.modules[__name__], ms, mc, fs, mn)},
            point_names=POINT_NAMES, delta_units=DELTA_UNITS, m16_copied_points=M16_COPY,
            theta_prime=THETA_PRIME_NAMES, spins="chi1z = chi_eff + q dchi/(1+q), chi2z = chi_eff - dchi/(1+q)",
            extrinsic=dict(t_c="s(t - delta): rfft * exp(-2 pi i f delta), Nyquist zeroed",
                           phi_c="s cos(2 delta) - H[s] sin(2 delta), H = net_hilbert_imag[central]",
                           ln_distance="s exp(-delta)", step_k_sigma_cond=EXT_STEP_K, check=EXT_CHECK,
                           check_against="t_c: -ds/dt spectral; phi_c: -2 H[s]; ln d: -s",
                           sigma_F="sqrt diag (I_PE + diag(I_prior))^-1, m16_fisher parameter set (stored only; "
                                   "not a step scale since amendment 4)"),
            sigma_cond=dict(names=SIGMA_COND_NAMES, rule="amendment 4: 1/sqrt(I'_aa), I' = J^T I_PE J, I_PE of "
                            "fisher_final (11x11, no prior); J columns at the central: Mc (1/Mc) e_lnMc; chi_eff "
                            "e_s1 + e_s2; q e_q + dchi/(1+q)^2 (e_s1 + e_s2); dchi q/(1+q) e_s1 - 1/(1+q) e_s2; "
                            "t_c, phi_c, ln d their axes; other Fisher parameters fixed"),
            intrinsic_steps=dict(directions=INTRINSIC_DIRS,
                                 rule="amendment 6: mc+-, chi+-, q+-, dchi+-: linear, s +- delta d, s = net_signals"
                                      "[central, full], delta = local_step_k sigma_cond, symmetric, not bounded by the "
                                      "support; point_params nominal (NaN if q leaves (0, 1])",
                                 local_step_k_sigma_cond=LOCAL_STEP_K,
                                 sigma_post="stored only (sigma_post_intrinsic): mc, chi: sigma_post of M16; q: "
                                            "sigma_post[q] of M16; dchi: std of posterior_spin1z - posterior_spin2z",
                                 m16_2sigma="mc2+-, chi2+-: M16 points mc+-2, chi+-2 copied, M16 deltas"),
            rom_derivatives=dict(source="M16 signals file: fisher_dX, fisher_dX_half, fisher_central_X",
                                 fisher_params=ROM_FISHER_NAMES, uses=THETA_PRIME_USES,
                                 align_check=ROM_ALIGN, fd_check=ROM_FD_CHECK,
                                 align_rule="cc = sum_det ifft(fft(A) conj(fft(B))), A, B analytic signals of the S15 "
                                            "central and fisher_central_X; lag of max |cc|, overlap |cc|/(|A||B|), "
                                            "phase = angle(cc[0]); norm_ratio = |Re[B exp(i phase)]| / |s| over the 3 "
                                            "detectors; d -> Re[hilbert(d) exp(i phase)]; fail -> the four "
                                            "coordinates unavailable ('rom_align_failed')",
                                 fd_rule="fisher_dX vs fisher_dX_half per Fisher parameter: cosine, |dX|/|dX_half|; "
                                         "fail -> coordinates that use it unavailable ('rom_fd_failed')",
                                 jacobian="d_mc = d_lnMc/Mc; d_chi = d_s1 + d_s2; d_q = d_q + dchi/(1+q)^2 (d_s1 + "
                                          "d_s2); d_dchi = q/(1+q) d_s1 - 1/(1+q) d_s2, at the central",
                                 deriv="(7, 3, n) float32, order sigma_cond_names, per unit of each parameter; "
                                       "intrinsic NaN if a check fails; extrinsic analytic"),
            priors=dict(P_q=(p_q.pop() if p_q else None), P_tc=P_TC, P_phic=P_PHIC,
                        P_lnd=ln_snr_variance(*SNR_PRIOR), P_lnd_rule=f"Var(ln SNR), SNR ~ U{list(SNR_PRIOR)}",
                        P_chi="per row (central q): [[(1+q^2)/(3(1+q)^2), (1-q)/(3(1+q))], [., 2/3]]", P_mc=P_mc),
            checks=dict(central_rtol=CENTRAL_RTOL, eps0_atol_s=EPS0_ATOL_S),
            rows=records, failures=failures, wall_s=time.perf_counter() - t_all), f, indent=2)
    print(f"Done: {len(records)} rows, {len(failures)} failed; {args.out_dir / 'manifest.json'}", flush=True)
    if failures:
        sys.exit(2)


if __name__ == "__main__":
    main()
