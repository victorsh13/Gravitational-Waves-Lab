#!/usr/bin/env python3
"""M16: Fisher information of the PE data (F_PE) and of the processed network input (F_X) per row. Local CPU.

numpy + scipy only (m16_rom_fd is imported for its numpy-only functions), float64 throughout. Inputs per row: --signals-dir/row_<i>.npz (m16_make_signals),
--noise-dir/noise_<psd_key>.npy (m16_make_noise, val noise, (K, 3, 16384) float16), --pe-dir/row_<i>.npz
(m13_11_run_pe; used only to re-check sigma_post and, if present, f_lower/f_upper and SNR-like keys).
Parameters (fisher_params of the signals file): ln Mc, q = m2/m1, spin1z, spin2z, cos iota, psi, ra, sin dec, t_c, phi_c,
ln d. Labels reported: chirp_mass and chi_eff.

F_PE  From fisher_dPE_fd (fisher_method rom_fd: SEOBNRv4_ROM in the frequency domain, m16_make_signals), complex on
      the PE grid f8 (delta_f = psd_delta_f_8s, len(psd_8s), as m13_11_run_pe.py:429-432), no rfft and no Tukey.
      Inner product (m16_rom_fd.fisher_fd) <a|b> = 4 delta_f sum_{f_lower <= f <= f_upper} Re[a~ b~*] / S(f),
      summed over the three detectors; band f_lower..f_upper (m13_11_run_pe.py:446-447). The optimal SNR of the
      central signal, s~ = -fisher_dPE_fd[ln d] (scheme analytic_minus_s), is computed with the same function.
      G-FD is also computed for F_PE (fisher_dPE_fd_half intrinsic rows; informative only, the gate is on F_X).
F_X   P_k = mean over the K realizations of |rfft(L(n))|^2 (rectangular window, 16384 samples);
      I_ab = sum_det sum_{0<k<N/2} 2 Re[d_a s^_k d_b s^_k*] / P_k, s^ = rfft(T_S ds) (no delta_t: the same
      unnormalized rfft is applied to signal and noise). T_S per condition (m16_common): full = identity; AF* =
      apply_lowpass; TEMP* = temporal_window anchored at t_arrival_idx (only if condition_applicable); COH* = identity
      plus K-1 nuisance phases alpha_k (k >= 1) with derivative -H[L_c] w_k (coh_segment_weights at
      t_arrival_idx), H = imag(scipy.signal.hilbert) per detector, L_c = fisher_central_X (the ROM central whose
      derivatives are fisher_dX; checked: -fisher_dX[ln d] == fisher_central_X, rel < 1e-6).
ROM-S15 equivalence (Lindblom) per row: fisher_central_X is fitted in (tau, alpha) to net_signals[central, full]
      (S15) with the iterative match of m16_rom_fd (P_k of the row's key), the shift and rotation being applied to
      the processed signal itself (m16_rom_fd.shift_rotate_L: no Row/chain here); ||Delta|| = rel L2 after the fit
      x SNR_X of fisher_central_X. ||Delta|| >= 1 (or not finite) marks the row excluded_lindblom: it is written,
      its phi_datos is NaN, and it is left out of the gates (G-FD, G-FISHER, E0b).
Prior diagonal 1/var: cos iota, sin dec, spin1z, spin2z 1/3; ra, phi_c pi^2/3; psi pi^2/12; t_c 0.1^2/3; q: var of
      q = m2/m1 under the G3T mass prior (m1, m2 ~ U[5, 90] sorted, detector frame) restricted to Mc <= 21.34 Msun, from
      1e6 samples of default_rng(SeedSequence([160305])).uniform(5, 90, (1e6, 2)). No prior on ln Mc, ln d, COH phases.
Marginals Sigma = (I + I_prior)^-1 (np.linalg.solve). I_marg,Mc = 1 / (Mc^2 Sigma[lnMc, lnMc]);
      I_marg,chi_eff = 1 / (J Sigma J^T), chi_eff = (chi1z + q chi2z) / (1 + q), J over (q, spin1z, spin2z) =
      ((chi2z - chi1z) / (1 + q)^2, 1 / (1 + q), q / (1 + q)).
      Conditioning: M = I + I_prior is rescaled, A = D^-1/2 M D^-1/2 with D = diag(M); positive definiteness and
      cond(A) decide the reduced set, the system is solved on A and the rescaling undone. cond(M) is stored too.
      Reduced set: if any matrix of a row (F_PE, F_X per condition, G-FD) is not positive definite or has
      cond(A) > 1e12, every matrix of that row is recomputed without ra, sin dec, psi (reduced_set = True), so that the
      ratios of a row always compare the same parameter set. If a matrix still fails, its marginals are NaN.

Output: --out-dir (must not exist) with row_<i>.npz per row and summary.json (gates only, plus provenance).
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import sys

os.environ.setdefault("OMP_NUM_THREADS", "1")

import numpy as np
from scipy.signal import hilbert

sys.path.insert(0, str(Path(__file__).resolve().parent))
# Registered under its module name when run as a script, so that the lazy imports of m16_rom_fd reach this module.
sys.modules.setdefault("m16_fisher", sys.modules[__name__])
import m16_common as mc  # noqa: E402
import m16_rom_fd as rfd  # noqa: E402

FISHER_PARAMS = ["ln_chirp_mass", "q", "spin1z", "spin2z", "cos_iota", "psi", "ra", "sin_dec", "t_c", "phi_c",
                 "ln_distance"]
INTRINSIC = FISHER_PARAMS[:4]
REDUCED_DROP = ("ra", "sin_dec", "psi")
LABELS = ["chirp_mass", "chi_eff"]
COND_MAX = 1e12  # on the rescaled matrix A
NOISE_K_EXPECTED = 256
PRIOR_VAR = {"cos_iota": 1.0 / 3.0, "sin_dec": 1.0 / 3.0, "spin1z": 1.0 / 3.0, "spin2z": 1.0 / 3.0,
             "ra": np.pi ** 2 / 3.0, "phi_c": np.pi ** 2 / 3.0, "psi": np.pi ** 2 / 12.0, "t_c": 0.1 ** 2 / 3.0}
Q_PRIOR = dict(mass_range=(5.0, 90.0), mc_max=21.34, n=10 ** 6, seed=160305)
GATE_GFD = dict(max_rel_diff=0.02, min_frac=0.90)
GATE_GFISHER = dict(median_range=(0.75, 1.33), row_range=(0.5, 2.0), min_frac=0.80)
CHECK_RTOL_L = 1e-6     # fisher_central_X vs -fisher_dX[ln d]
LINDBLOM_MAX = rfd.FD_CHECK_DELTA_MAX  # ||Delta|| in noise units, ROM vs S15 central
CHECK_RTOL_H = 1e-5     # imag(hilbert(net_signals central full)) vs net_hilbert_imag (float32)


def require(cond, msg):
    if not cond:
        raise RuntimeError(msg)


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_npz(path):
    with np.load(path, allow_pickle=False) as a:
        return {k: a[k] for k in a.files}


def rel_max(a, b):
    return float(np.max(np.abs(a - b)) / max(np.max(np.abs(b)), 1e-300))


# ---------------------------------------------------------------- prior


def q_prior_variance():
    lo, hi = Q_PRIOR["mass_range"]
    rng = np.random.default_rng(np.random.SeedSequence([Q_PRIOR["seed"]]))
    m = rng.uniform(lo, hi, (Q_PRIOR["n"], 2))
    m1, m2 = m.max(axis=1), m.min(axis=1)
    mchirp = (m1 * m2) ** 0.6 / (m1 + m2) ** 0.2
    keep = mchirp <= Q_PRIOR["mc_max"]
    return float(np.var(m2[keep] / m1[keep])), int(keep.sum())


def prior_diag(names, q_var):
    """1/var per parameter; 0 for ln Mc, ln d and the COH phases."""
    var = dict(PRIOR_VAR, q=q_var)
    return np.array([1.0 / var[n] if n in var else 0.0 for n in names])


# ---------------------------------------------------------------- Fisher matrices


def fisher_pe(D, psd8, f8, df, dt, band):
    """4 df sum_band Re[a~ b~*] / S over detectors; a~ = rfft(a) * dt (pycbc to_frequencyseries)."""
    sel = (f8 >= band[0]) & (f8 <= band[1])
    A = np.fft.rfft(D, axis=-1)[..., sel] * dt / np.sqrt(psd8[:, sel])
    A = A.reshape(A.shape[0], -1)
    return 4.0 * df * np.real(A @ A.conj().T)


def fisher_x(D, P):
    """sum_det sum_{0<k<N/2} 2 Re[a^ b^*] / P_k, a^ = rfft(a); P (3, N/2 + 1)."""
    n = D.shape[-1]
    A = np.fft.rfft(D, axis=-1)[..., 1:n // 2] / np.sqrt(P[:, 1:n // 2])
    A = A.reshape(A.shape[0], -1)
    return 2.0 * np.real(A @ A.conj().T)


def noise_power(path, cache):
    if path not in cache:
        noise = np.load(path, mmap_mode="r")
        require(noise.ndim == 3 and noise.shape[1:] == (3, mc.N_SAMPLES), f"{path}: shape {noise.shape}")
        acc = np.zeros((3, mc.N_SAMPLES // 2 + 1))
        for k in range(noise.shape[0]):
            acc += np.abs(np.fft.rfft(np.asarray(noise[k], dtype=np.float64), axis=-1)) ** 2
        P = acc / noise.shape[0]
        if noise.shape[0] < NOISE_K_EXPECTED:
            print(f"WARNING: {path.name} has K = {noise.shape[0]} < {NOISE_K_EXPECTED} realizations", flush=True)
        require(np.all(np.isfinite(P[:, 1:-1])) and np.all(P[:, 1:-1] > 0), f"{path}: non-positive P_k")
        cache[path] = (P, int(noise.shape[0]))
    return cache[path]


# ---------------------------------------------------------------- marginals


def chi_eff_jacobian(q, s1, s2):
    """d chi_eff / d (q, spin1z, spin2z), chi_eff = (s1 + q s2) / (1 + q), q = m2/m1."""
    return np.array([(s2 - s1) / (1.0 + q) ** 2, 1.0 / (1.0 + q), q / (1.0 + q)])


def marginals(I, names, prior, theta0):
    """(I_marg [Mc, chi_eff], [eigmin(A), eigmax(A), cond(A), cond(M)], ok) of M = I + diag(prior) over `names`.

    A = D^-1/2 M D^-1/2, D = diag(M): conditioning and solve on A, Sigma = D^-1/2 A^-1 D^-1/2.
    """
    M = I + np.diag(prior)
    M = 0.5 * (M + M.T)
    evM = np.linalg.eigvalsh(M)
    cond_M = float(evM[-1] / evM[0]) if evM[0] > 0 else np.inf
    d = np.diag(M).copy()
    out = np.full(2, np.nan)
    if not np.all(d > 0):
        return out, [np.nan, np.nan, np.inf, cond_M], False
    s = 1.0 / np.sqrt(d)
    A = M * np.outer(s, s)
    A = 0.5 * (A + A.T)
    ev = np.linalg.eigvalsh(A)
    cond = float(ev[-1] / ev[0]) if ev[0] > 0 else np.inf
    ok = bool(ev[0] > 0 and cond <= COND_MAX)
    if ok:
        S = np.linalg.solve(A, np.eye(len(names))) * np.outer(s, s)
        i = names.index("ln_chirp_mass")
        out[0] = 1.0 / (np.exp(theta0[0]) ** 2 * S[i, i])
        idx = [names.index(n) for n in ("q", "spin1z", "spin2z")]
        J = chi_eff_jacobian(*theta0[1:4])
        out[1] = 1.0 / float(J @ S[np.ix_(idx, idx)] @ J)
    return out, [float(ev[0]), float(ev[-1]), cond, cond_M], ok


# ---------------------------------------------------------------- one row


def condition_derivatives(cond, D, row, Lc, Hc):
    """(derivatives (P', 3, n), extra parameter names) of T_S applied to D (P, 3, n)."""
    anchor = np.asarray(row["t_arrival_idx"])
    n = D.shape[-1]
    if cond == "full":
        return D, []
    if cond in mc.AF_BANDS:
        return mc.apply_lowpass(D, mc.lowpass_weights(n, mc.FS, *mc.AF_BANDS[cond])), []
    if cond in mc.TEMP_KEEP_S:
        return D * mc.temporal_window(n, mc.FS, anchor, mc.TEMP_KEEP_S[cond]), []
    if cond in mc.COH_SEG_S:
        w = mc.coh_segment_weights(n, mc.FS, anchor, mc.COH_SEG_S[cond])
        # d/d alpha_k of Re[(L + i H L) e^{i phi}] at alpha = 0, phi = sum_k alpha_k w_k: -H[L] w_k.
        extra = np.stack([-Hc * w[k] for k in range(1, len(w))]) if len(w) > 1 else np.zeros((0,) + D.shape[1:])
        return np.concatenate([D, extra]), [f"coh_alpha_{k}" for k in range(1, len(w))]
    raise ValueError(cond)


def process_row(path, args, q_var, noise_cache):
    row = load_npz(path)
    idx = int(row["row_index"])
    names = [str(x) for x in row["fisher_params"]]
    require(names == FISHER_PARAMS, f"{path.name}: fisher_params {names}")
    theta0 = np.asarray(row["theta0_intrinsic"], dtype=np.float64)
    dX = np.asarray(row["fisher_dX"], dtype=np.float64)
    dXh = np.asarray(row["fisher_dX_half"], dtype=np.float64)
    require("fisher_method" in row and str(row["fisher_method"]) == "rom_fd", f"{path.name}: fisher_method is not rom_fd")
    dPE = np.asarray(row["fisher_dPE_fd"], dtype=np.complex128)
    dPEh = np.asarray(row["fisher_dPE_fd_half"], dtype=np.complex128)
    psd8, f8 = np.asarray(row["psd8"], dtype=np.float64), np.asarray(row["f8"], dtype=np.float64)
    df, dt = float(row["psd_delta_f_8s"]), float(row["delta_t"])
    band = (float(row["f_lower"]), float(row["f_upper"]))
    kd = FISHER_PARAMS.index("ln_distance")
    require(str(row["fisher_scheme"][kd]) == "analytic_minus_s", f"{path.name}: ln d is not -s")

    # PE grid as m13_11_run_pe.py:429-432: fisher_dPE_fd lives on f8 = k delta_f, k < len(psd8).
    require(dPE.shape[-1] == psd8.shape[1] and dPEh.shape == dPE.shape, f"{path.name}: fisher_dPE_fd grid vs psd8")
    require(np.allclose(f8, np.arange(psd8.shape[1]) * df, rtol=0, atol=1e-9), f"{path.name}: f8 vs delta_f")
    require(np.allclose(row["fisher_pe_fd_f_hz"], f8, rtol=0, atol=1e-12)
            and np.allclose(row["fisher_pe_fd_band_hz"], band, rtol=0, atol=0), f"{path.name}: rom_fd PE grid/band")
    sel = (f8 >= band[0]) & (f8 <= band[1])
    require(np.all(np.isfinite(psd8[:, sel])) and np.all(psd8[:, sel] > 0), f"{path.name}: PSD <= 0 in band")

    pe = load_npz(args.pe_dir / path.name)
    sp_names = [str(x) for x in row["sigma_post_names"]]
    sigma_post = np.asarray(row["sigma_post"], dtype=np.float64)
    sp_pe = dict(chirp_mass=np.std(pe["posterior_chirp_mass"]), chi_eff=np.std(pe["posterior_chi_eff"]))
    for k, v in sp_pe.items():
        require(np.isclose(sigma_post[sp_names.index(k)], v, rtol=1e-10), f"{path.name}: sigma_post {k} vs PE")
    for k, j in (("f_lower", 0), ("f_upper", 1)):
        if k in pe:
            require(float(pe[k]) == band[j], f"{path.name}: {k} {band[j]} differs from the PE {float(pe[k])}")
    pe_snr = {k: float(pe[k]) for k in pe if "snr" in k.lower() and np.asarray(pe[k]).size == 1
              and np.issubdtype(np.asarray(pe[k]).dtype, np.number)}

    # Central L(s) of the Fisher derivatives: the ROM central fisher_central_X, and its Hilbert transform (COH).
    Lc = np.asarray(row["fisher_central_X"], dtype=np.float64)
    Hc = np.imag(hilbert(Lc, axis=-1))
    chk_L = rel_max(Lc, -dX[kd])
    require(chk_L < CHECK_RTOL_L, f"{path.name}: fisher_central_X vs -fisher_dX[ln d] rel {chk_L:.2e}")
    # S15 central net_signals[central, full] and its stored Hilbert transform (consistency of the stored arrays).
    pnames = [str(x) for x in row["point_names"]]
    ci, cf = pnames.index("central"), [str(x) for x in row["net_conditions"]].index("full")
    L15 = np.asarray(row["net_signals"][ci, cf], dtype=np.float64)
    chk_H = rel_max(np.imag(hilbert(L15, axis=-1)), np.asarray(row["net_hilbert_imag"][ci], dtype=np.float64))
    require(chk_H < CHECK_RTOL_H, f"{path.name}: hilbert of S15 central L vs net_hilbert_imag rel {chk_H:.2e}")

    psd_key = str(row["psd_key"])
    P, K_noise = noise_power(args.noise_dir / f"noise_{psd_key}.npy", noise_cache)

    # ROM-S15 equivalence (Lindblom): fisher_central_X fitted in (tau, alpha) to the S15 central.
    L_fit, fit = rfd.fit_time_phase_L(L15, Lc, P, dt)
    delta_noise, delta_rel, snr_x_rom = rfd.lindblom_delta(L_fit, L15, Lc, P)
    norm_ratio = float(np.linalg.norm(Lc) / np.linalg.norm(L15))
    excluded_lindblom = not (np.isfinite(delta_noise) and delta_noise < LINDBLOM_MAX)

    # Raw Fisher matrices (independent of the parameter set: subsets are taken later).
    I_pe = rfd.fisher_fd(dPE, psd8, f8, df, band)
    snr_pe = float(np.sqrt(rfd.fisher_fd(-dPE[kd:kd + 1], psd8, f8, df, band)[0, 0]))
    dPE_fd = dPE.copy()
    dPE_fd[:len(INTRINSIC)] = dPEh[:len(INTRINSIC)]
    require(np.all(np.isfinite(dPE_fd)), f"{path.name}: non-finite fisher_dPE_fd_half intrinsic rows")
    I_pe_fd = rfd.fisher_fd(dPE_fd, psd8, f8, df, band)
    applicable = dict(zip([str(x) for x in row["net_conditions"]], np.asarray(row["condition_applicable"]).tolist()))
    I_x, x_names = {}, {}
    for cond in mc.CONDITIONS:
        if cond in applicable and not applicable[cond]:
            continue
        D, extra = condition_derivatives(cond, dX, row, Lc, Hc)
        I_x[cond], x_names[cond] = fisher_x(D, P), FISHER_PARAMS + extra
    dX_fd = dX.copy()
    dX_fd[:len(INTRINSIC)] = dXh[:len(INTRINSIC)]
    require(np.all(np.isfinite(dX_fd)), f"{path.name}: non-finite fisher_dX_half intrinsic rows")
    I_fd = fisher_x(dX_fd, P)
    snr_x = float(np.sqrt(I_x["full"][kd, kd]))

    def evaluate(drop):
        res = {}

        def one(key, I, nm):
            keep = [i for i, n in enumerate(nm) if n not in drop]
            sub = [nm[i] for i in keep]
            res[key] = marginals(I[np.ix_(keep, keep)], sub, prior_diag(sub, q_var), theta0)

        one("PE", I_pe, FISHER_PARAMS)
        for cond, I in I_x.items():
            one(f"X_{cond}", I, x_names[cond])
        one("X_full_half", I_fd, FISHER_PARAMS)
        one("PE_half", I_pe_fd, FISHER_PARAMS)
        return res

    res = evaluate(())
    # PE_half is informative only: it does not take part in the reduced-set decision.
    reduced = not all(r[2] for k, r in res.items() if k != "PE_half")
    if reduced:
        res = evaluate(REDUCED_DROP)

    keys = ["PE"] + [f"X_{c}" for c in mc.CONDITIONS] + ["X_full_half", "PE_half"]
    nan2 = np.full(2, np.nan)
    marg = {k: (res[k][0] if k in res else nan2) for k in keys}
    diag = np.array([res[k][1] + [float(res[k][2])] if k in res else [np.nan] * 5
                     for k in keys])
    im_pe, im_full = marg["PE"], marg["X_full"]
    sp = np.array([sigma_post[sp_names.index(lab)] for lab in LABELS])
    sigma_fisher_pe = 1.0 / np.sqrt(im_pe)
    im_x = np.stack([marg[f"X_{c}"] for c in mc.CONDITIONS])
    out = dict(
        row_index=idx, psd_key=np.array(psd_key), labels=np.array(LABELS), fisher_params=np.array(FISHER_PARAMS),
        I_PE=I_pe, I_prior=prior_diag(FISHER_PARAMS, q_var), I_marg_PE=im_pe, sigma_fisher_PE=sigma_fisher_pe,
        conditions=np.array(mc.CONDITIONS), I_marg_X=im_x, sigma_fisher_X=1.0 / np.sqrt(im_x),
        sigma_post=sp, ratio_sigma_fisher_PE_over_post=sigma_fisher_pe / sp,
        E0b=im_full / im_pe,
        phi_datos=np.full_like(im_x, np.nan) if excluded_lindblom else 1.0 - im_x / im_full[None, :],
        gfd_I_marg_half=marg["X_full_half"], gfd_rel_diff=np.abs(marg["X_full_half"] / im_full - 1.0),
        gfd_I_marg_half_PE=marg["PE_half"], gfd_rel_diff_PE=np.abs(marg["PE_half"] / im_pe - 1.0),
        excluded_lindblom=excluded_lindblom, lindblom_delta_noise_units=delta_noise,
        lindblom_fit_rel_l2=delta_rel, lindblom_snr_X_rom=snr_x_rom, lindblom_norm_ratio_rom_over_s15=norm_ratio,
        lindblom_fit_tau_s=fit["tau"], lindblom_fit_alpha_rad=fit["alpha"], lindblom_fit_n_iter=fit["n_iter"],
        lindblom_fit_converged=fit["converged"], lindblom_max=LINDBLOM_MAX,
        matrix_keys=np.array(keys), conditioning=diag,
        conditioning_columns=np.array(["eig_min_A", "eig_max_A", "cond_A", "cond_M", "ok"]), reduced_set=reduced,
        reduced_set_dropped=np.array(REDUCED_DROP if reduced else (), dtype="<U16"),
        snr_opt_PE=snr_pe, snr_opt_X_full=snr_x, noise_realizations=K_noise,
        check_central_X_vs_minus_dX_rel=chk_L, check_hilbert_vs_net_hilbert_imag_rel=chk_H,
        fisher_method=np.array(str(row["fisher_method"])), fisher_c=float(row["fisher_c"]),
        fisher_c_half=float(row["fisher_c_half"]),
        pe_snr_keys_json=json.dumps(pe_snr, sort_keys=True), band_hz=np.array(band), q_prior_var=q_var)
    return idx, out


# ---------------------------------------------------------------- summary


def frac(mask_valid, cond):
    return float(np.mean(np.where(mask_valid, cond, False))) if mask_valid.size else float("nan")


def gates(rows):
    s = {"n_rows": len(rows)}
    if not rows:  # e.g. every row excluded_lindblom
        return s
    gfd = np.stack([r["gfd_rel_diff"] for r in rows])
    ratio = np.stack([r["ratio_sigma_fisher_PE_over_post"] for r in rows])
    e0b = np.stack([r["E0b"] for r in rows])
    gfd_pe = np.stack([r["gfd_rel_diff_PE"] for r in rows])
    s["G-FD"], s["G-FISHER"], s["E0b"], s["G-FD_PE"] = {}, {}, {}, {}
    lo, hi = GATE_GFISHER["median_range"]
    rlo, rhi = GATE_GFISHER["row_range"]
    for j, lab in enumerate(LABELS):
        # NaN (failed matrix) counts as not passing; medians over finite values, n_valid recorded.
        v = gfd[:, j]
        f = frac(np.isfinite(v), v < GATE_GFD["max_rel_diff"])
        s["G-FD"][lab] = dict(frac_below=f, n_valid=int(np.isfinite(v).sum()), passed=bool(f >= GATE_GFD["min_frac"]))
        v = gfd_pe[:, j]
        s["G-FD_PE"][lab] = dict(frac_below=frac(np.isfinite(v), v < GATE_GFD["max_rel_diff"]),
                                 n_valid=int(np.isfinite(v).sum()))
        v = ratio[:, j]
        med = float(np.nanmedian(v)) if np.isfinite(v).any() else float("nan")
        f = frac(np.isfinite(v), (v >= rlo) & (v <= rhi))
        s["G-FISHER"][lab] = dict(median=med, frac_in_row_range=f, n_valid=int(np.isfinite(v).sum()),
                                  passed=bool(lo <= med <= hi and f >= GATE_GFISHER["min_frac"]))
        v = e0b[:, j]
        s["E0b"][lab] = dict(median=float(np.nanmedian(v)) if np.isfinite(v).any() else float("nan"),
                             n_valid=int(np.isfinite(v).sum()))
    s["G-FD"]["criterion"] = (f"|I_marg(dX_half)/I_marg(dX) - 1| < {GATE_GFD['max_rel_diff']} "
                              f"in >= {GATE_GFD['min_frac']:.0%} of rows, per label")
    s["G-FISHER"]["criterion"] = (f"median sigma_Fisher(F_PE)/sigma_post in [{lo}, {hi}] and >= "
                                  f"{GATE_GFISHER['min_frac']:.0%} of rows in [{rlo}, {rhi}], per label")
    s["E0b"]["criterion"] = "informative: median of I_marg(F_X, full) / I_marg(F_PE)"
    s["G-FD_PE"]["criterion"] = (f"informative (not a gate): fraction of rows with |I_marg(dPE_fd_half)/I_marg(dPE_fd) "
                                 f"- 1| < {GATE_GFD['max_rel_diff']}, per label")
    return s


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--signals-dir", type=Path, required=True)
    parser.add_argument("--noise-dir", type=Path, required=True, help="m16_make_noise output (val noise)")
    parser.add_argument("--pe-dir", type=Path, required=True, help="m13_11_run_pe output (row_<i>.npz)")
    parser.add_argument("--out-dir", type=Path, required=True, help="Must not exist; created")
    args = parser.parse_args()
    require(not args.out_dir.exists(), f"--out-dir exists: {args.out_dir}")
    paths = sorted(args.signals_dir.glob("row_*.npz"))
    require(paths, f"No row_*.npz in {args.signals_dir}")

    q_var, q_n = q_prior_variance()
    print(f"q prior variance {q_var:.6e} ({q_n} of {Q_PRIOR['n']} samples with Mc <= "
          f"{Q_PRIOR['mc_max']})", flush=True)
    args.out_dir.mkdir(parents=True, exist_ok=False)
    noise_cache, rows, files = {}, [], []
    for path in paths:
        idx, out = process_row(path, args, q_var, noise_cache)
        dest = args.out_dir / f"row_{idx:06d}.npz"
        with dest.open("xb") as f:
            np.savez(f, **out)
        rows.append(out)
        files.append(dict(row_index=idx, file=dest.name, signals_sha256=sha256_file(path),
                          pe_sha256=sha256_file(args.pe_dir / path.name), psd_key=str(out["psd_key"])))
        print(f"row {idx}: ||Delta|| ROM-S15 {out['lindblom_delta_noise_units']:.4f}"
              f"{' EXCLUDED (Lindblom)' if out['excluded_lindblom'] else ''}; reduced_set {out['reduced_set']}; "
              f"SNR_PE {out['snr_opt_PE']:.2f}, SNR_X "
              f"{out['snr_opt_X_full']:.2f}; sigma_F/sigma_post {np.round(out['ratio_sigma_fisher_PE_over_post'], 3)}"
              f"; E0b {np.round(out['E0b'], 3)}; G-FD {np.round(out['gfd_rel_diff'], 4)}", flush=True)

    excl = [int(r["row_index"]) for r in rows if r["excluded_lindblom"]]
    summary = dict(
        created_utc=datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ"),
        args={k: str(v) for k, v in vars(args).items()}, labels=LABELS,
        gates=gates([r for r in rows if not r["excluded_lindblom"]]),
        n_excluded_lindblom=len(excl), excluded_lindblom_rows=excl, lindblom_max=LINDBLOM_MAX,
        q_prior=dict(variance=q_var, n_kept=q_n, **{k: (list(v) if isinstance(v, tuple) else v)
                                                       for k, v in Q_PRIOR.items()},
                       rule="default_rng(SeedSequence([seed])).uniform(lo, hi, (n, 2)); m1 = max, m2 = min; "
                            "keep Mc <= mc_max; np.var(m2 / m1)"),
        prior_var=PRIOR_VAR, cond_max=COND_MAX, reduced_drop=list(REDUCED_DROP),
        noise_manifest_sha256=(sha256_file(args.noise_dir / "manifest.json")
                               if (args.noise_dir / "manifest.json").exists() else None),
        script_sha256=sha256_file(__file__), files=files)
    with (args.out_dir / "summary.json").open("x") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps(summary["gates"], indent=2), flush=True)


if __name__ == "__main__":
    main()
