#!/usr/bin/env python3
"""M16: finite-difference diagnostic of the intrinsic Fisher derivatives of one row (G-FD failure). Local CPU.

Rebuilds the row exactly as m16_make_signals.main (g6.setup, capture_row, Row) and, for each intrinsic parameter
p in (ln_chirp_mass, q, spin1z, spin2z), multiplier c in MULTIPLIERS (h = c sigma_post(p); ln Mc: c sigma_Mc / Mc)
and mode:
  own        each point is aligned with its own reference A (m11._opt_click_free_aligned), as m16_make_signals;
  central    each point is the S waveform (m11._opt_click_free) with coa_phase += the central coa_phase_shift_rad and
             advanced by the central time_shift_s (m11._advance, epoch unchanged), no fit. The net displacement is
             the one _align_to_A gives the central point: a feature at T moves to T - time_shift_s;
  match      as own, then the common time shift tau and detector-phase rotation alpha (same in the 3 detectors)
             that maximise Re<L(s_c), L(s_p; tau, alpha)> (F_X inner product, P_k of the row's noise key) are
             found on L and applied to h+, hx of the point (zero-padded FFT delay by tau with m11._advance;
             rotation (h+ - i hx) e^{-i beta}, the operation of the phi_c derivative, beta = rot_sign * alpha with
             rot_sign calibrated once on the central signal so that every detector signal turns by alpha), which
             are then reprojected and processed;
  rom_match  as match with SEOBNRv4_ROM, built as m13_11_build_rom_rows.rom_row builds the ROM signal
             (scripts/m13/m13_11_build_rom_rows.py:281-288: align_rom(opt_args) at :130-195, rom_make at :99-101
             with f_lower 15 Hz, then DETECTOR_PROJECTOR.project with the row parameters and t_c, g3t.edge_taper;
             the clean processing is m11.process_clean, as :321), here through Row.chain. Central point and
             perturbed points alike; a point the ROM cannot generate or align is treated as out of support. The 7
             extrinsic derivatives are recomputed on the ROM central with m16_make_signals.fisher (same schemes;
             its intrinsic part is skipped). P_k is the same (same noise key).
  rom_fd     (own multipliers FD_MULTIPLIERS) SEOBNRv4_ROM in the frequency domain, no alignment and no fit:
             get_fd_waveform with the kwargs of rom_make (scripts/m13/m13_11_build_rom_rows.py:99-101: opt_args,
             approximant ROM, f_lower 15 Hz) and the coa_phase of the aligned ROM central; centred differences of
             (h+~, hx~) (same support rules). F_X: long grid delta_f = 1/T_long, T_long = 2^ceil(log2(tau(15 Hz) +
             8 s)) (Newtonian tau), f_final 2048 Hz; h(t) = irfft(h~ exp(2 pi i f t_x)) / dt (t_x = FD_TIME_PAD_S keeps
             the ringdown inside the buffer), then the time shift and the sample grid of align_rom on the ROM central
             (computed once, applied unchanged to every derivative) and Row.chain (project, edge_taper, inject crop,
             process_clean: the clean chain of rom_row). The central L(s), fitted in (tau, alpha) to the rom_match one (check only), must have ||Delta|| = rel L2 x SNR_X < 1
             and |norm ratio - 1| < 1e-4. Extrinsics: on the rom_fd central, schemes of ms.fisher (phi_c sign calibrated). F_PE: on the PE grid (psd_delta_f_8s, band f_lower-f_upper of the
             signals file, no Tukey), h_d~ = (F+ h+~ + Fx hx~) exp(-2 pi i f dt_d) (pycbc Detector at t_c);
             extrinsics: t_c -2 pi i f h_d~, phi_c by rotation of (h+~, hx~) with the calibrated sign, ln d -h_d~,
             psi, ra, sin dec by centred differences (1e-4) of antenna patterns and delay, cos iota by centred
             differences of the (2,2) factors ((1 + c^2)/2, c) on the face-on ROM.
Every mode then goes through Row.match_rounding (inject rounding; for rom_match relative to the ROM central) and
Row.chain. The derivative scheme (centred, or one-sided second order at the support edge) is m16_make_signals.
intrinsic_derivative, used through a temporary replacement of its intrinsic_eval; f0 is the central point of
the same mode.

Match search: c_k = sum_det A_k conj(B_k) / P_k (0 < k < N/2, A = rfft L(s_c), B = rfft L(s_p)),
z(tau) = sum_k c_k exp(2 pi i f_k tau): on the sample grid by an inverse FFT, refined by parabolic interpolation
of |z|, alpha = arg z(tau*). The normalized overlap at (tau*, alpha*) after reprocessing is compared with (0, 0);
a worse value is flagged (match_worse) and reported, the point is kept.

Per (mode, c): F_X (full) with the 4 intrinsic derivatives of that mode and c and the 7 extrinsic rows (fisher_dX
of --signals-file; ROM ones for rom_match); I_marg for chirp_mass and chi_eff with the prior, rescaling and
reduced-set rule of m16_fisher; norm of each intrinsic derivative and of its component orthogonal to the span
of the 7 extrinsic derivatives (F_X inner product). Own-mode alignment shifts of every evaluated point are
stored, with the jump between neighbouring points (phase wrapped modulo pi).
Plateau: 3 consecutive c with I_marg of chirp_mass and chi_eff within +-5 % of their median over those 3.
Checks: own mode reproduces fisher_dX (c = 1/4) and fisher_dX_half (c = 1/8) of --signals-file; the central mode at
theta0 reproduces the central L(s).
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import sys
import time

os.environ.setdefault("OMP_NUM_THREADS", "1")

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import m16_make_signals as ms  # noqa: E402  (also puts the project root on sys.path)
import m16_fisher as fs  # noqa: E402
import m16_rom_fd as rfd  # noqa: E402
from m16_rom_fd import (FD_CHECK_DELTA_MAX, FD_PE_SNR_RTOL, MATCH_MAX_ITER, FDPlacer,  # noqa: E402
                        MatchNotConverged, PEResponse, RomFD, calibrate_rotation, delay, fd_extrinsic_X, fisher_fd,
                        norm_overlap, patched, pe_extrinsic, rel_l2)

g1, g3, g6, m11, rom, require = ms.g1, ms.g3, ms.g6, ms.m11, ms.rom, ms.require
MULTIPLIERS = [1 / 16, 1 / 8, 1 / 4, 1 / 2, 1, 2]
MODES = ["own", "central", "match", "rom_match"]
MATCH_MODES = ("match", "rom_match")
N_INTR = len(ms.INTRINSIC)
MAX_PTS = 3  # points per derivative besides theta0: (+h, -h) or (+-h, +-2h)
PLATEAU_LEN, PLATEAU_TOL = 3, 0.05
ALL_MODES = MODES + ["rom_fd"]
# Extended towards small steps (row 414223: 1e-3/3e-3 agree, 1e-2 deviates +5.8 % in Mc); rule unchanged.
FD_MULTIPLIERS = [1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2, 1e-1]
FD_DIAG_F_HZ, FD_DIAG_HEAD_S, FD_DIAG_PRE_ARRIVAL_S = 30.0, 0.5, 0.25
FD_CHECK_NORM_TOL = 1e-4     # |norm ratio - 1| of the two central L(s)


def build_row(args, idx):
    """Row of m16_make_signals, rebuilt as its main does for one row."""
    gargs = argparse.Namespace(config=m11.DEFAULT_CONFIG, manifest=None, allow_version_mismatch=False,
                               data_root=args.data_root, mode="m16_fd_diagnostic")
    root, spec_g1, df, _, _, _ = g6.setup(gargs)
    require(abs(g1.CONFIG.delta_t - 1.0 / ms.mc.FS) < 1e-12 and g1.CONFIG.length == ms.mc.N_SAMPLES,
            "Sampling differs from the G3 one")
    require(m11.CLICK_F_LOWER == ms.g3t.S15_F_LOWER and m11.CLICK_TAPER_END_HZ == ms.g3t.S15_TAPER_END_HZ,
            "S15 band not set")
    frame = g3.adjust_processing_windows(df.loc[[idx]], spec_g1)
    psd_files, _ = ms.resolve_cached_psd_files(root, frame)
    row = frame.loc[idx]
    long_strains = ms.read_psd_intervals(row, psd_files)
    injector = g1.SignalInjector(config=g1.CONFIG, rng=np.random.default_rng(0))
    with g6.RowCapture(keep_noise=False):
        _, meta, cap, opt_args = m11.capture_row(row, long_strains=long_strains, psd_cache={})
    return ms.Row(idx, row, cap, meta, opt_args, injector)


# ---------------------------------------------------------------- evaluator


class Evaluator:
    """intrinsic_eval replacement: (L, seg8) at theta in the current mode; records alignments and matches."""

    def __init__(self, r, t_shift_c, phi_c, P):
        self.r, self.t_shift_c, self.phi_c, self.P = r, t_shift_c, phi_c, P
        self.coa0 = float(r.opt_args.get("coa_phase", 0.0))  # as _align_to_A
        self.mode, self.record, self.match_record = "own", [], []
        self.ref_L, self.rot_sign = None, None

    def generate(self, kw):
        if self.mode in ("own", "match"):
            hp, hc, align = m11._opt_click_free_aligned(kw)
            require(not ms.g3t.align_abort(align["residual_rad"]), f"alignment residual {align['residual_rad']:.3g}")
            return hp, hc, align
        if self.mode == "central":
            hp, hc, _ = m11._opt_click_free({**kw, "coa_phase": self.coa0 + self.phi_c})
            lag = self.t_shift_c / self.r.dt  # y[m] = x[m + lag]: a feature at T moves to T - t_shift_c
            return m11._advance(hp, lag, hp.start_time), m11._advance(hc, lag, hc.start_time), None
        try:  # rom_match: a point the ROM cannot generate or align is out of support
            hp, hc, align = rom.align_rom(kw)
        except Exception as exc:
            raise ms.OutOfSupport(f"ROM: {type(exc).__name__}: {exc}") from exc
        return hp, hc, align

    def match(self, r, hp, hc, out):
        """Iterative match: (tau, alpha) accumulated and always applied to the original h+, hx; each iteration
        reprocesses, measures the residual (dtau, dalpha) against ref_L and stops when both are below tolerance."""
        def apply(tau, alpha):
            return r.chain(*ms.rotate(delay(hp, tau, r.dt), delay(hc, tau, r.dt), self.rot_sign * alpha))

        out2, rec = rfd.iterative_match(self.ref_L, out["L"], apply, self.P, r.dt)
        self.match_record.append(rec)
        o0, o1, tau, alpha, converged = rec["o0"], rec["o1"], rec["tau"], rec["alpha"], rec["converged"]
        if o1 < o0:
            print(f"  WARNING {self.mode}: overlap after match {o1:.8f} < at (0, 0) {o0:.8f} "
                  f"(tau {tau:.3e} s, alpha {alpha:.3e} rad)", flush=True)
        if not converged:
            raise MatchNotConverged(f"{self.mode}: no convergence in {MATCH_MAX_ITER} iterations (residual "
                                    f"{rec['res_tau_samples']:.2e} samples, {rec['res_alpha']:.2e} rad)")
        return out2

    def __call__(self, r, theta):
        ln_mc, q, s1, s2 = theta
        m1, m2 = ms.masses_from_q(ln_mc, q)
        ms.check_support(m1, m2, s1, s2)
        kw = {**r.opt_args, "mass1": m1, "mass2": m2, "spin1z": s1, "spin2z": s2}
        hp, hc, align = self.generate(kw)
        if self.mode == "own":
            self.record.append((np.array(theta, dtype=np.float64), align["time_shift_s"],
                                align["coa_phase_shift_rad"], align["residual_rad"]))
        hp, hc, _ = r.match_rounding(hp, hc)
        out = r.chain(hp, hc)
        if self.mode in MATCH_MODES:
            out = self.match(r, hp, hc, out)
        return out["L"], out["seg8"]


# ---------------------------------------------------------------- Fisher pieces


def marginals_with_rule(I, theta0, q_var):
    """m16_fisher rule: full set, else without ra, sin dec, psi."""
    names = list(fs.FISHER_PARAMS)
    out, cond, ok = fs.marginals(I, names, fs.prior_diag(names, q_var), theta0)
    if ok:
        return out, cond, False
    keep = [i for i, n in enumerate(names) if n not in fs.REDUCED_DROP]
    sub = [names[i] for i in keep]
    out, cond, _ = fs.marginals(I[np.ix_(keep, keep)], sub, fs.prior_diag(sub, q_var), theta0)
    return out, cond, True


def orth_norms(G, n_i):
    """Per intrinsic row (the first n_i) of the Gram matrix G: (norm, norm orthogonal to the extrinsic rows)."""
    E = np.arange(n_i, G.shape[0])
    GE = G[np.ix_(E, E)]
    s = 1.0 / np.sqrt(np.diag(GE))
    GE_inv = np.linalg.pinv(GE * np.outer(s, s), rcond=1e-12) * np.outer(s, s)
    norm, orth = np.zeros(n_i), np.zeros(n_i)
    for i in range(n_i):
        g = G[i, E]
        norm[i] = np.sqrt(G[i, i])
        orth[i] = np.sqrt(max(G[i, i] - g @ GE_inv @ g, 0.0))
    return norm, orth


def jumps(points, central_t, central_phi):
    """Max |difference| of time and (mod pi) phase shift between neighbouring points, central included."""
    pts = sorted([(0.0, central_t, central_phi)] + points)
    t = np.array([p[1] for p in pts])
    ph = np.diff([p[2] for p in pts])
    ph = ph - np.pi * np.round(ph / np.pi)
    return float(np.max(np.abs(np.diff(t)))), float(np.max(np.abs(ph)))


def rom_extrinsic(r, sigma):
    """ROM central (own ROM alignment, chain of rom_row) and its 7 extrinsic derivatives (ms.fisher schemes)."""
    hp, hc, align = rom.align_rom(r.opt_args)
    central = r.chain(hp, hc)
    ci = float(np.cos(r.params.inclination))
    # ms.fisher regenerates S15 face-on (r.waveform) when |cos i| < COS_IOTA_REGEN: not valid for the ROM.
    require(abs(ci) >= ms.COS_IOTA_REGEN, f"|cos i| = {abs(ci):.3g} < {ms.COS_IOTA_REGEN}: ROM cos-iota derivative "
                                          "would use the S15 face-on regeneration")

    def skip(r_, theta0, i, h, f0):
        return (np.zeros_like(f0[0]), np.zeros_like(f0[1])), "skipped"

    with patched("intrinsic_derivative", skip):
        fi = ms.fisher(r, central, hp, hc, sigma)
    ext = np.asarray(fi["fisher_dX"][N_INTR:], dtype=np.float64)
    require(np.all(np.isfinite(ext)), "Non-finite ROM extrinsic derivatives")
    return hp, hc, central, align, ext, [str(s) for s in fi["fisher_scheme"][N_INTR:]]


def plateaus(I):
    """Windows of PLATEAU_LEN consecutive c with both labels within +-PLATEAU_TOL of their median: [(j0, values)]."""
    out = []
    for j0 in range(len(I) - PLATEAU_LEN + 1):
        w = I[j0:j0 + PLATEAU_LEN]
        if not np.all(np.isfinite(w)):
            continue
        med = np.median(w, axis=0)
        if np.all(np.abs(w / med - 1.0) <= PLATEAU_TOL):
            out.append((j0, w))
    return out


# ---------------------------------------------------------------- rom_fd


def run_rom_fd(r, res, meta, sig, theta0, base, sigma, q_var, P, rot_sign, rom_hp, ralign, rc):
    t0 = meta["_t0"]
    dt = r.dt
    p = r.params
    mc0 = float(np.exp(theta0[0]))
    tau15, T_long = rfd.long_grid(mc0)
    gen_long = RomFD(r, ralign["coa_phase_shift_rad"], 1.0 / T_long, int(round(rfd.FD_F_FINAL * T_long)) + 1)
    psd8 = np.asarray(sig["psd8"], dtype=np.float64)
    f8 = np.asarray(sig["f8"], dtype=np.float64)
    df8 = float(sig["psd_delta_f_8s"])
    band = (float(sig["f_lower"]), float(sig["f_upper"]))
    gen_pe = RomFD(r, ralign["coa_phase_shift_rad"], df8, psd8.shape[1])
    res.update(fd_T_long_s=T_long, fd_tau15_newtonian_s=tau15)

    # F_X central: same placement as align_rom, check against the rom_match central L(s).
    c_long = gen_long(r, theta0)
    place = FDPlacer(gen_long, dt, float(rom_hp.start_time), float(ralign["time_shift_s"]))

    def to_L(Hp, Hc):
        return r.chain(*place(Hp, Hc))["L"]

    hp_c, hc_c = place(*c_long)
    central_fd = r.chain(hp_c, hc_c)
    L_c = central_fd["L"]
    chk = rel_l2(L_c, rc["L"])
    norm_ratio = float(np.linalg.norm(L_c) / np.linalg.norm(rc["L"]))
    # Check only: the rom_fd central, fitted in (tau, alpha) to the rom_match one with the iterative match of
    # Evaluator. The fit is NOT applied to anything else: every rom_fd derivative is built on the unfitted central.
    chk_ev = Evaluator(r, 0.0, 0.0, P)
    chk_ev.mode, chk_ev.ref_L, chk_ev.rot_sign = "rom_fd_check", rc["L"], rot_sign
    try:
        L_fit = chk_ev.match(r, hp_c, hc_c, central_fd)["L"]
    except MatchNotConverged:
        mr = chk_ev.match_record[-1]  # last (tau, alpha) of the iteration
        L_fit = r.chain(*ms.rotate(delay(hp_c, mr["tau"], dt), delay(hc_c, mr["tau"], dt), rot_sign * mr["alpha"]))["L"]
    mr = chk_ev.match_record[-1]
    delta_noise, chk_fit, snr_X_c = rfd.lindblom_delta(L_fit, rc["L"], L_c, P)
    # Diagnostic only: where the fitted difference sits (fractions of the Euclidean ||Delta||^2).
    Dl = L_fit - rc["L"]
    e_tot = float(np.sum(Dl ** 2))
    n = Dl.shape[-1]
    Fd = np.fft.rfft(Dl, axis=-1)
    w = np.full(Fd.shape[-1], 2.0)  # one-sided Parseval weights
    w[0] = 1.0
    if n % 2 == 0:
        w[-1] = 1.0
    pw = w * np.abs(Fd) ** 2
    f = np.fft.rfftfreq(n, dt)
    frac_low = float(pw[:, f < FD_DIAG_F_HZ].sum() / pw.sum())
    frac_head = float(np.sum(Dl[:, :int(round(FD_DIAG_HEAD_S / dt))] ** 2) / e_tot)
    anchor = np.asarray(sig["t_arrival_idx"], dtype=np.int64)
    k_pre = int(round(FD_DIAG_PRE_ARRIVAL_S / dt))
    frac_pre = float(sum(np.sum(Dl[d, max(0, a - k_pre):max(0, a)] ** 2) for d, a in enumerate(anchor)) / e_tot)
    res.update(fd_check_snr_X_central=snr_X_c, fd_check_delta_noise_units=delta_noise,
               fd_check_frac_below_30hz=frac_low, fd_check_frac_first_0p5s=frac_head,
               fd_check_frac_last_0p25s_before_arrival=frac_pre)
    res.update(fd_check_central_rel_l2=chk, fd_check_norm_ratio=norm_ratio, fd_check_fit_rel_l2=chk_fit,
               fd_check_fit_tau_s=mr["tau"], fd_check_fit_alpha_rad=mr["alpha"], fd_check_fit_n_iter=mr["n_iter"],
               fd_check_fit_converged=mr["converged"])
    print(f"rom_fd: T_long {T_long:g} s (tau15 {tau15:.2f} s); central L(s) vs rom_match: rel L2 {chk:.3e} unfitted, "
          f"{chk_fit:.3e} after the (tau, alpha) fit ({mr['tau']:.3e} s, {mr['alpha']:.3e} rad, {mr['n_iter']} it., "
          f"converged {mr['converged']}); norm ratio {norm_ratio:.7f}", flush=True)
    print(f"rom_fd: ||Delta|| (noise units) = {chk_fit:.3e} x SNR_X {snr_X_c:.3f} = {delta_noise:.4f} "
          f"(limit {FD_CHECK_DELTA_MAX:g}); ||Delta||^2 fractions: below {FD_DIAG_F_HZ:g} Hz {frac_low:.4f}, first "
          f"{FD_DIAG_HEAD_S:g} s of the window {frac_head:.4f}, last {FD_DIAG_PRE_ARRIVAL_S:g} s before the arrival "
          f"at each detector {frac_pre:.4f}", flush=True)
    if not (delta_noise < FD_CHECK_DELTA_MAX and abs(norm_ratio - 1.0) < FD_CHECK_NORM_TOL):
        raise RuntimeError(f"rom_fd central differs from rom_match: ||Delta|| {delta_noise:.4f} (limit "
                           f"{FD_CHECK_DELTA_MAX:g}), |norm ratio - 1| {abs(norm_ratio - 1.0):.2e} (limit "
                           f"{FD_CHECK_NORM_TOL})")

    # F_X extrinsics on the rom_fd central itself (not on the rom_match one).
    ext_X, ext_X_schemes = fd_extrinsic_X(r, hp_c, hc_c, central_fd, sigma, gen_long, place)  # phi_c: amendment 2
    res["fd_extrinsic_scheme_X"] = np.array(ext_X_schemes)

    # F_PE central and extrinsics.
    c_pe = gen_pe(r, theta0)
    resp = PEResponse(f8, p, r.t_geo)
    s0 = resp(*c_pe)
    snr_rom = float(np.sqrt(fisher_fd(s0[None], psd8, f8, df8, band)[0, 0]))
    kd = fs.FISHER_PARAMS.index("ln_distance")
    dPE = np.asarray(sig["fisher_dPE"], dtype=np.float64)
    snr_s15 = float(np.sqrt(fs.fisher_pe(-dPE[kd:kd + 1], psd8, f8, df8, float(sig["delta_t"]), band)[0, 0]))
    snr_ok = abs(snr_rom / snr_s15 - 1.0) <= FD_PE_SNR_RTOL
    ext_pe, incl_check = pe_extrinsic(gen_pe, resp, *c_pe, p)  # phi_c: amendment 2
    res.update(fd_snr_opt_PE_rom=snr_rom, snr_opt_PE_s15=snr_s15, fd_snr_PE_ok=snr_ok,
               fd_inclination_factor_check_rel_l2=incl_check)
    print(f"rom_fd F_PE: SNR_opt ROM (FD, no Tukey) {snr_rom:.3f} vs m16_fisher snr_opt_PE (S15, Tukey) "
          f"{snr_s15:.3f}: ratio {snr_rom / snr_s15:.4f} -> {'OK' if snr_ok else 'OUTSIDE'} +-{FD_PE_SNR_RTOL:.0%}; "
          f"(2,2) inclination factors vs face-on ROM: rel L2 {incl_check:.2e}", flush=True)

    sp = np.array([sigma["chirp_mass"], sigma["chi_eff"]])
    hdr = (f"{'c':>7s} {'I_X Mc':>11s} {'I_X chi':>11s} {'I_PE Mc':>11s} {'I_PE chi':>11s} {'sF/sp Mc':>9s} "
           f"{'sF/sp chi':>9s}  orth norm X (lnMc, q, s1z, s2z)  [R = reduced X / PE]")
    print("\n" + hdr + "\n" + "-" * len(hdr), flush=True)
    nI = N_INTR
    for j, c in enumerate(FD_MULTIPLIERS):
        DX = np.full((nI,) + rc["L"].shape, np.nan)
        DP = np.full((nI, 3, psd8.shape[1]), np.nan, dtype=np.complex128)
        for i in range(nI):
            h = c * base[i]
            for grid, gen, f0 in (("X", gen_long, c_long), ("PE", gen_pe, c_pe)):
                try:
                    with patched("intrinsic_eval", gen):
                        (dHp, dHc), res[f"fd_scheme_{grid}"][j, i] = ms.intrinsic_derivative(r, theta0, i, h, f0)
                    if grid == "X":
                        DX[i] = to_L(dHp, dHc)
                    else:
                        DP[i] = resp(dHp, dHc)
                except (ValueError, RuntimeError, ms.OutOfSupport) as exc:
                    res[f"fd_fail_{grid}"][j, i] = f"{type(exc).__name__}: {exc}"
                    print(f"rom_fd c={c:g} {ms.INTRINSIC[i]} ({grid}): derivative skipped "
                          f"({res[f'fd_fail_{grid}'][j, i]})", flush=True)
        for grid, D, ext, fisher in (("X", DX, ext_X, lambda A: fs.fisher_x(A, P)),
                                     ("PE", DP, ext_pe, lambda A: fisher_fd(A, psd8, f8, df8, band))):
            avail = np.isfinite(D).all(axis=(1, 2))
            if avail.any():
                G = fisher(np.concatenate([D[avail], ext]))
                res[f"fd_deriv_norm_{grid}"][j, avail], res[f"fd_deriv_orth_norm_{grid}"][j, avail] = \
                    orth_norms(G, int(avail.sum()))
            if avail.all():
                res[f"fd_I_marg_{grid}"][j], res[f"fd_conditioning_{grid}"][j], res[f"fd_reduced_{grid}"][j] = \
                    marginals_with_rule(G, theta0, q_var)
        res["fd_sigma_ratio_PE"][j] = 1.0 / np.sqrt(res["fd_I_marg_PE"][j]) / sp
        ix, ip, rt = res["fd_I_marg_X"][j], res["fd_I_marg_PE"][j], res["fd_sigma_ratio_PE"][j]
        red = ("R" if res["fd_reduced_X"][j] else "-") + "/" + ("R" if res["fd_reduced_PE"][j] else "-")
        print(f"{c:7.0e} {ix[0]:11.4e} {ix[1]:11.4e} {ip[0]:11.4e} {ip[1]:11.4e} {rt[0]:9.4f} {rt[1]:9.4f}  "
              + " ".join(f"{x:9.3e}" for x in res["fd_deriv_orth_norm_X"][j])
              + f"  {red}   ({time.perf_counter() - t0:.0f} s)", flush=True)

    print(f"\nrom_fd plateau ({PLATEAU_LEN} consecutive c, I_marg of Mc and chi_eff within +-{PLATEAU_TOL:.0%} of "
          "their median):")
    for grid in ("X", "PE"):
        found = plateaus(res[f"fd_I_marg_{grid}"])
        res[f"fd_plateau_{grid}"] = bool(found)
        if not found:
            print(f"  F_{grid:2s} no")
        for j0, w in found:
            cs = FD_MULTIPLIERS[j0:j0 + PLATEAU_LEN]
            print(f"  F_{grid:2s} yes: c = {cs[0]:g}..{cs[-1]:g}; I_marg Mc " + ", ".join(f"{v:.4e}" for v in w[:, 0])
                  + "; I_marg chi_eff " + ", ".join(f"{v:.4e}" for v in w[:, 1]))

    print("\nrom_fd proposed central c (middle of the first plateau, increasing c):")
    for grid in ("X", "PE"):
        found = plateaus(res[f"fd_I_marg_{grid}"])
        if not found:
            print(f"  F_{grid:2s} none (no plateau)")
            continue
        j0, w = found[0]
        cs = FD_MULTIPLIERS[j0:j0 + PLATEAU_LEN]
        print(f"  F_{grid:2s} plateau c = {cs[0]:g}..{cs[-1]:g}; I_marg Mc " + ", ".join(f"{v:.4e}" for v in w[:, 0])
              + "; I_marg chi_eff " + ", ".join(f"{v:.4e}" for v in w[:, 1])
              + f" -> central c = {FD_MULTIPLIERS[j0 + PLATEAU_LEN // 2]:g}")


# ---------------------------------------------------------------- output


TABLE_HDR = (f"{'mode':9s} {'c':>7s} {'I_marg Mc':>11s} {'I_marg chi':>11s} {'max dt_al [s]':>13s} "
             f"{'max dphi_al':>11s} {'max|tau*| s':>11s} {'max|alpha*|':>11s} {'it':>2s} {'res|dtau| smp':>13s} "
             f"{'res|dalpha|':>11s}  orth norm (lnMc, q, s1z, s2z)  "
             f"[R = reduced set]")


def nanmax_or_nan(x):
    x = np.abs(np.asarray(x, dtype=np.float64))
    return float(np.nanmax(x)) if np.isfinite(x).any() else np.nan


def table_row(res, m, j):
    """One (mode, c) line; alignment jumps are those of the own fit at the same points (none applied in central)."""
    jt, jp = nanmax_or_nan(res["own_jump_time_max_s"][j]), nanmax_or_nan(res["own_jump_phase_max_rad"][j])
    if MODES[m] in MATCH_MODES:
        it = res["match_n_iter"][m, j]
        mt = (f"{nanmax_or_nan(res['match_tau_s'][m, j]):11.3e} {nanmax_or_nan(res['match_alpha_rad'][m, j]):11.3e} "
              f"{int(it.max()) if it.any() else 0:2d} {nanmax_or_nan(res['match_residual_tau_samples'][m, j]):13.3e} "
              f"{nanmax_or_nan(res['match_residual_alpha_rad'][m, j]):11.3e}")
    else:
        mt = f"{'-':>11s} {'-':>11s} {'-':>2s} {'-':>13s} {'-':>11s}"
    im = res["I_marg"][m, j]
    return (f"{MODES[m]:9s} {MULTIPLIERS[j]:7.4f} {im[0]:11.4e} {im[1]:11.4e} {jt:13.3e} {jp:11.3e} {mt}  "
            + " ".join(f"{x:9.3e}" for x in res["deriv_orth_norm"][m, j])
            + ("  R" if res["reduced_set"][m, j] else ""))


def save(args, res, meta, status):
    """Write --out with whatever has been computed (called also when the run ends with an error)."""
    meta = dict(meta, status=status, wall_s=time.perf_counter() - meta["_t0"])
    meta.pop("_t0")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("xb") as f:
        np.savez(f, **res, meta_json=json.dumps(meta, sort_keys=True, default=str))
    print(f"Written {args.out} (status: {status})", flush=True)


# ---------------------------------------------------------------- run


def run(args, res, meta):
    idx = int(args.row)
    sig = ms.load_npz(args.signals_file)
    require(int(sig["row_index"]) == idx, f"--signals-file is row {int(sig['row_index'])}, not {idx}")
    require([str(x) for x in sig["fisher_params"]] == fs.FISHER_PARAMS, "fisher_params of --signals-file")
    require([str(x) for x in sig["fisher_params"]][:N_INTR] == list(ms.INTRINSIC), "intrinsic parameter order")
    meta["signals_file_sha256"] = ms.sha256_bytes(args.signals_file)
    dX = np.asarray(sig["fisher_dX"], dtype=np.float64)
    dX_half = np.asarray(sig["fisher_dX_half"], dtype=np.float64)
    kd = fs.FISHER_PARAMS.index("ln_distance")

    r = build_row(args, idx)
    rows_npz = ms.load_npz(args.rows_dir / f"row_{idx:06d}.npz")
    ms.check_against_rows(r, rows_npz, np.asarray(sig["psd8"], dtype=np.float64))
    sigma = ms.sigma_post(ms.load_npz(args.pe_dir / f"row_{idx:06d}.npz"))
    meta["sigma_post"] = sigma
    p = r.params
    mc0 = ms.chirp_mass(p.mass_1, p.mass_2)
    theta0 = np.array([np.log(mc0), p.mass_2 / p.mass_1, p.spin_1z, p.spin_2z])
    require(np.allclose(theta0, sig["theta0_intrinsic"], rtol=1e-12, atol=0.0), "theta0 differs from --signals-file")
    base = np.array([sigma["chirp_mass"] / mc0, sigma["q"], sigma["spin1z"], sigma["spin2z"]])  # as ms.fisher
    steps = np.array([[c * b for b in base] for c in MULTIPLIERS])
    res.update(theta0=theta0, steps=steps)

    # Central point (own alignment), as m16_make_signals.process_row.
    hp, hc, align = r.waveform(p.mass_1, p.mass_2, p.spin_1z, p.spin_2z)
    central = r.chain(hp, hc)
    r.eps0 = eps_s15 = float(central["eps"].mean())
    t_c, phi_c = float(align["time_shift_s"]), float(align["coa_phase_shift_rad"])
    res.update(central_align_time_shift_s=t_c, central_align_coa_phase_shift_rad=phi_c)
    chk_central = rel_l2(central["L"], -dX[kd])
    meta["check_rebuilt_central_rel_l2"] = chk_central
    require(chk_central < 1e-10, f"Rebuilt central L(s) differs from --signals-file (rel {chk_central:.2e})")
    require(np.isclose(t_c, float(sig["central_align_time_shift_s"]), rtol=1e-12, atol=1e-18)
            and np.isclose(phi_c, float(sig["central_align_coa_phase_shift_rad"]), rtol=0, atol=1e-12),
            "Central alignment differs from --signals-file")

    P, K = fs.noise_power(args.noise_dir / f"noise_{str(sig['psd_key'])}.npy", {})
    q_var, _ = fs.q_prior_variance()
    res.update(noise_realizations=K, q_prior_var=q_var)

    ev = Evaluator(r, t_c, phi_c, P)
    ev.rot_sign, ratio = calibrate_rotation(r, hp, hc, central["L"], P)
    meta["rotation_calibration_ratio"] = ratio
    res["rotation_calibration_ratio"] = ratio
    ev.mode = "central"
    f0 = {"own": (central["L"], central["seg8"]), "central": ev(r, theta0), "match": (central["L"], central["seg8"])}
    chk_cmode = rel_l2(f0["central"][0], central["L"])
    meta["check_central_mode_rel_l2"] = chk_cmode
    print(f"Row {idx}: central align time {t_c:.6e} s, phase {phi_c:.6f} rad; central mode at theta0 vs own: "
          f"rel L2 {chk_cmode:.3e}; rotation sign {ev.rot_sign:+.0f} (ratio {ratio:.4f})", flush=True)

    ext = {"own": dX[N_INTR:], "central": dX[N_INTR:], "match": dX[N_INTR:]}
    ref_L = {"match": central["L"]}
    eps0 = {"own": eps_s15, "central": eps_s15, "match": eps_s15}
    snr_s15 = float(np.sqrt(fs.fisher_x(central["L"][None], P)[0, 0]))
    res["snr_opt_X_s15"] = snr_s15
    unavailable = {}
    selected = set(args.modes)
    if not selected & {"rom_match", "rom_fd"}:
        unavailable["rom_match"] = "not selected"
    try:
        if "rom_match" in unavailable:
            raise RuntimeError("ROM not needed by the selected modes")
        rom_hp, _, rc, ralign, ext["rom_match"], rschemes = rom_extrinsic(r, sigma)
        f0["rom_match"], ref_L["rom_match"] = (rc["L"], rc["seg8"]), rc["L"]
        eps0["rom_match"] = float(rc["eps"].mean())
        snr_rom = float(np.sqrt(fs.fisher_x(rc["L"][None], P)[0, 0]))
        res.update(snr_opt_X_rom=snr_rom, rom_extrinsic_scheme=np.array(rschemes),
                   rom_central_overlap_with_s15=norm_overlap(central["L"], rc["L"], P))
        meta["rom_central_align"] = {k: v for k, v in ralign.items() if np.isscalar(v)}
        print(f"ROM central: SNR_X {snr_rom:.3f} vs S15 {snr_s15:.3f}; normalized overlap with S15 "
              f"{res['rom_central_overlap_with_s15']:.6f}", flush=True)
    except Exception as exc:  # rom_match unavailable; the other modes go on
        if "rom_match" not in unavailable:
            unavailable["rom_match"] = f"ROM central/extrinsics: {type(exc).__name__}: {exc}"
            print(f"rom_match unavailable: {unavailable['rom_match']}", flush=True)
    chk_sig = meta["checks_vs_signals_rel_l2"]

    header_printed = False
    with patched("intrinsic_eval", ev):
        for m, mode in enumerate(MODES):
            if mode not in selected:
                res["fail_reason"][m] = "not selected"
                continue
            ev.mode = mode
            r.eps0 = eps0.get(mode, eps_s15)
            ev.ref_L = ref_L.get(mode)
            for j, c in enumerate(MULTIPLIERS):
                D = np.full((N_INTR,) + dX.shape[1:], np.nan)
                for i in range(N_INTR):
                    if mode in unavailable:
                        res["fail_reason"][m, j, i] = unavailable[mode]
                        continue
                    ev.record, ev.match_record = [], []
                    try:
                        (D[i], _), res["scheme"][m, j, i] = ms.intrinsic_derivative(r, theta0, i, steps[j, i],
                                                                                   f0[mode])
                    except (ValueError, RuntimeError, ms.OutOfSupport) as exc:
                        # E.g. the one-sided 2h point outside the support (require in intrinsic_derivative).
                        D[i] = np.nan
                        res["fail_reason"][m, j, i] = f"{type(exc).__name__}: {exc}"
                        print(f"{mode} c={c:g} {ms.INTRINSIC[i]}: derivative skipped ({res['fail_reason'][m, j, i]})",
                              flush=True)
                    if mode == "own" and ev.record:
                        pts = [(float(th[i] - theta0[i]), t, ph) for th, t, ph, _ in ev.record]
                        for k, (th, t, ph, rr) in enumerate(ev.record[:MAX_PTS]):
                            res["own_point_offset"][j, i, k] = th[i] - theta0[i]
                            res["own_point_time_shift_s"][j, i, k] = t
                            res["own_point_coa_phase_shift_rad"][j, i, k] = ph
                            res["own_point_residual_rad"][j, i, k] = rr
                        res["own_jump_time_max_s"][j, i], res["own_jump_phase_max_rad"][j, i] = jumps(pts, t_c, phi_c)
                    for k, mr in enumerate(ev.match_record[:MAX_PTS]):
                        res["match_tau_s"][m, j, i, k], res["match_alpha_rad"][m, j, i, k] = mr["tau"], mr["alpha"]
                        res["match_overlap_0"][m, j, i, k], res["match_overlap_star"][m, j, i, k] = mr["o0"], mr["o1"]
                        res["match_worse"][m, j, i, k] = mr["o1"] < mr["o0"]
                        res["match_n_iter"][m, j, i, k] = mr["n_iter"]
                        res["match_residual_tau_samples"][m, j, i, k] = mr["res_tau_samples"]
                        res["match_residual_alpha_rad"][m, j, i, k] = mr["res_alpha"]
                        res["match_not_converged"][m, j, i, k] = not mr["converged"]
                    ref = {1 / 4: dX, 1 / 8: dX_half}.get(c)
                    if mode == "own" and ref is not None and np.isfinite(D[i]).all():
                        chk_sig[f"own_c{c:g}_{ms.INTRINSIC[i]}"] = rel_l2(D[i], ref[i])

                avail = np.isfinite(D).all(axis=(1, 2))
                if avail.any():
                    # Norms of the available intrinsic derivatives, orthogonal to the 7 extrinsic ones.
                    Gs = fs.fisher_x(np.concatenate([D[avail], ext[mode]]), P)
                    res["deriv_norm"][m, j, avail], res["deriv_orth_norm"][m, j, avail] = orth_norms(Gs, int(avail.sum()))
                if avail.all():
                    res["I_marg"][m, j], cnd, res["reduced_set"][m, j] = marginals_with_rule(Gs, theta0, q_var)
                    res["conditioning"][m, j] = cnd
                res["combination_done"][m, j] = True
                if not header_printed:
                    print("\n" + TABLE_HDR + "\n" + "-" * len(TABLE_HDR), flush=True)
                    header_printed = True
                print(table_row(res, m, j) + f"   ({time.perf_counter() - meta['_t0']:.0f} s)", flush=True)
    r.eps0 = eps_s15

    print("\nChecks vs --signals-file (rel L2): " + ", ".join(f"{k} {v:.2e}" for k, v in chk_sig.items()))
    print(f"Central mode at theta0 vs own central L(s): {chk_cmode:.3e}; noise K = {K}")
    n_worse = int(res["match_worse"].sum())
    print(f"Match points with a worse overlap than at (0, 0): {n_worse}; not converged: "
          f"{int(res['match_not_converged'].sum())}; rotation calibration ratio {res['rotation_calibration_ratio']:.4f}")
    print(f"\nPlateau ({PLATEAU_LEN} consecutive c, I_marg of Mc and chi_eff within +-{PLATEAU_TOL:.0%} of their median):")
    for m, mode in enumerate(MODES):
        if mode not in selected:
            continue
        found = plateaus(res["I_marg"][m])
        res["plateau"][m] = bool(found)
        if not found:
            print(f"  {mode:9s} no")
            continue
        for j0, w in found:
            cs = MULTIPLIERS[j0:j0 + PLATEAU_LEN]
            print(f"  {mode:9s} yes: c = {cs[0]:g}..{cs[-1]:g}; I_marg Mc " + ", ".join(f"{v:.4e}" for v in w[:, 0])
                  + "; I_marg chi_eff " + ", ".join(f"{v:.4e}" for v in w[:, 1]))
    if "snr_opt_X_rom" in res:
        print(f"\nSNR_opt(X), central: ROM {res['snr_opt_X_rom']:.3f}, S15 {snr_s15:.3f} "
              f"(ratio {res['snr_opt_X_rom'] / snr_s15:.4f})")
    else:
        print(f"\nSNR_opt(X), central: S15 {snr_s15:.3f}; ROM unavailable")

    if "rom_fd" in selected:
        if "snr_opt_X_rom" not in res:
            print(f"rom_fd unavailable: {unavailable.get('rom_match')}", flush=True)
        else:
            print("\n---- rom_fd ----", flush=True)
            run_rom_fd(r, res, meta, sig, theta0, base, sigma, q_var, P, ev.rot_sign, rom_hp, ralign, rc)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--rows-dir", type=Path, required=True, help="rom_rows_<UTC> of m13_11_build_rom_rows")
    parser.add_argument("--row", type=int, required=True)
    parser.add_argument("--pe-dir", type=Path, required=True)
    parser.add_argument("--noise-dir", type=Path, required=True, help="m16_make_noise output (val noise)")
    parser.add_argument("--signals-file", type=Path, required=True, help="row_<i>.npz of m16_make_signals")
    parser.add_argument("--out", type=Path, required=True, help=".npz; must not exist")
    parser.add_argument("--data-root", type=Path, help="Default: CBC_PE_DATA_ROOT (src.paths.resolve_data_root)")
    parser.add_argument("--modes", nargs="+", choices=ALL_MODES, default=ALL_MODES, help="Default: all")
    args = parser.parse_args()
    require(not args.out.exists(), f"--out exists: {args.out}")

    nF = len(FD_MULTIPLIERS)
    fd = dict(fd_multipliers=np.array(FD_MULTIPLIERS), fd_sigma_ratio_PE=np.full((nF, 2), np.nan))
    for grid in ("X", "PE"):
        fd.update({f"fd_I_marg_{grid}": np.full((nF, 2), np.nan), f"fd_conditioning_{grid}": np.full((nF, 4), np.nan),
                   f"fd_reduced_{grid}": np.zeros(nF, dtype=bool), f"fd_plateau_{grid}": False,
                   f"fd_scheme_{grid}": np.full((nF, N_INTR), "", dtype="<U24"),
                   f"fd_fail_{grid}": np.full((nF, N_INTR), "", dtype="<U300"),
                   f"fd_deriv_norm_{grid}": np.full((nF, N_INTR), np.nan),
                   f"fd_deriv_orth_norm_{grid}": np.full((nF, N_INTR), np.nan)})

    nM, nC = len(MODES), len(MULTIPLIERS)
    pts = (nM, nC, N_INTR, MAX_PTS)
    res = dict(
        row_index=int(args.row), modes=np.array(MODES), multipliers=np.array(MULTIPLIERS),
        intrinsic=np.array(ms.INTRINSIC), labels=np.array(fs.LABELS),
        I_marg=np.full((nM, nC, 2), np.nan), conditioning=np.full((nM, nC, 4), np.nan),
        conditioning_columns=np.array(["eig_min_A", "eig_max_A", "cond_A", "cond_M"]),
        reduced_set=np.zeros((nM, nC), dtype=bool), combination_done=np.zeros((nM, nC), dtype=bool),
        plateau=np.zeros(nM, dtype=bool),
        scheme=np.full((nM, nC, N_INTR), "", dtype="<U24"), fail_reason=np.full((nM, nC, N_INTR), "", dtype="<U300"),
        deriv_norm=np.full((nM, nC, N_INTR), np.nan), deriv_orth_norm=np.full((nM, nC, N_INTR), np.nan),
        own_point_offset=np.full((nC, N_INTR, MAX_PTS), np.nan),
        own_point_time_shift_s=np.full((nC, N_INTR, MAX_PTS), np.nan),
        own_point_coa_phase_shift_rad=np.full((nC, N_INTR, MAX_PTS), np.nan),
        own_point_residual_rad=np.full((nC, N_INTR, MAX_PTS), np.nan),
        own_jump_time_max_s=np.full((nC, N_INTR), np.nan), own_jump_phase_max_rad=np.full((nC, N_INTR), np.nan),
        match_tau_s=np.full(pts, np.nan), match_alpha_rad=np.full(pts, np.nan),
        match_overlap_0=np.full(pts, np.nan), match_overlap_star=np.full(pts, np.nan),
        match_worse=np.zeros(pts, dtype=bool), match_n_iter=np.zeros(pts, dtype=np.int64),
        match_residual_tau_samples=np.full(pts, np.nan), match_residual_alpha_rad=np.full(pts, np.nan),
        match_not_converged=np.zeros(pts, dtype=bool), rotation_calibration_ratio=np.nan,
        selected_modes=np.array(args.modes), **fd)
    meta = dict(_t0=time.perf_counter(), created_utc=datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ"),
                args={k: str(v) for k, v in vars(args).items()}, checks_vs_signals_rel_l2={},
                script_sha256=ms.sha256_bytes(__file__))
    status = "incomplete"
    try:
        run(args, res, meta)
        status = "ok"
    except BaseException as exc:
        status = f"error: {type(exc).__name__}: {exc}"
        raise
    finally:
        print(f"Total time {time.perf_counter() - meta['_t0']:.1f} s", flush=True)
        save(args, res, meta, status)


if __name__ == "__main__":
    main()
