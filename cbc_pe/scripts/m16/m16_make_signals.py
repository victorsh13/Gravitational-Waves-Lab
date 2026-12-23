#!/usr/bin/env python3
"""M16: noiseless G3T signals, perturbed points, G-COH statistics and Fisher derivatives per M13.11 row. Local CPU.

Each row of --rows-file is rebuilt as in m13_13_build_g3t.signal_chunk: g6.setup (G3 physics), build_g1_row under
g6.RowCapture(keep_noise=False) and m11.capture_row give the true parameters, t_c, psd_proc and the kwargs of the
G3 waveform A. Every signal then goes through the exact G3T chain:
    S15 aligned with A (m11._opt_click_free_aligned, band set by importing m13_13_build_g3t)
    -> g1.DETECTOR_PROJECTOR.project (same t_c) -> g3t.edge_taper -> m11.process_clean = L(s), no z-score.
The true parameters and psd_8s are checked against --rows-dir/row_<index>.npz (m13_11_build_rom_rows), and the
true chirp mass against --pe-dir/row_<index>.npz (m13_11_run_pe), whose posterior gives sigma_post.

Points (9): central; chirp mass +-k sigma_Mc (q, spins, extrinsics fixed), k = 2, 4; spin1z and spin2z both
+-k sigma_chi_eff. A point outside the support (component mass outside [5, 90] Msun, |chi| > 1) or whose waveform
cannot be generated is not stored and flagged (point_available, point_missing_reason).

Conditions (m16_common): full, AF256, AF128, TEMP* (if applicable by tau30) applied to L(s) of each point, with
anchor = arrival of the coalescence at each detector, t_arrival_idx (Row.arrival); COH* from L(s) and
imag(hilbert(L(s))) (stored). t_peak_idx (argmax |hilbert| of the central L(s)) is stored as a diagnostic only:
the envelope maximum of the whitened signal need not mark the merger (row 414223: H1-V1 = 34.7 ms > light time).
G-COH, central signal, j = 0..15: relative change of the L2 norm per detector, and relative L2 difference of
|STFT| (256 samples, 50 % overlap, Hann, frames that are not within +-20 ms of a boundary); medians over j.

Fisher derivatives (fisher_method = "rom_fd", m16_rom_fd; the 9 points, net_signals, net_hilbert_imag and G-COH
stay S15), parameters ln Mc, q = m2/m1 <= 1, spin1z, spin2z, cos iota, psi, ra, sin dec, t_c, phi_c, ln d:
  SEOBNRv4_ROM in the frequency domain (get_fd_waveform, kwargs of rom.rom_make, coa_phase of the aligned ROM
  central, rom.align_rom), no alignment or fit of the perturbed points.
  fisher_dX (11, 3, 16384) of L(s): long grid delta_f = 1/T_long placed as align_rom places the ROM central
  (FDPlacer), then Row.chain; fisher_central_X = L(s) of that ROM central (= -fisher_dX[ln d]).
  fisher_dPE_fd (11, 3, n_f) complex on the PE grid f8 (delta_f = psd_delta_f_8s, band f_lower..f_upper, no Tukey):
  h_d~ = (F+ h+~ + Fx hx~) exp(-2 pi i f dt_d) (PEResponse).
  Intrinsic (q varied at fixed Mc, spins and extrinsics; support q <= 1 and components in [5, 90] Msun): centred
  differences of (h+~, hx~) with h = fisher_c sigma_post (ln Mc: c sigma_Mc / Mc; q: c sigma_q, sigma_q = std of
  m2/m1 from posterior_q of the PE), fisher_c = 3e-4 (rom_fd plateau of row 414223), and again with
  fisher_c_half = 1.5e-4 (fisher_dX_half, fisher_dPE_fd_half; NaN for the extrinsic rows). If theta +- h leaves the
  support, the second-order one-sided stencil over [theta, theta -+ 2h] is used ((-3 f0 + 4 f(h) - f(2h)) / 2h,
  scheme recorded).
  Extrinsic F_X, on the placed ROM central h+, hx (m16_rom_fd.fd_extrinsic_X, schemes of fisher()): psi, ra, sin dec
  reprojected (+-1e-3); t_c by a sub-sample FFT shift of h+ and hx (+-1e-4 s) before projection, since
  SignalInjector.inject rounds the start of the projected series to the sample (src/injection.py:86-88); phi_c
  (M16 amendment 2): -2 H[h] for h+ and for hx separately before projection (phic_derivative; a change of phi_c
  multiplies the positive frequencies of each polarization by exp(2i dphi), without mixing them); cos iota from the
  face-on ROM times the derivatives of the (2,2) factors (h+ ~ (1 + c^2)/2, hx ~ c), any cos i; ln d: -s.
  Extrinsic F_PE: m16_rom_fd.pe_extrinsic (same cos iota construction; phi_c: 2i h~ per polarization).
  Checks per row (stored, not gates): SNR of the ROM on the PE grid vs SNR of the S15 8 s segment (Tukey, time
  domain, as m13_11_run_pe), the (2,2) inclination factors vs the face-on ROM, and the orthogonality of the phi_c
  derivative to the central signal (fisher_phic_orthogonality_X: cos of the angle between d L/d phi_c and L, flat
  product over the 3 detectors; fisher_phic_orthogonality_PE: the same with the F_PE inner product); both should
  be ~0 and do not exclude rows.
  A row whose ROM cannot be generated or aligned is excluded with its reason.
  The projector applies the detector delays with sub-sample precision (LAL interpolation, see the M16 report);
  every projection checks that the start residual dropped by inject is the same in the three detectors.
  Rounding: the epoch of S15 (that of A) is not on the sample grid and inject rounds it, so the arrival time
  of L(s) is t_c + eps(theta), |eps| <= dt/2, a sawtooth in the intrinsic parameters. The 9 points and the
  intrinsic Fisher evaluations remove it: h+ and hx are delayed by eps_central - eps (Row.match_rounding) before
  projection, so they arrive as the central signal. point_rounding_residual_s keeps the original eps of each
  point, point_rounding_applied_s the delay applied (0 for the central one).

Output: --out-dir (must not exist) with row_<index:06d>.npz (compressed) and manifest.json; log in logs/m16/.
"""
from __future__ import annotations

import argparse
import dataclasses
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import platform
import sys
import time
import traceback

os.environ.setdefault("OMP_NUM_THREADS", "1")

import numpy as np
from scipy.signal import hilbert, stft
from scipy.signal.windows import tukey

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))
# Registered under its module name when run as a script, so that the lazy imports of m16_rom_fd reach this module.
sys.modules.setdefault("m16_make_signals", sys.modules[__name__])
import m16_common as mc  # noqa: E402
import m16_fisher as fs  # noqa: E402
import m16_rom_fd as rfd  # noqa: E402
import scripts.generate_m11_final_G1 as g1  # noqa: E402
from scripts.generate_m11_final_G1 import (DETECTORS, read_psd_intervals, require,  # noqa: E402
                                           resolve_cached_psd_files, sha256_file)
import scripts.m13.generate_m13_G3_whitening as g3  # noqa: E402
import scripts.m13.generate_m13_6_clean as g6  # noqa: E402
# Importing it sets the S15 band in m13_11 (f_lower 15 Hz, taper to 25 Hz).
import scripts.m13.m13_13_build_g3t as g3t  # noqa: E402
import scripts.m13.m13_11_build_rom_rows as rom  # noqa: E402
m11 = g3t.m11

FISHER_PARAMS = ["ln_chirp_mass", "q", "spin1z", "spin2z", "cos_iota", "psi", "ra", "sin_dec", "t_c", "phi_c",
                 "ln_distance"]
INTRINSIC = FISHER_PARAMS[:4]
INTRINSIC_STEP_FRAC = 0.25  # fisher() (S15); production derivatives use rom_fd with FISHER_C, FISHER_C_HALF
FISHER_METHOD = "rom_fd"
FISHER_C = 3e-4
FISHER_C_HALF = 1.5e-4
EXTRINSIC_STEPS = {"psi": 1e-3, "ra": 1e-3, "sin_dec": 1e-3, "t_c": 1e-4}  # phi_c: analytic (amendment 2)
COS_IOTA_REGEN = 0.05
MASS_RANGE = (5.0, 90.0)
SPIN_MAX = 1.0
POINT_KS = (2, 4)
POINT_NAMES = ["central"] + [f"mc{s}{k}" for k in POINT_KS for s in "+-"] + [f"chi{s}{k}" for k in POINT_KS for s in "+-"]
SIGMA_NAMES = ["chirp_mass", "chi_eff", "spin1z", "spin2z", "eta", "q"]
GCOH_N_REAL = 16
STFT_NPERSEG = 256
STFT_NOVERLAP = 128
GCOH_EXCLUDE_S = 0.02
VERSION_MODULES = ("numpy", "scipy", "pycbc", "lal", "lalsimulation", "h5py", "pandas")


class OutOfSupport(Exception):
    pass


def sha256_bytes(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def library_versions():
    out = {"python": platform.python_version()}
    for name in VERSION_MODULES:
        try:
            out[name] = str(__import__(name).__version__)
        except Exception as exc:  # recorded, never fatal
            out[name] = f"unavailable: {exc}"
    return out


def chirp_mass(m1, m2):
    return (m1 * m2) ** 0.6 / (m1 + m2) ** 0.2


def eta_of(m1, m2):
    return m1 * m2 / (m1 + m2) ** 2


def masses_from(ln_mc, eta):
    """(m1 >= m2) from ln Mc and eta; OutOfSupport if eta > 1/4."""
    if not 0.0 < eta <= 0.25:
        raise OutOfSupport(f"eta = {eta:.6g} outside (0, 1/4]")
    q = ((1.0 - 2.0 * eta) + np.sqrt(max(1.0 - 4.0 * eta, 0.0))) / (2.0 * eta)  # m1 / m2 >= 1
    m2 = np.exp(ln_mc) * (1.0 + q) ** 0.2 * q ** -0.6
    return float(q * m2), float(m2)


def masses_from_q(ln_mc, q):
    """(m1 >= m2) from ln Mc and q = m2/m1; OutOfSupport if q outside (0, 1]. m1 = Mc (1 + q)^(1/5) q^(-3/5)."""
    if not 0.0 < q <= 1.0:
        raise OutOfSupport(f"q = {q:.6g} outside (0, 1]")
    m1 = np.exp(ln_mc) * (1.0 + q) ** 0.2 * q ** -0.6
    return float(m1), float(q * m1)


def check_support(m1, m2, s1, s2):
    lo, hi = MASS_RANGE
    if not (lo <= m2 <= hi and lo <= m1 <= hi):
        raise OutOfSupport(f"component mass outside [{lo:g}, {hi:g}]: ({m1:.4f}, {m2:.4f})")
    if not (abs(s1) <= SPIN_MAX and abs(s2) <= SPIN_MAX):
        raise OutOfSupport(f"|chi| > {SPIN_MAX:g}: ({s1:.4f}, {s2:.4f})")


class Row:
    """Everything of one rebuilt row that the chain needs."""

    def __init__(self, index, row, cap, meta, opt_args, injector):
        self.index = int(index)
        self.params = cap.params
        self.t_geo = float(cap.geocentric_time)
        self.psds = cap.psds
        self.meta = meta
        self.opt_args = opt_args
        self.injector = injector
        self.processing_start = float(row["processing_start"])
        dt = g1.CONFIG.delta_t
        self.dt = float(dt)
        i0 = g1.CONFIG.processing_context_start_samples
        margin = int(round(rom.PE_MARGIN_S / dt))
        self.a8, self.b8 = i0 - margin, i0 + g1.CONFIG.length + margin
        require(self.a8 >= 0 and self.b8 <= g1.CONFIG.processing_length, "8 s segment outside the processing segment")
        n8 = self.b8 - self.a8
        # As m13_11_run_pe.build_model: tukey(n, 2 ramp / (n dt)).
        self.tukey8 = tukey(n8, 2.0 * rom.PE_TUKEY_RAMP_S / (n8 * dt))
        self.row = row
        self.eps0 = None  # rounding residual of the central signal (s)

    def waveform(self, m1, m2, s1, s2, **extra):
        """S15 aligned with A for these intrinsic parameters (other kwargs of A unchanged)."""
        check_support(m1, m2, s1, s2)
        kw = {**self.opt_args, "mass1": m1, "mass2": m2, "spin1z": s1, "spin2z": s2, **extra}
        hp, hc, align = m11._opt_click_free_aligned(kw)
        require(not g3t.align_abort(align["residual_rad"]),
                f"Row {self.index}: alignment residual {align['residual_rad']:.3g} rad")
        return hp, hc, align

    def arrival(self):
        """Arrival of the coalescence at each detector: (seconds from the start of the final 4 s window, index).

        t = t_c (geocentric) + Detector(d).time_delay_from_earth_center(ra, dec, t_c). Sample k of the window is at
        final_start + k dt, final_start = processing_start + processing_context_start_seconds
        (generate_m11_final_G1.py:310-313, m13_11_prepare_rows.final_start_of :634-636; the window is samples
        [i0, i0 + n) of the processing segment, m13_11_prepare_rows.py:661-666).
        """
        from pycbc.detector import Detector
        p = self.params
        rel = self.t_geo - m11.final_start_of(self.row)
        s = np.array([rel + float(Detector(ifo).time_delay_from_earth_center(p.ra, p.dec, self.t_geo))
                      for ifo in DETECTORS])
        idx = np.round(s / self.dt).astype(np.int64)
        require(np.all((idx >= 0) & (idx < g1.CONFIG.length)), f"Row {self.index}: arrival outside the window {idx}")
        return s, idx

    def project(self, hp, hc, params=None):
        """Projection and, per detector, the residual round(x) - x (s) that SignalInjector.inject drops.

        x = (start - processing_start) / dt as in src/injection.py:86-88. The residual must be the same in the
        three detectors: a detector delay carried by the epoch would make it differ and be rounded away.
        """
        params = self.params if params is None else params
        proj = g1.DETECTOR_PROJECTOR.project(h_plus=hp, h_cross=hc, parameters=params,
                                             geocentric_coalescence_time=self.t_geo)
        starts = np.array([float(proj.strains[ifo].start_time) for ifo in DETECTORS])
        x = (starts - self.processing_start) / self.dt
        eps = (np.round(x) - x) * self.dt
        require(np.ptp(eps) < 1e-2 * self.dt,
                f"Row {self.index}: start residuals differ between detectors ({eps} s): the projector carries a "
                "sub-sample delay in the epoch, which inject rounds (M16 blocker)")
        return proj, starts, eps

    def match_rounding(self, hp, hc):
        """Delay h+, hx by eps0 - eps (sub-sample FFT shift, epoch unchanged) so that, after the rounding of
        inject, the signal arrives as the central one. Used for the 9 points and the intrinsic Fisher evaluations."""
        _, _, eps = self.project(hp, hc)
        delta = float(self.eps0 - eps.mean())
        if delta == 0.0:
            return hp, hc, delta
        lag = -delta / self.dt
        return m11._advance(hp, lag, hp.start_time), m11._advance(hc, lag, hc.start_time), delta

    def chain(self, hp, hc, params=None):
        """Projection, G-EDGE, L(s) (3, 16384) and the tapered 8 s PE segment (3, 32768), both float64."""
        proj, starts, eps = self.project(hp, hc, params)
        strains, n_before = g3t.edge_taper(proj.strains, self.processing_start)
        L = m11.process_clean(strains, processing_start=self.processing_start, psds=self.psds,
                              injector=self.injector)
        zero = self.injector.build_zero_strain(start_time=self.processing_start, length=g1.CONFIG.processing_length)
        seg = np.stack([np.array(self.injector.inject(zero, strains[ifo]).strain.numpy()[self.a8:self.b8],
                                 dtype=np.float64) for ifo in DETECTORS])
        return dict(L=np.asarray(L, dtype=np.float64), seg8=seg * self.tukey8, n_before=n_before, starts=starts,
                    eps=eps)


# ---------------------------------------------------------------- Fisher


def intrinsic_eval(r, theta):
    ln_mc, q, s1, s2 = theta
    m1, m2 = masses_from_q(ln_mc, q)
    hp, hc, _ = r.waveform(m1, m2, s1, s2)
    hp, hc, _ = r.match_rounding(hp, hc)
    out = r.chain(hp, hc)
    return out["L"], out["seg8"]


def intrinsic_derivative(r, theta0, i, h, f0):
    """Centred difference; second-order one-sided over 2h if theta0 +- h leaves the support."""
    def at(step):
        th = np.array(theta0, dtype=np.float64)
        th[i] += step
        try:
            return intrinsic_eval(r, th)
        except OutOfSupport:
            return None

    plus, minus = at(h), at(-h)
    if plus is not None and minus is not None:
        return tuple((p - m) / (2.0 * h) for p, m in zip(plus, minus)), "central"
    require(plus is not None or minus is not None, f"Row {r.index}: {INTRINSIC[i]} +-h both outside the support")
    side = 1.0 if plus is not None else -1.0
    one = plus if plus is not None else minus
    two = at(2.0 * side * h)
    require(two is not None, f"Row {r.index}: {INTRINSIC[i]} one-sided 2h point outside the support")
    d = tuple(side * (-3.0 * a + 4.0 * b - c) / (2.0 * h) for a, b, c in zip(f0, one, two))
    return d, "one_sided_2nd_plus" if side > 0 else "one_sided_2nd_minus"


def rotate(hp, hc, angle):
    """(h+ - i hx) exp(-i angle): a rotation of the polarization basis (as psi), NOT a change of phi_c (M16
    amendment 2); kept only for m16_rom_fd.calibrate_rotation and m16_fd_diagnostic."""
    c, s = np.cos(angle), np.sin(angle)
    return hp * c - hc * s, hp * s + hc * c


def phic_derivative(ts):
    """d/dphi_c of one polarization (M16 amendment 2): -2 H[h], H = imag(scipy.signal.hilbert) of the whole series.

    For the (2,2) mode with aligned spins a change of phi_c multiplies the positive frequencies of h+ and of hx
    separately by exp(i alpha), alpha = 2 dphi. The series is zero-padded by its own length at both ends (as
    m16_rom_fd.delay pads before its FFT) so that the circular transform does not wrap inside it. Same grid and
    epoch as ts."""
    from pycbc.types import TimeSeries
    x = np.asarray(ts.numpy(), dtype=np.float64)
    n = x.size
    hx = np.imag(hilbert(np.pad(x, (n, n))))[n:2 * n]
    return TimeSeries(-2.0 * hx, delta_t=ts.delta_t, epoch=ts.start_time)


def fisher(r, central, hp, hc, sigma, cos_iota_dh=None):
    """fisher_dX (11,3,16384), fisher_dX_half, fisher_dPE (11,3,32768), steps and schemes.

    cos_iota_dh: optional (d h+/d cos i, d hx/d cos i) already on the grid of hp, hc (rom_fd path: face-on ROM times
    the derivatives of the (2,2) factors); None keeps the S15 construction below."""
    p = r.params
    m1, m2, s1, s2 = p.mass_1, p.mass_2, p.spin_1z, p.spin_2z
    mc0 = chirp_mass(m1, m2)
    theta0 = np.array([np.log(mc0), m2 / m1, s1, s2])
    # q + h > 1 or a component outside [5, 90] raises OutOfSupport: intrinsic_derivative then uses the one-sided
    # second-order stencil towards the allowed side.
    h_int = INTRINSIC_STEP_FRAC * np.array([sigma["chirp_mass"] / mc0, sigma["q"], sigma["spin1z"],
                                            sigma["spin2z"]])
    nP = len(FISHER_PARAMS)
    dX = np.full((nP,) + central["L"].shape, np.nan)
    dX_half = np.full_like(dX, np.nan)
    dPE = np.full((nP,) + central["seg8"].shape, np.nan)
    steps, steps_half = np.full(nP, np.nan), np.full(nP, np.nan)
    scheme, scheme_half = [""] * nP, [""] * nP
    f0 = (central["L"], central["seg8"])

    for i in range(len(INTRINSIC)):
        (dX[i], dPE[i]), scheme[i] = intrinsic_derivative(r, theta0, i, h_int[i], f0)
        (dX_half[i], _), scheme_half[i] = intrinsic_derivative(r, theta0, i, 0.5 * h_int[i], f0)
        steps[i], steps_half[i] = h_int[i], 0.5 * h_int[i]

    def centred(k, plus, minus, h, name):
        dX[k] = (plus["L"] - minus["L"]) / (2.0 * h)
        dPE[k] = (plus["seg8"] - minus["seg8"]) / (2.0 * h)
        steps[k], scheme[k] = h, name

    # cos iota: exact for the (2,2)-only model, the chain being linear (g6.check_linear_processing).
    k = FISHER_PARAMS.index("cos_iota")
    ci = float(np.cos(p.inclination))
    if cos_iota_dh is not None:
        dhp, dhc = cos_iota_dh
        scheme[k] = "analytic_faceon_rom_22_factors"
    elif abs(ci) >= COS_IOTA_REGEN:
        dhp, dhc = hp * (2.0 * ci / (1.0 + ci ** 2)), hc * (1.0 / ci)
        scheme[k] = "analytic_rescaling"
    else:
        hp0, hc0, _ = r.waveform(m1, m2, s1, s2, inclination=0.0)
        require(len(hp0) == len(hp) and float(hp0.start_time) == float(hp.start_time),
                f"Row {r.index}: face-on regeneration on another grid")
        dhp, dhc = hp0 * ci, hc0 * 1.0
        scheme[k] = "analytic_faceon_regenerated"
    d = r.chain(dhp, dhc)
    dX[k], dPE[k] = d["L"], d["seg8"]

    for name, field in (("psi", "polarization_angle"), ("ra", "ra")):
        k, h = FISHER_PARAMS.index(name), EXTRINSIC_STEPS[name]
        v = getattr(p, field)
        centred(k, r.chain(hp, hc, dataclasses.replace(p, **{field: v + h})),
                r.chain(hp, hc, dataclasses.replace(p, **{field: v - h})), h, "centred_reprojection")

    k, h = FISHER_PARAMS.index("sin_dec"), EXTRINSIC_STEPS["sin_dec"]
    sd = float(np.sin(p.dec))
    require(abs(sd) + h < 1.0, f"Row {r.index}: sin dec +- h outside [-1, 1]")
    centred(k, r.chain(hp, hc, dataclasses.replace(p, dec=float(np.arcsin(sd + h)))),
            r.chain(hp, hc, dataclasses.replace(p, dec=float(np.arcsin(sd - h)))), h, "centred_reprojection")

    # t_c: y(t) = x(t - dt_c), i.e. m11._advance with lag = -dt_c / dt, epoch unchanged.
    k, h = FISHER_PARAMS.index("t_c"), EXTRINSIC_STEPS["t_c"]
    shifted = {}
    for sgn in (1.0, -1.0):
        lag = -sgn * h / r.dt
        shifted[sgn] = r.chain(m11._advance(hp, lag, hp.start_time), m11._advance(hc, lag, hc.start_time))
    centred(k, shifted[1.0], shifted[-1.0], h, "centred_subsample_fft_shift")

    # phi_c (amendment 2): -2 H[h] per polarization before projection; the chain is linear (as for cos iota).
    k = FISHER_PARAMS.index("phi_c")
    d = r.chain(phic_derivative(hp), phic_derivative(hc))
    dX[k], dPE[k], scheme[k] = d["L"], d["seg8"], "analytic_minus_2_hilbert_per_polarization"

    k = FISHER_PARAMS.index("ln_distance")
    dX[k], dPE[k], scheme[k] = -central["L"], -central["seg8"], "analytic_minus_s"
    return dict(fisher_params=np.array(FISHER_PARAMS), fisher_dX=dX, fisher_dX_half=dX_half, fisher_dPE=dPE,
                fisher_step=steps, fisher_step_half=steps_half, fisher_scheme=np.array(scheme),
                fisher_scheme_half=np.array(scheme_half), theta0_intrinsic=theta0)


def rom_fd_fisher(r, central, hp, hc, sigma, psd8, f8, df8, band):
    """rom_fd Fisher derivatives (see the module docstring): fisher_dX, fisher_dX_half, fisher_dPE_fd,
    fisher_dPE_fd_half, fisher_central_X, steps, schemes and the rom_fd checks of the row.

    central: S15 central (Row.chain dict), used only for the S15 SNR on the PE grid; hp, hc (its h+, hx) are no
    longer used (they calibrated the rotation sign, removed by M16 amendment 2). Any failure of the ROM raises (the
    row is excluded by main)."""
    p = r.params
    mc0 = chirp_mass(p.mass_1, p.mass_2)
    theta0 = np.array([np.log(mc0), p.mass_2 / p.mass_1, p.spin_1z, p.spin_2z])
    base = np.array([sigma["chirp_mass"] / mc0, sigma["q"], sigma["spin1z"], sigma["spin2z"]])
    nI, nP = len(INTRINSIC), len(FISHER_PARAMS)

    rom_hp, _, ralign = rom.align_rom(r.opt_args)
    tau15, T_long = rfd.long_grid(mc0)
    gen_long = rfd.RomFD(r, ralign["coa_phase_shift_rad"], 1.0 / T_long, int(round(rfd.FD_F_FINAL * T_long)) + 1)
    gen_pe = rfd.RomFD(r, ralign["coa_phase_shift_rad"], df8, psd8.shape[1])
    c_long = gen_long(r, theta0)
    place = rfd.FDPlacer(gen_long, r.dt, float(rom_hp.start_time), float(ralign["time_shift_s"]))
    hp_c, hc_c = place(*c_long)
    central_fd = r.chain(hp_c, hc_c)

    ext_X, ext_X_schemes = rfd.fd_extrinsic_X(r, hp_c, hc_c, central_fd, sigma, gen_long, place)

    c_pe = gen_pe(r, theta0)
    resp = rfd.PEResponse(f8, p, r.t_geo)
    snr_rom = float(np.sqrt(rfd.fisher_fd(resp(*c_pe)[None], psd8, f8, df8, band)[0, 0]))
    snr_s15 = float(np.sqrt(fs.fisher_pe(central["seg8"][None], psd8, f8, df8, r.dt, band)[0, 0]))
    ext_pe, incl_check = rfd.pe_extrinsic(gen_pe, resp, *c_pe, p)

    # Amendment 2 check (stored, not a gate): cos of the angle between d s/d phi_c and s; should be ~0.
    k_phi = FISHER_PARAMS.index("phi_c") - nI
    dphi_X, L_c = ext_X[k_phi], central_fd["L"]
    orth_X = float(np.sum(dphi_X * L_c) / np.sqrt(np.sum(dphi_X ** 2) * np.sum(L_c ** 2)))
    M_phi = rfd.fisher_fd(np.stack([ext_pe[k_phi], resp(*c_pe)]), psd8, f8, df8, band)
    orth_PE = float(M_phi[0, 1] / np.sqrt(M_phi[0, 0] * M_phi[1, 1]))

    def intrinsic(c):
        DX = np.full((nI,) + central_fd["L"].shape, np.nan)
        DP = np.full((nI, len(DETECTORS), psd8.shape[1]), np.nan, dtype=np.complex128)
        sx, sp = [""] * nI, [""] * nI
        for i in range(nI):
            h = c * base[i]
            with rfd.patched("intrinsic_eval", gen_long):
                (dHp, dHc), sx[i] = intrinsic_derivative(r, theta0, i, h, c_long)
            DX[i] = r.chain(*place(dHp, dHc))["L"]
            with rfd.patched("intrinsic_eval", gen_pe):
                (dHp, dHc), sp[i] = intrinsic_derivative(r, theta0, i, h, c_pe)
            DP[i] = resp(dHp, dHc)
        return DX, DP, sx, sp

    DX, DP, sx, sp = intrinsic(FISHER_C)
    DXh, DPh, sxh, sph = intrinsic(FISHER_C_HALF)
    nan_x = np.full((nP - nI,) + DX.shape[1:], np.nan)
    nan_pe = np.full((nP - nI,) + DP.shape[1:], np.nan, dtype=np.complex128)
    steps_x = np.array([FISHER_C * b for b in base] + [EXTRINSIC_STEPS.get(n, np.nan) for n in FISHER_PARAMS[nI:]])
    steps_pe = np.array([FISHER_C * b for b in base]
                        + [rfd.FD_EXT_STEP if n in ("cos_iota", "psi", "ra", "sin_dec") else np.nan
                           for n in FISHER_PARAMS[nI:]])
    return dict(
        fisher_params=np.array(FISHER_PARAMS), fisher_method=np.array(FISHER_METHOD), fisher_c=FISHER_C,
        fisher_c_half=FISHER_C_HALF, theta0_intrinsic=theta0,
        fisher_dX=np.concatenate([DX, ext_X]), fisher_dX_half=np.concatenate([DXh, nan_x]),
        fisher_dPE_fd=np.concatenate([DP, ext_pe]), fisher_dPE_fd_half=np.concatenate([DPh, nan_pe]),
        fisher_central_X=central_fd["L"], fisher_pe_fd_f_hz=np.asarray(f8, dtype=np.float64),
        fisher_pe_fd_delta_f=float(df8), fisher_pe_fd_band_hz=np.array(band, dtype=np.float64),
        fisher_step=steps_x, fisher_step_half=np.concatenate([FISHER_C_HALF * base, np.full(nP - nI, np.nan)]),
        fisher_step_pe_fd=steps_pe,
        fisher_scheme=np.array(sx + ext_X_schemes), fisher_scheme_half=np.array(sxh + [""] * (nP - nI)),
        fisher_scheme_pe_fd=np.array(sp + rfd.PE_EXTRINSIC_SCHEMES),
        fisher_scheme_pe_fd_half=np.array(sph + [""] * (nP - nI)),
        rom_fd_snr_opt_PE_rom=snr_rom, rom_fd_snr_opt_PE_s15=snr_s15, rom_fd_snr_PE_ratio=snr_rom / snr_s15,
        rom_fd_snr_PE_ok=bool(abs(snr_rom / snr_s15 - 1.0) <= rfd.FD_PE_SNR_RTOL),
        rom_fd_inclination_factor_check_rel_l2=incl_check, fisher_phic_orthogonality_X=orth_X,
        fisher_phic_orthogonality_PE=orth_PE, rom_fd_T_long_s=T_long, rom_fd_tau15_newtonian_s=tau15,
        rom_align_time_shift_s=float(ralign["time_shift_s"]),
        rom_align_coa_phase_shift_rad=float(ralign["coa_phase_shift_rad"]))


# ---------------------------------------------------------------- conditions and G-COH


def transform(condition, L, anchor):
    n = L.shape[-1]
    if condition == "full":
        return L
    if condition in mc.AF_BANDS:
        return mc.apply_lowpass(L, mc.lowpass_weights(n, mc.FS, *mc.AF_BANDS[condition]))
    if condition in mc.TEMP_KEEP_S:
        return L * mc.temporal_window(n, mc.FS, anchor, mc.TEMP_KEEP_S[condition])
    raise ValueError(condition)


def stft_abs(x):
    # boundary=None, padded=False: frame m covers samples [m * hop, m * hop + nperseg).
    _, _, Z = stft(x, fs=mc.FS, nperseg=STFT_NPERSEG, noverlap=STFT_NOVERLAP, boundary=None, padded=False, axis=-1)
    return np.abs(Z)


def gcoh(L, himag, anchor, row_index):
    n, hop = L.shape[-1], STFT_NPERSEG - STFT_NOVERLAP
    S0 = stft_abs(L)
    n_frames = S0.shape[-1]
    starts = np.arange(n_frames) * hop
    ex = GCOH_EXCLUDE_S * mc.FS
    snr, spec, n_seg, kept = [], [], [], []
    for cond in mc.COH_CONDITIONS:
        seg_s = mc.COH_SEG_S[cond]
        weights = mc.coh_segment_weights(n, mc.FS, anchor, seg_s)
        bounds = mc.coh_boundaries(n, mc.FS, anchor, seg_s)
        # A frame is kept if its support does not touch [b - 20 ms, b + 20 ms] for any boundary of the detector.
        keep = np.ones((len(DETECTORS), n_frames), dtype=bool)
        for d, bd in enumerate(bounds):
            for b in bd:
                keep[d] &= (starts + STFT_NPERSEG - 1 < b - ex) | (starts > b + ex)
        norm0 = np.linalg.norm(L, axis=-1)
        snr_c, spec_c = np.full((GCOH_N_REAL, len(DETECTORS)), np.nan), np.full((GCOH_N_REAL, len(DETECTORS)), np.nan)
        for j in range(GCOH_N_REAL):
            phi = mc.coh_phase(weights, mc.coh_alphas(row_index, j, len(weights)))
            y = mc.apply_coh(L, himag, phi)
            snr_c[j] = np.linalg.norm(y, axis=-1) / norm0 - 1.0
            Sy = stft_abs(y)
            for d in range(len(DETECTORS)):
                if keep[d].any():
                    ref = S0[d][:, keep[d]]
                    spec_c[j, d] = np.linalg.norm(Sy[d][:, keep[d]] - ref) / np.linalg.norm(ref)
        snr.append(snr_c)
        spec.append(spec_c)
        n_seg.append(len(weights))
        kept.append(keep.sum(axis=1))
    snr, spec = np.array(snr), np.array(spec)
    return dict(gcoh_conditions=np.array(mc.COH_CONDITIONS), gcoh_snr_rel_change=snr, gcoh_stft_rel_l2=spec,
                gcoh_snr_rel_change_median=np.median(snr, axis=1), gcoh_stft_rel_l2_median=np.median(spec, axis=1),
                gcoh_n_segments=np.array(n_seg), gcoh_n_frames_kept=np.array(kept), gcoh_n_frames=int(n_frames))


# ---------------------------------------------------------------- one row


def load_npz(path):
    with np.load(path, allow_pickle=False) as a:
        return {k: a[k] for k in a.files}


def sigma_post(pe):
    q = np.asarray(pe["posterior_q"], dtype=np.float64)
    eta = q / (1.0 + q) ** 2
    # The PE samples q = m1/m2 >= 1 (QfromUniformMass1Mass2, q in (1, hi/lo)); the Fisher uses q = m2/m1 <= 1.
    if np.all(q >= 1.0):
        q_small = 1.0 / q
    else:
        require(np.all(q <= 1.0), "posterior_q mixes q >= 1 and q <= 1")
        q_small = q
    s = dict(chirp_mass=np.std(pe["posterior_chirp_mass"]), chi_eff=np.std(pe["posterior_chi_eff"]),
             spin1z=np.std(pe["posterior_spin1z"]), spin2z=np.std(pe["posterior_spin2z"]), eta=np.std(eta),
             q=np.std(q_small))
    s = {k: float(v) for k, v in s.items()}
    require(all(np.isfinite(v) and v > 0 for v in s.values()), f"Invalid sigma_post {s}")
    return s


def check_against_rows(r, rows_npz, psd8):
    p, v = r.params, {k[len("param_"):]: rows_npz[k].item() for k in rows_npz if k.startswith("param_")}
    pairs = dict(mass_1=p.mass_1, mass_2=p.mass_2, spin_1z=p.spin_1z, spin_2z=p.spin_2z, inclination=p.inclination,
                 ra=p.ra, dec=p.dec, polarization_angle=p.polarization_angle, distance=p.distance,
                 geocentric_time=r.t_geo)
    for k, x in pairs.items():
        require(np.isclose(v[k], x, rtol=1e-12, atol=0.0), f"Row {r.index}: param_{k} {v[k]!r} != rebuilt {x!r}")
    if "psd_8s" in rows_npz:
        require(rows_npz["psd_8s"].shape == psd8.shape and np.allclose(rows_npz["psd_8s"], psd8, rtol=1e-10, atol=0.0),
                f"Row {r.index}: psd8 differs from psd_8s of --rows-dir")


def points(r, sigma):
    """(name, m1, m2, s1, s2, delta_mc, delta_chi) of the 9 points."""
    p = r.params
    mc0 = chirp_mass(p.mass_1, p.mass_2)
    out = [("central", p.mass_1, p.mass_2, p.spin_1z, p.spin_2z, 0.0, 0.0)]
    for k in POINT_KS:
        for sgn in (1.0, -1.0):
            dm = sgn * k * sigma["chirp_mass"]
            f = (mc0 + dm) / mc0  # q fixed: both masses scale with Mc
            out.append((f"mc{'+' if sgn > 0 else '-'}{k}", p.mass_1 * f, p.mass_2 * f, p.spin_1z, p.spin_2z, dm, 0.0))
    for k in POINT_KS:
        for sgn in (1.0, -1.0):
            dc = sgn * k * sigma["chi_eff"]  # same shift of both spins = same shift of chi_eff
            out.append((f"chi{'+' if sgn > 0 else '-'}{k}", p.mass_1, p.mass_2, p.spin_1z + dc, p.spin_2z + dc, 0.0, dc))
    require([o[0] for o in out] == POINT_NAMES, "Point order")
    return out


def central_signal(r):
    """S15 central of the row (the point "central" of points()): (hp, hc, align, Row.chain dict). Sets r.eps0, the
    rounding residual that Row.match_rounding then imposes on every other intrinsic point."""
    p = r.params
    hp, hc, align = r.waveform(p.mass_1, p.mass_2, p.spin_1z, p.spin_2z)
    central = r.chain(hp, hc)
    r.eps0 = float(central["eps"].mean())
    return hp, hc, align, central


def process_row(r, rows_npz, pe, tau30):
    sigma = sigma_post(pe)
    n = g1.CONFIG.length
    nP, nC = len(POINT_NAMES), len(mc.NON_COH_CONDITIONS)
    psd8 = np.stack([rom.psd_at_resolution(r.psds[ifo], 1.0 / ((r.b8 - r.a8) * r.dt), (r.b8 - r.a8) // 2 + 1).numpy()
                     for ifo in DETECTORS]).astype(np.float64)
    check_against_rows(r, rows_npz, psd8)

    pts = points(r, sigma)
    hp, hc, align, central = central_signal(r)
    t_peak = mc.peak_time_index(central["L"])  # diagnostic only
    t_arrival_s, anchor = r.arrival()
    applicable = np.array([mc.condition_applicable(c, tau30) for c in mc.NON_COH_CONDITIONS])

    net = np.zeros((nP, nC, len(DETECTORS), n), dtype=np.float32)
    mask = np.zeros((nP, nC), dtype=bool)
    himag_all = np.zeros((nP, len(DETECTORS), n), dtype=np.float32)
    available = np.zeros(nP, dtype=bool)
    eps_pts = np.full(nP, np.nan)
    shift_pts = np.full(nP, np.nan)
    reason = [""] * nP
    for i, (name, m1, m2, s1, s2, _, _) in enumerate(pts):
        if i == 0:
            out, delta = central, 0.0
        else:
            try:
                hp_i, hc_i, _ = r.waveform(m1, m2, s1, s2)
                hp_i, hc_i, delta = r.match_rounding(hp_i, hc_i)
                # The shift leaves the epoch unchanged, so out["eps"] is the original residual of the point.
                out = r.chain(hp_i, hc_i)
            except OutOfSupport as exc:
                reason[i] = f"out_of_support: {exc}"
                continue
            except Exception as exc:  # generation or alignment failure of a perturbed point: flagged, not fatal
                reason[i] = f"generation_failed: {type(exc).__name__}: {exc}"
                continue
        L = out["L"]
        available[i] = True
        eps_pts[i] = float(out["eps"].mean())
        shift_pts[i] = delta
        himag_all[i] = np.imag(hilbert(L, axis=-1))
        for c, cond in enumerate(mc.NON_COH_CONDITIONS):
            if applicable[c]:
                net[i, c] = transform(cond, L, anchor)
                mask[i, c] = True

    gc = gcoh(central["L"], np.imag(hilbert(central["L"], axis=-1)), anchor, r.index)
    fi = rom_fd_fisher(r, central, hp, hc, sigma, psd8, np.arange(psd8.shape[1]) / ((r.b8 - r.a8) * r.dt),
                       1.0 / ((r.b8 - r.a8) * r.dt), tuple(float(x) for x in m11.BAND_HZ))
    p = r.params
    theta_true = np.array([np.log(chirp_mass(p.mass_1, p.mass_2)), p.mass_2 / p.mass_1, p.spin_1z, p.spin_2z,
                           np.cos(p.inclination), p.polarization_angle, p.ra, np.sin(p.dec), r.t_geo,
                           float(m11.PYCBC_DEFAULTS["coa_phase"]), np.log(p.distance)])
    arrays = dict(
        row_index=r.index, detectors=np.array(DETECTORS), conditions=np.array(mc.CONDITIONS),
        net_conditions=np.array(mc.NON_COH_CONDITIONS), net_signals=net, net_mask=mask,
        condition_applicable=applicable, net_hilbert_imag=himag_all,
        point_names=np.array(POINT_NAMES), point_available=available, point_missing_reason=np.array(reason),
        point_params=np.array([o[1:5] for o in pts], dtype=np.float64),
        point_params_names=np.array(["mass_1", "mass_2", "spin_1z", "spin_2z"]),
        point_delta_chirp_mass=np.array([o[5] for o in pts]), point_delta_chi=np.array([o[6] for o in pts]),
        point_rounding_residual_s=eps_pts, point_rounding_applied_s=shift_pts,
        t_arrival_idx=anchor, t_arrival_s_in_window=t_arrival_s, t_peak_idx=t_peak, tau30=float(tau30), theta_true=theta_true,
        sigma_post=np.array([sigma[k] for k in SIGMA_NAMES]), sigma_post_names=np.array(SIGMA_NAMES),
        central_edge_samples=np.array([central["n_before"][ifo] for ifo in DETECTORS]),
        central_projected_start=central["starts"], central_align_residual_rad=float(align["residual_rad"]),
        central_align_coa_phase_shift_rad=float(align["coa_phase_shift_rad"]),
        central_align_time_shift_s=float(align["time_shift_s"]),
        psd8=psd8, psd_delta_f_8s=1.0 / ((r.b8 - r.a8) * r.dt),
        f8=np.arange(psd8.shape[1]) / ((r.b8 - r.a8) * r.dt), delta_t=r.dt,
        epoch_8s=np.full(len(DETECTORS), m11.final_start_of(r.row) - rom.PE_MARGIN_S),
        pe_tukey_ramp_s=float(rom.PE_TUKEY_RAMP_S), f_lower=m11.BAND_HZ[0], f_upper=m11.BAND_HZ[1],
        **gc, **fi)
    for k in ("fisher_dX", "fisher_dX_half", "fisher_dPE_fd", "fisher_dPE_fd_half", "fisher_central_X"):
        rows_ok = np.isfinite(arrays[k]).all(axis=(-2, -1)) if arrays[k].ndim == 3 else [np.isfinite(arrays[k]).all()]
        require(np.all(rows_ok[:len(INTRINSIC)]) and (k.endswith("_half") or np.all(rows_ok)),
                f"Row {r.index}: non-finite {k}")
    summary = dict(row_index=r.index, tau30_s=float(tau30), sigma_post=sigma, t_arrival_idx=anchor.tolist(),
                   t_arrival_s_in_window=t_arrival_s.tolist(), t_peak_idx=t_peak.tolist(),
                   points_available=available.tolist(), point_missing_reason=reason,
                   condition_applicable=dict(zip(mc.NON_COH_CONDITIONS, applicable.tolist())),
                   fisher_scheme=dict(zip(FISHER_PARAMS, fi["fisher_scheme"].tolist())),
                   fisher_scheme_half=dict(zip(INTRINSIC, fi["fisher_scheme_half"][:len(INTRINSIC)].tolist())),
                   gcoh_snr_rel_change_median=gc["gcoh_snr_rel_change_median"].tolist(),
                   gcoh_stft_rel_l2_median=gc["gcoh_stft_rel_l2_median"].tolist(),
                   central_edge=bool(arrays["central_edge_samples"].max() > 0),
                   central_align_residual_rad=float(align["residual_rad"]),
                   fisher_method=FISHER_METHOD, fisher_c=FISHER_C, fisher_c_half=FISHER_C_HALF,
                   rom_fd_snr_PE_ratio=float(fi["rom_fd_snr_PE_ratio"]), rom_fd_snr_PE_ok=bool(fi["rom_fd_snr_PE_ok"]),
                   rom_fd_inclination_factor_check_rel_l2=float(fi["rom_fd_inclination_factor_check_rel_l2"]),
                   fisher_phic_orthogonality_X=float(fi["fisher_phic_orthogonality_X"]),
                   fisher_phic_orthogonality_PE=float(fi["fisher_phic_orthogonality_PE"]))
    return arrays, summary


# ---------------------------------------------------------------- main


def read_rows_file(path):
    out = []
    for line in Path(path).read_text().splitlines():
        line = line.split("#", 1)[0].strip()
        if line:
            out.append(int(line))
    require(out and len(set(out)) == len(out), f"{path}: empty or repeated row indices")
    return out


def setup_g3(args, mode="m16_make_signals"):
    """Fixed G3 setup, as m13_13_build_g3t / m13_11_build_rom_rows (no version override): g6.setup(args).

    Sets args.config, args.manifest, args.allow_version_mismatch and args.mode (only recorded by g6 attrs_for);
    args.data_root is read by g6.setup."""
    args.config, args.manifest, args.allow_version_mismatch = m11.DEFAULT_CONFIG, None, False
    args.mode = mode
    out = g6.setup(args)
    require(abs(g1.CONFIG.delta_t - 1.0 / mc.FS) < 1e-12 and g1.CONFIG.length == mc.N_SAMPLES,
            "Sampling differs from the G3 one")
    require(m11.CLICK_F_LOWER == g3t.S15_F_LOWER and m11.CLICK_TAPER_END_HZ == g3t.S15_TAPER_END_HZ,
            "S15 band not set")
    return out


def row_contexts(frame, psd_files):
    """(index, row, long_strains, psd_cache, injector) per row of frame, grouped by block_id (sorted).

    long_strains are read for the first row of each block of frame, and psd_cache and injector are shared by the
    rows of a block: a row is rebuilt as in M16 only if frame holds the same rows (same --rows-file)."""
    for _, block_rows in frame.groupby("block_id", sort=True):
        long_strains = read_psd_intervals(block_rows.iloc[0], psd_files)
        psd_cache = {}
        # inject/build_zero_strain never draw from rng; it is set only to make that explicit.
        injector = g1.SignalInjector(config=g1.CONFIG, rng=np.random.default_rng(0))
        for index, row in block_rows.iterrows():
            yield index, row, long_strains, psd_cache, injector


def build_row(index, row, long_strains, psd_cache, injector):
    """Row of one manifest row: g6.RowCapture + m11.capture_row, checking the waveform kwargs of A. r.eps0 is
    still None: central_signal(r) sets it."""
    with g6.RowCapture(keep_noise=False):
        _, meta, cap, opt_args = m11.capture_row(row, long_strains=long_strains, psd_cache=psd_cache)
    for key, val in (("mass1", cap.params.mass_1), ("mass2", cap.params.mass_2),
                     ("spin1z", cap.params.spin_1z), ("spin2z", cap.params.spin_2z)):
        require(key in opt_args and float(opt_args[key]) == float(val),
                f"Row {index}: waveform kwarg {key} differs from the parameters")
    return Row(index, row, cap, meta, opt_args, injector)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--rows-dir", type=Path, required=True, help="rom_rows_<UTC> of m13_11_build_rom_rows")
    parser.add_argument("--rows-file", type=Path, required=True, help="One row index per line")
    parser.add_argument("--pe-dir", type=Path, required=True, help="Directory with row_<index:06d>.npz of the PE")
    parser.add_argument("--out-dir", type=Path, required=True, help="Must not exist; created")
    parser.add_argument("--data-root", type=Path, help="Default: CBC_PE_DATA_ROOT (src.paths.resolve_data_root)")
    args = parser.parse_args()
    require(not args.out_dir.exists(), f"--out-dir exists: {args.out_dir}")
    row_ids = read_rows_file(args.rows_file)
    rows_npz_paths = {i: args.rows_dir / f"row_{i:06d}.npz" for i in row_ids}
    pe_paths = {i: args.pe_dir / f"row_{i:06d}.npz" for i in row_ids}
    missing = [str(p) for p in list(rows_npz_paths.values()) + list(pe_paths.values()) if not p.exists()]
    require(not missing, f"Missing inputs: {missing}")

    root, spec_g1, df, trainio, _, attrs_for = setup_g3(args)
    for i in row_ids:
        require(str(df.loc[i, "split"]) == "val", f"Row {i} is not a val row")

    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    log_path = PROJECT_ROOT / "logs" / "m16" / f"m16_make_signals_{stamp}.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    log_f = log_path.open("x")

    def log(msg):
        print(msg, flush=True)
        log_f.write(msg + "\n")
        log_f.flush()

    args.out_dir.mkdir(parents=True, exist_ok=False)
    log(f"M16 signals: {len(row_ids)} rows -> {args.out_dir}; data root {root}")

    frame = g3.adjust_processing_windows(df.loc[row_ids], spec_g1)
    psd_files, raw_psd_files = resolve_cached_psd_files(root, frame)
    versions = library_versions()
    scripts_sha = {str(Path(m.__file__).resolve().relative_to(PROJECT_ROOT)): sha256_file(m.__file__)
                   for m in (sys.modules[__name__], mc, fs, rfd, g1, g3, g6, g3t, m11, rom)}
    records, failures = [], []
    # PSD key of each row, as g6 (psd_key = str(block_id)); read by m16_make_noise.
    psd_keys = frame.block_id.astype(str)
    t_all = time.perf_counter()
    for index, row, long_strains, psd_cache, injector in row_contexts(frame, psd_files):
        t0 = time.perf_counter()
        try:
            r = build_row(index, row, long_strains, psd_cache, injector)
            tau30 = mc.tau30_newtonian(float(row["chirp_mass"]))
            rows_npz, pe = load_npz(rows_npz_paths[int(index)]), load_npz(pe_paths[int(index)])
            mc_true = chirp_mass(r.params.mass_1, r.params.mass_2)
            if "truth_mchirp" in pe:
                require(np.isclose(pe["truth_mchirp"].item(), mc_true, rtol=1e-9),
                        f"Row {index}: truth_mchirp of the PE differs from the rebuilt chirp mass")
            arrays, summary = process_row(r, rows_npz, pe, tau30)
            inputs = {"rows_npz": sha256_bytes(rows_npz_paths[int(index)]),
                      "pe_npz": sha256_bytes(pe_paths[int(index)])}
            arrays.update(library_versions_json=json.dumps(versions, sort_keys=True),
                          input_sha256_json=json.dumps(inputs, sort_keys=True),
                          psd_key=np.array(psd_keys.loc[index]))
            out = args.out_dir / f"row_{int(index):06d}.npz"
            with out.open("xb") as f:
                np.savez_compressed(f, **arrays)
            dt_row = time.perf_counter() - t0
            summary.update(time_s=dt_row, input_sha256=inputs, file=out.name, psd_key=str(psd_keys.loc[index]))
            records.append(summary)
            log(f"row {index}: {dt_row:.1f} s; tau30 {tau30:.3f} s; points {int(arrays['point_available'].sum())}"
                f"/{len(POINT_NAMES)}; t_arrival {arrays['t_arrival_idx'].tolist()} (t_peak {arrays['t_peak_idx'].tolist()}); G-COH median dSNR "
                f"{np.round(arrays['gcoh_snr_rel_change_median'], 4).tolist()}, |STFT| "
                f"{np.round(arrays['gcoh_stft_rel_l2_median'], 4).tolist()}; phi_c orthogonality X "
                f"{summary['fisher_phic_orthogonality_X']:.2e}, PE {summary['fisher_phic_orthogonality_PE']:.2e}; "
                f"fisher {summary['fisher_scheme']}")
        except Exception as exc:
            failures.append(dict(row_index=int(index), error=f"{type(exc).__name__}: {exc}",
                                 traceback=traceback.format_exc()))
            log(f"row {index} EXCLUDED after {time.perf_counter() - t0:.1f} s: {type(exc).__name__}: {exc}")

    provenance = {k: (v if isinstance(v, (str, int, float, bool)) else str(v))
                  for k, v in attrs_for(len(row_ids), {"selection_policy": "m16_rows_file"}).items()}
    with (args.out_dir / "manifest.json").open("x") as f:
        json.dump(dict(
            created_utc=stamp, args={k: str(v) for k, v in vars(args).items()}, row_ids=row_ids,
            rows_file_sha256=sha256_bytes(args.rows_file), library_versions=versions, scripts_sha256=scripts_sha,
            raw_psd_files=raw_psd_files, provenance=provenance, log=str(log_path),
            chain="S15 aligned (m11._opt_click_free_aligned) -> DETECTOR_PROJECTOR.project -> g3t.edge_taper -> "
                  "m11.process_clean; float32 L(s), no z-score",
            conditions=mc.CONDITIONS, net_conditions=mc.NON_COH_CONDITIONS, af_bands_hz=mc.AF_BANDS,
            temp_keep_s=mc.TEMP_KEEP_S, temp_min_tau30_s=mc.TEMP_MIN_TAU30_S, coh_seg_s=mc.COH_SEG_S,
            coh_seed=f"SeedSequence([row_index, {mc.COH_SEED_TAG}, j])", gcoh=dict(
                n_realizations=GCOH_N_REAL, stft_nperseg=STFT_NPERSEG, stft_noverlap=STFT_NOVERLAP, window="hann",
                exclude_s=GCOH_EXCLUDE_S, exclusion="frames whose support touches [b - 20 ms, b + 20 ms]"),
            points=dict(names=POINT_NAMES, ks=list(POINT_KS), mass_range=list(MASS_RANGE), spin_max=SPIN_MAX),
            fisher=dict(params=FISHER_PARAMS, method=FISHER_METHOD, c=FISHER_C, c_half=FISHER_C_HALF,
                        extrinsic_steps_X=EXTRINSIC_STEPS, extrinsic_step_PE=rfd.FD_EXT_STEP,
                        cos_iota_regen_below=COS_IOTA_REGEN, phi_c_convention="amendment 2: positive frequencies of h+ and of hx"
                        " separately times exp(2i dphi); X: -2 H[h] per polarization before projection; PE: 2i h~",
                        phi_c_orthogonality="fisher_phic_orthogonality_X (flat, 3 detectors), _PE (F_PE inner product);"
                        " stored, not a gate",
                        t_c="sub-sample FFT shift of h+, hx (m11._advance), projection epoch unchanged",
                        rom="SEOBNRv4_ROM get_fd_waveform, f_lower rom.ROM_F_LOWER, f_final 2048 Hz, coa_phase of "
                            "rom.align_rom",
                        pe_grid="f8, delta_f = psd_delta_f_8s, band f_lower..f_upper, no Tukey",
                        pe_snr_rtol=rfd.FD_PE_SNR_RTOL),
            rows=records, excluded_rows=[f["row_index"] for f in failures], failures=failures, wall_s=time.perf_counter() - t_all), f, indent=2)
    log(f"Done: {len(records)} rows, {len(failures)} excluded; manifest {args.out_dir / 'manifest.json'}")
    log_f.close()
    if failures:
        print(f"Excluded rows ({len(failures)}): " + ", ".join(f"{f['row_index']} ({f['error']})" for f in failures),
              file=sys.stderr, flush=True)
        sys.exit(2)


if __name__ == "__main__":
    main()
