"""M16: rom_fd pieces shared by m16_make_signals, m16_fisher and m16_fd_diagnostic. Local only.

Moved from m16_fd_diagnostic.py without changing their logic (see its docstring, mode rom_fd):
  RomFD          SEOBNRv4_ROM (h+~, hx~) on a fixed frequency grid (get_fd_waveform, kwargs of rom.rom_make, coa_phase of
                 the aligned ROM central); also an intrinsic_eval replacement.
  FDPlacer       long-grid (h+~, hx~) -> time series placed as align_rom places the ROM central, for Row.chain.
  PEResponse     h_d~ = (F+ h+~ + Fx hx~) exp(-2 pi i f dt_d) on the PE grid.
  fisher_fd      4 df sum_band Re[a~ b~*] / S over detectors (PE grid, no Tukey).
  pe_extrinsic   the 7 extrinsic F_PE derivatives and the (2,2) inclination-factor check.
  fd_extrinsic_X the 7 extrinsic F_X derivatives on the ROM central (schemes of m16_make_signals.fisher).
  iterative_match, best_shift, cross_spectrum, norm_overlap, delay: the iterative (tau, alpha) fit.
  lindblom_delta ||Delta|| in noise units = rel L2 (after the fit) x SNR_X.
  calibrate_rotation  sign of the (h+, hx) rotation; used only by m16_fd_diagnostic (M16 amendment 2: the
                 rotation mixes h+ and hx, it is not a change of phi_c, and is not in the production path).

Top level imports numpy only, so that m16_fisher (numpy + scipy) can import the fit and fisher_fd; m16_make_signals
(pycbc, project G3 modules) and m16_fisher are imported lazily inside the functions that need them.
"""
from __future__ import annotations

from contextlib import contextmanager

import numpy as np

FD_F_FINAL = 2048.0
FD_LONG_MARGIN_S = 8.0
FD_TIME_PAD_S = 1.0       # integer number of samples at 4096 Hz
FD_EXT_STEP = 1e-4        # psi, ra, sin dec, cos iota (F_PE)
FD_CHECK_DELTA_MAX = 1.0  # Lindblom: ||Delta|| in noise units = fitted rel L2 x SNR_opt(X)
FD_PE_SNR_RTOL = 0.01     # SNR of F_PE (ROM, no Tukey) vs S15 (time domain, Tukey)
MATCH_MAX_ITER = 5
MATCH_TOL_TAU_SAMPLES = 1e-3
MATCH_TOL_ALPHA_RAD = 1e-3
ROT_CAL_RAD = 0.1
ROT_RATIO_RANGE = (0.9, 1.1)  # |ratio| accepted; the calibration fixes only the sign


def _ms():
    import m16_make_signals as ms
    return ms


def _fs():
    import m16_fisher as fs
    return fs


def require(cond, msg):
    """As generate_m11_final_G1.require (ValueError)."""
    if not cond:
        raise ValueError(msg)


def rel_l2(a, b):
    return float(np.linalg.norm(a - b) / np.linalg.norm(b))


@contextmanager
def patched(name, obj):
    """Temporarily replace m16_make_signals.<name> (e.g. intrinsic_eval, intrinsic_derivative)."""
    ms = _ms()
    orig = getattr(ms, name)
    setattr(ms, name, obj)
    try:
        yield
    finally:
        setattr(ms, name, orig)


# ---------------------------------------------------------------- F_X overlaps and (tau, alpha) fit


def cross_spectrum(a, b, P):
    """c (N,) complex: c_k = sum_det A_k conj(B_k) / P_k for 0 < k < N/2, 0 elsewhere."""
    n = a.shape[-1]
    A = np.fft.rfft(a, axis=-1)[:, 1:n // 2]
    B = np.fft.rfft(b, axis=-1)[:, 1:n // 2]
    c = np.zeros(n, dtype=np.complex128)
    c[1:n // 2] = np.sum(A * np.conj(B) / P[:, 1:n // 2], axis=0)
    return c


def norm_overlap(a, b, P):
    return float(np.real(cross_spectrum(a, b, P).sum())
                 / np.sqrt(np.real(cross_spectrum(a, a, P).sum()) * np.real(cross_spectrum(b, b, P).sum())))


def best_shift(c, dt):
    """(tau*, alpha*) maximising Re[exp(-i alpha) z(tau)], z(tau) = sum_k c_k exp(2 pi i f_k tau)."""
    n = c.size
    z = np.abs(n * np.fft.ifft(c))
    m = int(np.argmax(z))
    zm, z0, zp = z[(m - 1) % n], z[m], z[(m + 1) % n]
    den = zm - 2.0 * z0 + zp
    frac = 0.5 * (zm - zp) / den if den != 0.0 else 0.0
    ms_ = m if m < n // 2 else m - n
    tau = (ms_ + frac) * dt
    k = np.arange(n)
    alpha = float(np.angle(np.sum(c * np.exp(2j * np.pi * k * (ms_ + frac) / n))))
    return float(tau), alpha


def delay(ts, tau, dt):
    """ts delayed by tau (feature at T -> T + tau): zero-padded at both ends, then m11._advance (lag = -tau/dt)."""
    from pycbc.types import TimeSeries
    m11 = _ms().m11
    pad = int(np.ceil(abs(tau) / dt)) + 16
    x = np.concatenate((np.zeros(pad), ts.numpy(), np.zeros(pad)))
    start = float(ts.start_time) - pad * dt
    return m11._advance(TimeSeries(x, delta_t=dt, epoch=start), -tau / dt, start)


class MatchNotConverged(RuntimeError):
    """Iterative match did not converge."""


def iterative_match(ref_L, L0, apply, P, dt):
    """Iterative match of the diagnostic (Evaluator.match): (tau, alpha) accumulated and always applied to the
    original signal through apply(tau, alpha) -> dict with "L"; each iteration measures the residual
    (dtau, dalpha) against ref_L and stops when both are below tolerance. Returns (out of the last apply, record);
    never raises on non-convergence (record["converged"] says it)."""
    o0 = norm_overlap(ref_L, L0, P)
    tau, alpha = best_shift(cross_spectrum(ref_L, L0, P), dt)
    converged, n_iter = False, 0
    for n_iter in range(1, MATCH_MAX_ITER + 1):
        out2 = apply(tau, alpha)
        dtau, dalpha = best_shift(cross_spectrum(ref_L, out2["L"], P), dt)
        if abs(dalpha) < MATCH_TOL_ALPHA_RAD and abs(dtau / dt) < MATCH_TOL_TAU_SAMPLES:
            converged = True
            break
        if n_iter < MATCH_MAX_ITER:
            tau, alpha = tau + dtau, alpha + dalpha
    o1 = norm_overlap(ref_L, out2["L"], P)
    return out2, dict(tau=tau, alpha=alpha, o0=o0, o1=o1, n_iter=n_iter, res_tau_samples=dtau / dt,
                      res_alpha=dalpha, converged=converged)


def shift_rotate_L(L, tau, alpha, dt):
    """L (3, n) delayed by tau (feature at T -> T + tau; zero-padded at both ends, then cropped) and turned by alpha
    (positive frequencies times exp(i alpha)): the (tau, alpha) of best_shift applied directly to the processed
    signal, without reprocessing (used where no Row/chain is available, m16_fisher)."""
    n = L.shape[-1]
    pad = int(np.ceil(abs(tau) / dt)) + 16
    x = np.pad(np.asarray(L, dtype=np.float64), ((0, 0), (pad, pad)))
    f = np.fft.rfftfreq(x.shape[-1], dt)
    X = np.fft.rfft(x, axis=-1) * np.exp(-2j * np.pi * f * tau + 1j * alpha)
    return np.fft.irfft(X, n=x.shape[-1], axis=-1)[:, pad:pad + n]


def fit_time_phase_L(ref_L, L, P, dt):
    """iterative_match of L onto ref_L with shift_rotate_L as the operation: (fitted L, record)."""
    out, rec = iterative_match(ref_L, L, lambda tau, alpha: {"L": shift_rotate_L(L, tau, alpha, dt)}, P, dt)
    return out["L"], rec


def lindblom_delta(L_fit, L_ref, L_snr, P):
    """(||Delta|| in noise units, rel L2 of L_fit vs L_ref, SNR_X of L_snr): ||Delta|| = rel L2 x SNR_X, as the
    rom_fd check of the diagnostic (SNR_X of the unfitted signal, F_X inner product with P)."""
    rel = rel_l2(L_fit, L_ref)
    snr = float(np.sqrt(_fs().fisher_x(L_snr[None], P)[0, 0]))
    return rel * snr, rel, snr


def calibrate_rotation(r, hp, hc, L_c, P):
    """Sign s such that ms.rotate(hp, hc, s * alpha) turns every detector signal by alpha (positive frequencies
    multiplied by exp(i alpha)); measured on the central signal with alpha = ROT_CAL_RAD."""
    ms = _ms()
    L_rot = r.chain(*ms.rotate(hp, hc, ROT_CAL_RAD))["L"]
    turned = -float(np.angle(cross_spectrum(L_c, L_rot, P).sum()))  # c = |A|^2 exp(-i turned)
    ratio = turned / ROT_CAL_RAD
    lo, hi = ROT_RATIO_RANGE
    require(lo <= abs(ratio) <= hi, f"Rotation calibration: detector phase turned {turned:.4g} rad for "
                                   f"rotate({ROT_CAL_RAD}) (|ratio| {abs(ratio):.4f} outside [{lo}, {hi}])")
    return float(np.sign(ratio)), ratio  # sign only: alpha is not rescaled by the ratio


# ---------------------------------------------------------------- rom_fd


def long_grid(mc0):
    """(Newtonian tau(15 Hz), T_long = 2^ceil(log2(tau15 + FD_LONG_MARGIN_S))) for the F_X long grid."""
    ms = _ms()
    tau15 = float(ms.mc.tau30_newtonian(mc0) * 2.0 ** (8.0 / 3.0))
    return tau15, float(2 ** int(np.ceil(np.log2(tau15 + FD_LONG_MARGIN_S))))


class RomFD:
    """SEOBNRv4_ROM (h+~, hx~) on a fixed frequency grid; also an intrinsic_eval replacement (theta -> arrays).

    kwargs as rom.rom_make (m13_11_build_rom_rows.py:99-101), with get_fd_waveform, delta_f, f_final and the
    coa_phase of the aligned ROM central. Any generation error is treated as out of support.
    """

    def __init__(self, r, coa_phase_shift, delta_f, n_f):
        ms = _ms()
        self.kw0 = {**r.opt_args, "approximant": ms.m11.ROM_APPROXIMANT, "f_lower": ms.rom.ROM_F_LOWER,
                    "f_final": FD_F_FINAL, "delta_f": float(delta_f),
                    "coa_phase": float(r.opt_args.get("coa_phase", 0.0)) + float(coa_phase_shift)}
        self.delta_f, self.n_f, self.epoch = float(delta_f), int(n_f), None

    def fit(self, fs_):
        x = np.asarray(fs_.numpy(), dtype=np.complex128)
        out = np.zeros(self.n_f, dtype=np.complex128)
        n = min(len(x), self.n_f)
        out[:n] = x[:n]
        require(len(x) <= self.n_f or not np.any(x[self.n_f:]), "ROM FD content beyond the grid")
        return out

    def generate(self, m1, m2, s1, s2, **extra):
        from pycbc.waveform import get_fd_waveform
        ms = _ms()
        try:
            hp, hc = get_fd_waveform(**{**self.kw0, "mass1": m1, "mass2": m2, "spin1z": s1, "spin2z": s2, **extra})
        except Exception as exc:
            raise ms.OutOfSupport(f"ROM FD: {type(exc).__name__}: {exc}") from exc
        require(abs(float(hp.delta_f) - self.delta_f) < 1e-12, f"ROM FD delta_f {float(hp.delta_f)}")
        if self.epoch is None:
            self.epoch = float(hp.epoch)
        require(float(hp.epoch) == self.epoch, "ROM FD epoch differs between points")
        return self.fit(hp), self.fit(hc)

    def __call__(self, r, theta):
        ms = _ms()
        ln_mc, q, s1, s2 = theta
        m1, m2 = ms.masses_from_q(ln_mc, q)
        ms.check_support(m1, m2, s1, s2)
        return self.generate(m1, m2, s1, s2)


class FDPlacer:
    """(h+~, hx~) on the long grid -> time series placed as align_rom places the ROM central (time_shift_s and the
    sample grid of its start E_al), for Row.chain. Linear: applied unchanged to the central and to derivatives."""

    def __init__(self, gen, dt, E_al, time_shift):
        self.n = 2 * (gen.n_f - 1)
        require(abs(self.n * dt * gen.delta_f - 1.0) < 1e-9, "Long grid: f_final is not the Nyquist frequency")
        self.dt, self.f = dt, np.arange(gen.n_f) * gen.delta_f
        self.ph = np.exp(2j * np.pi * self.f * FD_TIME_PAD_S)
        self.epoch_y = gen.epoch + FD_TIME_PAD_S
        # y(T') = x(T' + time_shift) (align_rom: a feature at T moves to T - time_shift), on the grid of E_al.
        L0 = (E_al - self.epoch_y + time_shift) / dt
        k = int(np.round(L0))
        self.lag, self.E = L0 - k, E_al - k * dt

    def __call__(self, Hp, Hc):
        from pycbc.types import TimeSeries
        m11 = _ms().m11
        out = []
        for H in (Hp, Hc):
            x = np.fft.irfft(H * self.ph, n=self.n) / self.dt
            out.append(m11._advance(TimeSeries(x, delta_t=self.dt, epoch=self.epoch_y), self.lag, self.E))
        return out


class PEResponse:
    """h_d~ = (F+ h+~ + Fx hx~) exp(-2 pi i f dt_d), pycbc Detector antenna_pattern and time_delay_from_earth_center."""

    def __init__(self, f, params, t_geo):
        from pycbc.detector import Detector
        self.f, self.t = f, t_geo
        self.det = [Detector(ifo) for ifo in _ms().DETECTORS]
        self.ra, self.dec, self.psi = params.ra, params.dec, params.polarization_angle

    def __call__(self, Hp, Hc, ra=None, dec=None, psi=None):
        ra = self.ra if ra is None else ra
        dec = self.dec if dec is None else dec
        psi = self.psi if psi is None else psi
        out = []
        for d in self.det:
            fp, fc = d.antenna_pattern(ra, dec, psi, self.t)
            out.append((fp * Hp + fc * Hc) * np.exp(-2j * np.pi * self.f * d.time_delay_from_earth_center(ra, dec, self.t)))
        return np.stack(out)


def fisher_fd(D, psd8, f8, df, band):
    """4 df sum_band Re[a~ b~*] / S over detectors, D (P, 3, n_f) complex on the PE grid."""
    sel = (f8 >= band[0]) & (f8 <= band[1])
    A = (D[..., sel] / np.sqrt(psd8[:, sel])).reshape(D.shape[0], -1)
    return 4.0 * df * np.real(A @ A.conj().T)


PE_EXTRINSIC_SCHEMES = ["centred_faceon_22_factors", "centred_antenna_pattern", "centred_antenna_and_delay",
                        "centred_antenna_and_delay", "analytic_-2pi_i_f_s", "analytic_2i_h_per_polarization",
                        "analytic_minus_s"]


def pe_extrinsic(gen_pe, resp, Hp, Hc, p):
    """7 extrinsic F_PE derivatives (cos iota, psi, ra, sin dec, t_c, phi_c, ln d), (7, 3, n_f), and the check of
    the (2,2) inclination factors (central ROM vs face-on ROM times the factors, rel L2)."""
    h = FD_EXT_STEP
    c0 = float(np.cos(p.inclination))
    Hp_fo, Hc_fo = gen_pe.generate(p.mass_1, p.mass_2, p.spin_1z, p.spin_2z, inclination=0.0)
    incl_check = max(rel_l2(Hp_fo * (1.0 + c0 ** 2) / 2.0, Hp), rel_l2(Hc_fo * c0, Hc))

    def at_c(c):
        return resp(Hp_fo * (1.0 + c ** 2) / 2.0, Hc_fo * c)

    s0 = resp(Hp, Hc)
    sd = float(np.sin(p.dec))
    require(abs(sd) + h < 1.0, "sin dec +- h outside [-1, 1]")
    d = [(at_c(c0 + h) - at_c(c0 - h)) / (2 * h),
         (resp(Hp, Hc, psi=p.polarization_angle + h) - resp(Hp, Hc, psi=p.polarization_angle - h)) / (2 * h),
         (resp(Hp, Hc, ra=p.ra + h) - resp(Hp, Hc, ra=p.ra - h)) / (2 * h),
         (resp(Hp, Hc, dec=float(np.arcsin(sd + h))) - resp(Hp, Hc, dec=float(np.arcsin(sd - h)))) / (2 * h),
         -2j * np.pi * resp.f * s0,
         # phi_c (M16 amendment 2): for the (2,2) mode with aligned spins a change of phi_c multiplies the positive
         # frequencies of h+~ and of hx~ separately by exp(2i dphi), without mixing them: d/dphi_c = 2i h~ per
         # polarization, then the usual projection.
         resp(2j * Hp, 2j * Hc),
         -s0]
    return np.stack(d), incl_check


def fd_extrinsic_X(r, hp, hc, central, sigma, gen, place):
    """7 extrinsic F_X derivatives on the rom_fd central (placed h+, hx), with the schemes of ms.fisher:
    reprojection (psi, ra, sin dec), FFT shift (t_c), -2 H[h] per polarization (phi_c, ms.phic_derivative), ln d = -s.
    cos iota, for any cos i (no division by it): face-on ROM on the long grid of gen, times the derivatives of the
    (2,2) factors, d/dc ((1 + c^2)/2 h+_fo, c hx_fo) = (c h+_fo, hx_fo), placed with place (linear) and passed to
    ms.fisher as cos_iota_dh; same construction as pe_extrinsic. Its intrinsic part is skipped."""
    ms, fs = _ms(), _fs()
    n_intr = len(ms.INTRINSIC)
    p = r.params
    c0 = float(np.cos(p.inclination))
    Hp_fo, Hc_fo = gen.generate(p.mass_1, p.mass_2, p.spin_1z, p.spin_2z, inclination=0.0)
    cos_iota_dh = place(Hp_fo * c0, Hc_fo)

    def skip(r_, theta0, i, h, f0):
        return (np.zeros_like(f0[0]), np.zeros_like(f0[1])), "skipped"

    with patched("intrinsic_derivative", skip):
        fi = ms.fisher(r, central, hp, hc, sigma, cos_iota_dh=cos_iota_dh)
    ext = np.array(fi["fisher_dX"][n_intr:], dtype=np.float64)
    require(np.all(np.isfinite(ext)), "Non-finite rom_fd extrinsic derivatives")
    return ext, [str(x) for x in fi["fisher_scheme"][n_intr:]]
