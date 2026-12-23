#!/usr/bin/env python3
"""M17: network outputs, effective filter (B1) and per-stage linear readers (B2) of 5a. VM / GPU.

Pre-registration: docs/experiments/M17_effective_filter_stage_information.md (§1.2, §4, §5, §6, amendments 1-7).
Per row i of --points-dir (m17_make_points): y = s_point (float32) + n_j (noise_<psd_key>.npy, float16 -> float32),
j = 0..1023, the same n_j at every point; f(y) = mu physical = y_mean + y_std * model(zscore(y))[:, 0:3], labels
chirp_mass (col 0) and chi_eff (col 2). zscore: differentiable copy of augment_on_gpu (train_m13_3.py), checked here.

Partitions of j: B1 sub-block b = j mod 12 (cross-fitting block = b mod 3 = j mod 3). B2: A = [0, 512) (A1 = [0, 384),
A2 = [384, 512)), B = [512, 1024); filter halves [512, 768) and [768, 1024).
Stages (STAGE_NAMES): E0 = y; CTRL = M y (fixed invertible block mixing, seed 170302); E1 block3; E2
residual_blocks[2]; E3 projection; E4 pool; E5, E6 aggregator.layers[0], [1] (token axis first, moved to (B, 257, 128));
E7 aggregator (CLS); E8 embedding_layer. Each is flattened to one vector h per sample.

Reader of stage k and label e, nuisances N = the other available parameters:
  w = (Sigma_cand + G_N P_N G_N^T)^-1 g_e, with Sigma_cand (amendment 9) either
  ridge: Sigma + lambda tr(Sigma)/D I, or diag: (1 - alpha) Sigma + alpha diag(Sigma),
in dual form (n x n Gram matrix, never D x D). The candidate is chosen on A2 after a fit on A1 (largest L), then refit
on all A.
P_N: for e = mc the full 2x2 (chi, dchi) block; for e = chi, Var(dchi | chi) (amendment 1). A parameter counts as
available if both its points are; an unavailable nuisance is dropped (its row and column of P_N). If mc+- or chi+-
is missing, the B1/B2 outputs of that label are NaN; mu, cls and emb are still computed at the available points.
Sums, Gram matrices, solves and projections in float64; forward and backward passes in float32.

G-IMPL runs first in each row and STOPS the script if it fails (§6): (i) mu here vs the mu stored by E2 of M16
(central, "full", first 16 M16 realizations), max |diff| / sigma_net <= 1e-3, sigma_net = std (ddof 1) of those 16
stored mu; (ii) zscore vs augment_on_gpu on the same inputs, max |diff| <= 1e-5. At load: no template bank,
checkpoint sha256 equal to that of the E2 manifest, noise sha256 equal to the noise / E2 manifests.

Output: --out-dir (must not exist) / row_<i:06d>.npz and manifest.json (also written, status "failed", on error):
  mu (19, 1024, 2) float32, physical, NaN at unavailable points;
  w_sub (12, 2, 3, 16384) float32, mean of grad_y f_e at the central over each sub-block; n_sub (12,);
  proj (10, 2, 15, 512) float32, w^T h at the local points over block B;
  reader_family (10, 2) "ridge" or "diag" ("" if no reader), reader_param (10, 2) = lambda (inf: w = g_e) or alpha;
  val_curve (10, 2, 19) = L on A2, ridge over lambda_grid (13, the last one inf), then diag over alpha_grid (6);
  lambda_at_edge (10, 2) bool: ridge chosen with the smallest lambda of the grid (1e-5);
  wk_half (8, 2, 2, 3, 16384) float32: E1..E8, label, half, mean of grad_y (w^T h) at the central;
  cls (15, 1024, 128), emb (15, 1024, 64) float32; gimpl_mu_maxrel (2,), gimpl_zscore_maxabs;
  e3_clean (128, 2049) float32: E3 activation of the central signal without noise, same zscore (descriptive, §9);
  available, point_names, stage_names, label_names, delta, row_index, psd_key.
Once per run, block1_weights.npz: weight (and bias if any) of the block1 convolution, weight_shape, checkpoint_sha256.

PyTorch 1.9.1, numpy 1.23, Python 3.9 compatible; no new dependencies.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import platform
import sys
import time

import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))
from src.paths import resolve_data_root  # noqa: E402
from scripts.m14.predict_events_npz import (LABELS, file_sha256, load_label_scaler, load_model,  # noqa: E402
                                            require)
from scripts.m13.train_m13_3 import AUG_ZSCORE_EPS, augment_on_gpu  # noqa: E402

CKPT_SUBDIR = "M13_3"
MODEL_CLASS = "SimpleCNN_ResidualDilatedTransformerAgg"
MODEL_MODULE = "src.models.network"  # module used by predict_cnn_hdf5.import_model_class
N_DET, N_SAMPLES = 3, 16384
POINT_NAMES = ["central", "mc+", "mc-", "chi+", "chi-", "q+", "q-", "dchi+", "dchi-",
               "tc+", "tc-", "phic+", "phic-", "lnd+", "lnd-", "mc2+", "mc2-", "chi2+", "chi2-"]
N_LOCAL = 15  # central + 7 parameters x +-; the other 4 points (M16 steps) are for G-REP only
PARAMS = ["mc", "chi", "q", "dchi", "tc", "phic", "lnd"]
TARGETS = ["mc", "chi"]
TARGET_LABELS = ["chirp_mass", "chi_eff"]
TARGET_COLS = [LABELS.index(name) for name in TARGET_LABELS]
STAGE_NAMES = ["E0", "CTRL", "E1", "E2", "E3", "E4", "E5", "E6", "E7", "E8"]
N_INPUT_STAGES = 2  # E0, CTRL: no effective filter is stored for them
STAGE_DIMS = dict(E0=49152, CTRL=49152, E1=131136, E2=131136, E3=262272, E4=32768, E5=32896, E6=32896, E7=128, E8=64)
E3_SHAPE = (128, 2049)  # channels, time
K_REAL, N_A1, N_A, HALF_EDGE = 1024, 384, 512, 768
N_SUB = 12
LAMBDAS = np.array([1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1.0, 1e1, 1e2, 1e3, 1e4, 1e5, 1e6, np.inf])
# ^ ridge grid (amendments 8 and 9); inf is the limit reader w = g_e, a member of the family and not a grid cut
ALPHAS = np.array([0.5, 0.8, 0.9, 0.95, 0.99, 1.0])  # shrinkage towards the diagonal, amendment 9
CANDIDATES = [("ridge", float(x)) for x in LAMBDAS] + [("diag", float(x)) for x in ALPHAS]
VAR_FLOOR = 1e-12  # diag: coordinates below this fraction of the mean variance are excluded
CTRL_SEED, CTRL_BLOCK, CTRL_D_RANGE = 170302, 64, (0.3, 3.0)
M16_N_REAL, GIMPL_N = 256, 16
GIMPL_MU_TOL, GIMPL_ZSCORE_TOL = 1e-3, 1e-5  # §6, G-IMPL
COL_CHUNK = 32768  # columns of H converted to float64 at a time


def log(msg):
    print(msg, flush=True)


def zscore(y):
    """augment_on_gpu normalization (population std, eps added to std), differentiable."""
    mean = y.mean(dim=-1, keepdim=True)
    std = y.std(dim=-1, unbiased=False, keepdim=True)
    return (y - mean) / (std + AUG_ZSCORE_EPS)


def make_ctrl_mixing():
    """(3 * 256, 64, 64) float32: one Q diag(d) Q^T per detector and block of 64 consecutive samples."""
    rng = np.random.default_rng(CTRL_SEED)
    n_blocks = N_DET * (N_SAMPLES // CTRL_BLOCK)
    M = np.empty((n_blocks, CTRL_BLOCK, CTRL_BLOCK))
    for b in range(n_blocks):
        Q, R = np.linalg.qr(rng.standard_normal((CTRL_BLOCK, CTRL_BLOCK)))
        Q = Q * np.sign(np.diag(R))  # Haar-distributed orthogonal matrix
        d = np.exp(rng.uniform(np.log(CTRL_D_RANGE[0]), np.log(CTRL_D_RANGE[1]), CTRL_BLOCK))
        M[b] = (Q * d) @ Q.T
    return M.astype(np.float32)


def batches(j0, j1, size):
    return [(a, min(a + size, j1)) for a in range(j0, j1, size)]


class Probe:
    """Model with forward hooks on E1..E8 and the input stages E0, CTRL."""

    def __init__(self, model, y_mean, y_std, device):
        require(type(model).__name__ == MODEL_CLASS, f"Model class {type(model).__name__} != {MODEL_CLASS}")
        require(getattr(model, "template_bank", None) is None, "G-IMPL: the model has a template bank")
        require(model.block1.conv.in_channels == N_DET, f"block1 takes {model.block1.conv.in_channels} channels")
        require(len(model.residual_blocks) == 3 and len(model.aggregator.layers) == 2,
                f"{len(model.residual_blocks)} residual blocks, {len(model.aggregator.layers)} aggregator layers")
        self.model, self.device = model.eval(), device
        for prm in self.model.parameters():
            prm.requires_grad_(False)  # only gradients with respect to y are needed
        self.y_mean = torch.from_numpy(np.asarray(y_mean, dtype=np.float32)).to(device)
        self.y_std = torch.from_numpy(np.asarray(y_std, dtype=np.float32)).to(device)
        self.M = torch.from_numpy(make_ctrl_mixing()).to(device)
        self.raw, self.active = {}, False
        modules = dict(E1=model.block3, E2=model.residual_blocks[2], E3=model.projection, E4=model.pool,
                       E5=model.aggregator.layers[0], E6=model.aggregator.layers[1], E7=model.aggregator,
                       E8=model.embedding_layer)
        for name, module in modules.items():
            module.register_forward_hook(self._hook(name))

    def _hook(self, name):
        def fn(module, inputs, output):
            if self.active:
                self.raw[name] = output
        return fn

    def mix(self, y):
        """CTRL = M y, (n, 3, T) -> (n, 3 * T)."""
        n = y.shape[0]
        blocks = y.reshape(n, -1, CTRL_BLOCK).permute(1, 2, 0)  # (3 * 256, 64, n)
        return torch.bmm(self.M, blocks).permute(2, 0, 1).reshape(n, -1)

    def mu(self, y):
        """(n, 2) physical mu of TARGET_LABELS, float32."""
        out = self.model(zscore(y))
        return (self.y_mean + self.y_std * out[:, :len(LABELS)])[:, TARGET_COLS]

    def mu_and_stages(self, y, input_stages=True):
        """mu and {stage: (n, D)}; the stages stay in the autograd graph if y requires grad."""
        self.raw, self.active = {}, True
        try:
            mu = self.mu(y)
        finally:
            self.active = False
        raw, self.raw = self.raw, {}
        n = y.shape[0]
        stages = {}
        if input_stages:
            stages["E0"], stages["CTRL"] = y.reshape(n, -1), self.mix(y)
        for name in STAGE_NAMES[N_INPUT_STAGES:]:
            h = raw[name]
            if name in ("E5", "E6"):
                h = h.permute(1, 0, 2)  # (tokens, B, C) -> (B, tokens, C)
            stages[name] = h.reshape(n, -1)
        for name, h in stages.items():
            require(tuple(h.shape) == (n, STAGE_DIMS[name]), f"Stage {name}: {tuple(h.shape)}")
        return mu, stages


# ---------------------------------------------------------------- marginal reader


def nuisance_prior(target, pts, params_ok):
    """(nuisance names, P_N) for one label: §3.4 with amendment 1; unavailable nuisances dropped."""
    P_chi = np.asarray(pts["P_chi"], dtype=np.float64)
    P = np.zeros((len(PARAMS), len(PARAMS)))
    for name, key in (("mc", "P_mc"), ("q", "P_q"), ("tc", "P_tc"), ("phic", "P_phic"), ("lnd", "P_lnd")):
        a = PARAMS.index(name)
        P[a, a] = float(pts[key])
    c, d = PARAMS.index("chi"), PARAMS.index("dchi")
    if target == "mc":
        P[np.ix_([c, d], [c, d])] = P_chi
    else:
        P[d, d] = P_chi[1, 1] - P_chi[0, 1] ** 2 / P_chi[0, 0]
    names = [a for a in PARAMS if a != target and params_ok[a]]
    idx = [PARAMS.index(a) for a in names]
    P_N = P[np.ix_(idx, idx)]
    require(np.isfinite(P_N).all() and (not idx or np.linalg.eigvalsh(P_N).min() > 0), f"P_N of {target}: {P_N}")
    return names, P_N


def solve_readers(H, G, priors, params, family="ridge"):
    """{target: (D, len(params[target])) float64 tensor of w = (Sigma_cand + G_N P_N G_N^T)^-1 g_e}.

    H (n, D) float32 tensor of central activations (not centered); G (D, 7) float64 tensor of mean responses, zeros
    for unavailable parameters; priors {target: (names, P_N)}; params {target: list of lambda or alpha}.
    family "ridge": Sigma_cand = Sigma + lambda tr(Sigma)/D I. "diag": (1 - alpha) Sigma + alpha V, V = diag(Sigma);
    coordinates with variance < VAR_FLOOR * mean variance are excluded (w = 0).
    Both are solved in coordinates scaled by t (1 for ridge, V^-1/2 for diag, 0 where excluded): with X = H_c t and
    R = t G, Sigma_cand -> c I + q X^T X (ridge: c = lambda tr(Sigma)/D, q = 1/(n-1); diag: c = alpha,
    q = (1-alpha)/(n-1)), X X^T = U diag(s) U^T and
      (c I + q X^T X)^-1 v = (v - X^T U diag(q/(c + q s)) U^T X v) / c,
    which for diag is the Woodbury identity of alpha V + (1-alpha)/(n-1) H_c^T H_c, and V^-1 v for alpha = 1.
    """
    require(family in ("ridge", "diag"), f"Reader family {family}")
    n, D = H.shape
    chunks = [slice(a, min(a + COL_CHUNK, D)) for a in range(0, D, COL_CHUNK)]
    mean = torch.cat([H[:, sl].double().mean(0) for sl in chunks])
    scale = torch.ones(D, dtype=torch.float64, device=H.device)
    if family == "diag":
        var = torch.cat([((H[:, sl].double() - mean[sl]) ** 2).sum(0) for sl in chunks]) / (n - 1)
        keep = (var > 0) & (var >= VAR_FLOOR * var.mean())
        require(bool(keep.any()), "No coordinate with variance")
        scale = torch.where(keep, 1.0 / torch.sqrt(torch.where(keep, var, scale)), torch.zeros_like(var))
    R = G * scale[:, None]
    K = torch.zeros((n, n), dtype=torch.float64, device=H.device)
    XR = torch.zeros((n, G.shape[1]), dtype=torch.float64, device=H.device)
    for sl in chunks:
        x = (H[:, sl].double() - mean[sl]) * scale[sl]
        K += x @ x.t()
        XR += x @ R[sl]
    K = K.cpu().numpy()
    s, U = np.linalg.eigh(0.5 * (K + K.T))
    s = np.clip(s, 0.0, None)
    trace = float(np.trace(K))
    require(np.isfinite(trace) and trace > 0, f"tr(Gram) = {trace}")
    XR = XR.cpu().numpy()
    RR = (R.t() @ R).cpu().numpy()

    # Every w is t * (R @ alpha - X^T @ beta): solved in the small space, then one pass over the columns of H.
    alphas, betas, slots = [], [], []
    for target, (names, P_N) in priors.items():
        e, idx = PARAMS.index(target), [PARAMS.index(a) for a in names]
        for prm in params[target]:
            if family == "ridge":
                c, q = prm * trace / (n - 1) / D, 1.0 / (n - 1)
            else:
                c, q = prm, (1.0 - prm) / (n - 1)
            B = U @ ((U.T @ XR) * (q / (c + q * s))[:, None])
            GSG = (RR - XR.T @ B) / c                    # G^T Sigma_cand^-1 G
            coef = np.zeros(len(PARAMS))
            coef[e] = 1.0
            if idx:
                # P_N = C C^T: (P_N^-1 + S)^-1 = C (I + C^T S C)^-1 C^T, well scaled for mixed units.
                C = np.linalg.cholesky(P_N)
                S = GSG[np.ix_(idx, idx)]
                inner = np.eye(len(idx)) + C.T @ (0.5 * (S + S.T)) @ C
                coef[idx] = -C @ np.linalg.solve(inner, C.T @ GSG[idx, e])
            alphas.append(coef / c)
            betas.append(B @ coef / c)
            slots.append(target)
    alpha = torch.from_numpy(np.stack(alphas, axis=1)).to(H.device)
    beta = torch.from_numpy(np.stack(betas, axis=1)).to(H.device)
    W = R @ alpha
    for sl in chunks:
        W[sl] -= ((H[:, sl].double() - mean[sl]) * scale[sl]).t() @ beta
    W *= scale[:, None]
    require(bool(torch.isfinite(W).all()), "Nonfinite reader")
    return {t: W[:, [i for i, x in enumerate(slots) if x == t]] for t in priors}


def project(H, W):
    """H (n, D) float32, W (D, m) float64 -> (n, m) float64."""
    out = torch.zeros((H.shape[0], W.shape[1]), dtype=torch.float64, device=H.device)
    for a in range(0, H.shape[1], COL_CHUNK):
        out += H[:, a:a + COL_CHUNK].double() @ W[a:a + COL_CHUNK]
    return out


def fit_stage(H, G1, G2, priors):
    """Reader of one stage: {target: (w (D,) float64 tensor, family, lambda or alpha, validation curve)}.

    The 19 CANDIDATES (ridge with its limit w = g_e, then diag) are fitted on A1 and scored on A2; the best one is
    refitted on all A. The limit lambda = inf (Sigma_eff proportional to I) solves no system.

    H (512, D): central activations of A; G1, G2 (D, 7): mean responses over A1 and A2.
    """
    finite = {f: [x for g, x in CANDIDATES if g == f and np.isfinite(x)] for f in ("ridge", "diag")}
    ridge, diag = (solve_readers(H[:N_A1], G1, priors, {t: finite[f] for t in priors}, f) for f in ("ridge", "diag"))
    W1 = {t: torch.cat([ridge[t], G1[:, PARAMS.index(t)][:, None], diag[t]], dim=1) for t in priors}  # as CANDIDATES
    chosen, curves = {}, {}
    for t, (names, P_N) in priors.items():
        idx = [PARAMS.index(a) for a in names]
        var = project(H[N_A1:N_A], W1[t]).cpu().numpy().var(axis=0, ddof=1)
        g = (G2.t() @ W1[t]).cpu().numpy()  # (7, 19)
        penalty = np.einsum("al,ab,bl->l", g[idx], P_N, g[idx])
        curve = g[PARAMS.index(t)] ** 2 / (var + penalty)
        require(np.isfinite(curve).all(), f"Validation curve of {t}: {curve}")
        curves[t], chosen[t] = curve, CANDIDATES[int(np.argmax(curve))]
    G_all = (N_A1 * G1 + (N_A - N_A1) * G2) / N_A
    out = {}
    for t in priors:
        family, prm = chosen[t]
        if np.isinf(prm):
            w = G_all[:, PARAMS.index(t)].clone()
        else:
            w = solve_readers(H, G_all, {t: priors[t]}, {t: [prm]}, family)[t][:, 0]
        out[t] = (w, family, prm, curves[t])
    return out


# ---------------------------------------------------------------- one row


def gimpl(probe, s0, noise16, mu_e2):
    """(max |dmu| / sigma_net per label, max |dzscore|) on the first GIMPL_N M16 realizations."""
    with torch.no_grad():
        nz = torch.from_numpy(noise16).to(probe.device)
        y = s0[None] + nz.float()
        mu = probe.mu(y).cpu().numpy()
        n = y.shape[0]
        ref = augment_on_gpu(s0[None].expand(n, N_DET, N_SAMPLES), nz, torch.ones((n, N_DET), dtype=torch.float32),
                             torch.zeros((n, N_DET), dtype=torch.bool), probe.device)
        dz = float((zscore(y) - ref).abs().max())
    sigma = mu_e2.astype(np.float64).std(axis=0, ddof=1)
    return np.abs(mu.astype(np.float64) - mu_e2).max(axis=0) / sigma, dz


def process_row(probe, pts, noise, noise16, mu_e2, batch_size):
    """noise: (1024, 3, T) float16 tensor on the device. Returns (arrays of the npz, timings)."""
    dev = probe.device
    timing, t0 = {}, time.perf_counter()

    def tick(name):
        nonlocal t0
        if dev.type == "cuda":
            torch.cuda.synchronize(dev)
        t = time.perf_counter()
        timing[name], t0 = t - t0, t

    available = pts["available"].astype(bool)
    delta = pts["delta"].astype(np.float64)
    require(available[0], "The central point is not available")
    signals = torch.from_numpy(np.ascontiguousarray(pts["signals"], dtype=np.float32)).to(dev)
    require(bool(torch.isfinite(signals[torch.from_numpy(available).to(dev)]).all()), "Nonfinite signals")

    rel, dz = gimpl(probe, signals[0], noise16, mu_e2)
    log(f"  G-IMPL: mu max|d|/sigma_net {rel[0]:.2e} ({TARGET_LABELS[0]}), {rel[1]:.2e} ({TARGET_LABELS[1]}); "
        f"zscore max|d| {dz:.2e}")
    require(bool((rel <= GIMPL_MU_TOL).all()) and dz <= GIMPL_ZSCORE_TOL,
            f"G-IMPL failed (limits {GIMPL_MU_TOL:g}, {GIMPL_ZSCORE_TOL:g}): stop (§6)")
    tick("gimpl")

    pm = {a: (POINT_NAMES.index(a + "+"), POINT_NAMES.index(a + "-")) for a in PARAMS}
    params_ok = {}
    for a, (kp, km) in pm.items():
        # Local points are symmetric (amendments 2 and 6): both sides or none.
        require(available[kp] == available[km], f"Only one side of {a} is available")
        params_ok[a] = bool(available[kp])
        require(not params_ok[a] or delta[kp] - delta[km] > 0, f"Step of {a}: {delta[kp]}, {delta[km]}")
    targets = [t for t in TARGETS if params_ok[t]]
    priors = {t: nuisance_prior(t, pts, params_ok) for t in targets}
    local = [p for p in range(N_LOCAL) if available[p]]

    mu = np.full((len(POINT_NAMES), K_REAL, 2), np.nan, dtype=np.float32)
    cls = np.full((N_LOCAL, K_REAL, STAGE_DIMS["E7"]), np.nan, dtype=np.float32)
    emb = np.full((N_LOCAL, K_REAL, STAGE_DIMS["E8"]), np.nan, dtype=np.float32)
    nS, nT = len(STAGE_NAMES), len(TARGETS)
    proj = np.full((nS, nT, N_LOCAL, K_REAL - N_A), np.nan, dtype=np.float32)
    reader_family = np.full((nS, nT), "", dtype="<U5")
    reader_param = np.full((nS, nT), np.nan)
    lambda_at_edge = np.zeros((nS, nT), dtype=bool)
    val_curve = np.full((nS, nT, len(CANDIDATES)), np.nan)
    w_sub = np.full((N_SUB, nT, N_DET, N_SAMPLES), np.nan, dtype=np.float32)
    wk_half = np.full((nS - N_INPUT_STAGES, nT, 2, N_DET, N_SAMPLES), np.nan, dtype=np.float32)

    def run_local(p, j0, j1):
        """Forward pass at local point p: stores mu, cls, emb and returns the stages."""
        m, st = probe.mu_and_stages(signals[p][None] + noise[j0:j1].float(), input_stages=bool(targets))
        mu[p, j0:j1] = m.cpu().numpy()
        cls[p, j0:j1] = st["E7"].cpu().numpy()
        emb[p, j0:j1] = st["E8"].cpu().numpy()
        return st

    with torch.no_grad():
        # Points used only through mu (G-REP).
        for p in range(N_LOCAL, len(POINT_NAMES)):
            if available[p]:
                for j0, j1 in batches(0, K_REAL, batch_size):
                    mu[p, j0:j1] = probe.mu(signals[p][None] + noise[j0:j1].float()).cpu().numpy()
        tick("grep_points")

        # Descriptive (§9): E3 of the noise-free central signal.
        _, st = probe.mu_and_stages(signals[0][None], input_stages=False)
        e3_clean = st["E3"].reshape(E3_SHAPE).cpu().numpy()
        del st
        require(np.isfinite(e3_clean).all(), "Nonfinite e3_clean")

        # Block A: central activations and mean paired responses over A1 and A2.
        readers = {}
        if targets:
            H = {k: torch.empty((N_A, STAGE_DIMS[k]), dtype=torch.float32, device=dev) for k in STAGE_NAMES}
            G = [{k: torch.zeros((STAGE_DIMS[k], len(PARAMS)), dtype=torch.float64, device=dev)
                  for k in STAGE_NAMES} for _ in range(2)]
        for seg, (a0, a1) in enumerate(((0, N_A1), (N_A1, N_A))):
            for j0, j1 in batches(a0, a1, batch_size):
                st = run_local(0, j0, j1)
                if targets:
                    for k in STAGE_NAMES:
                        H[k][j0:j1] = st[k]
                del st
                for ia, a in enumerate(PARAMS):
                    if not params_ok[a]:
                        continue
                    kp, km = pm[a]
                    sp, sm = run_local(kp, j0, j1), run_local(km, j0, j1)
                    if targets:
                        scale = 1.0 / ((delta[kp] - delta[km]) * (a1 - a0))
                        for k in STAGE_NAMES:
                            G[seg][k][:, ia] += (sp[k] - sm[k]).sum(0, dtype=torch.float64) * scale
                    del sp, sm
        tick("block_A")

        if targets:
            for ik, k in enumerate(STAGE_NAMES):
                readers[k] = fit_stage(H.pop(k), G[0].pop(k), G[1].pop(k), priors)
                for t, (_, family, prm, curve) in readers[k].items():
                    e = TARGETS.index(t)
                    reader_family[ik, e], reader_param[ik, e], val_curve[ik, e] = family, prm, curve
                    lambda_at_edge[ik, e] = family == "ridge" and prm == LAMBDAS[0]
            W = {k: torch.stack([readers[k][t][0] for t in targets], dim=1) for k in STAGE_NAMES}  # (D, n_targets)
            del readers, H, G
        tick("fit")

        # Block B: projections of the fixed readers, independent of the fit.
        for j0, j1 in batches(N_A, K_REAL, batch_size):
            for p in local:
                st = run_local(p, j0, j1)
                if targets:
                    for ik, k in enumerate(STAGE_NAMES):
                        v = project(st[k], W[k]).cpu().numpy()
                        for it, t in enumerate(targets):
                            proj[ik, TARGETS.index(t), p, j0 - N_A:j1 - N_A] = v[:, it]
                del st
        tick("block_B")

    # Gradients at the central point: B1 filter (all j) and reader filters (block B). The gradient of a sum over the
    # batch is the per-sample gradient, because the model does not mix samples (§1.2).
    n_sub = np.bincount(np.arange(K_REAL) % N_SUB, minlength=N_SUB).astype(np.int64)
    if targets:
        shape = (len(targets), N_DET, N_SAMPLES)
        acc = torch.zeros((N_SUB,) + shape, dtype=torch.float64, device=dev)
        acc_k = torch.zeros((nS - N_INPUT_STAGES, 2) + shape, dtype=torch.float64, device=dev)
        W32 = {k: W[k].float() for k in STAGE_NAMES[N_INPUT_STAGES:]}
        require(all(bool(torch.isfinite(w).all()) for w in W32.values()), "Reader overflows float32")
        for a0, a1 in ((0, N_A), (N_A, HALF_EDGE), (HALF_EDGE, K_REAL)):
            for j0, j1 in batches(a0, a1, batch_size):
                y = (signals[0][None] + noise[j0:j1].float()).requires_grad_(True)
                m, st = probe.mu_and_stages(y, input_stages=False)
                sub = torch.arange(j0, j1, device=dev) % N_SUB
                for it, t in enumerate(targets):
                    g, = torch.autograd.grad(m[:, TARGETS.index(t)].sum(), y, retain_graph=True)
                    acc[:, it].index_add_(0, sub, g.double())
                    if a0 >= N_A:
                        half = 0 if a0 < HALF_EDGE else 1
                        for ik, k in enumerate(STAGE_NAMES[N_INPUT_STAGES:]):
                            g, = torch.autograd.grad(st[k], y, grad_outputs=W32[k][:, it][None].expand_as(st[k]),
                                                     retain_graph=True)
                            acc_k[ik, half, it] += g.sum(0, dtype=torch.float64)
                del y, m, st, g
        acc = acc.cpu().numpy() / n_sub[:, None, None, None]
        acc_k = acc_k.cpu().numpy() / (HALF_EDGE - N_A)
        for it, t in enumerate(targets):
            e = TARGETS.index(t)
            w_sub[:, e] = acc[:, it]
            wk_half[:, e] = acc_k[:, :, it]
            require(np.isfinite(w_sub[:, e]).all() and np.isfinite(wk_half[:, e]).all(), f"Nonfinite filter of {t}")
            require(np.isfinite(proj[:, e][:, local]).all(), f"Nonfinite projections of {t}")
    tick("gradients")
    require(np.isfinite(mu[available]).all() and np.isfinite(cls[local]).all() and np.isfinite(emb[local]).all(),
            "Nonfinite mu, cls or emb")

    arrays = dict(mu=mu, w_sub=w_sub, n_sub=n_sub, proj=proj, reader_family=reader_family,
                  reader_param=reader_param, val_curve=val_curve,
                  lambda_at_edge=lambda_at_edge, lambda_grid=LAMBDAS, alpha_grid=ALPHAS, wk_half=wk_half, cls=cls,
                  emb=emb, e3_clean=e3_clean, gimpl_mu_maxrel=rel,
                  gimpl_zscore_maxabs=np.array(dz), available=available, point_names=np.array(POINT_NAMES),
                  stage_names=np.array(STAGE_NAMES), label_names=np.array(TARGET_LABELS), delta=delta,
                  row_index=pts["row_index"], psd_key=pts["psd_key"])
    return arrays, timing, dict(targets=targets, nuisances={t: priors[t][0] for t in targets},
                                params_unavailable=[a for a in PARAMS if not params_ok[a]])


# ---------------------------------------------------------------- inputs


def load_noise(path, n_real, sha256):
    require(file_sha256(path) == sha256, f"{path}: sha256 differs from the recorded one")
    a = np.load(path, mmap_mode="r")
    require(a.dtype == np.float16 and a.shape == (n_real, N_DET, N_SAMPLES), f"{path}: {a.dtype} {a.shape}")
    return a


def load_e2(path):
    """mu of E2 at (central, "full"), realizations 0..15, TARGET_COLS: {row_index: (16, 2)}, psd keys and manifest."""
    with np.load(path, allow_pickle=False) as z:
        man = json.loads(str(z["manifest_json"]))
        require(man["mode"] == "e2" and z["label_names"].astype(str).tolist() == LABELS, f"{path}: not an E2 output")
        p = z["point_names"].astype(str).tolist().index("central")
        c = z["conditions"].astype(str).tolist().index("full")
        mu, applied = z["mu"], z["applied"].astype(bool)
        rows, keys = z["row_index"].astype(np.int64), z["psd_key"].astype(str)
        require(mu.shape[1:] == (z["point_names"].size, z["conditions"].size, M16_N_REAL, len(LABELS)),
                f"{path}: mu {mu.shape}")
    return ({int(i): mu[r, p, c, :GIMPL_N][:, TARGET_COLS] for r, i in enumerate(rows) if applied[r, p, c]},
            {int(i): str(keys[r]) for r, i in enumerate(rows)}, man)


def load_points(path, index):
    with np.load(path, allow_pickle=False) as z:
        pts = {k: z[k] for k in ("row_index", "psd_key", "point_names", "signals", "available", "delta", "P_mc", "P_q",
                                 "P_chi", "P_chi_names", "P_tc", "P_phic", "P_lnd", "excluded_lindblom")}
    require(int(pts["row_index"]) == index, f"{path}: row_index {pts['row_index']}")
    require(pts["point_names"].astype(str).tolist() == POINT_NAMES, f"{path}: point_names differ")
    require(pts["signals"].dtype == np.float32 and pts["signals"].shape == (len(POINT_NAMES), N_DET, N_SAMPLES),
            f"{path}: signals {pts['signals'].dtype} {pts['signals'].shape}")
    require(pts["P_chi_names"].astype(str).tolist() == ["chi_eff", "delta_chi"], f"{path}: P_chi_names")
    return pts


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--checkpoint-tag", default="M14_5a_4a_G3T_fullcov_s123",
                   help="<data_root>/models/checkpoints/M13_3/<tag>_final.pt")
    p.add_argument("--data-root", type=Path, default=None, help="Precedence: CLI, CBC_PE_DATA_ROOT")
    p.add_argument("--points-dir", type=Path, required=True, help="m17_make_points output (results/M17/points)")
    p.add_argument("--noise-dir", type=Path, required=True, help="results/M17/noise_val_k1024")
    p.add_argument("--m16-noise-dir", type=Path, required=True, help="results/M16/noise_val_final (G-IMPL)")
    p.add_argument("--m16-e2", type=Path, required=True, help="E2 npz of M16 for the same checkpoint (G-IMPL)")
    p.add_argument("--out-dir", type=Path, required=True, help="Must not exist; created")
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--batch-size", type=int, default=128)
    sel = p.add_mutually_exclusive_group()
    sel.add_argument("--only-row", type=int)
    sel.add_argument("--rows", type=int, nargs="+", help="Default: every row_<i>.npz of --points-dir")
    args = p.parse_args()
    require(not args.out_dir.exists(), f"--out-dir exists: {args.out_dir}")
    require(args.batch_size > 0, "--batch-size must be positive")

    files = {int(f.stem.split("_")[1]): f for f in sorted(args.points_dir.glob("row_*.npz"))}
    rows = [args.only_row] if args.only_row is not None else (sorted(set(args.rows)) if args.rows else sorted(files))
    missing = [i for i in rows if i not in files]
    require(rows and not missing, f"No points for rows {missing} in {args.points_dir}")

    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    device = torch.device(args.device)
    data_root = resolve_data_root(cli_data_root=args.data_root)
    checkpoint_path = data_root / "models" / "checkpoints" / CKPT_SUBDIR / f"{args.checkpoint_tag}_final.pt"
    log(f"M17 probe: {checkpoint_path} on {device} (torch {torch.__version__})")
    mu_e2, e2_keys, e2_man = load_e2(args.m16_e2)
    checkpoint_sha = file_sha256(checkpoint_path)
    require(e2_man["checkpoint_tag"] == args.checkpoint_tag and e2_man["checkpoint_sha256"] == checkpoint_sha,
            f"{args.m16_e2} was made with another checkpoint")
    checkpoint, model_config, model = load_model(checkpoint_path, device)
    require(str(checkpoint.get("checkpoint_tag")) == args.checkpoint_tag,
            f"checkpoint_tag {checkpoint.get('checkpoint_tag')} != {args.checkpoint_tag}")
    require(not model_config["model_kwargs"].get("template_bank"), "G-IMPL: template_bank in the model config")
    y_mean, y_std, stats_path = load_label_scaler(checkpoint, data_root)
    norm = model_config.get("input_normalization", {"enabled": False})
    require(not norm.get("enabled", False) and norm.get("already_normalized", False),
            f"Model input_normalization must be disabled and already_normalized: {norm}")
    probe = Probe(model, y_mean, y_std, device)

    noise_man = json.loads((args.noise_dir / "manifest.json").read_text())
    require(int(noise_man["K"]) == K_REAL, f"{args.noise_dir}: K = {noise_man['K']}")
    noise_sha = {rec["psd_key"]: rec["sha256"] for rec in noise_man["files"]}
    noise16_sha = e2_man["inputs"]["noise"]["files_sha256"]

    row_keys = {}
    for i in rows:
        with np.load(files[i], allow_pickle=False) as z:
            row_keys[i] = str(z["psd_key"])
        require(i in mu_e2 and e2_keys[i] == row_keys[i], f"Row {i} (key {row_keys[i]}) not in E2, or another key")
        require(row_keys[i] in noise_sha and row_keys[i] in noise16_sha, f"No noise for key {row_keys[i]}")
    order = sorted(rows, key=lambda i: (row_keys[i], i))  # one noise key at a time on the device

    args.out_dir.mkdir(parents=True, exist_ok=False)
    conv = probe.model.block1.conv
    block1 = dict(weight=conv.weight.detach().cpu().numpy(), weight_shape=np.array(conv.weight.shape),
                  checkpoint_sha256=np.array(checkpoint_sha))
    if conv.bias is not None:
        block1["bias"] = conv.bias.detach().cpu().numpy()
    with (args.out_dir / "block1_weights.npz").open("xb") as f:
        np.savez(f, **block1)
    created = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    records, status, error, t_all = [], "failed", None, time.perf_counter()
    log(f"{len(order)} rows, {len(set(row_keys.values()))} keys, batch {args.batch_size} -> {args.out_dir}")
    try:
        key_now, noise, noise16 = None, None, None
        for n_done, i in enumerate(order):
            t0 = time.perf_counter()
            key = row_keys[i]
            if key != key_now:
                noise = None  # frees the previous key before loading the next one
                noise = torch.from_numpy(np.array(load_noise(args.noise_dir / f"noise_{key}.npy", K_REAL,
                                                             noise_sha[key]))).to(device)
                noise16 = np.array(load_noise(args.m16_noise_dir / f"noise_{key}.npy", M16_N_REAL,
                                              noise16_sha[key])[:GIMPL_N])
                key_now = key
            log(f"row {i} ({n_done + 1}/{len(order)}), key {key}")
            if device.type == "cuda":
                torch.cuda.reset_peak_memory_stats(device)
            pts = load_points(files[i], i)
            arrays, timing, info = process_row(probe, pts, noise, noise16, mu_e2[i], args.batch_size)
            out = args.out_dir / f"row_{i:06d}.npz"
            with out.open("xb") as f:
                np.savez(f, **arrays)
            peak = torch.cuda.max_memory_allocated(device) / 2 ** 30 if device.type == "cuda" else None
            wall = time.perf_counter() - t0
            records.append(dict(row_index=i, psd_key=key, file=out.name, sha256=file_sha256(out),
                                points_sha256=file_sha256(files[i]), time_s=wall, timing_s=timing,
                                gpu_peak_allocated_gib=peak, excluded_lindblom=bool(pts["excluded_lindblom"]),
                                gimpl_mu_maxrel=arrays["gimpl_mu_maxrel"].tolist(),
                                gimpl_zscore_maxabs=float(arrays["gimpl_zscore_maxabs"]), **info))
            lam = "; ".join(f"{t} " + " ".join(
                f"{f}:{x:g}" for f, x in zip(arrays["reader_family"][:, TARGETS.index(t)],
                                             arrays["reader_param"][:, TARGETS.index(t)]))
                            for t in info["targets"]) or "no label available (mu, cls, emb only)"
            log(f"  {wall:.1f} s (" + ", ".join(f"{k} {v:.1f}" for k, v in timing.items()) + ")"
                + (f"; GPU peak {peak:.2f} GiB" if peak is not None else "") + f"; readers {lam}"
                + (f"; unavailable {info['params_unavailable']}" if info["params_unavailable"] else ""))
        status = "complete"
    except BaseException as exc:
        error = f"{type(exc).__name__}: {exc}"
        raise
    finally:
        keys_used = sorted({r["psd_key"] for r in records})
        manifest = dict(
            created_utc=created, status=status, error=error, args={k: str(v) for k, v in vars(args).items()},
            rows_requested=order, rows_done=[r["row_index"] for r in records],
            checkpoint_tag=args.checkpoint_tag, checkpoint_file=str(checkpoint_path), checkpoint_sha256=checkpoint_sha,
            checkpoint_epoch=int(checkpoint.get("epoch", -1)), label_stats_path=str(stats_path),
            y_mean=y_mean.tolist(), y_std=y_std.tolist(), label_names=TARGET_LABELS, label_columns=TARGET_COLS,
            units="physical (y_mean + y_std * mu)", input_normalization=norm, zscore_eps=AUG_ZSCORE_EPS,
            stage_names=STAGE_NAMES, stage_dims=STAGE_DIMS, point_names=POINT_NAMES,
            lambda_grid=[str(x) if np.isinf(x) else x for x in LAMBDAS.tolist()],
            alpha_grid=ALPHAS.tolist(), diag_var_floor=VAR_FLOOR,
            partitions=dict(K=K_REAL, B1_subblock=f"j mod {N_SUB}", B1_crossfit_block="(j mod 12) mod 3",
                            A1=[0, N_A1], A2=[N_A1, N_A], B=[N_A, K_REAL],
                            filter_halves=[[N_A, HALF_EDGE], [HALF_EDGE, K_REAL]]),
            seeds=dict(ctrl_mixing=CTRL_SEED, noise_salt=noise_man.get("salt")),
            ctrl_mixing=dict(block=CTRL_BLOCK, d_range=list(CTRL_D_RANGE),
                             rule="one Q diag(d) Q^T per detector and block; default_rng(seed), per block: normal "
                                  "64x64 -> QR with the signs of diag(R), then d log-uniform; float32"),
            gimpl=dict(n=GIMPL_N, mu_tol=GIMPL_MU_TOL, zscore_tol=GIMPL_ZSCORE_TOL,
                       sigma_net="std (ddof 1) of the 16 stored E2 mu"),
            inputs=dict(m16_e2=dict(path=str(args.m16_e2.resolve()), sha256=file_sha256(args.m16_e2)),
                        points_manifest_sha256=(file_sha256(args.points_dir / "manifest.json")
                                                if (args.points_dir / "manifest.json").exists() else None),
                        noise_manifest_sha256=file_sha256(args.noise_dir / "manifest.json"),
                        noise_sha256={k: noise_sha[k] for k in keys_used},
                        m16_noise_sha256={k: noise16_sha[k] for k in keys_used}),
            versions=dict(python=platform.python_version(), numpy=np.__version__, torch=torch.__version__,
                          cuda=torch.version.cuda,
                          gpu=torch.cuda.get_device_name(device) if device.type == "cuda" else None),
            scripts_sha256={str(Path(f).resolve().relative_to(PROJECT_ROOT)): file_sha256(f) for f in (
                __file__, sys.modules["scripts.m14.predict_events_npz"].__file__,
                sys.modules["scripts.m13.train_m13_3"].__file__, sys.modules[MODEL_MODULE].__file__)},
            rows=records, wall_s=time.perf_counter() - t_all)
        with (args.out_dir / "manifest.json").open("x") as f:
            json.dump(manifest, f, indent=2, default=str)
        log(f"{status}: {len(records)}/{len(order)} rows, {time.perf_counter() - t_all:.1f} s; "
            f"{args.out_dir / 'manifest.json'}")


if __name__ == "__main__":
    main()
