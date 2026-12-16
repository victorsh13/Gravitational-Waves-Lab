#!/usr/bin/env python3
"""M16: network predictions on composed inputs (clean signal + processed noise realization, z-scored). VM / GPU.

Model, label scaler and output split are imported from scripts/m14/predict_events_npz.py (load_model,
load_label_scaler, split_output) and the batches go through src.models.evaluate.extract_predictions_and_embeddings,
as there. Checkpoint: <data_root>/models/checkpoints/M13_3/<tag>_final.pt, the rule of
scripts/m13/m13_5_check_and_predict.py:215,220 (= train_m13_3.py:590,594); its checkpoint_tag must equal --checkpoint-tag.
Composition and z-score: scripts.m13.train_m13_3.augment_on_gpu (train_m13_3.py:259-268), imported, with
sign = +1 and no time reversal: x.float() + 1 * noise.float() (noise float16 -> float32 on the device), mean and
population std over time per detector, (x - mean) / (std + 1e-6), float32. The model must not normalize again
(input_normalization.enabled false, already_normalized true).

--mode e2 (--packed of m16_pack_net_inputs.py, --noise-dir with noise_<key>.npy (256, 3, 16384) float16):
  for each row, available point (9), condition (m16_common.CONDITIONS: the 6 net_conditions where net_mask, plus
  COH0.25 and COH0.5 for every available point) and realization j = 0..255:
    non-COH: x = net_signals[row, point, condition] (float32);
    COH: x = full * cos(phi_j) - H(full) * sin(phi_j) (m16_common.apply_coh) with full = net_signals[row, point,
         "full"], H(full) = net_hilbert_imag[row, point], phi_j = coh_phase(coh_segment_weights(N, FS,
         t_arrival_idx[row], L), coh_alphas(row_index, j, K)); phi, cos and sin in float64 on the CPU once per batch
         (they depend on row and j only), cos and sin cast to float32 and applied to the 9 points in float32;
         checked against the float64 apply_coh (rel < 1e-6) in the first batch of the first row of each COH;
    X = z-score(x + noise_j of the key of the row).
  Rows are grouped by psd_key; the noise of one key at a time is on the device. Batches over j (--batch-size).
  Output mu (n_rows, 9, 8, 256, 3) float32, physical units (y_mean, y_std of the checkpoint), NaN where not applied;
  with --save-sigma also sigma2_diag (diag Sigma, physical units^2) of the same shape.
--mode e3 (--e3-npz of m16_make_noise.py select-e3, --noise-dir with train-key noise_<key>.npy (16, 3, 16384)):
  The checkpoint dataset_id must be M13_G3_band1024_w16_500k or below it (G3T: .../m13_13_g3t), and its train and
  val rows (stored row_ids_<split>, else those of its dataset) must be the m13_13_g3t row_ids.
  train_long / train_mid: X = z-score(X_clean_train[position] + noise realization k of the row key),
    k = default_rng(SeedSequence([160304, 3, row_id])).integers(16) (one k for the three detectors), no sign flip
    or time reversal; X_clean_train memory-mapped, positions read in increasing order by batches.
  val_long / val_mid: X_val[position] as stored (already z-scored; float16 -> float32 exact).
  Output mu (n, 3) physical, truth (y_train / y_val, physical, order checked with row_ids), group, row_ids,
  positions, noise_k (-1 for val); with --save-sigma, sigma2_diag (n, 3).
Both modes print the rate (inputs/s) every 50 batches and write <out stem>_manifest.json next to --out and a log
in logs/m16/. --out and the manifest must not exist.

PyTorch 1.9.1, Python 3.9 compatible; no new dependencies.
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
import scipy
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import m16_common as mc  # noqa: E402
from src.paths import dataset_processed_dir, resolve_data_root, resolve_processed_artifact  # noqa: E402
from src.models.evaluate import extract_predictions_and_embeddings  # noqa: E402
from scripts.m14.predict_events_npz import (LABELS, file_sha256, load_label_scaler, load_model,  # noqa: E402
                                            require, split_output)
from scripts.m13.train_m13_3 import AUG_ZSCORE_EPS, augment_on_gpu  # noqa: E402

CKPT_SUBDIR = "M13_3"
G3_DATASET_ID = "M13_G3_band1024_w16_500k"  # as m16_make_noise.G3_DATASET_ID (select-e3)
E2_N_REAL = 256
COH_F32_RTOL = 1e-6  # float32 COH composition vs the float64 m16_common.apply_coh
# Accepted checkpoint dataset_id: the G3 one or a subdirectory of it, e.g. "M13_G3_band1024_w16_500k/m13_13_g3t"
# of the G3T trainings (configs/experiments/m14/train_m14_5a_4aG3T_fullcov_s123.json:4).
E3_SEED_TAG = 160304  # m16_make_noise.E3_SEED_TAG; streams 1, 2 select rows, stream 3 picks the noise realization
E3_NOISE_STREAM = 3
E3_N_REAL = 16
E3_GROUPS = ["train_long", "train_mid", "val_long", "val_mid"]
RATE_EVERY = 50


class Runner:
    """Composition + z-score (augment_on_gpu) and forward pass; counts batches and prints the rate."""

    def __init__(self, model, device, y_mean, y_std, log):
        self.model, self.device, self.log = model, device, log
        self.y_mean, self.y_std = y_mean, y_std
        self.k = len(LABELS)
        self.n_batches = self.n_inputs = 0
        self.t0 = self.t_last = time.perf_counter()
        self.n_last = 0

    def compose(self, xc, nz):
        """xc (n or 1, 3, T) tensor (clean, float16/float32), nz (n, 3, T) float16 tensor: z-scored float32 X."""
        n, c = nz.shape[0], nz.shape[1]
        sign = torch.ones((n, c), dtype=torch.float32)
        rev = torch.zeros((n, c), dtype=torch.bool)
        return augment_on_gpu(xc, nz, sign, rev, self.device)

    def forward(self, X):
        """X (n, 3, T) float32 network input: (mu, sigma2_diag or None), physical units, float32."""
        out, _, _ = extract_predictions_and_embeddings(
            model=self.model, loader=[(X, torch.zeros(X.shape[0], self.k))], device=self.device)
        mu, sigma, _ = split_output(self.model, out, self.k)
        mu = np.asarray(mu, dtype=np.float32) * self.y_std + self.y_mean
        s2 = None if sigma is None else (np.asarray(sigma, dtype=np.float32) * self.y_std) ** 2
        self.n_batches += 1
        self.n_inputs += X.shape[0]
        if self.n_batches % RATE_EVERY == 0:
            t = time.perf_counter()
            self.log(f"batch {self.n_batches}: {self.n_inputs} inputs; {(self.n_inputs - self.n_last) / (t - self.t_last):.1f}"
                     f" inputs/s (last {RATE_EVERY}), {self.n_inputs / (t - self.t0):.1f} inputs/s (total)")
            self.t_last, self.n_last = t, self.n_inputs
        return mu, s2


def load_noise(path, n_real):
    a = np.load(path)
    require(a.dtype == np.float16 and a.shape == (n_real, 3, mc.N_SAMPLES), f"{path}: {a.dtype} {a.shape}")
    return a


# ---------------------------------------------------------------- e2


def run_e2(args, runner, log, inputs):
    with np.load(args.packed, allow_pickle=False) as z:
        packed_meta = json.loads(str(z["meta_json"]))
        row_index = z["row_index"].astype(np.int64)
        psd_key = z["psd_key"].astype(str)
        net_conditions = z["net_conditions"].astype(str)
        point_names = z["point_names"].astype(str)
        net_mask = z["net_mask"].astype(bool)
        point_available = z["point_available"].astype(bool)
        t_arrival_idx = z["t_arrival_idx"]
        net_signals = z["net_signals"]
        himag = z["net_hilbert_imag"]
    inputs["packed"] = dict(path=str(args.packed.resolve()), sha256=file_sha256(args.packed),
                            signals_manifest_sha256=packed_meta.get("signals_manifest_sha256"),
                            rows_file_sha256=packed_meta.get("rows_file_sha256"))
    nR = row_index.size
    require(all(list(c) == mc.NON_COH_CONDITIONS for c in net_conditions),
            f"net_conditions differ from m16_common.NON_COH_CONDITIONS {mc.NON_COH_CONDITIONS}")
    require(all(list(p) == list(point_names[0]) for p in point_names), "point_names differ between rows")
    nP, nC, N = point_names.shape[1], len(mc.CONDITIONS), mc.N_SAMPLES
    require(net_signals.shape == (nR, nP, len(mc.NON_COH_CONDITIONS), 3, N) and himag.shape == (nR, nP, 3, N),
            f"net_signals {net_signals.shape}, net_hilbert_imag {himag.shape}")
    i_full = mc.NON_COH_CONDITIONS.index("full")
    # COH is built from the "full" signal of every available point: its mask must be the availability.
    require(np.array_equal(net_mask[:, :, i_full], point_available), "net_mask[full] != point_available")
    require(not (net_mask & ~point_available[:, :, None]).any(), "net_mask set for an unavailable point")

    J = E2_N_REAL
    mu = np.full((nR, nP, nC, J, 3), np.nan, dtype=np.float32)
    s2 = np.full_like(mu, np.nan) if args.save_sigma else None
    applied = np.zeros((nR, nP, nC), dtype=bool)
    noise_sha = {}
    coh_checked, coh_rel = set(), {}
    keys = sorted(set(psd_key.tolist()))
    log(f"e2: {nR} rows, {len(keys)} keys, {nP} points, {nC} conditions, {J} realizations, batch {args.batch_size}")
    for ik, key in enumerate(keys):
        path = args.noise_dir / f"noise_{key}.npy"
        noise_sha[key] = file_sha256(path)
        noise_dev = torch.from_numpy(load_noise(path, J)).to(runner.device)  # one key at a time on the device
        for r in np.flatnonzero(psd_key == key):
            t_row = time.perf_counter()
            avail = np.flatnonzero(point_available[r])
            for c, cond in enumerate(mc.CONDITIONS):
                coh = cond in mc.COH_CONDITIONS
                if coh:
                    pts = avail
                    weights = mc.coh_segment_weights(N, mc.FS, t_arrival_idx[r], mc.COH_SEG_S[cond])
                    full = np.ascontiguousarray(net_signals[r, pts, i_full], dtype=np.float32)  # (P, 3, N)
                    him = np.ascontiguousarray(himag[r, pts], dtype=np.float32)
                else:
                    ci = mc.NON_COH_CONDITIONS.index(cond)
                    pts = avail[net_mask[r, avail, ci]]
                    x_dev = {p: torch.from_numpy(np.ascontiguousarray(net_signals[r, p, ci], dtype=np.float32))
                             .to(runner.device)[None] for p in pts}
                if pts.size == 0:
                    continue
                for j0 in range(0, J, args.batch_size):
                    j1 = min(j0 + args.batch_size, J)
                    nz = noise_dev[j0:j1]
                    if coh:
                        phi = np.stack([mc.coh_phase(weights, mc.coh_alphas(row_index[r], j, len(weights)))
                                        for j in range(j0, j1)])  # (n, 3, N) float64; depends on row and j only
                        # cos, sin once per batch in float64, then float32, shared by the points theta.
                        cphi, sphi = np.cos(phi).astype(np.float32), np.sin(phi).astype(np.float32)
                    for ip, p in enumerate(pts):
                        if coh:
                            x = full[ip] * cphi - him[ip] * sphi  # float32 form of mc.apply_coh, (n, 3, N)
                            if cond not in coh_checked:
                                # First batch of the first row of this COH condition: against the float64
                                # m16_common.apply_coh, relative to the peak amplitude.
                                ref = mc.apply_coh(full[ip], him[ip], phi)
                                rel = float(np.abs(x - ref).max() / np.abs(ref).max())
                                require(rel < COH_F32_RTOL, f"COH float32 vs float64: rel {rel:.2e} >= {COH_F32_RTOL}")
                                coh_rel[cond] = max(coh_rel.get(cond, 0.0), rel)
                            xc = torch.from_numpy(x).to(runner.device)
                        else:
                            xc = x_dev[p].expand(j1 - j0, 3, N)
                        m, v = runner.forward(runner.compose(xc, nz))
                        mu[r, p, c, j0:j1] = m
                        if s2 is not None:
                            require(v is not None, "--save-sigma: the model has no Sigma")
                            s2[r, p, c, j0:j1] = v
                    if coh and cond not in coh_checked:
                        coh_checked.add(cond)
                        log(f"COH float32 check {cond} (row {row_index[r]}, j {j0}..{j1 - 1}, {pts.size} points): "
                            f"max rel {coh_rel[cond]:.2e} < {COH_F32_RTOL:g}")
                applied[r, pts, c] = True
            log(f"key {key} ({ik + 1}/{len(keys)}), row {row_index[r]}: {time.perf_counter() - t_row:.1f} s")
        del noise_dev
        if runner.device.type == "cuda":
            torch.cuda.empty_cache()
    require(np.isfinite(mu[applied]).all(), "Nonfinite mu")
    inputs["noise"] = dict(dir=str(args.noise_dir.resolve()), files_sha256=noise_sha)
    inputs["coh_float32_check"] = dict(rtol=COH_F32_RTOL, max_rel=coh_rel,
                                       definition="max|x32 - apply_coh64| / max|apply_coh64|, first batch of the "
                                                  "first row, all points, per COH condition")
    out = dict(mu=mu, applied=applied, conditions=np.array(mc.CONDITIONS), point_names=point_names[0],
               row_index=row_index, psd_key=psd_key, n_realizations=np.array(J))
    if s2 is not None:
        out["sigma2_diag"] = s2
    return out


# ---------------------------------------------------------------- e3


def run_e3(args, runner, data_root, checkpoint, log, inputs):
    ck_ds = checkpoint["config"]["dataset"]
    ck_id = str(ck_ds["dataset_id"])
    require(ck_id == G3_DATASET_ID or ck_id.startswith(G3_DATASET_ID + "/"),
            f"Checkpoint dataset_id {ck_id} is not {G3_DATASET_ID} nor below it")
    # allow_pickle=True: own file (m16_make_noise.py select-e3), whose train_*_block_id arrays are object
    # (pandas .astype(str).to_numpy(), m16_make_noise.py:118). They are turned into str at once.
    with np.load(args.e3_npz, allow_pickle=True) as z:
        sel = {k: np.asarray(z[k]) for k in z.files}
    for k in sel:
        if sel[k].dtype == object:
            require(k.endswith("_block_id"), f"e3 npz: unexpected object array {k}")
            sel[k] = sel[k].astype(str)
    inputs["e3_npz"] = dict(path=str(args.e3_npz.resolve()), sha256=file_sha256(args.e3_npz))
    # Same locations as m16_make_noise.run_select_e3 (m16_make_noise.py:84-85).
    processed = dataset_processed_dir(data_root, G3_DATASET_ID)
    g3_mm, g3t_mm, g3t_clean = processed / "fp16_memmap", processed / "m13_13_g3t" / "fp16_memmap", \
        processed / "m13_13_g3t" / "memmap"
    row_ids = {s: np.load(g3t_mm / f"row_ids_{s}.npy") for s in ("train", "val")}
    y = {s: np.load(g3t_mm / f"y_{s}.npy", mmap_mode="r") for s in ("train", "val")}
    # Rows of the checkpoint: stored row_ids_<split> if any; otherwise those of its dataset, as the trainer reads
    # them (train_m13_3.py:630-638: <processed>/<dataset_id>/fp16_memmap/row_ids_<split>.npy == sort(<split>_idx)
    # of the split file). They must be the m13_13_g3t rows used here.
    ck_mm = dataset_processed_dir(data_root, ck_id) / "fp16_memmap"
    split_path = resolve_processed_artifact(data_root=data_root, dataset_id=ck_id, file_name=ck_ds["split_file"])
    with np.load(split_path) as sp:
        split_idx = {s: np.sort(sp[f"{s}_idx"].astype(np.int64)) for s in ("train", "val")}
    ck_rows_source = {}
    for s in ("train", "val"):
        if f"row_ids_{s}" in checkpoint:
            ck_rows = np.asarray(checkpoint[f"row_ids_{s}"], dtype=np.int64)
            ck_rows_source[s] = "checkpoint"
        else:
            ck_rows = np.load(ck_mm / f"row_ids_{s}.npy").astype(np.int64)
            ck_rows_source[s] = str(ck_mm / f"row_ids_{s}.npy")
            require(np.array_equal(ck_rows, split_idx[s]), f"{ck_mm}/row_ids_{s}.npy != sort({s}_idx) of {split_path}")
        require(np.array_equal(ck_rows, row_ids[s]), f"Checkpoint {s} rows ({ck_rows_source[s]}) != m13_13_g3t row_ids_{s}")
    inputs["checkpoint_rows"] = dict(dataset_id=ck_id, source=ck_rows_source, split_file=str(split_path),
                                     split_file_sha256=file_sha256(split_path))
    # Order contract of select-e3: X_clean_train follows the G3 row_ids_train (sha256 in its merge manifest).
    # If the G3 memmap is absent (VM: only the G3T memmaps), the g3t row_ids_train must carry the same sha256 that
    # the merge manifest records for the G3 one (the fingerprint select-e3 checks).
    man = json.loads((g3t_clean / "manifest.json").read_text())
    g3_rid_path = g3_mm / "row_ids_train.npy"
    if g3_rid_path.exists():
        require(np.array_equal(row_ids["train"], np.load(g3_rid_path)), "g3t row_ids_train != G3 one")
        rid_sha = file_sha256(g3_rid_path)
        rid_check = f"array_equal with {g3_rid_path}; its sha256 == merge manifest g3_memmap.row_ids_train_sha256"
    else:
        rid_sha = file_sha256(g3t_mm / "row_ids_train.npy")
        rid_check = (f"{g3_rid_path} absent; sha256 of {g3t_mm / 'row_ids_train.npy'} == merge manifest "
                     f"g3_memmap.row_ids_train_sha256")
    require(man["g3_memmap"]["row_ids_train_sha256"] == rid_sha, "X_clean_train was merged against another row_ids")
    log(f"e3 row_ids_train check: {rid_check}")
    Xc = np.load(g3t_clean / "X_clean_train.npy", mmap_mode="r")
    Xv = np.load(g3t_mm / "X_val.npy", mmap_mode="r")
    psd_key_train = np.load(g3t_clean / "psd_key_train.npy").astype(str)
    for s, X in (("train", Xc), ("val", Xv)):
        require(X.dtype == np.float16 and X.shape == (row_ids[s].size, 3, mc.N_SAMPLES), f"X {s}: {X.dtype} {X.shape}")
        require(y[s].shape == (row_ids[s].size, len(LABELS)), f"y_{s} {y[s].shape}")
    inputs["g3t"] = dict(processed=str(processed), row_ids_train_sha256=rid_sha, row_ids_train_check=rid_check,
                         row_ids_val_sha256=file_sha256(g3t_mm / "row_ids_val.npy"),
                         y_train_sha256=file_sha256(g3t_mm / "y_train.npy"),
                         y_val_sha256=file_sha256(g3t_mm / "y_val.npy"),
                         x_clean_train_manifest_sha256=file_sha256(g3t_clean / "manifest.json"),
                         psd_key_train_sha256=file_sha256(g3t_clean / "psd_key_train.npy"),
                         x_clean_train_shape=list(Xc.shape), x_val_shape=list(Xv.shape),
                         note="X_clean_train.npy and X_val.npy not hashed (size); order checked through row_ids")

    mus, s2s, truths, groups, rids, poss, ks, keys_out = [], [], [], [], [], [], [], []
    noise_sha = {}
    for g in E3_GROUPS:
        split = g.split("_")[0]
        pos = sel[g].astype(np.int64)
        rid = sel[f"{g}_row_ids"].astype(np.int64)
        require(pos.ndim == 1 and pos.size == rid.size and (np.diff(pos) > 0).all(), f"{g}: positions not increasing")
        require(np.array_equal(row_ids[split][pos], rid), f"{g}: row_ids at the positions differ from the e3 npz")
        if split == "train":
            key = sel[f"{g}_block_id"].astype(str)
            require(np.array_equal(psd_key_train[pos], key), f"{g}: psd_key_train != block_id of the e3 npz")
            k = np.array([np.random.default_rng(np.random.SeedSequence([E3_SEED_TAG, E3_NOISE_STREAM, int(i)]))
                          .integers(E3_N_REAL) for i in rid], dtype=np.int64)
        else:
            key, k = np.array([""] * pos.size), np.full(pos.size, -1, dtype=np.int64)
        log(f"e3 {g}: {pos.size} rows")
        for b0 in range(0, pos.size, args.batch_size):
            b1 = min(b0 + args.batch_size, pos.size)
            pb = pos[b0:b1]
            if split == "train":
                xc = torch.from_numpy(np.ascontiguousarray(Xc[pb]))  # float16; increasing positions
                nz = []
                for kk, kb in zip(key[b0:b1], k[b0:b1]):
                    path = args.noise_dir / f"noise_{kk}.npy"
                    if kk not in noise_sha:
                        noise_sha[kk] = file_sha256(path)
                    a = np.load(path, mmap_mode="r")
                    require(a.dtype == np.float16 and a.shape == (E3_N_REAL, 3, mc.N_SAMPLES), f"{path}: {a.dtype} {a.shape}")
                    nz.append(np.array(a[kb]))
                    del a
                m, v = runner.forward(runner.compose(xc, torch.from_numpy(np.stack(nz))))
            else:
                X = torch.from_numpy(np.asarray(Xv[pb], dtype=np.float32)).to(runner.device)  # fp16 -> fp32 exact
                m, v = runner.forward(X)
            mus.append(m)
            if args.save_sigma:
                require(v is not None, "--save-sigma: the model has no Sigma")
                s2s.append(v)
        truths.append(np.asarray(y[split][pos]))
        groups.append(np.array([g] * pos.size))
        rids.append(rid)
        poss.append(pos)
        ks.append(k)
        keys_out.append(key)
    mu = np.concatenate(mus).astype(np.float32)
    require(np.isfinite(mu).all(), "Nonfinite mu")
    inputs["noise"] = dict(dir=str(args.noise_dir.resolve()), files_sha256=noise_sha)
    out = dict(mu=mu, truth=np.concatenate(truths), group=np.concatenate(groups), row_ids=np.concatenate(rids),
               positions=np.concatenate(poss), noise_k=np.concatenate(ks), psd_key=np.concatenate(keys_out),
               noise_rule=np.array(f"k = default_rng(SeedSequence([{E3_SEED_TAG}, {E3_NOISE_STREAM}, row_id]))"
                                   f".integers({E3_N_REAL}); same k for the three detectors"))
    if args.save_sigma:
        out["sigma2_diag"] = np.concatenate(s2s).astype(np.float32)
    return out


# ---------------------------------------------------------------- main


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--checkpoint-tag", required=True, help="<data_root>/models/checkpoints/M13_3/<tag>_final.pt")
    p.add_argument("--mode", required=True, choices=["e2", "e3"])
    p.add_argument("--out", type=Path, required=True, help=".npz; must not exist")
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--device", default=None, help="Default: cuda if available, else cpu")
    p.add_argument("--data-root", type=Path, default=None, help="Precedence: CLI, CBC_PE_DATA_ROOT, default")
    p.add_argument("--noise-dir", type=Path, required=True, help="noise_<key>.npy of m16_make_noise")
    p.add_argument("--packed", type=Path, help="e2: npz of m16_pack_net_inputs.py")
    p.add_argument("--e3-npz", type=Path, help="e3: npz of m16_make_noise.py select-e3")
    p.add_argument("--save-sigma", action="store_true", help="Also save diag Sigma (physical units^2)")
    args = p.parse_args()
    manifest_path = args.out.with_name(args.out.stem + "_manifest.json")
    require(not args.out.exists() and not manifest_path.exists(), f"Output exists: {args.out} or {manifest_path}")
    require(args.batch_size > 0, "--batch-size must be positive")
    require((args.mode == "e2") == (args.packed is not None) and (args.mode == "e3") == (args.e3_npz is not None),
            "--packed goes with --mode e2 only and --e3-npz with --mode e3 only")

    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    log_path = PROJECT_ROOT / "logs" / "m16" / f"m16_infer_composed_{args.mode}_{stamp}.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    log_f = log_path.open("x")

    def log(msg):
        print(msg, flush=True)
        log_f.write(msg + "\n")
        log_f.flush()

    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    data_root = resolve_data_root(cli_data_root=args.data_root)
    checkpoint_path = data_root / "models" / "checkpoints" / CKPT_SUBDIR / f"{args.checkpoint_tag}_final.pt"
    log(f"M16 infer {args.mode}: {checkpoint_path} on {device} (torch {torch.__version__}); log {log_path}")
    checkpoint, model_config, model = load_model(checkpoint_path, device)
    require(str(checkpoint.get("checkpoint_tag")) == args.checkpoint_tag,
            f"checkpoint_tag {checkpoint.get('checkpoint_tag')} != {args.checkpoint_tag}")
    y_mean, y_std, stats_path = load_label_scaler(checkpoint, data_root)
    norm = model_config.get("input_normalization", {"enabled": False})
    # X is z-scored here (e2, e3 train) or stored z-scored (e3 val): the model must not normalize again.
    require(not norm.get("enabled", False) and norm.get("already_normalized", False),
            f"Model input_normalization must be disabled and already_normalized: {norm}")
    require("eps" not in norm or float(norm["eps"]) == AUG_ZSCORE_EPS, f"Model eps {norm.get('eps')} != {AUG_ZSCORE_EPS}")
    log(f"input_normalization {norm}; y_mean {y_mean.tolist()}, y_std {y_std.tolist()}")

    runner = Runner(model, device, y_mean, y_std, log)
    inputs = {}
    t0 = time.perf_counter()
    if args.mode == "e2":
        out = run_e2(args, runner, log, inputs)
    else:
        out = run_e3(args, runner, data_root, checkpoint, log, inputs)
    wall = time.perf_counter() - t0
    log(f"Done: {runner.n_inputs} inputs in {runner.n_batches} batches, {wall:.1f} s "
        f"({runner.n_inputs / max(wall, 1e-9):.1f} inputs/s)")

    manifest = dict(
        created_utc=stamp, mode=args.mode, args={k: str(v) for k, v in vars(args).items()},
        checkpoint_tag=args.checkpoint_tag, checkpoint_file=str(checkpoint_path),
        checkpoint_sha256=file_sha256(checkpoint_path), checkpoint_epoch=int(checkpoint.get("epoch", -1)),
        dataset_id=checkpoint["config"]["dataset"]["dataset_id"], label_stats_path=str(stats_path),
        label_names=LABELS, y_mean=y_mean.tolist(), y_std=y_std.tolist(), units="physical (mu * y_std + y_mean)",
        input_normalization=norm, composition="scripts.m13.train_m13_3.augment_on_gpu, sign = +1, no time reversal",
        zscore_eps=AUG_ZSCORE_EPS, batch_size=args.batch_size, inputs=inputs,
        versions=dict(python=platform.python_version(), numpy=np.__version__, scipy=scipy.__version__,
                      torch=torch.__version__, cuda=torch.version.cuda,
                      gpu=torch.cuda.get_device_name(device) if device.type == "cuda" else None),
        scripts_sha256={str(Path(f).resolve().relative_to(PROJECT_ROOT)): file_sha256(f) for f in (
            __file__, mc.__file__, sys.modules["scripts.m14.predict_events_npz"].__file__,
            sys.modules["scripts.m13.train_m13_3"].__file__)},
        n_inputs=runner.n_inputs, n_batches=runner.n_batches, wall_s=wall, log=str(log_path), output=str(args.out))
    out.update(label_names=np.array(LABELS), y_mean=y_mean, y_std=y_std,
               manifest_json=np.array(json.dumps(manifest, sort_keys=True, default=str)))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("xb") as f:
        np.savez(f, **out)
    with manifest_path.open("x") as f:
        json.dump(manifest, f, indent=2, default=str)
    log(f"Written {args.out} and {manifest_path}")
    log_f.close()


if __name__ == "__main__":
    main()
