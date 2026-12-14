#!/usr/bin/env python3
"""M16: E3 row selection and processed Gaussian noise L(n) per PSD key. Local CPU (gw-env).

select-e3   tau30 = m16_common.tau30_newtonian(true chirp mass) of every G3T train and val row (y_<split>.npy of
            <processed>/M13_G3_band1024_w16_500k/m13_13_g3t/fp16_memmap, column 0 = chirp_mass) and its decile with
            the val edges tau_edges_s of the M13.11 selection.json (same rule as m13_11_prepare_rows.select_rows:
            clip(searchsorted(edges[1:-1], tau, 'right'), 0, 9); train tau outside the val range is clipped to
            D1/D10). Writes --out (.npz, must not exist):
              train_long  10 000 train positions of D9-D10, default_rng(SeedSequence([160304, 1])), sorted
              train_mid   10 000 train positions of D5-D6,  default_rng(SeedSequence([160304, 2])), sorted
              val_long, val_mid  all val positions of D9-D10 and D5-D6
            plus <name>_row_ids (original G1 row ids), train_*_block_id (psd_key = str(block_id)), tau_edges_s and
            a meta_json. Positions index y_<split>.npy and X_clean_train.npy / X_val.npy directly. Order guarantee:
            row_ids_<split>.npy of m13_13_g3t/fp16_memmap must equal the G3 fp16_memmap one (byte copies);
            m13_13_g3t/memmap/manifest.json records the sha256 of the G3 row_ids_train.npy whose order
            X_clean_train.npy follows (m13_13_build_g3t.run_merge); its psd_key_train.npy must equal str(block_id)
            of the G1 manifest at row_ids_train; X_clean_train has row_ids_train.size rows; y[:, 0] matches the
            manifest chirp_mass at row_ids; the val deciles are re-derived from y_val and must reproduce tau_edges_s.

noise       For each PSD key (= str(block_id), as generate_m13_6_clean), K realizations of processed noise L(n)
            before the z-score with the chain of generate_m13_6_clean.run_noise_bank: g6.setup (G3 physics), one
            reference row per key (the first manifest row of that block_id, any split; G3-adjusted processing
            window), get_block_psds, build_gaussian_processing_noise, PROCESSOR.process_network, stack_raw,
            to_fp16. Seeds: rng = default_rng(SeedSequence([key_hash(key), salt, k])), key_hash as g6.key_hash;
            seed_ifo = int(rng.integers(0, 2**32 - 1)) for ifo in (H1, L1, V1), k = 0..K-1. The salt must differ
            from the M13.6 bank salt (136101). Keys of any split are accepted.
            Output: --out-dir (must not exist) with noise_<key>.npy (K, 3, 16384) float16 and manifest.json.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import re
import sys
import time

os.environ.setdefault("OMP_NUM_THREADS", "1")

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import m16_common as mc  # noqa: E402
import m16_make_signals as ms  # noqa: E402  (library_versions, sha256_bytes; same G3 setup as the signals)
from src.paths import dataset_processed_dir  # noqa: E402
import scripts.generate_m11_final_G1 as g1  # noqa: E402
from scripts.generate_m11_final_G1 import (DETECTORS, read_psd_intervals, require,  # noqa: E402
                                           resolve_cached_psd_files, sha256_file)
import scripts.m13.generate_m13_G3_whitening as g3  # noqa: E402
import scripts.m13.generate_m13_6_clean as g6  # noqa: E402
from scripts.m13.generate_m13_G2_band import read_g1_contract  # noqa: E402

m11 = ms.m11
G3_DATASET_ID = "M13_G3_band1024_w16_500k"
E3_SEED_TAG = 160304
E3_N_TRAIN = 10_000
E3_POOLS = {"long": ((9, 10), 1), "mid": ((5, 6), 2)}  # name: (deciles, 1-based; SeedSequence stream)
NOISE_SEED_RULE = ("key_hash = int.from_bytes(sha256(psd_key.utf8)[:8], 'big'); "
                   "rng = default_rng(SeedSequence([key_hash, salt, k])); "
                   "seed_ifo = int(rng.integers(0, 2**32 - 1)) for ifo in (H1, L1, V1)")
KEY_RE = re.compile(r"[A-Za-z0-9_.+-]+")


# ---------------------------------------------------------------- select-e3


def deciles(tau, edges):
    """1-based tau30 decile (D1..D10), M13.11 rule (m13_11_prepare_rows.select_rows)."""
    return np.clip(np.searchsorted(edges[1:-1], tau, side="right"), 0, 9) + 1


def run_select_e3(args):
    require(not args.out.exists(), f"--out exists: {args.out}")
    m13 = g3.load_m13_config(m11.DEFAULT_CONFIG)
    require(m13["dataset_id"] == G3_DATASET_ID, f"Unexpected G3 dataset_id {m13['dataset_id']}")
    root, _, _, _, manifest_path, df = read_g1_contract(argparse.Namespace(data_root=args.data_root, manifest=None), m13)
    g6.check_psd_key_per_block(df)
    processed = dataset_processed_dir(root, m13["dataset_id"])
    g3_mm, g3t_mm, g3t_clean = processed / "fp16_memmap", processed / "m13_13_g3t" / "fp16_memmap", \
        processed / "m13_13_g3t" / "memmap"

    edges = np.asarray(json.loads(args.tau_edges_json.read_text())["tau_edges_s"], dtype=np.float64)
    require(edges.shape == (11,) and (np.diff(edges) > 0).all(), "tau_edges_s must be 11 increasing edges")

    ids, tau, dec, checks = {}, {}, {}, {}
    for split in ("train", "val"):
        r = np.load(g3t_mm / f"row_ids_{split}.npy")
        y = np.load(g3t_mm / f"y_{split}.npy", mmap_mode="r")
        require(r.ndim == 1 and (np.diff(r) > 0).all(), f"row_ids_{split} not strictly increasing")
        require(y.shape == (r.size, 3), f"y_{split} shape {y.shape} vs {r.size} row ids")
        require(np.array_equal(r, np.load(g3_mm / f"row_ids_{split}.npy")),
                f"m13_13_g3t row_ids_{split} differs from the G3 fp16_memmap one")
        require(bool((df.loc[r, "split"].astype(str) == split).all()), f"row_ids_{split} not all {split} in manifest")
        mc_true = np.asarray(y[:, 0], dtype=np.float64)  # labels [chirp_mass, total_mass, chi_eff], unstandardized
        rel = np.abs(mc_true / df.loc[r, "chirp_mass"].to_numpy(dtype=np.float64) - 1.0)
        require(float(rel.max()) < 1e-6, f"y_{split}[:, 0] is not the manifest chirp_mass at row_ids "
                                         f"(max rel {rel.max():.2e})")
        ids[split], tau[split] = r, mc.tau30_newtonian(mc_true)
        dec[split] = deciles(tau[split], edges)
        checks[f"y_{split}_vs_manifest_chirp_mass_max_rel"] = float(rel.max())

    # The edges must be the val quantiles of these very rows (M13.11: np.quantile of tau30 of y_val).
    q = np.quantile(tau["val"], np.linspace(0, 1, 11))
    edge_rel = float(np.max(np.abs(q / edges - 1.0)))
    require(edge_rel < 1e-6, f"tau_edges_s are not the val deciles of y_val (max rel {edge_rel:.2e})")
    checks["tau_edges_vs_val_quantiles_max_rel"] = edge_rel

    # X_clean_train order = G3 row_ids_train (m13_13_build_g3t.run_merge), identified by sha256.
    man = json.loads((g3t_clean / "manifest.json").read_text())
    rid_sha = sha256_file(g3_mm / "row_ids_train.npy")
    require(man["g3_memmap"]["row_ids_train_sha256"] == rid_sha, "X_clean_train was merged against another row_ids")
    n_x = np.load(g3t_clean / "X_clean_train.npy", mmap_mode="r").shape[0]
    require(n_x == ids["train"].size, f"X_clean_train has {n_x} rows, row_ids_train {ids['train'].size}")
    block_train = df.loc[ids["train"], "block_id"].astype(str).to_numpy()
    require(np.array_equal(np.load(g3t_clean / "psd_key_train.npy").astype(str), block_train),
            "psd_key_train of X_clean_train differs from str(block_id) at row_ids_train")
    checks.update(row_ids_train_sha256=rid_sha, x_clean_train_rows=int(n_x), psd_key_train_matches_block_id=True)

    out, meta = {"tau_edges_s": edges}, {}
    for name, (decs, stream) in E3_POOLS.items():
        pool = np.flatnonzero(np.isin(dec["train"], decs))
        require(pool.size >= E3_N_TRAIN, f"train pool {name} has {pool.size} < {E3_N_TRAIN} rows")
        rng = np.random.default_rng(np.random.SeedSequence([E3_SEED_TAG, stream]))
        pos = np.sort(rng.choice(pool, E3_N_TRAIN, replace=False))
        vpos = np.flatnonzero(np.isin(dec["val"], decs))
        out.update({f"train_{name}": pos, f"train_{name}_row_ids": ids["train"][pos],
                    f"train_{name}_block_id": block_train[pos],
                    f"val_{name}": vpos, f"val_{name}_row_ids": ids["val"][vpos]})
        meta[name] = dict(deciles=[f"D{d}" for d in decs], seed=f"SeedSequence([{E3_SEED_TAG}, {stream}])",
                          train_pool=int(pool.size), train_selected=E3_N_TRAIN, val_rows=int(vpos.size),
                          train_blocks=int(np.unique(block_train[pos]).size))
        print(f"{name} ({'-'.join(f'D{d}' for d in decs)}): train {E3_N_TRAIN}/{pool.size}, "
              f"{meta[name]['train_blocks']} blocks; val {vpos.size}", flush=True)
    meta.update(created_utc=datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ"),
                args={k: str(v) for k, v in vars(args).items()},
                tau_edges_json_sha256=sha256_file(args.tau_edges_json), g1_manifest=str(manifest_path),
                g3t_fp16_memmap=str(g3t_mm), g3t_clean_memmap=str(g3t_clean),
                positions="index of y_<split>.npy / X_clean_train.npy (train) / X_val.npy (val), sorted",
                tau30="m16_common.tau30_newtonian(y[:, 0])", decile_rule="clip(searchsorted(edges[1:-1], tau, "
                "'right'), 0, 9) + 1", block_id="psd_key = str(block_id) of the G1 manifest",
                checks=checks, script_sha256=sha256_file(__file__))
    out["meta_json"] = np.array(json.dumps(meta, sort_keys=True))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("xb") as f:
        np.savez(f, **out)
    print(f"Written {args.out}", flush=True)


# ---------------------------------------------------------------- noise


def noise_seeds(psd_key, salt, k):
    """g6.bank_seeds with the salt as a parameter."""
    rng = np.random.default_rng(np.random.SeedSequence([g6.key_hash(psd_key), int(salt), int(k)]))
    seeds = {ifo: int(rng.integers(0, 2**32 - 1)) for ifo in DETECTORS}
    require(len(set(seeds.values())) == len(DETECTORS), f"Detector seed collision ({psd_key}, {k})")
    return seeds


def read_keys(args, keys_all):
    if args.keys_file is not None:
        keys = [ln.split("#", 1)[0].strip() for ln in args.keys_file.read_text().splitlines()]
        keys = [k for k in keys if k]
        require(keys and len(set(keys)) == len(keys), f"{args.keys_file}: empty or repeated keys")
        return keys, {"keys_file": str(args.keys_file), "keys_file_sha256": sha256_file(args.keys_file)}
    man = json.loads(args.keys_from_signals_manifest.read_text())
    keys = []
    for rec in man["rows"]:  # rows written by m16_make_signals (excluded rows are not there)
        key = str(keys_all.loc[int(rec["row_index"])])
        # Manifests written before psd_key was recorded lack it; the G1 manifest gives it then.
        require(rec.get("psd_key", key) == key, f"Row {rec['row_index']}: psd_key differs from str(block_id)")
        keys.append(key)
    require(keys, "Signals manifest has no rows")
    return sorted(set(keys)), {"signals_manifest": str(args.keys_from_signals_manifest),
                               "signals_manifest_sha256": sha256_file(args.keys_from_signals_manifest),
                               "signals_row_ids": [int(r["row_index"]) for r in man["rows"]]}


def run_noise(args):
    require(not args.out_dir.exists(), f"--out-dir exists: {args.out_dir}")
    require(args.k >= 1, "--k must be >= 1")
    require(args.salt != g6.BANK_SALT, f"--salt {args.salt} is the M13.6 bank salt")
    gargs = argparse.Namespace(config=m11.DEFAULT_CONFIG, manifest=None, allow_version_mismatch=False,
                               data_root=args.data_root, mode="m16_make_noise")
    root, spec_g1, df, _, _, attrs_for = g6.setup(gargs)
    keys_all = df.block_id.astype(str)
    keys, key_source = read_keys(args, keys_all)
    known = set(keys_all.unique())
    for key in keys:
        require(key in known, f"Unknown psd_key {key!r}")
        require(KEY_RE.fullmatch(key) is not None, f"psd_key {key!r} is not usable as a file name")

    # One reference row per key (first manifest row of the block): PSD interval and G3 processing_start.
    first = keys_all[~keys_all.duplicated(keep="first")]
    ref_index = {k: i for i, k in zip(first.index, first.values)}
    ref = g3.adjust_processing_windows(df.loc[[ref_index[k] for k in keys]], spec_g1)
    ref = ref.set_index(ref.block_id.astype(str), drop=False).loc[keys]
    selected, raw_psd_files = resolve_cached_psd_files(root, ref)

    versions = ms.library_versions()
    scripts_sha = {str(Path(m.__file__).resolve().relative_to(PROJECT_ROOT)): sha256_file(m.__file__)
                   for m in (sys.modules[__name__], g1, g3, g6)}
    args.out_dir.mkdir(parents=True, exist_ok=False)
    print(f"M16 noise: {len(keys)} keys x K={args.k}, salt {args.salt} -> {args.out_dir}", flush=True)
    injector = g1.SignalInjector(config=g1.CONFIG)  # only set_strain_start_time is used
    records, t_all = [], time.perf_counter()
    for key in keys:
        t0 = time.perf_counter()
        row = ref.loc[key]
        psds = g1.get_block_psds(row, long_strains=read_psd_intervals(row, selected), psd_cache={})
        block = np.empty((args.k, len(DETECTORS), g1.CONFIG.length), dtype=np.float16)
        seeds = []
        for k in range(args.k):
            s = noise_seeds(key, args.salt, k)
            noise = g1.build_gaussian_processing_noise(
                psds_proc=psds["proc"], processing_start=float(row["processing_start"]),
                detector_seeds=s, injector=injector)
            L_n = g6.stack_raw(g1.PROCESSOR.process_network(strains=noise, psds=psds["proc"]))
            block[k] = g6.to_fp16(L_n, f"L(n) of key {key}, k={k}")
            seeds.append([s[ifo] for ifo in DETECTORS])
        path = args.out_dir / f"noise_{key}.npy"
        with path.open("xb") as f:
            np.save(f, block)
        dt = time.perf_counter() - t0
        records.append(dict(psd_key=key, file=path.name, sha256=ms.sha256_bytes(path), shape=list(block.shape),
                            ref_row_index=int(ref_index[key]), ref_row_split=str(row["split"]),
                            processing_start=float(row["processing_start"]), k_range=[0, args.k],
                            detector_seeds=seeds, time_s=dt))
        print(f"key {key}: {dt:.1f} s ({dt / args.k:.2f} s/realization)", flush=True)

    provenance = {k: (v if isinstance(v, (str, int, float, bool)) else str(v))
                  for k, v in attrs_for(len(keys) * args.k, {"selection_policy": "m16_noise_keys"}).items()}
    with (args.out_dir / "manifest.json").open("x") as f:
        json.dump(dict(
            created_utc=datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ"),
            args={k: str(v) for k, v in vars(args).items()}, key_source=key_source, keys=keys, K=args.k,
            salt=args.salt, seed_rule=NOISE_SEED_RULE, detector_seed_order=list(DETECTORS),
            psd_key_definition="str(block_id); reference row = first G1 manifest row of the block",
            chain="g6 chain of run_noise_bank: get_block_psds -> build_gaussian_processing_noise -> "
                  "PROCESSOR.process_network -> stack_raw -> to_fp16; L(n) before z-score",
            dtype="float16", library_versions=versions, scripts_sha256=scripts_sha, raw_psd_files=raw_psd_files,
            provenance=provenance, files=records, wall_s=time.perf_counter() - t_all), f, indent=2)
    print(f"Done: {len(keys)} keys in {time.perf_counter() - t_all:.1f} s; manifest {args.out_dir / 'manifest.json'}",
          flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("select-e3")
    p.add_argument("--data-root", type=Path, help="Default: CBC_PE_DATA_ROOT (src.paths.resolve_data_root)")
    p.add_argument("--tau-edges-json", type=Path, required=True, help="M13.11 selection.json (tau_edges_s)")
    p.add_argument("--out", type=Path, required=True, help=".npz; must not exist")
    p = sub.add_parser("noise")
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("--keys-file", type=Path, help="One psd_key per line")
    src.add_argument("--keys-from-signals-manifest", type=Path, help="manifest.json of m16_make_signals")
    p.add_argument("--k", type=int, required=True)
    p.add_argument("--salt", type=int, required=True)
    p.add_argument("--out-dir", type=Path, required=True, help="Must not exist; created")
    p.add_argument("--data-root", type=Path, help="Default: CBC_PE_DATA_ROOT (src.paths.resolve_data_root)")
    args = parser.parse_args()
    if args.cmd == "select-e3":
        run_select_e3(args)
    else:
        run_noise(args)


if __name__ == "__main__":
    main()
