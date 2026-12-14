#!/usr/bin/env python3
"""M16: pack the network inputs of the m16_make_signals rows into one uncompressed npz (local CPU).

For each row index of --rows-file (order kept), reads --signals-dir/row_<index:06d>.npz and copies only what
m16_infer_composed.py needs (PACK_KEYS), stacked along a new first axis (row). Requires every row of --rows-file
to have its file, to be among the written rows of --signals-dir/manifest.json and not among its excluded_rows;
otherwise stops without writing. Records the sha256 of every source file, of the manifest and of --rows-file.

Output: --out (.npz, np.savez, no compression; must not exist).
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path

import numpy as np

PACK_KEYS = ["row_index", "psd_key", "net_signals", "net_mask", "net_conditions", "net_hilbert_imag",
             "t_arrival_idx", "condition_applicable", "point_names", "point_available", "point_params",
             "point_delta_chirp_mass", "point_delta_chi", "tau30", "theta_true"]


def require(condition, message):
    if not condition:
        raise SystemExit(f"ERROR: {message}")


def sha256_file(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def read_rows_file(path):
    """Same parsing rule as m16_make_signals.read_rows_file (m16_make_signals.py:666-674); not imported because
    that module needs pycbc."""
    out = []
    for line in Path(path).read_text().splitlines():
        line = line.split("#", 1)[0].strip()
        if line:
            out.append(int(line))
    require(out and len(set(out)) == len(out), f"{path}: empty or repeated row indices")
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--signals-dir", type=Path, required=True, help="--out-dir of m16_make_signals")
    p.add_argument("--rows-file", type=Path, required=True, help="One row index per line")
    p.add_argument("--out", type=Path, required=True, help=".npz; must not exist")
    args = p.parse_args()
    require(not args.out.exists(), f"--out exists: {args.out}")

    rows = read_rows_file(args.rows_file)
    man_path = args.signals_dir / "manifest.json"
    require(man_path.exists(), f"Missing {man_path}")
    man = json.loads(man_path.read_text())
    excluded = sorted(set(rows) & {int(i) for i in man.get("excluded_rows", [])})
    require(not excluded, f"Rows excluded by m16_make_signals: {excluded}")
    written = {int(r["row_index"]) for r in man["rows"]}
    not_written = [i for i in rows if i not in written]
    require(not not_written, f"Rows absent from the signals manifest: {not_written}")
    paths = [args.signals_dir / f"row_{i:06d}.npz" for i in rows]
    missing = [str(q) for q in paths if not q.exists()]
    require(not missing, f"Missing row files: {missing}")

    n = len(rows)
    out, sources = {}, []
    for r, (i, path) in enumerate(zip(rows, paths)):
        with np.load(path, allow_pickle=False) as z:
            absent = [k for k in PACK_KEYS if k not in z.files]
            require(not absent, f"{path.name}: missing keys {absent}")
            require(int(z["row_index"]) == i, f"{path.name}: row_index {int(z['row_index'])} != {i}")
            for k in PACK_KEYS:
                a = np.asarray(z[k])
                if r == 0:
                    out[k] = np.empty((n,) + a.shape, dtype=a.dtype)
                require(a.shape == out[k].shape[1:], f"{path.name}: {k} shape {a.shape} != {out[k].shape[1:]}")
                if a.dtype.kind == "U":
                    # Would be truncated silently by the assignment.
                    require(a.dtype.itemsize <= out[k].dtype.itemsize,
                            f"{path.name}: {k} string longer than in the first row")
                else:
                    require(a.dtype == out[k].dtype, f"{path.name}: {k} dtype {a.dtype} != {out[k].dtype}")
                out[k][r] = a
        sources.append(dict(row_index=i, file=path.name, sha256=sha256_file(path)))
        print(f"[{r + 1}/{n}] row {i}", flush=True)

    out["source_files"] = np.array([s["file"] for s in sources])
    out["source_sha256"] = np.array([s["sha256"] for s in sources])
    meta = dict(created_utc=datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ"),
                args={k: str(v) for k, v in vars(args).items()}, n_rows=n, row_order="--rows-file",
                keys=PACK_KEYS, signals_manifest_sha256=sha256_file(man_path),
                signals_created_utc=man.get("created_utc"), rows_file_sha256=sha256_file(args.rows_file),
                numpy_version=np.__version__, script_sha256=sha256_file(__file__), sources=sources)
    out["meta_json"] = np.array(json.dumps(meta, sort_keys=True))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("xb") as f:
        np.savez(f, **out)
    print(f"Written {args.out}: {n} rows; net_signals {out['net_signals'].shape} {out['net_signals'].dtype}",
          flush=True)


if __name__ == "__main__":
    main()
