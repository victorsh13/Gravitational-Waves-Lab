#!/usr/bin/env python3
"""M16: rows of one M13.11 regime that enter the final analysis, one row index per line. Local, read-only.

Reproduces the row logic of notebooks/m13/M13_11_analysis.ipynb (final analysis, N_PER_REGIME = 60):
  constants   cell 1 (PE_DIR_NAME, REPEAT_NLIVE = 1000) and cell 2 (REGIMES, TEST_POSITIONS = (40, 43),
              REPEAT_DIR_NAME = PE_DIR_NAME with _nlive500_ -> _nlive1000_);
  bank        cell 9 (id 4f39fb4d), bank_rows / test_rows (= m13_11_run_pe): first n positions of the regime in
              selection.json, without the amendment-5 test rows (positions 41-43 of each regime and the longest row of
              the long regime; amendment 9);
  missed mode cell 9 apply_missed_rule and cell 13 (id 22b0c9e5): every bank row must have its nlive-500 row_<i>.json
              with sampler_missed_mode checked (not None, no truth_check_error), else stop; a row with
              sampler_missed_mode = True uses its nlive-1000 repetition if that one is checked and False, is excluded
              if it persists, and stops the script if it is not repeated or not checked;
  truncation  rows with is_truncated (of the record in use) are left out (the notebook keeps them only outside the
              primary set). relbin_ok must be True in every row written (primary = not is_truncated and relbin_ok,
              cell 9 records_to_table); otherwise the script stops instead of choosing.
Data: --rows-dir = rom_rows_<UTC> (selection.json; rows.jsonl for block_id = PSD key) and its PE subdirectories.
Checks (stop on failure): long regime with --n-per-regime 60 gives 56 rows; every row has row_<i>.npz of the PE in use;
none is an amendment-5 test row; none is_truncated.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

PE_DIR_NAME = "pe_8s_marg_ns5000_nlive500_walks100_eps0.03_dinverse_square"  # notebook cell 1 (amendment 7)
REPEAT_NLIVE = 1000                                                            # notebook cell 1
REPEAT_DIR_NAME = PE_DIR_NAME.replace("_nlive500_", f"_nlive{REPEAT_NLIVE}_")  # notebook cell 2
REGIMES = ("short", "medium", "long")
TEST_POSITIONS = (40, 43)
EXPECTED_LONG_60 = 56


def require(cond, msg):
    if not cond:
        raise SystemExit(f"ERROR: {msg}")


def regime_ids(selection, k):
    return [r["row_index"] for r in selection["rows"] if r["regime"] == k]


def test_rows(selection):
    """Notebook cell 9 test_rows (= m13_11_run_pe.test_rows, amendment 5)."""
    out = {k: regime_ids(selection, k)[slice(*TEST_POSITIONS)] for k in REGIMES}
    out["long"] = out["long"] + [selection["timing_row_longest_long_regime"]["row_index"]]
    return {i for v in out.values() for i in v}


def bank_rows(selection, n_per_regime):
    """Notebook cell 9 bank_rows (amendments 8.6 and 9)."""
    test = test_rows(selection)
    return {k: [i for i in regime_ids(selection, k)[:n_per_regime] if i not in test] for k in REGIMES}


def load_record(d, i):
    js = d / f"row_{i:06d}.json"
    return json.loads(js.read_text()) if js.exists() else None


def unchecked(rec):
    return rec.get("sampler_missed_mode") is None or rec.get("truth_check_error") is not None


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--rows-dir", type=Path, required=True, help="rom_rows_20261106T173402Z of M13.11")
    parser.add_argument("--regime", choices=REGIMES, default="long")
    parser.add_argument("--n-per-regime", type=int, default=60)
    parser.add_argument("--out", type=Path, required=True, help="Text file, one row index per line; must not exist")
    args = parser.parse_args()
    require(not args.out.exists(), f"--out exists: {args.out}")

    selection = json.loads((args.rows_dir / "selection.json").read_text())
    block = {}
    with (args.rows_dir / "rows.jsonl").open() as f:
        for line in f:
            if line.strip():
                rec = json.loads(line)
                block[int(rec["row_index"])] = str(rec["block_id"])
    pe_dir, rep_dir = args.rows_dir / PE_DIR_NAME, args.rows_dir / REPEAT_DIR_NAME
    test = test_rows(selection)
    bank = bank_rows(selection, args.n_per_regime)[args.regime]

    rows, excluded = [], {}
    for i in bank:
        rec = load_record(pe_dir, i)
        require(rec is not None, f"row {i}: no {PE_DIR_NAME}/row_{i:06d}.json (bank incomplete)")
        require(rec["regime"] == args.regime and int(rec["row_index"]) == i, f"row {i}: record regime/index")
        require(not unchecked(rec), f"row {i}: sampler_missed_mode not checked (run --check-truth first)")
        used = pe_dir
        if rec["sampler_missed_mode"]:
            rep = load_record(rep_dir, i)
            require(rep is not None, f"row {i}: sampler_missed_mode = True and not repeated with nlive {REPEAT_NLIVE}")
            require(not unchecked(rep), f"row {i}: nlive-{REPEAT_NLIVE} repetition not checked")
            if rep["sampler_missed_mode"]:
                excluded[i] = "missed mode persists at nlive 1000"
                continue
            rec, used = rep, rep_dir
        if rec["is_truncated"]:
            excluded[i] = "is_truncated"
            continue
        rows.append((i, rec, used))

    out_ids = [i for i, _, _ in rows]
    sel = {r["row_index"]: r for r in selection["rows"]}
    require(all((used / f"row_{i:06d}.npz").exists() for i, _, used in rows), "rows without row_<i>.npz of the PE")
    require(not set(out_ids) & test, f"amendment-5 test rows in the list: {sorted(set(out_ids) & test)}")
    require(not any(rec["is_truncated"] for _, rec, _ in rows), "is_truncated rows in the list")
    bad_relbin = [i for i, rec, _ in rows if not rec["relbin_ok"]]
    require(not bad_relbin, f"relbin_ok False (not primary in the notebook): {bad_relbin}")
    if args.regime == "long" and args.n_per_regime == 60:
        require(len(out_ids) == EXPECTED_LONG_60, f"long regime gives {len(out_ids)} rows, expected {EXPECTED_LONG_60}")
    require(all(i in block for i in out_ids), "rows missing from rows.jsonl")

    tau = [sel[i]["tau30_s"] for i in out_ids]
    deciles = [sel[i]["tau30_decile"] for i in out_ids]
    keys = sorted({block[i] for i in out_ids})
    print(f"regime {args.regime}, first {args.n_per_regime} positions: bank {len(bank)}, excluded {len(excluded)} "
          f"{excluded}, nlive-{REPEAT_NLIVE} repetitions used "
          f"{[i for i, _, used in rows if used == rep_dir]}")
    print(f"rows: {len(out_ids)}; tau30 min {min(tau):.4f} s, max {max(tau):.4f} s; "
          + f"; D9 {deciles.count('D9')}, D10 {deciles.count('D10')}"
          + (f" (other deciles: {sorted(set(deciles) - {'D9', 'D10'})})" if set(deciles) - {"D9", "D10"} else ""))
    print(f"distinct PSD keys ({len(keys)}): {keys}")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x") as f:
        f.write("".join(f"{i}\n" for i in out_ids))
    print(f"Written {args.out}")


if __name__ == "__main__":
    main()
