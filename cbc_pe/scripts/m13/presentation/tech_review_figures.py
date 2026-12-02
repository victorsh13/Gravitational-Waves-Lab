"""Technical review 30-11-2026: figures F01-F04 and manifest.json (read-only; local CPU; descriptive).

Called from scripts/m13/make_presentation_figures.py --set tech_review. Nothing is trained, predicted or written
outside the run directory; no dataset is generated. Inputs:
  F01 prior: (mass_1, mass_2) of the G1 manifest at the pinned train indices (g1_npe_contract.load_contract) and
      y_train.npy of <processed>/M13_G3_band1024_w16_500k/m13_13_g3t/fp16_memmap (row_ids_train.npy checked equal
      to the train split, y_train equal to the manifest labels).
  F02 projection: the first row of idx_val (pinned val split, ascending) with 50 <= total_mass <= 70. The row is
      rebuilt as in m13_13_build_g3t.noisy_row (m13_11_prepare_rows.capture_row with the noise tap, then
      s15_strains): S15 = SEOBNRv4_opt from 15 Hz, half-Kaiser roll-up to 25 Hz, aligned with A, projected on
      H1, L1, V1 with the repository projector, after G-EDGE. Noiseless; common time axis t - t_c (geocentric).
  F03 processing: the same row, one detector (config), four stages of SignalProcessor.process on S15 + n:
      processing-segment strain, whitened, band-passed, final X (4 s, z-score). The stages are re-run with the
      processor's own methods and checked to reproduce process_network exactly.
      Gates (abort the run on failure): G-REC of the G3 path (reprocessed and build_g1_row X vs G3 trainio X,
      max|dX| <= 1e-5), and G-REC-T: fp16(float32(X_S15)) vs the saved G3T X_val row, max|dX| <= 1e-5. X_val
      is float16 (written by noisy_row as fp16(float32(X))), so the gate compares the stored representation;
      max|X_S15 - X_val| (fp16 rounding, ~1e-3) is reported, not gated.
  F04 noise variance: m13_6_aug/memmap/bank_X.npy (12800 realizations x 3 x 16384, float16), read in chunks;
      z-score of M13_6 section 5 per realization, E[z^2] per sample, moving average of 64 samples truncated at
      the edges, normalised by the median of the central half (M13_6_noise_reversal_check criterion (a)).
F05-F25 (style_v2 / colors_v2 of the config: 12 in wide, every text >= 20 pt, legend inside the axes placed by
cpan_results_figures.place_legend). Example row = the F02/F03 row (checked equal to config example_row, 400002).
  F05 detector map (pycbc Detector; cartopy, else ligo.skymap; else NOT_AVAILABLE). F06 S15 of the row in H1.
  F07 / F24 real ASD (estimate_raw_offsource_psd of the 128 s block, native 1/8 Hz grid, as make_presentation d0)
      vs ASD of the row's own simulated noise (tapped n, TimeSeries.psd 8 s as cpan_physics F14v2b).
  F08a-d stages of F03 (H1) with a scipy Welch ASD (Hann, 1 s, 50 %, median, as cpan_physics F14d inset).
  F09a/b, F25a/b real events: LVK samples / order / current-model intervals of cpan_results Inputs.events (F11v2),
      first model = M11.14 lvk_comparison.csv, conservative Mondrian (make_presentation Ctx.m11_real, as r1).
  F10 NOT_AVAILABLE: the first-model generation config whitens with the empirical PSD (no analytic ASD).
  F11 H1 ASD of the first train row's block (as d0_psd). F12 V1 median spectrum of X (as d0_whitening).
  F13a-f bands of M13_3b_4a (as f4). F15 history.npz R1 / R2 (as f2). F16 m13_5_summary (as f6, first tag).
  F14a/b inject(0, s) of A (G3, from f_lower without taper) and S15 of the row, raw and whitened (stages).
  F17a-d L(s_S15) (stages on inject(0, s)), first bank_X realization of the row's block, its sign-flipped
      time reversal, and zscore(L(s) + that); F18 = F04 for L1 only. F19 M13_6 tau deciles (as f9, 4a_aug).
  F20a/b, F21, F22: cpan_results F07b / _error_curves / F09a computations for chirp mass (pair Mc-M_tot).
  F23 Welch construction of the H1 PSD of the row's block (31 Hann 8 s segments, 50 %): per-segment
      periodograms = pycbc welch on one segment; median / median_bias and mean checked vs pycbc welch.
Names, colours and sizes: configs/presentation/tech_review_2026.json.
Output: <data_root>/results/presentation/tech_review_2026/run_<UTC>/ (PNG at the config dpi, PDF, manifest.json).
"""
import json
import math
import sys
import textwrap
import traceback
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

import h5py
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.text  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import LogNorm  # noqa: E402
from matplotlib.legend_handler import HandlerTuple  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402
from matplotlib.ticker import MaxNLocator  # noqa: E402

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
import scripts.generate_m11_final_G1 as g1  # noqa: E402
from scripts.generate_m11_final_G1 import (DETECTORS, LABELS, read_psd_intervals, require,  # noqa: E402
                                           resolve_cached_psd_files, sha256_file)
import scripts.m13.generate_m13_G3_whitening as g3  # noqa: E402
import scripts.m13.generate_m13_6_clean as g6  # noqa: E402
import scripts.m13.m13_11_prepare_rows as m11  # noqa: E402
# Importing the G3T builder sets the S15 band in m13_11 (CLICK_F_LOWER 15 Hz, CLICK_TAPER_END_HZ 25 Hz).
import scripts.m13.m13_13_build_g3t as g3t  # noqa: E402
from scripts.m13.m13_12_build_click_free import _NoiseTap  # noqa: E402
from scripts.m12.g1_npe_contract import load_contract  # noqa: E402

CFG_PATH = ROOT / 'configs/presentation/tech_review_2026.json'
CFG = json.loads(CFG_PATH.read_text())
ST, COL, NAMES, FIGOPT, ALPHA = CFG['style'], CFG['colors'], CFG['names'], CFG['figure_options'], CFG['alpha']
DET_COL = COL['detectors']
OUT_SUBDIR = ('results', 'presentation', 'tech_review_2026')
TRAIN_M11_CFG = ROOT / 'configs/experiments/train_m11_final_G1_500k.json'

G3_DATASET_ID = 'M13_G3_band1024_w16_500k'
# F02 / F03 row: first val row (ascending idx_val) with total_mass in this closed interval.
F02_MTOT_RANGE = (50.0, 70.0)
GREC_T_MAX = m11.GREC_MAX  # 1e-5, as G-REC
# F04: settings of M13_6_noise_reversal_check (cell 1) and the 2 s mark of the task.
BANK_SHAPE = (12800, 3, 16384)
BANK_FS = 4096.0
VAR_LIMIT = 0.02
SMOOTH_SAMPLES = 64
EDGE_LIMIT_S = 0.1
ZSCORE_EPS = 1e-6
MARK_T_S = 2.0
BANK_CHUNK_ROWS = 128   # ~12 MB of float16 per read


class FailedCheck(Exception):
    pass


class GateFailed(Exception):
    """G-REC / G-REC-T failed: the run stops."""


class MissingInput(Exception):
    """An input is not where it is expected (reported as MISSING; nothing is searched or invented)."""


class NotAvailable(Exception):
    """The figure cannot be made in this environment / from these artifacts by design (NOT_AVAILABLE)."""


# ---- Style -----------------------------------------------------------------------------------------------------
def set_style():
    plt.rcParams.update({
        'font.family': ST['font'], 'mathtext.fontset': 'dejavusans', 'font.size': ST['annot_size'],
        'axes.labelsize': ST['axes_size'], 'axes.titlesize': ST['axes_size'],
        'xtick.labelsize': ST['tick_size'], 'ytick.labelsize': ST['tick_size'],
        'legend.fontsize': ST['legend_size'], 'figure.facecolor': COL['background'],
        'axes.facecolor': COL['background'], 'savefig.facecolor': COL['background'],
        'axes.spines.top': False, 'axes.spines.right': False, 'axes.grid': True, 'grid.color': COL['grid'],
        'grid.linewidth': 0.8, 'axes.axisbelow': True, 'lines.linewidth': ST['line_width'],
    })


def var_label(key):
    v = CFG['variables'][key]
    return f"{v['label']} [{v['unit']}]" if v['unit'] else v['label']


def legend(ax, handles, loc, ncol=1):
    return ax.legend(handles=handles, loc=loc, ncol=ncol, frameon=True, framealpha=ST['legend_alpha'],
                     facecolor=COL['background'], edgecolor=COL['grid'])


def panel_text(ax, text, corner='upper right'):
    x, ha = (0.98, 'right') if 'right' in corner else (0.02, 'left')
    y, va = (0.95, 'top') if 'upper' in corner else (0.05, 'bottom')
    ax.text(x, y, text, transform=ax.transAxes, ha=ha, va=va, fontsize=ST['annot_size'],
            bbox=dict(boxstyle='round,pad=0.25', facecolor=COL['text_box'], edgecolor=COL['grid'],
                      alpha=ST['legend_alpha']))


def headroom(ax, frac):
    """Grow the top of the y range so that a legend at the top does not cover data."""
    lo, hi = ax.get_ylim()
    ax.set_ylim(lo, hi + frac * (hi - lo))


def save(fig, out, name):
    bad = [t.get_text() for t in fig.findobj(matplotlib.text.Text) if '·' in t.get_text()]
    require(not bad, f'{name}: middle dot in figure text {bad}')
    files = []
    for ext in ST['formats']:
        p = out / f'{name}.{ext}'
        fig.savefig(p, dpi=ST['dpi'], bbox_inches='tight')
        files.append(p.name)
    plt.close(fig)
    return files


def jsonable(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, (np.bool_,)):
        return bool(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    return str(o)


def file_paths_in(obj):
    """Existing files named anywhere in a nested str / Path / dict / list (for the PSD cache records)."""
    if isinstance(obj, (str, Path)):
        try:
            p = Path(obj)
            return [p] if p.is_file() else []
        except (OSError, ValueError):
            return []
    if isinstance(obj, dict):
        return [p for v in obj.values() for p in file_paths_in(v)]
    if isinstance(obj, (list, tuple)):
        return [p for v in obj for p in file_paths_in(v)]
    return []


# ---- Inputs ----------------------------------------------------------------------------------------------------
class Inputs:
    def __init__(self, data_root):
        args = SimpleNamespace(config=m11.DEFAULT_CONFIG, data_root=Path(data_root), manifest=None,
                               allow_version_mismatch=False, mode='tech_review_figures')
        # G3 physics, G1 manifest (verified against its sha256), trainio path: as m13_11 / m13_13.
        self.root, self.spec_g1, self.df, self.trainio, directory, attrs_for = g6.setup(args)
        self.dsdir = directory.parent
        require(self.dsdir.name == G3_DATASET_ID, f'unexpected G3 dataset directory {self.dsdir}')
        self.g3t = self.dsdir / g3t.OUTPUT_SUBDIR
        self.bank_dir = self.dsdir / 'm13_6_aug' / 'memmap'
        require(g3t.S15_F_LOWER == 15.0 and g3t.S15_TAPER_END_HZ == 25.0
                and m11.CLICK_F_LOWER == 15.0 and m11.CLICK_TAPER_END_HZ == 25.0 and m11.CLICK_BETA == 8,
                'S15 band is not f_lower 15 Hz, Kaiser (beta 8) taper to 25 Hz')
        _, self.splits, _, _, _ = load_contract(self.root)
        self.provenance = {k: (v if isinstance(v, (str, int, float, bool)) else str(v))
                           for k, v in attrs_for(1, {'selection_policy': 'tech_review_2026_figures'}).items()}
        self.nohash = {str(self.trainio.resolve()): 'sha256 not computed (G3 trainio HDF5); only the rows read '
                                                   'are listed in info'}
        self._sha, self.used, self.checks, self.info = {}, [], [], {}
        self.row = None
        self.data_root = Path(data_root)
        self._cr, self._mp, self._mp_n, self._f04, self._aug = None, None, 0, None, None

    # Loaders of the other presentation sets, reused as they are (created on first use; their registries are
    # merged into this manifest by begin() / end()).
    def cr(self):
        if self._cr is None:
            import scripts.m13.presentation.cpan_results_figures as CR
            self._cr = CR.Inputs(self.data_root)
        return self._cr

    def mp(self):
        if self._mp is None:
            import scripts.m13.make_presentation_figures as MP
            self._mp = MP.Ctx(self.data_root)
            self._mp_n = 0
        return self._mp

    def begin(self):
        self.used = []
        if self._cr is not None:
            self._cr.begin()
        self._mp_n = len(self._mp.checks) if self._mp is not None else 0

    def end(self):
        if self._cr is not None:
            self.used += list(self._cr.used)
            self.nohash.update(self._cr.nohash)
            for c in self._cr.checks:
                if c not in self.checks:
                    self.checks.append(c)
        if self._mp is not None:
            self.nohash.update(self._mp.nohash)
            for c in self._mp.checks[self._mp_n:]:
                if c not in self.checks:
                    self.checks.append(c)

    def use(self, p):
        p = Path(p)
        self.used.append(p)
        require(p.exists(), f'missing input: {p}')
        return p

    def check(self, ok, name, gate=False):
        if not bool(ok):
            raise (GateFailed if gate else FailedCheck)(name)
        if name not in self.checks:
            self.checks.append(name)

    def entry(self, p):
        p = Path(p)
        if not p.exists():
            return dict(path=str(p), sha256=None, status='MISSING')
        k = str(p.resolve())
        if k in self.nohash:
            st = p.stat()
            return dict(path=str(p), sha256=None, size=st.st_size, mtime_ns=st.st_mtime_ns, note=self.nohash[k])
        if k not in self._sha:
            self._sha[k] = sha256_file(Path(k))
        return dict(path=str(p), resolved=k, sha256=self._sha[k])


# ---- F01 -------------------------------------------------------------------------------------------------------
def f01(I, out):
    mm = I.g3t / 'fp16_memmap'
    ids = np.load(I.use(mm / 'row_ids_train.npy'))
    y = np.load(I.use(mm / 'y_train.npy'))
    I.check(np.array_equal(ids, I.splits['train']), 'F01: G3T row_ids_train equals the pinned train split')
    I.check(y.shape == (ids.size, len(LABELS)), 'F01: y_train shape (n_train, 3)')
    I.check(np.array_equal(y, I.df.loc[ids, list(LABELS)].to_numpy(dtype=np.float32)),
            'F01: y_train.npy equals the G1 manifest labels at the train indices (float32)')
    m1 = I.df.loc[ids, 'mass_1'].to_numpy(dtype=np.float64)
    m2 = I.df.loc[ids, 'mass_2'].to_numpy(dtype=np.float64)
    I.check(np.allclose(m1 + m2, y[:, 1], rtol=1e-5), 'F01: mass_1 + mass_2 equals total_mass of y_train')
    opt = FIGOPT['F01']

    fig, axes = plt.subplots(2, 2, figsize=tuple(ST['fig_size']))
    ax = axes[0, 0]
    hb = ax.hexbin(m1, m2, gridsize=int(opt['hexbin_gridsize']), mincnt=1, norm=LogNorm(),
                   cmap=CFG['cmap']['hexbin'], linewidths=0)
    ax.set(xlabel=var_label('mass_1'), ylabel=var_label('mass_2'))
    ax.grid(False)
    fig.colorbar(hb, ax=ax, pad=0.02).set_label(NAMES['F01']['colorbar'], fontsize=ST['tick_size'])
    for ax, j in zip((axes[0, 1], axes[1, 0], axes[1, 1]), range(len(LABELS))):
        ax.hist(y[:, j], bins=int(opt['hist_bins']), color=COL['hist'])
        ax.set(xlabel=var_label(LABELS[j]), ylabel=NAMES['F01']['count'])
        ax.ticklabel_format(axis='y', style='sci', scilimits=(0, 3))
    fig.tight_layout()
    I.info['F01'] = dict(n_train=int(ids.size), mass_1_range=[float(m1.min()), float(m1.max())],
                         mass_2_range=[float(m2.min()), float(m2.max())])
    return save(fig, out, 'F01_prior')


# ---- F02 / F03: one val row, S15 ------------------------------------------------------------------------------
def stages(proc, strain, psd):
    """SignalProcessor.process (whitening 'psd', high-pass, low-pass, optional standardisation, crop), keeping
    the intermediate series. Same calls and arguments as src/processing.py; checked against process_network."""
    from pycbc.types import TimeSeries
    s = TimeSeries(strain.copy())
    proc._validate_input(s)
    white = proc._whiten_with_psd(strain=s, psd=psd)
    band = white.highpass_fir(proc.highpass_frequency, order=proc.fir_order, beta=proc.fir_beta,
                              remove_corrupted=proc.remove_corrupted)
    band = band.lowpass_fir(proc.lowpass_frequency, order=proc.fir_order, beta=proc.fir_beta,
                            remove_corrupted=proc.remove_corrupted)
    last = proc._standardize(band) if proc.apply_standardization else band
    final = proc._crop_to_config_output(processing_strain=last, input_start_time=float(s.start_time))
    return white, band, final


def times(ts, t0):
    return np.asarray(ts.sample_times.numpy(), dtype=np.float64) - t0


def rebuild(I, index, tag='F02/F03', gate=True):
    """Sequence of m13_13_build_g3t.noisy_row for one HDF5 row: capture_row with the noise tap, G-REC against the
    G3 trainio X, S15 projection, injection and processing. tag / gate: check-name prefix and whether a G-REC
    failure stops the run (F02/F03 row) or only fails the figure (F17 augmentation row)."""
    frame = g3.adjust_processing_windows(I.df.loc[[index]], I.spec_g1)
    row = frame.loc[index]
    psd_files, raw_psd_files = resolve_cached_psd_files(I.root, frame)
    for p in file_paths_in(psd_files) + file_paths_in(raw_psd_files):
        I.use(p)
    long_strains = read_psd_intervals(row, psd_files)
    # inject/build_zero_strain never draw from rng; it is set only to make that explicit (as m13_13).
    injector = g1.SignalInjector(config=g1.CONFIG, rng=np.random.default_rng(0))
    processing_start = float(row['processing_start'])

    with h5py.File(I.use(I.trainio), 'r') as t:
        with _NoiseTap() as nt:
            X_row, meta, cap, opt_args = m11.capture_row(row, long_strains=long_strains, psd_cache={})
        require(nt.noise is not None, f'row {index}: noise not captured')
        I.check(np.array_equal(t['y'][index], row[list(LABELS)].to_numpy(dtype=np.float32)),
                f'{tag}: trainio y equals the manifest labels of the row')
        X_g3 = np.asarray(t['X'][index], dtype=np.float64)
    s_A = cap.signal['projection'].strains
    inj_A = injector.inject_network(noises=nt.noise, signals=s_A)
    for ifo in DETECTORS:
        I.check(np.array_equal(inj_A[ifo].strain.numpy(), cap.strains[ifo].numpy()),
                f'{tag}: tapped noise + s_A equals the captured s + n')
    # G-REC (G3 path), as noisy_row.
    _, X_rep = g1.stack_and_normalize_network(g1.PROCESSOR.process_network(
        strains={ifo: cap.strains[ifo].copy() for ifo in DETECTORS}, psds=cap.psds))
    drec = max(float(np.abs(np.asarray(X_row, dtype=np.float64) - X_g3).max()),
               float(np.abs(np.asarray(X_rep, dtype=np.float64) - X_g3).max()))
    grec = dict(row_index=index, max_abs_dX=drec, threshold=m11.GREC_MAX,
                comparison='build_g1_row X and zscore(process_network(s_A + n)) vs G3 trainio X')
    I.info['G_REC' if tag == 'F02/F03' else f'G_REC {tag}'] = grec   # before the check: kept if it fails
    I.check(drec <= m11.GREC_MAX, ('' if tag == 'F02/F03' else f'{tag} ')
            + f'G-REC: max|dX| {drec:.3e} <= {m11.GREC_MAX:g}', gate=gate)

    # S15: same noise, PSD, injection, processing and z-score as G3T.
    s_T, n_before, align = g3t.s15_strains(opt_args, cap, processing_start)
    I.check(not g3t.align_abort(align['residual_rad']), f'{tag}: G-ALIGN residual below the abort level')
    inj_T = injector.inject_network(noises=nt.noise, signals=s_T)
    d_T = {ifo: inj_T[ifo].strain for ifo in DETECTORS}
    raw_T, X_T = g1.stack_and_normalize_network(g1.PROCESSOR.process_network(
        strains={ifo: d_T[ifo].copy() for ifo in DETECTORS}, psds=cap.psds))
    return SimpleNamespace(row=row, raw_psd_files=raw_psd_files, long_strains=long_strains, injector=injector,
                           processing_start=processing_start, nt=nt, meta=meta, cap=cap, s_A=s_A, inj_A=inj_A,
                           grec=grec, s_T=s_T, n_before=n_before, align=align, d_T=d_T, raw_T=raw_T, X_T=X_T)


def build_row(I):
    """Rebuild the F02/F03 row (sequence of m13_13_build_g3t.noisy_row) and run G-REC and G-REC-T."""
    if I.row is not None:
        I.used += I.row['used']
        return I.row
    start = len(I.used)
    idx_val = I.splits['val']
    mtot = I.df.loc[idx_val, 'total_mass'].to_numpy(dtype=np.float64)
    lo, hi = F02_MTOT_RANGE
    hit = np.flatnonzero((mtot >= lo) & (mtot <= hi))
    require(hit.size > 0, f'no val row with {lo:g} <= total_mass <= {hi:g}')
    index = int(idx_val[hit[0]])
    R = rebuild(I, index)
    (row, raw_psd_files, long_strains, injector, processing_start, nt, meta, cap, s_A, inj_A, s_T, n_before, align,
     d_T, raw_T, X_T) = (R.row, R.raw_psd_files, R.long_strains, R.injector, R.processing_start, R.nt, R.meta,
                         R.cap, R.s_A, R.inj_A, R.s_T, R.n_before, R.align, R.d_T, R.raw_T, R.X_T)

    # G-REC-T: the saved G3T X_val row (float16, written as fp16(float32(X))).
    mm = I.g3t / 'fp16_memmap'
    ids_val = np.load(I.use(mm / 'row_ids_val.npy'))
    pos = np.flatnonzero(ids_val == index)
    require(pos.size == 1, f'row {index} not (once) in G3T row_ids_val')
    X_val = np.asarray(np.load(I.use(mm / 'X_val.npy'), mmap_mode='r')[int(pos[0])])
    y_val = np.load(I.use(mm / 'y_val.npy'), mmap_mode='r')[int(pos[0])]
    I.check(X_val.dtype == np.float16 and X_val.shape == X_T.shape, 'G3T X_val: float16 row of shape (3, 16384)')
    I.check(np.array_equal(y_val, row[list(LABELS)].to_numpy(dtype=np.float32)),
            'F02/F03: G3T y_val equals the manifest labels of the row')
    x16 = g6.to_fp16(np.asarray(X_T, dtype=np.float32), f'X_T row {index}')
    drec_t = float(np.abs(x16.astype(np.float64) - X_val.astype(np.float64)).max())
    I.info['G_REC_T'] = dict(
        row_index=index, position_in_val=int(pos[0]), max_abs_dX_fp16=drec_t, threshold=GREC_T_MAX,
        n_fp16_values_differing=int((x16 != X_val).sum()),
        max_abs_dX_unrounded=float(np.abs(np.asarray(X_T, dtype=np.float64) - X_val.astype(np.float64)).max()),
        comparison='fp16(float32(zscore(process_network(S15 + n)))) vs G3T fp16_memmap/X_val.npy row; the '
                   'unrounded difference is fp16 rounding (informative)')
    I.check(drec_t <= GREC_T_MAX, f'G-REC-T: max|dX| {drec_t:.3e} <= {GREC_T_MAX:g} vs saved X_val', gate=True)

    # F03 stages of one detector, re-run with the processor's methods and checked against process_network.
    proc = g1.PROCESSOR
    ifo = FIGOPT['F03']['detector']
    require(ifo in DETECTORS, f'F03 detector {ifo} not in {DETECTORS}')
    require(proc.whitening_method == 'psd' and proc.apply_highpass and proc.apply_lowpass
            and (float(proc.highpass_frequency), float(proc.lowpass_frequency)) == tuple(m11.BAND_HZ),
            f'G3 processor is not psd whitening + FIR band-pass {m11.BAND_HZ}')
    white, band, final = stages(proc, d_T[ifo], cap.psds[ifo])
    d = DETECTORS.index(ifo)
    I.check(np.array_equal(final.numpy(), np.asarray(raw_T[d])), 'F03: re-run stages reproduce process_network')

    tc = float(cap.geocentric_time)
    final_start = m11.final_start_of(row)
    dur = float(g1.CONFIG.length * g1.CONFIG.delta_t)
    I.info['row'] = dict(
        row_index=index, source_id=str(row['source_id']), block_id=str(row['block_id']),
        selection=f'first idx_val (ascending) with {lo:g} <= total_mass <= {hi:g}', n_candidates=int(hit.size),
        labels={k: float(row[k]) for k in LABELS}, mass_1=float(row['mass_1']), mass_2=float(row['mass_2']),
        target_network_snr=float(row['target_network_snr']), final_network_snr=float(meta['final_network_snr']),
        geocentric_time=tc, processing_start=processing_start,
        processing_duration_s=float(g1.CONFIG.processing_duration), final_start=final_start, final_duration_s=dur,
        s15=dict(f_lower=g3t.S15_F_LOWER, taper_end_hz=g3t.S15_TAPER_END_HZ, beta=m11.CLICK_BETA,
                 f_ref=m11.CLICK_F_REF, align_residual_rad=float(align['residual_rad']),
                 edge_samples={k: int(v) for k, v in n_before.items()}),
        processor=dict(whitening='psd', band_hz=list(m11.BAND_HZ), fir_order=proc.fir_order,
                       fir_beta=proc.fir_beta, whitening_max_filter_duration=proc.whitening_max_filter_duration,
                       standardization=bool(proc.apply_standardization)),
        raw_psd_files=raw_psd_files)
    seg = (processing_start - tc, processing_start + float(g1.CONFIG.processing_duration) - tc)
    win = (final_start - tc, final_start + dur - tc)
    I.row = dict(
        index=index, seg=seg, win=win, ifo=ifo,
        signal={k: (times(s_T[k], tc), np.asarray(s_T[k].numpy(), dtype=np.float64)) for k in DETECTORS},
        raw=(times(d_T[ifo], tc), np.asarray(d_T[ifo].numpy(), dtype=np.float64)),
        white=(times(white, tc), np.asarray(white.numpy(), dtype=np.float64)),
        band=(times(band, tc), np.asarray(band.numpy(), dtype=np.float64)),
        X=(times(final, tc), np.asarray(X_T[d], dtype=np.float64)),
        # F05-F25: the same objects of the rebuild (nothing recomputed differently).
        # .get: a missing column must not break F02 / F03 (the F07 / F23 helpers require finite values).
        tc=tc, block_id=str(row['block_id']), psd_start=float(row.get('psd_start', np.nan)),
        psd_end=float(row.get('psd_end', np.nan)),
        long=long_strains, noise=nt.noise, psds=cap.psds, injector=injector, s_A=s_A, s_T=s_T,
        d_A={k: inj_A[k].strain for k in DETECTORS}, d_T=d_T, raw_T=np.asarray(raw_T, dtype=np.float64),
        used=list(I.used[start:]))
    return I.row


def shade(ax, r, names):
    ax.axvspan(*r['seg'], color=COL['context'], alpha=ALPHA['context'], lw=0)
    ax.axvspan(*r['win'], color=COL['final_window'], alpha=ALPHA['final_window'], lw=0)
    return [Patch(color=COL['context'], alpha=ALPHA['context'], label=names['context']),
            Patch(color=COL['final_window'], alpha=ALPHA['final_window'], label=names['window'])]


def f02(I, out):
    r = build_row(I)
    nm = NAMES['F02']
    fig, axes = plt.subplots(len(DETECTORS), 1, figsize=tuple(ST['fig_size']), sharex=True, sharey=True)
    t_lo = min(min(r['signal'][k][0][0] for k in DETECTORS), r['seg'][0])
    for ax, ifo in zip(axes, DETECTORS):
        handles = shade(ax, r, nm)
        t, h = r['signal'][ifo]
        ax.plot(t, h / 1e-21, color=DET_COL[ifo])
        panel_text(ax, ifo, 'upper right')
    axes[0].set_xlim(t_lo, r['seg'][1])
    lim = max(np.abs(r['signal'][k][1]).max() for k in DETECTORS) / 1e-21 * 1.05
    axes[0].set_ylim(-lim, lim)
    headroom(axes[0], FIGOPT['F02']['legend_headroom'])
    legend(axes[0], handles, 'upper left')
    axes[-1].set_xlabel(nm['time'])
    fig.supylabel(nm['strain'], fontsize=ST['axes_size'])
    fig.tight_layout()
    return save(fig, out, 'F02_projection')


def f03(I, out):
    r = build_row(I)
    nm, ifo = NAMES['F03'], r['ifo']
    lo, hi = m11.BAND_HZ
    fig, axes = plt.subplots(2, 2, figsize=tuple(ST['fig_size']))
    panels = [(axes[0, 0], r['raw'], 1e-21, nm['panel_raw'], nm['y_raw']),
              (axes[0, 1], r['white'], 1.0, nm['panel_white'], nm['y_white']),
              (axes[1, 0], r['band'], 1.0, nm['panel_band'], nm['y_white']),
              (axes[1, 1], r['X'], 1.0, nm['panel_x'], nm['y_x'])]
    for k, (ax, (t, x), scale, title, ylab) in enumerate(panels):
        handles = shade(ax, r, nm) if k < 3 else None
        ax.plot(t, x / scale, color=DET_COL[ifo], lw=0.6, rasterized=True)
        ax.set_title(title.format(ifo=ifo, lo=lo, hi=hi), fontsize=ST['annot_size'])
        ax.set(ylabel=ylab, xlim=r['seg'] if k < 3 else r['win'])
        if k == 0:
            headroom(ax, FIGOPT['F03']['legend_headroom'])
            legend(ax, handles, 'upper left')
    # One x label shared by the bottom row: the long label is wider than one panel and was cut on the right.
    fig.supxlabel(nm['time'], fontsize=ST['axes_size'])
    fig.tight_layout()
    return save(fig, out, 'F03_processing')


# ---- F04 -------------------------------------------------------------------------------------------------------
def zscore(x):
    # M13_6 section 5 / M13_6_noise_reversal_check cell 2: (x - mean) / (std + 1e-6) per realization and channel.
    return (x - x.mean(axis=-1, keepdims=True)) / (x.std(axis=-1, keepdims=True) + ZSCORE_EPS)


def moving_average(v, w=SMOOTH_SAMPLES):
    # M13_6_noise_reversal_check cell 4: truncated at the edges.
    n = v.shape[-1]
    c = np.concatenate([np.zeros_like(v[..., :1]), np.cumsum(v, axis=-1)], axis=-1)
    a, b = np.clip(np.arange(n) - w // 2, 0, n), np.clip(np.arange(n) + w // 2, 0, n)
    return (c[..., b] - c[..., a]) / (b - a)


def noise_variance(I):
    """F04 computation (bank pass, normalised moving-average variance per detector); cached for F18."""
    if I._f04 is not None:
        I.used += I._f04['used']
        return I._f04
    start = len(I.used)
    man = json.loads(I.use(I.bank_dir / 'manifest.json').read_text())
    bank = np.load(I.use(I.bank_dir / 'bank_X.npy'), mmap_mode='r')
    keys = np.load(I.use(I.bank_dir / 'bank_psd_key.npy'))
    R, C, T = bank.shape
    K = int(man['bank_X']['k_per_key'])
    I.check(bank.dtype == np.float16 and (R, C, T) == BANK_SHAPE == tuple(man['bank_X']['shape']),
            'F04: bank_X float16 of shape (12800, 3, 16384), as its manifest')
    I.check(R % K == 0 and keys.size == R and all((keys[i * K:(i + 1) * K] == keys[i * K]).all()
                                                  for i in range(R // K)),
            'F04: bank ordered in contiguous blocks of K rows per psd_key')
    # Equal weight per realization (K rows per key), so the mean over rows equals the notebook's mean over keys
    # of per-key means; the moving average is linear, so it commutes with that mean.
    sum_z2 = np.zeros((C, T), dtype=np.float64)
    for lo in range(0, R, BANK_CHUNK_ROWS):
        x = np.asarray(bank[lo:lo + BANK_CHUNK_ROWS], dtype=np.float32)
        require(np.isfinite(x).all(), f'F04: non-finite values in bank rows {lo}-{lo + len(x) - 1}')
        sum_z2 += (zscore(x).astype(np.float64) ** 2).sum(axis=0)
    var = sum_z2 / R
    smooth = moving_average(var)
    central = slice(T // 4, 3 * T // 4)
    ref = np.median(smooth[:, central], axis=1)
    curve = smooth / ref[:, None]
    t = np.arange(T) / BANK_FS
    edge = int(EDGE_LIMIT_S * BANK_FS)
    stats = {}
    for d, ifo in enumerate(DETECTORS):
        bad = np.abs(curve[d] - 1.0) > VAR_LIMIT
        left, right = np.flatnonzero(bad[:T // 2]), np.flatnonzero(bad[T // 2:]) + T // 2
        reach = max(int(left.max()) + 1 if left.size else 0, int(T - right.min()) if right.size else 0)
        stats[ifo] = dict(central_median_var=float(ref[d]), max_abs_dev=float(np.abs(curve[d] - 1).max()),
                          max_reach_from_edge_s=reach / BANK_FS, criterion_a_pass=bool(reach <= edge))
    I.info['F04'] = dict(n_realizations=R, k_per_key=K, smooth_samples=SMOOTH_SAMPLES, var_limit=VAR_LIMIT,
                         reference='median of the moving average over the central half', per_detector=stats)
    I._f04 = dict(t=t, curve=curve, C=C, T=T, used=list(I.used[start:]))
    return I._f04


def f04(I, out):
    v = noise_variance(I)
    t, curve, C, T = v['t'], v['curve'], v['C'], v['T']
    nm = NAMES['F04']
    fig, axes = plt.subplots(C, 1, figsize=tuple(ST['fig_size']), sharex=True, sharey=True)
    for d, (ax, ifo) in enumerate(zip(axes, DETECTORS)):
        ax.axhspan(1 - VAR_LIMIT, 1 + VAR_LIMIT, color=COL['band'], alpha=ALPHA['band'], lw=0)
        ax.axvline(MARK_T_S, color=COL['marker_line'], ls='--', lw=1.2)
        ax.plot(t, curve[d], color=DET_COL[ifo])
        panel_text(ax, ifo, 'lower left')
    lo = min(1 - 1.5 * VAR_LIMIT, float(curve.min()) - 0.005)
    hi = max(1 + 1.5 * VAR_LIMIT, float(curve.max()) + 0.005)
    axes[0].set(xlim=(0.0, T / BANK_FS), ylim=(lo, hi))
    headroom(axes[0], FIGOPT['F04']['legend_headroom'])
    handles = [Line2D([], [], color=DET_COL[DETECTORS[0]], label=nm['smooth'].format(n=SMOOTH_SAMPLES)),
               Patch(color=COL['band'], alpha=ALPHA['band'], label=nm['band'].format(pct=100 * VAR_LIMIT)),
               Line2D([], [], color=COL['marker_line'], ls='--', lw=1.2, label=nm['mark'].format(t=MARK_T_S))]
    legend(axes[0], handles, 'upper center', ncol=3)
    axes[-1].set_xlabel(nm['time'])
    fig.supylabel(nm['y'], fontsize=ST['axes_size'])
    fig.tight_layout()
    return save(fig, out, 'F04_noise_variance')


# ---- F05-F25: common style and helpers -------------------------------------------------------------------------
ST2, COL2 = CFG['style_v2'], CFG['colors_v2']
DET2 = COL2['detectors']
G1_GEN_CFG = ROOT / 'configs/generation/generate_m11_final_G1_500k.json'


def CRm():
    import scripts.m13.presentation.cpan_results_figures as CR
    return CR


def MPm():
    import scripts.m13.make_presentation_figures as MP
    return MP


def big_rc():
    """Font sizes of F05-F25 (>= style_v2.min_pt at 12 in width)."""
    return plt.rc_context({'font.size': ST2['annot_size'], 'axes.labelsize': ST2['axes_size'],
                           'axes.titlesize': ST2['axes_size'], 'xtick.labelsize': ST2['tick_size'],
                           'ytick.labelsize': ST2['tick_size'], 'legend.fontsize': ST2['legend_size'],
                           'legend.title_fontsize': ST2['legend_size'], 'lines.linewidth': ST2['line_width']})


def fsize(key='fig_size'):
    return tuple(ST2[key])


def save2(fig, out, name):
    """save() plus the F05-F25 rule: every visible text >= style_v2.min_pt."""
    fig.draw_without_rendering()
    small = sorted({f'{t.get_text()!r} ({t.get_fontsize():.0f} pt)' for t in fig.findobj(matplotlib.text.Text)
                    if t.get_visible() and t.get_text().strip() and t.get_fontsize() < ST2['min_pt'] - 1e-6})
    if small:
        plt.close(fig)
        raise FailedCheck(f'{name}: text below {ST2["min_pt"]} pt: {small[:6]}')
    return save(fig, out, name)


def legend_kwargs(kw):
    """Only the keyword arguments matplotlib's Legend accepts (own ones such as place_legend's `also` dropped)."""
    import inspect
    from matplotlib.legend import Legend
    ok = set(inspect.signature(Legend.__init__).parameters) - {'self', 'parent', 'handles', 'labels'}
    return {k: v for k, v in kw.items() if k in ok}


def leg_outside(I, fid, fig, handles, labels, ncol=2, **kw):
    """Compact legend outside the axes, above the figure (figure coordinates; the tight bbox keeps it)."""
    fig.legend(handles, labels, loc='lower center', bbox_to_anchor=(0.5, 1.0), ncol=min(ncol, len(handles)),
               frameon=False, fontsize=ST2['legend_size'], handlelength=1.6, columnspacing=1.2,
               **legend_kwargs(kw))
    choice = dict(loc='outside, above the axes', ncol=min(ncol, len(handles)))
    I.info.setdefault('legend', {})[fid] = choice
    return choice


def leg2(I, fid, axes, handles, labels=None, prefer=(), grow=2, ncol_out=2, **kw):
    """General legend rule of F05-F25 (only called with more than one series): compact legend inside the axes at
    the location overlapping the fewest drawn artists (cpan_results_figures.place_legend); if every location
    overlaps something drawn, it is moved outside, above the axes, so it never covers data."""
    labels = labels if labels is not None else [h.get_label() for h in handles]
    axes_l = list(axes) if isinstance(axes, (list, tuple)) else [axes]
    also = tuple(kw.pop('also', ()))          # place_legend's own argument (extra obstacle axes), not a Legend kwarg
    kw = legend_kwargs(kw)
    choice = CRm().place_legend(axes_l, handles, labels, prefer=prefer, grow=grow, also=also,
                                fontsize=ST2['legend_size'], title_fontsize=ST2['legend_size'], **kw)
    if choice['overlap_score'] > 0:
        axes_l[choice['axes_index']].get_legend().remove()
        return leg_outside(I, fid, axes_l[0].figure, handles, labels, ncol=ncol_out, **kw)
    I.info.setdefault('legend', {})[fid] = choice
    return choice


def band_shade(ax, lo, hi, label=None):
    return ax.axvspan(lo, hi, color=COL2['band_shade'], lw=0, zorder=0.1, label=label)


def example_row(I, fid):
    r = build_row(I)
    I.check(r['index'] == int(CFG['example_row']), f'{fid}: row {r["index"]} is the example row '
                                                   f'{CFG["example_row"]} (F02 / F03 selection)')
    return r


def native_psd(strain, ps, pe):
    """Raw off-source PSD on its native 1/8 Hz grid: generate_m11_final_G1.estimate_raw_offsource_psd (Welch 8 s),
    with delta_f = 1 / segment and target_flength = rate / 2 x segment + 1, as make_presentation_figures d0_psd."""
    require(math.isfinite(ps) and math.isfinite(pe), 'row without psd_start / psd_end')
    if not callable(getattr(g1, 'interpolate', None)):  # bound lazily by the generator's initialize_physics()
        from pycbc.psd import interpolate as pycbc_interpolate
        g1.interpolate = pycbc_interpolate
    seg_s = float(g1.PSD_SEGMENT_DURATION_S)
    rate = int(round(1.0 / float(strain.delta_t)))
    return g1.estimate_raw_offsource_psd(strain, psd_start=ps, psd_end=pe, delta_f=1.0 / seg_s,
                                         target_flength=int(round(rate / 2 * seg_s)) + 1)


def asd_of(psd, lo, hi):
    f, p = np.asarray(psd.sample_frequencies.numpy(), float), np.asarray(psd.numpy(), float)
    m = (f >= lo) & (f <= hi)
    return f[m], np.sqrt(p[m])


def welch_asd(x, fs):
    """scipy Welch ASD of a processed series: Hann, style_v2.welch_nperseg samples (<= length), 50 %, median."""
    from scipy.signal import welch
    n = min(int(CFG['figure_options']['F08']['welch_nperseg']), len(x))
    f, p = welch(np.asarray(x, float), fs=fs, window='hann', nperseg=n, noverlap=n // 2, average='median')
    return f, np.sqrt(p)


def var2(key, unit=True):
    v = CFG['variables'][key]
    return f"{v['label']} [{v['unit']}]" if unit and v['unit'] else v['label']


def clean_injected(I, r):
    """inject(0, s) of A (G3) and S15 with the row's injector (zero noise with the row's time axis); checked:
    inject(n, s) - inject(0, s) = n for both signals and every detector."""
    if 'clean' in r:
        return r['clean']
    zero = {k: r['noise'][k] * 0.0 for k in DETECTORS}
    out = {}
    for key, sig, noisy in (('A', r['s_A'], r['d_A']), ('S15', r['s_T'], r['d_T'])):
        inj = r['injector'].inject_network(noises=zero, signals=sig)
        out[key] = {k: inj[k].strain for k in DETECTORS}
        out[f'{key}_clipped_before'] = {k: int(getattr(inj[k], 'n_clipped_before', -1)) for k in DETECTORS}
        for k in DETECTORS:
            n = np.asarray(r['noise'][k].numpy(), float)
            dn = np.asarray(noisy[k].numpy(), float) - np.asarray(out[key][k].numpy(), float)
            I.check(dn.shape == n.shape and np.allclose(dn, n, rtol=0, atol=1e-9 * np.abs(n).max()),
                    f'clean injection: inject(n, s) - inject(0, s) = n ({key})')
    r['clean'] = out
    return out


def event_ticks(ax, order, oos=()):
    CR = CRm()
    ax.set_xticks(np.arange(len(order)))
    ax.set_xticklabels([CR.short_event(e, order) for e in order], rotation=30, ha='right', rotation_mode='anchor')
    for tl, e in zip(ax.get_xticklabels(), order):
        if e in oos:
            tl.set_color(COL2['oos_tick'])


# ---- F05 -------------------------------------------------------------------------------------------------------
def f05(I, out):
    from pycbc.detector import Detector
    backend, ccrs, lsp = 'schematic', None, None
    try:
        import cartopy.crs as ccrs
        backend = 'cartopy'
    except ImportError:
        try:
            import ligo.skymap.plot as lsp  # registers the 'geo ...' projections
            if (Path(lsp.__file__).parent / 'ne_simplified_coastline.json').is_file():
                backend = 'ligo.skymap'
        except ImportError:
            pass
    nm, opt = NAMES['F05'], CFG['figure_options']['F05']
    det = {k: Detector(k) for k in DETECTORS}
    pos = {k: (math.degrees(d.longitude), math.degrees(d.latitude)) for k, d in det.items()}
    pairs = [(a, b) for i, a in enumerate(DETECTORS) for b in DETECTORS[i + 1:]]
    ltt_ms = {f'{a}-{b}': 1e3 * float(det[a].light_travel_time_to_detector(det[b])) for a, b in pairs}
    with big_rc():
        fig = plt.figure(figsize=fsize('map_size'))
        line_tr = None
        if backend == 'cartopy':
            ax = fig.add_subplot(1, 1, 1, projection=ccrs.Robinson())
            ax.set_extent([*opt['lon_range'], *opt['lat_range']], crs=ccrs.PlateCarree())
            ax.coastlines(lw=0.8, color=COL2['coast'])
            ax.gridlines(color=COL2['grid'], lw=0.6)
            tr, line_tr = ccrs.PlateCarree(), ccrs.Geodetic()
        elif backend == 'ligo.skymap':
            coast = Path(lsp.__file__).parent / 'ne_simplified_coastline.json'
            ax = fig.add_subplot(1, 1, 1, projection='geo degrees mollweide')
            tr = ax.get_transform('world')
            geoms = json.loads(coast.read_text())['geometries']
            verts = [c for g in geoms for c in zip(*g['coordinates'])]
            ax.plot(*verts, color=COL2['coast'], lw=0.8, transform=tr)
            ax.grid(True, color=COL2['grid'])
        else:
            # Schematic: equirectangular (lon, lat in degrees), grid every 30 deg, no coastlines.
            ax = fig.add_subplot(1, 1, 1)
            tr = ax.transData
            ax.set(xticks=np.arange(-180, 181, 30), yticks=np.arange(-90, 91, 30), xlabel=nm['lon'], ylabel=nm['lat'])
            ax.set(xlim=tuple(opt['lon_range']), ylim=tuple(opt['lat_range']))   # region of the config
            ax.set_aspect('equal')
            ax.grid(True, axis='both', color=COL2['grid'], lw=0.8)
        for a, b in pairs:
            (x0, y0), (x1, y1) = pos[a], pos[b]
            ax.plot([x0, x1], [y0, y1], color=COL2['ltt_line'], lw=1.6, ls='--', zorder=4,
                    transform=line_tr if line_tr is not None else tr)
            dx, dy = opt['ltt_label_offset_deg'][f'{a}-{b}']
            ax.text(0.5 * (x0 + x1) + dx, 0.5 * (y0 + y1) + dy, nm['ltt'].format(ms=ltt_ms[f'{a}-{b}']),
                    color=COL2['ink'], fontsize=ST2['annot_size'], ha='center', va='center', transform=tr, zorder=6,
                    bbox=dict(boxstyle='round,pad=0.2', facecolor=COL2['text_box'], edgecolor='none', alpha=0.85))
        for k in DETECTORS:
            lon, lat = pos[k]
            dx, dy = opt['label_offset_deg'][k]
            ax.plot([lon], [lat], 'o', ms=opt['marker_size'], color=DET2[k], mec=COL2['ink'], mew=1.0,
                    transform=tr, zorder=5)
            ax.text(lon + dx, lat + dy, k, color=DET2[k], fontsize=ST2['axes_size'], fontweight='bold',
                    transform=tr, zorder=6, ha='left' if dx >= 0 else 'right', va='center')
        files = save2(fig, out, 'F05_detector_map')
    I.info['F05'] = dict(backend=backend, projection={'cartopy': 'Robinson', 'ligo.skymap': 'Mollweide'}.get(
                             backend, 'equirectangular schematic (no coastlines; cartopy / ligo.skymap absent)'),
                         positions_deg={k: dict(lon=v[0], lat=v[1]) for k, v in pos.items()},
                         light_travel_time_ms=ltt_ms,
                         light_travel_time_source='pycbc Detector.light_travel_time_to_detector',
                         lines='straight in lon / lat on the schematic; geodesic on the cartopy map',
                         source='pycbc.detector.Detector(ifo).longitude / latitude', title=nm.get('title'))
    return files


# ---- F06 -------------------------------------------------------------------------------------------------------
def f06(I, out):
    r = example_row(I, 'F06')
    ifo, nm, opt = 'H1', NAMES['F06'], CFG['figure_options']['F06']
    t, h = r['signal'][ifo]
    tm = float(t[int(np.argmax(np.abs(h)))])  # merger in H1 = peak |h| of the projected S15 strain
    m = (t >= tm - opt['before_s']) & (t <= tm + opt['after_s'])
    I.check(m.sum() > 100 and t[m][0] <= tm - opt['before_s'] + 1e-3, 'F06: S15 covers the 1.5 s before the merger')
    with big_rc():
        fig, ax = plt.subplots(figsize=fsize())
        ax.plot(t[m] - tm, h[m] / 1e-21, color=DET2[ifo], lw=ST2['line_width'])
        ax.set(xlim=(-opt['before_s'], opt['after_s']), xlabel=nm['time'], ylabel=nm['strain'])
        ax.yaxis.set_major_locator(MaxNLocator(5, symmetric=True))
        files = save2(fig, out, 'F06_waveform_H1')
    I.info['F06'] = dict(row_index=r['index'], detector=ifo, merger_time_rel_tc_s=tm, samples=int(m.sum()),
                         signal='S15 projected on H1 (F02 curve), noiseless, not whitened')
    return files


# ---- F07 / F24 -------------------------------------------------------------------------------------------------
def asd_pair(I, r, ifo):
    """(real ASD, simulated ASD) of the row's block: native 128 s off-source PSD and TimeSeries.psd(8 s) of the
    row's tapped Gaussian noise over its processing window."""
    real = native_psd(r['long'][ifo], r['psd_start'], r['psd_end'])
    from pycbc.psd import interpolate as pycbc_interpolate
    pr = r['psds'][ifo]
    ri = pycbc_interpolate(real, float(pr.delta_f))
    n = min(len(ri), len(pr))
    fpr = np.asarray(pr.sample_frequencies.numpy(), float)[:n]
    band = (fpr >= 20) & (fpr <= 1100)
    rel = float(np.max(np.abs(np.asarray(ri.numpy())[:n][band] / np.asarray(pr.numpy())[:n][band] - 1)))
    I.info.setdefault('F07_psd_consistency', {})[ifo] = dict(
        max_rel_diff_20_1100Hz=rel, compared='native PSD interpolated to the processing grid vs whitening PSD of the '
                                             'row (informative, not gated)')
    return real, sim_asd_median(I, r, ifo)


def sim_asd_median(I, r, ifo):
    """Median over N realizations of the ASD of simulated noise of the row's block, made as the row's own noise
    (pycbc noise_from_psd with the row's whitening PSD, processing-window length and start, as cpan_physics
    noise_demo) with deterministic seeds seed_base + 1000 x detector index + i; ASD of each by TimeSeries.psd(8 s)
    (the generator's call). Informative check: the same call with the row's gaussian seed (G3 HDF5, if stored)
    reproduces the tapped noise of the row."""
    key = f'sim_{ifo}'
    if key in r:
        return r[key]
    from pycbc.noise import gaussian
    opt = CFG['figure_options']['F07']
    n0, psd = r['noise'][ifo], r['psds'][ifo]
    seg_s = float(g1.PSD_SEGMENT_DURATION_S)

    def draw(seed):
        nz = gaussian.noise_from_psd(psd=psd, length=len(n0), delta_t=float(n0.delta_t), seed=int(seed))
        nz.start_time = n0.start_time
        return nz

    seeds = [int(opt['sim_seed_base']) + 1000 * DETECTORS.index(ifo) + i for i in range(int(opt['n_realizations']))]
    asd, f = [], None
    for s in seeds:
        p = draw(s).psd(seg_s)
        f = np.asarray(p.sample_frequencies.numpy(), float)
        asd.append(np.sqrt(np.asarray(p.numpy(), float)))
    rep = None
    with h5py.File(I.use(I.trainio), 'r') as t:
        sk = f'gaussian_seed_{ifo}'
        if sk in t:
            row_seed = int(t[sk][r['index']])
            rep = dict(row_seed=row_seed, reproduces_row_noise=bool(np.allclose(
                draw(row_seed).numpy(), n0.numpy(), rtol=0, atol=1e-9 * float(np.abs(n0.numpy()).max()))))
    I.info.setdefault('F07_simulated_noise', {})[ifo] = dict(
        n_realizations=len(seeds), seeds=seeds, length_samples=len(n0), welch_segment_s=seg_s,
        statistic='median over realizations of the ASD at each frequency',
        procedure='pycbc.noise.gaussian.noise_from_psd(row whitening PSD, processing-window length) as '
                  'cpan_physics noise_demo; ASD = sqrt(TimeSeries.psd(8 s))',
        row_noise_reproduction=rep if rep is not None else 'gaussian_seed not in the trainio HDF5: not checked')
    r[key] = (f, np.median(np.array(asd), axis=0))
    return r[key]


def draw_asd_pair(ax, real, sim, lo, hi):
    f, a = asd_of(real, lo, hi)
    fs_, s = sim
    m = (fs_ >= lo) & (fs_ <= hi)
    # Simulated median: thick, underneath; real: thin, semi-transparent, on top (both stay visible).
    ln_s, = ax.loglog(fs_[m], s[m], color=COL2['current'], lw=COL2['sim_lw'], zorder=2)
    ln_r, = ax.loglog(f, a, color=COL2['real_asd'], lw=COL2['real_lw'], alpha=COL2['real_alpha'], zorder=3)
    ax.set_xlim(lo, hi)
    ax.grid(True, which='major', axis='both')
    return ln_r, ln_s


def f07(I, out):
    r = example_row(I, 'F07')
    nm, (lo, hi) = NAMES['F07'], CFG['figure_options']['F07']['f_range']
    real, sim = asd_pair(I, r, 'H1')
    with big_rc():
        fig, ax = plt.subplots(figsize=fsize())
        ln_r, ln_s = draw_asd_pair(ax, real, sim, lo, hi)
        ax.set(xlabel=nm['freq'], ylabel=nm['asd'])
        leg2(I, 'F07', ax, [ln_r, ln_s], [nm['real'], nm['sim']], prefer=('upper right',))
        files = save2(fig, out, 'F07_asd_real_vs_sim_H1')
    I.info['F07'] = dict(row_index=r['index'], block_id=r['block_id'], psd_window=(r['psd_start'], r['psd_end']),
                         sim_noise_s=float(r['noise']['H1'].duration), welch_segment_s=float(g1.PSD_SEGMENT_DURATION_S),
                         simulated='see F07_simulated_noise (median of the realizations, seeds listed)')
    return files


def f24(I, out):
    r = example_row(I, 'F24')
    nm, (lo, hi) = NAMES['F07'], CFG['figure_options']['F07']['f_range']
    with big_rc():
        fig, axes = plt.subplots(len(DETECTORS), 1, figsize=fsize('tall_size'), sharex=True)
        for ax, ifo in zip(axes, DETECTORS):
            real, sim = asd_pair(I, r, ifo)
            ln_r, ln_s = draw_asd_pair(ax, real, sim, lo, hi)
            ax.text(0.02, 0.06, ifo, transform=ax.transAxes, ha='left', va='bottom', fontsize=ST2['annot_size'],
                    color=DET2[ifo], fontweight='bold',
                    bbox=dict(boxstyle='round,pad=0.25', facecolor=COL['text_box'], edgecolor=COL['grid'],
                              alpha=ST['legend_alpha']))
        axes[-1].set_xlabel(nm['freq'])
        fig.supylabel(nm['asd'], fontsize=ST2['axes_size'])
        leg2(I, 'F24', axes[0], [ln_r, ln_s], [nm['real'], nm['sim']], prefer=('upper right',))
        fig.tight_layout()
        files = save2(fig, out, 'F24_asd_real_vs_sim_3det')
    return files


# ---- F08a-d ----------------------------------------------------------------------------------------------------
def f08(step):
    def fn(I, out):
        r = example_row(I, f'F08{step}')
        nm, opt = NAMES['F08'], CFG['figure_options']['F08']
        proc = g1.PROCESSOR
        fs = 1.0 / float(g1.CONFIG.delta_t)
        lo_b, hi_b = m11.BAND_HZ
        dur = float(proc.whitening_max_filter_duration)

        def seg_of(key):
            t, x = r[key]
            m = (t >= r['seg'][0]) & (t < r['seg'][1])
            return t[m], x[m]

        def norm_t(x):
            return x / np.std(x)

        def norm_f(f, a):
            return a / np.median(a[(f >= lo_b) & (f <= hi_b)])

        series = {'a': [('raw', COL2['before'], 1.0, nm['raw']),
                        ('white', DET2['H1'], 0.75, nm['white'].format(dur=dur))],
                  'b': [('white', COL2['before'], 1.0, nm['white'].format(dur=dur)),
                        ('band', DET2['H1'], 0.75, nm['band'].format(lo=lo_b, hi=hi_b))],
                  'c': [('band', DET2['H1'], 1.0, nm['band'].format(lo=lo_b, hi=hi_b))],
                  'd': [('X', DET2['H1'], 1.0, nm['x'])]}[step]
        with big_rc():
            fig, (at, af) = plt.subplots(1, 2, figsize=fsize('wide2_size'), width_ratios=opt['width_ratios'])
            handles, labels, asd = [], [], []
            for key, c, al, lab in series:
                t, x = seg_of(key) if key != 'X' else r['X']
                y = norm_t(x) if step in 'ab' else x
                at.plot(t, y, color=c, alpha=al, lw=0.7, rasterized=True)
                f, a = welch_asd(x, fs)
                asd.append((f, a, c, lab))
                handles.append(Line2D([], [], color=c, lw=2.0))
                labels.append(lab)
            if step == 'c':
                at.axvspan(*r['win'], color=COL2['window'], alpha=ALPHA['final_window'], lw=0, zorder=0.2)
                t, x = seg_of('band')
                w = (t >= r['win'][0]) & (t < r['win'][1])
                f, a = welch_asd(x[w], fs)
                asd.append((f, a, COL2['before'], nm['window_asd']))
                handles += [Line2D([], [], color=COL2['before'], lw=2.0),
                            Patch(color=COL2['window'], alpha=ALPHA['final_window'])]
                labels += [nm['window_asd'], nm['window']]
            band_shade(af, lo_b, hi_b)
            for f, a, c, lab in asd:
                m = (f >= opt['f_range'][0]) & (f <= opt['f_range'][1])
                af.loglog(f[m], norm_f(f, a)[m], color=c, lw=1.6)
            at.set(xlabel=nm['time'], ylabel=nm['y_norm'] if step in 'ab' else (nm['y_white'] if step == 'c'
                                                                                 else nm['y_x']),
                   xlim=r['seg'] if step != 'd' else r['win'])
            at.xaxis.set_major_locator(MaxNLocator(4))
            af.set(xlabel=nm['freq'], ylabel=nm['asd_norm'], xlim=tuple(opt['f_range']))
            af.grid(True, which='major', axis='both')
            at.set_title(nm[f'title_{step}'].format(dur=dur, lo=lo_b, hi=hi_b), loc='left')
            leg2(I, f'F08{step}', [at, af], handles, labels)
            fig.tight_layout()
            suffix = {'a': 'whitening', 'b': 'bandpass', 'c': 'window', 'd': 'input'}[step]
            files = save2(fig, out, f'F08{step}_processing_{suffix}')
        I.info.setdefault('F08', dict(row_index=r['index'], detector='H1', segment=r['seg'], window=r['win'],
                                      whitening_filter_s=dur, band_hz=list(m11.BAND_HZ),
                                      normalisation='time panels a, b: series / its std; ASD panels: ASD / its '
                                                    'median in the processing band',
                                      asd='scipy Welch, Hann, figure_options.F08.welch_nperseg, 50 %, median'))
        return files
    return fn


# ---- F09a/b and F25a/b: real events ----------------------------------------------------------------------------
def first_model_events(I, fid):
    """cpan_results Inputs.events (LVK samples, order, current-model mu and 90 % interval, as F11v2) and the M11.14
    first-model rows (point + conservative Mondrian interval, as make_presentation_figures r1)."""
    ev = I.cr().events()
    path, t = I.mp().m11_real()
    I.use(path)
    order = ev['order']
    I.check(all(e in set(t.event) for e in order), f'{fid}: every real event has a first-model row (M11.14)')
    return ev, t, order


def first_model_values(I, t, lab, order, fid):
    tab = t[t.label == lab].set_index('event')
    I.check(not tab.index.duplicated().any(), f'{fid}: one first-model row per event ({lab})')
    tab = tab.reindex(order)
    I.check(tab.prediction.notna().all(), f'{fid}: first-model prediction for every event ({lab})')
    return tuple(tab[c].to_numpy(float) for c in ('prediction', 'lower', 'upper'))


def f09(lab, name):
    def fn(I, out):
        fid = name.split('_')[0]
        ev, t, order = first_model_events(I, fid)
        j = LABELS.index(lab)
        qs = np.array([np.quantile(ev['samples'][e][:, j], [0.05, 0.5, 0.95]) for e in order])
        p, lo, hi = first_model_values(I, t, lab, order, fid)
        nm, dx = NAMES['F09'], CFG['figure_options']['F09']['dx']
        x = np.arange(len(order))
        with big_rc():
            fig, ax = plt.subplots(figsize=fsize())
            ax.errorbar(x - dx, qs[:, 1], yerr=[qs[:, 1] - qs[:, 0], qs[:, 2] - qs[:, 1]], fmt='_', ms=18, mew=3,
                        color=COL2['lvk_bar'], lw=2.6, capsize=5)
            ax.errorbar(x + dx, p, yerr=np.clip([p - lo, hi - p], 0, None), fmt='o', ms=10, color=COL2['initial'],
                        lw=2.6, capsize=5)
            event_ticks(ax, order, ev['oos'])
            ax.set_ylabel(var2(lab))
            ax.yaxis.set_major_locator(MaxNLocator(5))
            leg2(I, fid, ax, [Line2D([], [], color=COL2['lvk_bar'], marker='_', ms=18, mew=3, lw=2.6),
                              Line2D([], [], color=COL2['initial'], marker='o', ms=10, lw=2.6)],
                 [nm['lvk'], nm['first']])
            files = save2(fig, out, name)
        I.info[fid] = dict(events=order, first_model='M11 (M11.14 lvk_comparison.csv, Mondrian conservative)',
                           values={e: dict(lvk_q05=qs[k, 0], lvk_median=qs[k, 1], lvk_q95=qs[k, 2], first=p[k],
                                           first_lower=lo[k], first_upper=hi[k]) for k, e in enumerate(order)})
        return files
    return fn


def f25(lab, name):
    def fn(I, out):
        CR = CRm()
        fid = name.split('_')[0]
        ev, t, order = first_model_events(I, fid)
        j = LABELS.index(lab)
        smp = [ev['samples'][e][:, j] for e in order]
        qs = np.array([np.quantile(s_, [0.05, 0.5, 0.95]) for s_ in smp])
        mu = np.array([ev['mu'][e][j] for e in order])
        clo, chi = np.array([ev['lo'][e][j] for e in order]), np.array([ev['hi'][e][j] for e in order])
        p, lo, hi = first_model_values(I, t, lab, order, fid)
        nm, opt = NAMES['F25'], CFG['figure_options']['F25']
        yl = [None if v is None else float(v) for v in (CR.CFG['figure_options']['F11v2']['ylim'].get(lab)
                                                         or [None, None])]
        x = np.arange(len(order))
        with big_rc():
            fig, ax = plt.subplots(figsize=fsize())
            CR.half_violins(ax, smp, x, [CR.EVC[e] for e in order])  # as F11v2 (colours, alpha, edge)
            ax.errorbar(x - 0.1, qs[:, 1], yerr=[qs[:, 1] - qs[:, 0], qs[:, 2] - qs[:, 1]], fmt='_',
                        color=CR.COL['lvk_summary'], ms=14, mew=2.5, capsize=0, lw=2.0)
            ax.errorbar(x + opt['dx_first'], p, yerr=np.clip([p - lo, hi - p], 0, None), fmt='s', ms=9,
                        color=COL2['initial'], lw=2.4, capsize=4)
            ax.errorbar(x + opt['dx_current'], mu, yerr=[mu - clo, chi - mu], fmt='o', ms=9, color=COL2['current'],
                        lw=2.6, capsize=4)
            ax.set_ylabel(var2(lab))
            ax.set_ylim(*yl)
            ax.yaxis.set_major_locator(MaxNLocator(5))
            event_ticks(ax, order, ev['oos'])
            lvk = (Patch(facecolor=CR.COL['lvk_neutral'], alpha=0.65),
                   Line2D([], [], color=CR.COL['lvk_summary'], marker='_', ms=14, mew=2.5, lw=2.0))
            leg2(I, fid, ax, [lvk, Line2D([], [], color=COL2['initial'], marker='s', ms=9, lw=2.4),
                              Line2D([], [], color=COL2['current'], marker='o', ms=9, lw=2.6)],
                 [nm['lvk'], nm['first'], nm['current']], handler_map={tuple: HandlerTuple(ndivide=None)})
            top = ax.get_ylim()[1]
            files = save2(fig, out, name)
        I.info[fid] = dict(events=order, ylim_config=yl, out_of_support=ev['oos'],
                           above_upper_ylim=[e for k, e in enumerate(order)
                                             if max(qs[k, 2], chi[k], hi[k], smp[k].max()) > top],
                           current_model=CR.TAG + ' (90 % conformal interval, real-events JSON)',
                           first_model='M11 (M11.14 lvk_comparison.csv, Mondrian conservative)')
        return files
    return fn


# ---- F10 -------------------------------------------------------------------------------------------------------
def find_key(obj, key):
    if isinstance(obj, dict):
        if key in obj:
            return obj[key]
        for v in obj.values():
            hit = find_key(v, key)
            if hit is not None:
                return hit
    return None


def psd_names_in(obj, models, path=''):
    """(json path, value) of every string in `obj` that is the name of a pycbc analytic PSD model."""
    if isinstance(obj, dict):
        return [h for k, v in obj.items() for h in psd_names_in(v, models, f'{path}.{k}')]
    if isinstance(obj, list):
        return [h for i, v in enumerate(obj) for h in psd_names_in(v, models, f'{path}[{i}]')]
    return [(path, obj)] if isinstance(obj, str) and obj in models else []


def f10(I, out):
    """M10 (pipeline before M11) analytic ASD vs the empirical O3b ASD of the example row's block (H1). The M10
    generation config is read read-only from git (`git show <ref>:<path>`, no checkout); the PSD name must be a
    pycbc analytic model named in that config, or set explicitly in figure_options.F10.psd_name."""
    import subprocess
    import pycbc.psd
    opt, nm = CFG['figure_options']['F10'], NAMES['F10']
    spec = f"{opt['git_ref']}:{opt['config_path']}"
    try:
        txt = subprocess.run(['git', 'show', spec], cwd=ROOT, check=True, capture_output=True, text=True).stdout
        sha = subprocess.run(['git', 'rev-parse', opt['git_ref']], cwd=ROOT, check=True, capture_output=True,
                             text=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError) as e:
        raise MissingInput(f'git show {spec} failed: {e}')
    c = json.loads(txt)
    models = set(pycbc.psd.get_psd_model_list())
    found = psd_names_in(c, models)
    I.info['F10'] = dict(m10_config=spec, git_commit=sha, analytic_psd_names_in_config=found,
                         psd_name_override=opt.get('psd_name'))
    name = opt.get('psd_name') or (found[0][1] if len(found) == 1 else None)
    if name is None:
        raise NotAvailable(f'{spec} (commit {sha[:12]}) names no pycbc analytic PSD '
                           f'({"several: " + str(found) if found else "none"}); its signal_processor only says '
                           f"whitening_method {find_key(c, 'whitening_method')!r}. The PSD would come from code "
                           'defaults, which were not read; set figure_options.F10.psd_name to draw it.')
    require(name in models, f'F10: {name!r} is not a pycbc analytic PSD model')
    # Minimum frequency of from_string: the low-frequency cutoff of the M10 config (first key of
    # figure_options.F10.f_low_keys present in it; the key actually used is recorded).
    f_low_key = next((k for k in opt['f_low_keys'] if find_key(c, k) is not None), None)
    if f_low_key is None:
        raise MissingInput(f"{spec}: none of {opt['f_low_keys']} in the M10 config")
    f_low = float(find_key(c, f_low_key))
    I.info['F10'].update(psd_name=name, psd_source=opt['psd_source'], f_low=f_low, f_low_key=f_low_key,
                         f_low_source=spec)
    r = example_row(I, 'F10')
    emp = native_psd(r['long']['H1'], r['psd_start'], r['psd_end'])
    ana = pycbc.psd.from_string(name, len(emp), float(emp.delta_f), f_low)
    lo, hi = opt['f_range']
    f, a = asd_of(emp, lo, hi)
    fa, aa = asd_of(ana, lo, hi)
    ok = aa > 0
    with big_rc():
        fig, ax = plt.subplots(figsize=fsize())
        la, = ax.loglog(fa[ok], aa[ok], color=COL2['analytic'], lw=2.2, zorder=2)
        le, = ax.loglog(f, a, color=COL2['real_asd'], lw=COL2['real_lw'], alpha=COL2['real_alpha'], zorder=3)
        ax.set(xlim=(lo, hi), xlabel=nm['freq'], ylabel=nm['asd'])
        ax.grid(True, which='major', axis='both')
        leg2(I, 'F10', ax, [le, la], [nm['empirical'], nm['analytic'].format(name=name)], prefer=('upper right',))
        files = save2(fig, out, 'F10_design_vs_empirical_asd')
    I.info['F10'].update(delta_f=float(emp.delta_f), length=len(emp),
                         empirical=f"H1, block {r['block_id']} of row {r['index']} (native 1/8 Hz, Welch 8 s)")
    return files


# ---- F11 / F12 -------------------------------------------------------------------------------------------------
def f11(I, out):
    import pandas as pd
    ctx = I.mp()
    h5, split = ctx.g3_paths()
    I.use(h5)
    I.use(split)
    with np.load(split) as a:
        row_id = int(np.min(a['train_idx']))   # first train row, as make_presentation_figures d0_psd
    with h5py.File(h5, 'r') as h:
        I.check(h.attrs.get('experiment_id') == ctx.g3_dataset_id, 'F11: HDF5 is the G3 dataset')
        bid = h['block_id'][row_id]
        bid = bid.decode() if isinstance(bid, bytes) else str(bid)
        ps, pe = float(h['psd_start'][row_id]), float(h['psd_end'][row_id])
    man = pd.DataFrame([dict(block_id=bid, psd_start=ps, psd_end=pe)])
    selected, _ = resolve_cached_psd_files(I.root, man)
    for p in file_paths_in(selected):
        I.use(p)
    strains = read_psd_intervals(next(man.itertuples()), selected)
    nm, opt = NAMES['F11'], CFG['figure_options']['F11']
    f, a = asd_of(native_psd(strains['H1'], ps, pe), *opt['f_range'])
    with big_rc():
        fig, ax = plt.subplots(figsize=fsize('long_size'))
        # One series: no legend (general rule); the shaded band is named by a label inside it, at the top.
        band_shade(ax, *opt['shade_hz'])
        ax.loglog(f, a, color=COL2['real_line'], lw=1.2)
        ax.set(xlim=tuple(opt['f_range']), xlabel=nm['freq'], ylabel=nm['asd'])
        ax.grid(True, which='major', axis='both')
        ax.text(math.sqrt(opt['shade_hz'][0] * opt['shade_hz'][1]), 0.95,
                nm['shade'].format(lo=opt['shade_hz'][0], hi=opt['shade_hz'][1]), transform=ax.get_xaxis_transform(),
                ha='center', va='top', fontsize=ST2['annot_size'], color=COL2['ink'])
        files = save2(fig, out, 'F11_asd_train_block_H1')
    I.info['F11'] = dict(train_row=row_id, block_id=bid, psd_window=(ps, pe), detector='H1')
    return files


def f12(I, out):
    from scipy.signal import welch
    from scripts.m13.m13_0c_whitening_sweep import (DETECTORS as D0, PILOT_ROWS, SAMPLE_RATE, WELCH_NPERSEG,
                                                    analyse_pilot, dataset_id)
    ctx = I.mp()
    proc = I.data_root / 'processed'
    p05 = proc / dataset_id(0.5) / f'pilot_{PILOT_ROWS}.h5'
    if not p05.exists():
        raise MissingInput(f'missing {p05}')
    f, med05 = analyse_pilot(I.use(p05))[:2]
    p16 = proc / dataset_id(16.0) / f'pilot_{PILOT_ROWS}.h5'
    if p16.exists():   # same rule as make_presentation_figures d0_whitening
        f16, med16 = analyse_pilot(I.use(p16))[:2]
        src16 = f'{PILOT_ROWS} M13.0c pilot rows'
    else:
        h5, split = ctx.g3_paths()
        with np.load(I.use(split)) as a:
            rows = np.sort(a['val_idx'])[:PILOT_ROWS]
        with h5py.File(I.use(h5), 'r') as h:
            I.check(h.attrs.get('experiment_id') == ctx.g3_dataset_id, 'F12: HDF5 is the G3 dataset')
            I.check(float(h.attrs['whitening_max_filter_duration_s']) == 16.0, 'F12: G3 whitening filter is 16 s')
            I.check((h['status'][rows] == 1).all(), 'F12: G3 val rows generated')
            X = h['X'][rows].astype(np.float64)
        f16, pw = welch(X, fs=SAMPLE_RATE, nperseg=WELCH_NPERSEG, axis=-1)
        med16, src16 = np.median(pw, axis=0), f'first {PILOT_ROWS} val rows of G3'
    I.check(np.array_equal(f, f16), 'F12: same Welch frequency grid for both filters')
    k = list(D0).index('V1')
    nm, opt = NAMES['F12'], CFG['figure_options']['F12']
    m = (f >= opt['f_range'][0]) & (f <= opt['f_range'][1])
    vals = np.concatenate([med05[k][m], med16[k][m]])
    vals = vals[vals > 0]
    top = 2.0 * vals.max()
    bottom = max(0.5 * vals.min(), top * float(opt['rel_floor']))
    with big_rc():
        fig, ax = plt.subplots(figsize=fsize())
        l05, = ax.semilogy(f[m], med05[k][m], color=COL2['f12_0p5'], lw=COL2['f12_0p5_lw'], zorder=2)
        l16, = ax.semilogy(f[m], med16[k][m], color=COL2['f12_16'], lw=COL2['f12_16_lw'], zorder=3)  # on top
        ax.set(xlim=tuple(opt['f_range']), ylim=(bottom, top), xlabel=nm['freq'], ylabel=nm['y'])
        ax.grid(True, which='major', axis='both')
        leg2(I, 'F12', ax, [l05, l16], [nm['f05'], nm['f16']])
        files = save2(fig, out, 'F12_median_spectrum_X_V1')
    I.info['F12'] = dict(detector='V1', source_0p5s=f'{PILOT_ROWS} M13.0c pilot rows', source_16s=src16,
                         ylim=(bottom, top), clipped_below=int(np.sum(vals < bottom)))
    return files


# ---- F13a-f ----------------------------------------------------------------------------------------------------
F13_F220 = ('<256', '256-512', '>512')   # non-overlapping f220 classes of make_presentation_figures f4


def f13(lab, grouping, name):
    def fn(I, out):
        MP, ctx = MPm(), I.mp()
        fid = name.split('_')[0]
        s = ctx.s3b4a()
        I.use(ctx.m13_dir / 'M13_3b_4a_evaluation_summary.json')
        t = [r for r in MP.sel(s['band'], grouping=grouping, label=lab) if r['n'] > 0]
        if grouping == 'f220':
            miss = [c for c in F13_F220 if not any(r['cls'] == c for r in t)]
            I.check(not miss, f'{fid}: f220 classes {F13_F220} in the M13.3b/4a band table')
            t = [next(r for r in t if r['cls'] == c) for c in F13_F220]
        x = np.arange(len(t))
        d, lo, hi = (MP.col(t, k) for k in ('delta_rmse_pct', 'ci95_lo_pct', 'ci95_hi_pct'))
        nm = NAMES['F13']
        with big_rc():
            fig, ax = plt.subplots(figsize=fsize())
            ax.axhline(0.0, color=COL2['refline'], lw=1.2, zorder=1)
            ax.errorbar(x, d, yerr=[d - lo, hi - d], fmt='o', ms=11, color=COL2['current'], lw=2.6, capsize=6,
                        zorder=3)
            ax.set_xticks(x)
            ax.set_xticklabels([MP.pretty_cls(r['cls']) for r in t])
            ax.set(xlabel=nm['x_f220'] if grouping == 'f220' else var2('total_mass'),
                   ylabel=nm['y'].format(var=var2(lab, unit=False)))
            # One series: no legend; the comparison is the axes title (wrapped to the axes width).
            # Fixed descriptive title from the config (no internal model names).
            ax.set_title(textwrap.fill(nm['title'], int(ST2['title_wrap_chars'])), loc='left',
                         fontsize=ST2['annot_size'])
            files = save2(fig, out, name)
        I.info[fid] = dict(label=lab, grouping=grouping, classes=[r['cls'] for r in t], n=[r['n'] for r in t],
                           delta_rmse_pct=d, ci95=[lo, hi], comparison='3b (mean seeds) vs G1 (mean R2/R3), val, '
                                                                        'paired row bootstrap of M13_3b_4a cell 9')
        return files
    return fn


# ---- F14a/b ----------------------------------------------------------------------------------------------------
def start_data(I, r):
    """Raw inject(0, s) and its whitening (F03 stages) for A and S15 in H1, window around the start of A."""
    if 'f14' in r:
        return r['f14']
    C = clean_injected(I, r)
    ifo, proc, opt = 'H1', g1.PROCESSOR, CFG['figure_options']['F14']
    a = np.asarray(C['A'][ifo].numpy(), float)
    nz = np.flatnonzero(a != 0)
    I.check(nz.size > 0, 'F14: A has samples in the processing segment')
    t_raw = times(C['A'][ifo], r['tc'])
    t0 = float(t_raw[nz[0]])
    win = (t0 - opt['pre_s'], t0 + opt['post_s'])
    D = {}
    for key in ('A', 'S15'):
        s = C[key][ifo]
        white = stages(proc, s, r['psds'][ifo])[0]
        D[key] = dict(raw=(times(s, r['tc']), np.asarray(s.numpy(), float)),
                      white=(times(white, r['tc']), np.asarray(white.numpy(), float)))

    def lim(kind):
        v = [np.abs(x[(t >= win[0]) & (t <= win[1])]).max() for k in D for t, x in [D[k][kind]]]
        return 1.08 * max(v)

    r['f14'] = dict(D=D, win=win, t0=t0, lim_raw=lim('raw'), lim_white=lim('white'),
                    clipped=C['A_clipped_before'][ifo])
    return r['f14']


def f14(key, name):
    def fn(I, out):
        fid = name.split('_')[0]
        r = example_row(I, fid)
        f_low = float(getattr(g1.CONFIG, 'low_frequency_cutoff', float('nan')))
        I.check(f_low == 30.0, 'F14: G3 waveform A starts at the 30 Hz low-frequency cutoff of the config')
        S = start_data(I, r)
        nm = NAMES['F14']
        title = (nm['title_a'].format(f=f_low) if key == 'A' else
                 nm['title_b'].format(lo=g3t.S15_F_LOWER, hi=g3t.S15_TAPER_END_HZ, beta=m11.CLICK_BETA))
        c = COL2['step'] if key == 'A' else COL2['taper']
        with big_rc():
            fig, (a1, a2) = plt.subplots(2, 1, figsize=fsize('tall_size'), sharex=True)
            for ax, kind, scale, lim, ylab in ((a1, 'raw', 1e-21, S['lim_raw'], nm['y_raw']),
                                               (a2, 'white', 1.0, S['lim_white'], nm['y_white'])):
                t, x = S['D'][key][kind]
                m = (t >= S['win'][0]) & (t <= S['win'][1])
                ax.plot(t[m], x[m] / scale, color=c, lw=1.8)
                ax.axvline(S['t0'], color=COL2['refline'], ls=':', lw=1.4)
                ax.set(ylabel=ylab, ylim=(-lim / scale, lim / scale))
                ax.yaxis.set_major_locator(MaxNLocator(4, symmetric=True))
            a1.set_xlim(*S['win'])
            a1.set_title(title, loc='left')
            a2.set_xlabel(nm['time'])
            fig.tight_layout()
            files = save2(fig, out, name)
        I.info[fid] = dict(row_index=r['index'], detector='H1', signal='A (G3)' if key == 'A' else 'S15 (G3T)',
                           window_rel_tc_s=S['win'], start_of_A_rel_tc_s=S['t0'],
                           A_samples_clipped_before_processing_start=S['clipped'],
                           axes='same x and y limits in F14a and F14b',
                           whitening='SignalProcessor._whiten_with_psd of inject(0, s) with the row PSD (F03 stages)')
        return files
    return fn


# ---- F15 / F16 -------------------------------------------------------------------------------------------------
def f15(I, out):
    MP, ctx = MPm(), I.mp()
    opt, nm = CFG['figure_options']['F15'], NAMES['F15']
    epoch_mark = int(ctx.s3a()['settings']['epoch_mark'])
    I.use(ctx.m13_dir / 'M13_3a_evaluation_summary.json')
    I.check(epoch_mark == MP.DROPOUT_OFF_EPOCH, f'F15: M13.3a epoch mark = dropout-off epoch {MP.DROPOUT_OFF_EPOCH}')
    h = {k: ctx.hist(k) for k in ('R1', 'R2')}
    for k in h:
        I.use(ctx.hist_path(k))
    I.check(not h['R1']['dropout_off'].astype(bool).any(), 'F15: R1 dropout active in every epoch')
    off = np.flatnonzero(h['R2']['dropout_off'].astype(bool))
    I.check(off.size and int(h['R2']['epoch'][off[0]]) == epoch_mark, f'F15: R2 dropout off from epoch {epoch_mark}')
    for k in h:
        miss = [x for x in (opt['slope_key'], opt['lr_key']) if x not in h[k]]
        if miss:
            raise MissingInput(f'history.npz of {k} has no {miss}; keys: {sorted(h[k])}')
    with big_rc():
        fig, ax = plt.subplots(figsize=fsize())
        ax2 = ax.twinx()
        ax2.spines['right'].set_visible(True)
        hs = []
        for k in ('R1', 'R2'):
            s = np.asarray(h[k][opt['slope_key']], float)
            s = s[:, 0] if s.ndim == 2 else s
            ok = np.isfinite(s)
            ln, = ax.plot(h[k]['epoch'][ok], s[ok], 'o-', ms=4, color=COL2[f'f15_{k}'], lw=2.0, zorder=3)
            hs.append(ln)
        lr = np.asarray(h['R2'][opt['lr_key']], float)
        lr_ln, = ax2.plot(h['R2']['epoch'], lr, '--', color=COL2['lr'], lw=2.0)
        lr_check = lr_vs_theory(np.asarray(h['R2']['epoch'], float), lr, opt['lr_theory'])
        mk = ax.axvline(epoch_mark, color=COL2['refline'], ls=':', lw=1.8)
        ax.axhline(1.0, color=COL2['refline'], lw=1.0, zorder=1)
        ax.set(xlabel=nm['epoch'], ylabel=nm['slope'])
        ax2.set_ylabel(nm['lr'])
        ax2.grid(False)
        leg2(I, 'F15', ax, hs + [lr_ln, mk], [nm['R1'], nm['R2'], nm['lr_legend'],
                                            nm['mark'].format(e=epoch_mark)], also=(ax2,))
        files = save2(fig, out, 'F15_slope_train40k_dropout')
    I.info['F15'] = dict(label='chirp_mass', runs={k: MP.G1_HIST_SPECS[i][1] for i, k in ((0, 'R1'), (1, 'R2'))},
                         slope_key=opt['slope_key'], lr_key=opt['lr_key'], lr_of='R2',
                         lr_equal_R1_R2=bool(np.array_equal(np.asarray(h['R1'][opt['lr_key']]), lr)),
                         lr_vs_theory=lr_check)
    return files


def lr_vs_theory(epoch, lr, th):
    """Informative (never aborts): lr_first against the M13.3 schedule as configured (figure_options.F15.lr_theory):
    linear warm-up over `warmup_epochs`, then cosine to 0 at `total_epochs`, peak lr0. Epoch counter t = epoch -
    first epoch (0-based), LR at the start of the epoch: t < W -> lr0 (t + 1) / W, else
    lr0 / 2 (1 + cos(pi (t - W) / (T - W))). Epochs where the theory is 0 are excluded from the relative deviation."""
    lr0, W, T = float(th['lr0']), int(th['warmup_epochs']), int(th['total_epochs'])
    t = epoch - epoch.min()
    theo = np.where(t < W, lr0 * (t + 1) / W, 0.5 * lr0 * (1 + np.cos(np.pi * (t - W) / (T - W))))
    ok = np.isfinite(lr) & (theo > 0)
    rel = np.abs(lr[ok] / theo[ok] - 1)
    warm = ok & (t < W)
    cos_ = ok & (t >= W)
    return dict(formula='t = epoch - first epoch; t < W: lr0 (t + 1) / W; else lr0 / 2 (1 + cos(pi (t - W) / (T - W)))',
                lr0=lr0,
                warmup_epochs=W, total_epochs=T, n_compared=int(ok.sum()),
                max_rel_dev=float(rel.max()) if rel.size else None,
                epoch_of_max=float(epoch[ok][int(np.argmax(rel))]) if rel.size else None,
                max_rel_dev_warmup=float(np.abs(lr[warm] / theo[warm] - 1).max()) if warm.any() else None,
                max_rel_dev_cosine=float(np.abs(lr[cos_] / theo[cos_] - 1).max()) if cos_.any() else None,
                note='informative: the exact step at which lr_first is logged (first batch of the epoch) and the '
                     'per-step warm-up are not read from the trainer, so a deviation in the warm-up epochs or of '
                     'about one epoch of cosine phase is expected')


def f16(I, out):
    MP, ctx = MPm(), I.mp()
    m = ctx.json(ctx.m13_5_path)
    I.use(ctx.m13_5_path)
    # LABELS here is a tuple (generate_m11_final_G1) and the JSON gives a list: compare as lists.
    I.info['F16_checks'] = dict(labels=dict(expected=list(LABELS), found=m.get('labels')),
                                dataset_id=dict(expected=ctx.g3_dataset_id, found=m.get('dataset_id')))
    I.check(list(m.get('labels') or []) == list(LABELS), 'F16: M13.5 summary label order')
    I.check(m.get('dataset_id') == ctx.g3_dataset_id, 'F16: M13.5 summary dataset is the G3 dataset')
    key, tag = next(iter(MP.RENOISE_TAGS.items()))   # the first network listed (as make_presentation_figures f6)
    if tag not in m['results']:
        raise MissingInput(f'{tag} not in {ctx.m13_5_path.name}')
    r = m['results'][tag]['chirp_mass']
    nm = NAMES['F16']
    fields = ('MSE_train_orig', 'MSE_train_new', 'MSE_val40k')
    with big_rc():
        fig, ax = plt.subplots(figsize=fsize())
        for k, fld in enumerate(fields):
            ax.bar(k, r[fld], width=0.65, color=COL2['f16'][k])
            ax.text(k, r[fld], f'{r[fld]:.3f}', ha='center', va='bottom', fontsize=ST2['annot_size'])
        ax.set_xticks(range(3))
        ax.set_xticklabels([nm[f] for f in fields])
        ax.set_ylabel(nm['y'])
        ax.set_ylim(0, 1.15 * max(r[f] for f in fields))
        ax.grid(False, axis='x')
        files = save2(fig, out, 'F16_renoise_mse_chirp_mass')
    I.info['F16'] = dict(model=key, tag=tag, label='chirp_mass', values={f: r[f] for f in fields},
                         units='standardised (train-only scaler)')
    return files


# ---- F17a-d ----------------------------------------------------------------------------------------------------
def bank_keys(I):
    keys = np.load(I.use(I.bank_dir / 'bank_psd_key.npy'))
    return np.array([k.decode() if isinstance(k, bytes) else str(k) for k in keys.tolist()])


def aug_row(I):
    """F17 row (config aug_example_row): the noise bank holds train blocks only, so the val example row cannot be
    used. First idx_train row (ascending) with total_mass in the range whose block (= psd_key) is in
    bank_psd_key.npy; rebuilt as the F02/F03 row (same G-REC against the G3 trainio X, not a run gate)."""
    if I._aug is not None:
        I.used += I._aug['used']
        return I._aug
    start = len(I.used)
    opt = CFG['aug_example_row']
    lo, hi = opt['total_mass_range']
    ks = set(bank_keys(I).tolist())
    idx = np.sort(np.asarray(I.splits['train'], dtype=np.int64))
    mtot = I.df.loc[idx, 'total_mass'].to_numpy(dtype=np.float64)
    bids = I.df.loc[idx, 'block_id'].astype(str).to_numpy()
    hit = np.flatnonzero((mtot >= lo) & (mtot <= hi) & np.isin(bids, list(ks)))
    if not hit.size:
        raise MissingInput(f'no train row with {lo:g} <= total_mass <= {hi:g} whose block is in bank_psd_key.npy')
    index = int(idx[hit[0]])
    R = rebuild(I, index, tag='F17 aug row', gate=False)
    row = R.row
    I.info['F17_aug_row'] = dict(
        row_index=index, split='train', block_id=str(row['block_id']),
        selection=f'first idx_train (ascending) with {lo:g} <= total_mass <= {hi:g} and block in bank_psd_key.npy',
        n_candidates=int(hit.size), labels={k: float(row[k]) for k in LABELS}, mass_1=float(row['mass_1']),
        mass_2=float(row['mass_2']), target_network_snr=float(row['target_network_snr']),
        final_network_snr=float(R.meta['final_network_snr']))
    I._aug = dict(index=index, block_id=str(row['block_id']), tc=float(R.cap.geocentric_time), noise=R.nt.noise,
                  psds=R.cap.psds, injector=R.injector, s_A=R.s_A, s_T=R.s_T,
                  d_A={k: R.inj_A[k].strain for k in DETECTORS}, d_T=R.d_T,
                  raw_T=np.asarray(R.raw_T, dtype=np.float64), used=list(I.used[start:]))
    return I._aug


def augmentation_data(I, r):
    if 'f17' in r:
        return r['f17']
    ifo, proc = 'H1', g1.PROCESSOR
    d = DETECTORS.index(ifo)
    I.check(not proc.apply_standardization, 'F17: processor output L(.) is before the z-score')
    C = clean_injected(I, r)
    Ls = np.asarray(stages(proc, C['S15'][ifo], r['psds'][ifo])[2].numpy(), float)
    Ln = np.asarray(stages(proc, r['noise'][ifo], r['psds'][ifo])[2].numpy(), float)
    I.check(np.allclose(Ls + Ln, r['raw_T'][d], rtol=0, atol=1e-6 * np.abs(r['raw_T'][d]).max()),
            'F17: L(s) + L(n) = L(s + n) of the row (linear processing)')
    ks = bank_keys(I)
    hit = np.flatnonzero(ks == r['block_id'])
    if not hit.size:
        raise MissingInput(f"block {r['block_id']} of row {r['index']} has no realization in bank_psd_key.npy")
    k0 = int(hit[int(CFG['figure_options']['F17']['bank_k'])])
    bank = np.load(I.use(I.bank_dir / 'bank_X.npy'), mmap_mode='r')
    nk = np.asarray(bank[k0, d], dtype=np.float64)
    I.check(nk.shape == Ls.shape and np.isfinite(nk).all(), 'F17: bank realization of the block, same length as L(s)')
    flipped = -nk[::-1]          # epsilon = -1 (sign) and R = time reversal
    z = zscore(Ls + flipped)
    lim = 1.05 * max(np.abs(Ls).max(), np.abs(nk).max())
    r['f17'] = dict(t=np.arange(Ls.size) * float(g1.CONFIG.delta_t), Ls=Ls, nk=nk, flipped=flipped, z=z, lim=lim,
                    bank_row=k0, n_bank_rows_of_block=int(hit.size))
    return r['f17']


def f17(step, name):
    def fn(I, out):
        r = aug_row(I)   # train row of a bank block (F17 only); not the val example row
        A = augmentation_data(I, r)
        nm = NAMES['F17']
        y, c = {'a': (A['Ls'], COL2['current']), 'b': (A['nk'], COL2['before']),
                'c': (A['flipped'], COL2['before']), 'd': (A['z'], DET2['H1'])}[step]
        with big_rc():
            fig, ax = plt.subplots(figsize=fsize('wide_size'))
            ax.plot(A['t'], y, color=c, lw=0.9 if step != 'a' else 1.6, rasterized=step != 'a')
            lim = A['lim'] if step != 'd' else 1.05 * np.abs(A['z']).max()
            ax.set(xlim=(0, A['t'][-1]), ylim=(-lim, lim), xlabel=nm['time'],
                   ylabel=nm['y_z'] if step == 'd' else nm['y'])
            ax.yaxis.set_major_locator(MaxNLocator(4, symmetric=True))
            ax.set_title(nm[f'title_{step}'], loc='left')
            ax.grid(False)
            files = save2(fig, out, name)
        I.info.setdefault('F17', dict(row_index=r['index'], detector='H1', block_id=r['block_id'],
                                      bank_row=A['bank_row'], n_bank_rows_of_block=A['n_bank_rows_of_block'],
                                      transform='c = -reverse(L(n_k)) (epsilon = -1, R = time reversal); '
                                                'd = zscore(L(s) + c) (M13_6 section 5 z-score)',
                                      axes='a, b, c: same x and y limits; d: same x, own y (z-score units)'))
        return files
    return fn


# ---- F18 / F19 -------------------------------------------------------------------------------------------------
def f18(I, out):
    v = noise_variance(I)
    nm = NAMES['F04']
    t, c = v['t'], v['curve'][DETECTORS.index('L1')]
    with big_rc():
        fig, ax = plt.subplots(figsize=fsize())
        band = ax.axhspan(1 - VAR_LIMIT, 1 + VAR_LIMIT, color=COL['band'], alpha=ALPHA['band'], lw=0)
        mk = ax.axvline(MARK_T_S, color=COL['marker_line'], ls='--', lw=1.4)
        ln, = ax.plot(t, c, color=DET2['L1'], lw=1.6)
        lo = min(1 - 1.5 * VAR_LIMIT, float(c.min()) - 0.005)
        hi = max(1 + 1.5 * VAR_LIMIT, float(c.max()) + 0.005)
        ax.set(xlim=(0.0, v['T'] / BANK_FS), ylim=(lo, hi), xlabel=nm['time'], ylabel=nm['y'])
        leg2(I, 'F18', ax, [ln, band, mk], [nm['smooth'].format(n=SMOOTH_SAMPLES) + ', L1',
                                            nm['band'].format(pct=100 * VAR_LIMIT), nm['mark'].format(t=MARK_T_S)])
        files = save2(fig, out, 'F18_noise_variance_L1')
    I.info['F18'] = dict(detector='L1', same_values_as='F04 (L1 panel)', stats=I.info['F04']['per_detector']['L1'])
    return files


def f19(I, out):
    MP, ctx = MPm(), I.mp()
    s6 = ctx.s6()
    I.use(ctx.s6_path)
    I.check('4a_aug' in s6['settings']['arch_aug'], 'F19: 4a_aug in the M13.6 summary')
    t = sorted(MP.sel(s6['tau_deciles'], model='4a_aug', label='chi_eff'), key=lambda r: r['tau_decile'])
    I.check(len(t) == 10, 'F19: 10 tau30 deciles for 4a_aug chi_eff')
    d, lo, hi = (MP.col(t, k) for k in ('delta_rmse_pct', 'ci95_lo_pct', 'ci95_hi_pct'))
    x, nm = np.arange(1, 11), NAMES['F19']
    with big_rc():
        fig, ax = plt.subplots(figsize=fsize())
        ax.axhline(0.0, color=COL2['refline'], lw=1.2, zorder=1)
        ax.errorbar(x, d, yerr=[d - lo, hi - d], fmt='o', ms=10, color=COL2['current'], lw=2.4, capsize=5, zorder=3)
        ax.set(xticks=x, xlabel=nm['x'], ylabel=nm['y'].format(var=var2('chi_eff', unit=False)))
        cmp = f"{MP.sty('4a_aug', short=True)[0]} vs {MP.sty('6a', short=True)[0]}"
        ax.set_title(textwrap.fill(nm['legend'].format(cmp=cmp), int(ST2['title_wrap_chars'])), loc='left',
                     fontsize=ST2['annot_size'])   # one series: no legend
        files = save2(fig, out, 'F19_attention_gain_tau_deciles_chi_eff')
    I.info['F19'] = dict(model='4a_aug (mean of its seeds in the M13.6 summary) vs 6a', label='chi_eff',
                         delta_rmse_pct=d, ci95=[lo, hi], ci='paired row bootstrap of M13_6 cell 9')
    return files


# ---- F20a/b, F21, F22 (cpan_results computations, chirp mass) --------------------------------------------------
def coverage_by_snr(I):
    """F07b of cpan_results_figures for chirp mass: three methods, 10 equal-size test groups of network SNR."""
    CR, cr = CRm(), I.cr()
    q, s7, d = cr.intervals(), cr.s7(), cr.pred('test')
    M = CR.inherited_test(cr)
    gap = float(s7['criteria']['cond_max_gap'])
    snr = cr.snr('test')
    g = CR.quantile_groups(snr, 10)
    xs = np.array([np.median(snr[g == k]) for k in range(10)])
    j, lab = 0, 'chirp_mass'
    ref = next(x for x in s7['test'] if x['role'] == 'selected' and x['label'] == lab)
    hs, ws = CR.hits(d, j, q[lab], 'r_sigma'), CR.widths(d, j, q[lab], 'r_sigma')
    I.check(abs(hs.mean() - ref['coverage']) <= CR.COV_ATOL and np.isclose(ws.mean(), ref['mean_width_phys'],
                                                                           rtol=CR.Q_RTOL),
            'F20: selected test coverage and mean width of chirp mass reproduce M14.7')
    meth = [('raw_single', COL2['method_raw'], CR.hits(d, j, q[lab], 'r'), CR.widths(d, j, q[lab], 'r')),
            ('mondrian_raw', COL2['method_mondrian'], M[lab]['hit'], M[lab]['width']),
            ('normalised_selected', COL2['current'], hs, ws)]
    per = {k: dict(color=c, label=CR.METH[k]['label'], mean_width=np.array([w[g == i].mean() for i in range(10)]),
                   coverage=np.array([h[g == i].mean() for i in range(10)])) for k, c, h, w in meth}
    return xs, per, gap, CR.LEVEL


def f20(which, name):
    def fn(I, out):
        fid = name.split('_')[0]
        xs, per, gap, level = coverage_by_snr(I)
        nm = NAMES['F20']
        with big_rc():
            fig, ax = plt.subplots(figsize=fsize())
            hs = []
            for k, v in per.items():
                ln, = ax.plot(xs, v['coverage' if which == 'a' else 'mean_width'], 'o-', color=v['color'], ms=9,
                              lw=2.4, mec=COL2['marker_edge'], mew=0.8, zorder=3)
                hs.append(ln)
            labels = [v['label'] for v in per.values()]
            if which == 'a':
                band = ax.axhspan(level - gap, level + gap, color=COL2['band_shade'], zorder=0)
                nom = ax.axhline(level, color=COL2['refline'], lw=1.6, zorder=1)
                hs += [nom, band]
                labels += [nm['nominal'].format(level=level), nm['band'].format(gap=gap)]
                ax.set_ylabel(nm['coverage'])
            else:
                ax.set_ylabel(nm['width'].format(var=var2('chirp_mass')))
            ax.set_xlabel(nm['snr'])
            ax.yaxis.set_major_locator(MaxNLocator(5))
            # Outside, above, 2 columns; the three methods first in the same order and colours in F20a and F20b.
            leg_outside(I, fid, fig, hs, labels, ncol=2)
            files = save2(fig, out, name)
        I.info[fid] = dict(split='test', label='chirp_mass', snr_group_median=xs,
                           values={k: v['coverage' if which == 'a' else 'mean_width'] for k, v in per.items()},
                           source='cpan_results_figures F07b computation (quantiles fitted on cal only)')
        return files
    return fn


def f21(I, out):
    CR, cr = CRm(), I.cr()
    d, snr = cr.pred('test'), cr.snr('test')
    rng = np.random.default_rng(CR.SEED_F16)   # chirp mass is the first label of _error_curves: same draws
    j, G = 0, CR.N_GROUPS_F16
    e2, s2 = (d['y'][:, j] - d['mu'][:, j]) ** 2, d['sigma'][:, j] ** 2
    g = CR.quantile_groups(snr, G)
    xm = np.array([np.median(snr[g == k]) for k in range(G)])
    cnt = np.bincount(g, minlength=G)
    rmse, rms_s = np.sqrt(np.bincount(g, e2, G) / cnt), np.sqrt(np.bincount(g, s2, G) / cnt)
    ci = np.empty((G, 2))
    for k in range(G):
        ek = e2[g == k]
        ci[k] = np.percentile(np.sqrt(ek[rng.integers(0, len(ek), (CR.N_BOOT_F16, len(ek)))].mean(1)), [2.5, 97.5])
    nm = NAMES['F21']
    lo, hi = float(min(ci[:, 0].min(), rms_s.min())), float(max(ci[:, 1].max(), rms_s.max()))
    pad = CFG['figure_options']['F21']['ypad'] * (hi - lo)
    with big_rc():
        fig, ax = plt.subplots(figsize=fsize())
        band = ax.fill_between(xm, ci[:, 0], ci[:, 1], color=COL2['current'], alpha=COL2['ci_alpha'], lw=0, zorder=1)
        ln, = ax.plot(xm, rmse, 'o-', color=COL2['current'], ms=9, lw=2.4, zorder=3)
        ls, = ax.plot(xm, rms_s, '--', color=COL2['rms_sigma'], lw=2.4, zorder=2)
        ax.set(xlabel=nm['snr'], ylabel=nm['y'].format(var=var2('chirp_mass')), ylim=(lo - pad, hi + pad))
        ax.yaxis.set_major_locator(MaxNLocator(5))
        leg2(I, 'F21', ax, [(band, ln), ls], [nm['rmse'], nm['rms_sigma']],
             handler_map={tuple: HandlerTuple(ndivide=1)})
        files = save2(fig, out, 'F21_rmse_rms_sigma_vs_snr_chirp_mass')
    I.info['F21'] = dict(split='test', label='chirp_mass', group_median_snr=xm, rows_per_group=cnt, rmse=rmse,
                         rmse_ci95=ci, rms_sigma=rms_s, bootstrap=dict(B=CR.N_BOOT_F16, seed=CR.SEED_F16),
                         source='cpan_results_figures _error_curves (F16) computation, chirp mass')
    return files


def f22(I, out):
    CR, cr = CRm(), I.cr()
    s5, cal, v = cr.s5(), cr.pred('cal'), cr.pred('val')
    I.check((cal['mu'][:, 0] > 0).all() and (v['mu'][:, 0] > 0).all(), 'F22: predicted chirp mass > 0 (tau30)')
    edges = np.asarray(s5['groups']['tau_pred_edges_cal_s'], float)
    I.check(np.allclose(np.quantile(CR.tau30(cal['mu'][:, 0]), np.linspace(0, 1, 11)), edges, rtol=1e-5),
            'F22: Newtonian tau30 of predicted chirp mass reproduces the stored cal decile edges')
    dec = np.searchsorted(edges[1:-1], CR.tau30(v['mu'][:, 0]), side='right')
    stored = {(x['group'], x['pair']): x for x in s5['descriptive']['correlations']}
    z = v['r_std'] / v['sig_std']
    I.check(tuple(CR.PAIRS[0]) == ('chirp_mass', 'total_mass'), 'F22: Mc-M_tot is the first F09a pair (same draws)')
    rng = np.random.default_rng(CR.SEED_BOOT)
    i, j = 0, 1
    rho = v['cov'][:, i, j] / (v['sig_std'][:, i] * v['sig_std'][:, j])
    emp, imp, lo, hi, ns = [], [], [], [], []
    for k in range(10):
        m = np.flatnonzero(dec == k)
        e_k, i_k = float(np.corrcoef(z[m, i], z[m, j])[0, 1]), float(rho[m].mean())
        st = stored.get((f'D{k + 1}', 'chirp_mass/total_mass'))
        I.check(st is not None and st['n'] == len(m) and abs(st['empirical_z'] - e_k) < 1e-6
                and abs(st['implied_mean'] - i_k) < 1e-6, f'F22 D{k + 1}: n and correlations reproduce M14.5')
        ii = m[rng.integers(0, len(m), size=(CR.N_BOOT, len(m)))]
        xa, xb = z[ii, i], z[ii, j]
        xa, xb = xa - xa.mean(1, keepdims=True), xb - xb.mean(1, keepdims=True)
        boot = (xa * xb).sum(1) / np.sqrt((xa ** 2).sum(1) * (xb ** 2).sum(1))
        l_k, h_k = np.quantile(boot, [0.025, 0.975])
        for lst, val in ((emp, e_k), (imp, i_k), (lo, l_k), (hi, h_k), (ns, len(m))):
            lst.append(val)
    emp, imp, lo, hi = (np.array(a) for a in (emp, imp, lo, hi))
    nm, x = NAMES['F22'], np.arange(1, 11)
    with big_rc():
        fig, ax = plt.subplots(figsize=fsize())
        li, = ax.plot(x, imp, '-', color=COL2['current'], lw=2.8, zorder=2)
        pe = ax.errorbar(x, emp, yerr=[emp - lo, hi - emp], fmt='o', color=COL2['empirical'], ms=10, lw=2.2,
                         capsize=5, zorder=3)
        ax.set(xticks=x, xlabel=nm['x'], ylabel=nm['y'].format(a=var2('chirp_mass', False), b=var2('total_mass', False)))
        ax.set_title(nm['title'], loc='left')
        ax.yaxis.set_major_locator(MaxNLocator(5))
        leg2(I, 'F22', ax, [pe, li], [nm['empirical'], nm['implied']])
        files = save2(fig, out, 'F22_error_correlation_mc_mtot_by_duration')
    I.info['F22'] = dict(split='val', pair='chirp_mass/total_mass', n=ns, empirical=emp, ci95=[lo, hi],
                         implied_mean=imp, sigma_from=CR.TAG + ' (predicted full covariance Sigma, val npz)',
                         bootstrap=dict(B=CR.N_BOOT, seed=CR.SEED_BOOT, unit='val rows within decile'),
                         source='cpan_results_figures F09a computation (same values, first pair)')
    return files


# ---- F23 -------------------------------------------------------------------------------------------------------
def f23(I, out):
    from pycbc.psd import welch
    from pycbc.psd.estimate import median_bias
    r = example_row(I, 'F23')
    ifo, nm, opt = 'H1', NAMES['F23'], CFG['figure_options']['F23']
    data = r['long'][ifo].time_slice(r['psd_start'], r['psd_end'])   # as estimate_raw_offsource_psd
    seg_s = float(g1.PSD_SEGMENT_DURATION_S)
    L = int(round(seg_s / float(data.delta_t)))
    stride = int(L / 2)                                              # pycbc TimeSeries.psd: seg_stride = seg_len / 2
    nseg = (len(data) - L) // stride + 1
    I.check(len(data) == (nseg - 1) * stride + L, 'F23: the 128 s are a whole number of 50 % overlapping segments')
    I.check(nseg == int(opt['n_segments']), f'F23: {opt["n_segments"]} Welch segments')
    pers = np.array([np.asarray(welch(data[k * stride:k * stride + L], seg_len=L, seg_stride=stride,
                                      avg_method='mean').numpy(), float) for k in range(nseg)])
    ref = data.psd(seg_s)                                            # the generator's call (median, default Hann)
    f = np.asarray(ref.sample_frequencies.numpy(), float)
    med = np.median(pers, axis=0) / median_bias(nseg)
    mean = pers.mean(0)
    I.check(np.allclose(med, ref.numpy(), rtol=1e-6), 'F23: median of the 31 periodograms / median_bias = PSD of the '
                                                     'generator (pycbc welch, median)')
    I.check(np.allclose(mean, welch(data, seg_len=L, seg_stride=stride, avg_method='mean').numpy(), rtol=1e-6),
            'F23: mean of the 31 periodograms = pycbc welch (mean)')
    lo_f, hi_f = opt['f_range']
    mf = (f >= lo_f) & (f <= hi_f)
    t = np.arange(len(data)) * float(data.delta_t)
    picks = list(opt['segments_shown'])
    fp, ap = asd_of(r['psds'][ifo], lo_f, hi_f)
    with big_rc():
        fig, axes = plt.subplots(2, 2, figsize=fsize('grid_size'))
        a0, a1, a2, a3 = axes.flat
        a0.plot(t, np.asarray(data.numpy(), float) / 1e-21, color=COL2['real_line'], lw=0.4, rasterized=True)
        y0, y1 = a0.get_ylim()
        a0.set_ylim(y0, y1 + 0.35 * (y1 - y0))
        for k in range(nseg):
            row = 0.80 + 0.07 * (k % 2)
            c = COL2['segments'][picks.index(k)] if k in picks else COL2['segment_bar']
            a0.plot([k * stride * float(data.delta_t), (k * stride + L) * float(data.delta_t)], [row, row],
                    color=c, lw=4 if k in picks else 2, transform=a0.get_xaxis_transform(), solid_capstyle='butt')
        a0.set(xlim=(0, t[-1]), xlabel=nm['time'], ylabel=nm['strain'])
        a0.set_title(nm['p1'].format(n=nseg, seg=seg_s), loc='left')
        for c, k in zip(COL2['segments'], picks):
            a1.loglog(f[mf], np.sqrt(pers[k][mf]), color=c, lw=0.8, alpha=0.85)
        a1.set_title(nm['p2'], loc='left')
        lm, = a2.loglog(f[mf], np.sqrt(mean[mf]), color=COL2['mean'], lw=1.2)
        ld, = a2.loglog(f[mf], np.sqrt(med[mf]), color=COL2['real_line'], lw=1.2)
        a2.set_title(nm['p3'].format(n=nseg), loc='left')
        a3.loglog(fp, ap, color=COL2['real_line'], lw=1.2)
        a3.set_title(nm['p4'], loc='left')
        for a in (a1, a2, a3):
            a.set(xlim=(lo_f, hi_f), xlabel=nm['freq'], ylabel=nm['asd'])
            a.grid(True, which='major', axis='both')
        for a in (a0, a1, a2, a3):
            a.title.set_fontsize(ST2['annot_size'])
        leg2(I, 'F23', a2, [ld, lm], [nm['median'], nm['mean']], prefer=('upper right',))
        fig.tight_layout(w_pad=float(opt['w_pad']), h_pad=float(opt['h_pad']))
        fig.draw_without_rendering()
        rr = fig.canvas.get_renderer()
        for left, right in ((a0, a1), (a2, a3)):
            bl, br = left.title.get_window_extent(rr), right.title.get_window_extent(rr)
            if bl.x1 > br.x0:
                plt.close(fig)
                raise FailedCheck(f'F23: panel titles overlap ({left.get_title()!r} / {right.get_title()!r})')
        files = save2(fig, out, 'F23_psd_construction_H1')
    I.info['F23'] = dict(row_index=r['index'], block_id=r['block_id'], detector=ifo, n_segments=nseg,
                         segment_samples=L, stride_samples=stride, window='hann (pycbc welch default)',
                         segments_shown=picks, median_bias=float(median_bias(nseg)), ln2=math.log(2),
                         median_panel='median / median_bias(n) (pycbc welch, avg_method median: what the pipeline uses)',
                         final_asd='sqrt of the whitening PSD of the row (processing grid, cap.psds)')
    return files


FIGURES = [('F01', 'F01_prior', f01), ('F02', 'F02_projection', f02), ('F03', 'F03_processing', f03),
           ('F04', 'F04_noise_variance', f04),
           ('F05', 'F05_detector_map', f05), ('F06', 'F06_waveform_H1', f06),
           ('F07', 'F07_asd_real_vs_sim_H1', f07),
           ('F08a', 'F08a_processing_whitening', f08('a')), ('F08b', 'F08b_processing_bandpass', f08('b')),
           ('F08c', 'F08c_processing_window', f08('c')), ('F08d', 'F08d_processing_input', f08('d')),
           ('F09a', 'F09a_first_model_events_chirp_mass', f09('chirp_mass', 'F09a_first_model_events_chirp_mass')),
           ('F09b', 'F09b_first_model_events_chi_eff', f09('chi_eff', 'F09b_first_model_events_chi_eff')),
           ('F10', 'F10_design_vs_empirical_asd', f10),
           ('F11', 'F11_asd_train_block_H1', f11), ('F12', 'F12_median_spectrum_X_V1', f12)]
FIGURES += [(n.split('_')[0], n, f13(lab, grp, n)) for n, lab, grp in (
    ('F13a_band_vs_legacy_chirp_mass_f220', 'chirp_mass', 'f220'),
    ('F13b_band_vs_legacy_chirp_mass_mtot', 'chirp_mass', 'M_total'),
    ('F13c_band_vs_legacy_total_mass_f220', 'total_mass', 'f220'),
    ('F13d_band_vs_legacy_total_mass_mtot', 'total_mass', 'M_total'),
    ('F13e_band_vs_legacy_chi_eff_f220', 'chi_eff', 'f220'),
    ('F13f_band_vs_legacy_chi_eff_mtot', 'chi_eff', 'M_total'))]
FIGURES += [('F14a', 'F14a_start_step_30Hz', f14('A', 'F14a_start_step_30Hz')),
            ('F14b', 'F14b_start_taper', f14('S15', 'F14b_start_taper')),
            ('F15', 'F15_slope_train40k_dropout', f15), ('F16', 'F16_renoise_mse_chirp_mass', f16)]
FIGURES += [(n.split('_')[0], n, f17(s, n)) for s, n in (('a', 'F17a_aug_signal'), ('b', 'F17b_aug_bank_noise'),
                                                         ('c', 'F17c_aug_noise_flipped'), ('d', 'F17d_aug_input'))]
FIGURES += [('F18', 'F18_noise_variance_L1', f18), ('F19', 'F19_attention_gain_tau_deciles_chi_eff', f19),
            ('F20a', 'F20a_coverage_vs_snr_chirp_mass', f20('a', 'F20a_coverage_vs_snr_chirp_mass')),
            ('F20b', 'F20b_width_vs_snr_chirp_mass', f20('b', 'F20b_width_vs_snr_chirp_mass')),
            ('F21', 'F21_rmse_rms_sigma_vs_snr_chirp_mass', f21),
            ('F22', 'F22_error_correlation_mc_mtot_by_duration', f22),
            ('F23', 'F23_psd_construction_H1', f23), ('F24', 'F24_asd_real_vs_sim_3det', f24),
            ('F25a', 'F25a_real_events_chirp_mass', f25('chirp_mass', 'F25a_real_events_chirp_mass')),
            ('F25b', 'F25b_real_events_chi_eff', f25('chi_eff', 'F25b_real_events_chi_eff'))]


def status_of(e):
    """Manifest status of an exception raised by a figure (also those of the reused cpan / M13 loaders)."""
    if isinstance(e, NotAvailable):
        return 'NOT_AVAILABLE'
    if isinstance(e, MissingInput):
        return 'MISSING'
    cr, mp = (sys.modules.get(m) for m in ('scripts.m13.presentation.cpan_results_figures',
                                            'scripts.m13.make_presentation_figures'))
    if (cr is not None and isinstance(e, cr.Missing)) or (mp is not None and isinstance(e, mp.Skip)):
        return 'MISSING'
    if cr is not None and isinstance(e, cr.FailedCheck):
        return 'FAILED_CHECK'
    return 'ERROR'


def run(data_root, out_base=None):
    data_root = Path(data_root)
    stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')
    base = Path(out_base) if out_base is not None else data_root.joinpath(*OUT_SUBDIR)
    out = base / f'run_{stamp}'
    require(not out.exists(), f'{out} exists; refusing to overwrite')
    I = Inputs(data_root)  # before mkdir: a failed setup leaves no empty run directory
    out.mkdir(parents=True)
    set_style()
    here = Path(__file__).resolve()
    entries, stop = [], None
    try:
        for fid, name, fn in FIGURES:
            if stop is not None:
                entries.append(dict(id=fid, name=name, status='NOT_RUN', reason=stop, files=[], inputs=[]))
                continue
            I.begin()
            try:
                files, status, reason = fn(I, out), 'OK', None
            except GateFailed as e:
                files, status, reason = [], 'FAILED_GATE', str(e)
                stop = f'run stopped after {fid}: {e}'
            except FailedCheck as e:
                files, status, reason = [], 'FAILED_CHECK', str(e)
            except Exception as e:  # noqa: BLE001 - recorded in the manifest, reported in the exit status
                status = status_of(e)
                files, reason = [], f'{type(e).__name__}: {e}'
                if status == 'ERROR':
                    traceback.print_exc()
            I.end()
            plt.close('all')
            inputs = [I.entry(p) for p in dict.fromkeys(str(p) for p in I.used)]
            entries.append(dict(id=fid, name=name, status=status, files=files, inputs=inputs,
                                **({'reason': reason} if reason else {})))
            print(f'{fid}: {status}' + (f'  ({reason})' if reason else ''), flush=True)
    finally:
        configs = [CFG_PATH, m11.DEFAULT_CONFIG, TRAIN_M11_CFG, G1_GEN_CFG, ROOT / 'configs/presentation/labels.json',
                   ROOT / 'configs/presentation/cpan_2026.json']
        manifest = dict(
            created_utc=stamp, run_dir=str(out), data_root=str(data_root),
            script=dict(path=str(here), sha256=sha256_file(here)),
            configs=[dict(path=str(p), sha256=sha256_file(p)) for p in configs],
            g3_dataset_dir=str(I.dsdir), g3t_dir=str(I.g3t), bank_dir=str(I.bank_dir),
            split='pinned G1 split (scripts/m12/g1_npe_contract.load_contract; split and label-stats sha256 checked)',
            checks=I.checks, info=I.info, provenance=I.provenance, figures=entries)
        (out / 'manifest.json').write_text(json.dumps(manifest, indent=2, ensure_ascii=False, default=jsonable))
        print(f'Output: {out}', flush=True)
    for e in entries:
        if e['status'] == 'NOT_AVAILABLE':
            print(f"{e['id']}: NOT_AVAILABLE ({e.get('reason', '')})")
    problems = [f"{e['id']}: {e['status']} ({e.get('reason', '')})" for e in entries
                if e['status'] not in ('OK', 'NOT_AVAILABLE')]
    if problems:
        print('Problems (exit code 1):')
        for p in problems:
            print('  ' + p)
        sys.exit(1)
    return out
