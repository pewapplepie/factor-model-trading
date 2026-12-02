# muni_width_charge_research_v7.py: width charge v7. The v6 notebook rebuilt from its write-up on the v1.0.3 base, with the fixes of the review of that
# write-up: one scoring population for every policy, the exit of record chosen by rule and net of the market on every request, a band term with no
# monthly scale ratio in it, a capture ratio shown only where its denominator has a sign, and policy quotes cached on disk. Self-contained; writes only
# to artifacts_width_charge_v7. Percent format; regenerate the .ipynb with the converter in docs/width_charge_notes.md.

# %% [markdown]
# # The width charge v7: exact prices, an exit chosen by rule, and the test of the band against the traders' manual charge
#
# **The question.** Production bids every bond through one objective, `argmax over x of (x + c) p(x)`: the concession `x` (bp of yield above the model
# mid) times the fill probability `p(x)` of the bond's key, with a charge `c = -(manual + liquidity + risk)`. The manual charge is set by the traders,
# about 10 bp on average. The band is a per-bond number from the factor model: the half-width of the 80% band of the bond's residual move. Two
# questions are asked of it. **Beside the manual charge:** does adding a band term to production's charge keep the desk's wins, win some of the
# requests it lost, and leave less on the table against the cover? **In place of the manual charge:** if the manual charge is removed and the band
# term put in, at the same number of wins, how much of what the manual charge was worth comes back?
#
# **Where this notebook comes from.** v1.0.3 (`muni_width_charge_research`) answered the first question on tangent prices and a five-day exit. The v6
# notebook, built on the desk and written up in "Width charge v6: reproduction write-up", added exact prices through the pricing service, a markout
# net of the factor move, a band with a frozen scale, and the replacement test. This file rebuilds v6 from that write-up on the v1.0.3 code and
# changes what the review of the write-up found wrong:
#
# | Finding in the write-up | What v7 does | Where |
# |---|---|---|
# | The validity gate failed (1.35 to 1.44% of wins valued on the tangent, limit 0.5%) and the warning blamed the service | One scoring population (a logged price, a DV01 and an anchor) for every policy; the gate reports the cause of each tangent value | 10, 12 |
# | The trailing centre was on a band rescaled every month, so the charged / credited split followed the month boundary | The term of record uses the raw half-width; both forms are tabulated by month | 11 |
# | The markout was net of the market on only 28% of requests, and fills without an other-side print were dropped | The curve move on every request, the factor move where loadings exist; ladders with a value on every request | 9 |
# | The exit was fixed by hand at five days and the sign of D(PM, F) flipped across exits | The exit of record chosen by the lowest error against the realised round trip; D(PM, F) shown under every exit | 9, 13 |
# | The capture ratio was read with a denominator of either sign | Shown only where the bootstrap interval of D(PM, F) is above zero | 13 |
# | "Wide bands are the best fills" was read from a table the manual charge is not flat across | The band quintile crossed with the manual-charge class | 14 |
# | The replacement grid recomputed on every run | Each policy's quote is a cached stage; valuations are recomputed from the price store | 12 |
#
# **v7.1** adds Section 15, the inventory term of the market-making literature: the charge is the risk a request adds to the book the desk holds,
# from the factor model's covariance and the WFTrade positions. **v7.2** revises it after its first run on the desk (a relative term that credits as
# well as charges, levelling at equal DV01, a direct test of the covariance) and makes the pricing client accept the service's text answers ('NaN').
# Sections 1 to 14 are unchanged, so their cached stages and policy quotes are reused.
#
# It first rebuilds the write-up's own numbers with the write-up's definitions and prints them side by side (Section 13 [1]), so a reader can see it
# is the same machine before reading what changed.
#
# **What a reader gets, in order.**
#
# | Section | Content |
# |---|---|
# | 1 | Setup: config, cache (with a read-only look in the earlier notebooks' cache), helpers |
# | 2 to 4 | Data; the factor model; the residual's conditional distribution (unchanged from v1.0.3) |
# | 5 | The desk's requests through production's optimizer; the win rule; the pricing client with its store |
# | 6, 7 | The Section 6 exits and the realised round trips; the replay against the desk (unchanged) |
# | 8 | The band at the request |
# | 9 | Exits on a grid of horizons, the exit of record by rule, the market move |
# | 10 | Exact prices: the anchor, the thresholds, the level of a quote |
# | 11 | The band term: frozen scale, trailing centre, two forms |
# | 12 | The scoring population and machinery; Stage B, the band term with the manual charge kept |
# | 13 | The replacement test: the reproduction check, the grid with the fixes, the dependence on the exit |
# | 14 | The band against the manual charge |
# | 15 | The inventory term: the WFTrade book, the marginal risk of a request from the factor model, the term in the optimizer (v7.1) |
# | 16 | Summary, registry, runtimes |
#
# **Conventions.** Yields in percent, moves and concessions in bp. A request is a bid; the markout of a win is `100 (y_trade - y_exit)`, positive when
# the bond richened after the desk bought it. "Production" is the logged quote reproduced by the optimizer replay (checked). Every comparison is
# paired on identical requests. Cover and price differences are in cents per 100 par; on a cover change, minus is better (less left on the table).
# Nothing is written outside `artifacts_width_charge_v7`; the earlier notebooks' stage cache and price cache are read, never changed.

# %%
from __future__ import annotations

import hashlib
import inspect
import json
import os
import pickle
import re
import sys
import time
import warnings
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

warnings.filterwarnings('ignore')
pd.set_option('display.max_columns', None); pd.set_option('display.width', 250); pd.options.display.float_format = '{:.4f}'.format
try:
    from IPython.display import display  # noqa: F401
    get_ipython()  # type: ignore[name-defined]  # noqa: F821
    _INTERACTIVE = True
except Exception:  # noqa: BLE001
    _INTERACTIVE = False

    def display(obj):  # noqa: D103
        with pd.option_context('display.width', 250, 'display.max_columns', 60, 'display.max_rows', 120):
            print(obj.to_string() if hasattr(obj, 'to_string') else obj)
import matplotlib
if not _INTERACTIVE:
    matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402

plt.rcParams.update({'figure.figsize': (10, 4.5), 'axes.grid': True, 'grid.alpha': 0.3, 'axes.spines.top': False, 'axes.spines.right': False})
C_BLUE, C_RED, C_GREEN, C_ORANGE, C_PURPLE, C_GREY, C_BROWN = '#4C72B0', '#C44E52', '#55A868', '#DD8452', '#8172B3', '#8C8C8C', '#937860'


@dataclass(frozen=True)
class RunConfig:
    spec_version: str = 'width_charge_v1_0'
    version: str = '7.3.0'                    # the notebook version (not a cache key: the data and code fingerprints decide what rebuilds)
    # ---- window
    start_date: str = '2026-01-01'
    end_date: str = '2026-10-30'
    train_start: str = '2026-01-02'
    first_oos_date: str = '2026-04-01'
    # ---- the factor model (the lab's record spec ipca_v3_k3_xmmd, unchanged)
    selected_k: int = 3
    target_mode: str = 'excess_mmd'
    max_iter: int = 50; tol: float = 1e-5; ridge: float = 1e-10
    min_obs_per_bond: int = 5; max_lag_days: int = 7; target_clip_bp: float = 250.0; yield_mad_k: float = 6.0
    min_bonds_per_date: int = 1000; zero_duration_cut: float = 0.25; duration_instrument: str = 'ratio'
    date_weighting: str = 'inverse_var'; date_weight_cap: float = 4.0
    dispersion_bp: float = 10.0; dispersion_share_cut: float = 0.10; common_move_bp: float = 10.0; exclude_dispersion_from_fit: bool = True; partial_day_ratio: float = 0.6
    refit_days: int = 30                      # monthly refit, the lab's record cadence
    trade_size_halflife_days: float = 30.0; industry_dummies: int = 5
    activity_window: int = 20; level_signal_window: int = 20; n_clusters: int = 8
    # ---- the residual's conditional distribution (lab Section 10)
    grid_taus: tuple[float, ...] = (0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95)
    grid_shrink_k: float = 500.0
    qr_max_train: int = 150_000
    qr_min_train: int = 20_000
    # ---- the replay (lab Section 14)
    pfill_schedule: tuple[tuple[str, str | None], ...] = (('20260326', '2026-06-02'), ('20260602', '2026-08-04'), ('20260804', '2026-09-10'), ('20260910', '2026-10-08'), ('20261008', '2026-10-29'), ('20261028', None))
    settle_lag: int = 2
    h_record: int = 5                          # the horizon of the Section 6 exits (business days), kept so the earlier notebooks' cached exits are reused; Section 9 reads a grid of horizons
    # ---- the band (Section 8)
    wc_targets: tuple[str, ...] = ('residual',)                   # the next-day residual: the band the desk cannot hedge
    wc_models: tuple[str, ...] = ('ls',)                           # location-scale on beta space + state
    wc_band: float = 0.80                                          # the band whose half-width is the measure
    wc_center_days: int = 20                                       # the centre: the median band over the previous request days, strictly before the request date
    min_fit_rows: int = 200
    # ---- the replay's checks (Section 7)
    px_check_sample: int = 2000               # (request, move) pairs priced through the service to measure the DV01 linearisation at the crossing distance
    # ---- the exit of record (Section 9)
    exit_horizons: tuple[int, ...] = (3, 5, 10, 20)               # business days; the exit of record is chosen among these by the rule of Section 9
    exit_record: tuple = ()                                        # empty = the rule decides; (ladder name, 'last' | 'first', horizon) overrides it and is printed
    # ---- exact prices (Section 10)
    rt_check_sample: int = 2000               # thresholds priced back through the service for the round-trip check
    gate_max: float = 0.005                   # the validity gate: the largest share of a policy's wins valued on the tangent, or decided on a clamped or tangent threshold
    # ---- the band term (Section 11)
    band_term: str = 'raw'                    # the form of record: 'raw' (the next-day half-width, no monthly scale ratio) or 'calibrated' (W, the earlier notebooks' form)
    wref_month: str = '2026-06'               # the month whose median band freezes the scale; the months after it are scored
    # ---- Stage B: the band term with the manual charge kept (Section 12)
    eval_pairs: tuple[tuple[float, float], ...] = ((0.0, 0.0), (2.0, 2.0), (2.0, 4.0), (2.0, 6.0))   # (k charge, k credit)
    retention_floor: float = 0.95             # the contract: keep at least this share of production's wins,
    saving_target_cents: float = 1.0          # ... take at least this many cents per 100 par off the cover on the kept wins, and win at least as many requests
    # ---- the replacement test (Section 13)
    rpl_k_charge: tuple[float, ...] = (0.0, 1.0, 2.0, 4.0, 6.0)
    rpl_k_credit: tuple[float, ...] = (-4.0, -2.0, 0.0, 1.0, 2.0, 4.0, 6.0)
    rpl_level_iters: int = 48; rpl_level_range: float = 1.0       # bisection steps on the flat yield shift, searched in [-range, +range] (yield, percent)
    rpl_mismatch_pp: float = 0.1              # a pair is eligible for the headline when every month is levelled to within this many pp of requests
    bootstrap_reps: int = 500                 # request-day block bootstrap
    v6_check: bool = True                     # rebuild F and the earlier write-up's headline pair with that write-up's definitions and print them beside its numbers
    # ---- the inventory term (Section 15)
    inv_k: tuple[float, ...] = (0.25, 0.5, 1.0, 2.0, 4.0)             # relative kind: bp per 100% of marginal risk above the day's reference request; absolute kind: bp at the reference month's median
    inv_kind: str = 'relative'                # 'relative' (v7.2: against the day's reference request, so the term credits as well as charges and does not drift with the book) or 'absolute' (v7.1)
    cover_tolerance_cents: float = 1.0        # the desk's tolerance (2026-12-02): at most this many cents per 100 par more on the cover of the kept wins
    inv_hedged: bool = True                   # the form of record: the curve is hedged, the risk is the factors and the residual; False adds the curve as a factor
    dv01_trim_q: float = 0.99
    seed: int = 20260921


CFG = RunConfig(**{k: (tuple(tuple(x) if isinstance(x, list) else x for x in v) if isinstance(v, list) else v) for k, v in json.loads(os.environ.get('MUNI_WC_CFG', '{}')).items()})   # MUNI_WC_CFG: JSON overrides for a smoke run
ROOT = Path(os.environ.get('MUNI_LAB_ROOT', '.')).resolve()
PIPELINE_ROOT = ROOT / 'data_pipeline'
ARTIFACTS = ROOT / 'artifacts_width_charge_v7'; FIGURES = ARTIFACTS / 'figures'; CACHE_DIR = ARTIFACTS / 'cache'   # this notebook's own directory: nothing is written anywhere else
CACHE_RO = [ROOT / 'artifacts_width_charge' / 'cache']   # the earlier notebooks' stage cache, read only: a stage whose key (data, config, source) matches is loaded from there instead of being rebuilt
for _p in (FIGURES, CACHE_DIR):
    _p.mkdir(parents=True, exist_ok=True)
if str(PIPELINE_ROOT) not in sys.path:
    sys.path.insert(0, str(PIPELINE_ROOT))
import importlib  # noqa: E402
import muni_data_pipeline as mdp  # noqa: E402
mdp = importlib.reload(mdp)
PIPE = mdp.Config(root=PIPELINE_ROOT, start_date=CFG.start_date, end_date=CFG.end_date)
RNG = np.random.default_rng(CFG.seed)
REGISTRY: dict = {'spec_version': CFG.spec_version, 'config': asdict(CFG), 'run_at': pd.Timestamp.now('UTC').isoformat()}
STAGE_KEYS: dict[str, str] = {}; CACHE_LOG: list[dict] = []; CELL_LOG: list[dict] = []
_RUN_T0 = time.perf_counter(); _CELL_STATE = {'t0': _RUN_T0, 'label': '1. Setup [1]'}


def CELL_T(label: str) -> None:
    now = time.perf_counter(); CELL_LOG.append({'cell': _CELL_STATE['label'], 'seconds': now - _CELL_STATE['t0']}); _CELL_STATE.update(t0=now, label=label)
    print(f'\n=== {label} | elapsed {(now - _RUN_T0) / 60:.1f} min ===')


def to_ns(series: pd.Series) -> pd.Series:
    """Coerce any datetime-like column to tz-naive datetime64[ns] so merge keys always match."""
    out = pd.to_datetime(series, errors='coerce')
    try:
        if getattr(out.dt, 'tz', None) is not None:
            out = out.dt.tz_convert(None)
    except (AttributeError, TypeError):
        pass
    return out.astype('datetime64[ns]')


def savefig(name: str) -> None:
    plt.tight_layout(); plt.savefig(FIGURES / f'{name}.png', dpi=120)
    if _INTERACTIVE:
        plt.show()
    plt.close('all')


def record(section: str, **values) -> None:
    REGISTRY.setdefault(section, {}).update({k: (v.item() if hasattr(v, 'item') else v) for k, v in values.items()})
    json.dumps(REGISTRY[section], default=str)


def flat_records(frame: pd.DataFrame, digits: int = 4) -> list[dict]:
    f = frame.copy()
    if isinstance(f.columns, pd.MultiIndex):
        f.columns = [' | '.join(str(x) for x in c if str(x) != '') for c in f.columns]
    return f.round(digits).reset_index().to_dict(orient='records')


def nw_t(x, lags: int | None = None) -> float:
    """Newey-West (Bartlett kernel) t statistic of the mean; lags default floor(4 (n / 100)^(2/9))."""
    x = np.asarray(x, float); x = x[np.isfinite(x)]; n = len(x)
    if n < 4:
        return np.nan
    L = int(np.floor(4.0 * (n / 100.0) ** (2.0 / 9.0))) if lags is None else int(lags)
    u = x - x.mean(); v = float(u @ u) / n
    for l in range(1, min(L, n - 1) + 1):
        v += 2.0 * (1.0 - l / (L + 1.0)) * float(u[l:] @ u[:-l]) / n
    return float(x.mean() / np.sqrt(v / n)) if v > 0 else np.nan


def cluster_t(d: np.ndarray, codes: np.ndarray, n_levels: int) -> float:
    """t of the pooled mean of d with week-clustered Newey-West standard errors (Bartlett kernel over the weekly sums of the deviations, in week order)."""
    ok = np.isfinite(d); n = int(ok.sum())
    if n < 4:
        return np.nan
    mu = float(d[ok].mean()); u = np.bincount(codes[ok], weights=d[ok] - mu, minlength=n_levels); has = np.bincount(codes[ok], minlength=n_levels) > 0; u = u[has]; W = len(u)
    if W < 2:
        return np.nan
    L = int(np.floor(4.0 * (W / 100.0) ** (2.0 / 9.0))); v = float(u @ u)
    for l in range(1, min(L, W - 1) + 1):
        v += 2.0 * (1.0 - l / (L + 1.0)) * float(u[l:] @ u[:-l])
    return float(mu * n / np.sqrt(v)) if v > 0 else np.nan


def _jsonable(x):
    if isinstance(x, dict):
        return {str(k): _jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_jsonable(v) for v in x]
    if isinstance(x, np.ndarray):
        return {'shape': list(x.shape), 'sum': float(np.nansum(x.astype(float))) if x.dtype.kind in 'fiub' else str(x[:5])}
    if hasattr(x, 'item'):
        return x.item()
    return x


def _code_fp(code) -> str:
    """Stable fingerprint of a code object: bytecode, names and constants, nested code objects recursively; no memory addresses."""
    consts = [(_code_fp(c) if hasattr(c, 'co_code') else repr(c)) for c in code.co_consts]
    return hashlib.sha1((code.co_code.hex() + repr(code.co_names) + repr(code.co_varnames) + repr(consts)).encode()).hexdigest()


def _stage_source(obj) -> str:
    try:
        return inspect.getsource(obj)
    except (OSError, TypeError):
        return _code_fp(obj.__code__) if hasattr(obj, '__code__') else repr(obj)


def _fingerprint(payload) -> str:
    return hashlib.sha1(json.dumps(_jsonable(payload), sort_keys=True, default=str).encode()).hexdigest()[:16]


def frame_fingerprint(frame: pd.DataFrame, cols: list[str] | None = None) -> str:
    f = frame if cols is None else frame[[c for c in cols if c in frame.columns]]
    h = pd.util.hash_pandas_object(f, index=True).to_numpy(np.uint64)
    return _fingerprint({'shape': f.shape, 'columns': list(f.columns), 'xor': int(np.bitwise_xor.reduce(h)) if len(h) else 0, 'sum': int(h.sum())})


def _stage_files(name: str) -> list[Path]:
    pat = re.compile(rf'^{re.escape(name)}_[0-9a-f]{{16}}\.(pkl|parquet)$')
    return [p for p in CACHE_DIR.glob(f'{name}_*') if pat.match(p.name)]


def cached(name: str, fn, deps=(), code=(), cfg: tuple[str, ...] = (), force: bool = False, quiet: bool = False):
    """Run or load a stage. The key binds the spec, only the config fields the stage reads, its data dependencies and its source (bytecode when the
    source is not on disk), so a change to a field another stage reads does not rebuild this one. DataFrames go to parquet, else pickle."""
    sub = {k: getattr(CFG, k) for k in cfg}
    key = _fingerprint({'spec': CFG.spec_version, 'cfg': sub, 'deps': deps, 'code': [_stage_source(fn)] + [_stage_source(x) for x in code]})
    STAGE_KEYS[name] = key
    path_pq, path_pk = CACHE_DIR / f'{name}_{key}.parquet', CACHE_DIR / f'{name}_{key}.pkl'
    path = path_pq if path_pq.exists() else path_pk; t0 = time.perf_counter(); status = 'computed'; out = None
    ro = next((d_ / n_ for d_ in CACHE_RO for n_ in (path_pq.name, path_pk.name) if (d_ / n_).exists()), None) if not (path.exists() or force) else None
    if ro is not None:                       # the same key in an earlier notebook's cache: read it, never write or delete there
        try:
            out = pd.read_parquet(ro) if ro.suffix == '.parquet' else pd.read_pickle(ro); status = 'reused'; path = ro
        except Exception as exc:  # noqa: BLE001
            print(f'{name}: read-only cache file {ro.name} unreadable ({type(exc).__name__}); rebuilding here'); out = None
    if status != 'reused' and path.exists() and not force:
        try:
            out = pd.read_parquet(path) if path.suffix == '.parquet' else pd.read_pickle(path); status = 'reused'
        except (EOFError, pickle.UnpicklingError, OSError, ValueError, AttributeError, ModuleNotFoundError) as exc:
            print(f'{name}: cache file {path.name} unreadable ({type(exc).__name__}); rebuilding'); path.unlink(missing_ok=True)
    if status != 'reused':
        out = fn()
        if isinstance(out, pd.DataFrame):
            tmp = path_pq.with_name(f'{path_pq.name}.tmp{os.getpid()}')
            try:
                out.to_parquet(tmp); os.replace(tmp, path_pq); path = path_pq
            except Exception as exc:  # noqa: BLE001
                tmp.unlink(missing_ok=True); print(f'  parquet failed ({type(exc).__name__}); stored as pickle'); tmp = path_pk.with_name(f'{path_pk.name}.tmp{os.getpid()}'); pd.to_pickle(out, tmp); os.replace(tmp, path_pk); path = path_pk
        else:
            tmp = path_pk.with_name(f'{path_pk.name}.tmp{os.getpid()}'); pd.to_pickle(out, tmp); os.replace(tmp, path_pk); path = path_pk
        for old in _stage_files(name):
            if old != path:
                old.unlink(missing_ok=True)
    dt = time.perf_counter() - t0
    CACHE_LOG.append({'stage': name, 'key': key, 'status': status, 'seconds': dt, 'file': path.name, 'cell': _CELL_STATE['label']})
    if quiet:
        return out
    print(f'{name}: {("cache" if path.parent == CACHE_DIR else "cache of an earlier notebook, read only") if status == "reused" else status} {dt:.1f}s [{key}] ({path.stat().st_size / 1e6:,.0f} MB)')
    return out


for _tmp in CACHE_DIR.glob('*.tmp*'):
    _tmp.unlink(missing_ok=True)

# Desk quantity bins (upper edges in par) and their labels
QTY_EDGES = [5_000, 10_000, 15_000, 25_000, 50_000, 100_000, 250_000]
QTY_LABELS = ['0-5K', '5K-10K', '10K-15K', '15K-25K', '25K-50K', '50K-100K', '100K-250K', '>250K']


def qty_group(q: pd.Series) -> pd.Series:
    v = pd.to_numeric(q, errors='coerce')
    return pd.cut(v, bins=[-np.inf] + QTY_EDGES + [np.inf], labels=QTY_LABELS, right=True).astype(str).replace('nan', 'NA')


def group_decayed_sums(frame: pd.DataFrame, keys: list[str], cols: list[str], halflife_days: float, date_col: str = 'trade_date') -> pd.DataFrame:
    """Per key group, running sums of cols decayed by 0.5^(gap_days / halflife) between the group's successive dates (value up to and including each date)."""
    f = frame.sort_values(keys + [date_col], kind='stable').reset_index(drop=True)
    lam = 0.5 ** (1.0 / halflife_days)
    gid = f.groupby(keys, observed=True, sort=False).ngroup().to_numpy(); ng = int(gid.max()) + 1 if len(f) else 0
    step = f.groupby(keys, observed=True, sort=False).cumcount().to_numpy()
    gap = f.groupby(keys, observed=True, sort=False)[date_col].diff().dt.days.fillna(0).to_numpy(float)
    order = np.argsort(step, kind='stable'); ks = step[order]; st = np.searchsorted(ks, np.arange(ks.max() + 2)) if len(f) else np.array([0, 0])
    acc = {c: np.zeros(ng) for c in cols}; out = {c: np.empty(len(f)) for c in cols}; vals = {c: f[c].to_numpy(float) for c in cols}
    for k in range(len(st) - 1):
        rows = order[st[k]:st[k + 1]]; g = gid[rows]; w = lam ** gap[rows]
        for c in cols:
            acc[c][g] = acc[c][g] * w + vals[c][rows]; out[c][rows] = acc[c][g]
    for c in cols:
        f[f'{c}_ewm'] = out[c]
    return f


PRE_REGISTERED = {
    'width_charge_v7_inventory_3': ('fixed 2026-12-02 after the v7.2 run (no k passed: D at the exact price -0.011 to -0.035 bp at production\'s DV01 for 1.3 to 8.5% less risk per DV01). (1) The market '
                                    'move is netted to the exit\'s own date, not to the end of the horizon; every number under the exit of record changes. (2) The desk stated its tolerance: kept >= 95%, '
                                    'wins >= production, at most 1 cent per 100 par more on the kept cover, risk per DV01 lower beyond its bootstrap interval; reported beside the earlier reading, not in '
                                    'place of it. (3) Two controls at the same k and levelling, a cell-loadings term and a duration tilt: the term has to remove a point of risk per DV01 more cheaply than '
                                    'both to show the bond-specific covariance is doing the work. (4) The covariance is tested within the day. (5) The gate applies to Section 15. k grid 0.25, 0.5, 1, 2, 4.'),
    'width_charge_v7_inventory_2': ('fixed 2026-12-02 AFTER the first run of Section 15, so what follows is a revision made knowing that run, not a prior. That run (absolute term, scale frozen on June) '
                                    'credited 0% of requests, the charge at k = 1 grew from 1 bp in June to 6.8 bp in October with the book, and the policies that met the reading did so by buying 14 to 44% '
                                    'less DV01 while their risk per unit of DV01 rose. Changes: (1) the term is relative, -k (m / m_ref - 1), m_ref the marginal risk of the average winnable request of the '
                                    'previous 20 request days against today\'s book, known at the open; (2) policies are levelled to production\'s DV01 bought as well as to its win count, and the flat '
                                    'formula F is levelled the same way as the policy compared with it; (3) the reading is on the DV01-levelled policies: less risk per unit of DV01 than the base, and D not '
                                    'below zero beyond its bootstrap interval at the exact price and under the exit of record; (4) the covariance with the book is validated directly, the realised product '
                                    'of the bond\'s and the book\'s next-day excess moves against (S q)_i, in place of the dispersion-by-quintile table, which tested the own variance and not the term.'),
    'width_charge_v7_inventory': ('fixed 2026-12-02 before the section ran. The term is -gamma m_i with m_i = (S q)_i + z_i S_ii / 2: S the covariance of daily yield moves from the factor '
                                  'model (factor covariance over every day strictly before the request date, the bond\'s trailing residual variance), q the DV01 of the WFTrade book after the last '
                                  'fill strictly before the request date, z the request\'s DV01. Form of record: curve hedged (factors and residual); the unhedged form adds the curve as one factor. '
                                  'gamma = k / median |m| on the reference month, k in {0.5, 1, 2, 4}. Three policies per k: added to production\'s charge as is; the same levelled monthly to '
                                  'production\'s win count; in place of the manual charge, levelled. Open loop: the book is the desk\'s actual one. Read on: the variance the fills add to that '
                                  'book against the base at the same win count, with D at the exact price and under the exit of record. The theory claims lower risk at about the same P&L, '
                                  'so a lower risk added with D not below zero beyond its bootstrap interval, at the exact price and under the exit of record, is the result that would justify the closed-loop replay; nothing else is.'),
    'width_charge_v7': ('fixed 2026-12-01 before this notebook ran, after the review of the v6 reproduction write-up. (1) The scoring population is the winnable requests with a logged '
                        'yield and bid price, a positive DV01, an anchor price from the service and an exact threshold, the same for every policy including production; every levelling targets production\'s win '
                        'count on that population. (2) The exit of record is chosen by rule: among the exits with a value on every request (other-side print, last or first inside the horizon, '
                        'else the closing mark, else price only; horizons 3, 5, 10, 20 business days) the one with the lowest mean absolute error against the realised WFTrade round trip of '
                        'production\'s fills over all closed lots. The markout is net of the market move on every request with an exit: the MMD curve at the bond\'s own point, plus beta\' sum f '
                        'where the bond has loadings. (3) The band term of record is on the raw next-day half-width (no monthly scale ratio), centre the trailing 20 request days strictly '
                        'before, scale the reference month\'s median; the calibrated form is kept for the reproduction check. (4) Stage B: the four pairs (0,0), (2,2), (2,4), (2,6) with the '
                        'manual charge kept, against production as it is; the contract is kept >= 95%, wins >= production, cover on kept wins down by >= 1 cent per 100 par. (5) The '
                        'replacement test: PM, F (manual charge removed) and V (F plus the band term), F and V levelled monthly to production\'s win count; the 35-pair grid; the headline pair '
                        'chosen on the reference month alone by sum D(V, F) under the valuation of record among pairs levelled to within 0.1 pp; the capture ratio reported only where the '
                        'request-day bootstrap 5th percentile of D(PM, F) is above zero; D(PM, F) shown under every exit. (6) The reproduction check rebuilds F and the pair charge 1 / '
                        'credit 2 with the write-up\'s own definitions and prints them beside its numbers; it is a diagnostic, not a gate. No setting is chosen on the scored months.'),
    'width_charge_v10': ('fixed 2026-11-01 before this notebook ran. The candidate: production\'s objective with the charge c - gamma W_i, W_i the half-width of the 80% band of '
                         'the bond\'s next-day residual move from the location-scale model of lab Section 10 at the last close before the request, brought to the holding horizon by a '
                         'walk-forward scale ratio on production\'s wins in the earlier months, gamma = k / median W on the first test month, k = 2; the manual charge kept. '
                         'Variations: k in {0.5, 1, 2, 3}; the lookup grid in place of the location-scale model; the total move in place of the residual at k = 2; the charge on every '
                         'request through a width model with gamma rescaled on the extended population. Comparator of record: production widened through its own optimizer to the '
                         'variant\'s win rate month by month; readings also raw and levelled. Valuations: the comparable-bond exit (coupon bin x call structure x rating group x tenor '
                         'bucket, mark-to-P, h = 5), the own other-side print exit, the common markout (new wins valued at the day\'s median), and the realised WFTrade round trip on '
                         'matched fills. No threshold: every cell is a change against the comparator with a week-clustered t. The reading is the sign on cover, on P&L under the '
                         'sceptical valuations and on DV01-trimmed dollars'),
    'width_charge_v103': ('fixed 2026-11-03 before the rerun, after the v1.0.2 run showed the two-sided charge tightening 0.3 bp against a 17.6 bp median gap and the '
                          'street\'s winning trades richening most on wide bands. Four families on the same machinery, manual charge kept, scored like every other setting and read '
                          'on the scoreboard (wins kept, new wins, cover saved on kept wins in price, price paid over the print on new wins, DV01): (1) the two sides of the '
                          'two-sided charge untied, credit k_t / median W on bands wider than the trailing median and charge k_w / median W on bands narrower, k_w in {1, 2}, '
                          'k_t in {2, 4, 8, 16}; (2) the reversed two-sided charge at k = 2 with the centre at the trailing 65th and 80th percentile of W instead of the '
                          'median; (3) a credit of h times the expected other-side markout of the street\'s winning trade on the requests we lost, by W quintile x key group '
                          'fitted on the earlier test months (quintile edges from those months, the quintile mean where a cell is thin, zero where the expectation is not '
                          'positive), h in {0.25, 0.5, 1}; (4) a charge of f times the expected margin over the cover, walk-forward least squares of the bp production left on '
                          'the table on its cover wins (clipped at the training 99th percentile) on key group, size and tenor buckets, manual class, trailing residual sd and '
                          'the next-day half-width, f in {0.25, 0.5, 0.75}, on every winnable request; and (3) x (4) combined. The grid is read on the first three test months '
                          'and confirmed on the last two; a setting whose cover or win-rate sign differs between the two windows is noise. The exits are unchanged, so the P&L '
                          'columns carry the same caveat as before.'),
    'width_charge_v102': ('fixed 2026-11-02 before the rerun on the data to 2026-10-30. (1) The settle date sent to the pricing service is the one production logged on the '
                          'RFQ log, kept where it lies between the trade date and T+2 on the bond calendar, T+2 otherwise (with the rows outside the window reported). '
                          '(2) The win rule is read in price space anchored on production\'s own logged bid price: the cover and the matched MSRB print are turned into '
                          'yields through our logged price, their logged price and the service DV01 at our logged quote, so the service is used only in production\'s '
                          'direction (yield to price); the tape yield is the fallback where a price or DV01 is missing. The vanilla pass (every logged win and loss '
                          'reproduced) must still hold. The linearisation is measured against the service on a fixed sample at the crossing distance. (3) The carry '
                          'finance charge from the RFQ log is checked against the loading production applied after the optimizer (final yield minus optimal yield), '
                          'which every requote carries; it is not added a second time. (4) Section 7: the price of our quote recomputed from its yield against the '
                          'logged bid price and the WFTrade fill; the matched print of a lost request checked as the winning bid. (5) Two two-sided variations, '
                          'charge gamma (W_i - centre) with the same gamma = k / median W and the centre the trailing median W over the previous 20 request days, '
                          'k in {1, 2}, residual, location-scale, manual charge kept: one tightens on bands narrower than the centre (the v1.0.2 draft), the other '
                          'on bands wider than it (the reverse, after the draft run showed the street\'s winning trades richen most on wide bands). Either can cross '
                          'the print of a request production lost. (6) Section 10: pair A at about the same win rate split by outcome term (won with a cover, won '
                          'without, lost with a richer print, not winnable), each with its own numbers and its contribution to the pooled delta; the lost requests '
                          'by how far production was behind the print, with the street winner\'s markout, so the size of a crossing rule can be read from the data '
                          'before one is built. The one-sided candidate, the comparators and the pooled scorecard are unchanged.'),
}
print('ROOT', ROOT, '| pipeline manifest:', (PIPELINE_ROOT / 'data_pipeline_manifest.json').exists())
print(f'spec {CFG.spec_version} v{CFG.version} | window {CFG.start_date} -> {CFG.end_date} | first OOS {CFG.first_oos_date} | K {CFG.selected_k} | dependent variable {CFG.target_mode} | band term of record: {CFG.band_term} | artifacts {ARTIFACTS.name}')
print('pre-registered:', list(PRE_REGISTERED))

# %% [markdown]
# ## 2. Data
#
# Five sources, all from the desk's data pipeline (`muni_data_pipeline`): the **evaluation panel** (one row per bond-day with the closing mark, its
# change, the lagged characteristics); the **MMD benchmark curve** (the rates hedge); the **MSRB print tape** (the trades of the street, the exits and
# the trade-size characteristic); the **desk's RFQ log** (`strategy_output` joined to `track_rfq`: the quote, the charges, the fill key, the outcome,
# the cover); the **production fill curves** (the pfill snapshots the optimizer used on each date); and **WFTrade** (the desk's own fills and its
# inventory book). Nothing here is modelled; the plots say what the sample looks like.

# %%
CELL_T('2. Data [1]')
_d_t0 = time.perf_counter()
step3_path = PIPE.path('research_panel_step3_yield.parquet')
if not step3_path.exists():
    raise FileNotFoundError(f'{step3_path} missing: run mdp.build(PIPE) in the pipeline kernel first.')
raw_panel = pd.read_parquet(step3_path)
raw_panel['date'] = to_ns(raw_panel['date']).dt.normalize(); raw_panel['cusip'] = raw_panel['cusip'].astype('string')
raw_panel = raw_panel[(raw_panel['date'] >= CFG.start_date) & (raw_panel['date'] <= CFG.end_date)].reset_index(drop=True)
STEP3_FP = f'{step3_path.name}:{step3_path.stat().st_size}:{int(step3_path.stat().st_mtime)}'
print(f'evaluation panel: {len(raw_panel):,} bond-days | {raw_panel["cusip"].nunique():,} CUSIPs | {raw_panel["date"].min().date()} -> {raw_panel["date"].max().date()}')

benchmark_curve = mdp.load_benchmark_curve(PIPE, CFG.start_date, CFG.end_date)
if benchmark_curve.empty:
    raise FileNotFoundError('No benchmark_curve partitions found. Run mdp.pull_benchmark_curve(PIPE) first.')
BENCHMARK_FP = hashlib.sha1(pd.util.hash_pandas_object(benchmark_curve[['curve_timestamp', 'tenor_years', 'forward_month', 'benchmark_yield']], index=False).values.tobytes()).hexdigest()
print(f'MMD curve: {len(benchmark_curve):,} rows | {benchmark_curve["tenor"].nunique()} tenors | {pd.to_datetime(benchmark_curve["date"]).min().date()} -> {pd.to_datetime(benchmark_curve["date"]).max().date()}')

msrb_raw = PIPE.store('msrb').read(columns=['date', 'cusip', 'quantity', 'tradetime', 'tradetype', 'side', 'yield', 'price'], categorical=False)
assert msrb_raw is not None and len(msrb_raw), 'the MSRB store is empty: the exits and the trade-size characteristic need it'
print(f'MSRB tape: {len(msrb_raw):,} prints | by type {msrb_raw["tradetype"].astype(str).str.upper().str[0].value_counts().to_dict()}')


def trade_size_features(prints: pd.DataFrame, panel_rows: pd.DataFrame, halflife_days: float) -> pd.DataFrame:
    """Per bond-day: decayed mean log trade size and decayed print count over prints STRICTLY before the date."""
    p = prints.dropna(subset=['cusip', 'tradetime', 'quantity']).copy()
    p['cusip'] = p['cusip'].astype('string'); p['trade_date'] = to_ns(p['tradetime']).dt.normalize()
    p['lq'] = np.log(pd.to_numeric(p['quantity'], errors='coerce').clip(lower=1_000.0, upper=1e8))
    p = p.dropna(subset=['lq', 'trade_date'])
    daily = p.groupby(['cusip', 'trade_date'], observed=True).agg(S=('lq', 'sum'), N=('lq', 'size')).reset_index()
    dec = group_decayed_sums(daily, ['cusip'], ['S', 'N'], halflife_days, 'trade_date').rename(columns={'trade_date': 'print_date'}).sort_values('print_date')
    q = panel_rows[['cusip', 'date']].copy(); q['cusip'] = q['cusip'].astype('string'); q['_i'] = np.arange(len(q)); q = q.sort_values('date')
    j = pd.merge_asof(q, dec[['cusip', 'print_date', 'S_ewm', 'N_ewm']], left_on='date', right_on='print_date', by='cusip', direction='backward', allow_exact_matches=False)
    w = (0.5 ** (1.0 / halflife_days)) ** (j['date'] - j['print_date']).dt.days.astype(float)
    j['print_freq_lag'] = (j['N_ewm'] * w).fillna(0.0)
    j['trade_size_lag'] = np.where(j['print_freq_lag'] > 0.05, (j['S_ewm'] * w) / j['print_freq_lag'].replace(0, np.nan), np.nan)
    return j.sort_values('_i')[['trade_size_lag', 'print_freq_lag']].reset_index(drop=True)


_ts = trade_size_features(msrb_raw[['cusip', 'tradetime', 'quantity']], raw_panel, CFG.trade_size_halflife_days)
raw_panel['trade_size_lag'] = _ts['trade_size_lag'].to_numpy(); raw_panel['print_freq_lag'] = _ts['print_freq_lag'].to_numpy()
_ts_dir = PIPE.path(PIPE.data_dir, 'track_static') if hasattr(PIPE, 'data_dir') else None
track_static = PIPE.store('track_static').read(categorical=False) if _ts_dir is not None and _ts_dir.exists() and any(_ts_dir.glob('*.parquet')) else None
HAS_INDUSTRY = track_static is not None and 'issuer_industry' in track_static.columns
if HAS_INDUSTRY:
    _ind = track_static[['cusip', 'issuer_industry']].copy(); _ind['cusip'] = _ind['cusip'].astype('string'); _ind = _ind.dropna(subset=['cusip']).drop_duplicates('cusip', keep='last')
    raw_panel = raw_panel.merge(_ind, on='cusip', how='left')
print(f'trade-size characteristic on {raw_panel["trade_size_lag"].notna().mean():.1%} of bond-days | issuer industry {"present" if HAS_INDUSTRY else "absent (instruments skipped)"} | {time.perf_counter() - _d_t0:.0f}s')

# ---- the desk's requests: strategy_output (the quote and its inputs) joined to track_rfq (the outcome)
BT_SO_COLS = ['date', 'ecnreqid', 'cusip', 'side', 'quantity', 'signalyield', 'optimalyield', 'optimalQuantileBp', 'pfill', 'pfillKey', 'liquiditycharge', 'riskcharge', 'manualcharges', 'finalquoteyield']
BT_TR_COLS = ['date', 'strategy_ecn_req_id', 'cusip', 'rfq_received_time', 'is_final', 'quoted', 'strategy_is_pricing_error', 'manual_takeover', 'is_manual_mode', 'msrb_yield', 'msrb_price', 'msrb_tradetype',
              'msrb_tradetime', 'algo_won', 'cover', 'cover_price_value', 'cover_price_value_backup', 'effective_cover_price', 'our_bid_price', 'tenor_bucket', 'qty_bucket', 'call_bucket', 'coupon_bucket', 'final_comp_rating']
# v1.0.2: the settle date production priced with and the carry finance charge it loaded after the optimizer, both on the RFQ log (muni_algo_trade_track); the names are resolved on the store
BT_SETTLE_NAMES = ('settle_date', 'settlement_date', 'settle_dt', 'settlement_dt', 'settledate', 'settle')
BT_CARRY_NAMES = ('carry_finance_charge', 'carry_financing_charge', 'carryfinancecharge', 'carry_charge', 'financing_charge', 'carry')


def bt_flag(v: pd.Series) -> np.ndarray:
    if v.dtype == object or str(v.dtype).startswith(('string', 'bool', 'category')):
        return v.astype('string').str.lower().isin(['true', '1', 'y', 'yes', 't']).to_numpy(bool)
    return (pd.to_numeric(v, errors='coerce').fillna(0) > 0).to_numpy(bool)


def store_columns(store) -> list[str]:
    """The column names of a partition store without reading it (the schema of its dataset), or of its frame when the store has no dataset."""
    try:
        d = store.dataset()
        if d is not None:
            return [str(c) for c in d.schema.names]
    except AttributeError:
        pass
    f = store.read(columns=None, categorical=False)
    return [str(c) for c in f.columns] if f is not None else []


def resolve_column(columns: list[str], wanted: tuple[str, ...], contains: str | None = None) -> str | None:
    """The first wanted name present (case-insensitive), else the first column containing the substring."""
    low = {c.lower(): c for c in columns}
    for w in wanted:
        if w.lower() in low:
            return low[w.lower()]
    return next((c for c in columns if contains and contains in c.lower()), None)


_tr_cols, _so_cols = store_columns(PIPE.store('track_rfq')), store_columns(PIPE.store('strategy_output'))
SETTLE_COL = resolve_column(_tr_cols, BT_SETTLE_NAMES)
# the carry is logged with the quote on strategy_output (carryfinancecharges, with carryadjustedyield beside it); the RFQ log is the fallback
CARRY_SO = resolve_column(_so_cols, ('carryfinancecharges', 'carryfinancecharge') + BT_CARRY_NAMES, contains='carryfinance'); CARRY_TR = None if CARRY_SO else resolve_column(_tr_cols, BT_CARRY_NAMES, contains='carry')
CARRY_ADJ_SO = resolve_column(_so_cols, ('carryadjustedyield', 'carry_adjusted_yield'))
print(f'track_rfq columns: {len(_tr_cols)} | settle date column: {SETTLE_COL or "NONE (every request priced at T+2)"} | carry finance charge column: '
      f'{("strategy_output." + CARRY_SO) if CARRY_SO else ("track_rfq." + CARRY_TR) if CARRY_TR else "NONE (the logged loading is carried as is)"}')
_so = PIPE.store('strategy_output').read(columns=BT_SO_COLS + [c for c in (CARRY_SO, CARRY_ADJ_SO) if c], categorical=False)
_tr = PIPE.store('track_rfq').read(columns=BT_TR_COLS + [c for c in (SETTLE_COL, CARRY_TR) if c and c not in BT_TR_COLS], categorical=False)
if _so is None or _tr is None:
    raise RuntimeError('strategy_output or track_rfq is not pulled under the pipeline root')
_so = _so.rename(columns={c: n for c, n in ((CARRY_SO, 'carry_finance_charge'), (CARRY_ADJ_SO, 'carry_adjusted_yield')) if c and c != n})
_tr = _tr.rename(columns={c: n for c, n in ((SETTLE_COL, 'settle_date'), (CARRY_TR, 'carry_finance_charge')) if c and c != n})
for _f in (_so, _tr):
    _f['date'] = pd.to_datetime(_f['date']).dt.normalize()
_so['ecnreqid'] = _so['ecnreqid'].astype('string'); _tr['ecnreqid'] = _tr['strategy_ecn_req_id'].astype('string')
_n_so, _n_tr = len(_so), len(_tr); _keep = np.ones(len(_tr), bool)
if 'is_final' in _tr and bt_flag(_tr['is_final']).any():
    _keep &= bt_flag(_tr['is_final'])
if 'quoted' in _tr:
    _keep &= bt_flag(_tr['quoted'])
if 'strategy_is_pricing_error' in _tr:
    _keep &= ~bt_flag(_tr['strategy_is_pricing_error'])
_tr = _tr[_keep].drop_duplicates(['date', 'ecnreqid'], keep='last')
BT0 = _so.merge(_tr.drop(columns=['strategy_ecn_req_id']), on=['date', 'ecnreqid'], how='inner', suffixes=('', '_trk'))
_n_join = len(BT0)
BT0 = BT0[(BT0['side'].astype(str) == 'B') & (BT0['optimalyield'] > 0) & (BT0['signalyield'] > 0)].copy(); BT0['pfill_key'] = BT0['pfillKey'].astype('string')
print(f'requests: strategy_output {_n_so:,} | track_rfq {_n_tr:,} -> {len(_tr):,} final, quoted, no pricing error | joined {_n_join:,} | bid side with an optimal yield {len(BT0):,}')
del _so, _tr

# ---- WFTrade: the desk's own fills, lifecycle-resolved, and the average-cost inventory book
WF_FILLS, WF_AUDIT = mdp.load_wftrade(PIPE, exec_end=CFG.end_date)
assert len(WF_FILLS), 'no WFTrade fills under the pipeline root'
WF_BOOK = mdp.build_inventory_book(WF_FILLS, uncovered='skip'); WF_BOOK['cusip'] = WF_BOOK['cusip'].astype(str); WF_BOOK['date'] = to_ns(WF_BOOK['exec_date_ny']).dt.normalize()
print(f'WFTrade: {len(WF_FILLS):,} fills ({(WF_FILLS["side"] == "BID").mean():.0%} buys) {to_ns(WF_FILLS["exec_date_ny"]).min().date()} -> {to_ns(WF_FILLS["exec_date_ny"]).max().date()} | book {len(WF_BOOK):,} rows')

cov = raw_panel.assign(month=raw_panel['date'].dt.to_period('M').astype(str)).groupby('month').agg(cusips=('cusip', 'nunique'), bond_days=('cusip', 'size'))
_rq_m = BT0.assign(month=BT0['date'].dt.to_period('M').astype(str)).groupby('month').agg(requests=('ecnreqid', 'size'), won=('algo_won', lambda s: bt_flag(s).mean()))
fig, ax = plt.subplots(1, 3, figsize=(19, 4.2))
cov['cusips'].plot.bar(ax=ax[0], color=C_BLUE); ax[0].set_title('Evaluated CUSIPs per month (the factor model\'s universe)', fontsize=10); ax[0].set_xlabel('')
_rq_m['requests'].plot.bar(ax=ax[1], color=C_GREEN); ax[1].set_title('Bid requests the desk quoted, per month', fontsize=10); ax[1].set_xlabel('')
_rq_m['won'].plot.bar(ax=ax[2], color=C_RED); ax[2].set_title('Logged win rate by month', fontsize=10); ax[2].set_xlabel('')
savefig('02_data')
record('data', panel_rows=len(raw_panel), panel_cusips=raw_panel['cusip'].nunique(), requests=len(BT0), wftrade_fills=len(WF_FILLS), seconds=time.perf_counter() - _d_t0)

# %% [markdown]
# ## 3. The factor model: IPCA on bond characteristics, the point-in-time residual
#
# The factor model is the lab's record spec, lifted unchanged: $r_{i,t} - \Delta\text{MMD}_t(\tau_i) = z_{i,t-1}'\Gamma f_t + \varepsilon_{i,t}$,
# with $r$ the daily closing-yield change in bp, the MMD move at the bond's own tenor removed first (the rates hedge with loading one), $z$ the
# bond's lagged characteristics ranked within the date (duration ratio, premium, yield level, years to worst, extension, rating, liquidity, curve
# level and spread, trade size and print frequency, flags and dummies) and $\Gamma$ a $L \times K$ loading matrix estimated by alternating least
# squares on per-date cross-products, $K = 3$. Out of sample, $\Gamma$ is refitted monthly on an expanding window and applied to the next month;
# the day's factor realisation $f_t$ is solved from that day's cross-section, so the residual $\varepsilon_{i,t}$ is point in time: the part of the
# bond's move that neither the curve nor its characteristics explain. Everything downstream uses that residual.

# %%
CELL_T('3. The factor model [1]')
_f_t0 = time.perf_counter()
RATING_SCALE = {'AAA': 21, 'AA+': 20, 'AA': 19, 'AA-': 18, 'A+': 17, 'A': 16, 'A-': 15, 'BBB+': 14, 'BBB': 13, 'BBB-': 12, 'BB+': 11, 'BB': 10, 'BB-': 9, 'B+': 8, 'B': 7, 'B-': 6, 'CCC+': 5, 'CCC': 4, 'CCC-': 3, 'CC': 2, 'C': 1, 'D': 0}
BLANKS = {'', 'NAN', 'NONE', 'NULL', '<NA>', 'NR', 'N/A', 'WR'}
STATE_DUMMIES = ['CA', 'NY', 'TX', 'FL']; TARGET = 'closing_yield_change_bp'


def clean_rating(series: pd.Series) -> pd.Series:
    s = series.astype('string').str.strip().str.upper()
    return s.where(s.notna() & ~s.isin(BLANKS))


def rating_with_fallback(frame: pd.DataFrame) -> tuple[pd.Series, pd.Series, pd.Series]:
    final = clean_rating(frame['final_comp_rating']) if 'final_comp_rating' in frame else pd.Series(pd.NA, index=frame.index, dtype='string')
    comp = clean_rating(frame['comp_rating']) if 'comp_rating' in frame else pd.Series(pd.NA, index=frame.index, dtype='string')
    rating = final.fillna(comp)
    source = pd.Series(np.where(final.notna(), 'final', np.where(comp.notna(), 'comp_fallback', 'NR')), index=frame.index)
    return rating, rating.map(RATING_SCALE).astype('float64'), source


def flag_extreme_by_date(frame: pd.DataFrame, col: str, k: float) -> pd.Series:
    g = frame.groupby('date', observed=True)[col]; med = g.transform('median')
    mad = (frame[col] - med).abs().groupby(frame['date'], observed=True).transform('median') * 1.4826; mad = mad.where(mad > 1e-6, 1e-6)
    return ((frame[col] - med).abs() > k * mad) | ~np.isfinite(frame[col])


raw_panel['extreme_yield'] = (flag_extreme_by_date(raw_panel, 'closing_yield', CFG.yield_mad_k) | flag_extreme_by_date(raw_panel, 'closing_yield_lag1', CFG.yield_mad_k)).astype(int)


def rank_normalize(frame: pd.DataFrame, cols: list[str], prefix: str = 'z') -> tuple[pd.DataFrame, list[str]]:
    out = frame; zcols = []
    for c in cols:
        r = out.groupby('date', observed=True)[c].rank(method='average', pct=True); out[f'{prefix}_{c}'] = (r - 0.5).fillna(0.0); zcols.append(f'{prefix}_{c}')
    return out, zcols


def term_characteristics(frame: pd.DataFrame) -> tuple[pd.Series, pd.Series, pd.Series]:
    date = frame['date']; mat_num = pd.to_numeric(frame['maturity'], errors='coerce'); mat = pd.to_datetime(mat_num, unit='ms', errors='coerce')
    if mat.isna().mean() > 0.5:
        mat = pd.to_datetime(frame['maturity'], errors='coerce')
    call = pd.to_datetime(frame['nxt_call_dt'], errors='coerce'); cpn = pd.to_numeric(frame['cpn'], errors='coerce')
    is_call = frame['callable'].astype('string').str.upper().isin(['Y', 'YES', 'TRUE', '1']); cur_y = pd.to_numeric(frame['closing_yield_lag1'], errors='coerce')
    priced_to_call = is_call & call.notna() & (call > date) & (cpn > cur_y); worst = mat.where(~priced_to_call, call)
    yrs_to_mat = (mat - date).dt.days / 365.25; yrs_to_worst = (worst - date).dt.days / 365.25
    return yrs_to_worst, (yrs_to_mat - yrs_to_worst).clip(lower=0), worst


def build_model_panel(panel: pd.DataFrame, cfg: RunConfig) -> tuple[pd.DataFrame, list[str]]:
    """The lab's Section 3, verbatim: the instruments, the excess-over-MMD target, the data rules on rows."""
    yp = panel.copy(); yp = yp[yp['extreme_yield'] == 0]; yp = yp[yp['closing_lag_days'].fillna(1.0) <= cfg.max_lag_days]
    yp['premium_discount_lag1'] = pd.to_numeric(yp['closing_price_lag1'], errors='coerce') - 100.0
    yp['years_to_worst'], yp['extension'], yp['worst_date'] = term_characteristics(yp); yp['worst_month'] = yp['worst_date'].dt.month
    yp, benchmark_audit = mdp.add_benchmark_curve_features(yp, PIPE, tenor_col='years_to_worst', forward_month_col='worst_month', date_col='date', yield_col='closing_yield_lag1', max_age_days=7)
    if benchmark_audit['feature_coverage'] < 0.95:
        raise ValueError(f'Benchmark curve feature coverage is only {benchmark_audit["feature_coverage"]:.1%}; aborting factor training.')
    yp['prev_close_date'] = yp['date'] - pd.to_timedelta(pd.to_numeric(yp['closing_lag_days'], errors='coerce'), unit='D')
    yp, move_audit = mdp.add_benchmark_curve_move(yp, PIPE, tenor_col='years_to_worst', forward_month_col='worst_month', prev_date_col='prev_close_date', date_col='date', max_age_days=7)
    yp = yp.rename(columns={'benchmark_move_bp': 'mmd_move_bp'})
    _mat = pd.to_datetime(pd.to_numeric(yp['maturity'], errors='coerce'), unit='ms', errors='coerce')
    if _mat.isna().mean() > 0.5:
        _mat = pd.to_datetime(yp['maturity'], errors='coerce')
    yp['maturity_year'] = _mat.dt.year
    yp['is_callable'] = yp['callable'].astype('string').str.upper().isin(['Y', 'YES', 'TRUE', '1']).astype(float)
    yp['call_structure'] = np.where(yp['is_callable'] == 0, 'bullet', np.where(yp['extension'] > 0.5, 'priced-to-call', 'callable, to maturity'))
    zero_dur = (pd.to_numeric(yp['modified_duration_lag1'], errors='coerce') < cfg.zero_duration_cut) & (yp['years_to_worst'] > 1.0); yp = yp[~zero_dur]
    yp['rating'], yp['rating_score'], yp['rating_source'] = rating_with_fallback(yp); yp['nr_flag'] = yp['rating_score'].isna().astype(float)
    state = yp['state_code'].astype('string').str.strip().str.upper(); state = state.where(state.notna() & ~state.isin(['', 'NAN', 'NONE', 'NULL', '<NA>']), 'OTHER')
    yp['state_bucket'] = state.where(state.isin(STATE_DUMMIES), 'OTHER')
    for s in STATE_DUMMIES:
        yp[f'state_{s}'] = (state == s).astype(float)
    yp = yp.sort_values(['cusip', 'date'], kind='stable')
    chg = (yp.groupby('cusip', observed=True)['closing_price'].diff().abs() > 0).astype(float)
    yp['liquidity_20'] = chg.groupby(yp['cusip'], observed=True).transform(lambda s: s.rolling(20, min_periods=5).mean().shift(1))
    yp['duration_ratio'] = (pd.to_numeric(yp['modified_duration_lag1'], errors='coerce') / yp['years_to_worst'].clip(lower=0.25)).clip(0, 1.5)
    dur_instr = 'duration_ratio' if cfg.duration_instrument == 'ratio' else 'modified_duration_lag1'
    base = [dur_instr, 'premium_discount_lag1', 'closing_yield_lag1']
    cont = base + ['years_to_worst', 'extension', 'rating_score', 'liquidity_20', 'benchmark_yield_lag1', 'benchmark_spread_lag1']
    size_cols = [c for c in ['trade_size_lag', 'print_freq_lag'] if c in yp.columns and yp[c].notna().mean() > 0.2]
    if 'trade_size_lag' in yp.columns:
        yp['no_print_flag'] = yp['trade_size_lag'].isna().astype(float)
    cont = cont + size_cols
    yp = yp.dropna(subset=base + [TARGET, 'mmd_move_bp']).copy()
    yp['target_bp_raw'] = yp[TARGET]; yp[TARGET] = yp[TARGET].clip(-cfg.target_clip_bp, cfg.target_clip_bp); yp['excess_mmd_bp'] = yp[TARGET] - yp['mmd_move_bp']
    yp['mark_unchanged'] = (yp['target_bp_raw'] == 0).astype(float)
    _moved = (yp['mark_unchanged'] == 0).groupby(yp['cusip'], observed=True).cumsum(); yp['days_since_mark_move'] = yp['mark_unchanged'].groupby([yp['cusip'], _moved], observed=True).cumsum()
    yp, zcols = rank_normalize(yp, cont); yp['market_fv'] = 1.0
    ind_cols = []
    if 'issuer_industry' in yp.columns:
        ind = yp['issuer_industry'].astype('string').str.strip().str.upper(); ind = ind.where(ind.notna() & ~ind.isin(['', 'NAN', 'NONE', 'NULL', '<NA>']), 'UNKNOWN')
        top_ind = ind[ind != 'UNKNOWN'].value_counts().head(cfg.industry_dummies).index.tolist()
        for k in top_ind:
            col = 'ind_' + re.sub(r'[^A-Za-z0-9]+', '_', str(k)).strip('_')[:20]; yp[col] = (ind == k).astype(float); ind_cols.append(col)
    chars = ['market_fv'] + zcols + ['nr_flag'] + (['no_print_flag'] if 'no_print_flag' in yp.columns else []) + [f'state_{s}' for s in STATE_DUMMIES] + ind_cols
    cnt = yp.groupby('cusip', observed=True)[TARGET].transform('count'); yp = yp[cnt >= cfg.min_obs_per_bond].copy()
    per_date = yp.groupby('date', observed=True)['cusip'].transform('size'); sparse = per_date < cfg.min_bonds_per_date
    if sparse.any():
        print(f'sparse dates dropped (< {cfg.min_bonds_per_date} bonds): {sorted(yp.loc[sparse, "date"].dt.date.unique())}'); yp = yp[~sparse].copy()
    keep = ['cusip', 'date', TARGET, 'target_bp_raw', 'mark_unchanged', 'days_since_mark_move', 'closing_lag_days', 'closing_yield', 'closing_yield_lag1', 'closing_price', 'modified_duration_lag1', 'duration_ratio',
            'years_to_worst', 'extension', 'rating', 'rating_score', 'cpn', 'state_bucket', 'maturity_year', 'is_callable', 'call_structure', 'trade_size_lag', 'print_freq_lag', 'benchmark_yield_lag1',
            'benchmark_spread_lag1', 'mmd_move_bp', 'excess_mmd_bp'] + chars
    keep = [c for c in dict.fromkeys(keep) if c in yp.columns]
    return yp[keep].sort_values(['cusip', 'date'], kind='stable').reset_index(drop=True), chars


model, CHARS = build_model_panel(raw_panel, CFG)
FIT_TARGET = 'excess_mmd_bp' if CFG.target_mode == 'excess_mmd' else TARGET
# the two data rules on dates: partial-mark days dropped, dispersion days zero-weighted in the fit
_cnt = model.groupby('date', observed=True).size(); _ref = _cnt.rolling(20, min_periods=5).median().shift(1).bfill()
PARTIAL_DAYS = set(pd.DatetimeIndex(_cnt.index[_cnt < CFG.partial_day_ratio * _ref]))
if PARTIAL_DAYS:
    model = model[~model['date'].isin(PARTIAL_DAYS)].reset_index(drop=True)
_med = model.groupby('date', observed=True)['target_bp_raw'].transform('median'); _disp_share = ((model['target_bp_raw'] - _med).abs() > CFG.dispersion_bp).groupby(model['date'], observed=True).mean()
_common = model.groupby('date', observed=True)['target_bp_raw'].median()
DISPERSION_DAYS = set(pd.DatetimeIndex(_disp_share.index[_disp_share > CFG.dispersion_share_cut])); COMMON_MOVE_DAYS = set(pd.DatetimeIndex(_common.index[_common.abs() > CFG.common_move_bp]))
print(f'model panel: {len(model):,} bond-days | {model["cusip"].nunique():,} CUSIPs | {model["date"].nunique()} dates | L = {len(CHARS)} instruments | fitted on {FIT_TARGET} | '
      f'partial days dropped {len(PARTIAL_DAYS)}, dispersion days zero-weighted {len(DISPERSION_DAYS)}, common-move days kept {len(COMMON_MOVE_DAYS)} | {time.perf_counter() - _f_t0:.0f}s')
print('instruments:', CHARS)


def date_weights(dates: pd.DatetimeIndex, rr: np.ndarray, nobs: np.ndarray, cfg: RunConfig, repricing: set) -> np.ndarray:
    w = np.ones(len(dates))
    if cfg.date_weighting == 'inverse_var':
        ms = rr / np.maximum(nobs, 1); w = np.clip(np.median(ms[ms > 0]) / np.maximum(ms, 1e-12), 0.0, cfg.date_weight_cap)
    if cfg.exclude_dispersion_from_fit and repricing:
        w = np.where(dates.isin(list(repricing)), 0.0, w)
    return w


def precompute_moments(frame: pd.DataFrame, chars: list[str], target: str, weighted: bool = True) -> dict:
    dates = pd.DatetimeIndex(sorted(frame['date'].unique())); L = len(chars)
    A = np.zeros((len(dates), L, L)); b = np.zeros((len(dates), L)); rr = np.zeros(len(dates)); nobs = np.zeros(len(dates), dtype=np.int64); pos = {d: i for i, d in enumerate(dates)}
    for d, g in frame.groupby('date', sort=True, observed=True):
        i = pos[pd.Timestamp(d)]; Z = g[chars].to_numpy(float); r = g[target].to_numpy(float)
        A[i] = Z.T @ Z; b[i] = Z.T @ r; rr[i] = float(r @ r); nobs[i] = len(g)
    w = date_weights(dates, rr, nobs, CFG, DISPERSION_DAYS) if weighted else np.ones(len(dates))
    return {'dates': dates, 'A': A * w[:, None, None], 'b': b * w[:, None], 'rr': rr * w, 'nobs': nobs, 'chars': list(chars), 'w': w, 'rr_unweighted': rr}


class MomentIPCA:
    """IPCA by alternating least squares on per-date moments (Kelly, Pruitt, Su 2019), latent factors only. Identification: Gamma'Gamma = I, factors
    ordered by variance, non-negative factor means."""

    def __init__(self, n_factors: int, max_iter: int = 50, tol: float = 1e-5, ridge: float = 1e-10, seed: int = 0):
        self.K = int(n_factors); self.max_iter = max_iter; self.tol = tol; self.ridge = ridge; self.seed = seed; self.Gamma = None; self.Factors = None; self.loss_history: list[float] = []

    def _initial_gamma(self, m, gamma_init=None):
        L = m['A'].shape[1]
        if gamma_init is not None and np.shape(gamma_init) == (L, self.K):
            return np.asarray(gamma_init, float)
        managed = m['b'] / np.maximum(m['nobs'][:, None], 1); u, _, _ = np.linalg.svd(managed.T @ managed); return u[:, :self.K]

    def _solve_factors(self, Gamma, m):
        A, b, nobs = m['A'], m['b'], m['nobs']; F = np.zeros((A.shape[0], self.K)); eye = np.eye(self.K)
        for t in range(A.shape[0]):
            if nobs[t] >= self.K:
                F[t] = np.linalg.solve(Gamma.T @ A[t] @ Gamma + self.ridge * eye, Gamma.T @ b[t])
        return F

    def _identify(self, G, F):
        Q, R = np.linalg.qr(G); s = np.sign(np.diag(R)); s[s == 0] = 1; Q = Q @ np.diag(s); R = Q.T @ G; F = F @ R.T
        vals, vecs = np.linalg.eigh(F.T @ F / max(F.shape[0], 1)); W = vecs[:, np.argsort(vals)[::-1]]; G = Q @ W; F = F @ W
        s = np.sign(F.mean(axis=0)); s[s == 0] = 1
        return G * s, F * s

    def _loss(self, G, F, m):
        A, b, rr, nobs = m['A'], m['b'], m['rr'], m['nobs']
        tot = sum(rr[t] - 2.0 * F[t] @ G.T @ b[t] + F[t] @ (G.T @ A[t] @ G) @ F[t] for t in range(A.shape[0])); return tot / max(int(nobs.sum()), 1)

    def fit(self, m, gamma_init=None):
        A, b = m['A'], m['b']; L = A.shape[1]; K = self.K
        G = self._initial_gamma(m, gamma_init); F = self._solve_factors(G, m); G, F = self._identify(G, F); eye = np.eye(L * K); self.loss_history = []
        for it in range(self.max_iter):
            Ft = self._solve_factors(G, m); lhs = np.zeros((L * K, L * K)); rhs = np.zeros(L * K)
            for t in range(A.shape[0]):
                ft = Ft[t]; lhs += np.kron(np.outer(ft, ft), A[t]); rhs += np.kron(ft, b[t])
            Gt = np.linalg.solve(lhs + self.ridge * eye, rhs).reshape((L, K), order='F'); G, F = self._identify(Gt, Ft)
            loss = self._loss(G, F, m); self.loss_history.append(loss)
            if it > 0 and abs(self.loss_history[-2] - loss) / max(abs(self.loss_history[-2]), 1e-12) < self.tol:
                break
        self.Gamma, self.Factors = G, F; return self

    def variance_explained(self, m) -> float:
        sse = self._loss(self.Gamma, self.Factors, m) * max(int(m['nobs'].sum()), 1); return 1.0 - sse / max(float(m['rr'].sum()), 1e-12)


def make_folds(dates: pd.DatetimeIndex, train_start: str, first_oos: str, test_days: int) -> list[dict]:
    dates = pd.DatetimeIndex(dates).sort_values(); ts, start = pd.Timestamp(train_start), pd.Timestamp(first_oos); folds, k = [], 1
    while start <= dates.max():
        end = start + pd.Timedelta(days=test_days); tr = dates[(dates >= ts) & (dates < start)]; te = dates[(dates >= start) & (dates < end)]
        if len(tr) and len(te):
            folds.append({'fold': k, 'train_dates': tr, 'test_dates': te, 'train_end': tr[-1], 'test_start': te[0], 'test_end': te[-1]}); k += 1
        start = end
    return folds


def procrustes_align(G: np.ndarray, G_ref: np.ndarray) -> np.ndarray:
    U, _, Vt = np.linalg.svd(G.T @ G_ref); return G @ (U @ Vt)


def walk_forward_residuals(frame: pd.DataFrame, chars: list[str], folds: list[dict], cfg: RunConfig) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Gamma on the training dates of each fold (Procrustes-aligned across folds), the test day's factors solved from its own cross-section after the
    MMD move is removed; fitted and residual mapped back to yield-change space. Returns (residual frame, aligned Gammas)."""
    parts, gammas = [], []; fit_col = 'excess_mmd_bp' if cfg.target_mode == 'excess_mmd' else TARGET; init = None; ref = None
    by_date = {d: g for d, g in frame.groupby('date', sort=True, observed=True)}; eye = np.eye(cfg.selected_k); fcols = [f'factor{i + 1}' for i in range(cfg.selected_k)]
    for fo in folds:
        t0 = time.perf_counter(); train = frame[frame['date'].isin(fo['train_dates'])]
        if train['date'].nunique() < 10:
            continue
        mk = MomentIPCA(cfg.selected_k, cfg.max_iter, cfg.tol, cfg.ridge, cfg.seed).fit(precompute_moments(train, chars, fit_col), gamma_init=init); init = mk.Gamma
        G_al = mk.Gamma if ref is None else procrustes_align(mk.Gamma, ref); ref = G_al
        gammas.append(pd.DataFrame(G_al, index=chars, columns=fcols).assign(gamma_version=pd.Timestamp(fo['train_end']), fold=fo['fold']))
        for d in fo['test_dates']:
            g = by_date.get(d)
            if g is None:
                continue
            Z = g[chars].to_numpy(float); r = g[TARGET].to_numpy(float); B = Z @ G_al; mv = g['mmd_move_bp'].to_numpy(float); off = mv if fit_col == 'excess_mmd_bp' else np.zeros(len(r))
            f = np.linalg.solve(B.T @ B + cfg.ridge * eye, B.T @ (r - off))
            out = g[['cusip', 'date']].copy(); out['gamma_version'] = pd.Timestamp(fo['train_end']); out['fold'] = fo['fold']; out['target_bp'] = r; out['mmd_move_bp'] = mv; out['curve_offset_bp'] = off
            out['fitted_bp'] = B @ f + off; out['pit_residual'] = r - out['fitted_bp']
            for j in range(cfg.selected_k):
                out[f'beta{j + 1}'] = B[:, j]; out[f'f{j + 1}'] = f[j]
            parts.append(out)
        print(f'  fold {fo["fold"]:02d} | train ->{fo["train_end"].date()} | test {fo["test_start"].date()}..{fo["test_end"].date()} | {time.perf_counter() - t0:.1f}s')
    return pd.concat(parts, ignore_index=True), pd.concat(gammas)


PANEL_FP = frame_fingerprint(model, [TARGET, 'mmd_move_bp', 'z_duration_ratio', 'z_closing_yield_lag1']) + f'|chars:{CHARS}|disp:{sorted(str(d) for d in DISPERSION_DAYS)}'
_dates_all = pd.DatetimeIndex(sorted(model['date'].unique()))


def _walk_forward() -> dict:
    folds_ = make_folds(_dates_all, CFG.train_start, CFG.first_oos_date, CFG.refit_days)
    res_, gam_ = walk_forward_residuals(model, CHARS, folds_, CFG)
    return {'resid': res_, 'gammas': gam_, 'folds': [{k: (v if not isinstance(v, pd.DatetimeIndex) else list(v)) for k, v in fo.items()} for fo in folds_]}


_wf = cached('walk_forward', _walk_forward, deps=[STEP3_FP, PANEL_FP, BENCHMARK_FP], code=[walk_forward_residuals, make_folds, procrustes_align, MomentIPCA, precompute_moments, date_weights],
             cfg=('selected_k', 'target_mode', 'max_iter', 'tol', 'ridge', 'refit_days', 'train_start', 'first_oos_date', 'date_weighting', 'date_weight_cap', 'exclude_dispersion_from_fit'))
resid, gamma_versions, folds = _wf['resid'], _wf['gammas'], _wf['folds']
beta_cols = [f'beta{j + 1}' for j in range(CFG.selected_k)]
oos_var_expl = 1.0 - resid['pit_residual'].var() / resid['target_bp'].var()
rm = resid.assign(month=resid['date'].dt.to_period('M').astype(str)).groupby('month').apply(
    lambda g: pd.Series({'OOS variance explained': 1 - g['pit_residual'].var() / g['target_bp'].var(), 'residual sd (bp)': g['pit_residual'].std(), 'target sd (bp)': g['target_bp'].std(), 'bond-days': len(g)}), include_groups=False)
print(f'residuals of record: {len(resid):,} bond-days | {resid["cusip"].nunique():,} CUSIPs | {resid["gamma_version"].nunique()} Gamma versions | OOS variance explained {oos_var_expl:.3f} | residual sd {resid["pit_residual"].std():.2f} bp')
display(rm.round(3))
gamma_last = gamma_versions[gamma_versions['gamma_version'] == gamma_versions['gamma_version'].max()].drop(columns=['gamma_version', 'fold'])
fig, ax = plt.subplots(1, 3, figsize=(20, 5.5), gridspec_kw={'width_ratios': [1.1, 1, 1]})
im = ax[0].imshow(gamma_last.values, cmap='RdBu_r', vmin=-1, vmax=1, aspect='auto'); ax[0].set_yticks(range(len(gamma_last))); ax[0].set_yticklabels([c.replace('z_', '').replace('_lag1', '') for c in gamma_last.index], fontsize=8)
ax[0].set_xticks(range(CFG.selected_k)); ax[0].set_xticklabels(gamma_last.columns)
for i in range(gamma_last.shape[0]):
    for j in range(gamma_last.shape[1]):
        ax[0].text(j, i, f'{gamma_last.values[i, j]:+.2f}', ha='center', va='center', fontsize=7)
ax[0].set_title(f'Gamma, the last refit: how each characteristic loads on the {CFG.selected_k} factors', fontsize=10); ax[0].grid(False)
rm['OOS variance explained'].plot.bar(ax=ax[1], color=C_BLUE); ax[1].set_title('Out-of-sample variance of the daily yield change explained, by month', fontsize=10); ax[1].set_xlabel('')
rm[['target sd (bp)', 'residual sd (bp)']].plot(ax=ax[2], marker='o', color=[C_GREY, C_RED]); ax[2].set_title('Cross-sectional sd of the move and of the residual (bp)', fontsize=10); ax[2].set_xlabel('')
savefig('03_factor_model')
record('factor_model', instruments=CHARS, folds=len(folds), residual_rows=len(resid), oos_variance_explained=float(oos_var_expl), residual_sd_bp=float(resid['pit_residual'].std()), monthly=flat_records(rm), seconds=time.perf_counter() - _f_t0)
print(f'[3] {time.perf_counter() - _f_t0:.0f}s')

# %% [markdown]
# ## 4. The residual's conditional distribution
#
# The width charge needs, for each bond at each close, a distribution of its next-day residual: not a point forecast (the residual has little
# predictable mean) but how wide it is. Two models from lab Section 10, trained walk-forward on the months before the month being scored:
#
# - **the lookup grid**: the empirical quantiles of the residual in the bond's cell of beta-space cluster (8 k-means clusters on the standardised
#   betas, fitted on the first out-of-sample month and applied forward) x activity bucket (quintile of the bond's trailing 20-day volatility),
#   shrunk to the pooled quantiles;
# - **the location-scale model**: least squares of the residual on the bond's betas, beta norm and cluster (cross section) and on the day's
#   dispersion, its own trailing residual sd, the trailing MMD vol, mark staleness and the systematic sd (time series); the scale from a second
#   regression of the absolute deviation; quantiles of the standardised deviation on the training rows.
#
# Both are scored out of sample on the quantile (pinball) loss and on calibration (the share of outcomes below each predicted quantile should read the
# quantile). The location-scale model is the candidate's input; the grid is the variation.

# %%
CELL_T('4. The residual\'s conditional distribution [1]')
_q_t0 = time.perf_counter()
from sklearn.cluster import KMeans  # noqa: E402
QR_TAUS = np.array(CFG.grid_taus, float)
resid = resid.sort_values(['cusip', 'date'], kind='stable').reset_index(drop=True); grp = resid.groupby('cusip', observed=True)
resid['resid_sd'] = grp['pit_residual'].transform(lambda s: s.rolling(CFG.level_signal_window, min_periods=max(5, CFG.level_signal_window // 4)).std())
resid['next_residual'] = grp['pit_residual'].shift(-1); resid['next_date'] = grp['date'].shift(-1); resid['next_total'] = grp['target_bp'].shift(-1)
_m = model.sort_values(['cusip', 'date'], kind='stable')
_m['target_abs_vol'] = _m.groupby('cusip', observed=True)[TARGET].transform(lambda s: s.rolling(CFG.activity_window, min_periods=max(5, CFG.activity_window // 2)).std().shift(1))
_m['activity_bucket'] = _m.groupby('date', observed=True)['target_abs_vol'].transform(lambda s: pd.qcut(s.rank(method='first'), 5, labels=[f'L{i}' for i in range(1, 6)]).astype(str) if s.notna().sum() >= 50 else pd.Series('UNKNOWN', index=s.index))
_m.loc[_m['target_abs_vol'].isna(), 'activity_bucket'] = 'UNKNOWN'
resid = resid.merge(_m[['cusip', 'date', 'activity_bucket', 'target_abs_vol', 'days_since_mark_move']], on=['cusip', 'date'], how='left'); resid['activity_bucket'] = resid['activity_bucket'].fillna('UNKNOWN')
_first_m = resid['date'].dt.to_period('M').min(); _fit = resid[resid['date'].dt.to_period('M') == _first_m]
_mu_b, _sd_b = _fit[beta_cols].mean(), _fit[beta_cols].std().replace(0, 1.0)
km_pit = KMeans(n_clusters=CFG.n_clusters, n_init=10, random_state=CFG.seed).fit(((_fit[beta_cols] - _mu_b) / _sd_b).to_numpy(float))
resid['beta_cluster'] = km_pit.predict(((resid[beta_cols] - _mu_b) / _sd_b).to_numpy(float))
DATE_DISP = model.groupby('date', observed=True)[TARGET].std().sort_index()
qf = resid[['cusip', 'date', 'next_date', 'target_bp', 'next_residual', 'next_total', 'curve_offset_bp', 'beta_cluster', 'activity_bucket', 'target_abs_vol', 'resid_sd', 'days_since_mark_move'] + beta_cols].copy()
qf = qf.sort_values(['cusip', 'date'], kind='stable').reset_index(drop=True)
qf['mmd_vol_20'] = qf.groupby('cusip', observed=True)['curve_offset_bp'].rolling(20, min_periods=5).std().reset_index(level=0, drop=True)
qf['date_disp'] = qf['date'].map(DATE_DISP); qf['date_disp_5d'] = qf['date'].map(DATE_DISP.rolling(5, min_periods=1).mean()); qf['beta_norm'] = np.sqrt((qf[beta_cols] ** 2).sum(axis=1))
_fac = resid.groupby('date')[[f'f{j + 1}' for j in range(CFG.selected_k)]].first().sort_index(); _Fv = _fac.to_numpy(float); _Bq = qf[beta_cols].to_numpy(float); _sys = np.full(len(qf), np.nan)
for d_, ix in qf.groupby('date').indices.items():
    i_ = _fac.index.get_loc(pd.Timestamp(d_)); w_ = _Fv[max(0, i_ - 59): i_ + 1]
    if len(w_) >= 10:
        _sys[ix] = np.sqrt(np.einsum('ij,jk,ik->i', _Bq[ix], np.cov(w_.T), _Bq[ix]))
qf['sys_sd'] = _sys; qf['beta_cluster'] = qf['beta_cluster'].astype(int); qf['target_month'] = qf['next_date'].dt.to_period('M'); qf['month'] = qf['date'].dt.to_period('M')
QR_XS = beta_cols + ['beta_norm', 'beta_cluster']; QR_TS = ['date_disp', 'date_disp_5d', 'target_abs_vol', 'resid_sd', 'mmd_vol_20', 'days_since_mark_move']
QR_FEATS = QR_XS + QR_TS + ['sys_sd']; QR_TARGETS = {'residual': 'next_residual', 'total': 'next_total'}
print(f'conditioning frame: {len(qf):,} bond-days | next residual observed {qf["next_residual"].notna().mean():.1%} | clusters {CFG.n_clusters} fitted on {_first_m} | activity buckets {qf["activity_bucket"].value_counts(normalize=True).round(2).to_dict()}')


def _design(tr: pd.DataFrame, te: pd.DataFrame, feats: list[str]) -> tuple[np.ndarray, np.ndarray, list[str]]:
    num = [f for f in feats if f != 'beta_cluster']; med = tr[num].median()
    A = tr[num].fillna(med).fillna(0.0).to_numpy(float); Bm = te[num].fillna(med).fillna(0.0).to_numpy(float); mu, sd = A.mean(0), A.std(0); sd = np.where(sd > 1e-12, sd, 1.0)
    A = np.clip((A - mu) / sd, -5, 5); Bm = np.clip((Bm - mu) / sd, -5, 5); names = list(num)
    if 'beta_cluster' in feats:
        lv = list(range(1, CFG.n_clusters)); A = np.column_stack([A] + [(tr['beta_cluster'].to_numpy() == c).astype(float) for c in lv]); Bm = np.column_stack([Bm] + [(te['beta_cluster'].to_numpy() == c).astype(float) for c in lv]); names += [f'cluster C{c}' for c in lv]
    return A, Bm, names


def _ls_quantiles(tr: pd.DataFrame, te: pd.DataFrame, feats: list[str], y: str, lo: float, hi: float) -> tuple[np.ndarray, pd.Series]:
    """Location-scale: mu(x) by least squares on the winsorised target, sigma(x) by least squares of |y - mu|, quantiles of the standardised deviation on the training rows."""
    A, Bm, names = _design(tr, te, feats); Xa = np.column_stack([np.ones(len(A)), A]); Xb = np.column_stack([np.ones(len(Bm)), Bm])
    yv = tr[y].to_numpy(float); yc = np.clip(yv, lo, hi); b_mu = np.linalg.lstsq(Xa, yc, rcond=None)[0]; dev = yc - Xa @ b_mu; b_s = np.linalg.lstsq(Xa, np.abs(dev), rcond=None)[0]; floor = 0.25
    u = (yv - Xa @ b_mu) / np.maximum(Xa @ b_s, floor); qu = np.quantile(u, QR_TAUS)
    return (Xb @ b_mu)[:, None] + np.maximum(Xb @ b_s, floor)[:, None] * qu[None, :], pd.Series(b_s[1:], index=names)


def _grid_quantiles(tr: pd.DataFrame, te: pd.DataFrame, y: str, cells: tuple[str, ...] = ('beta_cluster', 'activity_bucket')) -> np.ndarray:
    cells = list(cells); pooled = np.quantile(tr[y], QR_TAUS); cq = tr.groupby(cells, observed=True)[y].quantile(QR_TAUS).unstack()
    n = tr.groupby(cells, observed=True).size().reindex(cq.index).to_numpy(float); w = (n / (n + CFG.grid_shrink_k))[:, None]
    cq = pd.DataFrame(w * cq.to_numpy(float) + (1.0 - w) * pooled[None, :], index=cq.index)
    Q = cq.reindex(pd.MultiIndex.from_frame(te[cells])).to_numpy(dtype=float, copy=True); miss = ~np.isfinite(Q).all(axis=1); Q[miss] = pooled; return Q


def _q_stats(y: np.ndarray, Q: np.ndarray, dates: np.ndarray) -> pd.DataFrame:
    ok = np.isfinite(y) & np.isfinite(Q).all(axis=1); y, Q, dates = y[ok], Q[ok], dates[ok]; d = y[:, None] - Q
    f = pd.DataFrame({'date': dates, 'n': 1, 'pinball': np.maximum(QR_TAUS * d, (QR_TAUS - 1.0) * d).mean(axis=1), 'in80': (y >= Q[:, 1]) & (y <= Q[:, -2]), 'w80': Q[:, -2] - Q[:, 1]})
    for j, t in enumerate(QR_TAUS):
        f[f'below {t:.2f}'] = y <= Q[:, j]
    return f.groupby('date').agg({'n': 'sum', 'pinball': 'mean', 'in80': 'mean', 'w80': 'mean', **{f'below {t:.2f}': 'mean' for t in QR_TAUS}})


def _conditional_quantiles() -> dict:
    """Out-of-sample quantiles per test month (trained strictly on earlier target months) for both models and both targets, with the scores and the
    bond-day quantiles themselves (the inputs of Section 8)."""
    stats_rows, qrows = [], []; months_q = sorted(qf['target_month'].dropna().unique())
    for m in months_q[1:]:
        t0 = time.perf_counter(); te = qf[qf['target_month'] == m]
        if te.empty:
            continue
        qm = te[['cusip', 'date']].reset_index(drop=True).set_index(['cusip', 'date'])
        for tgt, ycol in QR_TARGETS.items():
            tr = qf[(qf['target_month'] < m) & qf[ycol].notna()]
            if len(tr) < CFG.qr_min_train:
                continue
            trs = tr.sample(min(len(tr), CFG.qr_max_train), random_state=CFG.seed); lo, hi = np.quantile(tr[ycol], [0.005, 0.995]); yt = te[ycol].to_numpy(float); dts = te['date'].to_numpy()
            Qs = {'unconditional': np.tile(np.quantile(tr[ycol], QR_TAUS), (len(te), 1)), 'grid': _grid_quantiles(tr, te, ycol)}
            Qs['ls'], _ = _ls_quantiles(trs, te, QR_FEATS, ycol, lo, hi)
            for name, Q in Qs.items():
                st = _q_stats(yt, Q, dts).reset_index(); st['target'] = tgt; st['model'] = name; st['month'] = str(m); stats_rows.append(st)
                if name != 'unconditional':
                    for j, t in enumerate(QR_TAUS):
                        qm[f'q_{tgt}_{name}_{int(round(100 * t)):02d}'] = Q[:, j]
        qrows.append(qm)
        print(f'  test month {m}: {len(te):,} bond-days | {time.perf_counter() - t0:.0f}s')
    Qall = pd.concat(qrows).reset_index() if qrows else pd.DataFrame()
    return {'stats': pd.concat(stats_rows, ignore_index=True), 'quantiles': Qall}


QR = cached('conditional_quantiles', _conditional_quantiles, deps=[STAGE_KEYS['walk_forward'], frame_fingerprint(qf, ['next_residual', 'next_total', 'sys_sd', 'resid_sd'])],
            code=[_q_stats, _design, _ls_quantiles, _grid_quantiles], cfg=('grid_taus', 'grid_shrink_k', 'qr_max_train', 'qr_min_train', 'n_clusters'))
qs, QBD = QR['stats'], QR['quantiles']
_bel = [f'below {t:.2f}' for t in QR_TAUS]


def _qagg(g: pd.DataFrame) -> pd.Series:
    w = g['n'].to_numpy(float)
    out = {'bond-days': int(w.sum()), 'pinball (bp)': np.average(g['pinball'], weights=w), 'coverage 80%': np.average(g['in80'], weights=w), 'width 80% (bp)': np.average(g['w80'], weights=w)}
    out['calibration error'] = float(np.mean([abs(np.average(g[b], weights=w) - t) for b, t in zip(_bel, QR_TAUS)])); return pd.Series(out)


qr_tab = qs.groupby(['target', 'model'], sort=False).apply(_qagg, include_groups=False)
for tgt in qr_tab.index.get_level_values(0).unique():
    base_ = qr_tab.loc[(tgt, 'unconditional'), 'pinball (bp)']
    for name in qr_tab.loc[tgt].index:
        qr_tab.loc[(tgt, name), 'skill vs unconditional (%)'] = 100 * (1 - qr_tab.loc[(tgt, name), 'pinball (bp)'] / base_)
print('The next-day distribution out of sample (pinball averaged over the 7 quantiles; skill = % reduction against the unconditional quantiles; a calibrated model has calibration error near 0):'); display(qr_tab.round(3))
_cal = qs.groupby(['target', 'model'], sort=False).apply(lambda g: pd.Series({t: np.average(g[b], weights=g['n']) for b, t in zip(_bel, QR_TAUS)}), include_groups=False)
print('Calibration: share of outcomes below each predicted quantile (reads the column header when calibrated):'); display(_cal.round(3))
_pm = qs[qs['target'] == 'residual'].groupby(['month', 'model']).apply(lambda g: np.average(g['pinball'], weights=g['n']), include_groups=False).unstack('model')
fig, ax = plt.subplots(1, 3, figsize=(19, 4.8))
for name, c_ in (('unconditional', C_GREY), ('grid', C_BLUE), ('ls', C_GREEN)):
    if ('residual', name) in _cal.index:
        ax[0].plot(QR_TAUS, _cal.loc[('residual', name)].to_numpy(float), marker='o', color=c_, label=name)
ax[0].plot([0, 1], [0, 1], 'k--', lw=0.8); ax[0].set_xlabel('nominal quantile'); ax[0].set_ylabel('realised share below'); ax[0].set_title('Calibration out of sample, next-day residual', fontsize=10); ax[0].legend(fontsize=8)
(100 * (1 - _pm.div(_pm['unconditional'], axis=0))).drop(columns=['unconditional']).plot(ax=ax[1], marker='o', color=[C_BLUE, C_GREEN]); ax[1].axhline(0, color='k', lw=0.6); ax[1].set_title('Monthly pinball skill vs unconditional (%), residual', fontsize=10); ax[1].set_xlabel('')
if len(QBD):
    _wq = QBD.assign(month=QBD['date'].dt.to_period('M').astype(str))
    for name, c_ in (('grid', C_BLUE), ('ls', C_GREEN)):
        w_ = (_wq[f'q_residual_{name}_90'] - _wq[f'q_residual_{name}_10']) / 2.0
        ax[2].plot(_wq.groupby('month').size().index, w_.groupby(_wq['month']).quantile([0.1, 0.5, 0.9]).unstack().to_numpy(), color=c_, lw=[0.8, 1.8, 0.8][0], alpha=0.9)
        ax[2].plot([], [], color=c_, label=f'{name}: 10th, median, 90th percentile across bonds')
    ax[2].set_title('Half-width of the 80% band of the next-day residual, by month (bp)', fontsize=10); ax[2].legend(fontsize=8); ax[2].tick_params(axis='x', labelsize=8)
savefig('04_conditional_quantiles')
record('conditional_quantiles', table=flat_records(qr_tab), calibration=flat_records(_cal), seconds=time.perf_counter() - _q_t0)
print(f'[4] bond-day quantiles on {len(QBD):,} rows | {time.perf_counter() - _q_t0:.0f}s')
# %% [markdown]
# ## 5. The desk's requests through production's optimizer
#
# Production's bid on a request is `y = m + x* / 100 + adj`: the model mid `m` (signal yield), the optimal concession `x*` from the optimizer, and the
# logged loading `adj` production applied after the optimizer (final quote yield minus optimal yield, zero on most requests). The optimizer is
# `x* = argmax over the key's grid of (x + c) p(x)`, with `p(x)` the production pfill curve of the request's key in force on its date and
# `c = -(manual + liquidity + risk)`. It is rebuilt here from the logged inputs and must reproduce the logged optimal concession and fill probability on
# at least 95% of requests in every month; and the replayed quote must reproduce every logged win and loss under the win rule. Nothing is scored
# otherwise.
#
# **The win rule** (lab Section 14, fixed before any variant was scored). A request belongs to one of five groups by its logged outcome, and the
# threshold a quote must beat is fixed by the logs, independent of any variant: won with a cover price (threshold = the cover yield, a quote wins iff
# its yield is at or below it; `d = 100 (threshold - y)` is the bp left on the table); won without a cover (threshold = our logged yield); lost with a
# matched print richer than our quote (the print is the winner; a quote wins iff strictly richer than it); lost with the print at or cheaper than our
# quote (no fill); no matched print (no fill). The first three groups are "winnable" and every comparison runs on them.
#
# **Read in price space (v1.0.2).** The cover and the print are logged as prices; production's quote is logged as a yield and a price. The threshold yield
# is therefore `our logged yield + (our logged price - the other price) / DV01`, with DV01 from the pricing service at our logged quote and settle date:
# the level comes from production's own (yield, price) pair, so a convention gap between the service and production cancels and only the slope comes
# from the service, which is used in production's direction only (yield to price), as production uses it. The tape yield of the print is the fallback
# where a price or DV01 is missing, and the gap between the two readings is reported by call bucket. Section 7 measures the tangent against the service
# at the crossing distance. The settle date is the one production logged, kept where it lies between the trade date and T+2 on the bond calendar; the
# carry finance charge production loads after the optimizer is checked against the logged loading, which every requote carries, and is not added again.

# %%
CELL_T('5. The replay [1]')
_r_t0 = time.perf_counter()
BT_PFILL_DIR = ROOT / 'prod_pfills'; BT_PFILL_SCHEDULE = [tuple(x) for x in CFG.pfill_schedule]; BT_WIDTH = 0.0; BT_TOL_BP, BT_TOL_PF, BT_GATE = 0.25, 0.01, 0.95; BT_MAX_CELLS = 20_000_000


def bt_load_pfills(directory: Path, labels: list[str]) -> dict[str, dict[str, tuple[np.ndarray, np.ndarray]]]:
    """Production pfill snapshots as (quantile_bp, probabilities) per key, built exactly as production builds the curve."""
    out = {}
    for lab in labels:
        path = Path(directory) / f'pfills_{lab}.json'
        if not path.exists():
            raise FileNotFoundError(f'{path} not found: copy the production pfill snapshots to {directory}')
        raw = json.loads(path.read_text())
        out[lab] = {k: ((np.asarray(v['quantiles'], dtype=float) * v['stdev'] + v['mean']) * 100, np.asarray(v['probabilities'], dtype=float)) for k, v in raw.items()}
    return out


def bt_file_label(dates: pd.Series, schedule=None) -> np.ndarray:
    schedule = schedule or BT_PFILL_SCHEDULE; d = pd.to_datetime(dates).dt.normalize(); lab = np.full(len(d), schedule[-1][0], dtype=object)
    for f, last in reversed(schedule[:-1]):
        lab[(d <= pd.Timestamp(last)).to_numpy()] = f
    return lab


def bt_optimize(qbp: np.ndarray, p: np.ndarray, charges_level: np.ndarray, width: float = 0.0) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Production argmax of (quantile_bp + width + charges) x p for each request, solved once per distinct charge level. Verbatim from the lab."""
    c = np.asarray(charges_level, dtype=float); ok = np.isfinite(c)
    ob, op, ou = np.full(len(c), np.nan), np.full(len(c), np.nan), np.full(len(c), np.nan)
    if not ok.any():
        return ob, op, ou
    uc, inv = np.unique(c[ok], return_inverse=True)
    base = qbp + width; step = max(1, BT_MAX_CELLS // max(len(qbp), 1)); best = np.empty(len(uc), dtype=np.int64)
    for s in range(0, len(uc), step):
        best[s:s + step] = np.argmax((base[None, :] + uc[s:s + step, None]) * p[None, :], axis=1)
    bi = best[inv]
    ob[ok], op[ok], ou[ok] = qbp[bi], p[bi], (base[bi] + c[ok]) * p[bi]
    return ob, op, ou


def bt_replay(frame: pd.DataFrame, curves: dict, width: float = 0.0, charges_col: str = 'charges_level') -> pd.DataFrame:
    out = np.full((len(frame), 3), np.nan); ch = frame[charges_col].to_numpy(float)
    groups = pd.DataFrame({'f': frame['pfill_file'].to_numpy(), 'k': frame['pfill_key'].to_numpy()}).groupby(['f', 'k'], sort=False).indices
    for (lab, key), rows in groups.items():
        cur = curves.get(lab, {}).get(key)
        if cur is not None:
            out[rows] = np.column_stack(bt_optimize(cur[0], cur[1], ch[rows], width))
    return pd.DataFrame(out, index=frame.index, columns=['bt_opt_bp', 'bt_pfill', 'bt_util'])


def bt_gate(frame: pd.DataFrame, by: str = 'month') -> pd.DataFrame:
    d_bp = (frame['bt_opt_bp'] - frame['optimalQuantileBp']).abs(); d_pf = (frame['bt_pfill'] - frame['pfill']).abs()
    g = pd.DataFrame({by: frame[by].to_numpy(), 'key_found': frame['bt_opt_bp'].notna().to_numpy(), 'bp_ok': (d_bp <= BT_TOL_BP).to_numpy(), 'pf_ok': (d_pf <= BT_TOL_PF).to_numpy(), 'd_bp': d_bp.to_numpy()})
    g['both_ok'] = g['bp_ok'] & g['pf_ok']
    t = g.groupby(by).agg(requests=('both_ok', 'size'), key_found=('key_found', 'mean'), bp_match=('bp_ok', 'mean'), pfill_match=('pf_ok', 'mean'), both_match=('both_ok', 'mean'), median_abs_d_bp=('d_bp', 'median'))
    t['passes'] = t['both_match'] >= BT_GATE; return t


# ---- the switch to the call-structure pfill keys: first date from which every non-cpn3 key carries a call token
_nc = BT0[~BT0['pfill_key'].str.startswith('cpn3')]
_share = _nc.groupby('date')['pfill_key'].apply(lambda s: float(s.str.contains('call').mean()))
_ok = (_share >= 0.99).astype(int)[::-1].cummin()[::-1].astype(bool)
BT_START = pd.Timestamp(globals().get('BT_START_OVERRIDE') or (_ok[_ok].index.min() if _ok.any() else CFG.first_oos_date))
BT = BT0[BT0['date'] >= BT_START].reset_index(drop=True)
BT['pfill_file'] = bt_file_label(BT['date']); BT['charges_level'] = -(BT['manualcharges'] + BT['liquiditycharge'] + BT['riskcharge']); BT['month'] = BT['date'].dt.to_period('M').astype(str)
BT['week'] = BT['date'].dt.to_period('W').dt.start_time
BT_CURVES = bt_load_pfills(BT_PFILL_DIR, [f for f, _ in BT_PFILL_SCHEDULE])
print(f'replay window {BT_START.date()} .. {BT["date"].max().date()}: {len(BT):,} requests | by pfill file {BT["pfill_file"].value_counts().sort_index().to_dict()}')
_pf_sig = {f: (BT_PFILL_DIR / f'pfills_{f}.json').stat().st_size for f, _ in BT_PFILL_SCHEDULE}
_rep = cached('rfq_replay', lambda: bt_replay(BT, BT_CURVES), deps=[frame_fingerprint(BT, ['signalyield', 'optimalQuantileBp', 'charges_level', 'pfill']), str(BT_START.date()), BT_PFILL_SCHEDULE, _pf_sig], code=[bt_optimize, bt_replay, bt_load_pfills, bt_file_label])
BT[['bt_opt_bp', 'bt_pfill', 'bt_util']] = _rep[['bt_opt_bp', 'bt_pfill', 'bt_util']].to_numpy()
BT['bt_optyield'] = BT['signalyield'] + BT['bt_opt_bp'] / 100.0; BT['adj_yield'] = BT['finalquoteyield'] - BT['optimalyield']
bt_gate_month = bt_gate(BT, 'month'); BT_REPLAY_PASS = bool(bt_gate_month['passes'].all())
print(f'Replay gate (|d optimal concession| <= {BT_TOL_BP} bp and |d pfill| <= {BT_TOL_PF} on >= {BT_GATE:.0%} of requests), by month:'); display(bt_gate_month.round(4))
# ---- v1.0.2: the carry finance charge. Production loads it after the optimizer, so it sits inside adj_yield (final yield - optimal yield), which every requote carries unchanged.
# The check: does the logged carry account for the loading, in which unit, and what else is in it. Nothing is added a second time.
BT_ADJ_TOL = 1e-6   # yield units: equality up to the log's own rounding


def bt_carry_check(frame: pd.DataFrame) -> tuple[pd.Series, dict]:
    adj = frame['adj_yield'].to_numpy(float)
    if 'carry_finance_charge' not in frame:
        return pd.Series(np.nan, index=frame.index), {'present': False}
    cr = pd.to_numeric(frame['carry_finance_charge'], errors='coerce').to_numpy(float); has = np.isfinite(cr) & np.isfinite(adj)
    fits = {'yield': float((np.abs(adj - cr)[has] <= BT_ADJ_TOL).mean()) if has.any() else np.nan, 'bp': float((np.abs(adj - cr / 100.0)[has] <= BT_ADJ_TOL).mean()) if has.any() else np.nan}
    unit = 'bp' if (fits['bp'] > fits['yield']) else 'yield'; cy = cr / 100.0 if unit == 'bp' else cr; other = adj - cy
    aud = {'present': True, 'logged on': float(np.isfinite(cr).mean()), 'unit': unit, 'share of requests where the loading equals the carry': fits[unit], 'fit if read as yield': fits['yield'], 'fit if read as bp': fits['bp'],
           **({'carry-adjusted yield = signal yield + carry': float((np.abs(pd.to_numeric(frame['carry_adjusted_yield'], errors='coerce').to_numpy(float) - frame['signalyield'].to_numpy(float) - cy)[has] <= BT_ADJ_TOL).mean()),
               'carry-adjusted yield = optimal yield + carry': float((np.abs(pd.to_numeric(frame['carry_adjusted_yield'], errors='coerce').to_numpy(float) - frame['optimalyield'].to_numpy(float) - cy)[has] <= BT_ADJ_TOL).mean())} if 'carry_adjusted_yield' in frame else {}),
           'carry median (bp)': float(np.nanmedian(cy) * 100.0), 'carry p90 (bp)': float(np.nanpercentile(cy[np.isfinite(cy)], 90) * 100.0) if np.isfinite(cy).any() else np.nan,
           'loading beyond the carry: share nonzero': float((np.abs(other[has]) > BT_ADJ_TOL).mean()) if has.any() else np.nan, 'loading beyond the carry, median |bp|': float(np.nanmedian(np.abs(other[has])) * 100.0) if has.any() else np.nan}
    return pd.Series(cy, index=frame.index), aud


BT['carry_y'], CARRY_AUDIT = bt_carry_check(BT)
if CARRY_AUDIT['present']:
    print('The carry finance charge against the loading production applied after the optimizer (adj_yield = final - optimal):', {k: (round(v, 4) if isinstance(v, float) else v) for k, v in CARRY_AUDIT.items()})
    _cm = BT.assign(carry_bp=BT['carry_y'] * 100.0, other_bp=(BT['adj_yield'] - BT['carry_y']) * 100.0).groupby('month').agg(**{'carry, median (bp)': ('carry_bp', 'median'), 'carry, mean (bp)': ('carry_bp', 'mean'), 'carry logged': ('carry_bp', lambda s: s.notna().mean()),
                                                                                                                                 'loading = carry': ('other_bp', lambda s: (s.abs() <= BT_ADJ_TOL * 100.0).mean()), 'other loading, mean (bp)': ('other_bp', 'mean')})
    print('... by month:'); display(_cm.round(4))
    if CARRY_AUDIT['share of requests where the loading equals the carry'] < 0.95:
        print('WARNING: the loading after the optimizer is not the carry charge alone on more than 5% of requests; the requotes carry the full logged loading, so whatever else is in it rides along. Say what it is before reading a crossing result.')
else:
    print('carry_finance_charge is not on the RFQ log pull: the loading after the optimizer (adj_yield) is carried as logged, which holds the carry charge if production applied one; re-pull track_rfq to check it')
record('carry', **{k: v for k, v in CARRY_AUDIT.items()})
BT['cover_px'] = pd.to_numeric(BT['cover_price_value'], errors='coerce').fillna(pd.to_numeric(BT['effective_cover_price'], errors='coerce'))
BT['won_cover'] = BT['cover_px'].notna(); BT['won_logged'] = bt_flag(BT['algo_won']); BT['manual'] = np.zeros(len(BT), bool)
for _c in ('manual_takeover', 'is_manual_mode'):
    if _c in BT:
        BT['manual'] |= bt_flag(BT[_c])
BT['print_type'] = BT['msrb_tradetype'].astype('string').str.upper().fillna('none')
record('replay', start=str(BT_START.date()), requests=int(len(BT)), passes=BT_REPLAY_PASS, gate=flat_records(bt_gate_month))
print(f'[5-1] replay {"PASS" if BT_REPLAY_PASS else "FAIL"} | {time.perf_counter() - _r_t0:.0f}s')

# %%
CELL_T('5. The replay: outcomes and the win rule [2]')
from pandas.tseries.holiday import AbstractHolidayCalendar, GoodFriday, USFederalHolidayCalendar  # noqa: E402
BT_PRICING_HOST = 'http://3kmu-r-app-s01:8080'; BT_PRICING_BATCH = 250; BT_PRICING_WORKERS = 4; BT_PRICING_FLUSH = 200
BT_PRICING_DIR = ARTIFACTS / 'pricing_cache_parts'   # this notebook's own answers, immutable shards
BT_PRICING_CACHES_RO = [ROOT / 'artifacts_width_charge' / 'pricing_cache_parts', ROOT / 'artifacts_width_charge' / 'pricing_cache.parquet', ROOT / 'artifacts_ipca_lab' / 'pricing_cache.parquet']   # the earlier notebooks' answers, read only
BT_EPS_BP = 1e-6; BT_GROUPS = ['won, cover', 'won, no cover', 'lost, printed', 'lost, print not winner', 'no print']; BT_WINNABLE = ['won, cover', 'won, no cover', 'lost, printed']


class _BondCalendar(AbstractHolidayCalendar):
    rules = USFederalHolidayCalendar.rules + [GoodFriday]


BT_BDAY = pd.offsets.CustomBusinessDay(calendar=_BondCalendar())


def bt_settle(dates: pd.Series, lag: int = CFG.settle_lag) -> pd.Series:
    d = pd.to_datetime(dates).dt.normalize(); u = pd.Series(pd.DatetimeIndex(d.unique())); return d.map(dict(zip(u, u + BT_BDAY * lag))).dt.strftime('%Y-%m-%d')


def bt_logged_settle(v: pd.Series) -> pd.Series:
    """A logged settle date as a normalised datetime, NaT where missing; integers are read as yyyymmdd or as epoch days / s / ms / us / ns by their magnitude."""
    if pd.api.types.is_numeric_dtype(v) and not pd.api.types.is_bool_dtype(v):
        x = pd.to_numeric(v, errors='coerce'); a = float(x.abs().median()) if x.notna().any() else np.nan
        if 19_000_101 <= a <= 21_001_231:
            v = pd.to_datetime(x.astype('Int64').astype(str), format='%Y%m%d', errors='coerce')
        else:
            v = pd.to_datetime(x, unit='ns' if a > 1e17 else 'us' if a > 1e14 else 'ms' if a > 1e11 else 's' if a > 1e8 else 'D', errors='coerce')
    elif v.dtype == object or str(v.dtype).startswith('string'):
        v = pd.to_datetime(v.astype('string').str.strip(), errors='coerce', format='mixed')
    return to_ns(v).dt.normalize()


class PricingStore:
    """The pricing service's answers by (endpoint, cusip, value, settle), loaded once per kernel: this notebook's own shards first, then the read-only caches of the
    earlier notebooks (the v6 cache and its shards, the lab's cache). Each endpoint is held as a sorted array of 64-bit hashes of (cusip, value rounded to 6 decimals,
    settle) with the price, yield and DV01 beside it, so a lookup is a binary search and not a join on strings. New answers are written as immutable shards in this
    notebook's own directory; nothing is ever written into another notebook's directory. Only answers with a number are kept, so an input the service could not
    price is asked again."""
    COLS = ['endpoint', 'cusip', 'value', 'settle', 'price', 'yield', 'dv01', 'status']; VALS = ['price', 'yield', 'dv01']; COMPACT_AT = 64

    def __init__(self, own_dir: Path, read_only: list[Path]):
        self.dir = Path(own_dir); self.dir.mkdir(parents=True, exist_ok=True); t0 = time.perf_counter(); self.by: dict[str, tuple] = {}; n_files = 0; parts: dict[str, list] = {}
        files = sorted(self.dir.glob('*.parquet'))
        for src in read_only:
            files += sorted(Path(src).glob('*.parquet')) if Path(src).is_dir() else ([Path(src)] if Path(src).exists() else [])
        for p_ in files:
            try:
                f = pd.read_parquet(p_)
            except Exception as exc:  # noqa: BLE001
                print(f'  pricing cache: {p_.name} unreadable ({type(exc).__name__}); skipped'); continue
            if not {'endpoint', 'cusip', 'value', 'settle'} <= set(f.columns):
                print(f'  pricing cache: {p_.name} has no (endpoint, cusip, value, settle) columns; skipped'); continue
            f = f.reindex(columns=self.COLS); n_files += 1
            for ep, g in f.groupby(f['endpoint'].astype(str)):
                k, v = self._pack(g)
                if len(k):
                    parts.setdefault(ep, []).append((k, v))
        for ep, pp in parts.items():
            self._set(ep, np.concatenate([k for k, _ in pp]), np.vstack([v for _, v in pp]))
        own = sorted(self.dir.glob('part_*.parquet')); self._part = (max(int(q.stem.split('_')[1]) for q in own) + 1) if own else 0
        if len(own) > self.COMPACT_AT:            # many small shards slow the next load: rewrite this notebook's own answers as one shard (written under a temporary name, renamed, then the old ones removed)
            f = pd.concat([pd.read_parquet(q) for q in own], ignore_index=True).drop_duplicates(['endpoint', 'cusip', 'value', 'settle'], keep='first'); tmp = self.dir / f'compact.tmp{os.getpid()}'
            f.to_parquet(tmp, index=False); os.replace(tmp, self.dir / f'part_{self._part:05d}.parquet'); self._part += 1
            for q in own:
                q.unlink(missing_ok=True)
        print(f'  pricing cache: {sum(len(k) for k, _ in self.by.values()):,} answers from {n_files} files ({", ".join(f"{ep} {len(k):,}" for ep, (k, _) in self.by.items()) or "empty"}) | {time.perf_counter() - t0:.0f}s')

    @staticmethod
    def key(cusip, value, settle) -> np.ndarray:
        return pd.util.hash_pandas_object(pd.DataFrame({'c': np.asarray(cusip).astype(str), 'v': np.round(np.asarray(value, float), 6) + 0.0, 's': np.asarray(settle).astype(str)}), index=False).to_numpy(np.uint64)

    def _pack(self, g: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        """(keys, values) of the rows of a cache frame that carry a number and are not marked failed."""
        v = g[self.VALS].apply(pd.to_numeric, errors='coerce').to_numpy(float); val = pd.to_numeric(g['value'], errors='coerce').to_numpy(float)
        ok = (g['status'].isna() | (g['status'].astype(str) == 'ok')).to_numpy() & (np.isfinite(v[:, 0]) | np.isfinite(v[:, 1])) & np.isfinite(val)
        return self.key(g['cusip'].to_numpy()[ok], val[ok], g['settle'].to_numpy()[ok]), v[ok]

    def _set(self, ep: str, k: np.ndarray, v: np.ndarray) -> None:
        if ep in self.by:                         # what is already held comes first, so it wins a duplicate
            k = np.concatenate([self.by[ep][0], k]); v = np.vstack([self.by[ep][1], v])
        k, first = np.unique(k, return_index=True); self.by[ep] = (k, v[first])

    def find(self, endpoint: str, req: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        """(hit, values) for the rows of req [cusip, value, settle]: values is (price, yield, dv01), NaN where there is no answer."""
        out = np.full((len(req), 3), np.nan); hit = np.zeros(len(req), bool)
        if endpoint in self.by and len(req):
            K, V = self.by[endpoint]; k = self.key(req['cusip'].to_numpy(), req['value'].to_numpy(), req['settle'].to_numpy()); i = np.minimum(np.searchsorted(K, k), len(K) - 1); hit = K[i] == k; out[hit] = V[i[hit]]
        return hit, out

    def lookup(self, endpoint: str, req: pd.DataFrame) -> pd.DataFrame:
        _, v = self.find(endpoint, req); return req.assign(price=v[:, 0], **{'yield': v[:, 1]}, dv01=v[:, 2])

    def missing(self, endpoint: str, req: pd.DataFrame) -> pd.DataFrame:
        hit, _ = self.find(endpoint, req); return req[~hit]

    def add(self, endpoint: str, rows: pd.DataFrame) -> None:
        g = rows.assign(endpoint=endpoint).reindex(columns=self.COLS)
        for c_ in ['value'] + self.VALS:          # the service sends some numbers as text ('NaN' included): a column of mixed types cannot be written to parquet
            g[c_] = pd.to_numeric(g[c_], errors='coerce').astype(float)
        g['cusip'] = g['cusip'].astype(str); g['settle'] = g['settle'].astype(str); g['status'] = g['status'].astype(str); k, v = self._pack(g)
        if not len(k):
            return
        self._set(endpoint, k, v); ok = (g['status'].astype(str) == 'ok') & (pd.to_numeric(g['price'], errors='coerce').notna() | pd.to_numeric(g['yield'], errors='coerce').notna())
        g[ok].to_parquet(self.dir / f'part_{self._part:05d}.parquet', index=False); self._part += 1


PRICING_STORE: PricingStore | None = None
PRICING_LOG: list[dict] = []   # one entry per call that reached the service: endpoint, new inputs, failed, answered but not priceable, down


def pricing_store() -> PricingStore:
    global PRICING_STORE
    if PRICING_STORE is None:
        PRICING_STORE = PricingStore(BT_PRICING_DIR, BT_PRICING_CACHES_RO)
    return PRICING_STORE


BT_ANSWERED = ('ok', 'missing from response', 'no number in the answer')   # statuses that mean the service answered; anything else is a call that raised


def _bt_num(x) -> float:
    """A number from the service's answer. It sends some as text, 'NaN' included; anything that is not a finite number is NaN."""
    try:
        v = float(x)
    except (TypeError, ValueError):
        return np.nan
    return v if np.isfinite(v) else np.nan


def _bt_post(sess, endpoint: str, chunk: pd.DataFrame) -> list[dict]:
    """One batch (one input per bond). A transport error is retried twice with a 1 s and a 2 s wait; a batch the service rejects is sent again one input at a time."""
    def _call(rows: pd.DataFrame) -> dict:
        r = sess.post(f'{BT_PRICING_HOST}/{endpoint}', json={'pricingInputs': [{'cusip': c, 'inputValue': float(v), 'settleDate': s} for c, v, s in zip(rows['cusip'], rows['value'], rows['settle'])]}, timeout=60)
        r.raise_for_status(); d = r.json()
        if not d.get('pricingStatus'):
            raise RuntimeError(d.get('pricingFailureReason') or 'pricingStatus false')
        return d.get('pricingResponse') or {}
    resp = None
    for wait in (0.0, 1.0, 2.0):
        try:
            if wait:
                time.sleep(wait)
            resp = _call(chunk); break
        except RuntimeError:
            break                                   # the service answered and rejected the batch: go one input at a time
        except Exception:  # noqa: BLE001
            continue                                # transport error: retry
    if resp is None:
        resp = {}
        for _, row in chunk.iterrows():
            try:
                resp.update(_call(row.to_frame().T))
            except Exception as exc:  # noqa: BLE001
                resp[row['cusip']] = {'_error': str(exc)[:200]}
    out = []
    for c, v, s in zip(chunk['cusip'], chunk['value'], chunk['settle']):
        x = resp.get(c, {'_error': 'missing from response'}); px, yl, dv = _bt_num(x.get('price')), _bt_num(x.get('yield')), _bt_num(x.get('dv01'))
        out.append({'endpoint': endpoint, 'cusip': str(c), 'value': float(v), 'settle': str(s), 'price': px, 'yield': yl, 'dv01': dv, 'status': x['_error'] if '_error' in x else ('ok' if (np.isfinite(px) or np.isfinite(yl)) else 'no number in the answer')})
    return out


def bt_pricing(endpoint: str, req: pd.DataFrame, quiet: bool = False) -> pd.DataFrame:
    """price2yield / yield2price for (cusip, value, settle) through the desk's pricing service, answered from the store where it can be. A PRICING_OVERRIDE global (a
    function with the same signature) replaces the service away from the desk's network. 'missing from response' and 'no number in the answer' (the service sends 'NaN' as text) are inputs it answered but cannot price;
    the service counts as down only when every call of the first full batch raised, and that line is printed whatever `quiet` says. BT_PRICING_WORKERS threads share the batches."""
    req = req.assign(cusip=req['cusip'].astype(str), value=pd.to_numeric(req['value'], errors='coerce').round(6), settle=req['settle'].astype(str)).dropna(subset=['value']).drop_duplicates(['cusip', 'value', 'settle'])
    if callable(globals().get('PRICING_OVERRIDE')):
        return globals()['PRICING_OVERRIDE'](endpoint, req)
    store = pricing_store(); todo = store.missing(endpoint, req)
    if len(todo):
        import threading  # noqa: E402
        from concurrent.futures import ThreadPoolExecutor  # noqa: E402
        import requests  # noqa: E402  (the desk's network only)
        t0 = time.perf_counter(); todo = todo.assign(_k=todo.groupby('cusip').cumcount()); _tl = threading.local()
        batches = [g.iloc[s:s + BT_PRICING_BATCH].drop(columns='_k') for _, g in todo.groupby('_k') for s in range(0, len(g), BT_PRICING_BATCH)]   # one input per bond in a call

        def _one(chunk: pd.DataFrame) -> list[dict]:
            if not hasattr(_tl, 'sess'):
                _tl.sess = requests.Session(); _tl.sess.trust_env = False
            return _bt_post(_tl.sess, endpoint, chunk)
        rows = _one(batches[0]); n_new, n_fail, n_miss = len(rows), sum(r['status'] != 'ok' for r in rows), sum(r['status'] in BT_ANSWERED[1:] for r in rows)
        down = rows[0]['status'] if (len(rows) >= BT_PRICING_BATCH and all(r['status'] not in BT_ANSWERED for r in rows)) else None   # not answering: stop after the first full batch, say why
        store.add(endpoint, pd.DataFrame(rows))
        if down is None and len(batches) > 1:
            with ThreadPoolExecutor(BT_PRICING_WORKERS) as pool:
                for s in range(1, len(batches), BT_PRICING_FLUSH):          # a shard is written every BT_PRICING_FLUSH batches, so an interrupted run keeps what it priced
                    rows = [r for out in pool.map(_one, batches[s:s + BT_PRICING_FLUSH]) for r in out]
                    n_new += len(rows); n_fail += sum(r['status'] != 'ok' for r in rows); n_miss += sum(r['status'] in BT_ANSWERED[1:] for r in rows); store.add(endpoint, pd.DataFrame(rows))
        PRICING_LOG.append({'endpoint': endpoint, 'new inputs': n_new, 'failed': n_fail, 'answered but not priceable': n_miss, 'down': down is not None, 'cell': _CELL_STATE['label']})
        if down is not None:
            print(f'  PRICING SERVICE DOWN ({endpoint}): every call of the first batch raised ({down[:120]}); {len(todo) - n_new:,} inputs left unpriced. Rerun when {BT_PRICING_HOST} answers')
        if not quiet or n_new >= 50_000:
            print(f'  pricing service {endpoint}: {n_new:,} new inputs in {time.perf_counter() - t0:.0f}s, {n_fail:,} failed ({n_miss:,} answered but not priceable)')
    return store.lookup(endpoint, req)


# ---- the settle date: production's logged one where it lies between the trade date and T+2 on the bond calendar, T+2 otherwise (the rows outside the window are reported, not dropped)
BT['settle_t2'] = bt_settle(BT['date']); _t2 = pd.to_datetime(BT['settle_t2']); _d0 = BT['date'].dt.normalize()
_sl = bt_logged_settle(BT['settle_date']) if 'settle_date' in BT else pd.Series(pd.NaT, index=BT.index, dtype='datetime64[ns]')
if 'settle_date' in BT:
    print(f'settle_date as logged: dtype {BT["settle_date"].dtype} | non-null {BT["settle_date"].notna().mean():.1%} | read as a date {_sl.notna().mean():.1%} | e.g. {BT["settle_date"].dropna().astype(str).head(3).tolist()}')
_sl_ok = (_sl.notna() & (_sl >= _d0) & (_sl <= _t2)).to_numpy()
BT['settle'] = np.where(_sl_ok, _sl.dt.strftime('%Y-%m-%d'), BT['settle_t2'])
BT['settle_source'] = np.select([_sl.isna().to_numpy(), (_sl < _d0).to_numpy(), (_sl > _t2).to_numpy(), (_sl == _t2).to_numpy()],
                                ['not logged -> T+2', 'logged before the trade date -> T+2', 'logged beyond T+2 -> T+2', 'logged, = T+2'], 'logged, before T+2')
_st_lag = pd.Series(np.busday_count(_d0.to_numpy('datetime64[D]'), pd.to_datetime(BT['settle']).to_numpy('datetime64[D]')))
SETTLE_AUDIT = {'source': BT['settle_source'].value_counts(normalize=True).round(4).to_dict(), 'logged and read as a date': float(_sl.notna().mean()),
                'logged beyond T+2 (sent as T+2)': float((_sl > _t2).mean()), 'weekdays from trade to settle as sent (holidays counted)': _st_lag.value_counts(normalize=True).sort_index().round(4).to_dict()}
print(f'settle date sent to the pricing service: {SETTLE_AUDIT["source"]} | weekdays from trade to settle: {SETTLE_AUDIT["weekdays from trade to settle as sent (holidays counted)"]}')
if 'settle_date' in BT and BT['settle_date'].notna().any() and not _sl.notna().any():
    print('WARNING: settle_date is logged but none of it reads as a date; every request fell back to T+2. Check the format printed above.')
# ---- DV01 per 100 par at the logged quote, one call per (bond, settle) at the bond's median logged yield that day, on every request with an outcome to price (won, or a matched print)
_dv_need = (bt_flag(BT['algo_won']) | pd.to_numeric(BT['msrb_yield'], errors='coerce').notna()).to_numpy()
_dq = BT.loc[_dv_need, ['cusip', 'settle', 'finalquoteyield']].astype({'cusip': str}).groupby(['cusip', 'settle'], as_index=False)['finalquoteyield'].median().rename(columns={'finalquoteyield': 'value'})
_dv = bt_pricing('yield2price', _dq); _dv = _dq.assign(value=_dq['value'].round(6)).merge(_dv[['cusip', 'value', 'settle', 'dv01', 'price']], on=['cusip', 'value', 'settle'], how='left')
_dvj = BT[['cusip', 'settle']].astype({'cusip': str}).merge(_dv[['cusip', 'settle', 'dv01', 'price']], on=['cusip', 'settle'], how='left')
BT['dv01'] = pd.to_numeric(_dvj['dv01'], errors='coerce').to_numpy(); BT['svc_px_at_quote'] = pd.to_numeric(_dvj['price'], errors='coerce').to_numpy()   # DV01 in price points per bp per 100 par
BT['usd_per_bp'] = pd.to_numeric(BT['quantity'], errors='coerce') / 100.0 * BT['dv01']
BT['our_px'] = pd.to_numeric(BT['our_bid_price'], errors='coerce') if 'our_bid_price' in BT else np.nan
BT['msrb_px'] = pd.to_numeric(BT['msrb_price'], errors='coerce') if 'msrb_price' in BT else np.nan


def bt_px_to_yield(frame: pd.DataFrame, px_other: np.ndarray) -> np.ndarray:
    """The yield, in our quote's own convention, at which another price sits: our logged yield + (our logged price - the other price) / DV01. Anchored on production's
    own (yield, price) pair, so a convention gap between the service and production cancels; only the slope comes from the service. NaN where a price or DV01 is missing."""
    yl = frame['finalquoteyield'].to_numpy(float); dv = frame['dv01'].to_numpy(float); px = frame['our_px'].to_numpy(float); ok = np.isfinite(px) & np.isfinite(px_other) & np.isfinite(dv) & (dv > 0)
    return np.where(ok, yl + (px - np.where(ok, px_other, 0.0)) / np.where(ok, dv, 1.0) / 100.0, np.nan)


def bt_thresholds(frame: pd.DataFrame) -> pd.DataFrame:
    """Each request's group and street threshold yield, fixed by the logged outcome and independent of any variant. v1.0.2: read in price space anchored on production's
    logged bid price (the cover's and the print's logged prices through DV01 at our quote); the tape yield is the fallback where a price or DV01 is missing."""
    yl = frame['finalquoteyield'].to_numpy(float); won = frame['won_logged'].to_numpy(bool)
    yc_px = bt_px_to_yield(frame, frame['cover_px'].to_numpy(float)); yc = yc_px                                     # the cover: price-anchored only (its logged value is a price)
    ym_px = bt_px_to_yield(frame, frame['msrb_px'].to_numpy(float)); ym_tape = frame['msrb_yield'].to_numpy(float); ym = np.where(np.isfinite(ym_px), ym_px, ym_tape)
    has_cover = won & np.isfinite(yc); printed = ~won & np.isfinite(ym)
    grp = np.select([has_cover, won, printed & (ym < yl), printed], BT_GROUPS[:4], BT_GROUPS[4]); thr = np.select([has_cover, won, printed & (ym < yl)], [np.maximum(yc, yl), yl, ym], np.nan)
    src = np.select([has_cover, won, printed & np.isfinite(ym_px), printed], ['cover price', 'our quote', 'print price', 'print yield (tape)'], 'none')
    return pd.DataFrame({'group': grp, 'threshold_y': thr, 'threshold_source': src, 'cover_y': yc, 'cover_margin_px': frame['our_px'].to_numpy(float) - frame['cover_px'].to_numpy(float),
                         'print_y_px': ym_px, 'print_gap_bp': 100.0 * (ym_tape - ym_px)}, index=frame.index)


def bt_outcomes(frame: pd.DataFrame, y_final) -> pd.DataFrame:
    y = np.asarray(y_final, dtype=float); grp = frame['group'].to_numpy(); d_bp = 100.0 * (frame['threshold_y'].to_numpy(float) - y)
    win = np.where(grp == 'lost, printed', d_bp > BT_EPS_BP, d_bp >= -BT_EPS_BP) & np.isfinite(d_bp)
    return pd.DataFrame({'group': grp, 'win': win, 'd_bp': d_bp, 'shift_bp': 100.0 * (y - frame['finalquoteyield'].to_numpy(float))}, index=frame.index)


BT = BT.drop(columns=[c for c in ('group', 'threshold_y', 'threshold_source', 'cover_y', 'cover_margin_px', 'print_y_px', 'print_gap_bp') if c in BT.columns]).join(bt_thresholds(BT))
BT['y_vanilla'] = BT['bt_optyield'] + BT['adj_yield']; _ov = bt_outcomes(BT, BT['y_vanilla']); _won_rule = _ov['group'].isin(['won, cover', 'won, no cover'])
BT_VANILLA_PASS = bool((_ov['win'] == _won_rule).all() and (_won_rule == BT['won_logged']).all())
BT['winnable'] = BT['group'].isin(BT_WINNABLE)
# the traded level: for the markouts the tape's own yield of the print (the exits are tape yields); for the price term of a new win the print's price in our quote's convention
BT['y_trade'] = np.where(_won_rule, BT['finalquoteyield'], np.where(BT['group'] == 'lost, printed', BT['msrb_yield'], np.nan))
BT['y_trade_px'] = np.where((BT['group'] == 'lost, printed') & np.isfinite(BT['print_y_px']), BT['print_y_px'], BT['y_trade'])
_sum = _ov.assign(manual=BT['manual']).groupby('group').agg(requests=('win', 'size'), share=('win', lambda s: len(s) / len(_ov)), wins=('win', 'mean'), manual=('manual', 'mean'), d_bp_median=('d_bp', 'median'), d_bp_p90=('d_bp', lambda s: s.quantile(0.9)))
print('The requests by outcome group (d = threshold yield - our final yield in bp: on cover wins the bp left on the table, on lost printed requests the bp short of the print):'); display(_sum.round(3))
print(f'the replayed quote reproduces the logged win / loss on every request: {BT_VANILLA_PASS} | winnable requests {BT["winnable"].mean():.1%} | logged win rate {BT["won_logged"].mean():.2%} | manual requests {BT["manual"].mean():.1%}')
assert BT_REPLAY_PASS and BT_VANILLA_PASS, 'production not reproduced: nothing below is comparable'
# ---- the audits of the price-anchored rule
_cw = (BT['won_cover'] & BT['won_logged']).to_numpy(bool); _mg = BT['cover_margin_px'].to_numpy(float)[_cw]; _cbp = 100.0 * (BT['cover_y'] - BT['finalquoteyield']).to_numpy(float)[_cw]
_clog = pd.to_numeric(BT['cover'], errors='coerce').to_numpy(float)[_cw] if 'cover' in BT else np.full(int(_cw.sum()), np.nan)
COVER_AUDIT = {'wins with a cover price': int(_cw.sum()), 'cover yield found': float(np.isfinite(_cbp).mean()) if _cw.any() else np.nan, 'our price below the cover price': float((_mg < 0).mean()) if _cw.any() else np.nan,
               'bp won by, median': float(np.nanmedian(_cbp)) if np.isfinite(_cbp).any() else np.nan, 'bp won by, p90': float(np.nanpercentile(_cbp[np.isfinite(_cbp)], 90)) if np.isfinite(_cbp).any() else np.nan,
               'bp won by, p99': float(np.nanpercentile(_cbp[np.isfinite(_cbp)], 99)) if np.isfinite(_cbp).any() else np.nan, 'logged cover field = our price - cover price (within 0.001)': float((np.abs(_clog - _mg) <= 1e-3).mean()) if _cw.any() else np.nan}
print('The cover as a yield, from the logged price margin and the service DV01 at our quote (no price-to-yield call):', {k: round(v, 4) if isinstance(v, float) else v for k, v in COVER_AUDIT.items()})
_lp = (~BT['won_logged'] & BT['msrb_yield'].notna()).to_numpy(bool); _yl = BT['finalquoteyield'].to_numpy(float); _ymt = BT['msrb_yield'].to_numpy(float); _ymp = BT['print_y_px'].to_numpy(float)
_both = _lp & np.isfinite(_ymp); _rich_px = _ymp < _yl; _rich_tape = _ymt < _yl
_pa = pd.DataFrame({'call bucket': BT['call_bucket'].astype(str).to_numpy()[_both] if 'call_bucket' in BT else 'all', 'gap': BT['print_gap_bp'].to_numpy(float)[_both], 'disagree': (_rich_px != _rich_tape)[_both]})
PRINT_AUDIT = {'lost requests with a print': int(_lp.sum()), 'read through the print price': float(_both[_lp].mean()) if _lp.any() else np.nan,
               'richer by price but not by tape yield, or the reverse': float(_pa['disagree'].mean()) if len(_pa) else np.nan, 'tape yield - price-anchored yield, median (bp)': float(_pa['gap'].median()) if len(_pa) else np.nan,
               '|gap| <= 0.1 bp': float((_pa['gap'].abs() <= 0.1).mean()) if len(_pa) else np.nan, '|gap| p99 (bp)': float(_pa['gap'].abs().quantile(0.99)) if len(_pa) else np.nan}
print('The matched print as a yield in our quote\'s convention, from its logged price and the service DV01, against the tape yield:', {k: round(v, 4) if isinstance(v, float) else v for k, v in PRINT_AUDIT.items()})
if len(_pa):
    PRINT_BY_CALL = _pa.groupby('call bucket').agg(**{'lost printed': ('gap', 'size'), 'gap median (bp)': ('gap', 'median'), '|gap| <= 0.1 bp': ('gap', lambda s: (s.abs() <= 0.1).mean()), '|gap| p99 (bp)': ('gap', lambda s: s.abs().quantile(0.99)), 'rule disagrees': ('disagree', 'mean')})
    print('... by the logged call bucket (a gap concentrated on callables is a yield-to-worst convention gap between the tape and production):'); display(PRINT_BY_CALL.round(4))
else:
    PRINT_BY_CALL = pd.DataFrame()
_cov_priced = COVER_AUDIT['cover yield found'] if _cw.any() else np.nan
print(f'cover yields found on {_cov_priced:.1%} of the wins with a cover price | thresholds by source: {BT.loc[BT["winnable"], "threshold_source"].value_counts(normalize=True).round(4).to_dict()}')
assert not (np.isfinite(_cov_priced) and _cov_priced < 0.5), ('the cover yields are missing (no DV01 from the pricing service, or no logged bid price): without them every win is scored against our own quote and any '
                                                                 'widening loses it, so the backtest is not meaningful. Rerun when the service answers, or with the lab pricing cache in place')
_dv_cov = float(BT.loc[BT['winnable'], 'usd_per_bp'].notna().mean())
print(f'DV01 priced on {_dv_cov:.1%} of winnable requests; $ per bp of a fill: median {BT.loc[BT["winnable"], "usd_per_bp"].median():.2f}')
if _dv_cov < 0.5:
    print('WARNING: DV01 is missing on most winnable requests, so every dollar and gross-DV01 column below is empty; the bp-per-request columns stand')
_ch_m = BT[BT['winnable']].groupby('month').agg(**{'manual (median bp)': ('manualcharges', 'median'), 'manual (mean bp)': ('manualcharges', 'mean'), 'liquidity (median bp)': ('liquiditycharge', 'median'), 'risk (median bp)': ('riskcharge', 'median'),
                                                   'win rate': ('won_logged', 'mean'), 'concession x* (median bp)': ('optimalQuantileBp', 'median')})
print('The charges production applied, by month (winnable requests), with the win rate and the median optimal concession:'); display(_ch_m.round(3))
fig, ax = plt.subplots(1, 3, figsize=(19, 4.5))
_ch_m[['manual (median bp)', 'liquidity (median bp)', 'risk (median bp)']].plot.bar(ax=ax[0], color=[C_RED, C_BLUE, C_GREEN]); ax[0].set_title('Production\'s charges by month (median bp of yield)', fontsize=10); ax[0].set_xlabel('')
_d = _ov.loc[_ov['group'] == 'won, cover', 'd_bp']; ax[1].hist(_d.clip(0, 30), bins=60, color=C_BLUE); ax[1].axvline(_d.median(), color='k', ls='--', lw=0.8, label=f'median {_d.median():.1f} bp'); ax[1].legend(fontsize=8)
ax[1].set_xlabel('bp left on the table against the cover (clipped at 30)'); ax[1].set_title('Cover wins: how much we won by (price-anchored)', fontsize=10)
_x = BT.loc[BT['winnable'], 'optimalQuantileBp']; ax[2].hist(_x.clip(-10, 40), bins=50, color=C_GREEN); ax[2].set_xlabel('optimal concession x* (bp above the model mid)'); ax[2].set_title('The concession production chose, winnable requests', fontsize=10)
savefig('05_requests')
record('replay', vanilla_pass=BT_VANILLA_PASS, settle=SETTLE_AUDIT, cover=COVER_AUDIT, print_rule=PRINT_AUDIT, print_by_call=flat_records(PRINT_BY_CALL) if len(PRINT_BY_CALL) else [], dv01_coverage=_dv_cov, groups=flat_records(_sum), charges_by_month=flat_records(_ch_m))
print(f'[5-2] {time.perf_counter() - _r_t0:.0f}s')

# %% [markdown]
# ## 6. What a win is worth: the exits and the realised round trips
#
# A win is valued at the level it traded plus the move to an exit: `P&L = 100 (y_quote - y_trade) + M`, with the markout `M = 100 (y_trade - y_exit)`
# a property of the request (the same for every quoting policy), so a policy's P&L differs from production's only through which requests it wins and
# at what price. Three exits, all fixed before scoring, none of them a model fitted to the policy:
#
# - **the comparable-bond exit (the exit of record here)**: the bond's last evaluated close before the request is the anchor; the exit level is the
#   median deviation from their own anchors of the P prints (customer sells to a dealer, the side the desk exits on) of the bonds in the same bucket
#   of coupon bin x call structure x rating group x tenor bucket over the next five business days. It exists on most winnable requests and does not
#   need the bond to print. In the lab it was the circularity guard beside the IPCA-peer exit; the two agree to within a bp of MAE against the own print;
# - **the own other-side print**: the bond's own last print on the other side of the trade within five business days (the lab's Section 14 exit;
#   carries the bid-offer, exists on fewer requests);
# - **the common markout**: a new win is valued at the day's median markout over the winnable requests, not at its own, so a policy that merely
#   picks up fills with lucky exits gets no credit.
#
# And the **realised round trip from WFTrade**: production's wins matched to the desk's AM60 buy lots, consumed first-in first-out by the later sales,
# `100 (buy yield - sale yield)`. It is the one exit that is a real trade; it exists only where the desk sold, and only for production's own fills, so it
# validates the modeled exits rather than scoring the variants.

# %%
CELL_T('6. Exits: the print tape, the other-side exit, DV01 [1]')
_e_t0 = time.perf_counter()
BT_H_RECORD = CFG.h_record; BT_EXIT_TYPES = {'P': 'customer sells to a dealer', 'D': 'inter-dealer', 'S': 'customer buys from a dealer'}; BT_EXIT_SIDES = {'P': ('S', 'D'), 'S': ('P', 'D'), 'D': ('P', 'S')}


def bt_tape(raw: pd.DataFrame) -> pd.DataFrame:
    t = pd.DataFrame({'cusip': raw['cusip'].astype(str).str.strip(), 'ts': to_ns(raw['tradetime']), 'type': raw['tradetype'].astype(str).str.upper().str[0], 'y': pd.to_numeric(raw['yield'], errors='coerce')}).dropna()
    t = t[t['type'].isin(list(BT_EXIT_TYPES))]; day = t['ts'].dt.normalize(); med = t.groupby(day)['y'].transform('median'); mad = (t['y'] - med).abs().groupby(day).transform('median')
    keep = (t['y'] - med).abs() <= CFG.yield_mad_k * mad
    return t[keep].sort_values('ts').reset_index(drop=True)


def bt_exits(frame: pd.DataFrame, tape: pd.DataFrame, horizons=(BT_H_RECORD,), types=tuple(BT_EXIT_TYPES)) -> pd.DataFrame:
    """Per request, horizon and print type: the yield and time of the bond's last print of that type after max(request time, matched trade time) and up to the end of the h-th business day."""
    q = pd.DataFrame({'_i': np.arange(len(frame)), 'cusip': frame['cusip'].astype(str).to_numpy(), 'start': np.maximum(to_ns(frame['rfq_received_time']).fillna(frame['date']).to_numpy(), to_ns(frame['msrb_tradetime']).fillna(pd.Timestamp(0)).to_numpy())})
    d = pd.to_datetime(frame['date']).dt.normalize().to_numpy(); out = {}
    for h in horizons:
        q['cut'] = (pd.DatetimeIndex(d) + BT_BDAY * (h - 1) + pd.Timedelta(days=1)).astype('datetime64[ns]'); qs = q.sort_values('cut')
        for tp in types:
            j = pd.merge_asof(qs, tape.loc[tape['type'] == tp, ['cusip', 'ts', 'y']], left_on='cut', right_on='ts', by='cusip', direction='backward', allow_exact_matches=False)
            ok = (j['ts'] > j['start']).to_numpy(); ii = j['_i'].to_numpy(); y_, t_ = np.full(len(frame), np.nan), np.full(len(frame), np.datetime64('NaT'), dtype='datetime64[ns]')
            y_[ii[ok]] = j['y'].to_numpy(float)[ok]; t_[ii[ok]] = j['ts'].to_numpy()[ok]; out[f'yx_{h}_{tp}'] = y_; out[f'tx_{h}_{tp}'] = t_
    return pd.DataFrame(out, index=frame.index)


def bt_side_exit(frame: pd.DataFrame, h: int) -> tuple[np.ndarray, np.ndarray]:
    tps = list(BT_EXIT_TYPES); tt = frame['print_type'].astype(str).to_numpy()
    Y = np.column_stack([frame[f'yx_{h}_{tp}'].to_numpy(float) for tp in tps]); T = np.column_stack([frame[f'tx_{h}_{tp}'].to_numpy('datetime64[ns]') for tp in tps])
    ok = ~np.isnat(T) & np.column_stack([np.isin(tt, [t for t, s in BT_EXIT_SIDES.items() if tp in s]) for tp in tps])
    j = np.where(ok, T.astype('int64'), np.iinfo(np.int64).min).argmax(axis=1); has = ok.any(axis=1); r = np.arange(len(frame))
    return np.where(has, Y[r, j], np.nan), np.where(has, np.array(tps)[j], 'none')


BT_TAPE = bt_tape(msrb_raw)
_ex = cached('rfq_exits', lambda: bt_exits(BT, BT_TAPE), deps=[frame_fingerprint(BT[['finalquoteyield', 'msrb_yield', 'date']]), len(BT_TAPE), float(BT_TAPE['y'].sum())], code=[bt_exits, bt_tape], cfg=('h_record', 'yield_mad_k'))
BT = BT.drop(columns=[c for c in _ex.columns if c in BT.columns]).join(_ex.set_index(BT.index))
BT['yx_X'], BT['xtype'] = bt_side_exit(BT, BT_H_RECORD); BT['M_other'] = 100.0 * (BT['y_trade'] - BT['yx_X'])   # the markouts use the tape's own yields (DV01 and the price-anchored thresholds are Section 5)
print(f'print tape {len(BT_TAPE):,} prints | own other-side exit within {BT_H_RECORD} business days on {BT.loc[BT["winnable"], "M_other"].notna().mean():.1%} of winnable requests | {time.perf_counter() - _e_t0:.0f}s')

# %%
CELL_T('6. Exits: the comparable-bond exit of record, the common markout [2]')
_e2_t0 = time.perf_counter()
EX_MIN_PRINTS, EX_DEV_CLIP = 3, 300.0; EX_BINS = np.arange(-EX_DEV_CLIP, EX_DEV_CLIP + 1.0, 1.0); EX_NBIN = len(EX_BINS) - 1
_TEN_EDGES, _TEN_LABELS = [0, 1.5, 2.5, 3.5, 4.5, 7.5, 9.5, 15.5, 20.5, np.inf], ['1y', '2y', '3y', '4y', '5-7y', '8-9y', '10-15y', '16-20y', '21y+']
N = len(BT); _pb_days = pd.DatetimeIndex(sorted(set(pd.bdate_range(BT_START, BT['date'].max() + pd.Timedelta(days=30), freq=BT_BDAY)) | set(BT['date'].dt.normalize().unique()))); _pb_nd = len(_pb_days)   # the desk's business days, plus any request date the calendar missed
_pb_di = _pb_days.get_indexer(BT['date'].dt.normalize()); assert (_pb_di >= 0).all(), 'request dates outside the business-day index'


def last_row_before(dates: np.ndarray, cusips: np.ndarray, source: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    """Per (date, cusip), the source's last row for the cusip strictly before the date (NaN where none)."""
    cols = [c for c in cols if c in source.columns]; s = source[['cusip', 'date'] + cols].copy(); s['cusip'] = s['cusip'].astype(str); s['date'] = to_ns(s['date']).dt.normalize()
    s = s.dropna(subset=['date']).sort_values('date', kind='stable')
    q = pd.DataFrame({'cusip': np.asarray(cusips).astype(str), 'date': to_ns(pd.Series(dates)).to_numpy(), '_i': np.arange(len(cusips))}).sort_values('date', kind='stable')
    j = pd.merge_asof(q, s, on='date', by='cusip', direction='backward', allow_exact_matches=False)
    return j.sort_values('_i').drop(columns=['_i', 'cusip', 'date']).reset_index(drop=True)


def ex_rating_group(score: np.ndarray) -> np.ndarray:
    s = np.asarray(score, float); return np.where(s >= 21, 'AAAs', np.where(s >= 18, 'AAs', np.where(s >= 15, 'As', np.where(np.isfinite(s), 'BBBs', 'NR'))))


def ex_coupon_bin(cpn: np.ndarray) -> np.ndarray:
    c = np.asarray(cpn, float); return np.where(c < 4, 'cpn3', np.where(c < 5, 'cpn4', np.where(np.isfinite(c), 'cpn5', 'cpnNA')))


def ex_call_structure(is_call: np.ndarray, call_date, mat_date, cpn: np.ndarray, yld: np.ndarray, date) -> np.ndarray:
    ptc = np.asarray(is_call, bool) & pd.notna(call_date).to_numpy() & (pd.to_datetime(call_date) > pd.to_datetime(date)).to_numpy() & (np.nan_to_num(np.asarray(cpn, float), nan=-1.0) > np.asarray(yld, float))
    ext = ((pd.to_datetime(mat_date) - pd.to_datetime(call_date)).dt.days / 365.25).to_numpy(float); ptc = ptc & (np.nan_to_num(ext) > 0.5)
    return np.where(ptc, 'priced-to-call', np.where(np.asarray(is_call, bool), 'callable, to maturity', 'bullet'))


def ex_tenor_bucket(years: np.ndarray) -> np.ndarray:
    return pd.cut(pd.Series(np.asarray(years, float)), _TEN_EDGES, labels=_TEN_LABELS).astype(str).replace('nan', 'NA').to_numpy()


def _chars_of(req: pd.DataFrame, dates: pd.Series, anchor: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """(coupon bin, call structure, rating group, years to maturity) of bonds from their last panel row before the date."""
    mat = pd.to_datetime(pd.to_numeric(req['maturity'], errors='coerce'), unit='ms', errors='coerce')
    if mat.isna().mean() > 0.5:
        mat = pd.to_datetime(req['maturity'], errors='coerce')
    call = pd.to_datetime(req['nxt_call_dt'], errors='coerce'); is_call = req['callable'].astype('string').str.upper().isin(['Y', 'YES', 'TRUE', '1']).fillna(False).to_numpy(bool); cpn = pd.to_numeric(req['cpn'], errors='coerce').to_numpy(float)
    score = clean_rating(req['final_comp_rating']).fillna(clean_rating(req['comp_rating'])).map(RATING_SCALE).astype(float).to_numpy() if 'final_comp_rating' in req else np.full(len(req), np.nan)
    return ex_coupon_bin(cpn), ex_call_structure(is_call, call, mat, cpn, anchor, dates), ex_rating_group(score), ((mat - pd.to_datetime(dates).reset_index(drop=True)).dt.days / 365.25).to_numpy(float)


_rp_cols = ['closing_yield', 'maturity', 'cpn', 'callable', 'nxt_call_dt', 'final_comp_rating', 'comp_rating', 'modified_duration_lag1']
_ex_req = last_row_before(BT['date'].to_numpy('datetime64[ns]'), BT['cusip'].astype(str).to_numpy(), raw_panel, _rp_cols)
BT_ANCHOR = pd.to_numeric(_ex_req['closing_yield'], errors='coerce').to_numpy(float)
_tape = BT_TAPE[BT_TAPE['type'].isin(['P', 'D'])].reset_index(drop=True); _tape['date'] = _tape['ts'].dt.normalize().astype('datetime64[ns]')
_tp_req = last_row_before(_tape['date'].to_numpy('datetime64[ns]'), _tape['cusip'].astype(str).to_numpy(), raw_panel, _rp_cols)
_tape['anchor'] = pd.to_numeric(_tp_req['closing_yield'], errors='coerce').to_numpy(float); _tape['dev'] = 100.0 * (_tape['y'].to_numpy(float) - _tape['anchor'].to_numpy(float))
_tape['di'] = _pb_days.searchsorted(_tape['date'].to_numpy('datetime64[ns]'), side='left')
_tp_keep = (np.isfinite(_tape['dev']) & (_tape['dev'].abs() <= EX_DEV_CLIP) & (_tape['di'] < _pb_nd)).to_numpy() & (np.asarray(_pb_days)[np.minimum(_tape['di'].to_numpy(), _pb_nd - 1)] == _tape['date'].to_numpy())
_tape = _tape[_tp_keep].reset_index(drop=True); _tp_req = _tp_req[_tp_keep].reset_index(drop=True)
_tp_cb, _tp_cs, _tp_rg, _tp_yrs = _chars_of(_tp_req, _tape['date'], _tape['anchor'].to_numpy())
_tape['bucket'] = np.char.add(np.char.add(np.char.add(_tp_cb.astype(str), '|' + _tp_cs.astype(str)), '|' + _tp_rg.astype(str)), '|' + ex_tenor_bucket(_tp_yrs).astype(str))
_rq_cb0, _rq_cs, _rq_rg0, _rq_yrs = _chars_of(_ex_req, BT['date'], BT_ANCHOR)
_rq_cb = BT['pfill_key'].astype(str).str.extract(r'^(cpn\d)')[0].fillna(pd.Series(_rq_cb0, index=BT.index)).to_numpy(str)
_rq_rg = np.where(clean_rating(BT['final_comp_rating']).notna(), ex_rating_group(clean_rating(BT['final_comp_rating']).map(RATING_SCALE).astype(float).to_numpy()), _rq_rg0)
_rq_tb = np.where(BT['tenor_bucket'].notna(), BT['tenor_bucket'].astype(str).to_numpy(), ex_tenor_bucket(_rq_yrs))
BT_BUCKET = np.char.add(np.char.add(np.char.add(_rq_cb.astype(str), '|' + _rq_cs.astype(str)), '|' + _rq_rg.astype(str)), '|' + _rq_tb.astype(str))
BT['call_structure'] = _rq_cs; BT['mod_duration'] = pd.to_numeric(_ex_req['modified_duration_lag1'], errors='coerce').to_numpy(float)
_bk_ids, _bk_names = pd.factorize(np.concatenate([_tape['bucket'].to_numpy(), BT_BUCKET])); _tape['bk'] = _bk_ids[:len(_tape)]; _rq_bk = _bk_ids[len(_tape):]


def ex_bucket_levels(tape: pd.DataFrame, rq_bk: np.ndarray, rq_di: np.ndarray, h: int, side: str) -> tuple[np.ndarray, np.ndarray]:
    """Median deviation of the bucket's prints of one side in (t, t + h business days], and the print count, by cumulative 1-bp histograms per bucket and day."""
    t = tape[tape['type'] == side]; b = np.clip(np.digitize(t['dev'].to_numpy(float), EX_BINS) - 1, 0, EX_NBIN - 1)
    H = np.zeros((len(_bk_names), _pb_nd + 1, EX_NBIN), dtype=np.int32); np.add.at(H, (t['bk'].to_numpy(), t['di'].to_numpy() + 1, b), 1); H = H.cumsum(1)
    lvl, cnt = np.full(len(rq_bk), np.nan), np.zeros(len(rq_bk)); lo, hi = rq_di + 1, np.minimum(rq_di + h, _pb_nd - 1) + 1; ok = (rq_bk >= 0) & (lo <= _pb_nd - 1)
    for s in range(0, len(rq_bk), 100_000):
        r = np.flatnonzero(ok[s:s + 100_000]) + s
        if not len(r):
            continue
        W = H[rq_bk[r], hi[r]] - H[rq_bk[r], lo[r]]; n = W.sum(1); C = W.cumsum(1); med = np.argmax(C >= np.ceil(n / 2.0)[:, None], axis=1)
        lvl[r] = np.where(n >= EX_MIN_PRINTS, EX_BINS[med] + 0.5, np.nan); cnt[r] = n
    return lvl, cnt


_lvl_P, _cnt_P = ex_bucket_levels(_tape, _rq_bk, _pb_di, BT_H_RECORD, 'P')
BT['M_rec'] = 100.0 * (BT['y_trade'].to_numpy(float) - BT_ANCHOR) - _lvl_P                      # the exit of record: comparable-bond, mark-to-P, h = 5
_winable = BT['winnable'].to_numpy(bool)
BT['M_common'] = pd.Series(np.where(_winable, BT['M_rec'], np.nan)).groupby(BT['date'].to_numpy()).transform('median').to_numpy(float)   # the day's common markout
print(f'anchors on {np.isfinite(BT_ANCHOR[_winable]).mean():.1%} of winnable requests | {len(_bk_names):,} buckets | the exit of record exists on {BT.loc[_winable, "M_rec"].notna().mean():.1%} of winnable requests, '
      f'the own other-side exit on {BT.loc[_winable, "M_other"].notna().mean():.1%}')
_own = bt_exits(BT, BT_TAPE, horizons=(10,), types=('P',)); _own_dev = 100.0 * (_own['yx_10_P'].to_numpy(float) - BT_ANCHOR)
_vb = _winable & np.isfinite(BT_ANCHOR) & np.isfinite(_lvl_P) & np.isfinite(_own_dev) & (np.abs(_own_dev) <= EX_DEV_CLIP)
_e_ = _lvl_P[_vb] - _own_dev[_vb]
print(f'validation of the exit of record against the bond\'s own P print within 10 business days ({_vb.sum():,} winnable requests): bias {_e_.mean():+.2f} bp, MAE {np.abs(_e_).mean():.2f} bp, '
      f'slope {np.polyfit(_lvl_P[_vb], _own_dev[_vb], 1)[0]:.2f}, corr {np.corrcoef(_lvl_P[_vb], _own_dev[_vb])[0, 1]:.2f}')
_mk = BT[_winable].groupby('month').agg(**{'exit of record coverage': ('M_rec', lambda s: s.notna().mean()), 'markout of record, mean (bp)': ('M_rec', 'mean'), 'common markout, mean (bp)': ('M_common', 'mean'), 'other-side exit, mean (bp)': ('M_other', 'mean')})
print('Markouts by month on winnable requests, M = 100 (y_trade - y_exit), positive = the bond richened after the trade:'); display(_mk.round(3))
record('exits', record='comparable-bond bucket, mark-to-P, h = 5', coverage_record=float(BT.loc[_winable, 'M_rec'].notna().mean()), coverage_other=float(BT.loc[_winable, 'M_other'].notna().mean()), validation_mae=float(np.abs(_e_).mean()), by_month=flat_records(_mk))
print(f'[6-2] {time.perf_counter() - _e2_t0:.0f}s')

# %%
CELL_T('6. The realised round trips from WFTrade [3]')
_w_t0 = time.perf_counter()
RT_PAR_TOL = 0.25
_wf = WF_BOOK.copy()
for c_ in ('trade_number', 'cusip', 'side', 'amount', 'price', 'exec_date_ny'):
    assert c_ in _wf.columns, f'WF_BOOK lacks {c_}'
_wf['yield'] = pd.to_numeric(_wf['yield'], errors='coerce') if 'yield' in _wf else np.nan
_wf['uncovered_par'] = pd.to_numeric(_wf['uncovered_par'], errors='coerce').fillna(0.0) if 'uncovered_par' in _wf else 0.0
_wf['par_eff'] = np.where(_wf['side'].eq('ASK'), _wf['amount'] - _wf['uncovered_par'], _wf['amount'])
_wf['ts'] = to_ns(_wf['execution_timestamp']) if 'execution_timestamp' in _wf else _wf['date']
_wf = _wf.sort_values(['cusip', 'ts', 'trade_number'], kind='stable').reset_index(drop=True)


def wf_fifo_pairs(f: pd.DataFrame) -> pd.DataFrame:
    """(buy trade, sale trade, par) consumption pairs, first-in first-out within each CUSIP in execution order."""
    rows = []; side = f['side'].to_numpy(); par = f['par_eff'].to_numpy(float); tn = f['trade_number'].to_numpy(); cus = f['cusip'].to_numpy()
    start = np.r_[0, np.flatnonzero(cus[1:] != cus[:-1]) + 1, len(f)]
    for a, b in zip(start[:-1], start[1:]):
        q = []
        for i in range(a, b):
            if side[i] == 'BID':
                if par[i] > 0:
                    q.append([tn[i], par[i]])
            else:
                rem = par[i]
                while rem > 1e-9 and q:
                    take = min(rem, q[0][1]); rows.append((q[0][0], tn[i], take)); q[0][1] -= take; rem -= take
                    if q[0][1] <= 1e-9:
                        q.pop(0)
    return pd.DataFrame(rows, columns=['buy_trade', 'sale_trade', 'par'])


WF_PAIRS = wf_fifo_pairs(_wf); _buys = _wf[_wf['side'].eq('BID')].set_index('trade_number'); _sales = _wf[_wf['side'].eq('ASK')].set_index('trade_number')
_pp = WF_PAIRS.join(_sales[['date', 'price', 'yield']].rename(columns={'date': 'sale_date', 'price': 'sale_price', 'yield': 'sale_yield'}), on='sale_trade').join(_buys[['date']].rename(columns={'date': 'buy_date'}), on='buy_trade')
_pp['hold_bdays'] = np.busday_count(_pp['buy_date'].to_numpy('datetime64[D]'), _pp['sale_date'].to_numpy('datetime64[D]')); _w = _pp['par']
_agg = _pp.assign(wp=_w * _pp['sale_price'], wy=_w * _pp['sale_yield'], wh=_w * _pp['hold_bdays'], wy_n=_w * np.isfinite(_pp['sale_yield'])).groupby('buy_trade').agg(sold_par=('par', 'sum'), wp=('wp', 'sum'), wy=('wy', 'sum'), wh=('wh', 'sum'), wy_n=('wy_n', 'sum'))
WF_LOTS = _buys[['cusip', 'date', 'amount', 'par_eff', 'price', 'yield']].rename(columns={'date': 'buy_date', 'price': 'buy_price', 'yield': 'buy_yield'}).join(_agg, how='left')
WF_LOTS['sold_par'] = WF_LOTS['sold_par'].fillna(0.0); _sp = WF_LOTS['sold_par'].where(WF_LOTS['sold_par'] > 0)
WF_LOTS['exit_price'] = WF_LOTS['wp'] / _sp; WF_LOTS['exit_yield'] = WF_LOTS['wy'] / WF_LOTS['wy_n'].where(WF_LOTS['wy_n'] > 0); WF_LOTS['hold_bdays'] = WF_LOTS['wh'] / _sp
WF_LOTS['roundtrip_bp'] = 100.0 * (WF_LOTS['buy_yield'] - WF_LOTS['exit_yield']); WF_LOTS['roundtrip_pts'] = WF_LOTS['exit_price'] - WF_LOTS['buy_price']
WF_LOTS = WF_LOTS.drop(columns=['wp', 'wy', 'wh', 'wy_n']).reset_index().rename(columns={'trade_number': 'buy_trade'})


def _mutual(c: pd.DataFrame, score: str, a: str, b: str) -> pd.DataFrame:
    c = c.sort_values([score, a, b], kind='stable'); return c[c.groupby(a)[score].rank(method='first').eq(1) & c.groupby(b)[score].rank(method='first').eq(1)]


def match_wins_to_fills(a: pd.DataFrame, b: pd.DataFrame, a_id: str, b_id: str) -> pd.DataFrame:
    """One to one, wins a [a_id, cusip, date, par] to fills b [b_id, cusip, date, par]: same date and exact par, then the same date and the nearest par within RT_PAR_TOL, then exact par on an adjacent business day."""
    a, b = a.dropna(subset=['par']).copy(), b.dropna(subset=['par']).copy(); a['k'] = a.groupby(['cusip', 'date', 'par']).cumcount(); b['k'] = b.groupby(['cusip', 'date', 'par']).cumcount()
    m = [a.merge(b, on=['cusip', 'date', 'par', 'k'])[[a_id, b_id]].assign(tier='same date, exact par')]; done = pd.concat(m)
    c = a[~a[a_id].isin(done[a_id])].drop(columns='k').merge(b[~b[b_id].isin(done[b_id])].drop(columns='k'), on=['cusip', 'date'], suffixes=('', '_wf')); c['gap'] = (c['par_wf'] / c['par'] - 1.0).abs()
    m.append(_mutual(c[c['gap'] <= RT_PAR_TOL], 'gap', a_id, b_id)[[a_id, b_id]].assign(tier=f'same date, par within {RT_PAR_TOL:.0%}')); done = pd.concat(m)
    c = a[~a[a_id].isin(done[a_id])].drop(columns='k').merge(b[~b[b_id].isin(done[b_id])].drop(columns='k'), on=['cusip', 'par'], suffixes=('', '_wf'))
    c['bd'] = np.abs(np.busday_count(c['date'].to_numpy('datetime64[D]'), c['date_wf'].to_numpy('datetime64[D]')))
    m.append(_mutual(c[c['bd'] == 1], 'bd', a_id, b_id)[[a_id, b_id]].assign(tier='adjacent business day, exact par'))
    return pd.concat(m, ignore_index=True)


_rq = BT.loc[BT['won_logged'], ['cusip', 'date', 'quantity', 'finalquoteyield']].reset_index(names='bt_row'); _rq['cusip'] = _rq['cusip'].astype(str); _rq['date'] = to_ns(_rq['date']).dt.normalize(); _rq['par'] = pd.to_numeric(_rq['quantity'], errors='coerce').round(0)
_bl = WF_LOTS[['buy_trade', 'cusip', 'buy_date', 'amount']].rename(columns={'buy_date': 'date', 'amount': 'par'}); _bl['date'] = to_ns(_bl['date']).dt.normalize(); _bl['cusip'] = _bl['cusip'].astype(str); _bl['par'] = _bl['par'].round(0)
WF_MATCH = match_wins_to_fills(_rq[['bt_row', 'cusip', 'date', 'par']], _bl, 'bt_row', 'buy_trade').merge(WF_LOTS, on='buy_trade', how='left').merge(_rq[['bt_row', 'finalquoteyield']], on='bt_row')
_real_bp = np.full(N, np.nan); _rs = WF_MATCH[(WF_MATCH['sold_par'] > 0) & np.isfinite(WF_MATCH['roundtrip_bp'])]; _real_bp[_rs['bt_row'].to_numpy(int)] = _rs['roundtrip_bp'].to_numpy(float); BT['M_real'] = _real_bp
_hold = _rs['hold_bdays'].to_numpy(float); _hold_wmed = float(np.interp(0.5, np.cumsum(_rs.sort_values('hold_bdays')['sold_par']) / _rs['sold_par'].sum(), _rs.sort_values('hold_bdays')['hold_bdays'])) if len(_rs) else np.nan
print(f'AM60 buy lots {len(WF_LOTS):,}, closed in part or full {(WF_LOTS["sold_par"] > 0).mean():.1%} | won requests matched to a buy lot {len(WF_MATCH):,} of {len(_rq):,} ({WF_MATCH["tier"].value_counts().to_dict()}) | '
      f'realised round trips on {len(_rs):,} requests: mean {_rs["roundtrip_bp"].mean():+.1f} bp, par-weighted median holding {_hold_wmed:.1f} business days (the exits use h = {BT_H_RECORD})')
# ---- the modeled exits against the realised sale, on the same fills
_vrows = []
for nm, M in (('exit of record (comparable-bond, mark-to-P)', BT['M_rec'].to_numpy(float)), ('own other-side print', BT['M_other'].to_numpy(float)), ('common markout (day median)', BT['M_common'].to_numpy(float))):
    ok = np.isfinite(M) & np.isfinite(_real_bp)
    for seg, msk in (('all closed lots', ok), ('held <= 5 days', ok & np.isin(np.arange(N), _rs.loc[_rs['hold_bdays'] <= 5, 'bt_row'].astype(int)))):
        if msk.sum() < 30:
            continue
        e = M[msk] - _real_bp[msk]
        _vrows.append({'estimator': nm, 'fills': seg, 'n': int(msk.sum()), 'coverage of matched': float(ok[np.isfinite(_real_bp)].mean()), 'bias (bp)': float(e.mean()), 'MAE (bp)': float(np.abs(e).mean()), 'corr': float(np.corrcoef(M[msk], _real_bp[msk])[0, 1]), 'slope': float(np.polyfit(M[msk], _real_bp[msk], 1)[0])})
EXIT_VAL = pd.DataFrame(_vrows).set_index(['estimator', 'fills'])
print('The modeled exits against the realised round trip of production\'s own fills (target = 100 (buy yield - sale yield)); the comparable-bond exit should track the sale, not match the resale markup:'); display(EXIT_VAL.round(3))
fig, ax = plt.subplots(1, 3, figsize=(19, 5))
if len(_rs):
    ax[0].hist(np.clip(_hold, 0, 120), bins=60, weights=_rs['sold_par'] / 1e6, color=C_BLUE); ax[0].axvline(BT_H_RECORD, color='k', ls='--', lw=0.8, label=f'exit horizon ({BT_H_RECORD})'); ax[0].axvline(_hold_wmed, color=C_RED, lw=1.0, label=f'par-weighted median ({_hold_wmed:.0f})')
    ax[0].legend(fontsize=8); ax[0].set_xlabel('holding time, business days (clipped at 120)'); ax[0].set_ylabel('sold par ($mm)'); ax[0].set_title('How long the desk held production\'s fills', fontsize=10)
    _ok = np.isfinite(BT['M_rec'].to_numpy(float)) & np.isfinite(_real_bp); _s = RNG.choice(np.flatnonzero(_ok), min(15000, int(_ok.sum())), replace=False) if _ok.any() else np.zeros(0, int)
    ax[1].scatter(BT['M_rec'].to_numpy(float)[_s], _real_bp[_s], s=4, alpha=0.3, color=C_GREEN); ax[1].plot([-60, 60], [-60, 60], 'k--', lw=0.8); ax[1].set_xlim(-80, 80); ax[1].set_ylim(-120, 120)
    ax[1].set_xlabel('exit of record: modeled markout (bp)'); ax[1].set_ylabel('realised round trip (bp)'); ax[1].set_title('The modeled exit against the real sale, same fills', fontsize=10)
    _bym = _rs.assign(month=_rs['buy_date'].dt.to_period('M').astype(str)).groupby('month')['roundtrip_bp'].agg(['mean', 'median'])
    _mrec = pd.Series(BT['M_rec'].to_numpy(float)[_rs['bt_row'].astype(int)]).groupby(_rs['buy_date'].dt.to_period('M').astype(str).to_numpy()).mean()
    ax[2].plot(_bym.index, _bym['mean'], 'o-', color=C_BLUE, label='realised round trip, mean'); ax[2].plot(_bym.index, _bym['median'], 's--', color=C_BLUE, alpha=0.6, label='realised, median')
    ax[2].plot(_mrec.index, _mrec.to_numpy(), 'o-', color=C_GREEN, label='exit of record on the same fills, mean'); ax[2].axhline(0, color='k', lw=0.5); ax[2].legend(fontsize=8); ax[2].set_title('By buy month (bp)', fontsize=10); ax[2].tick_params(axis='x', labelsize=8)
savefig('06_exits')
record('realised', lots=int(len(WF_LOTS)), matched=int(len(WF_MATCH)), closed=int(len(_rs)), hold_wmedian=_hold_wmed, validation=flat_records(EXIT_VAL), seconds=time.perf_counter() - _w_t0)
print(f'[6-3] {time.perf_counter() - _w_t0:.0f}s')

# %% [markdown]
# ## 7. Replay against the desk: the replay's wins are the WFTrade fills; inventory and the book's P&L
#
# The replay is built from the RFQ log. The desk's inventory is built from WFTrade. If the two disagree, every statement about the book made from the
# replay is suspect, so this section ties them: every replay win (the logged `algo_won` of the request frame, reproduced bit for bit in Section 5)
# is matched one to one to the lifecycle-resolved AM60 BID fills of WFTrade, same CUSIP, New York date and par first, then the same date with the
# nearest par within 25 percent, then exact par on an adjacent business day; read both ways, by month and by trade type; the fill's yield against the
# replay's final quote yield on the matched pairs. Then inventory: the par the replay says the desk bought on each day and in each CUSIP against the par
# WFTrade says it bought, and the end-of-window position each implies. Then the book's P&L since WFTrade inception, marked daily to the OneTick
# closing marks: new position P&L = par / 100 x (closing mark - trade price) on buys and (trade price - closing mark) on sales at the first close on or
# after the trade; position P&L = prior marked position / 100 x the change in the closing mark; carry (30/360) beside, not in the total.

# %%
CELL_T('7. Replay against the desk [1]')
_pc_t0 = time.perf_counter()
PC_START, PC_END = max(pd.Timestamp('2026-04-03'), BT_START), pd.Timestamp(BT['date'].max()).normalize()
_rw = BT.loc[BT['won_logged'] & BT['date'].between(PC_START, PC_END), ['date', 'cusip', 'quantity', 'finalquoteyield']].reset_index(names='win_id')
_rw['date'] = to_ns(_rw['date']).dt.normalize(); _rw['cusip'] = _rw['cusip'].astype(str); _rw['par'] = pd.to_numeric(_rw['quantity'], errors='coerce').round(0)
_wb = WF_FILLS[WF_FILLS['side'].eq('BID')].copy(); _wb['date'] = to_ns(_wb['exec_date_ny']).dt.normalize(); _wb = _wb[_wb['date'].between(PC_START, PC_END)].reset_index(drop=True)
_wb['cusip'] = _wb['cusip'].astype(str); _wb['par'] = pd.to_numeric(_wb['amount'], errors='coerce').round(0)
for c_ in ('trade_type', 'trade_subtype'):
    _wb[c_] = _wb[c_].astype('string').fillna('none') if c_ in _wb else 'none'
PC_MATCH = match_wins_to_fills(_rw[['win_id', 'cusip', 'date', 'par']], _wb[['trade_number', 'cusip', 'date', 'par']], 'win_id', 'trade_number').merge(_rw[['win_id', 'finalquoteyield']], on='win_id').merge(_wb[['trade_number', 'yield', 'trade_type']], on='trade_number')
PC_MATCH['yield diff (bp)'] = 100.0 * (pd.to_numeric(PC_MATCH['yield'], errors='coerce') - PC_MATCH['finalquoteyield'])
_rw['matched'] = _rw['win_id'].isin(PC_MATCH['win_id']); _wb['matched'] = _wb['trade_number'].isin(PC_MATCH['trade_number'])


def _pc_side(f: pd.DataFrame, idc: str) -> pd.DataFrame:
    f = f.assign(month=f['date'].dt.to_period('M').astype(str), mpar=f['par'].where(f['matched'], 0.0))
    g = f.groupby('month').agg(n=(idc, 'size'), par=('par', 'sum'), m=('matched', 'sum'), mpar=('mpar', 'sum')); g.loc['total'] = g.sum(); return g


_gw, _gb = _pc_side(_rw, 'win_id'), _pc_side(_wb, 'trade_number')
PC_MONTHLY = pd.DataFrame({'replay wins': _gw['n'], 'WFTrade BID fills': _gb['n'], 'wins found in WFTrade': _gw['m'] / _gw['n'], 'WFTrade bids explained by a replay win': _gb['m'] / _gb['n'],
                           'replay win par ($mm)': _gw['par'] / 1e6, 'WFTrade BID par ($mm)': _gb['par'] / 1e6, 'win par found': _gw['mpar'] / _gw['par'], 'BID par explained': _gb['mpar'] / _gb['par']})
PC_BY_TYPE = (_wb.groupby(['trade_type', 'trade_subtype']).agg(fills=('trade_number', 'size'), par=('par', 'sum'), explained=('matched', 'mean')).assign(par=lambda d: d['par'] / 1e6)
              .rename(columns={'par': 'par ($mm)', 'explained': 'explained by a replay win'}).sort_values('fills', ascending=False))
_dy = PC_MATCH['yield diff (bp)'].dropna()
print(f'window {PC_START.date()} .. {PC_END.date()} | replay wins {len(_rw):,} (${_rw["par"].sum() / 1e6:,.1f}mm) | AM60 BID fills {len(_wb):,} (${_wb["par"].sum() / 1e6:,.1f}mm) | '
      f'wins found in WFTrade {_rw["matched"].mean():.2%} | bids explained by a replay win {_wb["matched"].mean():.2%} | tiers {PC_MATCH["tier"].value_counts().to_dict()}')
print(f'the traded level on matched pairs: WFTrade yield - replay final quote yield, median {_dy.median():+.3f} bp, |diff| <= 0.1 bp on {(_dy.abs() <= 0.1).mean():.1%}, <= 1 bp on {(_dy.abs() <= 1).mean():.1%}')
print('Both directions by month:'); display(PC_MONTHLY.round(4))
print('AM60 BID fills by WFTrade trade type (inter-dealer TRADER_TRADER fills are not RFQ wins):'); display(PC_BY_TYPE.round(4))
# ---- inventory: what the replay implies the desk bought, by day and by CUSIP, against WFTrade
_cust = ~_wb['trade_type'].astype(str).str.startswith('TRADER_TRADER')
_dd = pd.concat({'replay wins': _rw.groupby('date')['par'].sum() / 1e6, 'WFTrade customer BID fills': _wb[_cust].groupby('date')['par'].sum() / 1e6}, axis=1, sort=True).fillna(0.0)
_cc = pd.concat({'replay': _rw.groupby('cusip')['par'].sum() / 1e3, 'WFTrade': _wb[_cust].groupby('cusip')['par'].sum() / 1e3}, axis=1, sort=True).fillna(0.0)
_cd = pd.concat({'replay': _rw.groupby(['cusip', 'date'])['par'].sum(), 'WFTrade': _wb[_cust].groupby(['cusip', 'date'])['par'].sum()}, axis=1, sort=True).fillna(0.0)
PC_INV = pd.Series({'daily buy par, correlation': float(_dd.corr().iloc[0, 1]), 'daily buy par, replay / WFTrade': float(_dd['replay wins'].sum() / max(_dd['WFTrade customer BID fills'].sum(), 1e-9)),
                    'CUSIP-days with a buy in both': float((_cd > 0).all(axis=1).mean()), 'CUSIP-days where the par agrees exactly': float(((_cd['replay'] == _cd['WFTrade']) & (_cd > 0).all(axis=1)).sum() / max((_cd > 0).any(axis=1).sum(), 1)),
                    'CUSIPs bought, replay / WFTrade': float((_cc['replay'] > 0).sum() / max((_cc['WFTrade'] > 0).sum(), 1)), 'per-CUSIP cumulative buy par, correlation': float(_cc.corr().iloc[0, 1])}, name='value')
print('Inventory agreement (customer fills; the replay\'s inventory is the sum of its wins):'); display(PC_INV.to_frame().round(4))
# ---- the book's P&L, marked daily to the closing marks
PC_BOOK = WF_BOOK
_mk_raw, _ = mdp.load_closing_marks(PIPE, str((PC_START - pd.DateOffset(months=1)).date()), str(PC_END.date()))
_mk = (_mk_raw.rename(columns={'CUSIP': 'cusip', 'DATE': 'date', 'PRICE': 'price'})[['date', 'cusip', 'price']].assign(cusip=lambda d: d['cusip'].astype(str), date=lambda d: to_ns(d['date']).dt.normalize(), price=lambda d: pd.to_numeric(d['price'], errors='coerce')).dropna(subset=['price']))
_mk = _mk[_mk['cusip'].isin(set(PC_BOOK['cusip']))].sort_values(['cusip', 'date']).drop_duplicates(['cusip', 'date'], keep='last')
_cpn = raw_panel.assign(cusip=raw_panel['cusip'].astype(str), cpn=pd.to_numeric(raw_panel['cpn'], errors='coerce')).dropna(subset=['cpn']).sort_values(['cusip', 'date']).drop_duplicates('cusip', keep='last').set_index('cusip')['cpn']
_mk['cpn'] = _mk['cusip'].map(_cpn)
_ev = PC_BOOK.groupby(['cusip', 'date'], sort=False).tail(1)[['cusip', 'date', 'pos_after']]
_mk = pd.merge_asof(_mk.sort_values('date'), _ev.sort_values('date'), on='date', by='cusip', direction='backward').sort_values(['cusip', 'date']).reset_index(drop=True); _g = _mk.groupby('cusip', sort=False)
_mk['pos_prev'] = _g['pos_after'].shift().fillna(0.0); _mk['position'] = (_mk['pos_prev'] / 100.0 * (_mk['price'] - _g['price'].shift())).fillna(0.0)


def _d30360(a: pd.Series, b: pd.Series) -> np.ndarray:
    d1 = a.dt.day.clip(upper=30).to_numpy(); d2 = b.dt.day.to_numpy(); d2 = np.where((d2 == 31) & (d1 == 30), 30, d2)
    return 360 * (b.dt.year - a.dt.year).to_numpy() + 30 * (b.dt.month - a.dt.month).to_numpy() + (d2 - d1)


_mk['carry'] = _mk['pos_prev'] / 100.0 * _mk['cpn'].fillna(0.0) * _d30360(_g['date'].shift().fillna(_mk['date']), _mk['date']) / 360.0
_tr = (PC_BOOK.assign(eff_par=np.where(PC_BOOK['side'].eq('ASK'), PC_BOOK['amount'] - PC_BOOK['uncovered_par'], PC_BOOK['amount']), sgn=np.where(PC_BOOK['side'].eq('BID'), 1.0, -1.0))[['trade_number', 'cusip', 'side', 'date', 'price', 'eff_par', 'sgn']].sort_values('date').reset_index(drop=True))
_mref = _mk[['cusip', 'date', 'price']].rename(columns={'date': 'mark_date', 'price': 'mark'}).sort_values('mark_date')
_fw = pd.merge_asof(_tr, _mref, left_on='date', right_on='mark_date', by='cusip', direction='forward'); _bw = pd.merge_asof(_tr, _mref, left_on='date', right_on='mark_date', by='cusip', direction='backward')
_tr['mark'] = _fw['mark'].fillna(_bw['mark']).to_numpy(); _tr['mark_date'] = _fw['mark_date'].fillna(_bw['mark_date']).to_numpy(); _tr['new position'] = _tr['sgn'] * _tr['eff_par'] / 100.0 * (_tr['mark'] - _tr['price'])
_tr['bucket'] = np.where(_tr['side'].eq('ASK'), 'new position, sales', np.where(_tr['trade_number'].isin(PC_MATCH['trade_number']), 'new position, buys = replay wins', 'new position, other buys'))
_new_cols = ['new position, buys = replay wins', 'new position, other buys', 'new position, sales']
_e = _tr[_tr['date'].between(PC_START, PC_END)].groupby(['mark_date', 'bucket'])['new position'].sum().unstack(fill_value=0.0).reindex(columns=_new_cols, fill_value=0.0)
PC_DAILY = _e.join(_mk[_mk['date'].between(PC_START, PC_END)].groupby('date')[['position', 'carry']].sum(), how='outer').fillna(0.0).sort_index(); PC_DAILY.index.name = 'date'
PC_DAILY['new position'] = PC_DAILY[_new_cols].sum(axis=1); PC_DAILY['new position + position'] = PC_DAILY['new position'] + PC_DAILY['position']; PC_CUM = PC_DAILY.cumsum()
_pm = PC_DAILY.groupby(PC_DAILY.index.to_period('M').astype(str)).sum() / 1e3; _pm.loc['total'] = _pm.sum(); PC_PNL_M = _pm[_new_cols + ['new position', 'position', 'new position + position', 'carry']]
print(f'AM60 book P&L by month since {PC_START.date()} ($k; new position + position is the total, carry beside; marked to the closing marks on {len(_mk):,} CUSIP-days):'); display(PC_PNL_M.round(1))
fig, ax = plt.subplots(2, 2, figsize=(18, 9))
for c_, col in zip(_dd.columns, [C_BLUE, C_RED]):
    ax[0, 0].plot(_dd.index, _dd[c_], lw=1.0, color=col, label=c_)
ax[0, 0].set_ylabel('par ($mm)'); ax[0, 0].legend(fontsize=8); ax[0, 0].set_title(f'Daily par bought: the replay\'s wins and the desk\'s customer BID fills (correlation {PC_INV["daily buy par, correlation"]:.3f})', fontsize=10)
_mo = PC_MONTHLY.drop(index='total'); _x = np.arange(len(_mo))
ax[0, 1].bar(_x - 0.2, _mo['wins found in WFTrade'], 0.4, color=C_BLUE, label='replay wins found in WFTrade'); ax[0, 1].bar(_x + 0.2, _mo['WFTrade bids explained by a replay win'], 0.4, color=C_RED, label='WFTrade bids explained by a replay win')
ax[0, 1].set_xticks(_x); ax[0, 1].set_xticklabels(_mo.index, fontsize=8); ax[0, 1].set_ylim(0, 1.05); ax[0, 1].legend(fontsize=8, loc='lower left'); ax[0, 1].set_title('Match rate by month (counts)', fontsize=10)
_ccs = _cc[(_cc > 0).any(axis=1)]; ax[1, 0].scatter(_ccs['WFTrade'], _ccs['replay'], s=5, alpha=0.4, color=C_GREEN); _lim = float(np.nanmax(_ccs.to_numpy())) if len(_ccs) else 1.0
ax[1, 0].plot([0, _lim], [0, _lim], 'k--', lw=0.8); ax[1, 0].set_xscale('symlog'); ax[1, 0].set_yscale('symlog'); ax[1, 0].set_xlabel('WFTrade: par bought per CUSIP ($k, symlog)'); ax[1, 0].set_ylabel('replay: par won per CUSIP ($k)')
ax[1, 0].set_title(f'Inventory by CUSIP over the window: one point per bond (correlation {PC_INV["per-CUSIP cumulative buy par, correlation"]:.3f})', fontsize=10)
for c_, st, lw in (('new position', '-', 1.2), ('position', '-', 1.2), ('new position + position', '-', 2.4), ('new position, buys = replay wins', '--', 1.0), ('carry', ':', 1.2)):
    ax[1, 1].plot(PC_CUM.index, PC_CUM[c_] / 1e3, st, lw=lw, label=c_)
ax[1, 1].axhline(0, color='k', lw=0.5); ax[1, 1].set_ylabel('$k'); ax[1, 1].legend(fontsize=8); ax[1, 1].set_title(f'AM60 book P&L cumulated since {PC_START.date()}, marked to the closing marks', fontsize=10)
savefig('07_replay_vs_desk')
_last = PC_CUM.iloc[-1]
print(f'cumulated {PC_START.date()} .. {PC_CUM.index[-1].date()}: new position ${_last["new position"] / 1e3:,.0f}k (buys matched to replay wins ${_last["new position, buys = replay wins"] / 1e3:,.0f}k) + position ${_last["position"] / 1e3:,.0f}k = ${_last["new position + position"] / 1e3:,.0f}k | carry ${_last["carry"] / 1e3:,.0f}k')
record('replay_vs_desk', window=[str(PC_START.date()), str(PC_END.date())], wins_found=float(_rw['matched'].mean()), bids_explained=float(_wb['matched'].mean()), yield_within_01bp=float((_dy.abs() <= 0.1).mean()),
       monthly=flat_records(PC_MONTHLY), by_type=flat_records(PC_BY_TYPE), inventory={k: float(v) for k, v in PC_INV.items()}, pnl_monthly=flat_records(PC_PNL_M), cumulative={k: float(v) for k, v in _last.items()}, seconds=time.perf_counter() - _pc_t0)
print(f'[7] {time.perf_counter() - _pc_t0:.0f}s')

# %% [markdown]
# **Three checks on the replay's inputs (v1.0.2).**
#
# (a) *The price of our quote.* Everything above is scored in yield; price enters through DV01. On production's logged wins, three prices are
# compared: the pricing service's price at our logged quote yield and the settle date sent, the bid price production logged (`our_bid_price`),
# and the WFTrade fill price on the matched pairs, with the service's price at the WFTrade yield beside it. Differences are in cents per 100 par
# and in bp through the service DV01, split by call structure and by where the settle date came from. A gap here is a convention gap (settle date,
# yield to worst on callables, rounding), not a scoring error; it says how far a yield-space result carries into dollars, and it is why the win rule
# anchors on production's own price rather than on the service's.
#
# (b) *The linearisation.* The price-anchored thresholds move along the DV01 tangent at our quote. On a fixed sample of lost requests the service
# prices the bond at the print's anchored yield and the result is compared with the print's logged price, so the error of the tangent at exactly
# the crossing distance is measured, by distance and by call structure; the same on a sample of cover wins at the cover's anchored yield.
#
# (c) *The requests we lost.* The win rule takes the matched MSRB print of a lost request as the winning bid and the replay reproduces the loss by
# construction, so the print itself is what needs checking: by month, the share of requests with a matched print and our share of the printed ones;
# for the lost printed requests, the print type (a dealer's winning bid on a customer sell prints as P), the print's par against the request's, the
# time from the request to the print as logged, and how far our bid was behind the print.

# %%
CELL_T('7. Replay against the desk: the price of our quote, the linearisation, the requests we lost [2]')
_rc_t0 = time.perf_counter()
# ---- (a) price: the service at our logged yield and the settle date sent, our logged bid price, the WFTrade fill on the matched pairs
_rc_rows = np.flatnonzero((BT['won_logged'] & BT['date'].between(PC_START, PC_END)).to_numpy())
_rc_q = pd.DataFrame({'_i': _rc_rows, 'cusip': BT['cusip'].astype(str).to_numpy()[_rc_rows], 'value': BT['finalquoteyield'].to_numpy(float)[_rc_rows].round(6), 'settle': BT['settle'].to_numpy()[_rc_rows]})
_rc_r = bt_pricing('yield2price', _rc_q[['cusip', 'value', 'settle']])
_rc_q = _rc_q.merge(_rc_r[['cusip', 'value', 'settle', 'price', 'dv01']], on=['cusip', 'value', 'settle'], how='left')
_rc_i = _rc_q['_i'].to_numpy()
PX = pd.DataFrame({'bt_row': _rc_i, 'cusip': _rc_q['cusip'].to_numpy(), 'date': BT['date'].to_numpy()[_rc_i], 'call structure': BT['call_structure'].to_numpy()[_rc_i], 'settle source': BT['settle_source'].to_numpy()[_rc_i],
                   'logged yield': _rc_q['value'].to_numpy(), 'logged bid price': BT['our_px'].to_numpy(float)[_rc_i],
                   'service price at logged yield': pd.to_numeric(_rc_q['price'], errors='coerce').to_numpy(float), 'dv01': pd.to_numeric(_rc_q['dv01'], errors='coerce').to_numpy(float)})
_rc_wf = WF_FILLS[['trade_number', 'price', 'yield', 'exec_date_ny']].drop_duplicates('trade_number', keep='last').rename(columns={'price': 'WFTrade price', 'yield': 'WFTrade yield'})
PX = PX.merge(PC_MATCH[['win_id', 'trade_number']].rename(columns={'win_id': 'bt_row'}).merge(_rc_wf, on='trade_number', how='left'), on='bt_row', how='left')
_rc_m = (pd.to_numeric(PX['WFTrade yield'], errors='coerce').notna() & PX['exec_date_ny'].notna()).to_numpy()
_rc_q2 = pd.DataFrame({'_i': np.flatnonzero(_rc_m), 'cusip': PX['cusip'].astype(str).to_numpy()[_rc_m], 'value': pd.to_numeric(PX['WFTrade yield'], errors='coerce').to_numpy(float)[_rc_m].round(6), 'settle': BT['settle'].to_numpy()[PX['bt_row'].to_numpy()[_rc_m]]})
_rc_r2 = bt_pricing('yield2price', _rc_q2[['cusip', 'value', 'settle']])
_rc_q2 = _rc_q2.merge(_rc_r2[['cusip', 'value', 'settle', 'price']], on=['cusip', 'value', 'settle'], how='left')
PX['service price at WFTrade yield'] = np.nan; PX.loc[PX.index[_rc_q2['_i'].to_numpy()], 'service price at WFTrade yield'] = pd.to_numeric(_rc_q2['price'], errors='coerce').to_numpy(float)


def _px_cmp(name: str, a: pd.Series, b: pd.Series) -> dict:
    a = pd.to_numeric(a, errors='coerce').to_numpy(float); b = pd.to_numeric(b, errors='coerce').to_numpy(float); dv = PX['dv01'].to_numpy(float)
    d = a - b; ok = np.isfinite(d); bp = np.abs(d) / np.where(dv > 0, dv, np.nan); okb = ok & np.isfinite(bp)
    if not ok.any():
        return {'comparison': name, 'pairs': 0}
    return {'comparison': name, 'pairs': int(ok.sum()), 'share of wins': float(ok.mean()), 'median diff (price)': float(np.median(d[ok])), 'median |diff| (cents per 100 par)': float(np.median(np.abs(d[ok])) * 100.0),
            'within 0.1 cent': float((np.abs(d[ok]) <= 0.001 + 1e-9).mean()), 'within 1 cent': float((np.abs(d[ok]) <= 0.01 + 1e-9).mean()),
            'within 0.1 bp (via DV01)': float((bp[okb] <= 0.1).mean()) if okb.any() else np.nan, 'p99 |diff| (bp via DV01)': float(np.quantile(bp[okb], 0.99)) if okb.any() else np.nan}


PX_CHECK = pd.DataFrame([_px_cmp('service at our logged yield vs our logged bid price', PX['service price at logged yield'], PX['logged bid price']),
                         _px_cmp('our logged bid price vs the WFTrade fill price', PX['logged bid price'], PX['WFTrade price']),
                         _px_cmp('service at the WFTrade yield vs the WFTrade fill price', PX['service price at WFTrade yield'], PX['WFTrade price'])]).set_index('comparison')
print(f'Price checks on production\'s logged wins {PC_START.date()} .. {PC_END.date()} ({len(PX):,} wins; differences in price points per 100 par, bp through the service DV01):'); display(PX_CHECK.round(4))
PX['|diff| bp, service vs logged'] = (PX['service price at logged yield'] - PX['logged bid price']).abs() / PX['dv01'].where(PX['dv01'] > 0)


def _px_by(col: str) -> pd.DataFrame:
    return PX.groupby(col).agg(wins=('bt_row', 'size'), **{'priced': ('|diff| bp, service vs logged', lambda s: s.notna().mean()), 'median |diff| (bp)': ('|diff| bp, service vs logged', 'median'),
                                                           'within 0.1 bp': ('|diff| bp, service vs logged', lambda s: (s.dropna() <= 0.1).mean()), 'p99 |diff| (bp)': ('|diff| bp, service vs logged', lambda s: s.quantile(0.99))})


PX_BY_CALL, PX_BY_SETTLE = _px_by('call structure'), _px_by('settle source')
print('Service at our logged yield vs our logged bid price, by call structure (a yield-to-worst convention gap shows up on the callables):'); display(PX_BY_CALL.round(4))
print('... by where the settle date came from (a gap only on the T+2 rows means the settle date, not the yield, is what differs):'); display(PX_BY_SETTLE.round(4))
print('The ten largest gaps:'); display(PX.sort_values('|diff| bp, service vs logged', ascending=False).head(10)[['cusip', 'date', 'call structure', 'settle source', 'logged yield', 'logged bid price', 'service price at logged yield', 'WFTrade price', 'dv01', '|diff| bp, service vs logged']].round(4))
# ---- (b) the linearisation: the service at the anchored yield of the print (lost requests) and of the cover (cover wins) against their logged prices, on a fixed sample
_lin_rng = np.random.default_rng(CFG.seed)
_lin_rows = []
for what, msk, y_col, px_col in (('print of a lost request', (BT['group'] == 'lost, printed') & BT['print_y_px'].notna() & BT['msrb_px'].notna(), 'print_y_px', 'msrb_px'),
                                 ('cover of a won request', (BT['group'] == 'won, cover') & BT['cover_y'].notna() & BT['cover_px'].notna(), 'cover_y', 'cover_px')):
    idx = np.flatnonzero((msk & BT['date'].between(PC_START, PC_END)).to_numpy())
    if not len(idx):
        continue
    idx = _lin_rng.choice(idx, min(CFG.px_check_sample // 2, len(idx)), replace=False)
    q = pd.DataFrame({'cusip': BT['cusip'].astype(str).to_numpy()[idx], 'value': BT[y_col].to_numpy(float)[idx].round(6), 'settle': BT['settle'].to_numpy()[idx]})
    r = q.merge(bt_pricing('yield2price', q)[['cusip', 'value', 'settle', 'price']], on=['cusip', 'value', 'settle'], how='left')
    dv = BT['dv01'].to_numpy(float)[idx]; err = (pd.to_numeric(r['price'], errors='coerce').to_numpy(float) - BT[px_col].to_numpy(float)[idx]) / np.where(dv > 0, dv, np.nan)
    _lin_rows.append(pd.DataFrame({'what': what, 'call structure': BT['call_structure'].to_numpy()[idx], 'move (bp)': 100.0 * np.abs(BT[y_col].to_numpy(float)[idx] - BT['finalquoteyield'].to_numpy(float)[idx]), 'error (bp)': err}))
LIN = pd.concat(_lin_rows, ignore_index=True) if _lin_rows else pd.DataFrame(columns=['what', 'call structure', 'move (bp)', 'error (bp)'])
if len(LIN):
    LIN['move bucket'] = LIN.groupby('what')['move (bp)'].transform(lambda s: pd.qcut(s.rank(method='first'), min(5, max(int(s.notna().sum() // 20), 1)), labels=False)).astype('Int64')
    LIN_BY_MOVE = LIN.groupby(['what', 'move bucket']).agg(**{'pairs': ('error (bp)', 'size'), 'priced': ('error (bp)', lambda s: s.notna().mean()), 'move median (bp)': ('move (bp)', 'median'), 'move max (bp)': ('move (bp)', 'max'),
                                                              'error median (bp)': ('error (bp)', 'median'), '|error| median (bp)': ('error (bp)', lambda s: s.abs().median()), '|error| p95 (bp)': ('error (bp)', lambda s: s.abs().quantile(0.95))})
    LIN_BY_CALL = LIN.groupby(['what', 'call structure']).agg(**{'pairs': ('error (bp)', 'size'), '|error| median (bp)': ('error (bp)', lambda s: s.abs().median()), '|error| p95 (bp)': ('error (bp)', lambda s: s.abs().quantile(0.95))})
    print(f'The DV01 tangent at the crossing distance ({len(LIN):,} sampled pairs): service price at the anchored yield minus the logged price, in bp through DV01 (0 = the tangent is exact); by the size of the move:'); display(LIN_BY_MOVE.round(4))
    print('... by call structure (a yield-to-worst switch between our quote and the print shows up here):'); display(LIN_BY_CALL.round(4))
else:
    LIN_BY_MOVE = LIN_BY_CALL = pd.DataFrame()
# ---- (c) the requests we lost: is the matched print the winning bid?
_rc_w = BT['date'].between(PC_START, PC_END).to_numpy()
_rc_f = pd.DataFrame({'month': BT['month'].to_numpy()[_rc_w], 'group': BT['group'].astype(str).to_numpy()[_rc_w], 'printed': pd.to_numeric(BT['msrb_yield'], errors='coerce').notna().to_numpy()[_rc_w]})
LOST_M = pd.crosstab(_rc_f['month'], _rc_f['group']).reindex(columns=BT_GROUPS, fill_value=0)
LOST_M.insert(0, 'requests', LOST_M[BT_GROUPS].sum(axis=1)); LOST_M.insert(1, 'with a matched print', _rc_f.groupby('month')['printed'].mean())
_rc_won = LOST_M['won, cover'] + LOST_M['won, no cover']
LOST_M['win rate'] = _rc_won / LOST_M['requests']; LOST_M['our share of the printed requests'] = _rc_won / (_rc_won + LOST_M['lost, printed'] + LOST_M['lost, print not winner'])
print('Every request by month and outcome group (a request is winnable if we won it or a print richer than our bid matched it):'); display(LOST_M.round(4))
_lp = np.flatnonzero((BT['group'].eq('lost, printed') & BT['date'].between(PC_START, PC_END)).to_numpy())
_lp_gap = ((to_ns(BT['msrb_tradetime']) - to_ns(BT['rfq_received_time'])).dt.total_seconds() / 60.0).to_numpy(float)
_lp_f = pd.DataFrame({'cusip': BT['cusip'].astype(str).str.strip().to_numpy()[_lp], 'ts': to_ns(BT['msrb_tradetime']).to_numpy()[_lp], 'y': pd.to_numeric(BT['msrb_yield'], errors='coerce').round(4).to_numpy()[_lp],
                      'print type': BT['print_type'].astype(str).str[0].to_numpy()[_lp], 'request par': pd.to_numeric(BT['quantity'], errors='coerce').to_numpy(float)[_lp],
                      'minutes from request to print': _lp_gap[_lp], 'bp short of the print': -bt_outcomes(BT, BT['y_vanilla'])['d_bp'].to_numpy(float)[_lp]})
_lp_tape = msrb_raw.loc[msrb_raw['cusip'].astype(str).str.strip().isin(set(_lp_f['cusip'])), ['cusip', 'tradetime', 'yield', 'quantity']]
_lp_tape = pd.DataFrame({'cusip': _lp_tape['cusip'].astype(str).str.strip().to_numpy(), 'ts': to_ns(_lp_tape['tradetime']).to_numpy(), 'y': pd.to_numeric(_lp_tape['yield'], errors='coerce').round(4).to_numpy(),
                         'print par': pd.to_numeric(_lp_tape['quantity'], errors='coerce').to_numpy(float)}).drop_duplicates(['cusip', 'ts', 'y'])
_lp_f = _lp_f.merge(_lp_tape, on=['cusip', 'ts', 'y'], how='left'); _lp_f['par ratio'] = _lp_f['print par'] / _lp_f['request par']
LOST_PRINTS = pd.concat([_lp_f, _lp_f.assign(**{'print type': 'all'})]).groupby('print type').agg(requests=('cusip', 'size'), **{
    'print found on the tape': ('print par', lambda s: s.notna().mean()), 'same par as the request': ('par ratio', lambda s: (np.abs(s - 1.0) < 1e-9).mean()), 'par within 25%': ('par ratio', lambda s: (np.abs(s - 1.0) <= 0.25).mean()),
    'minutes to the print, median': ('minutes from request to print', 'median'), 'print within 60 minutes': ('minutes from request to print', lambda s: (s.abs() <= 60).mean()),
    'bp short of the print, median': ('bp short of the print', 'median'), 'bp short, 90th pct': ('bp short of the print', lambda s: s.quantile(0.9))})
print('The lost printed requests, by the matched print\'s type (P = a dealer bought from a customer, the side a winning bid prints on; times as logged, the two clocks may differ by a time zone):'); display(LOST_PRINTS.round(3))
fig, ax = plt.subplots(1, 4, figsize=(24, 4.6))
_bpd = PX['|diff| bp, service vs logged'].dropna(); ax[0].hist(_bpd.clip(0, 2), bins=80, color=C_BLUE); ax[0].set_xlabel('|service price - logged bid price| in bp via DV01 (clipped at 2)'); ax[0].set_title('The price of our quote, recomputed from its yield', fontsize=10)
if len(LIN):
    for what, col in zip(LIN['what'].unique(), (C_RED, C_GREEN)):
        l_ = LIN[LIN['what'] == what].dropna(subset=['error (bp)']); ax[1].scatter(l_['move (bp)'].clip(0, 80), l_['error (bp)'].clip(-5, 5), s=5, alpha=0.4, color=col, label=what)
    ax[1].axhline(0, color='k', lw=0.6); ax[1].legend(fontsize=8); ax[1].set_xlabel('move from our quote (bp, clipped at 80)'); ax[1].set_ylabel('tangent error (bp, clipped at 5)'); ax[1].set_title('The DV01 tangent against the service at the crossing distance', fontsize=10)
ax[2].hist(_lp_f['minutes from request to print'].clip(-240, 480).dropna(), bins=90, color=C_GREEN); ax[2].set_xlabel('minutes from the request to the matched print (clipped)'); ax[2].set_title('Lost printed requests: when the winning print came', fontsize=10)
ax[3].hist(_lp_f['bp short of the print'].clip(0, 60).dropna(), bins=60, color=C_RED); ax[3].set_xlabel('bp our bid was behind the print (clipped at 60)'); ax[3].set_title('Lost printed requests: how far we were behind', fontsize=10)
savefig('07b_replay_checks')
record('replay_checks', price=flat_records(PX_CHECK), price_by_call=flat_records(PX_BY_CALL), price_by_settle=flat_records(PX_BY_SETTLE), linearisation_by_move=flat_records(LIN_BY_MOVE) if len(LIN_BY_MOVE) else [],
       linearisation_by_call=flat_records(LIN_BY_CALL) if len(LIN_BY_CALL) else [], outcomes_by_month=flat_records(LOST_M), lost_prints=flat_records(LOST_PRINTS), seconds=time.perf_counter() - _rc_t0)
print(f'[7-2] {time.perf_counter() - _rc_t0:.0f}s')

# %% [markdown]
# ## 8. The band at the request
#
# 1. *The band at the request.* For the bond of each request, the conditional quantiles of Section 4 from the last close strictly before the request
#    date (so nothing after the close enters). The markout is the mirror image of the yield move, `M = -dy`, so the quantile atoms are flipped. The
#    raw measure is `h`, half the band from the 10th to the 90th percentile of the next-day residual move, in bp.
# 2. *From one day to the holding period (the calibrated form).* On production's wins in the months before the month being scored, the dispersion of
#    the realised bucket markout of Section 6 is compared with the model's: scale ratio `r = median |M - s med| / median h`, and `W_i = r x h_i`.
#    Walk-forward by month. This is the form of the earlier notebooks; Section 11 shows what the monthly step in `r` does to a term with a trailing
#    centre, and uses the raw `h` as the form of record.
#
# The test months are the months with a calibration behind them. The table at the end checks that the band measures what it claims: the dispersion of
# the realised markout of production's wins should rise with the band's decile.

# %%
CELL_T('8. The band at the request, calibrated to the holding period [1]')
_wc_t0 = time.perf_counter()
BT_MONTHS = sorted(BT['month'].unique())
_month = BT['month'].to_numpy(); _winable = BT['winnable'].to_numpy(bool); _thr = BT['threshold_y'].to_numpy(float); _grp = BT['group'].astype(str).to_numpy()
_m_sig, _adj, _ch = BT['signalyield'].to_numpy(float), BT['adj_yield'].to_numpy(float), BT['charges_level'].to_numpy(float)
_man, _liq, _rsk = (BT[c].to_numpy(float) for c in ('manualcharges', 'liquiditycharge', 'riskcharge')); _c_base = -(_liq + _rsk)
_y_tr = BT['y_trade_px'].to_numpy(float); _usd = BT['usd_per_bp'].to_numpy(float); _keys = BT['pfill_key'].astype(str).to_numpy(); _files = BT['pfill_file'].astype(str).to_numpy()   # the price term of a win is against the traded level in our quote's convention (v1.0.2)
_dvp = BT['dv01'].to_numpy(float)   # price points per bp per 100 par at the quote: a bp against the cover or the print is _dvp points of price, _usd dollars on the fill
_xlog = BT['optimalQuantileBp'].to_numpy(float); _wlog = BT['won_logged'].to_numpy(bool); _y_van = BT['y_vanilla'].to_numpy(float)
_M_REC, _M_OTHER, _M_COMMON, _M_REAL = (BT[c].to_numpy(float) for c in ('M_rec', 'M_other', 'M_common', 'M_real'))
_all = np.arange(N)
_wk_code, _wk_levels = pd.factorize(pd.Series(BT['week'].to_numpy()), sort=True); _mo_code, _mo_levels = pd.factorize(pd.Series(_month), sort=True)
_kgrp = np.array([(k.split('_')[0] if k.startswith('cpn3') else '_'.join(k.split('_')[:2])) for k in _keys], dtype=object)
_man_r = np.round(_man * 2.0) / 2.0; _man_mode = {m: float(pd.Series(_man_r[(_month == m) & _winable]).mode().iloc[0]) for m in BT_MONTHS}; _man_modal = np.abs(_man_r - pd.Series(_month).map(_man_mode).to_numpy(float)) < 0.25


def bt_opto(m, opt_bp) -> np.ndarray:
    return np.asarray(m, float) + np.asarray(opt_bp, float) / 100.0


def bt_final(opto, rows: np.ndarray | None = None) -> np.ndarray:
    return np.asarray(opto, float) + (_adj if rows is None else _adj[rows])


def bt_win_fast(rows: np.ndarray, y: np.ndarray) -> np.ndarray:
    d = 100.0 * (_thr[rows] - y); return np.where(_grp[rows] == 'lost, printed', d > BT_EPS_BP, d >= -BT_EPS_BP) & np.isfinite(d)


def requote(rows: np.ndarray, charges: np.ndarray, width: float = 0.0) -> np.ndarray:
    """Production's optimizer on the rows' own curves with the given charge levels; optimal yields (NaN where the key is not in the file)."""
    out = np.full(len(rows), np.nan); ch = np.asarray(charges, float)
    for (f, k), ii in pd.DataFrame({'f': _files[rows], 'k': _keys[rows]}).groupby(['f', 'k'], sort=False).indices.items():
        cur = BT_CURVES.get(f, {}).get(k)
        if cur is not None:
            out[ii] = bt_optimize(cur[0], cur[1], ch[ii], width)[0]
    return bt_opto(_m_sig[rows], out)


_w_van_all = bt_win_fast(_all, _y_van); assert (_w_van_all == _wlog).all()
# ---- the band at the request: the bond-day quantiles from the last close strictly before the request date
_qcols = [c for c in QBD.columns if c.startswith('q_')] if len(QBD) else []
_qb = QBD[['cusip', 'date'] + _qcols].assign(cusip=lambda d: d['cusip'].astype(str), date=lambda d: to_ns(d['date'])).sort_values('date', kind='stable')
_qr = pd.DataFrame({'bt_row': np.arange(N), 'cusip': BT['cusip'].astype(str).to_numpy(), 'date': to_ns(BT['date']).dt.normalize().to_numpy()}).sort_values('date', kind='stable')
QREQ = pd.merge_asof(_qr, _qb, on='date', by='cusip', direction='backward', allow_exact_matches=False).sort_values('bt_row')[_qcols].reset_index(drop=True)
_rsd = resid[['cusip', 'date', 'resid_sd']].assign(cusip=lambda d: d['cusip'].astype(str), date=lambda d: to_ns(d['date'])).sort_values('date', kind='stable')
IDV = pd.merge_asof(_qr, _rsd, on='date', by='cusip', direction='backward', allow_exact_matches=False).sort_values('bt_row')['resid_sd'].to_numpy(float)
# the test months: every month whose calibration (production's wins with a band and a markout of record in the earlier months) has at least min_fit_rows behind it. The first band
# month has none, so it is calibration only. (The variant notebook scored that month with a scale ratio of 1, so its gamma was set on an uncalibrated median width.)
_q_has = np.isfinite(QREQ['q_residual_ls_50'].to_numpy(float)) if 'q_residual_ls_50' in QREQ else np.zeros(N, bool)
_cal_n = {m: int(((_month < m) & _wlog & np.isfinite(_M_REC) & _q_has).sum()) for m in BT_MONTHS}
TEST_M = [m for m in BT_MONTHS if _cal_n[m] >= CFG.min_fit_rows and (_q_has & (_month == m)).any()]
assert TEST_M, 'no month has a calibrated band: the quantile models need more history'
_tm = np.isin(_month, TEST_M); _tmw = _tm & _winable; _tm_rows = np.flatnonzero(_tmw)
print(f'calibration wins (a band and a markout of record, earlier months) behind each month: {_cal_n}')
print(f'test months {TEST_M[0]}..{TEST_M[-1]} ({len(TEST_M)}): {_tm.sum():,} requests, {_tmw.sum():,} winnable | a band exists on {_q_has[_tmw].mean():.1%} of test winnable requests, '
      f'the trailing residual sd on {np.isfinite(IDV[_tmw]).mean():.1%}')
_lo_j, _hi_j = {0.80: (1, 5), 0.90: (0, 6)}[CFG.wc_band]; QG_TAUS = (5, 10, 25, 50, 75, 90, 95)


def wf_slope(sig: np.ndarray, m: str) -> float:
    tr = (_month < m) & _w_van_all & np.isfinite(_M_REC) & np.isfinite(sig)
    if tr.sum() < CFG.min_fit_rows:
        return np.nan
    x = sig[tr] - sig[tr].mean(); y = _M_REC[tr] - _M_REC[tr].mean(); d = float((x * x).sum()); return float((x * y).sum() / d) if d > 1e-12 else np.nan


def band_width(target: str, model: str) -> tuple[np.ndarray, np.ndarray, pd.DataFrame]:
    """W_i (bp, calibrated to the holding horizon) and the model median per request for one (target, model), with the calibration by test month."""
    cols = [f'q_{target}_{model}_{t:02d}' for t in QG_TAUS]
    if any(c not in QREQ for c in cols):
        return np.full(N, np.nan), np.full(N, np.nan), pd.DataFrame()
    Q = QREQ[cols].to_numpy(float); Mq = -Q[:, ::-1]; med = Mq[:, 3]; width = (Mq[:, _hi_j] - Mq[:, _lo_j]) / 2.0; W = np.full(N, np.nan); rows = []
    for m in TEST_M:
        s_ = wf_slope(med, m); s_ = s_ if np.isfinite(s_) else 0.0; tr = (_month < m) & _w_van_all & np.isfinite(_M_REC) & np.isfinite(med) & np.isfinite(width) & (width > 0)
        r_ = float(np.median(np.abs(_M_REC[tr] - s_ * med[tr])) / np.median(width[tr])) if tr.sum() >= CFG.min_fit_rows else 1.0
        te = _month == m; W[te] = r_ * width[te]; rows.append({'target': target, 'model': model, 'test month': m, 'location slope': s_, 'scale ratio': r_, 'calibration wins': int(tr.sum())})
    return W, med, pd.DataFrame(rows)


WIDTH, CAL = {}, []
for tgt in CFG.wc_targets:
    for mdl in CFG.wc_models:
        W, med, cal = band_width(tgt, mdl); WIDTH[(tgt, mdl)] = W; CAL.append(cal)
CAL = pd.concat(CAL, ignore_index=True) if CAL else pd.DataFrame()
print('Calibration of the next-day band to the holding period, by test month (scale ratio = realised dispersion of the markout of record / the model\'s; the location slope is reported, not used):')
display(CAL.pivot_table(index='test month', columns=['target', 'model'], values=['scale ratio', 'location slope']).round(3))
_W0 = WIDTH[('residual', 'ls')]
_wm = pd.DataFrame({'median W (bp)': pd.Series(_W0[_tmw]).groupby(_month[_tmw]).median(), 'p10': pd.Series(_W0[_tmw]).groupby(_month[_tmw]).quantile(0.1), 'p90': pd.Series(_W0[_tmw]).groupby(_month[_tmw]).quantile(0.9), 'covered share': pd.Series(np.isfinite(_W0[_tmw])).groupby(_month[_tmw]).mean()})
print('The candidate\'s width W (residual, location-scale) on test winnable requests, by month:'); display(_wm.round(3))
# does the width measure what it claims? the dispersion of the realised markout of record of production's wins by decile of W
_okw = _w_van_all & _tm & np.isfinite(_W0) & np.isfinite(_M_REC); _dec = pd.qcut(pd.Series(_W0[_okw]).rank(method='first'), 10, labels=False).to_numpy()
WVAL = pd.DataFrame({'W decile': _dec, 'W (bp)': _W0[_okw], 'markout of record': _M_REC[_okw], 'realised round trip': _M_REAL[_okw]}).groupby('W decile').agg(**{'wins': ('W (bp)', 'size'), 'W, median (bp)': ('W (bp)', 'median'), 'markout sd (bp)': ('markout of record', 'std'),
                                                                                                                                                        'markout mean (bp)': ('markout of record', 'mean'), 'realised round trip mean (bp)': ('realised round trip', 'mean')})
print('Does W measure dispersion? Production\'s wins in the test months by decile of W: the sd of the realised markout of record should rise with W:'); display(WVAL.round(2))
record('width', test_months=TEST_M, coverage=float(np.isfinite(_W0[_tmw]).mean()), calibration=flat_records(CAL), by_month=flat_records(_wm), validation=flat_records(WVAL), seconds=time.perf_counter() - _wc_t0)
print(f'[8-1] {time.perf_counter() - _wc_t0:.0f}s')

# %% [markdown]
# ## 9. The exit of record, chosen by rule, and the market move over the holding period
#
# Section 6 values a win at one horizon (five business days) with three exits. The earlier runs showed the choice matters more than any setting of
# the charge: the sign of "production against the formula" flips between the exits. So the exit is chosen here by a rule fixed before scoring, not by
# hand.
#
# **The candidates.** For each horizon in the grid: the bond's own other-side print, taken as the *last* one inside the horizon (the earlier
# notebooks) or the *first* one after the trade (closer to what a desk that sells into the first bid does); the bond's evaluated closing mark at the
# end of the horizon; and ladders of the two that fall back to "price only" (a markout of zero, the fill valued at the level it traded) where neither
# exists, so that every winnable request has a value. A win without a matched print is still a customer sale to the desk, so its other side is the
# same as a printed win's (the earlier notebooks gave such a win no exit).
#
# **The rule.** Each candidate is compared with the realised WFTrade round trip of production's own fills (Section 6 [3]), the one exit that is a real
# trade. The exit of record is the candidate with a value on every request (a ladder ending in price only) that has the lowest mean absolute error
# against the realised round trip over all closed lots. No horizon or ladder is picked by eye; `CFG.exit_record` overrides the rule and is printed if
# set.
#
# **The market move.** A markout holds the move of the whole market over the holding period, which the desk hedges and no quoting rule earns. It is
# taken out on every request: the MMD curve's move at the bond's own point (years to worst, worst month) from the close before the request to the end
# of the holding period, plus the factor model's part `beta' sum f` where the bond has loadings. The holding period ends at the exit's own date (the print's
# or the mark's), not at the end of the horizon: v7.0 to v7.2 netted the whole horizon, which under a 20-day exit of record took 20 days of market out of a
# markout that ended a few days after the trade and made the net valuation disagree with itself between bp and dollars. A bond without panel characteristics takes the day's median
# curve move of its tenor bucket. The earlier write-up netted only the 28% of requests with loadings and left the rest gross; here every request with
# an exit is net of at least the curve.

# %%
CELL_T('9. Exits on the horizon grid: the pick, the ladder [1]')
_x_t0 = time.perf_counter()
EXIT_H = tuple(int(h) for h in CFG.exit_horizons)
_ex_deps = [frame_fingerprint(BT[['finalquoteyield', 'msrb_yield', 'date']]), len(BT_TAPE), float(BT_TAPE['y'].sum())]


def bt_first_exits(frame: pd.DataFrame, tape: pd.DataFrame, types=tuple(BT_EXIT_TYPES)) -> pd.DataFrame:
    """Per request and print type: the yield and time of the bond's first print of that type strictly after max(request time, matched trade time)."""
    q = pd.DataFrame({'_i': np.arange(len(frame)), 'cusip': frame['cusip'].astype(str).to_numpy(), 'start': np.maximum(to_ns(frame['rfq_received_time']).fillna(frame['date']).to_numpy(), to_ns(frame['msrb_tradetime']).fillna(pd.Timestamp(0)).to_numpy())})
    q['start'] = q['start'].astype('datetime64[ns]'); q = q.sort_values('start'); out = {}
    for tp in types:
        j = pd.merge_asof(q, tape.loc[tape['type'] == tp, ['cusip', 'ts', 'y']], left_on='start', right_on='ts', by='cusip', direction='forward', allow_exact_matches=False)
        ok = j['ts'].notna().to_numpy(); ii = j['_i'].to_numpy(); y_, t_ = np.full(len(frame), np.nan), np.full(len(frame), np.datetime64('NaT'), dtype='datetime64[ns]')
        y_[ii[ok]] = j['y'].to_numpy(float)[ok]; t_[ii[ok]] = j['ts'].to_numpy()[ok]; out[f'yf_{tp}'] = y_; out[f'tf_{tp}'] = t_
    return pd.DataFrame(out, index=frame.index)


EXG = cached('rfq_exits_grid', lambda: bt_exits(BT, BT_TAPE, horizons=EXIT_H), deps=_ex_deps, code=[bt_exits, bt_tape], cfg=('exit_horizons', 'yield_mad_k'))
EXF = cached('rfq_exits_first', lambda: bt_first_exits(BT, BT_TAPE), deps=_ex_deps, code=[bt_first_exits, bt_tape], cfg=('yield_mad_k',))
_dn = BT['date'].dt.normalize(); _ud = pd.Series(pd.DatetimeIndex(_dn.unique())); _winable = BT['winnable'].to_numpy(bool)
DATA_END = pd.Timestamp(BT_TAPE['ts'].max()).normalize()


def h_end(h: int) -> np.ndarray:
    """The h-th business day of each request's holding period, the request date being the first; capped at the last day of the print tape."""
    e = _dn.map(dict(zip(_ud, _ud + BT_BDAY * (h - 1)))); return np.minimum(e.to_numpy('datetime64[ns]'), np.datetime64(DATA_END, 'ns'))


def h_censored(h: int) -> np.ndarray:
    return (_dn.map(dict(zip(_ud, _ud + BT_BDAY * (h - 1)))) > DATA_END).to_numpy()


# a win without a matched print is a customer sale to the desk: its other side is the same as a printed win's
BT_SIDE_TYPE = np.where((BT['print_type'].astype(str).to_numpy() == 'none') & BT['won_logged'].to_numpy(bool), 'P', BT['print_type'].astype(str).to_numpy())
_tps = list(BT_EXIT_TYPES); _side_ok = np.column_stack([np.isin(BT_SIDE_TYPE, [t for t, s in BT_EXIT_SIDES.items() if tp in s]) for tp in _tps])
_i64min, _i64max = np.iinfo(np.int64).min, np.iinfo(np.int64).max


def side_exit(h: int, pick: str) -> tuple[np.ndarray, np.ndarray]:
    """The other-side exit within h business days, the last print inside the horizon or the first one after the trade: its yield and its date (NaT where there is none)."""
    r = np.arange(len(BT))
    if pick == 'last':
        Y = np.column_stack([EXG[f'yx_{h}_{tp}'].to_numpy(float) for tp in _tps]); T = np.column_stack([EXG[f'tx_{h}_{tp}'].to_numpy('datetime64[ns]') for tp in _tps]); ok = ~np.isnat(T) & _side_ok
        j = np.where(ok, T.astype('int64'), _i64min).argmax(axis=1)
    else:
        cut = (h_end(h) + np.timedelta64(1, 'D'))[:, None]
        Y = np.column_stack([EXF[f'yf_{tp}'].to_numpy(float) for tp in _tps]); T = np.column_stack([EXF[f'tf_{tp}'].to_numpy('datetime64[ns]') for tp in _tps]); ok = ~np.isnat(T) & _side_ok & (T < cut)
        j = np.where(ok, T.astype('int64'), _i64max).argmin(axis=1)
    has = ok.any(axis=1); return np.where(has, Y[r, j], np.nan), np.where(has, T[r, j].astype('datetime64[D]').astype('datetime64[ns]'), np.datetime64('NaT', 'ns'))


_cl = raw_panel.loc[raw_panel['extreme_yield'] == 0, ['cusip', 'date', 'closing_yield']].dropna() if 'extreme_yield' in raw_panel else raw_panel[['cusip', 'date', 'closing_yield']].dropna()
_cl = _cl.assign(cusip=_cl['cusip'].astype(str), date=to_ns(_cl['date'])).sort_values('date', kind='stable')


def mark_exit(h: int) -> tuple[np.ndarray, np.ndarray]:
    """The bond's last evaluated close on or after the request date and on or before the end of the horizon (the close of the request date is after the request)."""
    q = pd.DataFrame({'_i': np.arange(len(BT)), 'cusip': BT['cusip'].astype(str).to_numpy(), 'end': h_end(h), 'd0': _dn.to_numpy('datetime64[ns]')}).sort_values('end', kind='stable')
    j = pd.merge_asof(q, _cl, left_on='end', right_on='date', by='cusip', direction='backward'); ok = (j['date'] >= j['d0']).to_numpy(); out = np.full(len(BT), np.nan); dt = np.full(len(BT), np.datetime64('NaT', 'ns'))
    out[j['_i'].to_numpy()[ok]] = j['closing_yield'].to_numpy(float)[ok]; dt[j['_i'].to_numpy()[ok]] = j['date'].to_numpy('datetime64[ns]')[ok]; return out, dt


_yt = BT['y_trade'].to_numpy(float)
_sx = {(pick, h): side_exit(h, pick) for h in EXIT_H for pick in ('last', 'first')}; _mx = {h: mark_exit(h) for h in EXIT_H}
MX_OTHER = {k: 100.0 * (_yt - v[0]) for k, v in _sx.items()}; MX_OTHER_D = {k: v[1] for k, v in _sx.items()}     # gross markouts (NaN where the exit does not exist) and the date of the exit
MX_MARK = {h: 100.0 * (_yt - v[0]) for h, v in _mx.items()}; MX_MARK_D = {h: v[1] for h, v in _mx.items()}
_v6_gain = float(np.isfinite(MX_OTHER[('last', BT_H_RECORD)][_winable]).mean() - np.isfinite(BT['M_other'].to_numpy(float)[_winable]).mean()) if BT_H_RECORD in EXIT_H else np.nan
LADDERS = {'other-side print': ('other',), 'other-side print, else the closing mark, else the price': ('other', 'mark', 'price'), 'other-side print, else the price': ('other', 'price'), 'closing mark, else the price': ('mark', 'price')}


def ladder(name: str, pick: str, h: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(gross markout, source, exit date) of one ladder: source 0 = other-side print, 1 = closing mark, 2 = price only (markout zero, no date), -1 = none."""
    M = np.full(len(BT), np.nan); src = np.full(len(BT), -1, np.int8); xd = np.full(len(BT), np.datetime64('NaT', 'ns'))
    for step in LADDERS[name]:
        cand = MX_OTHER[(pick, h)] if step == 'other' else MX_MARK[h] if step == 'mark' else np.where(np.isfinite(_yt), 0.0, np.nan)
        take = ~np.isfinite(M) & np.isfinite(cand); M[take] = cand[take]; src[take] = {'other': 0, 'mark': 1, 'price': 2}[step]
        if step != 'price':
            xd[take] = (MX_OTHER_D[(pick, h)] if step == 'other' else MX_MARK_D[h])[take]
    return M, src, xd


_cov = pd.DataFrame({(pick, h): {'other-side print': float(np.isfinite(MX_OTHER[(pick, h)][_winable]).mean()), 'closing mark': float(np.isfinite(MX_MARK[h][_winable]).mean()), 'horizon runs past the data': float(h_censored(h)[_winable].mean())} for pick in ('last', 'first') for h in EXIT_H}).T
_cov.index.names = ['pick', 'h']
print(f'exits on the horizon grid {EXIT_H}; the tape ends {DATA_END.date()} | counting a win without a matched print as a customer sale adds {_v6_gain:+.1%} of winnable requests to the other-side exit at h = {BT_H_RECORD}')
print('Coverage on winnable requests, by pick and horizon:'); display(_cov.round(4))
# ---- every candidate against the realised round trip of production's own fills
_real = BT['M_real'].to_numpy(float); _has_real = np.isfinite(_real); _vr = []
for nm in LADDERS:
    for pick in (('last', 'first') if 'other' in LADDERS[nm] else ('-',)):
        for h in EXIT_H:
            M, _, _ = ladder(nm, 'last' if pick == '-' else pick, h); ok = _has_real & np.isfinite(M)
            if ok.sum() < 30:
                continue
            e = M[ok] - _real[ok]; sx = float(np.std(M[ok]))
            _vr.append({'ladder': nm, 'pick': pick, 'h': h, 'closed lots': int(ok.sum()), 'coverage of closed lots': float(ok.sum() / max(_has_real.sum(), 1)), 'coverage of winnable': float(np.isfinite(M[_winable]).mean()), 'bias (bp)': float(e.mean()), 'MAE (bp)': float(np.abs(e).mean()),
                        'corr': float(np.corrcoef(M[ok], _real[ok])[0, 1]) if sx > 0 else np.nan, 'slope': float(np.polyfit(M[ok], _real[ok], 1)[0]) if sx > 0 else np.nan})
_e0 = -_real[_has_real]   # the benchmark every exit has to beat: no markout at all (the fill valued at the level it traded)
_vr.append({'ladder': 'price only (no markout): the benchmark', 'pick': '-', 'h': 0, 'closed lots': int(_has_real.sum()), 'coverage of closed lots': 1.0, 'coverage of winnable': 1.0, 'bias (bp)': float(_e0.mean()), 'MAE (bp)': float(np.abs(_e0).mean()), 'corr': np.nan, 'slope': np.nan})
EXIT_GRID = pd.DataFrame(_vr)
assert len(EXIT_GRID), 'no closed WFTrade lot with a modeled exit: the exit of record cannot be chosen'
_full = EXIT_GRID[EXIT_GRID['ladder'].map(lambda s: s in LADDERS and LADDERS[s][-1] == 'price')].sort_values(['MAE (bp)', 'h'], kind='stable'); _bench_mae = float(np.abs(_e0).mean())
_rule = _full.iloc[0]; EXIT_RULE = (str(_rule['ladder']), 'last' if _rule['pick'] == '-' else str(_rule['pick']), int(_rule['h']))
EXIT_RECORD = tuple(CFG.exit_record) if CFG.exit_record else EXIT_RULE; EXIT_RECORD = (str(EXIT_RECORD[0]), str(EXIT_RECORD[1]), int(EXIT_RECORD[2]))
print('Every candidate exit against the realised round trip of production\'s own fills (target = 100 (buy yield - sale yield)):'); display(EXIT_GRID.set_index(['ladder', 'pick', 'h']).round(3))
print(f'EXIT OF RECORD by rule (lowest MAE among the ladders with a value on every request): {EXIT_RULE[0]} | pick {EXIT_RULE[1]} | h = {EXIT_RULE[2]}' + (f' | OVERRIDDEN by CFG.exit_record to {EXIT_RECORD}' if EXIT_RECORD != EXIT_RULE else ''))
_bycorr = _full.sort_values('corr', ascending=False).iloc[0]
print(f'... its MAE {float(_rule["MAE (bp)"]):.2f} bp against {_bench_mae:.2f} bp for no markout at all' + ('' if float(_rule['MAE (bp)']) < _bench_mae else ': NO EXIT BEATS THE BENCHMARK, so the modeled markouts add noise to the realised round trip and the exact-price valuation is the one to read') +
      f' | for information, the highest correlation with the realised round trip is {float(_bycorr["corr"]):.3f} ({_bycorr["ladder"]}, {_bycorr["pick"]}, h = {int(_bycorr["h"])}); a low-MAE exit can be a quiet one, so read both')
M_REC_G, M_REC_SRC, M_REC_XD = ladder(*EXIT_RECORD)
_xd_lag = np.busday_count(_dn.to_numpy('datetime64[D]')[_winable & (M_REC_SRC != 2)], M_REC_XD.astype('datetime64[D]')[_winable & (M_REC_SRC != 2)])
print(f'business days from the request to the exit of record, where there is one: median {np.median(_xd_lag):.0f}, mean {_xd_lag.mean():.1f}, 90th percentile {np.percentile(_xd_lag, 90):.0f} (the horizon allows {EXIT_RECORD[2]})')
EXIT_RECORD_LABEL = f'{EXIT_RECORD[0]}' + (f', {EXIT_RECORD[1]} print' if 'other' in LADDERS[EXIT_RECORD[0]] else '') + f', h = {EXIT_RECORD[2]}'
print(f'the exit of record on winnable requests: other-side print {float((M_REC_SRC[_winable] == 0).mean()):.1%}, closing mark {float((M_REC_SRC[_winable] == 1).mean()):.1%}, price only {float((M_REC_SRC[_winable] == 2).mean()):.1%}')
fig, ax = plt.subplots(1, 2, figsize=(15, 4.5))
for (nm, pick), g in EXIT_GRID[EXIT_GRID['h'] > 0].groupby(['ladder', 'pick']):
    ax[0].plot(g['h'], g['MAE (bp)'], 'o-', label=f'{nm} ({pick})', lw=1.2); ax[1].plot(g['h'], g['bias (bp)'], 'o-', label=f'{nm} ({pick})', lw=1.2)
ax[0].set_title('MAE against the realised round trip (bp)', fontsize=10); ax[1].set_title('Bias against the realised round trip (bp)', fontsize=10); ax[1].axhline(0, color='k', lw=0.5); ax[0].legend(fontsize=6)
for a_ in ax:
    a_.set_xlabel('horizon (business days)')
savefig('09_exit_grid')
record('exit_grid', horizons=list(EXIT_H), rule=list(EXIT_RULE), record=list(EXIT_RECORD), benchmark_mae=_bench_mae, record_mae=float(_rule['MAE (bp)']), table=flat_records(EXIT_GRID), coverage=flat_records(_cov), seconds=time.perf_counter() - _x_t0)
print(f'[9-1] {time.perf_counter() - _x_t0:.0f}s')

# %%
CELL_T('9. The market move over the holding period: the MMD curve and the factors [2]')
_mm_t0 = time.perf_counter()
_tc = _ex_req.assign(date=BT['date'].to_numpy(), closing_yield_lag1=pd.to_numeric(_ex_req['closing_yield'], errors='coerce'))   # the bond's last panel row strictly before the request date
_ytw, _, _worst = term_characteristics(_tc); _ytw = pd.to_numeric(_ytw, errors='coerce').to_numpy(float); _wmon = pd.to_datetime(_worst).dt.month.to_numpy(float)
_prev_bd = _dn.map(dict(zip(_ud, _ud - BT_BDAY))).to_numpy('datetime64[ns]')


MKT_H = max(EXIT_H)


def _market_path() -> pd.DataFrame:
    """The MMD curve's move in bp at each bond's own point, from the close before the request date to the close of each business day of the holding period (the request date is
    day 1); one row per (bond, request date). The pipeline is called exactly as the factor model calls it (the end date in `date`, the close before the request in `prev_close_date`)."""
    u = pd.DataFrame({'cusip': BT['cusip'].astype(str).to_numpy(), 'req_date': _dn.to_numpy('datetime64[ns]'), 'years_to_worst': _ytw, 'worst_month': _wmon, 'prev_close_date': _prev_bd})
    u = u[np.isfinite(u['years_to_worst']) & (u['years_to_worst'] > 0) & np.isfinite(u['worst_month'])].drop_duplicates(['cusip', 'req_date']).reset_index(drop=True)
    u['worst_month'] = u['worst_month'].astype(int); u['_rid'] = np.arange(len(u)); out = u[['cusip', 'req_date']].rename(columns={'req_date': 'date'})
    for j in range(1, MKT_H + 1):
        ends = pd.Series(h_end(j), index=_dn.to_numpy('datetime64[ns]')); ends = ends[~ends.index.duplicated()]; u['date'] = u['req_date'].map(ends).to_numpy('datetime64[ns]')
        m, _ = mdp.add_benchmark_curve_move(u, PIPE, tenor_col='years_to_worst', forward_month_col='worst_month', prev_date_col='prev_close_date', date_col='date', max_age_days=7)
        out[f'mmd_{j}'] = pd.Series(pd.to_numeric(m['benchmark_move_bp'], errors='coerce').to_numpy(float), index=m['_rid'].to_numpy()).reindex(u['_rid'].to_numpy()).to_numpy(np.float32)
    return out


_mmv = cached('market_path', _market_path, deps=[frame_fingerprint(BT[['cusip', 'date']]), BENCHMARK_FP, float(np.nansum(_ytw)), str(DATA_END.date()), MKT_H], code=[h_end], cfg=('exit_horizons',))
_mmj = pd.DataFrame({'cusip': BT['cusip'].astype(str).to_numpy(), 'date': _dn.to_numpy('datetime64[ns]')}).merge(_mmv.assign(date=to_ns(_mmv['date'])), on=['cusip', 'date'], how='left')
# the curve move by day of the holding period: the bond's own point, else the day's median of its tenor bucket, else the day's median, else zero
MMD_PATH = np.zeros((len(BT), MKT_H), np.float32); MMD_OWN = np.isfinite(_mmj['mmd_1'].to_numpy(float)); _tb_s = np.asarray(_rq_tb).astype(str); _mmd_src = np.zeros(len(BT), np.int8)
for j in range(1, MKT_H + 1):
    mmd = _mmj[f'mmd_{j}'].to_numpy(float); own = np.isfinite(mmd); _tbm = pd.DataFrame({'d': _dn.to_numpy(), 'tb': _tb_s, 'm': mmd}); t1 = _tbm.groupby(['d', 'tb'])['m'].transform('median').to_numpy(float); t2 = _tbm.groupby('d')['m'].transform('median').to_numpy(float)
    MMD_PATH[:, j - 1] = np.where(own, mmd, np.where(np.isfinite(t1), t1, np.where(np.isfinite(t2), t2, 0.0)))
    if j == 1:
        _mmd_src = np.where(own, 0, np.where(np.isfinite(t1), 1, np.where(np.isfinite(t2), 2, 3)))
# the factor part: the bond's loadings at its last residual row strictly before the request date, times the factor returns summed from the request date to the exit
_f_cols = [f'f{j + 1}' for j in range(CFG.selected_k)]
_fday = resid.groupby('date')[_f_cols].first().sort_index(); _fidx = _fday.index.to_numpy('datetime64[ns]'); _fcum = np.vstack([np.zeros(len(_f_cols)), np.cumsum(np.nan_to_num(_fday.to_numpy(float)), axis=0)])
_beta = last_row_before(BT['date'].to_numpy('datetime64[ns]'), BT['cusip'].astype(str).to_numpy(), resid, beta_cols).to_numpy(float); _has_beta = np.isfinite(_beta).all(axis=1)
_i0 = np.searchsorted(_fidx, _dn.to_numpy('datetime64[ns]'), side='left')
_ud_idx = pd.Index(_ud).get_indexer(_dn); _ends_u = np.column_stack([(_ud + BT_BDAY * (j - 1)).to_numpy('datetime64[ns]') for j in range(1, MKT_H + 1)])   # per request day, the date of each day of the holding period


def market_to(xd: np.ndarray) -> np.ndarray:
    """The market's yield move in bp from the close before each request to its exit date: the curve at the bond's point plus beta' sum f over the days held. Zero where there is no exit date.
    (v7.3: the first runs netted the move over the whole horizon, 20 days under the exit of record, from a markout that ended at an exit a few days after the trade.)"""
    out = np.zeros(len(xd)); has = ~np.isnat(xd); r = np.flatnonzero(has)
    for s in range(0, len(r), 200_000):
        rr = r[s:s + 200_000]; j = np.minimum((_ends_u[_ud_idx[rr]] < xd[rr][:, None]).sum(axis=1), MKT_H - 1)
        fac = np.where(_has_beta[rr], (np.nan_to_num(_beta[rr]) * (_fcum[np.searchsorted(_fidx, xd[rr], side='right')] - _fcum[_i0[rr]])).sum(axis=1), 0.0)
        out[rr] = MMD_PATH[rr, j] + fac
    return out


def net_of_market(M: np.ndarray, src: np.ndarray, xd: np.ndarray) -> np.ndarray:
    """The markout less the market's part, M + the market's yield move to the exit's own date, where the exit is a print or a mark; a price-only value has no move in it."""
    return np.where(src == 2, M, M + market_to(xd))


M_REC_N = net_of_market(M_REC_G, M_REC_SRC, M_REC_XD)
M_COMMON_N = pd.Series(np.where(_winable, M_REC_N, np.nan)).groupby(_dn.to_numpy()).transform('median').to_numpy(float)
# ---- the earlier write-up's definition, kept for the reproduction check: the factor move only where the bond has loadings and its own curve move, zero elsewhere, on the Section 6 other-side exit
_h6 = min(BT_H_RECORD, MKT_H); _mmd6 = _mmj[f'mmd_{_h6}'].to_numpy(float); _fac_ok = _has_beta & np.isfinite(_mmd6)
_fac6 = np.where(_has_beta, (np.nan_to_num(_beta) * (_fcum[np.searchsorted(_fidx, h_end(_h6), side='right')] - _fcum[_i0])).sum(axis=1), 0.0)
M_FAC_V6 = np.where(_fac_ok, -(_fac6 + np.nan_to_num(_mmd6)), 0.0); M_OTHER_NET_V6 = BT['M_other'].to_numpy(float) - M_FAC_V6
_mo = BT['M_other'].to_numpy(float); _sl_ok = _winable & _fac_ok & np.isfinite(_mo)
_slope_v6 = float(np.polyfit(M_FAC_V6[_sl_ok], _mo[_sl_ok], 1)[0]) if _sl_ok.sum() > 30 and np.std(M_FAC_V6[_sl_ok]) > 0 else np.nan
_h = EXIT_RECORD[2]; _mk_ok = _winable & (M_REC_SRC != 2) & np.isfinite(M_REC_G); _mk = -market_to(M_REC_XD)
MARKET_AUDIT = {'curve move at the bond\'s own point': float((_mmd_src[_winable] == 0).mean()), 'day x tenor bucket median': float((_mmd_src[_winable] == 1).mean()), 'day median': float((_mmd_src[_winable] == 2).mean()), 'none (zero)': float((_mmd_src[_winable] == 3).mean()),
                'factor loadings': float(_has_beta[_winable].mean()), 'slope of the gross markout on the market move': float(np.polyfit(_mk[_mk_ok], M_REC_G[_mk_ok], 1)[0]) if _mk_ok.sum() > 30 and np.std(_mk[_mk_ok]) > 0 else np.nan,
                'sd of the markout, gross (bp)': float(np.nanstd(M_REC_G[_mk_ok])), 'sd of the markout, net (bp)': float(np.nanstd(M_REC_N[_mk_ok])), 'sd of the market move to the exit (bp)': float(np.nanstd(_mk[_mk_ok]))}
print(f'The market move from the request to the exit of record (its own date, inside h = {_h}), winnable requests:', {k: round(v, 4) for k, v in MARKET_AUDIT.items()})
print(f'Reproduction check, the earlier write-up\'s factor move (h = {_h6}, loadings and own curve point only): on {float(_fac_ok[_winable].mean()):.4f} of winnable requests (write-up 0.2807), slope of the other-side markout on it {_slope_v6:.4f} (write-up 0.7093)')
_mkm = pd.DataFrame({'month': BT['month'].to_numpy()[_winable], 'gross': M_REC_G[_winable], 'net': M_REC_N[_winable], 'market': _mk[_winable], 'common': M_COMMON_N[_winable]}).groupby('month').agg(**{'markout of record, gross (bp)': ('gross', 'mean'), 'market move, as a markout (bp)': ('market', 'mean'), 'markout of record, net (bp)': ('net', 'mean'), 'common markout, net (bp)': ('common', 'mean')})
print('The markout of record by month on winnable requests, gross and net of the market:'); display(_mkm.round(3))
record('market_move', audit=MARKET_AUDIT, v6_factor_coverage=float(_fac_ok[_winable].mean()), v6_slope=_slope_v6, by_month=flat_records(_mkm), seconds=time.perf_counter() - _mm_t0)
print(f'[9-2] {time.perf_counter() - _mm_t0:.0f}s')

# %% [markdown]
# ## 10. Exact prices: the thresholds and the level of a quote through the pricing service
#
# Section 5 turns the cover's and the print's logged prices into yields along the DV01 tangent at our logged quote. That is exact at the quote and
# drifts with distance, and a policy that moves the quote by tens of bp (the formula without the manual charge does) is scored at exactly the distances
# where the tangent is worst. This section replaces the tangent with the service wherever the service answers.
#
# - **The anchor.** `A` is the service's price at our logged yield and settle date. The gap `our logged price - A` is the convention gap between
#   production and the service at that quote; every other price is shifted by it before it is sent, so the gap cancels.
# - **The threshold.** The price to beat `p†` is the cover price on a cover win (never above our own price) and the print's price on a lost request.
#   `y_s = price2yield(p† - (our price - A))` and the threshold is `max(y_s, our yield)` on a cover win and `min(y_s, our yield - 1e-6)` on a lost
#   request, so production's own outcome is reproduced by construction; a threshold is "clamped" when `y_s` falls on the wrong side of our quote. Where
#   the service has no answer the tangent threshold stays. The replay of production is asserted again on the new thresholds.
# - **The level of a quote.** A policy's winning quote `y` is priced by the service and expressed in the logged quote's convention:
#   `e = y_l - (p(y) - A) / DV01 / 100`. The price term of its P&L is `100 (e - y_trade)`, so every cent is a price difference. A quote at the logged
#   yield is the logged quote (source 0); a priced quote is source 1; a quote the service cannot price is valued on the tangent (source 2) and counted,
#   with the cause.
#
# **The validity gate** of the scoring sections reads these sources: a policy whose wins are valued on the tangent, or decided on a clamped or tangent
# threshold, on more than `CFG.gate_max` of its wins is flagged. The scoring population (Section 12) removes the requests whose own logged data
# cannot be put in price space exactly, so what is left for the gate is the service not pricing a moved quote.

# %%
CELL_T('10. Exact prices: the anchor, the thresholds, the level of a quote [1]')
_q_t0 = time.perf_counter()
_yl = BT['finalquoteyield'].to_numpy(float); _pl = BT['our_px'].to_numpy(float); _settle = BT['settle'].astype(str).to_numpy(); _cus = BT['cusip'].astype(str).to_numpy()
_cov_px = BT['cover_px'].to_numpy(float); _prt_px = BT['msrb_px'].to_numpy(float); _thr_src = BT['threshold_source'].astype(str).to_numpy()


def svc(endpoint: str, cus, val, stl, quiet: bool = False) -> pd.DataFrame:
    """The service's (price, yield, dv01) for each input row, NaN where the value is missing or the service has no number; inputs are rounded to 6 decimals and asked once."""
    q = pd.DataFrame({'cusip': np.asarray(cus).astype(str), 'value': np.round(np.asarray(val, float), 6), 'settle': np.asarray(stl).astype(str)}); ok = np.isfinite(q['value'].to_numpy())
    out = pd.DataFrame({'price': np.full(len(q), np.nan), 'yield': np.full(len(q), np.nan), 'dv01': np.full(len(q), np.nan)})
    if ok.any():
        a = bt_pricing(endpoint, q[ok], quiet=quiet); a = a.assign(cusip=a['cusip'].astype(str), value=pd.to_numeric(a['value'], errors='coerce').round(6), settle=a['settle'].astype(str)).drop_duplicates(['cusip', 'value', 'settle'])
        j = q[ok].merge(a[['cusip', 'value', 'settle', 'price', 'yield', 'dv01']], on=['cusip', 'value', 'settle'], how='left')
        out.loc[ok, ['price', 'yield', 'dv01']] = j[['price', 'yield', 'dv01']].apply(pd.to_numeric, errors='coerce').to_numpy(float)
    return out


# ---- the anchor: the service's price at our logged yield, on every winnable request
_A = np.full(N, np.nan); _wr = np.flatnonzero(_winable); _A[_wr] = svc('yield2price', _cus[_wr], _yl[_wr], _settle[_wr])['price'].to_numpy(float)
_HAS_A = np.isfinite(_A); _EQ_OK = np.isfinite(_yl) & np.isfinite(_pl) & np.isfinite(_dvp) & (_dvp > 0)
# ---- the thresholds through the service
_is_cw = _winable & (_grp == 'won, cover'); _is_lp = _winable & (_grp == 'lost, printed') & (_thr_src == 'print price')
_pdag = np.where(_is_cw, np.minimum(_cov_px, _pl), np.where(_is_lp, _prt_px, np.nan)); _ask = (_is_cw | _is_lp) & _HAS_A & np.isfinite(_pl) & np.isfinite(_pdag)
_ys = np.full(N, np.nan); _ar = np.flatnonzero(_ask); _tgt_px = _pdag - (_pl - _A); _ys[_ar] = svc('price2yield', _cus[_ar], _tgt_px[_ar], _settle[_ar])['yield'].to_numpy(float)
_got = np.isfinite(_ys); _thr_lin = _thr.copy()
_clamp = (_is_cw & _got & (_ys < _yl) & (_cov_px < _pl)) | (_is_lp & _got & (_ys >= _yl))
_thr_q = np.where(_is_cw & _got, np.maximum(_ys, _yl), np.where(_is_lp & _got, np.minimum(_ys, _yl - 1e-6), _thr_lin))
THR_KIND = np.select([~_winable, _grp == 'won, no cover', _clamp, (_is_cw | _is_lp) & _got], ['not winnable', 'our quote', 'service, clamped', 'service'], 'tangent (no answer)')
_thr = _thr_q                                                                                    # every win rule below reads the exact thresholds
assert (bt_win_fast(_all, _y_van) == _wlog).all(), 'production is not reproduced on the exact thresholds'
THR_CLEAN = np.isin(THR_KIND, ['service', 'our quote'])
_tk = pd.crosstab(pd.Series(_grp[_winable], name='group'), pd.Series(THR_KIND[_winable], name='threshold'), normalize='index')
print(f'the anchor price exists on {int(_HAS_A[_winable].sum()):,} of {int(_winable.sum()):,} winnable requests ({_HAS_A[_winable].mean():.2%}); thresholds through the service on {int(((_is_cw | _is_lp) & _got).sum()):,}, clamped {int(_clamp.sum()):,} '
      f'(write-up: 1,628,806 with an anchor, 1,618,039 through the service, 1,028 clamped)')
print('The threshold of each winnable request, by group and kind (share of the group):'); display(_tk.round(4))
_sh = 100.0 * (_thr_q - _thr_lin); _shm = (_is_cw | _is_lp) & _got & ~_clamp
THR_SHIFT = pd.DataFrame({'group': _grp[_shm], 'shift': _sh[_shm], 'dist': 100.0 * np.abs(_thr_lin - _yl)[_shm]}).groupby('group').agg(**{'requests': ('shift', 'size'), 'exact - tangent, median (bp)': ('shift', 'median'), 'p5 (bp)': ('shift', lambda s: s.quantile(0.05)), 'p95 (bp)': ('shift', lambda s: s.quantile(0.95)),
                                                                                                                                        '|shift| > 1 bp': ('shift', lambda s: (s.abs() > 1.0).mean()), 'distance from our quote, median (bp)': ('dist', 'median')})
print('How far the exact threshold sits from the tangent one:'); display(THR_SHIFT.round(4))
# ---- the round trip: the service's price at the exact threshold against the price it was asked to match
_rt = np.flatnonzero(_shm); _rt = np.sort(RNG.choice(_rt, min(CFG.rt_check_sample, len(_rt)), replace=False)) if len(_rt) else _rt
_rt_px = svc('yield2price', _cus[_rt], _ys[_rt], _settle[_rt], quiet=True)['price'].to_numpy(float) if len(_rt) else np.zeros(0); _rt_err = 100.0 * (_rt_px - _tgt_px[_rt])
RT_AUDIT = {'sample': int(len(_rt)), 'priced': float(np.isfinite(_rt_err).mean()) if len(_rt) else np.nan, 'within 0.1 cent': float((np.abs(_rt_err[np.isfinite(_rt_err)]) <= 0.1).mean()) if np.isfinite(_rt_err).any() else np.nan,
            '|error| p99 (cents)': float(np.nanpercentile(np.abs(_rt_err), 99)) if np.isfinite(_rt_err).any() else np.nan}
print('Round trip (yield2price at the exact threshold against the price sent to price2yield; write-up: 0.9965 within 0.1 cent):', {k: round(v, 4) if isinstance(v, float) else v for k, v in RT_AUDIT.items()})
EQ_CAUSES = {0: 'none', 1: 'no anchor price', 2: 'logged yield or bid price missing', 3: 'DV01 missing or not positive', 4: 'the service has no number for the quote', 5: 'the quote is not finite'}


def bt_eq(rows: np.ndarray, y: np.ndarray, win: np.ndarray, quiet: bool = True) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The level of each winning quote in the logged quote's convention, exact in price: e = y_l - (p(y) - A) / DV01 / 100 with p(y) from the service.
    Source 0 = the logged quote itself, 1 = the service, 2 = the tangent (e = y) with its cause in EQ_CAUSES, -1 = not a win."""
    e = np.full(len(rows), np.nan); src = np.full(len(rows), -1, np.int8); cause = np.zeros(len(rows), np.int8); w = np.flatnonzero(win)
    if not len(w):
        return e, src, cause
    r = rows[w]; yw = np.asarray(y, float)[w]; same = np.round(yw, 6) == np.round(_yl[r], 6)
    c = np.select([~np.isfinite(yw), ~(np.isfinite(_yl[r]) & np.isfinite(_pl[r])), ~(np.isfinite(_dvp[r]) & (_dvp[r] > 0)), ~_HAS_A[r]], [5, 2, 3, 1], 0).astype(np.int8); ask = ~same & (c == 0); es = np.full(len(w), np.nan)
    if ask.any():
        p = svc('yield2price', _cus[r[ask]], yw[ask], _settle[r[ask]], quiet=quiet)['price'].to_numpy(float); es[ask] = _yl[r[ask]] - (p - _A[r[ask]]) / _dvp[r[ask]] / 100.0
    got = ask & np.isfinite(es); c = np.where(ask & ~got, 4, c).astype(np.int8)
    e[w] = np.where(same, _yl[r], np.where(got, es, yw)); src[w] = np.where(same, 0, np.where(got, 1, 2)); cause[w] = np.where(same | got, 0, c)
    return e, src, cause


_e0, _s0, _ = bt_eq(_all, _y_van, _wlog)
print(f'production\'s own wins: the replayed quote is the logged quote to 6 decimals on {float((_s0[_wlog] == 0).mean()):.2%}, priced by the service on {float((_s0[_wlog] == 1).mean()):.2%}, on the tangent on {float((_s0[_wlog] == 2).mean()):.2%} '
      f'(production is scored at its replayed quote, like every other policy, so a replay within tolerance but not exact is priced, not assumed)')
record('exact_prices', anchors=int(_HAS_A[_winable].sum()), winnable=int(_winable.sum()), through_service=int(((_is_cw | _is_lp) & _got).sum()), clamped=int(_clamp.sum()), kinds=flat_records(_tk), shift=flat_records(THR_SHIFT), round_trip=RT_AUDIT, seconds=time.perf_counter() - _q_t0)
print(f'[10-1] {time.perf_counter() - _q_t0:.0f}s')

# %% [markdown]
# ## 11. The band term: a frozen scale, a trailing centre, and a form with no monthly ratio in it
#
# The band enters the charge as a credit on bonds whose band is wider than a centre and a charge on bonds whose band is narrower (the sign the
# v1.0.2 run pointed to: the street's winning trades richen most on wide bands):
#
# `b = k_credit (X - C)+ / X_ref - k_charge (C - X)+ / X_ref`, and the optimizer's charge becomes `c + b`.
#
# `X` is the bond's band, `C` the centre (the median `X` of the winnable requests of the previous 20 request days, strictly before the request date) and
# `X_ref` a scale frozen once, the median `X` of the reference month, so `k` reads as bp at a typical distance and nothing is re-estimated in the
# months that are scored.
#
# **Two forms of `X`.** The earlier notebooks used `W`, the next-day half-width times a scale ratio re-estimated every month. That ratio steps at
# each month boundary while the trailing centre still holds last month's scale, so for the first weeks of a month the split between charged and
# credited bonds is set by the step, not by the bonds (July: 16.7% charged and 5.8% credited; October: 10.1% and 19.7%). The form of record here is
# the raw next-day half-width `h`, with no ratio in it: the term is a ratio of `h` to `h`, so a common scale would cancel anyway. The `W` form is kept
# beside it, with the centre on the test-month days as before, for the reproduction check, and the table below shows the two splits by month.

# %%
CELL_T('11. The band term: frozen scale, trailing centre, two forms [1]')
_b_t0 = time.perf_counter()
_qc = [f'q_residual_ls_{t:02d}' for t in QG_TAUS]; assert all(c in QREQ for c in _qc), 'the residual location-scale quantiles are missing'
_Qm = -QREQ[_qc].to_numpy(float)[:, ::-1]; _H0 = (_Qm[:, _hi_j] - _Qm[:, _lo_j]) / 2.0; _H0[~(_H0 > 0)] = np.nan      # the raw next-day half-width of the 80% band (bp), no scale ratio
WC_CENTER_DAYS = int(CFG.wc_center_days); _dnv = _dn.to_numpy('datetime64[ns]')


def trailing_centre(x: np.ndarray, on: np.ndarray) -> tuple[np.ndarray, pd.DataFrame]:
    """Per request on the days in `on`: the median of x over the winnable requests with a value on the previous WC_CENTER_DAYS such days, strictly before its date.
    Returns the centre and, per day, the first and last date used and the count, which is the point-in-time audit."""
    idx = np.flatnonzero(_winable & np.isfinite(x) & on); key = _dnv[idx]; order = np.argsort(key, kind='stable'); idx, key = idx[order], key[order]
    days = np.unique(_dnv[on]); st = np.searchsorted(key, days, side='left'); c_d = np.full(len(days), np.nan); aud = []
    for i in range(len(days)):
        lo = max(0, i - WC_CENTER_DAYS); rows = idx[st[lo]:st[i]] if i > 0 else idx[:0]   # the rows of days lo .. i-1: strictly before day i
        if len(rows):
            c_d[i] = float(np.median(x[rows])); aud.append((days[i], _dnv[rows].min(), _dnv[rows].max(), len(rows), i - lo))
    C = np.full(N, np.nan); pos = np.searchsorted(days, _dnv[on]); C[on] = c_d[pos]
    return C, pd.DataFrame(aud, columns=['day', 'first date used', 'last date used', 'requests', 'days'])


C_H, _aud_h = trailing_centre(_H0, np.isin(_dnv, np.unique(_dnv[np.isfinite(_H0)])))   # the raw form: every request day from the first band, so the centre is warm before the first test month
C_W, _aud_w = trailing_centre(_W0, _tm)                                # the W form of the earlier notebooks: the centre on the test-month days
for _a in (_aud_h, _aud_w):
    assert (_a['last date used'] < _a['day']).all(), 'the centre of a day uses a request of that day or later'
WREF_M = CFG.wref_month if CFG.wref_month in TEST_M else TEST_M[0]; EVAL_M = [m for m in TEST_M if m > WREF_M] or TEST_M
if WREF_M != CFG.wref_month:
    print(f'NOTE: the reference month {CFG.wref_month} is not a test month here; the first test month {WREF_M} is used')
_ref = (_month == WREF_M) & _winable; H_REF = float(np.nanmedian(_H0[_ref])); W_REF = float(np.nanmedian(_W0[_ref])); _eval = np.isin(_month, EVAL_M)
TERM = {'raw': (_H0, C_H, H_REF), 'calibrated': (_W0, C_W, W_REF)}; TERM_OF_RECORD = CFG.band_term; assert TERM_OF_RECORD in TERM


def policy_b(k_charge: float, k_credit: float, term: str = TERM_OF_RECORD) -> np.ndarray:
    """The band term in bp, added to the optimizer's charge: positive is a credit (a tighter bid) on bands wider than the centre, negative a charge on narrower ones. NaN without a band or a centre."""
    X, C, R = TERM[term]; return (k_credit * np.clip(X - C, 0.0, None) - k_charge * np.clip(C - X, 0.0, None)) / R


print(f'frozen scales from {WREF_M}: h_ref {H_REF:.3f} bp (raw half-width), W_ref {W_REF:.3f} bp (calibrated; write-up 16.112) | scored months {EVAL_M[0]}..{EVAL_M[-1]} | term of record: {TERM_OF_RECORD}')
_rows = []
for nm, (X, C, R) in TERM.items():
    for m in TEST_M:
        s = _tmw & (_month == m); has = np.isfinite(X[s]) & np.isfinite(C[s])
        _rows.append({'form': nm, 'month': m, 'requests': int(s.sum()), 'with a term': float(has.mean()), 'charged (band below the centre)': float((X[s] < C[s]).mean()), 'credited (band above the centre)': float((X[s] > C[s]).mean()),
                      'band, median (bp)': float(np.nanmedian(X[s])), 'centre, median (bp)': float(np.nanmedian(C[s])), 'term at k = 1, 1: p5 (bp)': float(np.nanpercentile(policy_b(1, 1, nm)[s], 5)) if has.any() else np.nan,
                      'p95 (bp)': float(np.nanpercentile(policy_b(1, 1, nm)[s], 95)) if has.any() else np.nan})
BAND_SPLIT = pd.DataFrame(_rows).set_index(['form', 'month'])
print('The split between charged and credited requests by month, the two forms (a split that swings from month to month in the calibrated form and not in the raw one is the scale ratio stepping, not the bonds):'); display(BAND_SPLIT.round(4))
print('Point-in-time audit of the centre (asserted: the last date used is before the day), first and last days of each form:')
display(pd.concat([_aud_h.iloc[[0, -1]].assign(form='raw'), _aud_w.iloc[[0, -1]].assign(form='calibrated')]).set_index('form'))
fig, ax = plt.subplots(1, 2, figsize=(17, 4.5))
for a_, (nm, (X, C, R)) in zip(ax, TERM.items()):
    d_ = pd.DataFrame({'d': _dnv[_tmw], 'cr': (X[_tmw] > C[_tmw]).astype(float), 'chg': (X[_tmw] < C[_tmw]).astype(float)}).groupby('d').mean()
    a_.plot(d_.index, d_['cr'], color=C_GREEN, lw=1.0, label='credited'); a_.plot(d_.index, d_['chg'], color=C_RED, lw=1.0, label='charged'); a_.set_ylim(0, 1); a_.legend(fontsize=8)
    for m in TEST_M:
        a_.axvline(pd.Timestamp(m + '-01'), color='k', lw=0.4, ls=':')
    a_.set_title(f'Share of winnable requests charged and credited by day: the {nm} form', fontsize=10)
savefig('11_band_split')
_swing = BAND_SPLIT['credited (band above the centre)'].groupby('form').agg(lambda s: float(s.max() - s.min()))
record('band_term', wref_month=WREF_M, eval_months=EVAL_M, h_ref=H_REF, w_ref=W_REF, term_of_record=TERM_OF_RECORD, split=flat_records(BAND_SPLIT), credited_share_range_by_form=_swing.round(4).to_dict(), seconds=time.perf_counter() - _b_t0)
print(f'range of the monthly credited share: {_swing.round(4).to_dict()} | [11-1] {time.perf_counter() - _b_t0:.0f}s')

# %% [markdown]
# ## 12. Scoring: one population for every policy, and the band term with the manual charge kept
#
# **The population.** A policy's win can only be valued exactly where the logged quote has a price, a DV01 and an anchor price from the service, and
# only decided exactly where the request's own threshold is exact (the cover or the print priced through the service and on the right side of our
# quote, or our own quote). The earlier write-up scored every winnable request and let the others fall back to the tangent, which is where its validity
# gate failed (1.35% to 1.44% of wins valued on the tangent, 0.52% to 0.54% decided on a threshold that was not exact, against a 0.5% limit). Here those
# requests are removed for every policy alike, production included, by criteria that depend only on the logs and on the service's answers at the
# logged prices, never on a policy; production's win count on the same requests is the target of every levelling. What is left for the gate to catch
# is the service not pricing a moved quote, which is the only cause a rerun can cure. The removed share is printed by month and by cause.
#
# **A policy** is a charge per request put through production's own optimizer on production's own curve, plus the logged loading. Its quote is cached
# on disk under its own name and inputs, so a rerun reads it; the valuation of its wins is recomputed from the price store every run, so no cached
# result can hold a stale price.
#
# **A pair** is two policies on identical requests. `D(A, B)` is the mean difference of their P&L in bp per request (a request a policy does not win
# counts zero), with a week-clustered t, a request-day block bootstrap interval, the months it is positive, and dollars a month. The P&L of a win is
# `100 (e - y_trade) + M`; the valuations differ only in `M`: zero ("exact price", what is certain on the day), the exit of record net of the market
# (Section 9), the same gross, the day's common net markout, and the comparable-bond bucket exit that the v1.0.x runs called the record.
#
# **Cover in price, sign as in the scoreboards:** the cover change on kept wins is in cents per 100 par against the base policy, and *minus is better*
# (less left on the table). The price paid over the print on new wins is in the same unit.
#
# **Stage B, the band term with the manual charge kept.** The four pairs of the earlier write-up, in both forms, against production as it is: wins
# kept, new wins, the cover change on kept wins, the price paid over the print, and `D` against production. The contract a setting must meet to be
# worth building on is printed beside each: keep at least `retention_floor` of production's wins, win at least as many, and take at least
# `saving_target_cents` off the cover on the kept wins.

# %%
CELL_T('12. Scoring: the population, a policy, a pair [1]')
_s_t0 = time.perf_counter()
S_OK = _winable & _EQ_OK & _HAS_A & THR_CLEAN
_exc = np.select([~_winable, ~(np.isfinite(_yl) & np.isfinite(_pl)), ~(np.isfinite(_dvp) & (_dvp > 0)), ~_HAS_A, ~THR_CLEAN], ['not winnable', 'logged yield or bid price missing', 'DV01 missing or not positive', 'no anchor price from the service',
                                                                                                                         'threshold not exact (no print price, clamped, or no answer from the service)'], 'in the population')
POP = pd.DataFrame({'month': _month[_tmw], 'in': S_OK[_tmw], 'won': _wlog[_tmw], 'cause': _exc[_tmw]})
POP_M = POP.groupby('month').agg(**{'winnable requests': ('in', 'size'), 'in the population': ('in', 'mean'), 'production wins': ('won', 'sum')}); POP_M['production wins in the population'] = POP[POP['won']].groupby('month')['in'].mean()
print('The scoring population by test month (the same requests for every policy):'); display(POP_M.round(4))
print('... the winnable test requests by cause of exclusion:', POP['cause'].value_counts(normalize=True).round(5).to_dict())
ROWS_S = np.flatnonzero(_tm & S_OK); ROWS_V6 = _tm_rows.copy()
VAL = {'exact price': np.zeros(N), 'record, net of the market': M_REC_N, 'record, gross': M_REC_G, 'common, net': M_COMMON_N, 'bucket exit (v1.0.x record)': _M_REC}; VAL_REC = 'record, net of the market'
_q_fp = frame_fingerprint(BT, ['charges_level', 'liquiditycharge', 'riskcharge', 'signalyield', 'adj_yield', 'pfill_key', 'pfill_file'])
_USD_TRIM = np.minimum(_usd, np.nanquantile(_usd[_winable], CFG.dv01_trim_q)) if np.isfinite(_usd[_winable]).any() else _usd
_day_code, _day_levels = pd.factorize(pd.Series(_dnv), sort=True); _BOOT = {}


def rpl_level(y0: np.ndarray, rows: np.ndarray, target_w: np.ndarray) -> tuple[np.ndarray, pd.DataFrame]:
    """Per month of `rows`, the flat yield shift d in [-R, +R] (bisection) that brings the policy's win count to the target's; wins fall as d rises. The endpoint
    closer to the target is kept. Returns the shift per row and, per month, the level in bp (positive = a wider bid), the wins, the target and the mismatch in pp of requests."""
    mo, mi = np.unique(_mo_code[rows], return_inverse=True); nM = len(mo); tgt = np.bincount(mi, weights=target_w.astype(float), minlength=nM); n = np.bincount(mi, minlength=nM)
    lo, hi = np.full(nM, -float(CFG.rpl_level_range)), np.full(nM, float(CFG.rpl_level_range))

    def cnt(d: np.ndarray) -> np.ndarray:
        return np.bincount(mi, weights=bt_win_fast(rows, y0 + d[mi]).astype(float), minlength=nM)
    for _ in range(int(CFG.rpl_level_iters)):
        mid = (lo + hi) / 2.0; many = cnt(mid) > tgt; lo = np.where(many, mid, lo); hi = np.where(many, hi, mid)
    c_lo, c_hi = cnt(lo), cnt(hi); d = np.where(np.abs(c_lo - tgt) <= np.abs(c_hi - tgt), lo, hi); c = np.where(np.abs(c_lo - tgt) <= np.abs(c_hi - tgt), c_lo, c_hi)
    return d[mi], pd.DataFrame({'month': np.asarray(_mo_levels)[mo], 'level (bp)': 100.0 * d, 'wins': c.astype(int), 'target': tgt.astype(int), 'mismatch (pp)': 100.0 * (c - tgt) / np.maximum(n, 1)}).set_index('month')


def run_policy(name: str, charges: np.ndarray | None = None, rows: np.ndarray | None = None, level: bool = False, tag: str = 'S') -> dict:
    """A policy on `rows`: production's optimizer with `charges` (None = production's own quote), levelled month by month to production's win count if asked. The
    quote is cached under the policy's name and inputs; the wins and their exact levels are computed here from the thresholds and the price store."""
    rows = ROWS_S if rows is None else rows
    if charges is None:
        y = _y_van[rows]; lv = pd.DataFrame(); raw = float(_wlog[rows][_eval[rows]].mean())
    else:
        ch = np.asarray(charges, float)[rows]

        def _quote() -> pd.DataFrame:
            y0 = bt_final(requote(rows, ch), rows); sh = rpl_level(y0, rows, _wlog[rows])[0] if level else np.zeros(len(rows))
            return pd.DataFrame({'y0': y0, 'shift': sh})
        key = f'{tag}|{name}|{"levelled" if level else "raw"}'
        f = cached('pol_' + hashlib.sha1(key.encode()).hexdigest()[:12], _quote, quiet=True, deps=[_q_fp, key, float(np.nansum(ch)), int(len(rows)), int(rows.sum()), float(np.nansum(_thr[rows])) if level else 0.0, int(CFG.rpl_level_iters), float(CFG.rpl_level_range)],
                   code=[requote, bt_optimize, rpl_level])
        y = f['y0'].to_numpy(float) + f['shift'].to_numpy(float)
        lv = rpl_level(f['y0'].to_numpy(float), rows, _wlog[rows])[1] if level else pd.DataFrame(); raw = float(bt_win_fast(rows, f['y0'].to_numpy(float))[_eval[rows]].mean())
    w = bt_win_fast(rows, y); e, src, cause = bt_eq(rows, y, w)
    return {'name': name, 'rows': rows, 'w': w, 'e': e, 'src': src, 'cause': cause, 'levels': lv, 'raw win rate': raw}   # raw win rate: on the scored months, before any levelling


def policy_log(what: str) -> None:
    c = [x for x in CACHE_LOG if x['stage'].startswith('pol_') and x['cell'] == _CELL_STATE['label']]
    print(f'{what}: {len(c)} policy quotes, {sum(x["status"] == "reused" for x in c)} read from the cache, {sum(x["status"] != "reused" for x in c)} computed in {sum(x["seconds"] for x in c if x["status"] != "reused"):.0f}s')


def pnl(p: dict, M: np.ndarray) -> np.ndarray:
    """bp per request: the price term plus the markout on a win, zero on a request not won; NaN where a win has no value under M."""
    r = p['rows']; return np.where(p['w'], 100.0 * (p['e'] - _y_tr[r]) + M[r], 0.0)


def _boot_idx(n_days: int) -> np.ndarray:
    if n_days not in _BOOT:
        _BOOT[n_days] = np.random.default_rng(CFG.seed).integers(0, n_days, size=(int(CFG.bootstrap_reps), n_days))
    return _BOOT[n_days]


def _day_sums(x: np.ndarray, ok: np.ndarray, r: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    c = _day_code[r][ok]; s = np.bincount(c, weights=x[ok], minlength=len(_day_levels)); n = np.bincount(c, minlength=len(_day_levels)); has = n > 0; return s[has], n[has].astype(float)


def d_stats(pa: dict, pb: dict, M: np.ndarray, mask: np.ndarray | None = None) -> dict:
    """D(A, B) on the rows where both P&Ls have a value: mean bp per request, week-clustered t, request-day bootstrap 5th and 95th percentile of the mean, months positive, dollars a month."""
    r = pa['rows']; m = _eval[r] if mask is None else mask; d = pnl(pa, M) - pnl(pb, M); ok = np.isfinite(d) & m
    if ok.sum() < 4:
        return {'D (bp)': np.nan, 't': np.nan, 'p5': np.nan, 'p95': np.nan, 'months positive': '', '$k per month': np.nan, '$k per month, DV01 trimmed': np.nan, 'coverage': 0.0, 'sum': 0.0}
    bym = pd.Series(d[ok]).groupby(_month[r][ok]).sum(); nm = max(len(bym), 1); s, n = _day_sums(d, ok, r); bi = _boot_idx(len(s)); bm = s[bi].sum(1) / n[bi].sum(1)
    return {'D (bp)': float(d[ok].mean()), 't': cluster_t(np.where(ok, d, np.nan), _wk_code[r], len(_wk_levels)), 'p5': float(np.percentile(bm, 5)), 'p95': float(np.percentile(bm, 95)), 'months positive': f'{int((bym > 0).sum())} of {nm}',
            '$k per month': float(np.nansum(d[ok] * _usd[r][ok]) / nm / 1e3), '$k per month, DV01 trimmed': float(np.nansum(d[ok] * _USD_TRIM[r][ok]) / nm / 1e3), 'coverage': float(ok.sum() / max(m.sum(), 1)), 'sum': float(d[ok].sum())}


def capture(pv: dict, pm: dict, pf: dict, M: np.ndarray, mask: np.ndarray | None = None) -> dict:
    """Sum D(V, F) / sum D(PM, F) on the rows where all three have a value, with the bootstrap interval of the ratio. The ratio is only a share of something when the
    denominator is positive, so it is reported only where the bootstrap 5th percentile of sum D(PM, F) is above zero."""
    r = pv['rows']; m = _eval[r] if mask is None else mask; f = pnl(pf, M); dv = pnl(pv, M) - f; dp = pnl(pm, M) - f; ok = np.isfinite(dv) & np.isfinite(dp) & m
    if ok.sum() < 4:
        return {'capture': np.nan, 'capture p5': np.nan, 'capture p95': np.nan, 'readable': False}
    sv, _ = _day_sums(dv, ok, r); sp, _ = _day_sums(dp, ok, r); bi = _boot_idx(len(sv)); bp = sp[bi].sum(1); bv = sv[bi].sum(1); readable = bool(np.percentile(bp, 5) > 0)
    rt = bv / np.where(bp != 0, bp, np.nan)
    return {'capture': float(sv.sum() / sp.sum()) if sp.sum() != 0 else np.nan, 'capture p5': float(np.nanpercentile(rt, 5)) if readable else np.nan, 'capture p95': float(np.nanpercentile(rt, 95)) if readable else np.nan, 'readable': readable}


def facts(pa: dict, pb: dict, mask: np.ndarray | None = None) -> dict:
    """Policy A against base B on identical requests: wins, the cover change on the kept wins and the price paid over the print on the new ones (cents per 100 par), and the gate shares."""
    r = pa['rows']; m = _eval[r] if mask is None else mask; wa, wb = pa['w'] & m, pb['w'] & m; both = wa & wb; new = wa & ~wb; lp = new & (_grp[r] == 'lost, printed'); nm = max(len(np.unique(_month[r][m])), 1)
    de = np.where(both, pa['e'] - pb['e'], np.nan); over = np.where(lp, _y_tr[r] - pa['e'], np.nan); cents = 1e4 * _dvp[r]; nw = max(int(wa.sum()), 1)
    return {'requests': int(m.sum()), 'wins': int(wa.sum()), 'wins, base': int(wb.sum()), 'win rate': float(wa.sum() / max(m.sum(), 1)), 'win rate, base': float(wb.sum() / max(m.sum(), 1)), 'wins kept': int(both.sum()), 'kept share': float(both.sum() / max(wb.sum(), 1)),
            'new wins': int(new.sum()), 'new wins over a print': int(lp.sum()), 'net wins': int(wa.sum() - wb.sum()),
            'cover change on kept wins (cents per 100 par)': float(-np.nanmean(de * cents)) if both.any() else np.nan, 'cover change on kept wins ($ per fill)': float(-np.nanmean(de * 100.0 * _usd[r])) if both.any() else np.nan,
            'cover change on kept wins ($k per month)': float(-np.nansum(de * 100.0 * _usd[r]) / nm / 1e3), 'paid over the print on new wins (cents per 100 par)': float(np.nanmean(over * cents)) if lp.any() else np.nan,
            'paid over the print on new wins ($k per month)': float(np.nansum(over * 100.0 * _usd[r]) / nm / 1e3), 'valued on the tangent': float((pa['src'][wa] == 2).sum() / nw), 'decided on a clamped or tangent threshold': float((~THR_CLEAN[r][wa]).sum() / nw),
            'tangent causes': {EQ_CAUSES[int(k)]: int(v) for k, v in zip(*np.unique(pa['cause'][wa & (pa['src'] == 2)], return_counts=True))}}


def gate_line(f: dict) -> str:
    bad = max(f['valued on the tangent'], f['decided on a clamped or tangent threshold']) > CFG.gate_max
    return (f'{"GATE EXCEEDED" if bad else "gate ok"}: {f["valued on the tangent"]:.2%} of wins valued on the tangent (causes {f["tangent causes"] or "none"}), {f["decided on a clamped or tangent threshold"]:.2%} decided on a clamped or tangent threshold '
            f'(limit {CFG.gate_max:.2%} each)' + ('. A tangent value means the service did not price that quote; see the pricing log at the end for whether it was down or the bond is not priceable' if bad else ''))


PM = run_policy('production')
assert (PM['w'] == _wlog[ROWS_S]).all()
_pf = facts(PM, PM)
print(f'production on the scoring population, {EVAL_M[0]}..{EVAL_M[-1]}: {_pf["wins"]:,} wins of {_pf["requests"]:,} requests ({_pf["win rate"]:.2%}) | {gate_line(_pf)}')
record('population', by_month=flat_records(POP_M), causes=POP['cause'].value_counts(normalize=True).round(6).to_dict(), rows=int(len(ROWS_S)), production_wins=_pf['wins'], production_win_rate=_pf['win rate'])
print(f'[12-1] {time.perf_counter() - _s_t0:.0f}s')

# %%
CELL_T('12. Stage B: the band term with the manual charge kept, four pairs, two forms [2]')
_e_t0 = time.perf_counter()
EVAL_PAIRS = [tuple(float(x) for x in p) for p in CFG.eval_pairs]; _rows = []
for term in TERM:
    for kc, kr in EVAL_PAIRS:
        b = np.nan_to_num(np.round(policy_b(kc, kr, term), 2)); p = run_policy(f'manual kept | {term} | charge {kc:g} / credit {kr:g}', _ch + b); f = facts(p, PM); bb = b[ROWS_S][_eval[ROWS_S]]
        if kc == 0 and kr == 0 and term == TERM_OF_RECORD:
            print('identity check, the optimizer with production\'s own charge returns production\'s quote: ' + ('passed' if (f['kept share'] == 1.0 and f['new wins'] == 0) else f'FAILED (kept {f["kept share"]:.4%}, {f["new wins"]} new wins): the requote is not the replay, read nothing below'))
        sx, sr = d_stats(p, PM, VAL['exact price']), d_stats(p, PM, VAL[VAL_REC])
        meets = bool(f['kept share'] >= CFG.retention_floor and f['net wins'] >= 0 and f['cover change on kept wins (cents per 100 par)'] <= -CFG.saving_target_cents)
        _rows.append({'form': term, 'k charge': kc, 'k credit': kr, 'credited': float((bb > 0).mean()), 'charged': float((bb < 0).mean()), 'wins kept': f'{f["wins kept"]:,} ({f["kept share"]:.1%})', 'kept share': f['kept share'], 'new wins': f['new wins'], 'net wins': f['net wins'],
                      f'total win rate (prod {f["win rate, base"]:.2%})': f['win rate'], 'cover change on kept wins (cents per 100 par)': f['cover change on kept wins (cents per 100 par)'], 'cover change on kept wins ($k per month)': f['cover change on kept wins ($k per month)'],
                      'paid over the print on new wins (cents per 100 par)': f['paid over the print on new wins (cents per 100 par)'], 'D vs production | exact price (bp)': sx['D (bp)'], 't | exact': sx['t'], f'D vs production | {VAL_REC} (bp)': sr['D (bp)'], 't | record': sr['t'],
                      'valued on the tangent': f['valued on the tangent'], 'meets the contract': meets})
STAGE_B = pd.DataFrame(_rows).set_index(['form', 'k charge', 'k credit']); policy_log('Stage B')
print(f'STAGE B, the band term added to production\'s charge (manual charge kept), against production as it is, {EVAL_M[0]}..{EVAL_M[-1]}. Cover change: cents per 100 par, minus is better:'); display(STAGE_B.drop(columns='kept share').round(4))
print('For comparison, v1.0.3 on Jun..Oct, calibrated form, tangent prices, all winnable requests: charge 2 / credit 2 kept 97.0%, 894 new wins, cover change -0.002 cents, paid over the print 5.44 cents; '
      'charge 1 / credit 4: 1,880 new wins, -0.28 cents, 6.56; charge 1 / credit 8: 4,487 new wins, -0.67 cents, 9.06')
_sb = STAGE_B[~((STAGE_B.index.get_level_values('k charge') == 0) & (STAGE_B.index.get_level_values('k credit') == 0))]; _met = _sb[_sb['meets the contract']]
STAGE_B_READ = (f'{len(_met)} of {len(_sb)} settings meet the contract (kept >= {CFG.retention_floor:.0%}, wins >= production, cover on kept wins down by >= {CFG.saving_target_cents:g} cent)' +
                ('' if len(_met) else f'; the best cover change on kept wins is {_sb["cover change on kept wins (cents per 100 par)"].min():+.3f} cents (minus is better). The band term alone, beside the manual charge, does not reach the target, so the later stages (a sized credit, a margin charge) have nothing to build on in this form'))
print('READING:', STAGE_B_READ)
record('stage_b', table=flat_records(STAGE_B.reset_index()), reading=STAGE_B_READ, seconds=time.perf_counter() - _e_t0)
print(f'[12-2] {time.perf_counter() - _e_t0:.0f}s')

# %% [markdown]
# ## 13. The replacement test: can a formula stand in for the traders' manual charge?
#
# Three policies on identical requests. **PM** is production as logged. **F** is production's optimizer with the manual charge removed,
# `c = -(liquidity + risk)`. **V** is F plus the band term, `c = -(liquidity + risk) + b(k_charge, k_credit)`. Removing 10 bp of manual charge makes F
# win about eight times as often, so F and V are each levelled month by month to production's win count by one flat yield shift (found by bisection),
# and what is compared is *which* requests each policy wins at the same count and at what price.
#
# `D(PM, F)` is what the manual charge is worth over the flat formula. `D(V, F)` is what the band term adds to the formula. Their ratio, the
# **capture**, is the share of the manual charge's value the band term recovers; it only means that when `D(PM, F)` is positive beyond its sampling
# noise, so it is shown only there.
#
# **[1] The reproduction check.** F and the earlier write-up's headline pair (charge 1 / credit 2) are rebuilt with that write-up's definitions: every
# winnable test request, the calibrated `W` form with the centre on test-month days, the Section 6 other-side exit net of the factor move only where the
# bond has loadings, wins without a value dropped. The numbers are printed beside the write-up's. A match says this notebook is the same machine; the
# sections after it change only what the review said to change.
#
# **[2] The test with the fixes.** The scoring population of Section 12, the term of record, the exit of record net of the market on every request.
# The 35 pairs of the grid, each with its level, its mismatch, its wins against production, and `D(V, F)` under every valuation. The headline pair is
# chosen by a rule on the reference month alone (the largest `sum D(V, F)` under the valuation of record among the pairs levelled to within
# `rpl_mismatch_pp`; ties to fewer non-zero coefficients, then the smaller total), and read on the months after it.
#
# **[3] How much the answer depends on the exit.** `D(PM, F)` and the headline's `D(V, F)` under every horizon, pick, ladder and treatment of the
# market. If the sign of `D(PM, F)` changes across reasonable exits, the manual charge has no measured value to capture and the capture ratio is not
# a result.

# %%
CELL_T('13. The replacement test: the reproduction check [1]')
_r_t0 = time.perf_counter()
V6_REF = {'levels': {'2026-06': 0.7029, '2026-07': 1.3281, '2026-08': 3.3845, '2026-09': 23.7641, '2026-10': 18.4420}, 'kept share': 0.3355, 'new wins': 25800, 'cover change on kept wins (cents per 100 par)': 6.8278,
          'paid over the print on new wins (cents per 100 par)': 18.1390, 'valued on the tangent': 0.0135, 'decided on a clamped or tangent threshold': 0.0053,
          'D(PM, F)': {'exact': (0.2399, 5.76, 522.888), 'rank': (-0.1979, -4.07, -498.288), 'common': (0.1857, 2.25, 695.455), 'record': (-0.0184, -0.27, -261.682)},
          'capture, charge 1 / credit 2': {'exact': -0.0435, 'rank': 0.0350, 'common': -0.0574, 'record': 0.0172}, 'D(V, F) rank, charge 1 / credit 2': -0.0069}
V6_CHECK = pd.DataFrame()
if CFG.v6_check:
    VAL6 = {'exact': np.zeros(N), 'rank': M_OTHER_NET_V6, 'common': _M_COMMON, 'record': _M_REC}
    PM6 = run_policy('production', rows=ROWS_V6, tag='V6'); F6 = run_policy('formula', _c_base, rows=ROWS_V6, level=True, tag='V6')
    V6 = run_policy('formula + band, charge 1 / credit 2, calibrated form', _c_base + np.nan_to_num(np.round(policy_b(1.0, 2.0, 'calibrated'), 2)), rows=ROWS_V6, level=True, tag='V6'); f6 = facts(F6, PM6)
    _man_ev = _man[ROWS_V6][_eval[ROWS_V6]]
    print(f'production, every winnable request of {EVAL_M[0]}..{EVAL_M[-1]}: win rate {f6["win rate, base"]:.2%} of {f6["requests"]:,} (write-up 2.80% of 1,385,285) | manual charge, mean {np.nanmean(_man_ev):.2f} bp (write-up 10.21) | '
          f'F before levelling wins {F6["raw win rate"]:.2%} (write-up 23.45%)')
    _lv = F6['levels'].assign(**{'write-up level (bp)': lambda d: d.index.map(V6_REF['levels'])})
    print('F, the level by month (bp of flat yield shift to production\'s win count):'); display(_lv.round(4))
    _rows = [{'quantity': k, 'here': f6[k], 'write-up': V6_REF[k]} for k in ('kept share', 'new wins', 'cover change on kept wins (cents per 100 par)', 'paid over the print on new wins (cents per 100 par)', 'valued on the tangent', 'decided on a clamped or tangent threshold')]
    for v_, M in VAL6.items():
        s = d_stats(PM6, F6, M); c = capture(V6, PM6, F6, M); ref = V6_REF['D(PM, F)'][v_]
        _rows += [{'quantity': f'D(PM, F) | {v_} (bp)', 'here': s['D (bp)'], 'write-up': ref[0]}, {'quantity': f'... t | {v_}', 'here': s['t'], 'write-up': ref[1]}, {'quantity': f'... $k per month | {v_}', 'here': s['$k per month'], 'write-up': ref[2]},
                  {'quantity': f'... coverage | {v_}', 'here': s['coverage'], 'write-up': np.nan}, {'quantity': f'capture, charge 1 / credit 2 | {v_}', 'here': c['capture'], 'write-up': V6_REF['capture, charge 1 / credit 2'][v_]}]
    _rows.append({'quantity': 'D(V, F) | rank, charge 1 / credit 2 (bp)', 'here': d_stats(V6, F6, VAL6['rank'])['D (bp)'], 'write-up': V6_REF['D(V, F) rank, charge 1 / credit 2']})
    V6_CHECK = pd.DataFrame(_rows).set_index('quantity'); V6_CHECK['here - write-up'] = pd.to_numeric(V6_CHECK['here'], errors='coerce') - V6_CHECK['write-up']
    print('REPRODUCTION CHECK, this notebook with the earlier write-up\'s definitions beside the write-up (the write-up\'s saving is shown as a cover change, sign reversed):'); display(V6_CHECK.round(4))
    print('F under the write-up\'s definitions:', gate_line(f6))
    del PM6, F6, V6
record('v6_check', table=flat_records(V6_CHECK) if len(V6_CHECK) else [], reference=V6_REF, seconds=time.perf_counter() - _r_t0)
print(f'[13-1] {time.perf_counter() - _r_t0:.0f}s')

# %%
CELL_T('13. The replacement test with the fixes: the grid [2]')
_g_t0 = time.perf_counter()
F = run_policy('formula', _c_base, level=True); F_FACTS = facts(F, PM); _refm = (_month == WREF_M)[ROWS_S]
print(f'F (no manual charge; {F["raw win rate"]:.2%} of requests won before levelling, production {PM["raw win rate"]:.2%}) levelled, on the scoring population: kept {F_FACTS["kept share"]:.1%} of production\'s wins, {F_FACTS["new wins"]:,} new wins, cover change on kept wins {F_FACTS["cover change on kept wins (cents per 100 par)"]:+.2f} cents, '
      f'paid over the print on new wins {F_FACTS["paid over the print on new wins (cents per 100 par)"]:.2f} cents | {gate_line(F_FACTS)}')
print('F, the level by month:'); display(F['levels'].round(4))
D_PM_F = pd.DataFrame({v_: d_stats(PM, F, M) for v_, M in VAL.items()}).T.drop(columns='sum')
print(f'D(PM, F): what the manual charge is worth over the flat formula at the same win count, {EVAL_M[0]}..{EVAL_M[-1]}, by valuation (bp per request; p5 and p95 from {CFG.bootstrap_reps} request-day resamples):'); display(D_PM_F)
_rows, _ref_sum = [], {}
for kc in CFG.rpl_k_charge:
    for kr in CFG.rpl_k_credit:
        if kc == 0 and kr == 0:
            continue
        p = run_policy(f'formula + band, charge {kc:g} / credit {kr:g}, {TERM_OF_RECORD} form', _c_base + np.nan_to_num(np.round(policy_b(kc, kr), 2)), level=True); f = facts(p, PM); lv = p['levels']
        row = {'k charge': float(kc), 'k credit': float(kr), 'level, mean (bp)': float(lv['level (bp)'].mean()), 'mismatch, max (pp)': float(lv['mismatch (pp)'].abs().max()), 'kept share vs PM': f['kept share'], 'new wins vs PM': f['new wins'],
               'cover change on kept wins vs PM (cents)': f['cover change on kept wins (cents per 100 par)'], 'paid over the print on new wins (cents)': f['paid over the print on new wins (cents per 100 par)'], 'valued on the tangent': f['valued on the tangent'],
               'clamped or tangent threshold': f['decided on a clamped or tangent threshold']}
        for v_, M in VAL.items():
            s = d_stats(p, F, M); c = capture(p, PM, F, M); row.update({f'D(V, F) | {v_}': s['D (bp)'], f't | {v_}': s['t'], f'p5 | {v_}': s['p5'], f'p95 | {v_}': s['p95'], f'capture | {v_}': c['capture'] if c['readable'] else np.nan})
        _ref_sum[(float(kc), float(kr))] = d_stats(p, F, VAL[VAL_REC], mask=_refm)['sum']; _rows.append(row); del p
RPL = pd.DataFrame(_rows).set_index(['k charge', 'k credit']); policy_log('the grid')
_elig = RPL.index[(RPL['mismatch, max (pp)'] <= CFG.rpl_mismatch_pp).to_numpy()]
if not len(_elig):
    print(f'WARNING: no pair is levelled to within {CFG.rpl_mismatch_pp} pp in every month (smallest {RPL["mismatch, max (pp)"].min():.3f} pp); the headline is chosen among all pairs and is not at production\'s win count'); _elig = RPL.index
HEADLINE = sorted(_elig, key=lambda k: (-_ref_sum[k], int(k[0] != 0) + int(k[1] != 0), abs(k[0]) + abs(k[1])))[0]
print(f'The grid, {len(RPL)} pairs. D(V, F) under the valuation of record ({VAL_REC}), bp per request, rows k charge, columns k credit:'); display(RPL[f'D(V, F) | {VAL_REC}'].unstack().round(4))
print('... its week-clustered t:'); display(RPL[f't | {VAL_REC}'].unstack().round(2))
print('... D(V, F) at the exact price (no markout):'); display(RPL['D(V, F) | exact price'].unstack().round(4))
print('... wins kept against production:'); display(RPL['kept share vs PM'].unstack().round(4))
print('... cover change on the wins kept against production, cents per 100 par (minus is better):'); display(RPL['cover change on kept wins vs PM (cents)'].unstack().round(3))
_cap_ok = bool(D_PM_F.loc[VAL_REC, 'p5'] > 0)
print(f'HEADLINE PAIR by the rule on {WREF_M} alone: charge {HEADLINE[0]:g} / credit {HEADLINE[1]:g} (sum D(V, F) on {WREF_M}: {_ref_sum[HEADLINE]:+.1f} bp-requests; {len(_elig)} of {len(RPL)} pairs levelled to within {CFG.rpl_mismatch_pp} pp)')
VH = run_policy(f'formula + band, charge {HEADLINE[0]:g} / credit {HEADLINE[1]:g}, {TERM_OF_RECORD} form', _c_base + np.nan_to_num(np.round(policy_b(*HEADLINE), 2)), level=True); VH_FACTS = facts(VH, PM)
HEAD = pd.DataFrame({v_: {**{f'D(V, F) {k}': x for k, x in d_stats(VH, F, M).items() if k != 'sum'}, **{f'D(PM, F) {k}': x for k, x in d_stats(PM, F, M).items() if k in ('D (bp)', 't', 'p5', 'p95')}, **capture(VH, PM, F, M)} for v_, M in VAL.items()}).T
print(f'The headline pair on {EVAL_M[0]}..{EVAL_M[-1]}, every valuation (the capture is readable only where the bootstrap 5th percentile of D(PM, F) is above zero):'); display(HEAD)
print('the headline pair:', gate_line(VH_FACTS))
fig, ax = plt.subplots(1, 3, figsize=(20, 4.8))
for a_, col, ttl in zip(ax, (f'D(V, F) | {VAL_REC}', 'D(V, F) | exact price', 'kept share vs PM'), (f'D(V, F), {VAL_REC} (bp per request)', 'D(V, F), exact price (bp per request)', 'Share of production\'s wins kept')):
    g = RPL[col].unstack(); lim = float(np.nanmax(np.abs(g.to_numpy()))) if 'D(V' in col else None
    im = a_.imshow(g.to_numpy(float), cmap='RdBu' if lim else 'viridis', vmin=-lim if lim else None, vmax=lim if lim else None, aspect='auto'); plt.colorbar(im, ax=a_)
    a_.set_xticks(range(len(g.columns))); a_.set_xticklabels([f'{c:g}' for c in g.columns]); a_.set_yticks(range(len(g.index))); a_.set_yticklabels([f'{c:g}' for c in g.index]); a_.set_xlabel('k credit'); a_.set_ylabel('k charge'); a_.set_title(ttl, fontsize=10); a_.grid(False)
savefig('13_replacement_grid')
record('replacement', population='scoring population (Section 12)', term=TERM_OF_RECORD, valuation_of_record=VAL_REC, f_facts={k: v for k, v in F_FACTS.items()}, f_levels=flat_records(F['levels']), d_pm_f=flat_records(D_PM_F), grid=flat_records(RPL.reset_index()),
       headline=list(HEADLINE), headline_table=flat_records(HEAD), headline_facts={k: v for k, v in VH_FACTS.items()}, capture_readable=_cap_ok, seconds=time.perf_counter() - _g_t0)
print(f'[13-2] {time.perf_counter() - _g_t0:.0f}s')

# %%
CELL_T('13. The replacement test: how much the answer depends on the exit; where it comes from [3]')
_z_t0 = time.perf_counter()
_rows = []
for nm in LADDERS:
    for pick in (('last', 'first') if 'other' in LADDERS[nm] else ('last',)):
        for h in EXIT_H:
            Mg, sr_, xd_ = ladder(nm, pick, h)
            for treat, M in (('gross', Mg), ('net of the market', net_of_market(Mg, sr_, xd_))):
                a, b = d_stats(PM, F, M), d_stats(VH, F, M)
                _rows.append({'ladder': nm, 'pick': pick if 'other' in LADDERS[nm] else '-', 'h': h, 'market': treat, 'D(PM, F) (bp)': a['D (bp)'], 't': a['t'], 'p5': a['p5'], 'p95': a['p95'], 'coverage': a['coverage'], 'D(V, F) headline (bp)': b['D (bp)'], 't, headline': b['t'],
                              'the exit of record': (nm, pick, h) == EXIT_RECORD and treat == 'net of the market'})
EXIT_SENS = pd.DataFrame(_rows); _full_s = EXIT_SENS[EXIT_SENS['ladder'].map(lambda s: LADDERS[s][-1] == 'price')]
_pos, _neg = int((_full_s['p5'] > 0).sum()), int((_full_s['p95'] < 0).sum())
print('D(PM, F) and the headline\'s D(V, F) under every exit (a request-day bootstrap interval that excludes zero is a sign; otherwise it is not):'); display(EXIT_SENS.set_index(['ladder', 'pick', 'h', 'market']).round(4))
EXIT_SENS_READ = (f'Across the {len(_full_s)} exits with a value on every request, D(PM, F) is positive beyond its bootstrap interval on {_pos}, negative beyond it on {_neg} and not different from zero on {len(_full_s) - _pos - _neg}.')
print(f'READING: D(PM, F) at the exact price is {D_PM_F.loc["exact price", "D (bp)"]:+.4f} bp (t {D_PM_F.loc["exact price", "t"]:.1f}); under the exit of record {D_PM_F.loc[VAL_REC, "D (bp)"]:+.4f} bp (t {D_PM_F.loc[VAL_REC, "t"]:.1f}, interval {D_PM_F.loc[VAL_REC, "p5"]:+.4f} to {D_PM_F.loc[VAL_REC, "p95"]:+.4f}). {EXIT_SENS_READ}')
# ---- where D(PM, F) and the headline's D(V, F) come from, under the valuation of record
_r = ROWS_S; _ev = _eval[_r]; _dpm = pnl(PM, VAL[VAL_REC]) - pnl(F, VAL[VAL_REC]); _dv = pnl(VH, VAL[VAL_REC]) - pnl(F, VAL[VAL_REC])
_X, _C, _R = TERM[TERM_OF_RECORD]; _bq = np.full(len(_r), -1); _hasb = np.isfinite(_X[_r]) & _ev
_bq[_hasb] = pd.qcut(pd.Series(_X[_r][_hasb]).rank(method='first'), 5, labels=False).to_numpy()
_seg = pd.DataFrame({'key group': _kgrp[_r][_ev], 'band quintile': np.where(_bq[_ev] >= 0, _bq[_ev] + 1, 0), 'group': _grp[_r][_ev], 'dpm': _dpm[_ev], 'dv': _dv[_ev], 'pm': PM['w'][_ev], 'f': F['w'][_ev], 'v': VH['w'][_ev], 'man': _man[_r][_ev]})
_n_ev = max(int(_ev.sum()), 1)


def _seg_table(by: str) -> pd.DataFrame:
    g = _seg.groupby(by); return pd.DataFrame({'requests': g.size(), 'manual charge, mean (bp)': g['man'].mean(), 'wins: PM': g['pm'].sum(), 'wins: F': g['f'].sum(), 'wins: headline': g['v'].sum(), 'contribution to D(PM, F) (bp)': g['dpm'].sum() / _n_ev, 'contribution to D(V, F) (bp)': g['dv'].sum() / _n_ev})


SEG = {by: _seg_table(by) for by in ('band quintile', 'group', 'key group')}
for by, t_ in SEG.items():
    print(f'By {by} (contributions add up to the pooled D' + ('; quintile 0 = no band' if by == 'band quintile' else '') + '):'); display(t_.sort_values('requests', ascending=False).head(12).round(4) if by == 'key group' else t_.round(4))
# ---- does the band explain the manual charge? R2 of the manual charge on the request's observable drivers, then with the band added
_ov = _tmw & _eval & np.isfinite(_man) & np.isfinite(_H0) & np.isfinite(_W0)
_D0 = pd.get_dummies(pd.DataFrame({'month': _month[_ov], 'key': _kgrp[_ov], 'size': qty_group(BT['quantity']).to_numpy()[_ov], 'tenor': np.asarray(_rq_tb).astype(str)[_ov]}), drop_first=True).to_numpy(float)


def _r2(X: np.ndarray, y: np.ndarray) -> float:
    X = np.column_stack([np.ones(len(y)), X]); b_, *_ = np.linalg.lstsq(X, y, rcond=None); r_ = y - X @ b_; return float(1.0 - (r_ @ r_) / ((y - y.mean()) @ (y - y.mean())))


_ym = _man[_ov]
OVERLAP = {'requests': int(_ov.sum()), 'R2, band alone (raw half-width and W)': _r2(np.column_stack([_H0[_ov], _W0[_ov]]), _ym), 'R2, month, key group, size and tenor': _r2(_D0, _ym), 'R2, those plus the band': _r2(np.column_stack([_D0, _H0[_ov], _W0[_ov]]), _ym),
           'correlation of the manual charge with the raw half-width': float(np.corrcoef(_ym, _H0[_ov])[0, 1])} if _ov.sum() > 100 and np.std(_ym) > 0 else {'requests': int(_ov.sum())}
print('Does the band explain the manual charge? (least squares on the scored winnable requests with a band):', {k: round(v, 4) if isinstance(v, float) else v for k, v in OVERLAP.items()})
record('replacement_exits', table=flat_records(EXIT_SENS), reading=EXIT_SENS_READ, segments={by: flat_records(t_) for by, t_ in SEG.items()}, overlap=OVERLAP, seconds=time.perf_counter() - _z_t0)
print(f'[13-3] {time.perf_counter() - _z_t0:.0f}s')

# %% [markdown]
# ## 14. The band against the manual charge: who already pays for a wide band
#
# The earlier runs read "the widest bands are the desk's best fills" off a table by band quintile. The manual charge is not flat across that table
# (15.0 bp on the widest quintile against 8.2 on the narrowest in the write-up), so the table mixes two things: what a wide band does, and what a
# large manual charge does to which wide-band requests the desk wins. This section holds one fixed while moving the other.
#
# Production's wins in the scored months are laid out by band quintile (the raw half-width, quintiles within the month) and by where the request's
# manual charge sat against the month's usual one (below, at, above). Each cell has the count, the edge over the cover in price, the markout of record
# gross and net, and the realised round trip where the lot closed. If the markout rises with the band *within* a manual-charge class, the band carries
# information the manual charge does not; if it rises only across classes, the traders already price it. The same layout on the requests production
# lost to a print shows how far behind it was and what the street's winning trade was then worth.

# %%
CELL_T('14. The band against the manual charge [1]')
_m_t0 = time.perf_counter()
_base = _eval & S_OK & np.isfinite(_H0)
_hq = np.full(N, -1); _hq[_base] = pd.Series(_H0[_base]).groupby(_month[_base]).transform(lambda s: pd.qcut(s.rank(method='first'), 5, labels=False)).to_numpy() + 1
_mode_m = pd.Series(_month).map(_man_mode).to_numpy(float); _mcls = np.where(_man_modal, 'at the month\'s usual', np.where(_man_r < _mode_m, 'below it', 'above it'))
_edge = np.where(_grp == 'won, cover', (_thr - _yl) * 1e4 * _dvp, np.nan); _behind = np.where(_grp == 'lost, printed', (_yl - _thr) * 1e4 * _dvp, np.nan)
_w = _base & _wlog
BVM_WINS = pd.DataFrame({'band quintile': _hq[_w], 'manual charge': _mcls[_w], 'half-width': _H0[_w], 'man': _man[_w], 'edge': _edge[_w], 'g': M_REC_G[_w], 'n': M_REC_N[_w], 'real': _M_REAL[_w]}).groupby(['manual charge', 'band quintile']).agg(
    **{'wins': ('man', 'size'), 'half-width, median (bp)': ('half-width', 'median'), 'manual charge, mean (bp)': ('man', 'mean'), 'edge over the cover (cents per 100 par)': ('edge', 'mean'), 'markout of record, gross (bp)': ('g', 'mean'),
       'markout of record, net (bp)': ('n', 'mean'), 'realised round trip (bp)': ('real', 'mean'), 'closed lots': ('real', 'count')})
print(f'Production\'s wins, {EVAL_M[0]}..{EVAL_M[-1]}, by manual-charge class and band quintile:'); display(BVM_WINS.round(3))
_l = _base & (_grp == 'lost, printed')
BVM_LOST = pd.DataFrame({'band quintile': _hq[_l], 'manual charge': _mcls[_l], 'man': _man[_l], 'behind': _behind[_l], 'n': M_REC_N[_l]}).groupby(['manual charge', 'band quintile']).agg(
    **{'lost to a print': ('man', 'size'), 'manual charge, mean (bp)': ('man', 'mean'), 'behind the print, median (cents per 100 par)': ('behind', 'median'), 'the street\'s markout of record, net (bp)': ('n', 'mean')})
print('The requests production lost to a richer print, same layout (the markout is the winning dealer\'s, from the print):'); display(BVM_LOST.round(3))
# the slope of the net markout on the band quintile inside each manual-charge class, and pooled: the pooled slope is the earlier table, the within slopes are the band's own
_sl = {}
for nm, msk in [('pooled', _w)] + [(c, _w & (_mcls == c)) for c in pd.unique(_mcls[_w])]:
    ok = msk & np.isfinite(M_REC_N)
    if ok.sum() > 100 and np.std(_hq[ok]) > 0:
        x = _hq[ok].astype(float); y = M_REC_N[ok]; s_ = float(np.polyfit(x, y, 1)[0]); wk = _wk_code[ok]; res = (y - y.mean()) - s_ * (x - x.mean())
        u = np.bincount(wk, weights=(x - x.mean()) * res, minlength=len(_wk_levels)); u = u[np.bincount(wk, minlength=len(_wk_levels)) > 0]; se = float(np.sqrt(u @ u) / ((x - x.mean()) @ (x - x.mean())))
        _sl[nm] = {'wins': int(ok.sum()), 'bp of net markout per band quintile': s_, 't (week-clustered)': s_ / se if se > 0 else np.nan}
BVM_SLOPE = pd.DataFrame(_sl).T
print('The net markout of production\'s wins against the band quintile: pooled, and inside each manual-charge class:'); display(BVM_SLOPE.round(3))
fig, ax = plt.subplots(1, 2, figsize=(16, 4.5))
for cls, g in BVM_WINS.reset_index().groupby('manual charge'):
    ax[0].plot(g['band quintile'], g['markout of record, net (bp)'], 'o-', label=f'manual charge {cls}'); ax[1].plot(g['band quintile'], g['edge over the cover (cents per 100 par)'], 'o-', label=f'manual charge {cls}')
ax[0].set_title('Production\'s wins: net markout of record by band quintile (bp)', fontsize=10); ax[1].set_title('Production\'s cover wins: edge over the cover by band quintile (cents per 100 par)', fontsize=10)
for a_ in ax:
    a_.set_xlabel('band quintile within the month (1 = narrowest)'); a_.legend(fontsize=8); a_.axhline(0, color='k', lw=0.5)
savefig('14_band_vs_manual')
record('band_vs_manual', wins=flat_records(BVM_WINS.reset_index()), lost=flat_records(BVM_LOST.reset_index()), slopes=flat_records(BVM_SLOPE), seconds=time.perf_counter() - _m_t0)
print(f'[14-1] {time.perf_counter() - _m_t0:.0f}s')

# %% [markdown]
# ## 15. The inventory term: what a request adds to the risk of the book
#
# Every term tried so far prices the bond on its own (its band, its expected markout, its margin). The inventory models of market making price it
# against what the desk already holds. In Ho and Stoll, Avellaneda and Stoikov, and Gueant's RFQ model for bonds, the cost that enters exactly where our
# charge `c` sits is the change in the risk of the book from adding the trade. With a book of DV01 exposures `q` (dollars per bp, by bond), a covariance
# `S` of daily yield moves (bp squared) and a request of DV01 `z` in bond `i`, the variance of the book rises by `2 z (S q)_i + z^2 S_ii`, so the cost per
# unit of the request, in bp of yield, is
#
# `m_i = (S q)_i + z S_ii / 2`, charged as `gamma x m_i`.
#
# - `(S q)_i` is the **covariance of the bond with the book**: large when the book is already long what this bond loads on, small or negative when the
#   bond diversifies it. It is the same for every size, moves with the book from day to day, and is what makes the term different from a band.
# - `z S_ii / 2` is the **own-size term**: the bond's own variance times the size of the request.
#
# **The covariance** comes from the factor model of Section 3, which was built for this decomposition: a bond's daily move is the MMD curve's move, plus
# `beta' f`, plus a residual. Two forms. *Hedged* (the form of record): the curve is hedged, so `S = B Sigma_f B' + diag(residual variance)`, with
# `Sigma_f` the covariance of the daily factor returns over every day before the request date and the residual variance the bond's trailing one. *Unhedged*
# adds the curve as one more factor every bond loads on with weight one (the day's median MMD move), which makes the term mostly "the book's net DV01
# times the variance of rates", the same for every bond on a day.
#
# **The book** is WFTrade's: the position in each CUSIP after the last fill strictly before the request date, turned into DV01 with the bond's DV01
# from the pricing service at our quotes (the panel's duration where the bond was never quoted). A bond without loadings takes the mean loading of its
# day, key group and tenor bucket.
#
# **The scale, and what the first run showed (v7.2).** The first run charged `gamma m` with `gamma` frozen on the reference month. On the desk's data that
# term never credited a request (the book is long and every request is a purchase), its size followed the size of the book (1 bp at k = 1 in June, 6.8 bp
# in October), and the policies that lowered the risk added did it by buying less DV01, not safer bonds. The term of record is now **relative**:
#
# `b = -k (m_i / m_ref - 1)`,
#
# with `m_ref` the marginal risk of the day's reference request: the average winnable request of the previous 20 request days (its loadings, residual
# variance and DV01) put against today's book. `m` is linear in the request, so `m_ref` is the mean marginal risk those requests would have today; it is
# known at the open and scales with the book, so the term stays the same size whatever the book does. A request that adds more risk than the typical one
# is charged, one that adds less is credited, and `k` is the bp per 100% of excess. The level the theory also asks for (bid wider for everything when the
# book is large) is left to the levelling. The absolute kind is kept in the term table for comparison (`inv_kind`).
#
# **What is and is not tested here.** The term is computed against the book the desk actually had (open loop). A policy that wins different bonds would
# have had a different book the next day, and its quotes would have followed; that closed-loop replay is the next step if this one shows something.
#
# - *[1] The book*: its size, its predicted risk against its realised daily P&L, and how old its positions are (a book that only grows, made of
#   positions that never close, points at exits WFTrade does not see, and would overstate every number below).
# - *[2] The term*: its size by month for both kinds; whether production's charges already price it; and the direct test of the covariance, the
#   product of the bond's and the book's next-day moves in excess of the curve against the model's `(S q)_i`. The first run's table (dispersion of the
#   markout by quintile) tested the bond's own variance, which is 0.1% of the term, so it could not validate it.
# - *v7.3, after the second run*: the covariance is also tested within the day, which is all a relative term uses; the term is run beside two controls (the
#   same term with every bond given the mean loadings of its day, key group and tenor bucket, and a plain duration tilt with no factor model) to see what
#   the bond-specific covariance adds; the risk per DV01 carries a bootstrap interval; the validity gate applies; production's wins are also shown in cents
#   and dollars and with the tenor held fixed; and the flows of WFTrade by month are set beside the growth of the book.
# - *[3] In the optimizer*: each `k` with the manual charge kept (as is, at production's win count, at production's DV01 bought) and in place of the
#   manual charge (at production's win count and DV01, against the flat formula levelled the same way). One pass through the optimizer serves all the
#   levellings of a policy. Each row has the risk its fills add to the book (the 1-day sd of the day's purchases with their covariance with the
#   start-of-day book), the DV01 bought, and the risk per unit of DV01.
#
# **The reading, fixed before this run and after the first.** A `k` passes if, at production's DV01, its fills add less risk per unit of DV01 than the
# base and its D is not below zero beyond its bootstrap interval, at the exact price and under the exit of record. The theory promises less risk for
# about the same P&L, not more P&L.
#
# **The desk's tolerance, stated after the second run.** D at the exact price counts only the price given up: a tighter bid on a kept win and the price
# paid over the print on a new one are both losses there, and owning the bond is worth nothing. So the reading above cannot pass a term that buys risk
# reduction with price. The desk's own test is beside it: keep at least `retention_floor` of production's wins, win at least as many, pay at most
# `cover_tolerance_cents` more on the kept cover, and lower the risk per DV01 by more than its sampling noise. A row inside the tolerance is then judged on
# its price: the dollars a month at the exact price for each 1% of risk per DV01 removed, against the same number for the two controls.

# %%
CELL_T('15. The inventory term: the book and its risk [1]')
_iv_t0 = time.perf_counter()
INV_K = CFG.selected_k; INV_DAYS = np.unique(_dnv[_tm]); _iv_nd = len(INV_DAYS)
# ---- the book at the start of each request day: the position after the last WFTrade fill strictly before it
_iv_ev = WF_BOOK.groupby(['cusip', 'date'], sort=False).tail(1)[['cusip', 'date', 'pos_after']]
_iv_pos = _iv_ev.pivot(index='date', columns='cusip', values='pos_after').sort_index().ffill().fillna(0.0)
_iv_ix = _iv_pos.index.to_numpy('datetime64[ns]').searchsorted(INV_DAYS, side='left') - 1
INV_CUS = _iv_pos.columns.astype(str).to_numpy(); _iv_par = np.where((_iv_ix >= 0)[:, None], _iv_pos.to_numpy(float)[np.maximum(_iv_ix, 0)], 0.0)        # days x bonds, par
# DV01 per 100 par of each bond: the service's at our quotes where the bond was quoted, else the panel's duration x price
_iv_dv_q = pd.Series(_dvp).groupby(_cus).median()
_iv_pan = raw_panel.assign(cusip=raw_panel['cusip'].astype(str)).sort_values('date', kind='stable').drop_duplicates('cusip', keep='last').set_index('cusip')
_iv_dv_p = pd.to_numeric(_iv_pan['modified_duration_lag1'], errors='coerce') * pd.to_numeric(_iv_pan['closing_price'], errors='coerce') / 1e4
_iv_dv = _iv_dv_q.reindex(INV_CUS); _iv_dv_src = np.where(_iv_dv.notna() & (_iv_dv > 0), 'pricing service', 'panel duration'); _iv_dv = _iv_dv.where(_iv_dv > 0).fillna(_iv_dv_p.reindex(INV_CUS))
_iv_dv_src = np.where(_iv_dv.notna().to_numpy(), _iv_dv_src, 'median of the book'); _iv_dv = _iv_dv.fillna(float(np.nanmedian(_iv_dv))).to_numpy(float)
INV_Q = _iv_par / 100.0 * _iv_dv[None, :]                                                                                                       # days x bonds, dollars per bp
_iv_d, _iv_j = np.nonzero(INV_Q); _iv_q = INV_Q[_iv_d, _iv_j]
# ---- loadings and residual variance of each position, from the bond's last residual row strictly before the day; the day's mean where the bond has none
_iv_lr = last_row_before(INV_DAYS[_iv_d], INV_CUS[_iv_j], resid, beta_cols + ['resid_sd']); _iv_b = _iv_lr[beta_cols].to_numpy(float); _iv_s = pd.to_numeric(_iv_lr['resid_sd'], errors='coerce').to_numpy(float)
_iv_hb = np.isfinite(_iv_b).all(axis=1); _iv_bm = pd.DataFrame(np.where(_iv_hb[:, None], _iv_b, np.nan)).groupby(_iv_d).transform('mean').to_numpy(float)
_iv_b = np.where(_iv_hb[:, None], _iv_b, np.nan_to_num(_iv_bm)); _iv_sm = pd.Series(_iv_s).groupby(_iv_d).transform('median').to_numpy(float); _iv_s2 = np.nan_to_num(np.where(np.isfinite(_iv_s), _iv_s, _iv_sm)) ** 2
INV_E = np.zeros((_iv_nd, INV_K)); np.add.at(INV_E, _iv_d, _iv_q[:, None] * _iv_b)                                                           # the book's factor exposure, dollars per unit of factor
INV_S2Q = np.zeros_like(INV_Q); INV_S2Q[_iv_d, _iv_j] = _iv_s2 * _iv_q                                                                        # residual variance x position, by bond
_iv_idio = np.bincount(_iv_d, weights=_iv_s2 * _iv_q ** 2, minlength=_iv_nd); INV_QTOT = INV_Q.sum(axis=1)
# ---- the covariance of the daily factor returns over every day strictly before the request day (expanding), and the variance of the curve's daily move
_iv_f = np.nan_to_num(_fday.to_numpy(float)); _iv_n = np.searchsorted(_fidx, INV_DAYS, side='left')
_iv_c1 = np.vstack([np.zeros(INV_K), np.cumsum(_iv_f, axis=0)]); _iv_c2 = np.concatenate([np.zeros((1, INV_K, INV_K)), np.cumsum(_iv_f[:, :, None] * _iv_f[:, None, :], axis=0)])
_iv_ok = _iv_n >= max(int(CFG.level_signal_window), INV_K + 2); _iv_nn = np.maximum(_iv_n, 2).astype(float)
INV_SIG = np.where(_iv_ok[:, None, None], (_iv_c2[_iv_n] - _iv_c1[_iv_n][:, :, None] * _iv_c1[_iv_n][:, None, :] / _iv_nn[:, None, None]) / (_iv_nn[:, None, None] - 1.0), 0.0)
_iv_l = np.nan_to_num(resid.groupby('date')['mmd_move_bp'].median().reindex(_fday.index).to_numpy(float)); _iv_l1 = np.r_[0.0, np.cumsum(_iv_l)]; _iv_l2 = np.r_[0.0, np.cumsum(_iv_l ** 2)]
INV_VL = np.where(_iv_ok, (_iv_l2[_iv_n] - _iv_l1[_iv_n] ** 2 / _iv_nn) / (_iv_nn - 1.0), 0.0)
_iv_fac = np.einsum('dk,dkl,dl->d', INV_E, INV_SIG, INV_E); INV_SD = {'hedged': np.sqrt(np.maximum(_iv_fac + _iv_idio, 0.0)), 'unhedged': np.sqrt(np.maximum(_iv_fac + _iv_idio + INV_VL * INV_QTOT ** 2, 0.0))}
_iv_qsh = lambda m: float(np.abs(_iv_q[m]).sum() / max(np.abs(_iv_q).sum(), 1e-12))   # noqa: E731
BOOK_AUDIT = {'request days': int(_iv_nd), 'days with a factor covariance': int(_iv_ok.sum()), 'bonds ever held': int((np.abs(INV_Q).sum(axis=0) > 0).sum()), 'DV01 from the pricing service (share of book DV01)': _iv_qsh(_iv_dv_src[_iv_j] == 'pricing service'),
              'DV01 from the panel duration': _iv_qsh(_iv_dv_src[_iv_j] == 'panel duration'), 'own loadings (share of book DV01)': _iv_qsh(_iv_hb), 'own residual variance': _iv_qsh(np.isfinite(_iv_s)), 'short positions (share of book DV01)': _iv_qsh(_iv_q < 0)}
# how long each position has been held: calendar days since the bond's position was last zero. A book that only grows, made of positions that never close, is a sign of exits WFTrade does not see
_iv_pa = _iv_pos.to_numpy(float); _iv_pdt = _iv_pos.index.to_numpy('datetime64[D]'); _iv_since = np.full(_iv_pa.shape[1], np.datetime64('NaT'), dtype='datetime64[D]'); _iv_age = np.zeros_like(_iv_pa)
for _t in range(len(_iv_pdt)):
    _open = (_iv_pa[_t] != 0) & np.isnat(_iv_since); _iv_since[_open] = _iv_pdt[_t]; _iv_since[_iv_pa[_t] == 0] = np.datetime64('NaT'); _iv_age[_t] = np.where(_iv_pa[_t] != 0, (_iv_pdt[_t] - _iv_since).astype(float), 0.0)
_iv_aged = np.where((_iv_ix >= 0)[:, None], _iv_age[np.maximum(_iv_ix, 0)], 0.0); _iv_absq = np.abs(INV_Q); _iv_qs = np.maximum(_iv_absq.sum(axis=1), 1e-12)
INV_AGE = (_iv_absq * _iv_aged).sum(axis=1) / _iv_qs; INV_OLD = (_iv_absq * (_iv_aged > 30)).sum(axis=1) / _iv_qs
print('The book at the start of each request day, from WFTrade:', {k: round(v, 4) if isinstance(v, float) else v for k, v in BOOK_AUDIT.items()})
_iv_mo = pd.Series(INV_DAYS).dt.to_period('M').astype(str).to_numpy()
BOOK_M = pd.DataFrame({'month': _iv_mo, 'positions': (INV_Q != 0).sum(axis=1), 'par ($mm)': _iv_par.sum(axis=1) / 1e6, 'net DV01 ($k per bp)': INV_QTOT / 1e3, 'sd1': INV_SD['hedged'] / 1e3, 'fac': np.sqrt(np.maximum(_iv_fac, 0.0)) / 1e3, 'idio': np.sqrt(_iv_idio) / 1e3,
                       'sd2': INV_SD['unhedged'] / 1e3, 'sigL': np.sqrt(INV_VL), 'DV01-weighted age of the positions (calendar days)': INV_AGE, 'share of DV01 held more than 30 days': INV_OLD}).groupby('month').mean().rename(columns={'sd1': '1-day sd, curve hedged ($k)', 'fac': '... factor part ($k)', 'idio': '... residual part ($k)', 'sd2': '1-day sd, unhedged ($k)', 'sigL': 'sd of the curve\'s daily move (bp)'})
print('The book by month (averages over the request days):'); display(BOOK_M.round(3))
# what goes into and out of the book in WFTrade: a book that grows by the gap between buys and sales, month after month, is either a desk that is accumulating or exits recorded somewhere else
_iv_wfb = WF_BOOK.assign(month=WF_BOOK['date'].dt.to_period('M').astype(str), unc=pd.to_numeric(WF_BOOK['uncovered_par'], errors='coerce').fillna(0.0) if 'uncovered_par' in WF_BOOK else 0.0)
BOOK_FLOW = pd.DataFrame({'bought ($mm)': _iv_wfb[_iv_wfb['side'].eq('BID')].groupby('month')['amount'].sum() / 1e6, 'sold out of the book ($mm)': _iv_wfb[_iv_wfb['side'].eq('ASK')].assign(e=lambda d: d['amount'] - d['unc']).groupby('month')['e'].sum() / 1e6,
                          'sold with no position to sell ($mm)': _iv_wfb[_iv_wfb['side'].eq('ASK')].groupby('month')['unc'].sum() / 1e6}).fillna(0.0)
BOOK_FLOW['net added to the book ($mm)'] = BOOK_FLOW['bought ($mm)'] - BOOK_FLOW['sold out of the book ($mm)']; BOOK_FLOW['sold / bought'] = BOOK_FLOW['sold out of the book ($mm)'] / BOOK_FLOW['bought ($mm)'].where(BOOK_FLOW['bought ($mm)'] > 0)
print('WFTrade flows by month. If the desk sells about what it buys but "sold / bought" here is well below 1, the missing sales (another account, calls and maturities, transfers) are why the book grows, and q is overstated:'); display(BOOK_FLOW.round(3))
# ---- does the risk model describe the book? the realised daily P&L of the prior position (Section 7, marked to the closing marks, not hedged) against the predicted unhedged sd
_iv_pnl = PC_DAILY['position'].reindex(pd.DatetimeIndex(INV_DAYS)).to_numpy(float); _iv_v = np.isfinite(_iv_pnl) & (INV_SD['unhedged'] > 0) & _iv_ok
_iv_z = _iv_pnl[_iv_v] / INV_SD['unhedged'][_iv_v]
BOOK_VAL = {'days': int(_iv_v.sum()), 'sd of realised P&L / predicted sd (1 = the model sizes the book right)': float(np.std(_iv_z)) if _iv_v.sum() > 5 else np.nan, 'share of days inside +-2 predicted sd': float((np.abs(_iv_z) <= 2).mean()) if _iv_v.sum() > 5 else np.nan,
            'correlation of |realised P&L| with the predicted sd': float(np.corrcoef(np.abs(_iv_pnl[_iv_v]), INV_SD['unhedged'][_iv_v])[0, 1]) if _iv_v.sum() > 5 else np.nan, 'realised daily sd ($k)': float(np.std(_iv_pnl[_iv_v]) / 1e3) if _iv_v.sum() > 5 else np.nan,
            'predicted daily sd, mean ($k)': float(INV_SD['unhedged'][_iv_v].mean() / 1e3) if _iv_v.any() else np.nan}
print('The risk model against the book\'s realised daily P&L (prior position, unhedged):', {k: round(v, 4) if isinstance(v, float) else v for k, v in BOOK_VAL.items()})
fig, ax = plt.subplots(1, 3, figsize=(20, 4.5)); _iv_dd = pd.DatetimeIndex(INV_DAYS)
ax[0].plot(_iv_dd, INV_QTOT / 1e3, color=C_BLUE); ax[0].set_title('The book\'s net DV01 at the start of the day ($k per bp)', fontsize=10)
ax[1].plot(_iv_dd, INV_SD['hedged'] / 1e3, color=C_GREEN, label='curve hedged'); ax[1].plot(_iv_dd, INV_SD['unhedged'] / 1e3, color=C_RED, label='unhedged'); ax[1].legend(fontsize=8); ax[1].set_title('Predicted 1-day sd of the book ($k)', fontsize=10)
ax[2].bar(_iv_dd, _iv_pnl / 1e3, color=C_GREY, width=1.0, label='realised P&L of the prior position'); ax[2].plot(_iv_dd, 2 * INV_SD['unhedged'] / 1e3, color=C_RED, lw=0.8, label='+-2 predicted sd (unhedged)'); ax[2].plot(_iv_dd, -2 * INV_SD['unhedged'] / 1e3, color=C_RED, lw=0.8)
ax[2].legend(fontsize=8); ax[2].set_title('Realised daily P&L of the book against the model\'s band ($k)', fontsize=10)
savefig('15_book')
record('inventory_book', audit=BOOK_AUDIT, by_month=flat_records(BOOK_M), flows=flat_records(BOOK_FLOW), validation=BOOK_VAL, seconds=time.perf_counter() - _iv_t0)
print(f'[15-1] {time.perf_counter() - _iv_t0:.0f}s')

# %%
CELL_T('15. The inventory term: the marginal risk of a request [2]')
_iv_t1 = time.perf_counter()
_iv_r = np.flatnonzero(_tm); _iv_rd = np.full(N, -1); _iv_rd[_iv_r] = np.searchsorted(INV_DAYS, _dnv[_iv_r])
# loadings and residual variance of the request's bond: its own, else the mean of its day x key group x tenor bucket, else of its day
_iv_keys = [_iv_rd[_iv_r], _kgrp[_iv_r].astype(str), np.asarray(_rq_tb).astype(str)[_iv_r]]
_iv_bo = pd.DataFrame(np.where(_has_beta[_iv_r][:, None], _beta[_iv_r], np.nan)); _iv_b1 = _iv_bo.groupby(_iv_keys).transform('mean').to_numpy(float); _iv_b2 = _iv_bo.groupby(_iv_keys[0]).transform('mean').to_numpy(float)
INV_BETA = np.zeros((N, INV_K)); INV_BETA[_iv_r] = np.where(_has_beta[_iv_r][:, None], _beta[_iv_r], np.where(np.isfinite(_iv_b1), _iv_b1, np.nan_to_num(_iv_b2)))
_iv_so = pd.Series(IDV[_iv_r] ** 2); _iv_s1 = _iv_so.groupby(_iv_keys).transform('median').to_numpy(float); _iv_s2r = _iv_so.groupby(_iv_keys[0]).transform('median').to_numpy(float)
INV_S2 = np.zeros(N); INV_S2[_iv_r] = np.where(np.isfinite(IDV[_iv_r]), IDV[_iv_r] ** 2, np.where(np.isfinite(_iv_s1), _iv_s1, np.nan_to_num(_iv_s2r)))
INV_SRC = np.full(N, 'not scored', dtype=object); INV_SRC[_iv_r] = np.where(_has_beta[_iv_r], 'own loadings', np.where(np.isfinite(_iv_b1).all(axis=1), 'day x key group x tenor bucket', 'day'))
# the position already held in the request's own bond
_iv_col = pd.Series(np.arange(len(INV_CUS)), index=INV_CUS).reindex(_cus[_iv_r]).to_numpy(float); _iv_in = np.isfinite(_iv_col); _iv_cc = np.where(_iv_in, _iv_col, 0).astype(int)
INV_QOWN = np.zeros(N); INV_QOWN[_iv_r] = np.where(_iv_in, INV_Q[_iv_rd[_iv_r], _iv_cc], 0.0)
_iv_SB = np.einsum('nkl,nl->nk', INV_SIG[_iv_rd[_iv_r]], INV_BETA[_iv_r]); _iv_z = _usd[_iv_r]
_iv_cross_f = (_iv_SB * INV_E[_iv_rd[_iv_r]]).sum(axis=1); _iv_cross_i = INV_S2[_iv_r] * INV_QOWN[_iv_r]; _iv_var_i = (_iv_SB * INV_BETA[_iv_r]).sum(axis=1) + INV_S2[_iv_r]
_iv_vl = INV_VL[_iv_rd[_iv_r]]; _iv_ready = _iv_ok[_iv_rd[_iv_r]] & np.isfinite(_iv_z)
INV_PARTS = {nm: np.full(N, np.nan) for nm in ('covariance with the book: factors', 'covariance with the book: own bond', 'own size', 'curve: the book', 'curve: own size')}
for nm, v in zip(INV_PARTS, (_iv_cross_f, _iv_cross_i, _iv_z * _iv_var_i / 2.0, _iv_vl * INV_QTOT[_iv_rd[_iv_r]], _iv_z * _iv_vl / 2.0)):
    INV_PARTS[nm][_iv_r] = np.where(_iv_ready, v, np.nan)
M_INV = {'hedged': INV_PARTS['covariance with the book: factors'] + INV_PARTS['covariance with the book: own bond'] + INV_PARTS['own size']}; M_INV['unhedged'] = M_INV['hedged'] + INV_PARTS['curve: the book'] + INV_PARTS['curve: own size']
INV_VAR_I = np.full(N, np.nan); INV_VAR_I[_iv_r] = _iv_var_i
# ---- the reference request of each day: the average winnable request of the previous WC_CENTER_DAYS request days (its loadings, residual variance and DV01), put against today's book.
# m is linear in the request, so this is the mean marginal risk those requests would have against today's book; it is known at the open and moves with the book, so the term cannot drift with the book's size.
_iv_tw = _winable[_iv_r] & _iv_ready; _iv_dd_ = _iv_rd[_iv_r][_iv_tw]
_iv_feat = np.column_stack([INV_BETA[_iv_r][_iv_tw], INV_S2[_iv_r][_iv_tw], _iv_z[_iv_tw], np.ones(int(_iv_tw.sum()))]); _iv_ds = np.zeros((_iv_nd + 1, INV_K + 3)); np.add.at(_iv_ds, _iv_dd_ + 1, _iv_feat); _iv_cs = np.cumsum(_iv_ds, axis=0)
_iv_lo = np.maximum(np.arange(_iv_nd) - WC_CENTER_DAYS, 0); _iv_tr = _iv_cs[np.arange(_iv_nd)] - _iv_cs[_iv_lo]; _iv_cnt = _iv_tr[:, -1]; _iv_mean = _iv_tr[:, :-1] / np.where(_iv_cnt > 0, _iv_cnt, np.nan)[:, None]   # days lo .. d-1: strictly before day d
_iv_bbar, _iv_s2bar, _iv_zbar = _iv_mean[:, :INV_K], _iv_mean[:, INV_K], _iv_mean[:, INV_K + 1]; _iv_SBb = np.einsum('dkl,dl->dk', INV_SIG, np.nan_to_num(_iv_bbar))
_iv_mb_h = (_iv_SBb * INV_E).sum(axis=1) + _iv_zbar * ((_iv_SBb * np.nan_to_num(_iv_bbar)).sum(axis=1) + _iv_s2bar) / 2.0
INV_MBAR = {'hedged': np.where(_iv_ok & (_iv_cnt > 0), _iv_mb_h, np.nan)}; INV_MBAR['unhedged'] = INV_MBAR['hedged'] + INV_VL * (INV_QTOT + _iv_zbar / 2.0)
INV_RISK = 'hedged' if CFG.inv_hedged else 'unhedged'; INV_KIND = CFG.inv_kind; assert INV_KIND in ('relative', 'absolute'); _iv_ref = (_month == WREF_M) & _winable
INV_REF = {f: float(np.nanmedian(np.abs(M_INV[f][_iv_ref]))) for f in M_INV}


def inv_b(k: float, risk: str = INV_RISK, kind: str = INV_KIND) -> np.ndarray:
    """The inventory term in bp, added to the optimizer's charge. relative: -k (m / m_ref - 1), m_ref the day's reference request against today's book, so a request that adds more risk
    than the typical one is charged, one that adds less is credited, and k is the bp per 100% of excess. absolute: -k m / median |m| of the reference month (the first run's form)."""
    if kind == 'absolute':
        return -float(k) * M_INV[risk] / INV_REF[risk]
    mb = np.full(N, np.nan); mb[_iv_r] = INV_MBAR[risk][_iv_rd[_iv_r]]; return np.where(mb > 0, -float(k) * (M_INV[risk] / np.where(mb > 0, mb, np.nan) - 1.0), np.nan)


# two controls for what the covariance model adds. (a) the same term with every bond given the mean loadings and residual variance of its day x key group x tenor bucket: the factor model at the level of
# structure and tenor only, no bond-specific loading. (b) no factor model at all: the bond's DV01 per 100 par against the trailing mean, a plain duration tilt.
_iv_bc = np.where(np.isfinite(_iv_b1), _iv_b1, np.nan_to_num(_iv_b2)); _iv_sc = np.where(np.isfinite(_iv_s1), _iv_s1, np.nan_to_num(_iv_s2r)); _iv_SBc = np.einsum('nkl,nl->nk', INV_SIG[_iv_rd[_iv_r]], _iv_bc)
M_CELL = np.full(N, np.nan); M_CELL[_iv_r] = np.where(_iv_ready, (_iv_SBc * INV_E[_iv_rd[_iv_r]]).sum(axis=1) + _iv_z * ((_iv_SBc * _iv_bc).sum(axis=1) + _iv_sc) / 2.0, np.nan)
_iv_dvs = np.zeros(_iv_nd + 1); np.add.at(_iv_dvs, _iv_dd_ + 1, np.nan_to_num(_dvp[_iv_r][_iv_tw])); _iv_dvc = np.cumsum(_iv_dvs); INV_DVREF = (_iv_dvc[np.arange(_iv_nd)] - _iv_dvc[_iv_lo]) / np.where(_iv_cnt > 0, _iv_cnt, np.nan)


def inv_b_control(k: float, which: str) -> np.ndarray:
    """The control terms, same shape as the term of record: -k (x / x_ref - 1) with x the cell-loadings marginal risk (against the same reference request) or the bond's DV01 per 100 par (against its trailing mean)."""
    ref = np.full(N, np.nan); ref[_iv_r] = (INV_MBAR['hedged'] if which == 'cell loadings only' else INV_DVREF)[_iv_rd[_iv_r]]; x = M_CELL if which == 'cell loadings only' else np.where(_iv_rd >= 0, _dvp, np.nan)
    return np.where(ref > 0, -float(k) * (x / np.where(ref > 0, ref, np.nan) - 1.0), np.nan)


_iv_w = _tmw & np.isfinite(M_INV['hedged'])
_iv_cx = _iv_w & _eval; INV_CTRL_CORR = {w: float(pd.Series(inv_b(1.0)[_iv_cx]).corr(pd.Series(inv_b_control(1.0, w)[_iv_cx]), method='spearman')) for w in ('cell loadings only', 'duration only')}
print('rank correlation of the term with its two controls (near 1 = the bond-specific loadings add little to the ranking):', {k: round(v, 3) for k, v in INV_CTRL_CORR.items()})
print(f'marginal risk on {float(_iv_w.sum() / max(_tmw.sum(), 1)):.1%} of test winnable requests | loadings from: {pd.Series(INV_SRC[_tmw]).value_counts(normalize=True).round(4).to_dict()} | the bond is already in the book on {float((INV_QOWN[_tmw] != 0).mean()):.2%} | '
      f'reference request positive on {int((INV_MBAR[INV_RISK] > 0).sum())} of {_iv_nd} days | form of record: {INV_KIND}, {INV_RISK}')
_iv_rows = []
for kind in ('relative', 'absolute'):
    for f in M_INV:
        for m in TEST_M:
            s0 = _iv_w & (_month == m); b1 = inv_b(1.0, f, kind)[s0]; s = np.isfinite(b1); b1 = b1[s]; tot = np.abs(M_INV[f][s0][s])
            if not len(b1):
                continue
            _cov = np.abs(INV_PARTS['covariance with the book: factors'][s0][s] + INV_PARTS['covariance with the book: own bond'][s0][s] + (INV_PARTS['curve: the book'][s0][s] if f == 'unhedged' else 0.0))
            _iv_rows.append({'kind': kind, 'risk': f, 'month': m, 'requests': int(len(b1)), 'term at k = 1: median (bp)': float(np.median(b1)), 'p5 (bp)': float(np.percentile(b1, 5)), 'p95 (bp)': float(np.percentile(b1, 95)), 'charged': float((b1 < 0).mean()), 'credited': float((b1 > 0).mean()),
                             'share of |m|: covariance with the book': float(np.nanmedian(_cov / np.where(tot > 0, tot, np.nan))), 'sd within the day / sd overall': float(pd.Series(b1).groupby(_dnv[s0][s]).std().mean() / np.std(b1)) if np.std(b1) > 0 else np.nan})
INV_TERM = pd.DataFrame(_iv_rows).set_index(['kind', 'risk', 'month'])
print('The inventory term at k = 1 by month (negative = a charge). The relative kind should hold its median near zero and credit about half; the absolute kind drifts with the size of the book. '
      '"sd within the day / sd overall" near 1 means the term tells bonds apart, near 0 that it is a daily level:'); display(INV_TERM.round(4))
# ---- is it something production already prices?
_iv_e = _iv_w & _eval; _iv_x = M_INV[INV_RISK][_iv_e]
INV_CORR = pd.Series({nm: float(pd.Series(_iv_x).corr(pd.Series(v[_iv_e]), method='spearman')) for nm, v in (('production risk charge', _rsk), ('production liquidity charge', _liq), ('manual charge', _man), ('band half-width', _H0), ('request DV01 ($ per bp)', _usd),
                                                                                                       ('own-size part', INV_PARTS['own size']), ('covariance-with-the-book part', INV_PARTS['covariance with the book: factors']))}, name='rank correlation with the marginal risk')
print(f'Rank correlation of the marginal risk ({INV_RISK}) with what production and the earlier sections already use, scored winnable requests:'); display(INV_CORR.to_frame().round(3))
# ---- does the covariance with the book exist in the data? On every test winnable request with a panel row the next day: the bond's next-day move in excess of the curve (bp)
# times the book's next-day move, sum of q x the excess move of each bond held (dollars). Its expectation is (S q)_i, the factor and own-bond part of m. Likewise the squared move against S_ii.
_iv_n1 = np.searchsorted(_fidx, INV_DAYS, side='right'); _iv_has1 = _iv_n1 < len(_fidx); _iv_next = _fidx[np.minimum(_iv_n1, len(_fidx) - 1)]
_iv_ex = resid[['cusip', 'date']].assign(cusip=resid['cusip'].astype(str), x=(pd.to_numeric(resid['target_bp'], errors='coerce') - pd.to_numeric(resid['mmd_move_bp'], errors='coerce')).to_numpy(float)).dropna(subset=['x'])
_iv_ex = _iv_ex[_iv_ex['date'].isin(pd.DatetimeIndex(_iv_next[_iv_has1]))]
_iv_xb = _iv_ex[_iv_ex['cusip'].isin(set(INV_CUS))].pivot_table(index='date', columns='cusip', values='x', aggfunc='last').reindex(index=pd.DatetimeIndex(_iv_next), columns=INV_CUS).to_numpy(float)
INV_BOOKMOVE = np.where(_iv_has1, np.nansum(INV_Q * np.nan_to_num(_iv_xb), axis=1), np.nan); _iv_bcov = np.where(_iv_has1, np.abs(INV_Q * np.isfinite(_iv_xb)).sum(axis=1) / np.maximum(np.abs(INV_Q).sum(axis=1), 1e-12), np.nan)
_iv_vw = np.flatnonzero(_iv_w); _iv_xi = pd.DataFrame({'cusip': _cus[_iv_vw], 'date': _iv_next[_iv_rd[_iv_vw]]}).merge(_iv_ex.drop_duplicates(['cusip', 'date'], keep='last'), on=['cusip', 'date'], how='left')['x'].to_numpy(float)
_iv_pred = (INV_PARTS['covariance with the book: factors'] + INV_PARTS['covariance with the book: own bond'])[_iv_vw]; _iv_real = _iv_xi * INV_BOOKMOVE[_iv_rd[_iv_vw]]; _iv_okv = np.isfinite(_iv_pred) & np.isfinite(_iv_real)


def _iv_slope(x: np.ndarray, y: np.ndarray, d: np.ndarray) -> dict:
    """Least squares of y on x through the means, with a standard error clustered by request day (every request of a day shares the book's move)."""
    if len(x) < 100 or np.std(x) == 0:
        return {'requests': int(len(x)), 'slope (1 = the model is right)': np.nan, 't of the slope (day-clustered)': np.nan, 'correlation': np.nan}
    xc = x - x.mean(); b_ = float((xc * (y - y.mean())).sum() / (xc * xc).sum()); u = np.bincount(d, weights=xc * ((y - y.mean()) - b_ * xc)); se = float(np.sqrt((u * u).sum()) / (xc * xc).sum())
    return {'requests': int(len(x)), 'slope (1 = the model is right)': b_, 't of the slope (day-clustered)': b_ / se if se > 0 else np.nan, 'correlation': float(np.corrcoef(x, y)[0, 1])}


_iv_dc = _iv_rd[_iv_vw][_iv_okv]; _iv_pw = _iv_pred[_iv_okv] - pd.Series(_iv_pred[_iv_okv]).groupby(_iv_dc).transform('mean').to_numpy(); _iv_rw = _iv_real[_iv_okv] - pd.Series(_iv_real[_iv_okv]).groupby(_iv_dc).transform('mean').to_numpy()
INV_COVVAL = pd.DataFrame({'covariance with the book: realised product on (S q)_i': _iv_slope(_iv_pred[_iv_okv], _iv_real[_iv_okv], _iv_rd[_iv_vw][_iv_okv]),
                           'the same within the day (both sides less their day mean): what the relative term uses': _iv_slope(_iv_pw, _iv_rw, _iv_dc),
                           'own variance: squared next-day move on S_ii': _iv_slope(INV_VAR_I[_iv_vw][np.isfinite(_iv_xi)], _iv_xi[np.isfinite(_iv_xi)] ** 2, _iv_rd[_iv_vw][np.isfinite(_iv_xi)])}).T
print(f'Is the covariance with the book in the data? Next-day moves in excess of the curve, test winnable requests with a panel row the next day (the book\'s move covers {float(np.nanmean(_iv_bcov)):.1%} of its DV01):'); display(INV_COVVAL.round(4))
_iv_cq = pd.Series(_iv_pred[_iv_okv]).groupby(_month[_iv_vw][_iv_okv]).transform(lambda s: pd.qcut(s.rank(method='first'), 5, labels=False)).to_numpy() + 1
INV_COVQ = pd.DataFrame({'q': _iv_cq, 'pred': _iv_pred[_iv_okv], 'real': _iv_real[_iv_okv]}).groupby('q').agg(**{'requests': ('pred', 'size'), 'predicted covariance with the book, mean': ('pred', 'mean'), 'realised product, mean': ('real', 'mean')}); INV_COVQ.index.name = 'quintile of the predicted covariance'
print('... by quintile of the predicted covariance (the realised mean should rise with it):'); display(INV_COVQ.round(2))
_iv_cqd = pd.Series(_iv_pw).groupby(_iv_dc).transform(lambda s: pd.qcut(s.rank(method='first'), 5, labels=False) if len(s) >= 5 else np.nan).to_numpy() + 1
INV_COVQD = pd.DataFrame({'q': _iv_cqd, 'pred': _iv_pw, 'real': _iv_rw}).dropna(subset=['q']).groupby('q').agg(**{'requests': ('pred', 'size'), 'predicted covariance less the day mean': ('pred', 'mean'), 'realised product less the day mean': ('real', 'mean')}); INV_COVQD.index.name = 'quintile within the day'
print('... and within the day, the test that matters for a term that only ranks the requests of a day (the pooled slope above also carries the size of the book, which the term divides out):'); display(INV_COVQD.round(2))
# ---- production's wins by quintile of the marginal risk, and by whether the bond was already in the book
_iv_p = _iv_e & _wlog & S_OK; _iv_q5 = np.full(N, -1); _iv_q5[_iv_p] = pd.Series(M_INV[INV_RISK][_iv_p]).groupby(_month[_iv_p]).transform(lambda s: pd.qcut(s.rank(method='first'), 5, labels=False)).to_numpy() + 1
_iv_hold = np.full(N, np.nan); _iv_hm = WF_MATCH[WF_MATCH['sold_par'] > 0]; _iv_hold[_iv_hm['bt_row'].to_numpy(int)] = _iv_hm['hold_bdays'].to_numpy(float)
_iv_wf = pd.DataFrame({'q': _iv_q5[_iv_p], 'inbook': np.where(INV_QOWN[_iv_p] != 0, 'bond already in the book', 'bond not in the book'), 'b': inv_b(1.0)[_iv_p], 'usd': _usd[_iv_p], 'man': _man[_iv_p], 'rsk': _rsk[_iv_p], 'n': M_REC_N[_iv_p], 'real': _M_REAL[_iv_p], 'hold': _iv_hold[_iv_p], 'own': (INV_QOWN[_iv_p] != 0).astype(float), 'nc': (M_REC_N * _dvp * 100.0)[_iv_p], 'rc': (_M_REAL * _dvp * 100.0)[_iv_p], 'nd': (M_REC_N * _usd)[_iv_p], 'rd': (_M_REAL * _usd)[_iv_p],
                       'tb': np.asarray(_rq_tb).astype(str)[_iv_p], 'mo': _month[_iv_p], 'm': M_INV[INV_RISK][_iv_p]})
_iv_agg = {'wins': ('b', 'size'), 'term at k = 1, median (bp)': ('b', 'median'), 'DV01, median ($ per bp)': ('usd', 'median'), 'bond already in the book': ('own', 'mean'), 'manual charge, mean (bp)': ('man', 'mean'), 'production risk charge, mean (bp)': ('rsk', 'mean'),
           'markout of record, net: mean (bp)': ('n', 'mean'), '... in cents per 100 par': ('nc', 'mean'), '... in dollars per fill': ('nd', 'mean'), 'realised round trip: mean (bp)': ('real', 'mean'), '... in cents per 100 par ': ('rc', 'mean'), '... in dollars per fill ': ('rd', 'mean'),
           'closed lots': ('real', 'count'), 'days held, mean': ('hold', 'mean')}
INV_WINS = _iv_wf.groupby('q').agg(**_iv_agg); INV_WINS.index.name = 'marginal-risk quintile within the month (5 = adds most risk)'; INV_OWN = _iv_wf.groupby('inbook').agg(**{k: v for k, v in _iv_agg.items() if k != 'bond already in the book'})
print('Production\'s wins by quintile of the marginal risk they added: what the desk got for them and how long it held them:'); display(INV_WINS.round(3))
_iv_wf['qt'] = _iv_wf.groupby(['mo', 'tb'])['m'].transform(lambda s: pd.qcut(s.rank(method='first'), 5, labels=False) if len(s) >= 5 else np.nan) + 1
INV_WINS_T = _iv_wf.dropna(subset=['qt']).groupby('qt').agg(**_iv_agg); INV_WINS_T.index.name = 'marginal-risk quintile within the month and tenor bucket (5 = adds most risk)'
print('... the same with the tenor held fixed (quintiles inside each month x tenor bucket). A round trip in bp of yield is smaller on a long bond for the same edge in price, so read the cents and dollars; if the gradient survives here it is not just duration:'); display(INV_WINS_T.round(3))
print('... and by whether the desk already held the bond (a worse round trip and a longer hold on the high quintiles may be this, a bond the desk keeps buying and cannot sell):'); display(INV_OWN.round(3))
record('inventory_term', kind=INV_KIND, risk=INV_RISK, control_rank_correlation=INV_CTRL_CORR, coverage=float(_iv_w.sum() / max(_tmw.sum(), 1)), loadings_from=pd.Series(INV_SRC[_tmw]).value_counts(normalize=True).round(5).to_dict(), by_month=flat_records(INV_TERM.reset_index()), correlations=INV_CORR.round(4).to_dict(),
       covariance_validation=flat_records(INV_COVVAL), covariance_by_quintile=flat_records(INV_COVQ), covariance_within_day=flat_records(INV_COVQD), wins_by_quintile=flat_records(INV_WINS), wins_by_quintile_tenor_fixed=flat_records(INV_WINS_T), wins_by_in_book=flat_records(INV_OWN), seconds=time.perf_counter() - _iv_t1)
print(f'[15-2] {time.perf_counter() - _iv_t1:.0f}s')

# %%
CELL_T('15. The inventory term in the optimizer: with the manual charge kept, and in its place [3]')
_iv_t2 = time.perf_counter()
_iv_evd = np.unique(_iv_rd[ROWS_S][_eval[ROWS_S]]); _iv_usd0 = np.nan_to_num(_usd)


def risk_added(p: dict, form: str = INV_RISK) -> dict:
    """The risk a policy's fills add to the book the desk had: per scored day, the change in the book's 1-day variance from the day's wins taken together
    (their own variance plus twice their covariance with the start-of-day book); reported as the root of the mean daily change, in $k, with the DV01 bought."""
    r = p['rows']; win = p['w'] & _eval[r] & np.isfinite(_usd[r]) & (_iv_rd[r] >= 0); rr = r[win]; d = _iv_rd[rr]; z = _usd[rr]
    A = np.zeros((_iv_nd, INV_K)); np.add.at(A, d, z[:, None] * INV_BETA[rr]); W = np.bincount(d, weights=z, minlength=_iv_nd)
    dv = np.einsum('dk,dkl,dl->d', A, INV_SIG, A) + 2.0 * np.einsum('dk,dkl,dl->d', A, INV_SIG, INV_E)
    g = pd.DataFrame({'d': d, 'c': _cus[rr], 'z': z, 'q': INV_QOWN[rr], 's2': INV_S2[rr]}).groupby(['d', 'c'], sort=False).agg(w=('z', 'sum'), q=('q', 'first'), s2=('s2', 'mean')).reset_index()
    dv += np.bincount(g['d'].to_numpy(), weights=((2.0 * g['q'] * g['w'] + g['w'] ** 2) * g['s2']).to_numpy(float), minlength=_iv_nd)
    if form == 'unhedged':
        dv += INV_VL * (2.0 * INV_QTOT * W + W ** 2)
    dv, W = dv[_iv_evd], W[_iv_evd]
    return {'risk': float(np.sign(dv.mean()) * np.sqrt(abs(dv.mean())) / 1e3), 'dv01': float(W.mean() / 1e3), 'var': float(dv.mean()), 'dv_d': dv, 'W_d': W}


def inv_level(y0: np.ndarray, rows: np.ndarray, weight: np.ndarray) -> tuple[np.ndarray, pd.DataFrame]:
    """Per month, the flat yield shift (bisection) that brings the policy's weighted wins to production's: weight one matches the win count, weight the request's DV01 matches the DV01 bought."""
    mo, mi = np.unique(_mo_code[rows], return_inverse=True); nM = len(mo); wt = weight[rows]; tgt = np.bincount(mi, weights=wt * _wlog[rows], minlength=nM); lo, hi = np.full(nM, -float(CFG.rpl_level_range)), np.full(nM, float(CFG.rpl_level_range))

    def tot(d: np.ndarray) -> np.ndarray:
        return np.bincount(mi, weights=wt * bt_win_fast(rows, y0 + d[mi]), minlength=nM)
    for _ in range(int(CFG.rpl_level_iters)):
        mid = (lo + hi) / 2.0; many = tot(mid) > tgt; lo = np.where(many, mid, lo); hi = np.where(many, hi, mid)
    c_lo, c_hi = tot(lo), tot(hi); pick = np.abs(c_lo - tgt) <= np.abs(c_hi - tgt); d = np.where(pick, lo, hi); c = np.where(pick, c_lo, c_hi)
    return d[mi], pd.DataFrame({'month': np.asarray(_mo_levels)[mo], 'level (bp)': 100.0 * d, 'mismatch': (c - tgt) / np.where(tgt > 0, tgt, np.nan)}).set_index('month')


def inv_quote(name: str, charges: np.ndarray) -> np.ndarray:
    """The unlevelled quote of a policy on the scoring population, cached under its name and inputs; every levelling of it reuses this one pass through the optimizer."""
    ch = np.asarray(charges, float)[ROWS_S]; key = f'INV|{name}'
    return cached('pol_' + hashlib.sha1(key.encode()).hexdigest()[:12], lambda: pd.DataFrame({'y0': bt_final(requote(ROWS_S, ch), ROWS_S)}), quiet=True, deps=[_q_fp, key, float(np.nansum(ch)), int(len(ROWS_S)), int(ROWS_S.sum())], code=[requote, bt_optimize])['y0'].to_numpy(float)


INV_TARGETS = {'as is': None, 'at production\'s win count': np.ones(N), 'at production\'s DV01': _iv_usd0}


def inv_policy(name: str, y0: np.ndarray, target: str) -> dict:
    sh, lv = (np.zeros(len(ROWS_S)), pd.DataFrame({'level (bp)': [0.0], 'mismatch': [0.0]})) if INV_TARGETS[target] is None else inv_level(y0, ROWS_S, INV_TARGETS[target]); y = y0 + sh
    w = bt_win_fast(ROWS_S, y); e, src, cause = bt_eq(ROWS_S, y, w); return {'name': f'{name} | {target}', 'rows': ROWS_S, 'w': w, 'e': e, 'src': src, 'cause': cause, 'levels': lv}


def risk_vs(ra: dict, rb: dict) -> dict:
    """Policy against base: the change in the 1-day sd its fills add, in the DV01 bought, and in the sd per unit of DV01, the last with a request-day bootstrap interval."""
    if not (rb['var'] > 0 and rb['dv01'] > 0 and ra['dv01'] > 0):
        return {'risk added vs the base': np.nan, 'DV01 bought vs the base': np.nan, 'risk per unit of DV01 vs the base': np.nan, 'risk per DV01: p5': np.nan, 'risk per DV01: p95': np.nan}
    sd, dv = np.sqrt(max(ra['var'], 0.0) / rb['var']), ra['dv01'] / rb['dv01']; bi = _boot_idx(len(_iv_evd)); va, vb, wa, wb = ra['dv_d'][bi].mean(1), rb['dv_d'][bi].mean(1), ra['W_d'][bi].mean(1), rb['W_d'][bi].mean(1)
    ok = (vb > 0) & (wa > 0) & (wb > 0); bt = np.sqrt(np.maximum(va[ok], 0.0) / vb[ok]) / (wa[ok] / wb[ok]) - 1.0
    return {'risk added vs the base': sd - 1.0, 'DV01 bought vs the base': dv - 1.0, 'risk per unit of DV01 vs the base': sd / dv - 1.0, 'risk per DV01: p5': float(np.percentile(bt, 5)) if len(bt) else np.nan, 'risk per DV01: p95': float(np.percentile(bt, 95)) if len(bt) else np.nan}


_iv_yF = inv_quote('formula', _c_base); INV_BASE = {('manual', t): PM for t in INV_TARGETS}; INV_BASE.update({('formula', t): inv_policy('formula', _iv_yF, t) for t in INV_TARGETS if t != 'as is'})
_iv_base_r = {k_: risk_added(p_) for k_, p_ in INV_BASE.items() if k_[1] != 'as is' or k_[0] == 'manual'}; _iv_pm_r = {f: risk_added(PM, f) for f in M_INV}
print(f'the risk production\'s fills added to the book, {EVAL_M[0]}..{EVAL_M[-1]}: 1-day sd of a day\'s purchases with their covariance with the book ${_iv_pm_r["hedged"]["risk"]:,.1f}k curve hedged, ${_iv_pm_r["unhedged"]["risk"]:,.1f}k unhedged, on ${_iv_pm_r["hedged"]["dv01"]:,.1f}k per bp of DV01 bought a day '
      f'| the flat formula F at the same DV01: ${_iv_base_r[("formula", "at production" + chr(39) + "s DV01")]["risk"]:,.1f}k')
INV_TERMS = {'covariance with the book (the term)': lambda k: inv_b(k), 'control: cell loadings only': lambda k: inv_b_control(k, 'cell loadings only'), 'control: duration only': lambda k: inv_b_control(k, 'duration only')}
_iv_rows = []
for tname, fb in INV_TERMS.items():     # the policies run on the form of record (a relative term on the unhedged risk is a few hundredths of a bp, the curve part being the same for every bond)
    is_term = tname.startswith('covariance')
    for k in CFG.inv_k:
        b = np.nan_to_num(np.round(fb(k), 2)); bb = b[ROWS_S][_eval[ROWS_S]]
        for base_nm, cbase, label in (('manual', _ch, 'manual charge kept'), ('formula', _c_base, 'in place of the manual charge')):
            if base_nm == 'formula' and not is_term:
                continue
            y0 = inv_quote((f'{INV_KIND} | {INV_RISK} | k {k:g} | {base_nm}' if is_term else f'{tname} | k {k:g} | {base_nm}'), cbase + b)
            for target in INV_TARGETS:
                if (base_nm, target) not in INV_BASE:
                    continue
                p = inv_policy(f'{tname} k {k:g} {base_nm}', y0, target); pbase = INV_BASE[(base_nm, target)]; f = facts(p, PM); ra = risk_added(p); rv = risk_vs(ra, _iv_base_r[(base_nm, target)])
                sx, sr = d_stats(p, pbase, VAL['exact price']), d_stats(p, pbase, VAL[VAL_REC]); gate_ok = bool(max(f['valued on the tangent'], f['decided on a clamped or tangent threshold']) <= CFG.gate_max)
                _iv_rows.append({'term': tname, 'policy': f'{label}, {target}', 'k': float(k), 'against': 'production' if base_nm == 'manual' else f'F {target}', 'charged': float((bb < 0).mean()), 'credited': float((bb > 0).mean()), 'term, median |bp|': float(np.median(np.abs(bb[bb != 0]))) if (bb != 0).any() else 0.0,
                                 'level, mean (bp)': float(p['levels']['level (bp)'].mean()), 'wins kept vs production': f'{f["wins kept"]:,} ({f["kept share"]:.1%})', 'kept share': f['kept share'], 'new wins': f['new wins'], 'net wins': f['net wins'],
                                 f'total win rate (prod {f["win rate, base"]:.2%})': f['win rate'], 'cover change on kept wins (cents per 100 par)': f['cover change on kept wins (cents per 100 par)'], 'paid over the print on new wins (cents per 100 par)': f['paid over the print on new wins (cents per 100 par)'],
                                 'D | exact price (bp)': sx['D (bp)'], 't | exact': sx['t'], 'p5 | exact': sx['p5'], 'p95 | exact': sx['p95'], '$k per month | exact': sx['$k per month'], f'D | {VAL_REC} (bp)': sr['D (bp)'], 't | record': sr['t'], 'p5 | record': sr['p5'], 'p95 | record': sr['p95'],
                                 '$k per month | record': sr['$k per month'], 'risk added ($k, 1-day sd)': ra['risk'], **rv, 'valued on the tangent': f['valued on the tangent'], 'gate ok': gate_ok})
                del p
INV_POL = pd.DataFrame(_iv_rows).set_index(['term', 'policy', 'k']).sort_index(); policy_log('the inventory term')
_iv_lev = ~INV_POL.index.get_level_values('policy').str.endswith('as is'); _iv_rp = INV_POL['risk per unit of DV01 vs the base'].astype(float)
INV_POL['$k per month at the exact price per 1% of risk per DV01 removed'] = np.where(_iv_rp < 0, INV_POL['$k per month | exact'] / (-100.0 * _iv_rp), np.nan)
# the reading fixed before the v7.2 run: on the levelled policies, less risk per unit of DV01 than the base, D not below zero beyond its interval at the exact price and under the exit of record (v7.3: and the gate)
INV_POL['passes'] = (_iv_rp < 0) & (INV_POL['p95 | record'] >= 0) & (INV_POL['p95 | exact'] >= 0) & INV_POL['gate ok'] & _iv_lev
# the desk's own tolerance, stated on 2026-12-02 after the v7.2 run: keep at least retention_floor of production's wins, win at least as many, pay at most cover_tolerance_cents more on the kept cover,
# and lower the risk per unit of DV01 by more than its sampling noise. It prices the risk reduction at whatever the exact-price cost turns out to be, which the next column states.
INV_POL['within the desk\'s tolerance'] = ((INV_POL['kept share'] >= CFG.retention_floor) & (INV_POL['net wins'] >= 0) & (INV_POL['cover change on kept wins (cents per 100 par)'] <= CFG.cover_tolerance_cents) & (INV_POL['risk per DV01: p95'] < 0) & INV_POL['gate ok']
                                           & INV_POL.index.get_level_values('policy').str.startswith('manual'))
_iv_show = [c for c in INV_POL.columns if c != 'kept share']; _iv_tn = next(iter(INV_TERMS))
print(f'\nTHE INVENTORY TERM, {INV_KIND}, {INV_RISK}, {EVAL_M[0]}..{EVAL_M[-1]}. D is against the base named in "against" (bp per request); the risk columns are 1-day sd against the same base, with a request-day bootstrap interval on the risk per DV01; cover change: minus is better:')
display(INV_POL.loc[_iv_tn][_iv_show].round(4))
_iv_dvp = 'manual charge kept, at production\'s DV01'
INV_COST = INV_POL.xs(_iv_dvp, level='policy')[['kept share', 'net wins', 'cover change on kept wins (cents per 100 par)', 'risk per unit of DV01 vs the base', 'risk per DV01: p5', 'risk per DV01: p95', 'D | exact price (bp)', '$k per month | exact',
                                               '$k per month at the exact price per 1% of risk per DV01 removed', f'D | {VAL_REC} (bp)', '$k per month | record', 'within the desk\'s tolerance']]
print('\nWHAT A POINT OF RISK COSTS, the term against its two controls, manual charge kept, at production\'s DV01. If the controls remove risk per DV01 at the same or a lower price, the bond-specific covariance adds nothing to a tilt by structure, tenor or duration:'); display(INV_COST.round(4))


def _iv_line(pol: str) -> str:
    t = INV_POL.loc[(_iv_tn, pol)]; ok = t.index[t['passes'].to_numpy()]; r = t.loc[float(max(ok))] if len(ok) else t.loc[t['risk per unit of DV01 vs the base'].astype(float).idxmin()]
    head = (f'k = {", ".join(f"{x:g}" for x in ok)} pass; at k = {float(max(ok)):g}' if len(ok) else f'no k passes; the largest fall in risk per unit of DV01 is at k = {float(r.name):g}')
    return (f'{pol[0].upper()}{pol[1:]}: {head}: risk per unit of DV01 {r["risk per unit of DV01 vs the base"]:+.1%} (interval {r["risk per DV01: p5"]:+.1%} to {r["risk per DV01: p95"]:+.1%}), DV01 bought {r["DV01 bought vs the base"]:+.1%}, {r["kept share"]:.1%} of production\'s wins kept, '
            f'D {r["D | exact price (bp)"]:+.4f} bp at the exact price (interval {r["p5 | exact"]:+.4f} to {r["p95 | exact"]:+.4f}, {r["$k per month | exact"]:+,.0f} thousand dollars a month) and {r[f"D | {VAL_REC} (bp)"]:+.4f} bp under the exit of record (interval {r["p5 | record"]:+.4f} to {r["p95 | record"]:+.4f}, '
            f'{r["$k per month | record"]:+,.0f} thousand a month)')


_iv_cv = INV_COVVAL.iloc[0]; _iv_cw = INV_COVVAL.iloc[1]; _iv_tol = INV_POL.loc[_iv_tn]; _iv_tol = _iv_tol[_iv_tol['within the desk\'s tolerance']]
_iv_cpp = INV_COST['$k per month at the exact price per 1% of risk per DV01 removed'].astype(float).groupby('term').mean()
INV_READ = (f'Inventory term ({INV_KIND}, {INV_RISK}; open loop on the desk\'s actual book). Realised daily sd of the book ${BOOK_VAL["realised daily sd ($k)"]:,.0f}k against ${BOOK_VAL["predicted daily sd, mean ($k)"]:,.0f}k predicted, {BOOK_VAL["share of days inside +-2 predicted sd"]:.1%} of days inside 2 predicted sd. '
            f'Covariance with the book: slope {_iv_cv["slope (1 = the model is right)"]:.2f} pooled (t {_iv_cv["t of the slope (day-clustered)"]:.1f}), {_iv_cw["slope (1 = the model is right)"]:.2f} within the day (t {_iv_cw["t of the slope (day-clustered)"]:.1f}). '
            + ' '.join(_iv_line(pl) + '.' for pl in (_iv_dvp, 'in place of the manual charge, at production\'s DV01'))
            + (f' Within the desk\'s tolerance (kept >= {CFG.retention_floor:.0%}, wins >= production, cover on kept wins up by at most {CFG.cover_tolerance_cents:g} cent, risk per DV01 down beyond its interval): ' +
               ('; '.join(f'{pl}, k = {k:g} (risk per DV01 {r["risk per unit of DV01 vs the base"]:+.1%}, cover {r["cover change on kept wins (cents per 100 par)"]:+.2f} cents, {int(r["net wins"]):+,} wins, {r["$k per month | exact"]:+,.0f} thousand dollars a month at the exact price)' for (pl, k), r in _iv_tol.iterrows()) if len(_iv_tol) else 'no row') + '.')
            + ' Dollars a month at the exact price for each 1% of risk per DV01 removed, averaged over k (minus is a cost): ' + ', '.join(f'{t_}: {v:+,.0f} thousand dollars a month' for t_, v in _iv_cpp.items() if np.isfinite(v)) + '.')
print('\nREADING:', INV_READ)
fig, ax = plt.subplots(1, 2, figsize=(15, 4.8))
for tname, g in INV_COST.reset_index().groupby('term'):
    ax[0].plot(100.0 * g['risk per unit of DV01 vs the base'], g['$k per month | exact'], 'o-', label=tname); [ax[0].annotate(f'k={k:g}', (100.0 * x, y), fontsize=7) for k, x, y in zip(g['k'], g['risk per unit of DV01 vs the base'], g['$k per month | exact'])]
for pol, g in INV_POL.loc[_iv_tn].reset_index().groupby('policy'):
    if pol.startswith('manual'):
        ax[1].plot(100.0 * g['risk added vs the base'], g['$k per month | exact'], 'o-', label=pol.replace('manual charge kept, ', ''))
for a_, ttl, xl in zip(ax, ('The term against its controls, manual charge kept, at production\'s DV01', 'The term by levelling, manual charge kept: how the risk is removed'), ('change in the risk the fills add per unit of DV01 (%)', 'change in the risk the fills add (%)')):
    a_.axhline(0, color='k', lw=0.5); a_.axvline(0, color='k', lw=0.5); a_.set_xlabel(xl); a_.set_ylabel('$k a month at the exact price, against production'); a_.set_title(ttl, fontsize=10); a_.legend(fontsize=8)
savefig('15_inventory_policies')
record('inventory_policies', kind=INV_KIND, risk=INV_RISK, table=flat_records(INV_POL.reset_index()), cost_of_risk=flat_records(INV_COST.reset_index()), production_risk={f: {k_: v for k_, v in r.items() if not isinstance(v, np.ndarray)} for f, r in _iv_pm_r.items()}, reading=INV_READ, seconds=time.perf_counter() - _iv_t2)
print(f'[15-3] {time.perf_counter() - _iv_t2:.0f}s')

# %% [markdown]
# ## 16. Summary
#
# The results in the order a reader should take them: is the machine valid, what is the exit, what does the band term do beside the manual charge,
# what is the manual charge worth over the formula and does the band recover any of it, and what the inventory term does to the risk the fills add to
# the book. Then the registry and the runtimes.

# %%
CELL_T('16. Summary and registry [1]')
_rec = D_PM_F.loc[VAL_REC]; _ex = D_PM_F.loc['exact price']; _hr = HEAD.loc[VAL_REC]; _hx = HEAD.loc['exact price']
_bbest = _sb['cover change on kept wins (cents per 100 par)'].astype(float).idxmin(); _bb = STAGE_B.loc[_bbest]
_chk = (f' Reproduction check against the earlier write-up: largest absolute gap on D(PM, F) {V6_CHECK.loc[[i for i in V6_CHECK.index if i.startswith("D(PM, F)")], "here - write-up"].abs().max():.4f} bp, on F\'s kept share '
        f'{abs(V6_CHECK.loc["kept share", "here - write-up"]):.4f}.') if len(V6_CHECK) else ''
SUMMARY = (
    f'Validity: production reproduced on every request on the exact thresholds; scoring population {len(ROWS_S):,} test requests ({POP_M["in the population"].mean():.1%} of winnable, the same for every policy). F: {gate_line(F_FACTS)}. Headline: {gate_line(VH_FACTS)}.{_chk} '
    f'Exit of record{" by rule" if EXIT_RECORD == EXIT_RULE else " (override)"}: {EXIT_RECORD_LABEL}, net of the market move (MAE against the realised round trip {REGISTRY["exit_grid"]["record_mae"]:.1f} bp, {REGISTRY["exit_grid"]["benchmark_mae"]:.1f} bp with no markout). '
    f'Band term: the monthly credited share ranges over {REGISTRY["band_term"]["credited_share_range_by_form"].get("raw", float("nan")):.1%} in the raw form and {REGISTRY["band_term"]["credited_share_range_by_form"].get("calibrated", float("nan")):.1%} in the calibrated one. '
    f'Stage B (manual charge kept): {STAGE_B_READ}; the setting with the best cover change ({_bbest[0]} form, charge {_bbest[1]:g} / credit {_bbest[2]:g}) keeps {_bb["kept share"]:.1%}, adds {int(_bb["new wins"]):,} new wins, '
    f'cover on kept wins {_bb["cover change on kept wins (cents per 100 par)"]:+.3f} cents, pays {_bb["paid over the print on new wins (cents per 100 par)"]:.2f} cents over the print. '
    f'Replacement test: F keeps {F_FACTS["kept share"]:.1%} of production\'s wins at the same count. D(PM, F) is {_ex["D (bp)"]:+.4f} bp at the exact price (t {_ex["t"]:.1f}) and {_rec["D (bp)"]:+.4f} bp under the exit of record (t {_rec["t"]:.1f}, interval {_rec["p5"]:+.4f} to {_rec["p95"]:+.4f}). '
    f'{EXIT_SENS_READ} Headline pair charge {HEADLINE[0]:g} / credit {HEADLINE[1]:g} (chosen on {WREF_M}): D(V, F) {_hx["D(V, F) D (bp)"]:+.4f} bp at the exact price (t {_hx["D(V, F) t"]:.1f}), {_hr["D(V, F) D (bp)"]:+.4f} bp under the exit of record (t {_hr["D(V, F) t"]:.1f}); '
    + (f'capture {_hr["capture"]:+.1%} (interval {_hr["capture p5"]:+.1%} to {_hr["capture p95"]:+.1%}).' if bool(_hr['readable']) else 'the capture is not readable under the exit of record because D(PM, F) is not positive beyond its noise.'))
SUMMARY += ' ' + INV_READ
print('SUMMARY:', SUMMARY)
if PRICING_LOG:
    print('\nPricing service calls this run:'); display(pd.DataFrame(PRICING_LOG).groupby(['cell', 'endpoint'])[['new inputs', 'failed', 'answered but not priceable']].sum().assign(down=pd.DataFrame(PRICING_LOG).groupby(['cell', 'endpoint'])['down'].any()))
else:
    print('\nPricing service: every input of this run was answered from the store (or the service was replaced by PRICING_OVERRIDE)')
record('summary', text=SUMMARY, pricing_log=PRICING_LOG, audits={'settle': REGISTRY['replay'].get('settle'), 'cover': REGISTRY['replay'].get('cover'), 'carry': REGISTRY.get('carry')})
CELL_T('end')
ct = pd.DataFrame(CELL_LOG); ct['share'] = ct['seconds'] / ct['seconds'].sum()
if CACHE_LOG:
    _cl = pd.DataFrame(CACHE_LOG); _cl = _cl[~_cl['stage'].str.startswith('pol_')]; ct['cached stages'] = ct['cell'].map(_cl.groupby('cell').apply(lambda g: ', '.join(f'{r.stage} ({r.status}, {r.seconds:.0f}s)' for r in g.itertuples()), include_groups=False)).fillna('')
    _pl_ = pd.DataFrame(CACHE_LOG); _pl_ = _pl_[_pl_['stage'].str.startswith('pol_')]
    print(f'policy quotes: {len(_pl_)} ({int((_pl_["status"] == "reused").sum())} read from the cache, {int((_pl_["status"] != "reused").sum())} computed in {_pl_.loc[_pl_["status"] != "reused", "seconds"].sum():.0f}s)')
print(f'Runtime: {ct["seconds"].sum() / 60:.1f} min over {len(ct)} cells'); display(ct.set_index('cell').round(1))
record('runtime', total_seconds=float(ct['seconds'].sum()), cells=ct.round(2).to_dict(orient='records'))
(ARTIFACTS / 'results_registry_width_charge_v7.json').write_text(json.dumps(REGISTRY, indent=2, default=str), encoding='utf-8')
print('registry written:', ARTIFACTS / 'results_registry_width_charge_v7.json')
