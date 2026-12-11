#!/usr/bin/env python3
"""Generalisation accuracy across independently trained ABC networks (Figure 1b).

Reads recorded evaluation histories. Interpolation and extrapolation accuracies
are averaged within each seed for the count and joint generalisation groups.
Mean and sample standard deviation are then computed across seeds.
Exports the manuscript accuracy panel and source data tables."""
from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter, FuncFormatter
import numpy as np
import pandas as pd

import paper_plot_style as ps

LABELS = {
    "train": "Training set",
    "count_interpolation": "Count interpolation",
    "extrapolation": "Count extrapolation",
    "compositional": "Novel symbol combinations",
    "count_plus_compositional": "Count interpolation + symbols",
    "extrapolation_plus_compositional": "Count extrapolation + symbols",
}
SPLITS = list(LABELS)


PANELS = {
    "all_six": ("Generalisation performance", SPLITS),
    "counts": ("Count generalisation", [
        "train", "count_interpolation", "extrapolation"]),
    "symbols": ("Symbol generalisation", [
        "train", "compositional"]),
    "joint_with_training": ("Count + symbol generalisation", [
        "train", "count_plus_compositional", "extrapolation_plus_compositional"]),
    "joint_only_MAIN": ("Generalisation to new counts and symbols", [
        "count_plus_compositional", "extrapolation_plus_compositional"]),
}

# The three conceptual categories for the new main-text summary plot.
# We macro-average interpolation/extrapolation within EACH seed, so the
# sample SD is computed over independent seed-level scores, not over split rows.
GENERALISATION_GROUPS = {
    'counts': ('count_interpolation', 'extrapolation'),
    'symbols': ('compositional',),
    'counts_plus_symbols': (
        'count_plus_compositional', 'extrapolation_plus_compositional'
    ),
}
GENERALISATION_GROUP_LABELS = {
    'counts': 'New counts',
    'symbols': 'New symbol combinations',
    'counts_plus_symbols': 'New counts + symbols',
}

ALIASES = {
    "train": ["train", "training", "training_set"],
    "count_interpolation": ["count_interpolation", "interpolation", "interp", "count_interp"],
    "extrapolation": ["extrapolation", "count_extrapolation", "extrapol", "extrap"],
    "compositional": ["compositional", "fillers", "heldout_fillers", "novel_fillers",
                       "novel_combinations", "symbol_combinations"],
    "count_plus_compositional": ["count_plus_compositional", "count_interp_comp",
                                 "count_interpolation_plus_compositional",
                                 "interpolation_plus_compositional", "interp_plus_compositional",
                                 "count_plus_fillers", "count_interpolation_plus_fillers",
                                 "interp_plus_fillers"],
    "extrapolation_plus_compositional": ["extrapolation_plus_compositional", "extrap_comp",
                                         "count_extrapolation_plus_compositional",
                                         "extrap_plus_compositional", "extrapolation_plus_fillers",
                                         "count_extrapolation_plus_fillers"],
}
ALIAS_TO_SPLIT = {alias: split for split, names in ALIASES.items() for alias in names}
METRICS = ["free_rollout_aligned_token_accuracy", "aligned_token_accuracy",
           "free_rollout_aligned_accuracy", "aligned_accuracy"]
GENERIC_METRICS = ["free_rollout_token_accuracy", "token_accuracy"]


def canonical(raw):
    name = re.sub(r"_+", "_", re.sub(r"[\s/\-]+", "_", str(raw).lower().strip()))
    while True:
        before = name
        for prefix in ("free_rollout_", "eval_", "test_", "val_"):
            if name.startswith(prefix):
                name = name[len(prefix):]
        if name == before:
            break
    if name in ALIAS_TO_SPLIT:
        return ALIAS_TO_SPLIT[name]
    if "extra" in name or "extrap" in name:
        return ("extrapolation_plus_compositional" if any(
            s in name for s in ("comp", "fill", "symbol", "comb")) else "extrapolation")
    if "interp" in name:
        return ("count_plus_compositional" if any(
            s in name for s in ("comp", "fill", "symbol", "comb")) else "count_interpolation")
    if any(s in name for s in ("comp", "fill", "comb", "symbol")):
        return "compositional"
    if name.startswith("train"):
        return "train"
    raise ValueError(f"Unrecognised evaluation split: {raw!r}")


def numeric(x, label):
    try:
        values = pd.to_numeric(x, errors="raise").to_numpy(dtype=float)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{label}: nonnumeric value") from exc
    if not np.isfinite(values).all():
        raise ValueError(f"{label}: NaN/infinite/missing data — refusing to impute")
    return values


def read_one_csv(path, seed, units, allow_generic):
    df = pd.read_csv(path)
    if df.empty:
        raise ValueError(f"{path} is empty")
    uc = next((c for c in ("update", "step", "iteration", "epoch") if c in df), None)
    if uc is None:
        raise ValueError(f"{path}: no update/step/epoch column")
    updates = numeric(df[uc], f"{path}/{uc}")
    if np.any(updates < 0) or np.any(updates != np.round(updates)):
        raise ValueError(f"{path}: training update must be nonnegative integer")
    updates = updates.astype(int)
    allowed = METRICS + (GENERIC_METRICS if allow_generic else [])
    out = []
    used_columns = []

    if "split" in df:
        col = next((m for m in allowed if m in df), None)
        if col is None:
            raise ValueError(f"{path}: no explicitly aligned accuracy column")
        out.append(pd.DataFrame({"seed": seed, "update": updates,
            "split": [canonical(x) for x in df["split"]],
            "accuracy": numeric(df[col], f"{path}/{col}")}))
        used_columns.append(col)
    else:
        # A metric column must be read ONCE, even if its suffix matches
        # two names (e.g. aligned_token_accuracy and token_accuracy).
        best = {}
        for col in df:
            for rank, suffix in enumerate(allowed):
                if col.lower().endswith("_" + suffix):
                    split = canonical(col[: -len(suffix) - 1])
                    if split in best and best[split][0] == rank:
                        raise ValueError(f"{path}: ambiguous columns for {split}")
                    if split not in best or rank < best[split][0]:
                        best[split] = (rank, col)
                    break
        if not best:
            raise ValueError(f"{path}: no explicit aligned accuracy columns found")
        for split, (_, col) in best.items():
            out.append(pd.DataFrame({"seed": seed, "update": updates,
                "split": split, "accuracy": numeric(df[col], f"{path}/{col}")}))
            used_columns.append(col)

    raw = pd.concat(out, ignore_index=True)
    if units == "percent":
        raw["accuracy"] /= 100.0
    if (raw["accuracy"].lt(0) | raw["accuracy"].gt(1)).any():
        raise ValueError(f"{path}: accuracy outside 0..1; check --accuracy-units")
    if raw.duplicated(["seed", "split", "update"]).any():
        raise ValueError(f"{path}: duplicate seed/split/update values")
    provenance = {"seed": seed, "source": str(path.resolve()),
                  "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                  "metric_columns": used_columns}
    return raw, provenance


def load_real_measurements(folder, expected_seeds, units, allow_generic):
    files = sorted(folder.glob("baseline_h100_seed*/tables/free_rollout_eval_history.csv"))
    if not files:
        raise FileNotFoundError(f"No free_rollout_eval_history.csv files in {folder}/baseline_h100_seed*/tables")
    seed_ids, tables, provenance = [], [], []
    for f in files:
        match = re.search(r"baseline_h100_seed(\d+)", str(f))
        if not match:
            raise ValueError(f"Cannot parse seed ID: {f}")
        seed = int(match.group(1))
        if seed in seed_ids:
            raise ValueError(f"Duplicate files for seed {seed}")
        seed_ids.append(seed)
        tab, detail = read_one_csv(f, seed, units, allow_generic)
        tables.append(tab)
        provenance.append(detail)
    if len(seed_ids) < 2:
        raise ValueError("Need >=2 independent seeds to compute sample SD")
    if expected_seeds is not None and len(seed_ids) != expected_seeds:
        raise ValueError(f"Expected {expected_seeds} seeds, found {len(seed_ids)}: {sorted(seed_ids)}")
    raw = pd.concat(tables, ignore_index=True)
    for split in SPLITS:
        count = raw.loc[raw.split.eq(split), "seed"].nunique()
        if count != len(seed_ids):
            raise ValueError(f"Split {split!r} exists in {count}/{len(seed_ids)} seeds")
    return raw, provenance


def compute_statistics(raw):
    num_seeds = raw.seed.nunique()
    coverage = (raw.groupby(["split", "update"], as_index=False)
                .agg(n_seeds=("seed", "nunique")))
    common = coverage[coverage.n_seeds.eq(num_seeds)][["split", "update"]]
    if len(common) != len(coverage):
        print(f"NOTE: excluded {len(coverage)-len(common)} split/update pairs absent from some seeds (no interpolation).")
    aligned = raw.merge(common, on=["split", "update"], how="inner")
    summary = (aligned.groupby(["split", "update"], as_index=False)
               .agg(mean=("accuracy", "mean"),
                    sd=("accuracy", lambda s: s.std(ddof=1)),
                    n=("seed", "nunique")))
    if summary.empty or summary["sd"].isna().any():
        raise ValueError("No valid common updates with defined sample SD")
    return summary, coverage


def compute_three_domain_summary(raw):
    """Macro-average recorded interpolation/extrapolation within each seed.

    Each composite point is (interpolation + extrapolation) / 2 at the SAME
    recorded update for the same seed. The symbol-only category uses its
    recorded compositional split.

    For comparability, retain only updates where all five contributing splits
    are present for every seed; require >=2 independent seeds for sample SD.
    """
    required = sorted({s for parts in GENERALISATION_GROUPS.values() for s in parts})
    pivot = raw.pivot(index=['seed', 'update'], columns='split', values='accuracy')
    absent = [s for s in required if s not in pivot.columns]
    if absent:
        raise ValueError(f'Missing recorded evaluation splits for three-domain plot: {absent}')

    valid = pivot.dropna(subset=required).copy()
    seed_ids = sorted(raw['seed'].unique())
    coverage = valid.reset_index().groupby('update')['seed'].nunique()
    common_updates = coverage.index[coverage.eq(len(seed_ids))]
    if len(common_updates) == 0:
        raise ValueError('No updates with every category measured in every seed.')
    lost = len(valid) - len(valid.reset_index().query('update in @common_updates'))
    if lost:
        print(f'NOTE: Dropped {lost} seed/update records incomplete across seeds; no interpolation.')
    valid = valid.loc[valid.index.get_level_values('update').isin(common_updates)]

    per_seed_rows = []
    for group, components in GENERALISATION_GROUPS.items():
        score = valid[list(components)].mean(axis=1)  # equal-weight macro-average
        for (seed, update), accuracy in score.items():
            per_seed_rows.append({
                'seed': int(seed), 'update': int(update),
                'split': group, 'accuracy': float(accuracy),
            })
    per_seed = pd.DataFrame(per_seed_rows)
    summary = (
        per_seed.groupby(['split', 'update'], as_index=False)
        .agg(mean=('accuracy', 'mean'),
             sd=('accuracy', lambda x: x.std(ddof=1)),
             n=('seed', 'nunique'))
        .sort_values(['split', 'update'])
    )
    if summary['sd'].isna().any() or not summary['n'].eq(len(seed_ids)).all():
        raise RuntimeError('Three-domain summary has undefined SD or incomplete seed coverage')
    return per_seed, summary


# =============================================================================

# =============================================================================
GROUP_LABELS_SHORT = {
    'counts': 'Counts',
    'symbols': 'Symbol combinations',
    'counts_plus_symbols': 'Counts + symbols',
}
SPLIT_LABELS_SHORT = {
    'train': 'Training',
    'count_interpolation': 'Count interpolation',
    'extrapolation': 'Count extrapolation',
    'compositional': 'Symbol combinations',
    'count_plus_compositional': 'Interpolation + symbols',
    'extrapolation_plus_compositional': 'Extrapolation + symbols',
}


def style_axes(ax, x_values, *, ylabel='Aligned accuracy'):
    """Very few ticks, white background, no panel clutter."""
    maximum = float(np.max(x_values))
    if maximum <= 0:
        raise ValueError('No positive training updates found.')
    ax.set_xlim(0, maximum)
    ax.set_ylim(0, 1.02)
    ax.set_yticks([0, 0.5, 1.0])
    ax.yaxis.set_major_formatter(PercentFormatter(xmax=1.0, decimals=0))
    ax.set_xticks([0, maximum/2, maximum])
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, pos: f'{v:,.0f}'))
    ax.set_xlabel('Updates', labelpad=7)
    ax.set_ylabel(ylabel, labelpad=8)
    ax.tick_params(direction='out', pad=5,
                   length=ps.ACCURACY_COMPACT_TICK_LENGTH,
                   width=ps.ACCURACY_COMPACT_AXES_WIDTH)
    ax.grid(ps.ACCURACY_COMPACT_GRID)
    for side in ('top', 'right'):
        ax.spines[side].set_visible(False)
    for side in ('left', 'bottom'):
        ax.spines[side].set_linewidth(ps.ACCURACY_COMPACT_AXES_WIDTH)
        ax.spines[side].set_color(ps.ACCURACY_COMPACT_SPINE_COLOR)


def draw_summary(ax, summary, selected, *, groups=False):
    handles=[]
    all_x=[]
    for line_order, name in enumerate(selected):
        sub=summary.loc[summary['split'].eq(name)].sort_values('update')
        if sub.empty:
            raise ValueError(f'No real measured values available for {name!r}')
        x,y,sd=(sub[k].to_numpy(dtype=float) for k in ('update','mean','sd'))
        if groups:
            color=ps.ACCURACY_GROUP_COLORS[name]
            style=ps.ACCURACY_GROUP_LINESTYLES[name]
            label=GROUP_LABELS_SHORT[name]
        else:
            color=ps.ACCURACY_SPLIT_COLORS[name]
            style=ps.ACCURACY_SPLIT_LINESTYLES[name]
            label=SPLIT_LABELS_SHORT[name]
        ax.fill_between(x, np.clip(y-sd,0,1), np.clip(y+sd,0,1),
                        color=color, alpha=ps.ACCURACY_COMPACT_SD_ALPHA,
                        lw=0, zorder=1+0.05*line_order)
        line,=ax.plot(x,y,color=color,linewidth=ps.ACCURACY_COMPACT_LINEWIDTH,
                      linestyle=style,solid_capstyle='round',
                      label=label,zorder=3+line_order)
        handles.append(line)
        all_x.append(x)
    style_axes(ax, np.concatenate(all_x))
    return handles


def export_panel(summary, out_dir, stem, selected, *, groups=False,
                 include_legend=True, title=None, wide=False):
    figsize=ps.ACCURACY_COMPACT_WIDE_FIGSIZE if wide else ps.ACCURACY_COMPACT_FIGSIZE
    fig,ax=plt.subplots(figsize=figsize)
    handles=draw_summary(ax, summary, selected, groups=groups)
    if ps.ACCURACY_COMPACT_SHOW_TITLE and title:
        ax.set_title(title, loc='left', pad=8)
    if include_legend:
        if wide:
            # Supplemental six-condition plot; legend outside to avoid curves.
            ax.legend(handles=handles, loc='center left', bbox_to_anchor=(1.02,0.5),
                      ncol=1, frameon=False, handlelength=2.0,
                      labelspacing=.30, borderaxespad=0)
            fig.subplots_adjust(left=.12,right=.59,top=.96,bottom=.24)
        else:

            ax.legend(handles=handles, loc='upper center',
                      bbox_to_anchor=(.50,-.27), ncol=1,
                      frameon=False, handlelength=2.0,
                      labelspacing=.18, borderaxespad=0)
            fig.subplots_adjust(left=.19,right=.97,top=.96,bottom=.43)
    else:
        fig.subplots_adjust(left=.19,right=.97,top=.96,bottom=.24)
    ps.save_figure(fig,out_dir/stem)
    plt.close(fig)



def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--runs_dir',type=Path,default=Path('abc_rnn_runs'))
    parser.add_argument('--out_dir',type=Path,
                        default=Path('abc_rnn_runs/paper_performance_compact'))
    parser.add_argument('--expected-seeds',type=int,default=None,
                        help='If supplied, fail rather than plot too few seeds')
    parser.add_argument('--accuracy-units',choices=('proportion','percent'),
                        default='proportion')
    parser.add_argument('--allow-generic-token-accuracy',action='store_true',
                        help='Only use if generic token_accuracy equals aligned accuracy')
    parser.add_argument('--font_path',default=None,
                        help='Optional installed Computer Modern font path')
    args=parser.parse_args()

    raw,provenance=load_real_measurements(
        args.runs_dir,args.expected_seeds,args.accuracy_units,
        args.allow_generic_token_accuracy)
    all_summary,coverage=compute_statistics(raw)
    per_seed_three,summary_three=compute_three_domain_summary(raw)

    args.out_dir.mkdir(parents=True,exist_ok=True)
    raw.to_csv(args.out_dir/'measured_seed_accuracy.csv',index=False)
    all_summary.to_csv(args.out_dir/'six_splits_mean_sd.csv',index=False)
    coverage.to_csv(args.out_dir/'evaluation_update_coverage.csv',index=False)
    per_seed_three.to_csv(args.out_dir/'main_three_per_seed.csv',index=False)
    summary_three.to_csv(args.out_dir/'main_three_mean_sd.csv',index=False)
    (args.out_dir/'input_provenance.json').write_text(
        json.dumps(provenance,indent=2),encoding='utf-8')
    (args.out_dir/'main_three_method.json').write_text(json.dumps({
        'counts': 'mean of count_interpolation and extrapolation within each seed/update',
        'symbols': 'recorded held-out symbol combinations aligned accuracy',
        'counts_plus_symbols': 'mean of count_plus_compositional and extrapolation_plus_compositional within each seed/update',
        'across_seeds': 'mean and sample SD, ddof=1',
        'all_within_seed_split_weights': 'equal, not weighted by trial number',
        'missing_updates': 'only updates with complete coverage across seeds/splits; no interpolation',
    },indent=2),encoding='utf-8')

    ps.apply_accuracy_compact_style(font_path=args.font_path)

    export_panel(summary_three,args.out_dir,'fig1_MAIN_three_generalisation_types',
                 ['counts','symbols','counts_plus_symbols'],groups=True)
    print(f'Created Figure 1 from {raw.seed.nunique()} loaded seed CSV evaluations.')
    print(f'Output directory: {args.out_dir.resolve()}')
    print('The main three curves are *equal-weight macro-averages*, not trial-pooled scores.')


if __name__=='__main__':
    main()
