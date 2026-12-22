from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Patch, Rectangle
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

import paper_plot_style as ps


ROLES = ('A', 'B', 'C')
STOP = 12
DEFAULT_SPLITS = ('count_interpolation', 'compositional', 'count_plus_compositional')
WEIGHT_KEYS = ('rnn.weight_ih_l0', 'rnn.weight_hh_l0', 'rnn.bias_ih_l0',
               'rnn.bias_hh_l0', 'fc.weight', 'fc.bias')
METRICS = [f'{role}_phase_aligned_role_accuracy' for role in ROLES]
METRIC_SUFFIX = 'phase_aligned_role_accuracy'
COLORS = dict(zip(ROLES, (ps.A_COLOR, ps.B_COLOR, ps.C_COLOR)))
CATEGORIES = ('overproduced', 'underproduced', 'missing', 'unchanged_count')
CATEGORY_LABELS = ('Too many', 'Too few', 'Missing', 'Same count')


def phase_details(trials, pred):
    wanted = trials['conditions'][:, :3]
    p_role = np.where((pred >= 0) & (pred < STOP), pred // 4, -1)
    details = {}
    for r, role in enumerate(ROLES):
        phase = p_role == r
        previous = np.concatenate(
            [np.zeros((len(pred), 1), dtype=bool), phase[:, :-1]], axis=1
        )
        starts = phase & ~previous
        first_run = phase & (np.cumsum(starts, axis=1) == 1)
        first_length = first_run.sum(axis=1)
        generated_count = phase.sum(axis=1)
        details[role] = {
            'score': np.minimum(first_length, wanted[:, r]) /
                     np.maximum(wanted[:, r], generated_count),
            'count': generated_count,
            'first_length': first_length,
            'n_segments': starts.sum(axis=1),
            'count_error': generated_count - wanted[:, r],
        }
    return details


def score_phase_aligned(trials, pred):
    details = phase_details(trials, pred)
    return {f'{r}_phase_aligned_role_accuracy': float(details[r]['score'].mean())
            for r in ROLES}


def load_checkpoint(path, device):
    try:
        checkpoint = torch.load(path, map_location='cpu', weights_only=False)
    except TypeError:
        checkpoint = torch.load(path, map_location='cpu')
    state = checkpoint.get('model_state_dict', checkpoint.get('state_dict'))
    if state is None:
        raise KeyError(f'No model state in {path}')
    weights = {key: state[key].detach().to(device=device, dtype=torch.float32)
               for key in WEIGHT_KEYS}
    config = checkpoint.get('config', {})
    for key in ('max_n', 'max_m', 'max_k'):
        if key not in config and key not in checkpoint:
            raise KeyError(f'Missing {key} in {path}')
    maxima = tuple(int(config.get(key, checkpoint.get(key)))
                   for key in ('max_n', 'max_m', 'max_k'))
    splits = {name: sorted(set(tuple(map(int, c)) for c in pool))
              for name, pool in checkpoint['split_conditions'].items()}
    if weights['rnn.weight_ih_l0'].shape[1] != 15 or weights['fc.weight'].shape[0] != 13:
        raise ValueError(f'Expected the 15-input, 13-output ABC network: {path}')
    extra = int(config.get('free_rollout_extra_steps', 5))
    if extra < 1:
        raise ValueError('The rollout budget must include the STOP timestep.')
    return weights, maxima, splits, extra, config


def find_checkpoints(runs_dir, seeds):
    root = Path(runs_dir).expanduser()
    if not root.is_dir():
        matches = [p for p in root.parent.iterdir()
                   if p.is_dir() and p.name.lower() == root.name.lower()] if root.parent.is_dir() else []
        if len(matches) != 1:
            raise FileNotFoundError(f'Cannot locate {root}. Set --runs_dir to the ABC runs folder.')
        root = matches[0]
    result = {}
    for path in sorted(root.glob('baseline_h100_seed*')):
        match = re.fullmatch(r'baseline_h100_seed(\d+)', path.name)
        if match is None or not path.is_dir():
            continue
        seed = int(match.group(1))
        if seed not in seeds:
            continue
        candidates = [path / 'checkpoints' / 'abc_rnn_final.pt', path / 'abc_rnn_final.pt']
        found = next((p for p in candidates if p.is_file()), None)
        if found is None:
            raise FileNotFoundError(f'No final checkpoint in {path}')
        if seed in result:
            raise ValueError(f'Duplicate runs for seed {seed}')
        result[seed] = found
    missing = set(seeds) - result.keys()
    if missing:
        raise FileNotFoundError(f'Missing final checkpoints for seeds {sorted(missing)} in {root}')
    return result


def sample_pool(pool, max_items, rng):
    if not pool:
        raise ValueError('Empty condition pool')
    if max_items == -1 or len(pool) <= max_items:
        return list(pool)
    ids = np.sort(rng.choice(len(pool), size=max_items, replace=False))
    return [pool[i] for i in ids]


def prepare_trials(conditions, maxima, extra, device):
    conditions = np.asarray(conditions, dtype=np.int64)
    counts = conditions[:, :3]
    fillers = conditions[:, 3:]
    if np.any(counts < 1) or np.any(fillers < 0) or np.any(fillers > 3):
        raise ValueError('Invalid ABC condition in checkpoint')
    n = len(conditions)
    x = np.zeros((n, 15), dtype=np.float32)
    x[:, :3] = counts / np.asarray(maxima, dtype=np.float32)
    for role in range(3):
        x[np.arange(n), 3 + 4 * role + fillers[:, role]] = 1.0
    caps = counts.sum(axis=1) + extra
    targets = np.full((n, int(caps.max())), -1, dtype=np.int64)
    for i, (a, b, c, fa, fb, fc) in enumerate(conditions):
        seq = [fa] * a + [4 + fb] * b + [8 + fc] * c + [STOP]
        targets[i, :len(seq)] = seq
    return {'conditions': conditions, 'targets': targets, 'caps': caps,
            'x': torch.from_numpy(x).to(device)}


@torch.inference_mode()
def rollout(weights, trials, batch_size, units=(), readout_only=False, keep_hidden=False):
    w_ih, w_hh, b_ih, b_hh, w_out, b_out = [weights[k] for k in WEIGHT_KEYS]
    unit_idx = torch.as_tensor(np.asarray(units, dtype=np.int64), device=w_hh.device)
    if readout_only:
        w_out = w_out.clone()
        w_out[:, unit_idx] = 0
    n, horizon = trials['targets'].shape
    predictions = np.full((n, horizon), -1, dtype=np.int64)
    hidden = []
    for start in range(0, n, batch_size):
        end = min(start + batch_size, n)
        x = trials['x'][start:end]
        caps = torch.as_tensor(trials['caps'][start:end], device=x.device)
        h = torch.zeros((len(x), w_hh.shape[0]), device=x.device, dtype=x.dtype)
        done = torch.zeros(len(x), device=x.device, dtype=torch.bool)
        input_drive = F.linear(x, w_ih, b_ih)
        tokens = torch.full((len(x), horizon), -1, device=x.device, dtype=torch.long)
        h_log = []
        for t in range(horizon):
            active = (~done) & (t < caps)
            h = torch.relu(input_drive + F.linear(h, w_hh, b_hh))
            if len(units) and not readout_only:
                h[:, unit_idx] = 0
            logits = F.linear(h, w_out, b_out)
            pred = logits.argmax(dim=1)
            tokens[:, t] = torch.where(active, pred, -1)
            done = done | (active & (pred == STOP)) | (t + 1 >= caps)
            if keep_hidden:
                h_log.append(h.cpu().numpy())
        if not torch.isfinite(h).all().item():
            raise FloatingPointError('Non-finite hidden activity during rollout')
        predictions[start:end] = tokens.cpu().numpy()
        if keep_hidden:
            hidden.append(np.stack(h_log, axis=1))
    return predictions, np.concatenate(hidden, axis=0) if keep_hidden else None


@torch.inference_mode()
def verify_rollout(weights, trials, prediction):
    w = weights
    device = w['rnn.weight_hh_l0'].device
    model = torch.nn.RNN(15, w['rnn.weight_hh_l0'].shape[0],
                         batch_first=True, nonlinearity='relu').to(device)
    model.load_state_dict({k.removeprefix('rnn.'): w[k] for k in WEIGHT_KEYS[:4]})
    model.eval()
    for i in range(min(8, len(prediction))):
        x = trials['x'][i].view(1, 1, -1)
        h = None
        tokens = []
        for _ in range(int(trials['caps'][i])):
            out, h = model(x, h)
            p = int(F.linear(out[:, 0], w['fc.weight'], w['fc.bias']).argmax().item())
            tokens.append(p)
            if p == STOP:
                break
        if tokens != prediction[i][prediction[i] >= 0].tolist():
            raise RuntimeError('Batched and original one-trial rollouts disagree. Try --device cpu --batch_size 1.')


def compute_preferences(trials, pred, hidden):
    exact = np.all(pred == trials['targets'], axis=1)
    if not exact.any():
        raise RuntimeError('No exact-correct trials for phase preference estimation')
    labels = trials['targets'][exact]
    h = hidden[exact]
    abc = (labels >= 0) & (labels < STOP)
    h_abc = h[abc]
    mean = h_abc.mean(axis=0)
    sd = h_abc.std(axis=0)
    means = np.stack([((h[(labels >= 4*r) & (labels < 4*(r+1))] - mean)
                       / (sd + 1e-8)).mean(axis=0) for r in range(3)], axis=1)
    contrast = np.column_stack([means[:, r] - means[:, [k for k in range(3) if k != r]].max(axis=1)
                                for r in range(3)])
    return np.argmax(contrast, axis=1), contrast, means, int(exact.sum()), mean


def interventions(preference, contrast, args, rng):
    units = np.arange(len(preference))
    yield {'experiment': 'baseline', 'variant': 'baseline', 'draw': 0, 'units': []}
    for n_units in args.n_units:
        for r, role in enumerate(ROLES):
            group = units[preference == r]
            if len(group) < n_units:
                raise ValueError(f'{role} has only {len(group)} units. Reduce --n_units.')
            ranked = group[np.argsort(-contrast[group, r], kind='stable')]
            target = ranked[:n_units]
            experiment = f'{role}_units_{n_units}'
            yield dict(experiment=experiment, variant='targeted', draw=0,
                       units=target.tolist())
            yield dict(experiment=experiment, variant='readout_only', draw=0,
                       units=target.tolist(), readout_only=True)
            available = np.setdiff1d(units, target)
            if len(available) < n_units:
                raise ValueError('Insufficient non-target neurons for controls')
            for i in range(args.random_repeats):
                control = rng.choice(available, size=n_units, replace=False)
                yield dict(experiment=experiment, variant='random', draw=i,
                           units=control.tolist())


def plot_metric(seed_df, out, n_units, metric_suffix, filename, ylabel):
    ps.apply_ordinal_style(font_size=19)
    plt.rcParams.update({
        'axes.linewidth': 1.1,
        'xtick.major.width': 1.1,
        'ytick.major.width': 1.1,
        'xtick.major.size': 4.0,
        'ytick.major.size': 4.0,
        'legend.fontsize': 17,
        'savefig.dpi': ps.SAVE_DPI,
    })
    colors = {
        'targeted': ps.HIGHLIGHTS[0],
        'random': ps.LIGHT_GRAY,
        'readout_only': '#789A7C',
    }
    variants = ('targeted', 'random', 'readout_only')
    labels = {
        'targeted': 'Targeted',
        'random': 'Size-matched random',
        'readout_only': 'Readout only',
    }
    phase_colors = dict(zip(ROLES, (ps.A_COLOR, ps.B_COLOR, ps.C_COLOR)))

    for k in n_units:
        names = [f'{role} units' for role in ROLES]
        experiments = [f'{role}_units_{k}' for role in ROLES]
        fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.9), sharey=True)
        xx = np.arange(len(experiments))
        width = 0.24
        lower, upper = 0.0, 0.0

        for ax, role in zip(axes, ROLES):
            metric = f'change_{role}_{metric_suffix}'
            for j, variant in enumerate(variants):
                offset = (j - 1) * width
                for i, experiment in enumerate(experiments):
                    rows = seed_df.loc[
                        (seed_df.experiment == experiment) &
                        (seed_df.variant == variant)
                    ].sort_values('seed')
                    vals = -100 * rows[metric].to_numpy(dtype=float)
                    if not len(vals) or not np.isfinite(vals).all():
                        raise RuntimeError(f'Missing or invalid plot data for {experiment}, {variant}')
                    if rows['seed'].duplicated().any():
                        raise ValueError(f'Duplicate seed rows for {experiment}, {variant}')

                    mean = float(vals.mean())
                    sd = float(vals.std(ddof=1)) if len(vals) > 1 else 0.0
                    lower = min(lower, float(vals.min()), mean - sd)
                    upper = max(upper, float(vals.max()), mean + sd)
                    pos = xx[i] + offset
                    ax.bar(pos, mean, width=width * 0.88, color=colors[variant],
                           alpha=0.82, linewidth=0, zorder=2)
                    if len(vals) > 1:
                        ax.errorbar(pos, mean, yerr=sd, color=ps.GRAY,
                                    capsize=3, capthick=1.0, lw=1.1, zorder=4)
                    jitter = np.linspace(-width * 0.22, width * 0.22, len(vals)) if len(vals) > 1 else np.zeros(1)
                    ax.scatter(pos + jitter, vals, s=22, color=ps.INK,
                               alpha=0.58, edgecolors='none', zorder=5)

            ax.axhline(0, color=ps.ORDINAL_ZERO_COLOR, lw=0.9, zorder=1)
            ax.set_xticks(xx, names)
            ax.set_xlim(-0.49, len(experiments) - 0.51)
            ax.set_title(f'{role} phase', color=phase_colors[role], pad=10)
            ax.tick_params(direction='out')
            ax.spines['top'].set_visible(False)
            ax.spines['right'].set_visible(False)

        span = max(upper - lower, 1.0)
        axes[0].set_ylim(lower - 0.045 * span, upper + 0.06 * span)
        axes[0].yaxis.set_major_locator(MaxNLocator(nbins=5, steps=[1, 2, 2.5, 5, 10]))
        axes[0].set_ylabel(ylabel, fontsize=16, labelpad=10)
        for ax in axes[1:]:
            ax.tick_params(axis='y', labelleft=False)

        handles = [Patch(facecolor=colors[v], alpha=0.82, edgecolor='none',
                         label=labels[v]) for v in variants]
        fig.legend(
            handles=handles,
            loc='lower center',
            ncol=3,
            frameon=False,
            bbox_to_anchor=(0.5, 0.01),
            columnspacing=2.1,
            handlelength=1.5
        )

        fig.subplots_adjust(
            left=0.11,
            right=0.985,
            top=0.88,
            bottom=0.23,
            wspace=0.16
        )
        ps.save_figure(fig, out / f'{filename}_{k}')
        plt.close(fig)


def exact_signflip_pvalue(differences):
    diffs = np.asarray(differences, dtype=np.float64)
    if not len(diffs) or not np.isfinite(diffs).all():
        raise ValueError('Non-finite or empty paired differences')
    if len(diffs) > 20:
        raise ValueError('Exact sign-flip testing supports up to 20 seeds.')
    observed = diffs.mean()
    signs = 1 - 2 * (
        (np.arange(2 ** len(diffs), dtype=np.uint64)[:, None]
         >> np.arange(len(diffs), dtype=np.uint64)[None, :]) & 1
    ).astype(np.int8)
    null_means = (signs * diffs).mean(axis=1)
    return float(np.mean(null_means >= observed - 1e-12))


def preferred_phase_statistics(seed_df, out, n_units, metric_suffix, filename):
    rows = []
    for k in n_units:
        for r in ROLES:
            experiment = f'{r}_units_{k}'
            metric = f'{r}_{metric_suffix}'
            sub = seed_df[seed_df.experiment == experiment]
            table = sub.pivot(index='seed', columns='variant', values=f'change_{metric}')
            for control in ('random', 'readout_only'):
                if table[['targeted', control]].isna().any().any():
                    raise RuntimeError(f'Missing paired seed for {experiment}, {control}')
                diffs = 100 * (table[control] - table['targeted'])
                rows.append(dict(experiment=experiment, preferred_phase=r,
                                 control=control, n_seeds=len(diffs),
                                 targeted_loss_pp=float(-100*table['targeted'].mean()),
                                 control_loss_pp=float(-100*table[control].mean()),
                                 additional_targeted_loss_pp=float(diffs.mean()),
                                 paired_difference_sd_pp=float(diffs.std(ddof=1)),
                                 p_one_sided=exact_signflip_pvalue(diffs)))
    stats = pd.DataFrame(rows)
    pvals = stats['p_one_sided'].to_numpy()
    order = np.argsort(pvals)
    adjusted = np.empty_like(pvals)
    adjusted[order] = np.minimum(1, np.maximum.accumulate(
        (len(pvals)-np.arange(len(pvals))) * pvals[order]))
    stats['p_holm'] = adjusted
    stats.to_csv(out / filename, index=False)


def summarise(raw, out, n_units):
    df = pd.DataFrame(raw)
    df.to_csv(out / 'all_ablation_metrics.csv', index=False)
    keys = ['seed', 'split', 'experiment', 'variant']
    seed_split = df.groupby(keys, as_index=False)[METRICS].mean()
    base = seed_split.loc[seed_split.variant == 'baseline', ['seed', 'split'] + METRICS]
    base = base.rename(columns={m: f'baseline_{m}' for m in METRICS})
    seed_split = seed_split.merge(base, on=['seed', 'split'], validate='many_to_one')
    for m in METRICS:
        seed_split[f'change_{m}'] = seed_split[m] - seed_split[f'baseline_{m}']
    seed_split.to_csv(out / 'seed_split_metrics.csv', index=False)
    cols = METRICS + [f'change_{m}' for m in METRICS]
    seed_df = seed_split.groupby(['seed', 'experiment', 'variant'], as_index=False)[cols].mean()
    seed_df.to_csv(out / 'seed_metrics.csv', index=False)
    summary = seed_df.groupby(['experiment', 'variant'])[cols].agg(['mean', 'std', 'count'])
    summary.columns = ['_'.join(c) for c in summary.columns]
    summary.to_csv(out / 'summary_across_seeds.csv')
    compare = seed_df[seed_df.variant == 'targeted'].merge(seed_df[seed_df.variant == 'random'],
                    on=['seed', 'experiment'], suffixes=('_targeted', '_random'), validate='one_to_one')
    paired = compare[['seed', 'experiment']].copy()
    for m in METRICS:
        paired[f'targeted_minus_random_{m}'] = compare[f'{m}_targeted'] - compare[f'{m}_random']
    paired.to_csv(out / 'paired_targeted_vs_random.csv', index=False)
    preferred_phase_statistics(seed_df, out, n_units, METRIC_SUFFIX,
                               'preferred_phase_aligned_statistics.csv')
    plot_metric(seed_df, out, n_units, METRIC_SUFFIX,
                'neuron_ablation_phase_aligned', 'Accuracy drop (%)')


def sequence_tokens(seq):
    return [('STOP' if t == STOP else f'{ROLES[t // 4]}{t % 4 + 1}')
            for t in map(int, seq) if t >= 0]


def classify(wanted, actual):
    if actual == 0:
        return 'missing'
    if actual > wanted:
        return 'overproduced'
    if actual < wanted:
        return 'underproduced'
    return 'unchanged_count'


def sequence_records(seed, split, trials, intact, prediction, ablated, n_units):
    target = trials['targets']
    baseline_details = phase_details(trials, intact)
    details = phase_details(trials, prediction)
    exact = np.all(intact == target, axis=1)
    for i, cond in enumerate(trials['conditions']):
        n, m, k, fa, fb, fc = map(int, cond)
        row = dict(seed=seed, split=split, condition_index=i, ablated=ablated,
                   n_units=n_units, n=n, m=m, k=k, A_symbol=fa+1, B_symbol=fb+1,
                   C_symbol=fc+1, baseline_exact=bool(exact[i]),
                   target=' '.join(sequence_tokens(target[i])),
                   intact=' '.join(sequence_tokens(intact[i])),
                   generated=' '.join(sequence_tokens(prediction[i])),
                   stop_generated=bool(np.any(prediction[i] == STOP)),
                   rollout_cap=int(trials['caps'][i]))
        for role in ROLES:
            d = details[role]
            count = int(d['count'][i])
            row[f'{role}_count'] = count
            row[f'{role}_count_change'] = count - int(baseline_details[role]['count'][i])
            row[f'{role}_count_error'] = int(d['count_error'][i])
            row[f'{role}_first_segment_length'] = int(d['first_length'][i])
            row[f'{role}_n_segments'] = int(d['n_segments'][i])
            row[f'{role}_phase_aligned_role_accuracy'] = float(d['score'][i])
            row[f'{role}_intact_phase_aligned_role_accuracy'] = float(
                baseline_details[role]['score'][i])
        yield row


def count_summary(clean_rows, group_cols):
    result = []
    for key, group in clean_rows.groupby(group_cols, sort=True):
        if not isinstance(key, tuple):
            key = (key,)
        for role in ROLES:
            delta = group[f'{role}_count_error'].to_numpy()
            result.append(dict(zip(group_cols, key)) | {
                'phase': role,
                'n_trials': len(delta),
                'mean_count_error': float(delta.mean()),
                'pct_overproduced': float(100*np.mean(delta > 0)),
                'pct_underproduced': float(100*np.mean(delta < 0)),
                'pct_unchanged': float(100*np.mean(delta == 0)),
                'pct_missing': float(100*np.mean(group[f'{role}_count'] == 0)),
                'pct_fragmented': float(100*np.mean(group[f'{role}_n_segments'] > 1)),
                'pct_no_stop': float(100*np.mean(~group['stop_generated'])),
            })
    return pd.DataFrame(result)


def select_examples(table, n_units, repetitions, example_seed):
    rng = np.random.default_rng(example_seed)
    chosen = []
    availability = []
    panels = {i: {} for i in range(1, repetitions+1)}
    subset = table[table.baseline_exact & (table.n_units == n_units)]
    for ablated in ROLES:
        for j, phase in enumerate(ROLES):
            group = subset[subset.ablated == ablated]
            target_counts = group[('n', 'm', 'k')[j]].to_numpy()
            actual_counts = group[f'{phase}_count'].to_numpy()
            categories = np.array([classify(a, b) for a, b in zip(target_counts, actual_counts)])
            for category in CATEGORIES:
                candidates = group.loc[categories == category]
                n = min(repetitions, len(candidates))
                availability.append(dict(n_units=n_units, ablated=ablated, phase=phase,
                                         category=category, n_available=len(candidates),
                                         n_selected=n))
                if not n:
                    continue
                ids = rng.choice(len(candidates), size=n, replace=False)
                for example_number, index in enumerate(ids, start=1):
                    row = candidates.iloc[index].to_dict()
                    target = row['target'].split()
                    pred = row['generated'].split()
                    if row['intact'] != row['target']:
                        raise RuntimeError('Example has an incorrect intact sequence.')
                    wanted = sum(t != 'STOP' and t[0] == phase for t in target)
                    actual = sum(t != 'STOP' and t[0] == phase for t in pred)
                    if classify(wanted, actual) != category:
                        raise RuntimeError('Example category does not match output.')
                    panels[example_number][(ablated, phase, category)] = dict(
                        target=target, pred=pred, wanted=wanted, actual=actual)
                    chosen.append(row | dict(phase=phase, category=category,
                                             example_number=example_number,
                                             selected_target_count=wanted,
                                             selected_output_count=actual))
    return panels, pd.DataFrame(chosen), pd.DataFrame(availability)


def make_supplement(sequence_rows, out, n_units, repetitions, example_seed):
    table = pd.DataFrame(sequence_rows)
    table.to_csv(out / 'all_sequences.csv', index=False)
    clean_rows = table[table.baseline_exact]
    if clean_rows.empty:
        raise RuntimeError('No exactly correct intact sequences for supplementary examples.')
    count_summary(clean_rows, ['n_units', 'ablated']).to_csv(
        out / 'count_changes_summary.csv', index=False)
    count_summary(clean_rows, ['seed', 'split', 'n_units', 'ablated']).to_csv(
        out / 'count_changes_by_seed_split.csv', index=False)
    all_selected, all_availability = [], []
    for k in n_units:
        panels, chosen, availability = select_examples(table, k, repetitions, example_seed)
        all_selected.append(chosen)
        all_availability.append(availability)
        for example_number, examples in panels.items():
            if not examples:
                continue
            suffix = '' if example_number == 1 else f'_set{example_number}'
            plot_compact(examples, out / f'ablation_examples_compact_{k}{suffix}')
    pd.concat(all_selected, ignore_index=True).to_csv(out / 'selected_examples.csv', index=False)
    pd.concat(all_availability, ignore_index=True).to_csv(out / 'example_availability.csv', index=False)


def draw_sequence(ax, seq, y, target=False):
    for i, t in enumerate(seq):
        c = ps.INK if t == 'STOP' else COLORS[t[0]]
        ax.add_patch(Rectangle((i+0.03, y-0.155), 0.94, 0.31,
                               facecolor=c, edgecolor='none',
                               alpha=0.48 if target else 1.0))
    if seq[-1] != 'STOP':
        ax.plot(len(seq)+0.04, y, marker='|', color=ps.INK,
                markersize=5, markeredgewidth=0.8, clip_on=False)


def plot_compact(examples, output):
    ps.apply_style()
    plt.rcParams.update({'font.size': 8, 'axes.titlesize': 10,
                         'axes.labelsize': 8, 'xtick.labelsize': 7,
                         'axes.formatter.use_mathtext': True,
                         'pdf.fonttype': 42, 'svg.fonttype': 'none'})
    horizon = max(max(len(e['target']), len(e['pred'])) for e in examples.values())
    margin = max(6.5, horizon*0.22)
    fig, axes = plt.subplots(3, 3, figsize=(7.8, 6.6), sharex=True)
    fig.subplots_adjust(left=0.19, right=0.98, bottom=0.12, top=0.88,
                        wspace=0.11, hspace=0.22)

    for i, ablated in enumerate(ROLES):
        for j, phase in enumerate(ROLES):
            ax = axes[i, j]
            if i == 0:
                ax.set_title(f'{phase} phase', color=COLORS[phase], pad=9,
                             fontweight='bold')
            ax.set_xlim(0, horizon+margin)
            ax.set_ylim(-0.75, 4.65)
            ax.set_yticks([])
            ax.spines[['left', 'top', 'right', 'bottom']].set_visible(False)
            for k, (category, label) in enumerate(zip(CATEGORIES, CATEGORY_LABELS)):
                y = 4-k*1.35
                if j == 0:
                    ax.text(-0.05, y-0.06, label, ha='right', va='center',
                            transform=ax.get_yaxis_transform(), fontsize=7, clip_on=False)
                e = examples.get((ablated, phase, category))
                if e is None:
                    ax.text(horizon/2, y-0.06, 'n/a', color=ps.GRAY,
                            fontsize=8, va='center', ha='center')
                else:
                    draw_sequence(ax, e['target'], y+0.19, target=True)
                    draw_sequence(ax, e['pred'], y-0.29)
                    ax.text(horizon+margin*0.52, y-0.05,
                            rf'${e["wanted"]}\to{e["actual"]}$',
                            ha='center', va='center', fontsize=7.1)
                if k < len(CATEGORIES)-1:
                    ax.axhline(y-0.72, color=ps.GRID, lw=0.65, zorder=-1)
            if j == 0:
                ax.text(-0.67, 0.5, f'{ablated} neurons ablated', rotation=90,
                        transform=ax.transAxes, ha='center', va='center',
                        fontsize=9, color=ps.INK, fontweight='bold', clip_on=False)
            step = 5 if horizon <= 40 else 10
            ticks = np.arange(0, horizon+1, step)
            ax.set_xticks(ticks)
            ax.tick_params(axis='x', bottom=i==2, labelbottom=i==2, length=2,
                           width=0.5, pad=2)
            if i == 2:
                ax.set_xlabel('Timestep', labelpad=5)
    legend = [Patch(facecolor=COLORS[r], edgecolor='none', label=r) for r in ROLES]
    legend += [Patch(facecolor=ps.INK, edgecolor='none', label='STOP'),
               Line2D([0], [0], color=ps.INK, marker='|', linestyle='none',
                      label='Rollout cap')]
    fig.legend(handles=legend, loc='upper center', bbox_to_anchor=(0.56, 0.987),
               ncol=5, frameon=False, fontsize=8, handlelength=1, columnspacing=1.5)
    fig.text(0.56, 0.938, r'Target (top) / ablated output (bottom)    |    Phase count: target $\to$ output',
             ha='center', fontsize=8)
    ps.save_figure(fig, output)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--runs_dir', default='abc_Rnn_Runs')
    p.add_argument('--seeds', type=int, nargs='+', default=list(range(10)))
    p.add_argument('--splits', nargs='+', default=list(DEFAULT_SPLITS))
    p.add_argument('--pref_conditions', type=int, default=2000)
    p.add_argument('--eval_conditions', type=int, default=256)
    p.add_argument('--n_units', type=int, nargs='+', default=[5])
    p.add_argument('--random_repeats', type=int, default=10)
    p.add_argument('--batch_size', type=int, default=256)
    p.add_argument('--cpu_threads', type=int, default=2)
    p.add_argument('--sample_seed', type=int, default=1234)
    p.add_argument('--device', default='cpu')
    p.add_argument('--out_dir', default='figures/phase_neuron_ablations_final')
    p.add_argument('--rollout_extra_steps', type=int, default=None)
    p.add_argument('--save_predictions', action='store_true')
    p.add_argument('--examples_per_group', type=int, default=1)
    p.add_argument('--example_seed', type=int, default=2026)
    args = p.parse_args()
    if args.examples_per_group < 1:
        p.error('Choose at least one example per category.')
    if args.rollout_extra_steps is not None and args.rollout_extra_steps < 1:
        p.error('Rollout extra steps must be positive.')
    if (args.pref_conditions != -1 and args.pref_conditions < 1) or (args.eval_conditions != -1 and args.eval_conditions < 1):
        p.error('Condition limits must be positive or -1.')
    if min(args.n_units) < 1 or args.random_repeats < 1 or args.batch_size < 1 or args.cpu_threads < 1:
        p.error('Invalid ablation size or repetition count.')
    if len(set(args.seeds)) != len(args.seeds) or len(set(args.splits)) != len(args.splits) or len(set(args.n_units)) != len(args.n_units):
        p.error('Duplicate seeds, splits or unit counts.')
    if len(args.seeds) > 20:
        p.error('Choose at most 20 seeds for exact paired statistics.')
    if 'train' in args.splits:
        p.error('Evaluation splits must be separate from the training preference pool.')
    checkpoints = find_checkpoints(args.runs_dir, args.seeds)
    device = torch.device(args.device)
    torch.set_num_threads(args.cpu_threads)
    torch.set_float32_matmul_precision('highest')
    if device.type == 'cuda':
        torch.backends.cuda.matmul.allow_tf32 = False
    out = Path(args.out_dir)
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f'Choose an empty output directory: {out}')
    out.mkdir(parents=True, exist_ok=True)
    (out / 'settings.json').write_text(json.dumps(vars(args), indent=2))
    all_rows = []
    sequence_rows = []
    for seed, checkpoint in sorted(checkpoints.items()):
        print(f'\nSeed {seed}: {checkpoint}', flush=True)
        weights, maxima, splits, extra, config = load_checkpoint(checkpoint, device)
        if 'seed' in config and int(config['seed']) != seed:
            raise ValueError(f'Checkpoint seed mismatch for {checkpoint}')
        seed_out = out / f'seed{seed}'
        seed_out.mkdir()
        pref_pool = sample_pool(splits['train'], args.pref_conditions, np.random.default_rng(args.sample_seed))
        pref_trials = prepare_trials(pref_pool, maxima, extra, device)
        pred, hidden = rollout(weights, pref_trials, args.batch_size, keep_hidden=True)
        verify_rollout(weights, pref_trials, pred)
        preference, contrast, means, n_exact, activity = compute_preferences(pref_trials, pred, hidden)
        del hidden
        unit_df = pd.DataFrame({'unit': np.arange(len(preference)),
                                'preferred_phase': [ROLES[i] for i in preference],
                                'mean_activity': activity})
        for i, role in enumerate(ROLES):
            unit_df[f'mean_z_{role}'] = means[:, i]
            unit_df[f'contrast_{role}'] = contrast[:, i]
        unit_df.to_csv(seed_out / 'phase_preferences.csv', index=False)
        print(f'  Preference trials: {n_exact}/{len(pref_pool)} exact; groups: {np.bincount(preference, minlength=3)}', flush=True)
        eval_extra = extra if args.rollout_extra_steps is None else args.rollout_extra_steps
        trials = {}
        selected = {'train_preference': pref_pool}
        for i, split in enumerate(args.splits):
            pool = sample_pool(splits[split], args.eval_conditions, np.random.default_rng(args.sample_seed + i + 1))
            if set(pool) & set(pref_pool):
                raise ValueError('Preference and evaluation conditions overlap')
            trials[split] = prepare_trials(pool, maxima, eval_extra, device)
            selected[split] = pool
        (seed_out / 'conditions.json').write_text(json.dumps(selected))
        (seed_out / 'checkpoint.json').write_text(json.dumps({'path': str(checkpoint.resolve()),
            'sha256': hashlib.sha256(checkpoint.read_bytes()).hexdigest(), 'maxima': maxima,
            'rollout_extra_steps': extra, 'eval_rollout_extra_steps': eval_extra, 'num_preference_conditions': len(pref_pool),
            'num_exact_preference_conditions': n_exact}, indent=2))
        readout_norm = np.linalg.norm(weights['fc.weight'].cpu().numpy(), axis=0)
        seed_rows = []
        intact_predictions = {}
        rng = np.random.default_rng(np.random.SeedSequence([args.sample_seed, seed, 991]))
        with (seed_out / 'interventions.jsonl').open('w') as masks:
            for spec in interventions(preference, contrast, args, rng):
                experiment, variant, draw = spec['experiment'], spec['variant'], spec['draw']
                units = spec['units']
                spec.update(n_units=len(units),
                            mean_ablated_unit_activity=float(activity[units].mean()) if units else None,
                            mean_ablated_readout_norm=float(readout_norm[units].mean()) if units else None)
                masks.write(json.dumps(spec) + '\n')
                if draw == 0:
                    print(f'  {experiment}: {variant}', flush=True)
                for split, trial in trials.items():
                    prediction, _ = rollout(weights, trial, args.batch_size, units=units,
                                            readout_only=spec.get('readout_only', False))
                    row = dict(seed=seed, split=split, experiment=experiment, variant=variant, draw=draw,
                               n_conditions=len(prediction), n_units=len(units))
                    row.update(score_phase_aligned(trial, prediction))
                    seed_rows.append(row)
                    if variant == 'baseline':
                        intact_predictions[split] = prediction
                    elif variant == 'targeted':
                        if split not in intact_predictions:
                            raise RuntimeError('Missing intact rollout.')
                        ablated = experiment[0]
                        sequence_rows.extend(sequence_records(
                            seed, split, trial, intact_predictions[split],
                            prediction, ablated, len(units)))
                    if args.save_predictions:
                        np.savez_compressed(seed_out / f'{experiment}_{variant}_{draw}_{split}.npz',
                                            predictions=prediction, targets=trial['targets'],
                                            conditions=trial['conditions'])
        pd.DataFrame(seed_rows).to_csv(seed_out / 'metrics.csv', index=False)
        all_rows.extend(seed_rows)
    summarise(all_rows, out, args.n_units)
    make_supplement(sequence_rows, out, args.n_units,
                    args.examples_per_group, args.example_seed)
    print(f'\nFinished: {out.resolve()}', flush=True)


if __name__ == '__main__':
    main()
