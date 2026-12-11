#!/usr/bin/env python3
"""Phase-selective activity and recurrent connectivity (Figure 3a,b).

Assigns units to phases according to mean z-scored activity over the selected
preference pool of exact-correct free rollouts. Selects example units using the
contrast between preferred-phase activity and the largest non-preferred-phase
mean. Displays these units in one exact-correct trial, excluding STOP and using
normalisation statistics from the preference pool. Calculates signed mean
recurrent weights between groups from W_hh. The stored matrix has receiver
rows and sender columns; the displayed matrix is transposed."""
from __future__ import annotations

import argparse
import csv
import json
import random
import re
from pathlib import Path
from typing import Optional, Sequence, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
import numpy as np
import torch
import torch.nn as nn

# ============================================================
# Task constants
# ============================================================
A1, A2, A3, A4 = 0, 1, 2, 3
B1, B2, B3, B4 = 4, 5, 6, 7
C1, C2, C3, C4 = 8, 9, 10, 11
STOP = 12

A_TOKENS = [A1, A2, A3, A4]
B_TOKENS = [B1, B2, B3, B4]
C_TOKENS = [C1, C2, C3, C4]
ROLES = ["A", "B", "C"]
PHASES_WITH_STOP = ["A", "B", "C", "STOP"]

NUM_A_FILLERS = 4
NUM_B_FILLERS = 4
NUM_C_FILLERS = 4
INPUT_SIZE = 3 + NUM_A_FILLERS + NUM_B_FILLERS + NUM_C_FILLERS
VOCAB_SIZE = 13
Condition = Tuple[int, int, int, int, int, int]

# ============================================================


# ============================================================
INK = '#5F6B78'          # softer grey instead of pure black
INK_DARK = '#2A3340'     # slightly darker for emphasis if needed
GRID = '#E6EAEE'
LIGHT_EDGE = '#C8D1DB'
A_COLOR = '#C78FBE'
B_COLOR = '#F0B14A'
C_COLOR = '#73C0D4'
A_BG = '#F4EAF2'
B_BG = '#FCF3DF'
C_BG = '#EAF5F8'
STOP_BG = '#F2F4F6'
PHASE_COLOR_MAP = {'A': A_COLOR, 'B': B_COLOR, 'C': C_COLOR}
PHASE_BG_MAP = {'A': A_BG, 'B': B_BG, 'C': C_BG}

FONT_SERIF_STACK = [
    'cmr10', 'CMU Serif', 'Computer Modern Roman', 'Latin Modern Roman',
    'STIX Two Text', 'STIXGeneral', 'DejaVu Serif'
]

BASE_FONT = 18.0
TITLE_FONT = 22.0
LABEL_FONT = 20.0
TICK_FONT = 18.0
LEGEND_FONT = 17.0
LINEWIDTH = 3.0
MARKER_SIZE = 6.0
SAVE_DPI = 450


def apply_paper_style(base_font: float = BASE_FONT):
    plt.rcParams.update({
        'font.family': 'serif',
        'font.serif': FONT_SERIF_STACK,
        'mathtext.fontset': 'cm',
        'axes.formatter.use_mathtext': True,
        'axes.unicode_minus': False,
        'font.size': base_font,
        'axes.titlesize': max(TITLE_FONT, base_font + 2),
        'axes.labelsize': max(LABEL_FONT, base_font + 1),
        'xtick.labelsize': max(TICK_FONT, base_font - 2),
        'ytick.labelsize': max(TICK_FONT, base_font - 2),
        'legend.fontsize': max(LEGEND_FONT, base_font - 3),
        'axes.linewidth': 1.0,
        'axes.edgecolor': INK,
        'axes.labelcolor': INK,
        'xtick.color': INK,
        'ytick.color': INK,
        'text.color': INK,
        'axes.grid': False,
        'xtick.major.size': 4.2,
        'ytick.major.size': 4.2,
        'xtick.major.width': 1.0,
        'ytick.major.width': 1.0,
        'figure.facecolor': 'white',
        'axes.facecolor': 'white',
        'savefig.facecolor': 'white',
        'pdf.fonttype': 42,
        'ps.fonttype': 42,
        'svg.fonttype': 'none',
        'savefig.dpi': SAVE_DPI,
    })


def save_figure(fig, path_no_ext: Path, formats: Sequence[str] = ('pdf', 'svg', 'png')):
    path_no_ext.parent.mkdir(parents=True, exist_ok=True)
    for ext in formats:
        fig.savefig(str(path_no_ext) + f'.{ext}', bbox_inches='tight', pad_inches=0.04)
    plt.close(fig)


def tidy_axes(ax):
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.spines['left'].set_color(INK)
    ax.spines['bottom'].set_color(INK)
    ax.tick_params(direction='out', length=4.0, width=1.0, colors=INK)
    return ax


# ============================================================
# Diverging colour maps for signed connectivity
# ============================================================


def make_cassatt1_signed_cmap() -> LinearSegmentedColormap:

    colors = [
        '#322C63', '#7772A9', '#BDB9D8', '#F3F1EE',
        '#E2CACA', '#CC8C83', '#A7655C'
    ]
    return LinearSegmentedColormap.from_list('cassatt1_signed', colors, N=256)


# ============================================================
# Model
# ============================================================
class VanillaRNN(nn.Module):
    def __init__(self, input_size: int, hidden_size: int, output_size: int):
        super().__init__()
        self.rnn = nn.RNN(
            input_size=input_size,
            hidden_size=hidden_size,
            batch_first=True,
            nonlinearity='relu',
        )
        self.fc = nn.Linear(hidden_size, output_size)

    def forward(self, x, h0=None):
        out, hn = self.rnn(x, h0)
        logits = self.fc(out)
        return logits, hn


# ============================================================
# Checkpoint loading
# ============================================================
def safe_torch_load(path: str | Path, device: torch.device):
    try:
        return torch.load(path, map_location=device, weights_only=False)
    except TypeError:
        return torch.load(path, map_location=device)


def get_state_dict(ckpt: dict) -> dict:
    if 'model_state_dict' in ckpt:
        return ckpt['model_state_dict']
    if 'state_dict' in ckpt:
        return ckpt['state_dict']
    raise KeyError("Checkpoint must contain 'model_state_dict' or 'state_dict'.")


def get_config_value(ckpt: dict, key: str, default):
    return ckpt.get('config', {}).get(key, ckpt.get(key, default))


def load_model_and_metadata(checkpoint_path: Path, device: torch.device):
    ckpt = safe_torch_load(checkpoint_path, device)
    state = get_state_dict(ckpt)

    input_size = state['rnn.weight_ih_l0'].shape[1]
    hidden_size = state['rnn.weight_hh_l0'].shape[1]
    output_size = state['fc.weight'].shape[0]

    model = VanillaRNN(input_size, hidden_size, output_size).to(device)
    model.load_state_dict(state)
    model.eval()

    split_conditions = {
        split_name: [tuple(c) for c in conditions]
        for split_name, conditions in ckpt.get('split_conditions', {}).items()
    }

    return {
        'model': model,
        'split_conditions': split_conditions,
        'max_n': int(get_config_value(ckpt, 'max_n', 10)),
        'max_m': int(get_config_value(ckpt, 'max_m', 10)),
        'max_k': int(get_config_value(ckpt, 'max_k', 10)),
        'hidden_size': hidden_size,
    }


def parse_seed_from_path(path: Path) -> int:
    m = re.search(r'seed(\d+)', path.name)
    return int(m.group(1)) if m else -1


def checkpoint_from_run_dir(run_dir: Path) -> Path:
    candidates = [run_dir / 'checkpoints' / 'abc_rnn_final.pt', run_dir / 'abc_rnn_final.pt']
    for p in candidates:
        if p.exists():
            return p
    raise FileNotFoundError(f'Could not find abc_rnn_final.pt in {run_dir}')


def resolve_checkpoint(args) -> Path:
    if args.checkpoint is not None:
        return Path(args.checkpoint)

    run_dirs = sorted(Path('.').glob(args.runs_glob), key=parse_seed_from_path)
    matches = [p for p in run_dirs if parse_seed_from_path(p) == args.example_seed]
    if len(matches) == 0:
        available = [parse_seed_from_path(p) for p in run_dirs]
        raise RuntimeError(
            f'Could not find seed {args.example_seed} in {args.runs_glob}. '
            f'Available seeds: {available}'
        )
    return checkpoint_from_run_dir(matches[0])


# ============================================================
# Task reconstruction / rollout
# ============================================================
def make_example_from_condition(condition: Condition, max_n: int, max_m: int, max_k: int):
    n, m, k, a_id, b_id, c_id = condition
    instr = torch.zeros(INPUT_SIZE, dtype=torch.float32)
    instr[0] = n / max_n
    instr[1] = m / max_m
    instr[2] = k / max_k

    A_offset = 3
    B_offset = 3 + NUM_A_FILLERS
    C_offset = 3 + NUM_A_FILLERS + NUM_B_FILLERS
    instr[A_offset + a_id] = 1.0
    instr[B_offset + b_id] = 1.0
    instr[C_offset + c_id] = 1.0

    target = torch.tensor(
        [A_TOKENS[a_id]] * n + [B_TOKENS[b_id]] * m + [C_TOKENS[c_id]] * k + [STOP],
        dtype=torch.long,
    )
    return instr, target


def token_to_phase(token: int) -> str:
    if token in A_TOKENS:
        return 'A'
    if token in B_TOKENS:
        return 'B'
    if token in C_TOKENS:
        return 'C'
    if token == STOP:
        return 'STOP'
    return 'OTHER'


@torch.no_grad()
def free_rollout_one_condition(
    model: nn.Module,
    condition: Condition,
    max_n: int,
    max_m: int,
    max_k: int,
    device: torch.device,
    extra_steps: int,
):
    instr, target = make_example_from_condition(condition, max_n, max_m, max_k)
    target_list = target.cpu().tolist()
    max_steps = len(target_list) + extra_steps

    x_step = instr.to(device).view(1, 1, -1)
    h = None
    pred_tokens = []
    hidden_states = []
    for _ in range(max_steps):
        out, h = model.rnn(x_step, h)
        hidden = out[:, 0, :]
        logits = model.fc(hidden)
        token = int(logits.argmax(dim=-1).item())

        pred_tokens.append(token)
        hidden_states.append(hidden.squeeze(0).detach().cpu().numpy())
        if token == STOP:
            break

    hidden_states = np.stack(hidden_states, axis=0)
    phases = [token_to_phase(tok) for tok in pred_tokens]
    return {
        'condition': condition,
        'hidden_states': hidden_states,
        'pred_tokens': pred_tokens,
        'target_tokens': target_list,
        'phases': phases,
        'exact': pred_tokens == target_list,
    }


def sample_conditions(conditions: Sequence[Condition], max_items: Optional[int], seed: int):
    conditions = list(conditions)
    if max_items is None or len(conditions) <= max_items:
        return conditions
    rng = random.Random(seed)
    return rng.sample(conditions, max_items)


def collect_rollouts(
    model: nn.Module,
    conditions: Sequence[Condition],
    max_n: int,
    max_m: int,
    max_k: int,
    device: torch.device,
    extra_steps: int,
    exact_only: bool,
):
    rollouts = []
    n_total = 0
    n_exact = 0
    n_used = 0

    for condition in conditions:
        n_total += 1
        rollout = free_rollout_one_condition(
            model=model,
            condition=condition,
            max_n=max_n,
            max_m=max_m,
            max_k=max_k,
            device=device,
            extra_steps=extra_steps,
        )

        if rollout['exact']:
            n_exact += 1
        if exact_only and not rollout['exact']:
            continue

        phases = rollout['phases']
        if not all(role in phases for role in ROLES) or 'STOP' not in phases:
            continue

        rollouts.append(rollout)
        n_used += 1

    if len(rollouts) == 0:
        raise RuntimeError('No valid rollouts collected.')

    summary = {
        'num_total_conditions': n_total,
        'num_exact_conditions': n_exact,
        'num_used_conditions': n_used,
        'exact_rate': n_exact / max(n_total, 1),
    }
    return rollouts, summary


def stack_hidden_states_and_phases(rollouts):
    H_all = []
    phase_all = []
    for rollout in rollouts:
        for h, phase in zip(rollout['hidden_states'], rollout['phases']):
            if phase in PHASES_WITH_STOP:
                H_all.append(h)
                phase_all.append(phase)
    if len(H_all) == 0:
        raise RuntimeError('No valid hidden states collected.')
    return np.stack(H_all, axis=0), np.asarray(phase_all)


# ============================================================
# Preference computation
# ============================================================
def compute_phase_preferences(H: np.ndarray, phases: np.ndarray):
    """
    STOP is excluded from the z-scoring baseline.
    Preference is based on contrast:
        phase activity minus max(other two phase activities)
    """
    abc_mask = np.isin(phases, ROLES)
    H_base = H[abc_mask]
    unit_mean = H_base.mean(axis=0, keepdims=True)
    unit_std = H_base.std(axis=0, keepdims=True)
    H_z = (H - unit_mean) / (unit_std + 1e-8)

    hidden_size = H.shape[1]
    mean_z = np.zeros((hidden_size, 3), dtype=float)
    for role_i, role in enumerate(ROLES):
        mean_z[:, role_i] = H_z[phases == role].mean(axis=0)

    contrast = np.zeros_like(mean_z)
    for role_i in range(3):
        other = [i for i in range(3) if i != role_i]
        contrast[:, role_i] = mean_z[:, role_i] - np.max(mean_z[:, other], axis=1)

    preferred_idx = np.argmax(contrast, axis=1)
    preferred = np.asarray([ROLES[i] for i in preferred_idx])

    return {
        'mean_z': mean_z,
        'contrast': contrast,
        'preferred': preferred,
        'unit_mean': unit_mean.squeeze(0),
        'unit_std': unit_std.squeeze(0),
    }


def select_top_phase_units(preferred: np.ndarray, contrast: np.ndarray):
    selected = {}
    rows = []
    for role_i, role in enumerate(ROLES):
        idx = np.where(preferred == role)[0]
        if len(idx) == 0:
            raise RuntimeError(f'No units assigned to role {role}.')
        best_local = idx[np.argmax(contrast[idx, role_i])]
        selected[role] = int(best_local)
        rows.append({
            'role': role,
            'unit_index': int(best_local),
            'contrast_score': float(contrast[best_local, role_i]),
        })
    return selected, rows


# ============================================================
# Connectivity summary
# ============================================================
def compute_mean_signed_block_matrix(model: nn.Module, preferred: np.ndarray):
    """
    PyTorch nn.RNN:
        W_hh[i, j] = connection from previous unit j (sending)
                     to current unit i (receiving)
    rows    = receiving/current group
    columns = sending/previous group
    """
    W = model.rnn.weight_hh_l0.detach().cpu().numpy().copy()
    M = np.full((3, 3), np.nan, dtype=float)
    N = np.zeros((3, 3), dtype=int)

    for i, recv_role in enumerate(ROLES):
        recv_idx = np.where(preferred == recv_role)[0]
        for j, send_role in enumerate(ROLES):
            send_idx = np.where(preferred == send_role)[0]
            if len(recv_idx) == 0 or len(send_idx) == 0:
                continue
            block = W[np.ix_(recv_idx, send_idx)]
            M[i, j] = float(block.mean())
            N[i, j] = int(block.size)
    return M, N


def matrix_to_rows(M: np.ndarray, N: np.ndarray):
    rows = []
    for i, recv in enumerate(ROLES):
        for j, send in enumerate(ROLES):
            rows.append({
                'receiving_group': recv,
                'sending_group': send,
                'mean_signed_weight': float(M[i, j]),
                'num_edges': int(N[i, j]),
            })
    return rows


def save_csv(path: Path, rows):
    rows = list(rows)
    if len(rows) == 0:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


# ============================================================
# Single-trial activity
# ============================================================
def choose_trial(bundle, args, device):
    """Select an explicit exact-correct rollout or the first correct trial in the selected split.

Explicit conditions need not belong to the preference split; split membership is recorded."""
    model = bundle['model']
    all_splits = bundle['split_conditions']
    if args.trial_condition is not None:
        condition = tuple(int(x) for x in args.trial_condition)
        n, m, k, a, b, c = condition
        if not (1 <= n <= bundle['max_n'] and 1 <= m <= bundle['max_m']
                and 1 <= k <= bundle['max_k']):
            raise ValueError('Trial counts must be positive and within checkpoint max_n/max_m/max_k.')
        if any(x not in range(4) for x in (a, b, c)):
            raise ValueError('Symbol IDs are ZERO-BASED, each 0..3.')
        r = free_rollout_one_condition(
            model, condition, bundle['max_n'], bundle['max_m'], bundle['max_k'],
            device, args.extra_steps,
        )
        if not r['exact']:
            raise RuntimeError(
                f'Explicit trial {condition} is NOT exactly correct.\n'
                f"Pred: {r['pred_tokens']}\nTarget: {r['target_tokens']}\n"
                'Choose an exact-correct trial, or omit --trial_condition to '
                'select the first exact-correct trial in --trial_split.'
            )
        return r, 'explicit'
    if args.trial_split not in all_splits:
        raise ValueError(f'Unknown trial_split {args.trial_split!r}. '
                         f'Available: {list(all_splits)}')
    for condition in all_splits[args.trial_split]:
        r = free_rollout_one_condition(
            model, condition, bundle['max_n'], bundle['max_m'], bundle['max_k'],
            device, args.extra_steps,
        )
        if r['exact']:
            return r, f'first_exact_correct_in_{args.trial_split}'
    raise RuntimeError(f'No exact-correct trials in split {args.trial_split!r}. '
                       'Specify a different --trial_split or --trial_condition.')


def get_trial_z_activity(rollout, selected_units: dict, preferences: dict):
    """True checkpoint hidden states indexed by generated timestep.

    The final STOP timestep is NOT displayed. Exact-correct rollouts are required
    so target- and generated-phase positions agree without manual assumptions.
    """
    if not rollout['exact']:
        raise ValueError('Only exact-correct trial traces are supported here.')
    T = len(rollout['pred_tokens']) - 1
    if T < 3 or rollout['pred_tokens'][-1] != STOP:
        raise RuntimeError('Expected an exact ABC plus STOP sequence.')
    H = rollout['hidden_states'][:T]
    z = (H - preferences['unit_mean'][None, :]) / (preferences['unit_std'][None, :] + 1e-8)
    x = np.arange(1, T + 1)
    traces = {role: z[:, int(selected_units[role])] for role in ROLES}
    return x, traces, H


def plot_trial_activity(rollout, selected_units, preferences,
                        out_dir: Path, font_size: float, formats, show_title: bool):
    apply_paper_style(font_size)
    n, m, k, a_id, b_id, c_id = rollout['condition']
    x, traces, _ = get_trial_z_activity(rollout, selected_units, preferences)
    T = len(x)

    fig, ax = plt.subplots(figsize=(10.4, 4.7))
    fig.patch.set_facecolor('white')
    tidy_axes(ax)
    for role, left, right in [
        ('A', 0.5, n + .5),
        ('B', n + .5, n + m + .5),
        ('C', n + m + .5, T + .5),
    ]:
        ax.axvspan(left, right, facecolor=PHASE_BG_MAP[role], edgecolor='none', zorder=0)
    for boundary in [n + .5, n + m + .5]:
        ax.axvline(boundary, color=LIGHT_EDGE, linewidth=0.9, zorder=1)
    ax.axhline(0, color=LIGHT_EDGE, linewidth=.9, zorder=1)

    for role in ROLES:
        unit_idx = selected_units[role]
        ax.plot(x, traces[role], color=PHASE_COLOR_MAP[role], linewidth=LINEWIDTH,
                marker='o', markersize=3.1, markerfacecolor='white',
                markeredgewidth=.65, label=f'{role}-preferring (unit {unit_idx})',
                zorder=3)

    ax.set_xlim(.5, T+.5)

    if T <= 12:
        ticks = sorted(set([1, n, n+1, n+m, n+m+1, T]))
    else:
        ticks = sorted(set([1, n, n+m, T]))
    ax.set_xticks(ticks)
    ax.set_xlabel('Generated timestep')
    ax.set_ylabel('Z-scored activity')

    # Put phase labels above the data area so labels do not obscure curves.
    for role, centre in [('A', (1+n)/2),
                         ('B', (n+1+n+m)/2),
                         ('C', (n+m+1+T)/2)]:
        ax.text(centre, 1.025, role, ha='center', va='bottom',
                color=PHASE_COLOR_MAP[role], fontweight='bold',
                fontsize=max(font_size-1, 17), transform=ax.get_xaxis_transform(),
                clip_on=False)
    if show_title:
        ax.set_title(rf'$n={n},\ m={m},\ k={k}$; '
                     rf'$A_{{{a_id+1}}},B_{{{b_id+1}}},C_{{{c_id+1}}}$',
                     fontsize=max(TITLE_FONT,font_size+2), pad=26)


    legend = ax.legend(loc='upper left', bbox_to_anchor=(1.025, 1.00),
                       borderaxespad=0, frameon=False, labelspacing=.55,
                       handlelength=1.7, fontsize=max(LEGEND_FONT,font_size-4))
    for line in legend.get_lines():
        line.set_linewidth(3.3)
    fig.subplots_adjust(left=.11, right=.70, bottom=.20,
                        top=.81 if show_title else .88)
    save_figure(fig, out_dir / 'fig3_phase_units_ONE_trial', formats=formats)


    csv_rows = []
    for i, t in enumerate(x):
        token_id = int(rollout['pred_tokens'][i])
        row = {'timestep': int(t), 'predicted_token_id': token_id,
               'predicted_phase': token_to_phase(token_id)}
        for role in ROLES:
            row[f'{role}_unit_zero_based'] = int(selected_units[role])
            row[f'{role}_z_activity'] = float(traces[role][i])
            row[f'{role}_raw_activity'] = float(rollout['hidden_states'][i, selected_units[role]])
        csv_rows.append(row)
    save_csv(out_dir / 'fig3_phase_units_ONE_trial_values.csv', csv_rows)


# ============================================================
# Connectivity heatmaps
# ============================================================
def plot_matrix(
    M: np.ndarray,
    out_base: Path,
    cmap: LinearSegmentedColormap,
    colorbar_label: str,
    font_size: float,
    formats: Sequence[str],
    show_title: bool,
    vmax_override: Optional[float] = None,
):
    apply_paper_style(font_size)

    if not np.any(np.isfinite(M)):
        raise RuntimeError('Connectivity matrix contains no valid values.')
    actual_vmax = float(np.nanmax(np.abs(M)))
    vmax = float(vmax_override) if vmax_override is not None else max(actual_vmax, 0.02)
    if vmax <= 0:
        raise ValueError('Symmetric heatmap vmax must be positive.')
    if np.isfinite(actual_vmax) and actual_vmax > vmax + 1e-12:
        print('Warning: selected --vmax clips some recorded connectivity values.')
    norm = TwoSlopeNorm(vmin=-vmax, vcenter=0.0, vmax=vmax)

    fig = plt.figure(figsize=(5.2, 4.6))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.0, 0.08], wspace=0.12)
    ax = fig.add_subplot(gs[0, 0])
    cax = fig.add_subplot(gs[0, 1])

    im = ax.imshow(M.T, cmap=cmap, norm=norm, interpolation='none', aspect='equal', origin='upper')

    for spine in ax.spines.values():
        spine.set_visible(False)

    ax.set_xticks([0, 1, 2])
    ax.set_yticks([0, 1, 2])
    ax.set_xticklabels(['A', 'B', 'C'])
    ax.set_yticklabels(['A', 'B', 'C'])
    ax.tick_params(axis='both', which='both', length=0, pad=6, colors=INK)
    ax.set_xlabel('Receiving group', labelpad=8)
    ax.set_ylabel('Sending group', labelpad=8)
    if show_title:
        ax.set_title('Mean signed recurrent weights', pad=9)

    tick_bound = min(vmax, 0.02)
    tick_values = [-tick_bound, 0.0, tick_bound]
    cbar = fig.colorbar(im, cax=cax, ticks=tick_values)
    cbar.set_label(colorbar_label, labelpad=8)
    cbar.outline.set_visible(False)
    cbar.ax.tick_params(length=3.5, width=0.9, pad=2, colors=INK)
    cbar.ax.set_yticklabels([f'{-tick_bound:.3g}', '0', f'{tick_bound:.3g}'])

    fig.subplots_adjust(left=0.18, right=0.90, bottom=0.18, top=0.93)
    save_figure(fig, out_base, formats=formats)


# ============================================================
# Main
# ============================================================
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=str, default=None)
    parser.add_argument('--runs_glob', type=str, default='abc_rnn_runs/baseline_h100_seed*')
    parser.add_argument('--example_seed', type=int, default=0)
    parser.add_argument('--pref_split', type=str, default='count_interpolation',
                        help='Split used to calculate neuron phase preference and connectivity groups.')
    parser.add_argument('--trial_split', type=str, default='count_interpolation',
                        help='Split from which to take first exact trial if --trial_condition is omitted.')
    parser.add_argument('--trial_condition', type=int, nargs=6, default=None,
                        metavar=('n','m','k','a_id','b_id','c_id'),
                        help='Choose a trial explicitly; symbol IDs 0..3 are ZERO-BASED.')
    parser.add_argument('--max_conditions', type=int, default=2000,
                        help='Number of preference split conditions; -1 means all.')
    parser.add_argument('--sample_seed', type=int, default=0)
    parser.add_argument('--extra_steps', type=int, default=5)
    parser.add_argument('--include_incorrect', action='store_true',
                        help='Allow incorrect, terminated ABC rollouts in preference fitting. '
                             'The displayed trial always must be exact-correct.')
    parser.add_argument('--device', type=str, default='cpu')
    parser.add_argument('--font_size', type=float, default=22.0)
    parser.add_argument('--show_title', action='store_true')
    parser.add_argument('--formats', nargs='+', default=['pdf','svg','png'],
                        choices=['pdf','svg','png'])
    parser.add_argument('--vmax', type=float, default=None,
                        help='Optional symmetric matrix color scale bound, must be >0.')
    parser.add_argument('--out_dir', type=str, default='figures/fig3_single_trial')
    args = parser.parse_args()
    if args.max_conditions == 0 or args.max_conditions < -1:
        parser.error('--max_conditions must be -1 or a positive integer.')
    if args.extra_steps < 0:
        parser.error('--extra_steps must be nonnegative.')
    if args.vmax is not None and args.vmax <= 0:
        parser.error('--vmax must be positive.')

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)
    checkpoint_path = resolve_checkpoint(args)
    bundle = load_model_and_metadata(checkpoint_path, device)
    if args.pref_split not in bundle['split_conditions']:
        raise ValueError(f'Unknown preference split {args.pref_split!r}. '
                         f"Available: {list(bundle['split_conditions'])}")

    selected_conditions = sample_conditions(
        bundle['split_conditions'][args.pref_split],
        max_items=None if args.max_conditions == -1 else args.max_conditions,
        seed=args.sample_seed,
    )
    print('Fig. 3: chosen-trial activity + signed connectivity')
    print('Checkpoint:', checkpoint_path)
    print('Preference split:', args.pref_split)
    print('Selected preference conditions:', len(selected_conditions))

    rollouts, summary = collect_rollouts(
        bundle['model'], selected_conditions, bundle['max_n'], bundle['max_m'],
        bundle['max_k'], device, args.extra_steps, exact_only=not args.include_incorrect,
    )
    H, phases = stack_hidden_states_and_phases(rollouts)
    preferences = compute_phase_preferences(H, phases)
    preferred = preferences['preferred']
    selected_units, selected_rows = select_top_phase_units(preferred, preferences['contrast'])
    print('ABC unit counts:', {role: int(np.sum(preferred == role)) for role in ROLES})
    print('Selected unit indices (0-based):', selected_units)

    chosen_rollout, selection_method = choose_trial(bundle, args, device)
    print('Trial condition:', chosen_rollout['condition'])
    print('Exact-correct trial:', chosen_rollout['exact'])
    print('Predicted tokens:', chosen_rollout['pred_tokens'])
    print('Target tokens:   ', chosen_rollout['target_tokens'])

    M, N = compute_mean_signed_block_matrix(bundle['model'], preferred)
    print('Mean signed connectivity (receiving rows, sending columns):\n', M)

    # Save all computed values and provenance BEFORE drawing.
    save_csv(out_dir / f'selected_phase_units_seed{args.example_seed}.csv', selected_rows)
    all_units = []
    for u in range(len(preferred)):
        d = {'unit_index_zero_based': u, 'preferred_phase': str(preferred[u])}
        for j, role in enumerate(ROLES):
            d[f'mean_z_{role}'] = float(preferences['mean_z'][u, j])
            d[f'contrast_{role}'] = float(preferences['contrast'][u, j])
        all_units.append(d)
    save_csv(out_dir / f'unit_phase_preferences_seed{args.example_seed}.csv', all_units)
    save_csv(out_dir / f'mean_signed_weight_matrix_seed{args.example_seed}.csv', matrix_to_rows(M, N))
    np.save(out_dir / f'mean_signed_weight_matrix_seed{args.example_seed}.npy', M)
    # Export both receiving-by-sending and sending-by-receiving matrices.
    np.save(out_dir / f'displayed_matrix_sending_rows_seed{args.example_seed}.npy', M.T)

    plot_trial_activity(chosen_rollout, selected_units, preferences,
                        out_dir, args.font_size, args.formats, args.show_title)
    plot_matrix(M, out_dir / 'mean_signed_connectivity_cassatt1',
                make_cassatt1_signed_cmap(), 'Mean signed weight',
                args.font_size, args.formats, args.show_title, args.vmax)

    cond = chosen_rollout['condition']
    memberships = [name for name, trials in bundle['split_conditions'].items()
                   if cond in trials]
    with (out_dir / 'settings.json').open('w') as f:
        json.dump({
            'checkpoint': str(checkpoint_path), 'seed': args.example_seed,
            'preference_split': args.pref_split, 'n_selected_preference_conditions': len(selected_conditions),
            'preference_rollout_summary': summary,
            'preference_selection': 'mean z-score during A/B/C (STOP excluded); '
                                    'unit assigned to phase with highest contrast against other phases',
            'selected_units_zero_based': selected_units,
            'trial_condition_zero_based_fillers': list(cond),
            'trial_condition_one_based_fillers': list(cond[:3]) + [v+1 for v in cond[3:]],
            'trial_selection_method': selection_method,
            'trial_split_requested': args.trial_split,
            'trial_split_memberships_from_checkpoint': memberships,
            'trial_exact': chosen_rollout['exact'],
            'trial_predicted_token_ids': chosen_rollout['pred_tokens'],
            'trial_target_token_ids': chosen_rollout['target_tokens'],
            'trial_activity': 'actual unaveraged per-timestep activity, standardised using preference-pool mean/std; STOP excluded from plot',
            'connectivity_rows': 'receiving/current group',
            'connectivity_columns': 'sending/previous group',
            'connectivity_values': M.tolist(),
            'heatmaps': 'transpose of stored matrix, two palette displays, centre at zero',
            'displayed_rows': 'sending/previous group',
            'displayed_columns': 'receiving/current group',
            'displayed_connectivity_values': M.T.tolist(),
        }, f, indent=2)
    print('Saved real-data plots and audit files in', out_dir.resolve())


if __name__ == '__main__':
    main()
