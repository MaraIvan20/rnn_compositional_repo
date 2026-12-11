"""Ordinal-position tuning (Figure 3c and supplementary cross-phase plots).

Collects free rollouts from a trained ABC checkpoint. The all_counts split
combines training, interpolation and extrapolation with training-seen symbols.
Retains exact-correct trials by default. Z-scores each unit across retained ABC
timesteps, assigns phase preferences and ranks units by contrastive phase
activity. Computes mean activity for each generated phase length and ordinal
position. Exports one example unit per phase, supplementary cross-phase activity grids
and underlying summary tables."""

import argparse
import hashlib
import csv
import json
import random
import re
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib as mpl
from matplotlib.ticker import MaxNLocator, FormatStrFormatter
import numpy as np
import torch
import torch.nn as nn


# ============================================================
# Constants matching training script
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

ROLE_LABELS = {
    "A": "A-pref.",
    "B": "B-pref.",
    "C": "C-pref.",
}

TOKEN_NAMES = {
    A1: "A1", A2: "A2", A3: "A3", A4: "A4",
    B1: "B1", B2: "B2", B3: "B3", B4: "B4",
    C1: "C1", C2: "C2", C3: "C3", C4: "C4",
    STOP: "STOP",
}

NUM_A_FILLERS = 4
NUM_B_FILLERS = 4
NUM_C_FILLERS = 4

INPUT_SIZE = 3 + NUM_A_FILLERS + NUM_B_FILLERS + NUM_C_FILLERS
VOCAB_SIZE = 13

Condition = Tuple[int, int, int, int, int, int]


import paper_plot_style as ps

ROLES_TO_COLOR = ps.ORDINAL_PHASE_COLORS
TEXT_COLOR = ps.GRAY
ZERO_LINE_COLOR = ps.ORDINAL_ZERO_COLOR
SPINE_COLOR = ps.GRAY


def set_paper_plot_style(font_size: int):
    ps.apply_ordinal_style(font_size)


    mpl.rcParams.update({
        'axes.unicode_minus': False,
        'axes.formatter.use_mathtext': False,
    })


def save_figure(fig, path_without_ext: Path,
                formats: Sequence[str] = ("pdf", "svg", "png")):
    path_without_ext.parent.mkdir(parents=True, exist_ok=True)
    for ext in formats:
        fig.savefig(str(path_without_ext) + f".{ext}",
                    bbox_inches="tight", pad_inches=0.12,
                    dpi=ps.ORDINAL_SAVE_DPI if ext.lower() == 'png' else None)
    plt.close(fig)


def prettify_axis(ax):
    for side in ("left", "bottom"):
        ax.spines[side].set_color(SPINE_COLOR)
        ax.spines[side].set_linewidth(ps.ORDINAL_SPINE_WIDTH)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.tick_params(direction="out", width=ps.ORDINAL_SPINE_WIDTH,
                   length=5.5, colors=TEXT_COLOR)
    ax.yaxis.set_major_formatter(FormatStrFormatter('%g'))
    ax.set_axisbelow(True)


def shrink_axis_width(ax, width_frac: float = 0.54,
                      height_frac: float = 0.7):
    pos = ax.get_position()
    width = pos.width * width_frac
    height = pos.height * height_frac
    ax.set_position([pos.x0 + (pos.width - width)/2,
                     pos.y0 + (pos.height - height)/2, width, height])


LENGTH_PALETTES = {
    "option1": (
        "#537da8", "#6274a7", "#716ba5", "#87689f", "#9e6898",
        "#b4728e", "#c68582", "#d39775", "#cea067", "#c9aa59",
    ),
    "option2": (
        "#b0d8e0", "#8ec4d2", "#6db0c4", "#4a9bb6", "#448bad",
        "#3e7aa5", "#386a9c", "#35598c", "#33487d", "#30376e",
    ),
    "option3": (
        "#eccb85", "#e6b976", "#e0a767", "#da9457", "#cf8157",
        "#c46c56", "#b95956", "#a04a59", "#883b5d", "#702d60",
    ),
}

FIG4_BASE_FONT = 50
FIG4_FIGSIZE_MAIN = (31.0, 33.0)
FIG4_FIGSIZE_SUPP = (34.0, 33.0)


def build_length_color_mapping(lengths: Sequence[int],
                               palette_name: str = "option1") -> Dict[int, str]:
    observed = sorted(set(int(x) for x in lengths))
    palette = LENGTH_PALETTES[palette_name]
    invalid = [x for x in observed if x < 1 or x > len(palette)]
    if invalid:
        raise ValueError(
            f"Observed phase lengths {invalid} exceed the available palette."
        )
    return {length: palette[length - 1] for length in observed}

# ============================================================
# Model definition
# ============================================================

class VanillaRNN(nn.Module):
    def __init__(self, input_size: int, hidden_size: int, output_size: int):
        super().__init__()

        self.rnn = nn.RNN(
            input_size=input_size,
            hidden_size=hidden_size,
            batch_first=True,
            nonlinearity="relu",
        )

        self.fc = nn.Linear(hidden_size, output_size)

    def forward(self, x, h0=None):
        out, hn = self.rnn(x, h0)
        logits = self.fc(out)
        return logits, hn


# ============================================================
# Loading utilities
# ============================================================

def safe_torch_load(path: str, device: torch.device):
    try:
        return torch.load(path, map_location=device, weights_only=False)
    except TypeError:
        return torch.load(path, map_location=device)


def get_state_dict(ckpt: dict) -> dict:
    if "model_state_dict" in ckpt:
        return ckpt["model_state_dict"]

    if "state_dict" in ckpt:
        return ckpt["state_dict"]

    raise KeyError("Checkpoint must contain 'model_state_dict' or 'state_dict'.")


def get_config_value(ckpt: dict, key: str, default):
    config = ckpt.get("config", {})
    return config.get(key, ckpt.get(key, default))


def load_model_and_metadata(checkpoint_path: str, device: torch.device):
    ckpt = safe_torch_load(checkpoint_path, device)
    state = get_state_dict(ckpt)

    input_size = state["rnn.weight_ih_l0"].shape[1]
    hidden_size = state["rnn.weight_hh_l0"].shape[1]
    output_size = state["fc.weight"].shape[0]

    model = VanillaRNN(
        input_size=input_size,
        hidden_size=hidden_size,
        output_size=output_size,
    ).to(device)

    model.load_state_dict(state)
    model.eval()

    split_conditions = {
        split_name: [tuple(condition) for condition in conditions]
        for split_name, conditions in ckpt.get("split_conditions", {}).items()
    }

    max_n = int(get_config_value(ckpt, "max_n", 10))
    max_m = int(get_config_value(ckpt, "max_m", 10))
    max_k = int(get_config_value(ckpt, "max_k", 10))

    print("\nLoaded checkpoint")
    print("=" * 80)
    print(f"Checkpoint:   {checkpoint_path}")
    print(f"Device:       {device}")
    print(f"Input size:   {input_size}")
    print(f"Hidden size:  {hidden_size}")
    print(f"Output size:  {output_size}")
    print(f"max_n={max_n}, max_m={max_m}, max_k={max_k}")

    print("\nSaved split sizes:")
    for split_name, conditions in split_conditions.items():
        print(f"  {split_name:34s}: {len(conditions)}")

    return {
        "model": model,
        "split_conditions": split_conditions,
        "max_n": max_n,
        "max_m": max_m,
        "max_k": max_k,
        "hidden_size": hidden_size,
        "device": device,
    }


# ============================================================
# Task reconstruction
# ============================================================

def make_example_from_condition(
    condition: Condition,
    max_n: int,
    max_m: int,
    max_k: int,
):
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
        [A_TOKENS[a_id]] * n
        + [B_TOKENS[b_id]] * m
        + [C_TOKENS[c_id]] * k
        + [STOP],
        dtype=torch.long,
    )

    return instr, target


def token_to_phase(token: int) -> str:
    if token in A_TOKENS:
        return "A"

    if token in B_TOKENS:
        return "B"

    if token in C_TOKENS:
        return "C"

    if token == STOP:
        return "STOP"

    return "OTHER"


def pretty_sequence(seq: Sequence[int]) -> str:
    return " ".join(
        TOKEN_NAMES.get(int(tok), str(int(tok)))
        for tok in seq
    )


# ============================================================
# Free rollout
# ============================================================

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
    model.eval()

    instr, target = make_example_from_condition(
        condition=condition,
        max_n=max_n,
        max_m=max_m,
        max_k=max_k,
    )

    target_list = target.cpu().tolist()
    max_steps = len(target_list) + extra_steps

    instr = instr.to(device)
    x_step = instr.view(1, 1, -1)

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
        "condition": condition,
        "pred_tokens": pred_tokens,
        "target_tokens": target_list,
        "hidden_states": hidden_states,
        "phases": phases,
        "exact": pred_tokens == target_list,
        "pred_length": len(pred_tokens),
        "target_length": len(target_list),
        "stopped": len(pred_tokens) > 0 and pred_tokens[-1] == STOP,
    }


COMBINED_COUNT_SPLITS = {
    "all_in_range_counts": ("train", "count_interpolation"),
    "all_counts": ("train", "count_interpolation", "extrapolation"),
}


def get_analysis_conditions(split_conditions: Dict[str, list], split: str):
    """Return deduplicated checkpoint-saved conditions with split provenance."""
    source_splits = COMBINED_COUNT_SPLITS.get(split, (split,))
    missing = [s for s in source_splits if s not in split_conditions]
    if missing:
        raise KeyError(
            f"Required checkpoint splits missing: {missing}. "
            f"Available: {sorted(split_conditions)}"
        )
    provenance = {}
    for source_split in source_splits:
        for condition in split_conditions[source_split]:
            cond = tuple(int(x) for x in condition)
            if cond in provenance and provenance[cond] != source_split:
                raise ValueError(
                    f"Condition {cond} belongs to multiple source splits: "
                    f"{provenance[cond]} and {source_split}"
                )
            provenance[cond] = source_split
    return sorted(provenance), provenance, source_splits


def sample_conditions(
    conditions: Sequence[Condition],
    max_items: Optional[int],
    seed: int,
):
    conditions = list(conditions)

    if max_items is None or len(conditions) <= max_items:
        return conditions

    rng = random.Random(seed)
    return rng.sample(conditions, max_items)


def contains_abc_stop(phases: Sequence[str]) -> bool:
    return (
        ("A" in phases)
        and ("B" in phases)
        and ("C" in phases)
        and ("STOP" in phases)
    )


def collect_rollouts(
    model: nn.Module,
    conditions: Sequence[Condition],
    max_n: int,
    max_m: int,
    max_k: int,
    device: torch.device,
    extra_steps: int,
    correct_only: bool,
):
    rollouts = []
    H_all = []
    phase_all = []
    summary_rows = []

    num_total = 0
    num_exact = 0
    num_used = 0

    for condition in conditions:
        num_total += 1

        rollout = free_rollout_one_condition(
            model=model,
            condition=condition,
            max_n=max_n,
            max_m=max_m,
            max_k=max_k,
            device=device,
            extra_steps=extra_steps,
        )

        if rollout["exact"]:
            num_exact += 1

        summary_rows.append({
            "condition": str(condition),
            "exact": bool(rollout["exact"]),
            "stopped": bool(rollout["stopped"]),
            "pred_length": int(rollout["pred_length"]),
            "target_length": int(rollout["target_length"]),
            "pred": pretty_sequence(rollout["pred_tokens"]),
            "target": pretty_sequence(rollout["target_tokens"]),
        })

        if correct_only and not rollout["exact"]:
            continue

        if not contains_abc_stop(rollout["phases"]):
            continue
        # Even with --include_incorrect, require an ordered A->B->C->STOP
        # segmentation; otherwise "ordinal position in phase" is ambiguous.
        observed_segments = [p for p, _, _ in phase_segments(rollout["phases"])]
        if observed_segments != ["A", "B", "C", "STOP"]:
            continue

        rollouts.append(rollout)
        num_used += 1

        for h, phase in zip(rollout["hidden_states"], rollout["phases"]):
            if phase in PHASES_WITH_STOP:
                H_all.append(h)
                phase_all.append(phase)

    if len(rollouts) == 0:
        raise RuntimeError(
            "No valid rollouts collected. Try increasing --max_conditions "
            "or use --include_incorrect."
        )

    H_all = np.stack(H_all, axis=0)
    phase_all = np.array(phase_all)

    summary = {
        "num_total_conditions": num_total,
        "num_exact_conditions": num_exact,
        "num_used_conditions": num_used,
        "exact_rate_in_sample": num_exact / max(num_total, 1),
    }

    return rollouts, H_all, phase_all, summary, summary_rows


# ============================================================
# Z-scored phase activity selection
# ============================================================

def zscore_columns(H: np.ndarray, eps: float = 1e-8):
    mean = H.mean(axis=0, keepdims=True)
    std = H.std(axis=0, keepdims=True)
    H_z = (H - mean) / (std + eps)

    return H_z, mean.squeeze(0), std.squeeze(0)


def compute_phase_activity_metrics(
    H: np.ndarray,
    phases: np.ndarray,
):
    """
    Compute phase-activity metrics for ordinal-position analysis.

    Important:
        STOP timesteps are excluded from the z-scoring baseline.
        The mean and standard deviation for each unit are computed only over
        A/B/C timesteps, and phase preference is also assigned using A/B/C only.
    """
    abc_mask = np.isin(phases, ROLES)

    if abc_mask.sum() == 0:
        raise RuntimeError("No A/B/C timesteps available for z-scoring.")

    H_base = H[abc_mask]

    unit_mean = H_base.mean(axis=0, keepdims=True)
    unit_std = H_base.std(axis=0, keepdims=True)
    H_z = (H - unit_mean) / (unit_std + 1e-8)

    unit_mean = unit_mean.squeeze(0)
    unit_std = unit_std.squeeze(0)

    hidden_size = H.shape[1]
    mean_z = np.zeros((hidden_size, len(ROLES)), dtype=float)

    for r_idx, role in enumerate(ROLES):
        idx = phases == role

        if idx.sum() == 0:
            raise RuntimeError(f"No timesteps found for phase {role}.")

        mean_z[:, r_idx] = H_z[idx].mean(axis=0)

    contrast_z = np.zeros_like(mean_z)

    for r_idx in range(len(ROLES)):
        other_idx = [i for i in range(len(ROLES)) if i != r_idx]
        contrast_z[:, r_idx] = (
            mean_z[:, r_idx]
            - np.max(mean_z[:, other_idx], axis=1)
        )

    preferred_phase_idx = np.argmax(contrast_z, axis=1)
    preferred_phase = np.array([ROLES[i] for i in preferred_phase_idx])

    return {
        "H_z": H_z,
        "unit_mean": unit_mean,
        "unit_std": unit_std,
        "mean_z": mean_z,
        "contrast_z": contrast_z,
        "preferred_phase": preferred_phase,
        "zscore_baseline": "A/B/C timesteps only; STOP excluded",
        "line_colour_encodes": "generated phase length (not A/B/C identity)",
        "unit_selection": "contrast rank restricted to each unit's assigned preferred phase",
        "summary_unit": "pooled eligible condition-rollouts within generated phase length and ordinal position",
        "displayed_statistic": "mean z-scored activity (no SD or SEM)",
    }


def select_top_phase_preferring_units(
    metrics: Dict,
    top_k_per_role: int,
):
    contrast_z = metrics["contrast_z"]

    selected = {}
    selected_rows = []

    for role_idx, role in enumerate(ROLES):
        eligible = np.flatnonzero(metrics["preferred_phase"] == role)
        if len(eligible) < top_k_per_role:
            raise RuntimeError(
                f"Only {len(eligible)} genuinely {role}-preferring units exist; "
                f"requested {top_k_per_role}. Reduce --top_k_per_role."
            )
        top_units = eligible[np.argsort(-contrast_z[eligible, role_idx])[:top_k_per_role]]
        selected[role] = [int(u) for u in top_units]

        for rank, unit in enumerate(top_units, start=1):
            unit = int(unit)

            selected_rows.append({
                "activity_group": role,
                "rank": rank,
                "unit": unit,
                "preferred_phase": metrics["preferred_phase"][unit],
                "mean_z_A": float(metrics["mean_z"][unit, 0]),
                "mean_z_B": float(metrics["mean_z"][unit, 1]),
                "mean_z_C": float(metrics["mean_z"][unit, 2]),
                "contrast_A": float(metrics["contrast_z"][unit, 0]),
                "contrast_B": float(metrics["contrast_z"][unit, 1]),
                "contrast_C": float(metrics["contrast_z"][unit, 2]),
            })

    return selected, selected_rows


# ============================================================
# Ordinal-position utilities
# ============================================================

def phase_segments(phases: Sequence[str]):
    if len(phases) == 0:
        return []

    segments = []
    start = 0
    current = phases[0]

    for i in range(1, len(phases)):
        if phases[i] != current:
            segments.append((current, start, i))
            start = i
            current = phases[i]

    segments.append((current, start, len(phases)))

    return segments


def get_first_segment(phases: Sequence[str], phase_name: str):
    for phase, start, end in phase_segments(phases):
        if phase == phase_name:
            return start, end

    return None


def collect_ordinal_points_for_unit_phase(
    rollouts: Sequence[Dict],
    unit: int,
    phase_name: str,
    unit_mean: float,
    unit_std: float,
):
    point_rows = []

    for rollout_index, rollout in enumerate(rollouts):
        H = rollout["hidden_states"]
        phases = rollout["phases"]
        condition = rollout["condition"]

        segment = get_first_segment(phases, phase_name)

        if segment is None:
            continue

        start, end = segment
        seg_len = end - start

        if seg_len <= 0:
            continue

        h_unit = H[:, unit]
        z_unit = (h_unit - unit_mean) / (unit_std + 1e-8)

        n, m, k, a_id, b_id, c_id = condition

        for local_idx, t in enumerate(range(start, end)):
            ordinal_fwd = local_idx + 1

            point_rows.append({
                "rollout_index": rollout_index,
                "condition": str(condition),
                "n": n,
                "m": m,
                "k": k,
                "a_id": a_id,
                "b_id": b_id,
                "c_id": c_id,
                "phase": phase_name,
                "generated_phase_length": int(seg_len),
                "ordinal_fwd": int(ordinal_fwd),
                "unit": int(unit),
                "z_activity": float(z_unit[t]),
                "raw_activity": float(h_unit[t]),
                "exact": bool(rollout["exact"]),
                "pred": pretty_sequence(rollout["pred_tokens"]),
                "target": pretty_sequence(rollout["target_tokens"]),
            })

    return point_rows


def summarize_ordinal_points(point_rows: List[dict]):
    grouped = {}

    for row in point_rows:
        key = (
            row["phase"],
            row["generated_phase_length"],
            row["ordinal_fwd"],
        )

        grouped.setdefault(key, []).append(row["z_activity"])

    summary_rows = []

    for (phase, length, pos), vals in sorted(grouped.items()):
        vals = np.asarray(vals, dtype=float)

        summary_rows.append({
            "phase": phase,
            "generated_phase_length": int(length),
            "ordinal_fwd": int(pos),
            "num_points": int(len(vals)),
            "mean_z_activity": float(vals.mean()),
        })

    return summary_rows


# ============================================================
# Plot helpers
# ============================================================

def get_max_length_from_summary(summary_rows: List[dict]) -> int:
    if len(summary_rows) == 0:
        return 1

    return max(
        int(row["generated_phase_length"])
        for row in summary_rows
    )


def collect_lengths_from_summary_dict(
    all_summary: Dict[Tuple[str, int, str], List[dict]],
    keys: Sequence[Tuple[str, int, str]],
):
    lengths = []

    for key in keys:
        for row in all_summary.get(key, []):
            lengths.append(int(row["generated_phase_length"]))

    return lengths


def plot_length_curves(
    ax,
    summary_rows,
    length_to_color: Dict[int, str],
    line_width: float,
    marker_size: float,
):
    lengths = sorted(
        set(row["generated_phase_length"] for row in summary_rows)
    )

    for length in lengths:
        rows_len = [
            row for row in summary_rows
            if row["generated_phase_length"] == length
        ]

        rows_len = sorted(
            rows_len,
            key=lambda r: r["ordinal_fwd"],
        )

        x = np.asarray(
            [row["ordinal_fwd"] for row in rows_len],
            dtype=int,
        )

        y = np.asarray(
            [row["mean_z_activity"] for row in rows_len],
            dtype=float,
        )

        color = length_to_color[int(length)]

        ax.plot(
            x,
            y,
            marker="o",
            linewidth=line_width,
            markersize=marker_size,
            color=color,
            markerfacecolor=color,
            markeredgecolor=color,
            markeredgewidth=0.7,
            solid_capstyle="round",
        )

    ax.axhline(
        0.0,
        color=ZERO_LINE_COLOR,
        linewidth=1.1,
        alpha=0.62,
    )

    prettify_axis(ax)


def set_integer_xaxis(ax, max_len: int):
    ax.set_xlim(0.8, max_len + 0.2)
    ax.set_xticks(np.arange(1, max_len + 1, 1))
    ax.xaxis.set_major_locator(MaxNLocator(integer=True, nbins=min(max_len, 7)))


def draw_length_legend(
    cax,
    length_to_color: Dict[int, str],
    font_size: int,
    label: str = "Generated phase length",
):
    """Label the generated phase lengths."""
    from matplotlib.lines import Line2D

    cax.axis("off")
    handles = []
    for length in sorted(length_to_color):
        color = length_to_color[length]
        handles.append(
            Line2D(
                [0], [0],
                color=color,
                marker='o',
                linewidth=ps.ORDINAL_LINEWIDTH,
                markersize=ps.ORDINAL_MARKER_SIZE,
                markerfacecolor=color,
                markeredgecolor=color,
                label=str(length),
                solid_capstyle='round',
            )
        )

    legend = cax.legend(
        handles=handles,
        ncol=min(len(handles), 10),
        loc='center',
        frameon=False,
        handlelength=1.7,
        columnspacing=1.4,
        handletextpad=0.6,
        borderaxespad=0.0,
        fontsize=ps.ORDINAL_LEGEND_FONT * font_size / ps.ORDINAL_BASE_FONT,
        title=label,
        title_fontsize=ps.ORDINAL_LEGEND_TITLE_FONT * font_size / ps.ORDINAL_BASE_FONT,
    )

    if legend is not None:
        legend.get_title().set_color(TEXT_COLOR)
        for txt in legend.get_texts():
            txt.set_color(TEXT_COLOR)

    return legend


# ============================================================
# Main paper figure: own-phase responses
# ============================================================



# Figure 3c: highest-ranked unit per phase.
def plot_merged_figure3c(selected, all_summary, out_dir, font_size, formats,
                         line_width, marker_size, length_palette):
    set_paper_plot_style(font_size)
    keys = [(role, selected[role][0], role) for role in ROLES]
    lengths = collect_lengths_from_summary_dict(all_summary, keys)
    if not lengths:
        raise RuntimeError("No measured ordinal means available for Figure 3c")
    colours = build_length_color_mapping(lengths, palette_name=length_palette)
    fig = plt.figure(figsize=(38, 13.5))
    gs = fig.add_gridspec(2, 3, height_ratios=[0.25, 1],
                          hspace=0.50, wspace=0.32)
    legend_ax = fig.add_subplot(gs[0, :])
    draw_length_legend(legend_ax, colours, font_size)
    for i, (role, unit, _) in enumerate(keys):
        ax = fig.add_subplot(gs[1, i])
        rows = all_summary[(role, unit, role)]
        if not rows:
            raise RuntimeError(f"No measured means for {role}-unit {unit}")
        plot_length_curves(ax, rows, colours, line_width, marker_size)
        set_integer_xaxis(ax, get_max_length_from_summary(rows))
        ax.set_title(f"{role}-unit {unit}", color=ROLES_TO_COLOR[role], pad=14)
        ax.set_xlabel(f"Ordinal position ({role})", labelpad=10)
        if i == 0:
            ax.set_ylabel("Mean z-scored\nactivity", labelpad=12)
    fig.subplots_adjust(left=0.095, right=0.985, bottom=0.16, top=0.97)
    save_figure(fig, out_dir / "figure3c_one_neuron_per_phase", formats=formats)


# ============================================================
# Split appendix figures: 3 separate 3 x 3 grids
# ============================================================

def plot_cross_phase_grid_for_activity_group(
    activity_group: str,
    selected: Dict[str, List[int]],
    all_summary: Dict[Tuple[str, int, str], List[dict]],
    out_dir: Path,
    font_size: int,
    formats: Sequence[str],
    line_width: float,
    marker_size: float,
    show_titles: bool,
    length_palette: str,
):
    """
    Makes a 3 x 3 figure for one activity group.

    Rows:
        top units from that activity group.

    Columns:
        analysed generated phase A/B/C.
    """
    set_paper_plot_style(font_size)

    units = selected[activity_group]
    n_rows = len(units)
    n_cols = len(ROLES)

    fig = plt.figure(
        figsize=FIG4_FIGSIZE_SUPP,
        constrained_layout=False,
    )

    gs = fig.add_gridspec(
        nrows=n_rows + 1,
        ncols=n_cols,
        height_ratios=[1.0] * n_rows + [0.53],
        hspace=1.02,
        wspace=0.40,
    )

    axes = np.empty((n_rows, n_cols), dtype=object)

    for row_i in range(n_rows):
        for col_i in range(n_cols):
            axes[row_i, col_i] = fig.add_subplot(gs[row_i, col_i])

    cax = fig.add_subplot(gs[-1, :])

    keys = [
        (activity_group, unit, analysed_phase)
        for unit in units
        for analysed_phase in ROLES
    ]

    all_lengths = collect_lengths_from_summary_dict(
        all_summary=all_summary,
        keys=keys,
    )

    if len(all_lengths) == 0:
        raise RuntimeError(
            f"No summary rows available for {activity_group}-preferring plotting."
        )

    length_to_color = build_length_color_mapping(all_lengths, palette_name=length_palette)

    for row_i, unit in enumerate(units):
        for col_i, analysed_phase in enumerate(ROLES):
            ax = axes[row_i, col_i]

            summary_rows = all_summary.get(
                (activity_group, unit, analysed_phase),
                [],
            )

            if len(summary_rows) == 0:
                ax.axis("off")
                continue

            plot_length_curves(
                ax=ax,
                summary_rows=summary_rows,
                length_to_color=length_to_color,
                line_width=line_width,
                marker_size=marker_size,
            )

            max_len_panel = get_max_length_from_summary(summary_rows)
            set_integer_xaxis(ax, max_len_panel)

            if row_i == 0:
                if show_titles:
                    ax.set_title(
                        f"Generated {analysed_phase} sequence",
                        fontsize=ps.ORDINAL_TITLE_FONT * font_size / ps.ORDINAL_BASE_FONT,
                        pad=16,
                        fontweight="bold",
                        color=ROLES_TO_COLOR[analysed_phase],
                    )
                else:
                    ax.set_title(
                        f"{analysed_phase} sequence",
                        fontsize=ps.ORDINAL_TITLE_FONT * font_size / ps.ORDINAL_BASE_FONT,
                        pad=14,
                        color=ROLES_TO_COLOR[analysed_phase],
                    )

            if col_i == 0:
                ax.set_ylabel(
                    f"{activity_group}-unit {unit}\nMean z activity",
                    labelpad=12,
                )

            if row_i == n_rows - 1:
                ax.set_xlabel(
                    f"Ordinal position in {analysed_phase}",
                    labelpad=10,
                )

            ax.tick_params(
                axis="both",
                labelsize=ps.ORDINAL_TICK_FONT * font_size / ps.ORDINAL_BASE_FONT,
                width=1.85,
                length=7.5,
                colors=TEXT_COLOR,
            )

    fig.subplots_adjust(
        left=0.17,
        right=0.985,
        bottom=0.13,
        top=0.94,
    )

    draw_length_legend(
        cax=cax,
        length_to_color=length_to_color,
        font_size=font_size,
    )

    filename = f"supp_ordinal_position_cross_phase_{activity_group}_preferring_units"

    save_figure(
        fig,
        out_dir / filename,
        formats=formats,
    )


def plot_split_cross_phase_grids(
    selected: Dict[str, List[int]],
    all_summary: Dict[Tuple[str, int, str], List[dict]],
    out_dir: Path,
    font_size: int,
    formats: Sequence[str],
    line_width: float,
    marker_size: float,
    show_titles: bool,
    length_palette: str,
):
    for activity_group in ROLES:
        plot_cross_phase_grid_for_activity_group(
            activity_group=activity_group,
            selected=selected,
            all_summary=all_summary,
            out_dir=out_dir,
            font_size=font_size,
            formats=formats,
            line_width=line_width,
            marker_size=marker_size,
            show_titles=show_titles,
            length_palette=length_palette,
        )


# ============================================================
# Saving utilities
# ============================================================

def save_csv_rows(path: Path, rows: List[dict]):
    if len(rows) == 0:
        return

    path.parent.mkdir(parents=True, exist_ok=True)

    fieldnames = list(rows[0].keys())

    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()

        for row in rows:
            writer.writerow(row)

    print(f"Saved CSV: {path}")


# ============================================================
# Checkpoint helpers
# ============================================================

def parse_seed_from_path(path: Path):
    match = re.search(r"seed(\d+)", path.name)
    if match:
        return int(match.group(1))
    return None


def checkpoint_from_run_dir(run_dir: Path):
    candidates = [
        run_dir / "checkpoints" / "abc_rnn_final.pt",
        run_dir / "abc_rnn_final.pt",
    ]

    for candidate in candidates:
        if candidate.exists():
            return candidate

    raise FileNotFoundError(f"Could not find abc_rnn_final.pt inside {run_dir}")


def resolve_checkpoint_path(args):
    """
    Prefer an explicitly supplied --checkpoint.
    Otherwise find the run directory matching --example_seed inside --runs_glob.
    """
    if args.checkpoint is not None:
        return Path(args.checkpoint)

    run_dirs = sorted(
        Path(".").glob(args.runs_glob),
        key=lambda p: parse_seed_from_path(p) if parse_seed_from_path(p) is not None else 10**9,
    )

    if len(run_dirs) == 0:
        raise RuntimeError(f"No run directories found for glob: {args.runs_glob}")

    matches = [
        run_dir for run_dir in run_dirs
        if parse_seed_from_path(run_dir) == args.example_seed
    ]

    if len(matches) == 0:
        available = [
            parse_seed_from_path(run_dir)
            for run_dir in run_dirs
            if parse_seed_from_path(run_dir) is not None
        ]
        raise RuntimeError(
            f"Could not find seed {args.example_seed} in {args.runs_glob}. "
            f"Available seeds: {available}"
        )

    return checkpoint_from_run_dir(matches[0])


# ============================================================
# Main
# ============================================================

def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--checkpoint",
        type=str,
        default=None,
        help=(
            "Optional path to saved final checkpoint. "
            "If omitted, the script uses --runs_glob and --example_seed."
        ),
    )

    parser.add_argument(
        "--runs_glob",
        type=str,
        default="abc_rnn_runs/baseline_h100_seed*",
        help="Glob for seed run directories, used when --checkpoint is omitted.",
    )

    parser.add_argument(
        "--example_seed",
        type=int,
        default=0,
        help="Seed to analyse when --checkpoint is omitted.",
    )

    parser.add_argument(
        "--split",
        type=str,
        default="count_interpolation",
        choices=[
            "train",
            "count_interpolation",
            "compositional",
            "count_plus_compositional",
            "extrapolation",
            "extrapolation_plus_compositional",
            "all_in_range_counts",  # train + count interpolation (lengths 1..9)
            "all_counts",           # plus extrapolation (lengths 1..10)
        ],
        help=("Saved checkpoint split, or a pooled count-only set: "
              "all_in_range_counts (1..9), all_counts (1..10). "
              "Both keep only seen symbol combinations."),
    )

    parser.add_argument(
        "--top_k_per_role",
        type=int,
        default=3,
        help="Number of top A-preferring, B-preferring, and C-preferring units to plot.",
    )

    parser.add_argument(
        "--max_conditions",
        type=int,
        default=2000,
        help="Maximum number of conditions to sample. Use -1 for all.",
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=0,
        help="Random seed for condition sampling.",
    )

    parser.add_argument(
        "--device",
        type=str,
        default="cpu",
        help="Device. CPU is fine. Use cuda:0 or cuda:1 if desired.",
    )

    parser.add_argument(
        "--extra_steps",
        type=int,
        default=5,
        help="Extra free-rollout steps beyond true target length.",
    )

    parser.add_argument(
        "--include_incorrect",
        action="store_true",
        help=(
            "Include incorrect free rollouts. "
            "By default, only exact-correct rollouts are used."
        ),
    )

    parser.add_argument(
        "--font_size",
        type=int,
        default=FIG4_BASE_FONT,
        help="Base font size (default 50 pt, extremely large).",
    )

    parser.add_argument(
        "--line_width",
        type=float,
        default=5.5,
        help="Line width for mean ordinal-position curves.",
    )

    parser.add_argument(
        "--marker_size",
        type=float,
        default=12.0,
        help="Marker size for mean ordinal-position curves.",
    )

    parser.add_argument(
        "--formats",
        nargs="+",
        default=["pdf", "svg", "png"],
        help="Output formats.",
    )

    parser.add_argument(
        "--show_titles",
        action="store_true",
        help=(
            "Use fuller bold titles. Default uses shorter panel titles for paper layout."
        ),
    )

    parser.add_argument(
        "--length_palette",
        type=str,
        default="option1",
        choices=["option1", "option2", "option3"],
        help="Colour palette for generated phase lengths.",
    )

    parser.add_argument(
        "--out_dir",
        type=str,
        default=None,
        help="Optional output directory.",
    )

    args = parser.parse_args()

    device = torch.device(args.device)
    checkpoint_path = resolve_checkpoint_path(args)

    bundle = load_model_and_metadata(
        checkpoint_path=str(checkpoint_path),
        device=device,
    )

    model = bundle["model"]
    split_conditions = bundle["split_conditions"]

    if args.max_conditions == 0 or args.max_conditions < -1:
        raise ValueError("--max_conditions must be positive or -1 for all")
    if args.top_k_per_role < 1:
        raise ValueError("--top_k_per_role must be at least 1")
    max_conditions = None if args.max_conditions == -1 else args.max_conditions

    pool, condition_to_source, source_splits = get_analysis_conditions(
        split_conditions, args.split,
    )
    conditions = sample_conditions(
        pool,
        max_items=max_conditions,
        seed=args.seed,
    )

    correct_only = not args.include_incorrect

    print("\nRunning free rollouts")
    print("=" * 80)
    print(f"Split selection: {args.split}")
    print(f"Source splits: {', '.join(source_splits)}")
    print(f"Distinct available conditions: {len(pool)}")
    print(f"Sampled conditions: {len(conditions)}")
    print(f"Count values sampled (n,m,k pooled): {sorted(set(v for c in conditions for v in c[:3]))}")
    print(f"Correct-only: {correct_only}")

    rollouts, H_all, phase_all, summary, summary_rows = collect_rollouts(
        model=model,
        conditions=conditions,
        max_n=bundle["max_n"],
        max_m=bundle["max_m"],
        max_k=bundle["max_k"],
        device=device,
        extra_steps=args.extra_steps,
        correct_only=correct_only,
    )

    for row, condition in zip(summary_rows, conditions):
        if row["condition"] != str(condition):
            raise RuntimeError("Condition summary order mismatch")
        row["source_split"] = condition_to_source[tuple(condition)]

    print("\nFree-rollout summary")
    print("=" * 80)
    for key, value in summary.items():
        print(f"{key}: {value}")

    print(f"\nHidden states collected: {H_all.shape}")

    metrics = compute_phase_activity_metrics(
        H=H_all,
        phases=phase_all,
    )

    selected, selected_rows = select_top_phase_preferring_units(
        metrics=metrics,
        top_k_per_role=args.top_k_per_role,
    )

    print("\nSelected phase-preferring units")
    print("=" * 80)
    for row in selected_rows:
        role = row["activity_group"]
        contrast_val = row[f"contrast_{role}"]

        print(
            f"{role}-preferring rank {row['rank']}: "
            f"unit {row['unit']} | "
            f"contrast={contrast_val:.3f}"
        )

    if args.out_dir is None:
        ckpt_path = checkpoint_path
        base_dir = ckpt_path.parent.parent
        suffix = "correct_only" if correct_only else "all_rollouts"

        out_dir = base_dir / (
            f"paper_ordinal_position_zactivity_"
            f"{args.split}_top{args.top_k_per_role}_{suffix}_{args.length_palette}"
        )
    else:
        out_dir = Path(args.out_dir)

    out_dir.mkdir(parents=True, exist_ok=True)

    save_csv_rows(
        out_dir / "free_rollout_condition_summary.csv",
        summary_rows,
    )

    save_csv_rows(
        out_dir / "selected_phase_preferring_units.csv",
        selected_rows,
    )

    all_point_rows = []
    all_summary_rows = []

    # key = (activity_group, unit, analysed_phase)
    all_summary = {}

    print("\nCollecting ordinal-position activity")
    print("=" * 80)

    for activity_group in ROLES:
        for unit in selected[activity_group]:
            for analysed_phase in ROLES:
                point_rows = collect_ordinal_points_for_unit_phase(
                    rollouts=rollouts,
                    unit=unit,
                    phase_name=analysed_phase,
                    unit_mean=float(metrics["unit_mean"][unit]),
                    unit_std=float(metrics["unit_std"][unit]),
                )

                summary_phase_rows = summarize_ordinal_points(point_rows)

                key = (activity_group, unit, analysed_phase)
                all_summary[key] = summary_phase_rows

                for row in point_rows:
                    row["activity_group"] = activity_group
                    row["analysed_phase"] = analysed_phase

                for row in summary_phase_rows:
                    row["activity_group"] = activity_group
                    row["analysed_phase"] = analysed_phase
                    row["unit"] = unit

                all_point_rows.extend(point_rows)
                all_summary_rows.extend(summary_phase_rows)

    save_csv_rows(
        out_dir / "ordinal_raw_points.csv",
        all_point_rows,
    )

    save_csv_rows(
        out_dir / "ordinal_tuning_summary.csv",
        all_summary_rows,
    )

    checkpoint_hash = hashlib.sha256(checkpoint_path.read_bytes()).hexdigest()
    settings = {
        "checkpoint_sha256": checkpoint_hash,
        "checkpoint": str(checkpoint_path),
        "example_seed": args.example_seed,
        "split": args.split,
        "source_splits": list(source_splits),
        "pooled_condition_count": len(pool),
        "sampled_condition_count": len(conditions),
        "sampled_instructed_count_values": sorted(set(v for c in conditions for v in c[:3])),
        "count_combinations_come_only_from_checkpoint": True,
        "top_k_per_role": args.top_k_per_role,
        "max_conditions": args.max_conditions,
        "seed": args.seed,
        "extra_steps": args.extra_steps,
        "include_incorrect": args.include_incorrect,
        "correct_only": correct_only,
        "font_size": args.font_size,
        "line_width": args.line_width,
        "marker_size": args.marker_size,
        "length_palette": args.length_palette,
        "palette_hex_values": list(LENGTH_PALETTES[args.length_palette]),
        "displayed_statistic": "observed mean z-scored activity only",
        "error_bars_or_shading": False,
        "smoothing": False,

        "roles": ROLES,
        "summary": summary,
        "large_9_by_3_appendix_split_into_three_3_by_3_figures": True,
        "main_figure_xlabel_on_all_rows": True,
        "discrete_length_legend_no_gradient": True,
        "zscore_baseline": "A/B/C timesteps only; STOP excluded",
        "line_colour_encodes": "generated phase length (not A/B/C identity)",
        "unit_selection": "contrast rank restricted to each unit's assigned preferred phase",
        "summary_unit": "pooled eligible condition-rollouts within generated phase length and ordinal position",
        "displayed_statistic": "mean z-scored activity (no SD or SEM)",
    }

    with (out_dir / "ordinal_position_beautiful_settings.json").open("w") as f:
        json.dump(settings, f, indent=2)

    print("\nMaking paper figures")
    print("=" * 80)

    print(f"\nLength palette: {args.length_palette} -> {out_dir}")
    plot_merged_figure3c(selected, all_summary, out_dir, args.font_size,
                         args.formats, args.line_width, args.marker_size,
                         args.length_palette)
    plot_split_cross_phase_grids(
        selected=selected,
        all_summary=all_summary,
        out_dir=out_dir,
        font_size=args.font_size,
        formats=args.formats,
        line_width=args.line_width,
        marker_size=args.marker_size,
        show_titles=args.show_titles,
        length_palette=args.length_palette,
    )

    print("\nDone. Measured activity CSVs and figures:", out_dir)


if __name__ == "__main__":
    main()
