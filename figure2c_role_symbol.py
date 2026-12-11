#!/usr/bin/env python3
"""Role and symbol geometry (Figure 2c and supplementary projections).

Collects free rollouts from a trained ABC checkpoint, using checkpoint split
metadata to distinguish seen and held-out symbol combinations. By default,
retains exact-correct trials and matches count triples across symbol sets.
Fits shared PCA to ABC activity, excluding STOP. The main display uses eight
symbol combinations; the expanded centroid analysis uses twelve. Centroids
are computed from all retained points; subsampling applies only to scatter
plots. Lines joining centroids are guides, not time-resolved trajectories.
Exports selected conditions, sample sizes, PCA and centroid statistics."""

from __future__ import annotations

import argparse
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
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
from matplotlib.ticker import FormatStrFormatter
import hashlib
import paper_plot_style as ps
import numpy as np
import torch
import torch.nn as nn
from sklearn.decomposition import PCA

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
PHASES = ["A", "B", "C"]

NUM_A_FILLERS = 4
NUM_B_FILLERS = 4
NUM_C_FILLERS = 4
INPUT_SIZE = 3 + NUM_A_FILLERS + NUM_B_FILLERS + NUM_C_FILLERS
VOCAB_SIZE = 13

Condition = Tuple[int, int, int, int, int, int]
FillerTriple = Tuple[int, int, int]

TOKEN_NAMES = {
    A1: "A1", A2: "A2", A3: "A3", A4: "A4",
    B1: "B1", B2: "B2", B3: "B3", B4: "B4",
    C1: "C1", C2: "C2", C3: "C3", C4: "C4",
    STOP: "STOP",
}

# ============================================================

# ============================================================

TEXT_COLOR = ps.INK
AXIS_COLOR = ps.GRAY
GRID_COLOR = ps.GRID
MARKER_EDGE_COLOR = ps.GRAY
LINE_COLOR = ps.GRAY


PHASE_COLORS = {"A": ps.A_COLOR, "B": ps.B_COLOR, "C": ps.C_COLOR}

FILLER_MARKERS = ["o", "s", "^", "D", "P", "X", "v", "<", ">", "*", "h", "8"]

def tex_filler_label(label: str) -> str:
    """Compact math labels: A1/B2/C3 becomes A_1 B_2 C_3, without separators."""
    parts = re.findall(r"([ABC])(\d+)", label)
    if len(parts) == 3:
        return "$" + r"\,".join(f"{role}_{{{number}}}" for role, number in parts) + "$"
    return label

def set_paper_style(font_size: int):
    """Configure plotting parameters."""
    ps.apply_style()
    mpl.rcParams.update({
        "font.size": font_size,
        "axes.titlesize": font_size * 1.10,
        "axes.labelsize": font_size * 1.06,
        "xtick.labelsize": font_size * 0.96,
        "ytick.labelsize": font_size * 0.96,
        "legend.fontsize": font_size * 0.96,
        "axes.labelcolor": TEXT_COLOR,
        "axes.edgecolor": AXIS_COLOR,
        "text.color": TEXT_COLOR,
        "xtick.color": TEXT_COLOR,
        "ytick.color": TEXT_COLOR,
        "axes.linewidth": 1.9,
        "xtick.major.size": 7.0,
        "ytick.major.size": 7.0,
        "xtick.major.width": 1.7,
        "ytick.major.width": 1.7,
        "axes.grid": False,
        "svg.fonttype": "none",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        # Fix the minus-sign glyph appearing as ! in SVG editors.
        "axes.unicode_minus": False,
        "axes.formatter.use_mathtext": True,
        # Figures are intentionally large; 115 dpi yields 500-700+ dpi
        # when reduced to manuscript width, without extreme memory use.
        "savefig.dpi": 115,
    })

def prettify_axis(ax, square: bool = True):
    for side in ["left", "bottom"]:
        ax.spines[side].set_color(AXIS_COLOR)
        ax.spines[side].set_linewidth(1.8)
    ax.set_axisbelow(True)
    ax.grid(False)
    ax.xaxis.set_major_formatter(FormatStrFormatter("%g"))
    ax.yaxis.set_major_formatter(FormatStrFormatter("%g"))
    if square:
        try:
            ax.set_box_aspect(1)
        except Exception:
            pass

def save_figure(fig, path_without_ext: Path, formats: Sequence[str]):
    path_without_ext.parent.mkdir(parents=True, exist_ok=True)
    for ext in formats:
        fig.savefig(
            str(path_without_ext) + f".{ext}",
            bbox_inches="tight",
            pad_inches=0.08,
        )
    plt.close(fig)

# ============================================================
# Model and checkpoint loading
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

def safe_torch_load(path: str | Path, device: torch.device):
    try:
        return torch.load(path, map_location=device, weights_only=False)
    except TypeError:
        return torch.load(path, map_location=device)

def get_state_dict(ckpt: dict):
    if "model_state_dict" in ckpt:
        return ckpt["model_state_dict"]
    if "state_dict" in ckpt:
        return ckpt["state_dict"]
    raise KeyError("Checkpoint must contain 'model_state_dict' or 'state_dict'.")

def get_config_value(ckpt: dict, key: str, default):
    config = ckpt.get("config", {})
    return config.get(key, ckpt.get(key, default))

def load_checkpoint(checkpoint_path: str | Path, device: torch.device):
    ckpt = safe_torch_load(checkpoint_path, device)
    state = get_state_dict(ckpt)

    input_size = state["rnn.weight_ih_l0"].shape[1]
    hidden_size = state["rnn.weight_hh_l0"].shape[1]
    output_size = state["fc.weight"].shape[0]

    model = VanillaRNN(input_size, hidden_size, output_size).to(device)
    model.load_state_dict(state)
    model.eval()

    metadata = {
        "max_n": int(get_config_value(ckpt, "max_n", 10)),
        "max_m": int(get_config_value(ckpt, "max_m", 10)),
        "max_k": int(get_config_value(ckpt, "max_k", 10)),
        "hidden_size": hidden_size,
        "config": ckpt.get("config", {}),
        "split_conditions": {
            key: [tuple(map(int, cond)) for cond in conditions]
            for key, conditions in ckpt.get("split_conditions", {}).items()
        },
    }

    # Recover split membership from the checkpoint.
    split_conditions = metadata["split_conditions"]
    if not split_conditions:
        raise RuntimeError("Checkpoint lacks split_conditions; cannot audit real saved conditions.")
    metadata["known_conditions"] = set().union(*(set(v) for v in split_conditions.values()))
    metadata["seen_fillers"] = {
        tuple(c[3:]) for c in split_conditions.get("train", [])
    }
    metadata["heldout_fillers"] = {
        tuple(c[3:]) for c in split_conditions.get("compositional", [])
    }
    if not metadata["seen_fillers"] or not metadata["heldout_fillers"]:
        raise RuntimeError("Checkpoint needs train and compositional split lists to verify filler status.")
    metadata["source_by_condition"] = {}
    for split_name, conditions in split_conditions.items():
        for cond in conditions:
            if cond in metadata["source_by_condition"]:
                raise ValueError(f"Condition {cond} belongs to multiple saved splits")
            metadata["source_by_condition"][cond] = split_name

    print("\nLoaded checkpoint")
    print("=" * 80)
    print(f"Checkpoint:  {checkpoint_path}")
    print(f"Device:      {device}")
    print(f"Hidden size: {hidden_size}")
    print(f"max_n={metadata['max_n']}, max_m={metadata['max_m']}, max_k={metadata['max_k']}")

    return model, metadata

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
    if args.checkpoint is not None:
        return Path(args.checkpoint)

    run_dirs = sorted(
        Path(".").glob(args.runs_glob),
        key=lambda p: parse_seed_from_path(p) if parse_seed_from_path(p) is not None else 10**9,
    )
    if len(run_dirs) == 0:
        raise RuntimeError(f"No run directories found for glob: {args.runs_glob}")

    matches = [p for p in run_dirs if parse_seed_from_path(p) == args.example_seed]
    if len(matches) == 0:
        available = [parse_seed_from_path(p) for p in run_dirs if parse_seed_from_path(p) is not None]
        raise RuntimeError(f"Could not find seed {args.example_seed}. Available seeds: {available}")

    return checkpoint_from_run_dir(matches[0])

# ============================================================
# Task reconstruction and rollout
# ============================================================

def make_example_from_condition(condition: Condition, max_n: int, max_m: int, max_k: int):
    n, m, k, a_id, b_id, c_id = condition

    instr = torch.zeros(INPUT_SIZE, dtype=torch.float32)
    instr[0] = n / max_n
    instr[1] = m / max_m
    instr[2] = k / max_k

    a_offset = 3
    b_offset = 3 + NUM_A_FILLERS
    c_offset = 3 + NUM_A_FILLERS + NUM_B_FILLERS
    instr[a_offset + a_id] = 1.0
    instr[b_offset + b_id] = 1.0
    instr[c_offset + c_id] = 1.0

    target = torch.tensor(
        [A_TOKENS[a_id]] * n + [B_TOKENS[b_id]] * m + [C_TOKENS[c_id]] * k + [STOP],
        dtype=torch.long,
    )
    return instr, target

def target_phase_at_t(t: int, n: int, m: int, k: int) -> str:
    if t < n:
        return "A"
    if t < n + m:
        return "B"
    if t < n + m + k:
        return "C"
    return "STOP"

def filler_label(filler: FillerTriple) -> str:
    a, b, c = filler
    return f"A{a + 1}/B{b + 1}/C{c + 1}"

def condition_label(condition: Condition) -> str:
    n, m, k, a, b, c = condition
    return f"n={n},m={m},k={k},A{a + 1}/B{b + 1}/C{c + 1}"

def pretty_sequence(seq: Sequence[int]) -> str:
    return " ".join(TOKEN_NAMES.get(int(tok), str(int(tok))) for tok in seq)

def parse_filler_sets(items: Sequence[str]) -> List[FillerTriple]:
    out = []
    for item in items:
        a, b, c = item.split(",")
        out.append((int(a) - 1, int(b) - 1, int(c) - 1))
    return out

def build_conditions_for_filler(
    filler: FillerTriple,
    count_values: Sequence[int],
    max_n: int,
    max_m: int,
    max_k: int,
    max_conditions: int,
    seed: int,
):
    conditions = []
    for n in count_values:
        for m in count_values:
            for k in count_values:
                if 1 <= n <= max_n and 1 <= m <= max_m and 1 <= k <= max_k:
                    conditions.append((n, m, k, filler[0], filler[1], filler[2]))

    if max_conditions > 0 and len(conditions) > max_conditions:
        rng = random.Random(seed)
        conditions = rng.sample(conditions, max_conditions)

    return sorted(conditions)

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
    hidden_states = []
    pred_tokens = []

    for _ in range(max_steps):
        out, h = model.rnn(x_step, h)
        hidden = out[:, 0, :]
        logits = model.fc(hidden)
        token = int(logits.argmax(dim=-1).item())

        hidden_states.append(hidden.squeeze(0).detach().cpu().numpy())
        pred_tokens.append(token)

        if token == STOP:
            break

    return {
        "hidden": np.stack(hidden_states, axis=0),
        "pred_tokens": pred_tokens,
        "target_tokens": target_list,
        "exact": pred_tokens == target_list,
    }

@torch.no_grad()
def forced_rollout_one_condition(
    model: nn.Module,
    condition: Condition,
    max_n: int,
    max_m: int,
    max_k: int,
    device: torch.device,
):
    """
    Runs exactly for the target sequence length. Useful if you want teacher-length
    hidden trajectories even when free rollout does not stop correctly.
    """
    instr, target = make_example_from_condition(condition, max_n, max_m, max_k)
    T = int(target.numel())
    x = instr.to(device).view(1, 1, -1).repeat(1, T, 1)
    out, _ = model.rnn(x)
    logits = model.fc(out)
    pred_tokens = logits.argmax(dim=-1).squeeze(0).detach().cpu().tolist()
    target_tokens = target.cpu().tolist()

    return {
        "hidden": out.squeeze(0).detach().cpu().numpy(),
        "pred_tokens": pred_tokens,
        "target_tokens": target_tokens,
        "exact": pred_tokens == target_tokens,
    }

def collect_hidden_points(
    model: nn.Module,
    metadata: dict,
    filler_sets: Sequence[FillerTriple],
    count_values: Sequence[int],
    rollout_mode: str,
    exact_only: bool,
    max_conditions_per_filler: int,
    extra_steps: int,
    seed: int,
    device: torch.device,
    group_name: str,
    set_number_offset: int,
):
    H_list = []
    rows = []
    skipped = []

    for set_idx, filler in enumerate(filler_sets):
        display_set_number = set_number_offset + set_idx
        conditions = build_conditions_for_filler(
            filler=filler,
            count_values=count_values,
            max_n=metadata["max_n"],
            max_m=metadata["max_m"],
            max_k=metadata["max_k"],
            max_conditions=max_conditions_per_filler,
            seed=seed + set_idx,
        )


        unknown_conditions = [c for c in conditions if c not in metadata["known_conditions"]]
        if unknown_conditions:
            raise ValueError(
                f"Selected conditions absent from the checkpoint (example: {unknown_conditions[0]})."
            )
        status = (
            "seen" if filler in metadata["seen_fillers"]
            else "held-out" if filler in metadata["heldout_fillers"]
            else "unknown"
        )
        if status == "unknown":
            raise ValueError(f"Filler triple {filler} not classified by checkpoint splits")

        print(
            f"{group_name} | Set {display_set_number}: "
            f"{filler_label(filler):12s}: {len(conditions)} count conditions"
        )

        for condition in conditions:
            n, m, k, a_id, b_id, c_id = condition

            if rollout_mode == "free":
                rollout = free_rollout_one_condition(
                    model=model,
                    condition=condition,
                    max_n=metadata["max_n"],
                    max_m=metadata["max_m"],
                    max_k=metadata["max_k"],
                    device=device,
                    extra_steps=extra_steps,
                )
            elif rollout_mode == "forced":
                rollout = forced_rollout_one_condition(
                    model=model,
                    condition=condition,
                    max_n=metadata["max_n"],
                    max_m=metadata["max_m"],
                    max_k=metadata["max_k"],
                    device=device,
                )
            else:
                raise ValueError(f"Unknown rollout mode: {rollout_mode}")

            if exact_only and not rollout["exact"]:
                skipped.append({
                    "group": group_name,
                    "display_set_number": display_set_number,
                    "condition": condition_label(condition),
                    "filler": filler_label(filler),
                    "pred": pretty_sequence(rollout["pred_tokens"]),
                    "target": pretty_sequence(rollout["target_tokens"]),
                    "reason": "not_exact",
                })
                continue

            H = rollout["hidden"]
            for t in range(H.shape[0]):
                phase = target_phase_at_t(t, n, m, k)
                if phase not in PHASES:
                    continue

                active_filler_id = {"A": a_id, "B": b_id, "C": c_id}[phase]
                H_list.append(H[t])
                rows.append({
                    "group": group_name,
                    "filler_status": status,
                    "source_split": metadata["source_by_condition"][condition],
                    "set_idx": set_idx,
                    "display_set_number": display_set_number,
                    "set_label": filler_label(filler),
                    "condition_label": condition_label(condition),
                    "n": n,
                    "m": m,
                    "k": k,
                    "t": t,
                    "phase": phase,
                    "active_filler_id": active_filler_id,
                    "active_filler_label": f"{phase}{active_filler_id + 1}",
                    "a_id": a_id,
                    "b_id": b_id,
                    "c_id": c_id,
                    "exact": bool(rollout["exact"]),
                })

    if len(H_list) == 0:
        raise RuntimeError(f"No hidden points collected for group {group_name}.")

    return np.stack(H_list, axis=0), rows, skipped

# ============================================================
# PCA and summaries
# ============================================================

def fit_pca(H: np.ndarray, n_components: int = 4):
    pca = PCA(n_components=n_components)
    Z = pca.fit_transform(H)
    return pca, Z

def axis_label(pca: PCA, pc: int):
    return f"PC{pc + 1} ({pca.explained_variance_ratio_[pc]:.0%})"

def get_limits(Z: np.ndarray, pcx: int, pcy: int, pad_frac: float = 0.08):
    x = Z[:, pcx]
    y = Z[:, pcy]
    xmin, xmax = float(np.nanmin(x)), float(np.nanmax(x))
    ymin, ymax = float(np.nanmin(y)), float(np.nanmax(y))
    xpad = (xmax - xmin) * pad_frac if xmax > xmin else 1.0
    ypad = (ymax - ymin) * pad_frac if ymax > ymin else 1.0
    return (xmin - xpad, xmax + xpad), (ymin - ypad, ymax + ypad)

def subsample(indices: np.ndarray, max_points: int, seed: int):
    if max_points <= 0 or len(indices) <= max_points:
        return indices
    rng = np.random.default_rng(seed)
    return rng.choice(indices, size=max_points, replace=False)

def centroid_table(Z: np.ndarray, rows: List[dict], n_pcs: int):
    out = []
    phases = np.array([r["phase"] for r in rows])
    display_sets = np.array([r["display_set_number"] for r in rows])
    groups = np.array([r["group"] for r in rows])

    for group_name in sorted(set(groups)):
        for display_set in sorted(set(display_sets[groups == group_name])):
            for phase in PHASES:
                idx = np.where((groups == group_name) & (display_sets == display_set) & (phases == phase))[0]
                if len(idx) == 0:
                    continue
                first = rows[int(idx[0])]
                row = {
                    "group": group_name,
                    "filler_status": first["filler_status"],
                    "display_set_number": int(display_set),
                    "set_label": first["set_label"],
                    "phase": phase,
                    "num_points": int(len(idx)),
                }
                for pc in range(n_pcs):
                    row[f"PC{pc + 1}"] = float(Z[idx, pc].mean())
                out.append(row)
    return out

def eta_squared(values: np.ndarray, labels: Sequence[str]):
    values = np.asarray(values, dtype=float)
    labels = np.asarray(labels)
    mask = np.isfinite(values)
    values = values[mask]
    labels = labels[mask]
    if len(values) < 2:
        return np.nan
    grand = values.mean()
    ss_total = np.sum((values - grand) ** 2)
    if ss_total <= 1e-12:
        return 0.0
    ss_between = 0.0
    for lab in np.unique(labels):
        y = values[labels == lab]
        ss_between += len(y) * (y.mean() - grand) ** 2
    return float(ss_between / ss_total)

def pc_variance_partition(Z: np.ndarray, rows: List[dict]):
    phases = np.array([r["phase"] for r in rows])
    set_labels = np.array([r["set_label"] for r in rows])
    active_token = np.array([r["active_filler_label"] for r in rows])
    active_filler_id = np.array([str(r["active_filler_id"] + 1) for r in rows])

    out = []
    for pc in range(Z.shape[1]):
        out.append({
            "PC": f"PC{pc + 1}",
            "explained_by_role_phase_eta2": eta_squared(Z[:, pc], phases),
            "explained_by_filler_set_eta2": eta_squared(Z[:, pc], set_labels),
            "explained_by_active_token_eta2": eta_squared(Z[:, pc], active_token),
            "explained_by_local_filler_id_eta2": eta_squared(Z[:, pc], active_filler_id),
        })
    return out

# ============================================================
# Plot helpers
# ============================================================

def phase_legend_handles(include_centroid: bool = True):
    handles = [
        Line2D(
            [0], [0],
            marker="o", linestyle="None",
            markerfacecolor=PHASE_COLORS[p], markeredgecolor=MARKER_EDGE_COLOR,
            markeredgewidth=0.8,
            markersize=19,
            label=f"{p} phase",
        )
        for p in PHASES
    ]
    if include_centroid:
        handles.append(
            Line2D(
                [0], [0],
                marker="X", linestyle="None",
                markerfacecolor="white", markeredgecolor=MARKER_EDGE_COLOR,
                markeredgewidth=1.4, markersize=19,
                label="centroid",
            )
        )
    return handles

def filler_marker_handles(centroids: List[dict], include_paths: bool = True):
    handles = []
    if include_paths:
        handles.extend([
            Line2D([0], [0], color=LINE_COLOR, linestyle="-", linewidth=2.0, label="diagonal: connected phase centroids"),
            Line2D([0], [0], color=LINE_COLOR, linestyle="--", linewidth=2.0, label="mixed: connected phase centroids"),
        ])

    seen = set()
    for row in sorted(centroids, key=lambda r: r["display_set_number"]):
        display_set = row["display_set_number"]
        if display_set in seen:
            continue
        seen.add(display_set)
        marker = FILLER_MARKERS[(display_set - 1) % len(FILLER_MARKERS)]
        handles.append(
            Line2D(
                [0], [0],
                marker=marker, linestyle="None",
                markerfacecolor="white",
                markeredgecolor=MARKER_EDGE_COLOR,
                markeredgewidth=1.4,
                markersize=19,
                label=(tex_filler_label(row['set_label'])
                       + (" (held out)" if row.get("filler_status") == "held-out" else "")),
            )
        )
    return handles

def save_csv(path: Path, rows: List[dict]):
    if len(rows) == 0:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(f"Saved CSV: {path}")

def save_points_csv(path: Path, Z: np.ndarray, rows: List[dict], max_rows: int, seed: int):
    idxs = np.arange(len(rows))
    if max_rows > 0 and len(idxs) > max_rows:
        rng = np.random.default_rng(seed)
        idxs = rng.choice(idxs, size=max_rows, replace=False)

    out = []
    for idx in idxs:
        r = rows[int(idx)].copy()
        for pc in range(Z.shape[1]):
            r[f"PC{pc + 1}"] = float(Z[int(idx), pc])
        out.append(r)
    save_csv(path, out)

# ============================================================

# ============================================================

def plot_blob_grid_into_axes(
    axes,
    Z: np.ndarray,
    rows: List[dict],
    pca: PCA,
    pcx: int,
    pcy: int,
    max_points_per_phase_per_panel: int,
    seed: int,
    point_size: float,
    alpha: float,
    show_titles: bool = True,
    vector_points: bool = False,
):
    xlim, ylim = get_limits(Z, pcx, pcy)

    display_sets = np.array([r["display_set_number"] for r in rows])
    phases = np.array([r["phase"] for r in rows])
    unique_sets = sorted(set(display_sets))

    for panel_i, display_set in enumerate(unique_sets):
        ax = axes.flat[panel_i]
        rows_this = [r for r in rows if r["display_set_number"] == display_set]
        set_label = rows_this[0]["set_label"]

        for phase_i, phase in enumerate(PHASES):
            idx = np.where((display_sets == display_set) & (phases == phase))[0]
            if len(idx) == 0:
                continue
            idx_plot = subsample(
                idx,
                max_points=max_points_per_phase_per_panel,
                seed=seed + 1000 * int(display_set) + 100 * phase_i,
            )

            ax.scatter(
                Z[idx_plot, pcx],
                Z[idx_plot, pcy],
                s=point_size,
                alpha=alpha,
                color=PHASE_COLORS[phase],
                edgecolors="none",
                rasterized=not vector_points,
            )

            # Phase centroid inside this filler-set panel.
            cx = float(Z[idx, pcx].mean())
            cy = float(Z[idx, pcy].mean())
            ax.scatter(
                cx, cy,
                marker="X",
                s=240,
                color=PHASE_COLORS[phase],
                edgecolor=MARKER_EDGE_COLOR,
                linewidth=1.0,
                zorder=5,
            )

        if show_titles:
            status = rows_this[0]["filler_status"]
            status_note = " [held out]" if status == "held-out" else ""
            ax.set_title(f"{tex_filler_label(set_label)}{status_note}",
                         fontsize=mpl.rcParams["axes.titlesize"], pad=24, fontweight="normal")

        ax.set_xlim(*xlim)
        ax.set_ylim(*ylim)
        # All eight panels use the SAME axis limits. One labelled panel is enough
        # to communicate the scale, without repeated PC labels and tick numbers.
        reference_panel = ((len(unique_sets) - 1) // axes.shape[1]) * axes.shape[1]
        is_scale_reference = (panel_i == reference_panel)  # leftmost panel in last used row
        if is_scale_reference:
            ax.set_xlabel(axis_label(pca, pcx), fontsize=mpl.rcParams["axes.labelsize"])
            ax.set_ylabel(axis_label(pca, pcy), fontsize=mpl.rcParams["axes.labelsize"])
            ax.tick_params(axis="both", labelsize=mpl.rcParams["xtick.labelsize"],
                           width=1.7, length=7.0, bottom=True, left=True,
                           labelbottom=True, labelleft=True)
        else:
            ax.set_xlabel("")
            ax.set_ylabel("")
            ax.tick_params(axis="both", bottom=False, left=False,
                           labelbottom=False, labelleft=False)
        prettify_axis(ax, square=True)

    # Hide empty axes if any.
    for j in range(len(unique_sets), axes.size):
        axes.flat[j].axis("off")

def plot_centroid_overlay_into_axis(
    ax,
    centroids: List[dict],
    pca: PCA,
    pcx: int,
    pcy: int,
    connect_centroids: bool,
    centroid_size: float,
):
    phase_order = {"A": 0, "B": 1, "C": 2}
    display_sets = sorted(set(r["display_set_number"] for r in centroids))

    # limits from centroids with padding
    xs_all = np.array([r[f"PC{pcx + 1}"] for r in centroids], dtype=float)
    ys_all = np.array([r[f"PC{pcy + 1}"] for r in centroids], dtype=float)
    xpad = (xs_all.max() - xs_all.min()) * 0.15 if xs_all.max() > xs_all.min() else 1.0
    ypad = (ys_all.max() - ys_all.min()) * 0.15 if ys_all.max() > ys_all.min() else 1.0

    for display_set in display_sets:
        rows_s = [r for r in centroids if r["display_set_number"] == display_set]
        rows_s = sorted(rows_s, key=lambda r: phase_order[r["phase"]])
        if len(rows_s) == 0:
            continue

        marker = FILLER_MARKERS[(display_set - 1) % len(FILLER_MARKERS)]
        linestyle = "-" if rows_s[0]["group"] == "diagonal_fillers" else "--"
        xs = [r[f"PC{pcx + 1}"] for r in rows_s]
        ys = [r[f"PC{pcy + 1}"] for r in rows_s]

        if connect_centroids and len(xs) > 1:
            ax.plot(
                xs, ys,
                color=LINE_COLOR,
                alpha=0.48,
                linewidth=3.2,
                linestyle=linestyle,
                zorder=1,
            )

        for r in rows_s:
            ax.scatter(
                r[f"PC{pcx + 1}"],
                r[f"PC{pcy + 1}"],
                s=centroid_size,
                marker=marker,
                color=PHASE_COLORS[r["phase"]],
                edgecolor=MARKER_EDGE_COLOR,
                linewidth=1.3,
                zorder=4,
            )

    ax.set_xlim(xs_all.min() - xpad, xs_all.max() + xpad)
    ax.set_ylim(ys_all.min() - ypad, ys_all.max() + ypad)
    ax.set_xlabel(axis_label(pca, pcx), fontsize=mpl.rcParams["axes.labelsize"])
    ax.set_ylabel(axis_label(pca, pcy), fontsize=mpl.rcParams["axes.labelsize"])
    ax.tick_params(axis="both", labelsize=mpl.rcParams["xtick.labelsize"], width=1.7, length=7.0)
    prettify_axis(ax, square=True)


def plot_blob_grid_only(
    Z: np.ndarray,
    rows: List[dict],
    pca: PCA,
    pcx: int,
    pcy: int,
    out_dir: Path,
    name: str,
    args,
):
    set_paper_style(args.font_size)
    fig, axes = plt.subplots(2, 4, figsize=(33.0, 19.0), sharex=True, sharey=True)
    plot_blob_grid_into_axes(
        axes=axes,
        Z=Z,
        rows=rows,
        pca=pca,
        pcx=pcx,
        pcy=pcy,
        max_points_per_phase_per_panel=args.max_points_per_phase_per_panel,
        seed=args.seed,
        point_size=args.point_size,
        alpha=args.alpha,
        show_titles=not args.hide_subplot_titles,
        vector_points=args.vector_points,
    )
    fig.legend(
        handles=phase_legend_handles(include_centroid=True),
        frameon=False,
        loc="lower center",
        ncol=4,
        bbox_to_anchor=(0.5, -0.015),
        fontsize=args.legend_font_size,
    )
    fig.subplots_adjust(left=0.075, right=0.985, bottom=0.15, top=0.88, hspace=0.78, wspace=0.57)
    save_figure(fig, out_dir / name, args.formats)

def plot_centroid_overlay_only(
    centroids: List[dict],
    pca: PCA,
    pcx: int,
    pcy: int,
    out_dir: Path,
    name: str,
    args,
):
    set_paper_style(args.font_size)
    fig, (ax, ax_leg) = plt.subplots(1, 2, figsize=(32.0, 17.5), gridspec_kw={"width_ratios": [1.16, 1.0]})
    plot_centroid_overlay_into_axis(
        ax=ax,
        centroids=centroids,
        pca=pca,
        pcx=pcx,
        pcy=pcy,
        connect_centroids=not args.no_connect_centroids,
        centroid_size=args.centroid_size,
    )
    ax_leg.axis("off")
    handles = phase_legend_handles(include_centroid=False) + filler_marker_handles(centroids, include_paths=True)
    ax_leg.legend(
        handles=handles,
        frameon=False,
        loc="center left",
        fontsize=args.legend_font_size,
        borderaxespad=0.0,
        handletextpad=0.65,
        labelspacing=0.75,
    )
    fig.subplots_adjust(left=0.09, right=0.985, bottom=0.17, top=0.93, wspace=0.13)
    save_figure(fig, out_dir / name, args.formats)


# ============================================================
# Overlay projected states across symbol combinations.
# ============================================================







# ============================================================
# Phase centroids across symbol combinations.
# ============================================================

def _filter_to_shared_successful_counts(H, rows, match=True):
    """Keep identical successful count triples across symbol combinations."""
    if not match:
        return H, rows, None
    by_set = {}
    for r in rows:
        by_set.setdefault(int(r["display_set_number"]), set()).add(
            (int(r["n"]), int(r["m"]), int(r["k"])))
    if not by_set:
        raise RuntimeError("No hidden states available for expanded centroid PCA.")
    intersection = set.intersection(*by_set.values())
    if not intersection:
        raise RuntimeError(
            "Expanded centroid comparison has no count triples correct for EVERY filler set. "
            "Try fewer --extra_centroid_filler_sets or use --many_allow_unmatched_counts "
            "(but note the count-distribution confound)."
        )
    keep = np.fromiter(
        ((int(r["n"]), int(r["m"]), int(r["k"])) in intersection for r in rows),
        dtype=bool, count=len(rows)
    )
    return H[keep], [r for r, use in zip(rows, keep) if use], intersection


def plot_many_phase_centroids(centroids, pca, pcx, pcy, out_dir, name, args):
    """Plot phase centroids. Joining lines connect phase means, not time-resolved trajectories."""
    set_paper_style(args.font_size)
    ordered = sorted({int(r["display_set_number"]) for r in centroids})
    n = len(ordered)


    big_font = args.many_centroid_font_size
    legend_font = args.many_centroid_legend_font_size
    tick_font = args.many_centroid_tick_font_size
    marker_size = args.many_centroid_marker_size
    fig_height = max(args.many_centroid_fig_height, 12.0 + 0.78 * n)
    fig = plt.figure(figsize=(args.many_centroid_fig_width, fig_height))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.14, 1.20], wspace=0.12)
    ax = fig.add_subplot(gs[0, 0])
    legend_ax = fig.add_subplot(gs[0, 1])
    legend_ax.axis("off")

    cdict = {(int(r["display_set_number"]), r["phase"]): r for r in centroids}
    points = np.array(
        [[r[f"PC{pcx+1}"], r[f"PC{pcy+1}"]] for r in centroids], dtype=float
    )
    extent = np.ptp(points, axis=0)
    pad = np.where(extent > 1e-8, extent * 0.19, 1.0)
    ax.set_xlim(points[:, 0].min() - pad[0], points[:, 0].max() + pad[0])
    ax.set_ylim(points[:, 1].min() - pad[1], points[:, 1].max() + pad[1])

    for number in ordered:
        recs = [cdict[(number, p)] for p in PHASES if (number, p) in cdict]
        if len(recs) != len(PHASES):
            raise RuntimeError(f"Symbol combination {number} missing a phase centroid")
        xy = np.asarray(
            [[r[f"PC{pcx+1}"], r[f"PC{pcy+1}"]] for r in recs], dtype=float
        )
        status = recs[0]["filler_status"]
        # Connect phase centroids.
        ax.plot(
            xy[:, 0], xy[:, 1], color=LINE_COLOR,
            lw=3.7, linestyle="--" if status == "held-out" else "-",
            alpha=0.39, zorder=1,
        )
        for idx, phase in enumerate(PHASES):
            ax.scatter(
                xy[idx, 0], xy[idx, 1], s=marker_size,
                zorder=4, color=PHASE_COLORS[phase],
                marker=FILLER_MARKERS[(number-1) % len(FILLER_MARKERS)],
                edgecolors=AXIS_COLOR, linewidth=2.0,
            )
        if args.many_label_numbers:
            ax.annotate(
                str(number), xy[-1], xytext=(12, 8),
                textcoords="offset points", fontsize=big_font * 0.72,
                color=TEXT_COLOR,
            )

    ax.set_xlabel(axis_label(pca, pcx), fontsize=big_font, labelpad=24)
    ax.set_ylabel(axis_label(pca, pcy), fontsize=big_font, labelpad=24)
    ax.tick_params(axis="both", labelsize=tick_font, width=2.0, length=11)
    prettify_axis(ax)

    phase_h = [
        Line2D(
            [0], [0], marker="o", linestyle="None",
            markerfacecolor=PHASE_COLORS[p], markeredgecolor=AXIS_COLOR,
            markeredgewidth=1.5, markersize=args.many_legend_marker_size,
            label=f"{p} phase",
        ) for p in PHASES
    ]
    h1 = legend_ax.legend(
        handles=phase_h, frameon=False, loc="upper left", ncol=3,
        fontsize=legend_font, title="Generated phase",
        title_fontsize=big_font * 0.80,
        bbox_to_anchor=(0.0, 0.985),
        columnspacing=1.10, handletextpad=0.52, borderaxespad=0.0,
    )
    legend_ax.add_artist(h1)

    symbol_h = []
    for number in ordered:
        row = cdict[(number, "A")]
        status = " (held out)" if row["filler_status"] == "held-out" else ""
        symbol_h.append(
            Line2D(
                [0], [0], linestyle="None",
                marker=FILLER_MARKERS[(number-1) % len(FILLER_MARKERS)],
                markersize=args.many_legend_marker_size,
                markerfacecolor="white", markeredgecolor=AXIS_COLOR,
                markeredgewidth=1.8,
                label=f"{tex_filler_label(row['set_label'])}{status}",
            )
        )


    ncol = 1 if n <= 16 else 2
    legend_ax.legend(
        handles=symbol_h, frameon=False, loc="upper left",
        bbox_to_anchor=(0.0, 0.82), ncol=ncol,
        fontsize=legend_font if ncol == 1 else legend_font * 0.78,
        title="Symbol combinations",
        title_fontsize=big_font * 0.80,
        labelspacing=0.64, handletextpad=0.55,
        columnspacing=1.0, borderaxespad=0.0,
    )
    fig.subplots_adjust(left=0.095, right=0.986, top=0.955, bottom=0.12)
    save_figure(fig, out_dir / name, args.formats)




# ============================================================
# Main
# ============================================================

def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("--checkpoint", type=str, default=None)
    parser.add_argument("--runs_glob", type=str, default="abc_rnn_runs/baseline_h100_seed*")
    parser.add_argument("--example_seed", type=int, default=0)

    parser.add_argument(
        "--main_filler_sets",
        nargs="+",
        default=["1,1,1", "2,2,2", "3,3,3", "4,4,4"],
        help="Diagonal filler sets, 1-indexed.",
    )
    parser.add_argument(
        "--mixed_filler_sets",
        nargs="+",
        default=["2,1,1", "2,3,2", "2,2,3", "1,2,4"],
        help="Mixed filler sets, 1-indexed. These are labelled after the diagonal sets.",
    )
    parser.add_argument("--extra_centroid_filler_sets", nargs="+",
                        default=["2,4,1", "3,1,2", "3,1,3", "1,3,4"],
                        help="Extra symbol triples, 1-indexed, for the shared PCA and expanded centroid plot (default: 4 extra, 12 total). Pass e.g. 1,2,1 2,3,2. Pass --no_extra_centroid to disable.")
    parser.add_argument("--no_extra_centroid", action="store_true",
                        help="Exclude the additional symbol triples.")
    parser.add_argument("--many_allow_unmatched_counts", action="store_true",
                        help="Allow different successful count triples across the expanded symbol sets.")
    parser.add_argument("--many_label_numbers", action="store_true",
                        help="Label each added centroid linkage by number next to its C-phase mean.")
    parser.add_argument("--counts", type=int, nargs="+", default=None, help="Default: all counts from 1 to max_n/m/k")
    parser.add_argument("--rollout_mode", type=str, default="free", choices=["free", "forced"])
    parser.add_argument("--include_incorrect", action="store_true")
    parser.add_argument("--allow_unmatched_counts", action="store_true",
                        help="Opt out of matching exact-correct count triples across filler sets (original behaviour).")
    parser.add_argument("--max_conditions_per_filler", type=int, default=-1)
    parser.add_argument("--extra_steps", type=int, default=5)
    parser.add_argument("--n_pcs", type=int, default=4)
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out_dir", type=str, default="figures/fig2c_role_filler_seed0")


    parser.add_argument("--font_size", type=int, default=56)
    parser.add_argument("--legend_font_size", type=int, default=48)
    parser.add_argument("--panel_label_size", type=int, default=68)
    parser.add_argument("--point_size", type=float, default=19.0)
    parser.add_argument("--alpha", type=float, default=0.19)
    parser.add_argument("--centroid_size", type=float, default=480.0)

    parser.add_argument("--many_centroid_font_size", type=int, default=68,
                        help="PC1/PC2 axis-label size in expanded centroid figures.")
    parser.add_argument("--many_centroid_legend_font_size", type=int, default=46,
                        help="Symbol-combination and phase legend size in expanded figures.")
    parser.add_argument("--many_centroid_tick_font_size", type=int, default=52,
                        help="Numeric axis-tick size in expanded centroid figures.")
    parser.add_argument("--many_centroid_marker_size", type=float, default=500.0,
                        help="Centroid marker area in expanded figures.")
    parser.add_argument("--many_legend_marker_size", type=float, default=23.0,
                        help="Legend symbol marker diameter in expanded figures.")
    parser.add_argument("--many_centroid_fig_width", type=float, default=34.0,
                        help="Expanded centroid figure width in inches.")
    parser.add_argument("--many_centroid_fig_height", type=float, default=23.0,
                        help="Minimum expanded centroid figure height in inches.")
    parser.add_argument("--max_points_per_phase_per_panel", type=int, default=6000, help="Use -1 for all points.")
    parser.add_argument("--max_csv_rows", type=int, default=100000)
    parser.add_argument("--vector_points", action="store_true",
                        help="Keep individual scatter dots as editable SVG vectors; can make files huge.")
    parser.add_argument("--hide_subplot_titles", action="store_true")
    parser.add_argument("--no_connect_centroids", action="store_true")
    parser.add_argument("--overlay_filler_sets", nargs="+",
                        default=["1,1,1", "2,2,2", "2,3,2"],
                        help="Filler triples to overlay, 1-indexed (must also be among main/mixed sets).")
    parser.add_argument("--overlay_max_points_per_phase_per_set", type=int, default=2200,
                        help="Raw scatter points per phase/set; -1 plots all. Centroids always use all points.")
    parser.add_argument("--overlay_point_size", type=float, default=24.0)
    parser.add_argument("--overlay_alpha", type=float, default=0.23)
    parser.add_argument("--overlay_centroid_size", type=float, default=370.0)
    parser.add_argument("--formats", nargs="+", default=["pdf", "svg", "png"])

    args = parser.parse_args()

    if args.n_pcs < 4:
        print("--n_pcs was less than 4; setting --n_pcs to 4 so PC3/PC4 can be plotted.")
        args.n_pcs = 4

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)

    checkpoint_path = resolve_checkpoint_path(args)
    model, metadata = load_checkpoint(checkpoint_path, device)

    if args.counts is None:
        max_count = min(metadata["max_n"], metadata["max_m"], metadata["max_k"])
        count_values = list(range(1, max_count + 1))
    else:
        count_values = args.counts

    main_sets = parse_filler_sets(args.main_filler_sets)
    mixed_sets = parse_filler_sets(args.mixed_filler_sets)
    extra_sets = [] if args.no_extra_centroid else parse_filler_sets(args.extra_centroid_filler_sets)

    groups = [
        {"name": "diagonal_fillers", "filler_sets": main_sets, "offset": 1},
        {"name": "mixed_fillers", "filler_sets": mixed_sets, "offset": 1 + len(main_sets)},
    ]
    if extra_sets:
        groups.append(
            {"name": "extra_centroid_fillers", "filler_sets": extra_sets, "offset": 1 + len(main_sets) + len(mixed_sets)}
        )

    print("\nCollecting hidden states for shared PCA")
    print("=" * 80)
    print(f"Seed:        {args.example_seed}")
    print(f"Counts:      {count_values}")
    print(f"Exact only:  {not args.include_incorrect}")
    if extra_sets:
        print("PCA scope:   one shared PCA across the original eight + extra centroid symbol sets")
    else:
        print("PCA scope:   one shared PCA across diagonal + mixed filler sets")

    H_parts = []
    rows_all_sets: List[dict] = []
    skipped_all: List[dict] = []

    for g in groups:
        H_g, rows_g, skipped_g = collect_hidden_points(
            model=model,
            metadata=metadata,
            filler_sets=g["filler_sets"],
            count_values=count_values,
            rollout_mode=args.rollout_mode,
            exact_only=not args.include_incorrect,
            max_conditions_per_filler=args.max_conditions_per_filler,
            extra_steps=args.extra_steps,
            seed=args.seed,
            device=device,
            group_name=g["name"],
            set_number_offset=g["offset"],
        )
        H_parts.append(H_g)
        rows_all_sets.extend(rows_g)
        skipped_all.extend(skipped_g)

    H_all_sets = np.concatenate(H_parts, axis=0)

    matched_count_triples = None
    by_set = {}
    for row in rows_all_sets:
        by_set.setdefault(row["display_set_number"], set()).add(
            (int(row["n"]), int(row["m"]), int(row["k"]))
        )
    match_counts = not (args.many_allow_unmatched_counts if extra_sets else args.allow_unmatched_counts)
    if match_counts:
        matched_count_triples = set.intersection(*by_set.values())
        if not matched_count_triples:
            raise RuntimeError(
                "No common exact-correct count triples across the selected filler sets. "
                "Try --counts 1 2 3 5 7 8 9, --allow_unmatched_counts, or different filler sets. "
            )
        keep = np.array([
            (int(r["n"]), int(r["m"]), int(r["k"])) in matched_count_triples
            for r in rows_all_sets
        ], dtype=bool)
        H_all_sets = H_all_sets[keep]
        rows_all_sets = [r for r, use in zip(rows_all_sets, keep) if use]
        print(f"Matched successful count triples across all shared-PCA sets: {len(matched_count_triples)}")
    else:
        print("WARNING: unmatched correct-count distributions across filler sets may confound geometry.")

    if len(H_all_sets) < 5:
        raise RuntimeError("Too few valid hidden states for 4D PCA; try different conditions.")
    print(f"\nHidden points in shared PCA: {H_all_sets.shape}")

    pca, Z_all_sets = fit_pca(H_all_sets, n_components=args.n_pcs)
    print("\nPCA explained variance:")
    for i, v in enumerate(pca.explained_variance_ratio_, start=1):
        print(f"  PC{i}: {v:.4f}")

    base_group_names = {"diagonal_fillers", "mixed_fillers"}
    is_base = np.array([r["group"] in base_group_names for r in rows_all_sets], dtype=bool)
    Z_base = Z_all_sets[is_base]
    rows_base = [r for r, use in zip(rows_all_sets, is_base) if use]

    centroids_base = centroid_table(Z_base, rows_base, n_pcs=args.n_pcs)
    partition = pc_variance_partition(Z_base, rows_base)
    centroids_all = centroid_table(Z_all_sets, rows_all_sets, n_pcs=args.n_pcs)

    set_stats = []
    for set_num in sorted({r["display_set_number"] for r in rows_all_sets}):
        rs = [r for r in rows_all_sets if r["display_set_number"] == set_num]
        unique_conds = {r["condition_label"] for r in rs}
        set_stats.append({
            "set_number": set_num,
            "filler_label": rs[0]["set_label"],
            "filler_status": rs[0]["filler_status"],
            "group": rs[0]["group"],
            "correct_conditions_in_pca": len(unique_conds),
            "hidden_state_points_in_pca": len(rs),
        })
    save_csv(out_dir / "filler_set_audit.csv", set_stats)
    if matched_count_triples is not None:
        save_csv(out_dir / "matched_count_triples.csv", [
            {"n": n, "m": m, "k": k} for (n, m, k) in sorted(matched_count_triples)
        ])
    save_csv(out_dir / "centroid_table.csv", centroids_base)
    save_csv(out_dir / "pc_variance_partition.csv", partition)
    save_csv(out_dir / "skipped_rollouts.csv", skipped_all)
    save_points_csv(out_dir / "pca_points_sampled.csv", Z_base, rows_base, args.max_csv_rows, args.seed)
    if extra_sets:
        save_csv(out_dir / "fig2c_many_centroid_table.csv", centroids_all)
        if matched_count_triples is not None:
            save_csv(out_dir / "fig2c_many_matched_counts.csv", [
                {"n": n, "m": m, "k": k} for (n, m, k) in sorted(matched_count_triples)
            ])

    for suffix, pcx, pcy in [("pc12", 0, 1), ("pc34", 2, 3)]:
        plot_blob_grid_only(
            Z=Z_base,
            rows=rows_base,
            pca=pca,
            pcx=pcx,
            pcy=pcy,
            out_dir=out_dir,
            name=f"fig2c_blob_grid_only_{suffix}",
            args=args,
        )
        if not extra_sets:
            plot_centroid_overlay_only(
                centroids=centroids_base, pca=pca, pcx=pcx, pcy=pcy,
                out_dir=out_dir, name=f"fig2c_centroid_overlay_only_{suffix}", args=args,
            )
        if extra_sets:
            plot_many_phase_centroids(
                centroids=centroids_all,
                pca=pca,
                pcx=pcx,
                pcy=pcy,
                out_dir=out_dir,
                name=f"fig2c_many_ABC_centroids_{suffix}",
                args=args,
            )

    many_info = None
    if extra_sets:
        many_info = {
            "count_match": matched_count_triples is not None,
            "number_common_successful_count_triples": len(matched_count_triples) if matched_count_triples is not None else None,
            "number_symbol_combinations": len(main_sets) + len(mixed_sets) + len(extra_sets),
            "extra_symbol_combinations": [list(map(lambda v: v + 1, x)) for x in extra_sets],
            "explained_variance_ratio": [float(v) for v in pca.explained_variance_ratio_],
            "centroid_links_are_not_time_trajectories": True,
            "pca_shared_with_eight_panel_geometry": True,
        }

    settings = {
        "checkpoint": str(checkpoint_path),
        "checkpoint_sha256": hashlib.sha256(Path(checkpoint_path).read_bytes()).hexdigest(),
        "all_conditions_from_saved_checkpoint_splits": True,
        "shared_pca_across_original_and_expanded_symbol_sets": (not args.no_extra_centroid),
        "count_sets_matched": (not (args.many_allow_unmatched_counts if not args.no_extra_centroid else args.allow_unmatched_counts)),
        "num_common_correct_count_triples": (
            len(matched_count_triples) if matched_count_triples is not None else None
        ),
        "filler_set_audit": set_stats,
        "phase_centroid_links_are_not_trajectories": True,
        "eta2_is_descriptive_univariate_label_association": True,

        "phase_colours": PHASE_COLORS,
        "shared_style": "paper_plot_style.py",
        "raw_scatter_points_are_rasterized_in_vector_exports": not args.vector_points,
        "scatter_caps_are_rendering_only": True,
        "example_seed": args.example_seed,
        "counts": count_values,
        "rollout_mode": args.rollout_mode,
        "exact_only": not args.include_incorrect,
        "main_filler_sets": [[a + 1, b + 1, c + 1] for a, b, c in main_sets],
        "mixed_filler_sets": [[a + 1, b + 1, c + 1] for a, b, c in mixed_sets],
        "pca_explained_variance_ratio": [float(v) for v in pca.explained_variance_ratio_],
        "outputs": {
            "blob_pc12": "fig2c_blob_grid_only_pc12.pdf",
            "blob_pc34": "fig2c_blob_grid_only_pc34.pdf",
            "centroid_pc12": ("fig2c_many_ABC_centroids_pc12.pdf" if extra_sets else "fig2c_centroid_overlay_only_pc12.pdf"),
            "centroid_pc34": ("fig2c_many_ABC_centroids_pc34.pdf" if extra_sets else "fig2c_centroid_overlay_only_pc34.pdf"),
        },
        "analysis_note": "Shared PCA across all selected symbol sets, including extra sets when enabled. Exact-correct by default; A/B/C timesteps only; STOP excluded.",
        "many_centroid_analysis": many_info,
    }
    with (out_dir / "fig2c_settings.json").open("w") as f:
        json.dump(settings, f, indent=2)

    print("\nDone. Saved outputs in:")
    print(out_dir.resolve())
    print("\nFigure 2c outputs:")
    for name in [
        "fig2c_blob_grid_only_pc12",
        "fig2c_blob_grid_only_pc34",
        *(["fig2c_many_ABC_centroids_pc12", "fig2c_many_ABC_centroids_pc34"] if extra_sets else
          ["fig2c_centroid_overlay_only_pc12", "fig2c_centroid_overlay_only_pc34"]),
    ]:
        for ext in args.formats:
            print(f"  {out_dir / (name + '.' + ext)}")

if __name__ == "__main__":
    main()
