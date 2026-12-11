#!/usr/bin/env python3

"""Count-dependent recurrent trajectories (Figure 2a,b) and supplementary statistics.

Collects free rollouts from ABC checkpoints, using fixed symbol identities.
PCA is fitted separately for the equal-count and pooled vary-one-count sweeps,
and separately for each count subset. Square markers indicate the last observed
output of the initial ordered contiguous A, B and C blocks. The final marker
indicates the last recorded timestep. Across-seed quantification uses instructed
phase windows, resampled to a common number of bins. See README for commands."""


from __future__ import annotations


import argparse

import itertools

import json

import math

import random

import re

from pathlib import Path

from typing import Dict, List, Sequence, Tuple


import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

import matplotlib as mpl

from matplotlib.lines import Line2D


import numpy as np

import pandas as pd

import torch

import torch.nn as nn

from sklearn.decomposition import PCA


# ============================================================

# Reproducibility

# ============================================================


SEED = 0

random.seed(SEED)

np.random.seed(SEED)

torch.manual_seed(SEED)


# ============================================================

# Tokens and constants

# ============================================================


A1, A2, A3, A4 = 0, 1, 2, 3

B1, B2, B3, B4 = 4, 5, 6, 7

C1, C2, C3, C4 = 8, 9, 10, 11

STOP = 12


A_TOKENS = [A1, A2, A3, A4]

B_TOKENS = [B1, B2, B3, B4]

C_TOKENS = [C1, C2, C3, C4]


NUM_A_FILLERS = 4

NUM_B_FILLERS = 4

NUM_C_FILLERS = 4


INPUT_SIZE = 3 + NUM_A_FILLERS + NUM_B_FILLERS + NUM_C_FILLERS

VOCAB_SIZE = 13


Condition = Tuple[int, int, int, int, int, int]


PROJECTIONS = {

    "pca12": (0, 1),

    "pca13": (0, 2),

    "pca23": (1, 2),

    "pca34": (2, 3),
    "pca14": (0, 3),
    "pca24": (1, 3),
    "pca45": (3, 4),
    "pca56": (4, 5),
    "pca67": (5, 6),
    "pca78": (6, 7),
    "pca89": (7, 8),
    "pca910": (8, 9),

}


# ============================================================

# Colours

# ============================================================


HIROSHIGE_BLUE = "#376795"

HIROSHIGE_CYAN = "#72bcd5"

HIROSHIGE_YELLOW = "#ffd06f"

HIROSHIGE_ORANGE = "#ef8a47"

HIROSHIGE_DARK = "#1e466e"


TEXT_COLOR = "#2A2A2A"

AXIS_COLOR = "#2A2A2A"

POINT_COLOR = "#2A2A2A"


PHASE_COLORS = {

    "A": HIROSHIGE_BLUE,

    "B": HIROSHIGE_CYAN,

    "C": HIROSHIGE_ORANGE,

}


def make_count_cmap():

    return mpl.colors.LinearSegmentedColormap.from_list(

        "Hiroshige_count",

        [

            HIROSHIGE_DARK,

            HIROSHIGE_BLUE,

            HIROSHIGE_CYAN,

            HIROSHIGE_YELLOW,

            HIROSHIGE_ORANGE,

        ],

    )


# ============================================================

# Plot style

# ============================================================


PAPER_FONT = "DejaVu Sans"


def set_paper_style(font_size: int):

    plt.rcParams.update({

        "font.family": PAPER_FONT,

        "font.sans-serif": [PAPER_FONT],


        "pdf.fonttype": 42,

        "ps.fonttype": 42,

        "svg.fonttype": "none",


        "figure.dpi": 150,

        "savefig.dpi": 600,

        "savefig.facecolor": "white",

        "figure.facecolor": "white",

        "axes.facecolor": "white",


        "font.size": font_size,

        "axes.titlesize": font_size,

        "axes.labelsize": font_size,

        "xtick.labelsize": font_size,

        "ytick.labelsize": font_size,

        "legend.fontsize": font_size,


        "axes.linewidth": 2.0,

        "axes.edgecolor": AXIS_COLOR,

        "axes.labelcolor": TEXT_COLOR,

        "text.color": TEXT_COLOR,

        "xtick.color": TEXT_COLOR,

        "ytick.color": TEXT_COLOR,


        "xtick.major.width": 1.8,

        "ytick.major.width": 1.8,

        "xtick.major.size": 7,

        "ytick.major.size": 7,


        "axes.spines.top": False,

        "axes.spines.right": False,

        "axes.grid": True,

        "grid.alpha": 0.18,

        "grid.linewidth": 0.8,

    })


def save_figure(fig, path_without_ext: Path):

    path_without_ext.parent.mkdir(parents=True, exist_ok=True)

    fig.savefig(str(path_without_ext) + ".png", bbox_inches="tight")

    fig.savefig(str(path_without_ext) + ".svg", bbox_inches="tight")

    fig.savefig(str(path_without_ext) + ".pdf", bbox_inches="tight")

    plt.close(fig)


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

            nonlinearity="relu",

        )


        self.fc = nn.Linear(hidden_size, output_size)


    def forward(self, x, h0=None):

        out, hn = self.rnn(x, h0)

        logits = self.fc(out)

        return logits, hn


# ============================================================

# Loading

# ============================================================


def safe_torch_load(path: Path, device: torch.device):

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


def load_checkpoint(checkpoint_path: Path, device: torch.device):

    ckpt = safe_torch_load(checkpoint_path, device=device)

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


    metadata = {

        "max_n": int(get_config_value(ckpt, "max_n", 10)),

        "max_m": int(get_config_value(ckpt, "max_m", 10)),

        "max_k": int(get_config_value(ckpt, "max_k", 10)),

        "train_filler_triples": [

            tuple(x) for x in ckpt.get("train_filler_triples", [])

        ],

        "heldout_filler_triples": [

            tuple(x) for x in ckpt.get("heldout_filler_triples", [])

        ],

        "config": ckpt.get("config", {}),

    }


    return model, metadata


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


# ============================================================

# Free rollout

# ============================================================


@torch.no_grad()

def collect_hidden_trajectory_free(

    model: nn.Module,

    condition: Condition,

    max_n: int,

    max_m: int,

    max_k: int,

    device: torch.device,

    extra_steps: int,

):

    instr, target = make_example_from_condition(

        condition=condition,

        max_n=max_n,

        max_m=max_m,

        max_k=max_k,

    )


    instr = instr.to(device)

    x_step = instr.view(1, 1, -1)


    target_list = target.cpu().tolist()

    max_steps = len(target_list) + extra_steps


    h = None

    hs = []

    preds = []


    for _ in range(max_steps):

        out, h = model.rnn(x_step, h)

        hidden = out[:, 0, :]

        logits = model.fc(hidden)


        token = int(logits.argmax(dim=-1).item())


        hs.append(hidden.squeeze(0).detach().cpu().numpy().copy())

        preds.append(token)


        if token == STOP:

            break


    return {

        "condition": condition,

        "hidden": np.stack(hs, axis=0),

        "pred": preds,

        "target": target_list,

        "exact": preds == target_list,

        "stopped": len(preds) > 0 and preds[-1] == STOP,

    }


def collect_rollouts_for_conditions(

    model: nn.Module,

    conditions: Sequence[Condition],

    metadata: dict,

    device: torch.device,

    extra_steps: int,

    exact_only: bool,

):

    rollouts = {}

    skipped = []


    for condition in conditions:

        n, m, k, _, _, _ = condition


        if not (

            1 <= n <= metadata["max_n"]

            and 1 <= m <= metadata["max_m"]

            and 1 <= k <= metadata["max_k"]

        ):

            skipped.append((condition, "outside_range"))

            continue


        result = collect_hidden_trajectory_free(

            model=model,

            condition=condition,

            max_n=metadata["max_n"],

            max_m=metadata["max_m"],

            max_k=metadata["max_k"],

            device=device,

            extra_steps=extra_steps,

        )


        if exact_only and not result["exact"]:

            skipped.append((condition, "not_exact"))

            continue


        rollouts[condition] = result


    return rollouts, skipped


# ============================================================

# Condition helpers

# ============================================================


def count_type(value: int) -> str:

    if value in {4, 6}:

        return "interpolation"

    if value == 10:

        return "extrapolation"

    return "training"


def linestyle_for_count(value: int) -> str:

    kind = count_type(value)


    if kind == "training":

        return "-"


    if kind == "interpolation":

        return "--"


    if kind == "extrapolation":

        return ":"


    return "-"


def swept_value(condition: Condition, panel_name: str) -> int:

    n, m, k, _, _, _ = condition


    if panel_name == "vary_n":

        return n


    if panel_name == "vary_m":

        return m


    if panel_name == "vary_k":

        return k


    if panel_name == "equal_nmk":

        return n


    raise ValueError(f"Unknown panel_name: {panel_name}")


def build_vary_nmk_panels(

    values: Sequence[int],

    fixed_n: int,

    fixed_m: int,

    fixed_k: int,

    a_id: int,

    b_id: int,

    c_id: int,

):

    return {

        "vary_n": [(n, fixed_m, fixed_k, a_id, b_id, c_id) for n in values],

        "vary_m": [(fixed_n, m, fixed_k, a_id, b_id, c_id) for m in values],

        "vary_k": [(fixed_n, fixed_m, k, a_id, b_id, c_id) for k in values],

    }


def build_equal_nmk_conditions(

    values: Sequence[int],

    a_id: int,

    b_id: int,

    c_id: int,

):

    return [

        (v, v, v, a_id, b_id, c_id)

        for v in values

    ]


def remove_extrapolation_values(values: Sequence[int]):

    return [v for v in values if count_type(v) != "extrapolation"]


# ============================================================

# PCA helpers

# ============================================================


def fit_pca_from_rollouts(rollouts: Dict[Condition, dict], n_components: int = 4):

    all_h = np.concatenate([r["hidden"] for r in rollouts.values()], axis=0)


    if min(all_h.shape) < n_components:

        raise RuntimeError("Not enough valid data to compute PCA.")


    pca = PCA(n_components=n_components)

    pca.fit(all_h)


    return pca


def transform_rollouts(pca: PCA, rollouts: Dict[Condition, dict]):

    return {

        condition: pca.transform(result["hidden"])

        for condition, result in rollouts.items()

    }


# ============================================================

# Plot helpers for panels A/B

# ============================================================


def set_axis_labels(ax, pca: PCA, pcx: int, pcy: int, font_size: int):

    evx = pca.explained_variance_ratio_[pcx]

    evy = pca.explained_variance_ratio_[pcy]


    ax.set_xlabel(f"PC{pcx + 1} ({evx:.0%})", fontsize=font_size)

    ax.set_ylabel(f"PC{pcy + 1} ({evy:.0%})", fontsize=font_size)


    ax.tick_params(axis="both", labelsize=font_size, width=1.8, length=7)


def plot_markers(ax, x, y, condition, color, marker_scale: float):

    n, m, k, _, _, _ = condition


    ax.scatter(

        x[0],

        y[0],

        marker="o",

        s=90 * marker_scale,

        facecolor="white",

        edgecolor="black",

        linewidth=1.6,

        zorder=6,

    )


    ax.scatter(

        x[-1],

        y[-1],

        marker="X",

        s=105 * marker_scale,

        facecolor=color,

        edgecolor="black",

        linewidth=1.4,

        zorder=7,

    )


    for boundary_t in [n - 1, n + m - 1, n + m + k - 1]:

        if 0 <= boundary_t < len(x):

            ax.scatter(

                x[boundary_t],

                y[boundary_t],

                marker="s",

                s=55 * marker_scale,

                facecolor=color,

                edgecolor="black",

                linewidth=1.2,

                zorder=6,

            )


def plot_count_condition(

    ax,

    transformed: Dict[Condition, np.ndarray],

    condition: Condition,

    panel_name: str,

    norm,

    cmap,

    pcx: int,

    pcy: int,

    marker_scale: float,

):

    if condition not in transformed:

        return


    value = swept_value(condition, panel_name)


    z = transformed[condition]

    x = z[:, pcx]

    y = z[:, pcy]


    color = cmap(norm(value))

    linestyle = linestyle_for_count(value)


    ax.plot(

        x,

        y,

        linestyle=linestyle,

        color=color,

        linewidth=3.0,

        alpha=0.95,

        zorder=4,

    )


    ax.scatter(

        x,

        y,

        s=22 * marker_scale,

        color=color,

        alpha=0.90,

        edgecolors="none",

        zorder=5,

    )


    plot_markers(

        ax=ax,

        x=x,

        y=y,

        condition=condition,

        color=color,

        marker_scale=marker_scale,

    )


def count_legend_handles(marker_scale: float):

    line_handles = [

        Line2D([0], [0], color="black", linewidth=3.0, linestyle="-", label="training count"),

        Line2D([0], [0], color="black", linewidth=3.0, linestyle="--", label="interpolation count"),

        Line2D([0], [0], color="black", linewidth=3.0, linestyle=":", label="extrapolation count"),

    ]


    marker_handles = [

        Line2D([0], [0], marker="o", color="none", markerfacecolor="white",

               markeredgecolor="black", markeredgewidth=1.5,

               markersize=9 * marker_scale,

               linestyle="None", label="start"),

        Line2D([0], [0], marker="s", color="none", markerfacecolor="gray",

               markeredgecolor="black", markeredgewidth=1.2,

               markersize=8 * marker_scale,

               linestyle="None", label="phase boundary"),

        Line2D([0], [0], marker="X", color="none", markerfacecolor="gray",

               markeredgecolor="black", markeredgewidth=1.2,

               markersize=9 * marker_scale,

               linestyle="None", label="final / STOP"),

    ]


    return line_handles + marker_handles


def add_bottom_legend(

    fig,

    handles,

    legend_font_size: int,

    ncol: int,

    y: float = -0.015,

):

    fig.legend(

        handles=handles,

        loc="lower center",

        bbox_to_anchor=(0.5, y),

        ncol=ncol,

        frameon=False,

        fontsize=legend_font_size,

        columnspacing=1.25,

        handlelength=2.0,

        handletextpad=0.5,

    )


def plot_equal_nmk_panel(

    conditions: Sequence[Condition],

    transformed: Dict[Condition, np.ndarray],

    pca: PCA,

    values: Sequence[int],

    pcx: int,

    pcy: int,

    out_dir: Path,

    filename: str,

    font_size: int,

    legend_font_size: int,

    marker_scale: float,

    title_suffix: str,

):

    set_paper_style(font_size)


    fig = plt.figure(figsize=(9.2, 7.5))


    gs = fig.add_gridspec(

        nrows=1,

        ncols=2,

        width_ratios=[1.0, 0.055],

        wspace=0.18,

    )


    ax = fig.add_subplot(gs[0, 0])

    cax = fig.add_subplot(gs[0, 1])


    norm = mpl.colors.Normalize(vmin=min(values), vmax=max(values))

    cmap = make_count_cmap()


    for condition in conditions:

        plot_count_condition(

            ax=ax,

            transformed=transformed,

            condition=condition,

            panel_name="equal_nmk",

            norm=norm,

            cmap=cmap,

            pcx=pcx,

            pcy=pcy,

            marker_scale=marker_scale,

        )


    set_axis_labels(ax, pca, pcx, pcy, font_size)

    ax.set_title(rf"Vary $n=m=k$ {title_suffix}", fontsize=font_size + 2, pad=10)


    sm = mpl.cm.ScalarMappable(cmap=cmap, norm=norm)

    sm.set_array([])


    cbar = fig.colorbar(sm, cax=cax)

    cbar.set_label("Count value", fontsize=font_size)

    cbar.ax.tick_params(labelsize=font_size, width=1.8, length=7)


    add_bottom_legend(

        fig=fig,

        handles=count_legend_handles(marker_scale),

        legend_font_size=legend_font_size,

        ncol=3,

        y=-0.01,

    )


    fig.subplots_adjust(

        left=0.15,

        right=0.88,

        bottom=0.28,

        top=0.88,

    )


    save_figure(fig, out_dir / filename)


def plot_vary_nmk_panel(

    panel_conditions: Dict[str, Sequence[Condition]],

    transformed: Dict[Condition, np.ndarray],

    pca: PCA,

    values: Sequence[int],

    pcx: int,

    pcy: int,

    out_dir: Path,

    filename: str,

    font_size: int,

    marker_scale: float,

    title_suffix: str,

):

    set_paper_style(font_size)


    fig = plt.figure(figsize=(19.8, 7.2))


    gs = fig.add_gridspec(

        nrows=1,

        ncols=3,

        width_ratios=[1.0, 1.0, 1.0],

        wspace=0.30,

    )


    axes = [

        fig.add_subplot(gs[0, 0]),

        fig.add_subplot(gs[0, 1]),

        fig.add_subplot(gs[0, 2]),

    ]


    panel_titles = {

        "vary_n": rf"Vary $n$ {title_suffix}",

        "vary_m": rf"Vary $m$ {title_suffix}",

        "vary_k": rf"Vary $k$ {title_suffix}",

    }


    norm = mpl.colors.Normalize(vmin=min(values), vmax=max(values))

    cmap = make_count_cmap()


    for ax, panel_name in zip(axes, ["vary_n", "vary_m", "vary_k"]):

        for condition in panel_conditions[panel_name]:

            plot_count_condition(

                ax=ax,

                transformed=transformed,

                condition=condition,

                panel_name=panel_name,

                norm=norm,

                cmap=cmap,

                pcx=pcx,

                pcy=pcy,

                marker_scale=marker_scale,

            )


        set_axis_labels(ax, pca, pcx, pcy, font_size)

        ax.set_title(panel_titles[panel_name], fontsize=font_size + 2, pad=10)


    fig.subplots_adjust(

        left=0.065,

        right=0.985,

        bottom=0.16,

        top=0.88,

    )


    save_figure(fig, out_dir / filename)


# ============================================================

# Quantification helpers

# ============================================================


def zscore_rollouts(rollouts: Dict[Condition, dict]):

    all_h = np.concatenate([r["hidden"] for r in rollouts.values()], axis=0)


    mu = all_h.mean(axis=0, keepdims=True)

    sd = all_h.std(axis=0, keepdims=True)

    sd[sd < 1e-8] = 1.0


    out = {}


    for cond, r in rollouts.items():

        rr = dict(r)

        rr["hidden"] = (r["hidden"] - mu) / sd

        out[cond] = rr


    return out


def phase_slices(condition: Condition):

    n, m, k, _, _, _ = condition


    return {

        "A": slice(0, n),

        "B": slice(n, n + m),

        "C": slice(n + m, n + m + k),

    }


def resample_matrix(x: np.ndarray, n_bins: int):

    if x.ndim != 2:

        raise ValueError("Expected T x H matrix.")


    T, H = x.shape


    if T == 0:

        raise ValueError("Cannot resample empty phase.")


    if T == 1:

        return np.repeat(x, n_bins, axis=0)


    old_t = np.arange(T)

    new_t = np.linspace(0, T - 1, n_bins)


    y = np.zeros((n_bins, H), dtype=float)


    for h in range(H):

        y[:, h] = np.interp(new_t, old_t, x[:, h])


    return y


def whole_phase_normalised_vector(result: dict, bins_per_phase: int):

    cond = result["condition"]

    h = result["hidden"]


    pieces = []


    for phase in ["A", "B", "C"]:

        sl = phase_slices(cond)[phase]

        pieces.append(resample_matrix(h[sl], bins_per_phase).reshape(-1))


    return np.concatenate(pieces)


def single_phase_vector(result: dict, phase: str, bins_per_phase: int):

    cond = result["condition"]

    h = result["hidden"]

    sl = phase_slices(cond)[phase]

    return resample_matrix(h[sl], bins_per_phase).reshape(-1)


def rankdata_average_ties(x: np.ndarray):

    x = np.asarray(x)

    order = np.argsort(x, kind="mergesort")

    ranks = np.empty(len(x), dtype=float)


    sorted_x = x[order]

    i = 0


    while i < len(x):

        j = i + 1

        while j < len(x) and sorted_x[j] == sorted_x[i]:

            j += 1


        avg_rank = 0.5 * (i + j - 1) + 1.0

        ranks[order[i:j]] = avg_rank

        i = j


    return ranks


def spearmanr_numpy(x: np.ndarray, y: np.ndarray):

    x = np.asarray(x, dtype=float)

    y = np.asarray(y, dtype=float)


    if len(x) < 2:

        return np.nan


    rx = rankdata_average_ties(x)

    ry = rankdata_average_ties(y)


    rx = rx - rx.mean()

    ry = ry - ry.mean()


    denom = math.sqrt(float(np.sum(rx ** 2) * np.sum(ry ** 2)))


    if denom == 0:

        return np.nan


    return float(np.sum(rx * ry) / denom)


def rms_distance(x: np.ndarray, y: np.ndarray):

    diff = x - y

    return float(np.sqrt(np.mean(diff ** 2)))


def compute_joint_count_ordering(

    rollouts: Dict[Condition, dict],

    bins_per_phase: int,

):

    vectors = {}


    for cond, r in rollouts.items():

        n, m, k, _, _, _ = cond

        if n == m == k:

            q = n

            vectors[q] = whole_phase_normalised_vector(r, bins_per_phase)


    qs = sorted(vectors)


    hidden_distances = []

    count_distances = []

    pair_rows = []


    for i in range(len(qs)):

        for j in range(i + 1, len(qs)):

            q1 = qs[i]

            q2 = qs[j]


            hd = rms_distance(vectors[q1], vectors[q2])

            cd = abs(q1 - q2)


            hidden_distances.append(hd)

            count_distances.append(cd)


            pair_rows.append({

                "q1": q1,

                "q2": q2,

                "hidden_distance": hd,

                "count_distance": cd,

            })


    rho = spearmanr_numpy(

        np.asarray(hidden_distances),

        np.asarray(count_distances),

    )


    return rho, qs, pair_rows


def centroid_dispersion(vectors: List[np.ndarray]):

    if len(vectors) < 2:

        return np.nan


    X = np.stack(vectors, axis=0)

    centroid = X.mean(axis=0, keepdims=True)


    return float(np.mean([

        rms_distance(X[i], centroid[0])

        for i in range(X.shape[0])

    ]))


def compute_phase_specific_sensitivity(

    panel_rollouts: Dict[str, Dict[Condition, dict]],

    bins_per_phase: int,

):

    rows = []


    for sweep_name in ["vary_n", "vary_m", "vary_k"]:

        rollouts = panel_rollouts[sweep_name]


        raw = {}


        for phase in ["A", "B", "C"]:

            vectors = [

                single_phase_vector(r, phase, bins_per_phase)

                for _, r in sorted(rollouts.items())

            ]

            raw[phase] = centroid_dispersion(vectors)


        total = np.nansum(list(raw.values()))


        for phase in ["A", "B", "C"]:

            if not np.isfinite(total) or total <= 0:

                value = np.nan

            else:

                value = raw[phase] / total


            rows.append({

                "sweep": sweep_name,

                "phase": phase,

                "raw_sensitivity": raw[phase],

                "normalised_sensitivity": value,

            })


    return rows


# ============================================================

# P-values

# ============================================================


def one_sample_signflip_p_greater(values: Sequence[float], mu0: float = 0.0):

    x = np.asarray(values, dtype=float)

    x = x[np.isfinite(x)] - mu0


    n = len(x)


    if n == 0:

        return np.nan


    observed = float(np.mean(x))


    if n > 20:

        rng = np.random.default_rng(0)

        n_perm = 200000

        signs = rng.choice([-1.0, 1.0], size=(n_perm, n))

        null_means = (signs * x[None, :]).mean(axis=1)

        p = (np.sum(null_means >= observed) + 1) / (n_perm + 1)

        return float(p)


    count = 0

    total = 0


    for signs in itertools.product([-1.0, 1.0], repeat=n):

        null_mean = float(np.mean(np.asarray(signs) * x))

        if null_mean >= observed - 1e-12:

            count += 1

        total += 1


    return float(count / total)


def format_p(p):

    if not np.isfinite(p):

        return "p = n/a"

    if p < 0.001:

        return "p < 0.001"

    return f"p = {p:.3f}"


def get_matching_phase(sweep: str):

    return {

        "vary_n": "A",

        "vary_m": "B",

        "vary_k": "C",

    }[sweep]


def compute_panel_c_statistics(panel_c_df: pd.DataFrame):

    vals = panel_c_df["rho_hidden_distance_vs_count_distance"].to_numpy(dtype=float)

    vals = vals[np.isfinite(vals)]


    mean = float(np.mean(vals)) if len(vals) else np.nan

    sd = float(np.std(vals, ddof=1)) if len(vals) > 1 else np.nan

    p = one_sample_signflip_p_greater(vals, mu0=0.0)


    return pd.DataFrame([{

        "panel": "2C",

        "metric": "Spearman rho between hidden trajectory distance and count distance",

        "test": "one-sided exact sign-flip test across seeds, rho > 0",

        "n_seeds": int(len(vals)),

        "mean": mean,

        "sd": sd,

        "p_value": p,

        "p_value_formatted": format_p(p),

    }])


def compute_panel_d_statistics(panel_d_df: pd.DataFrame):

    contrast_rows = []

    pvalue_rows = []


    for sweep in ["vary_n", "vary_m", "vary_k"]:

        matching_phase = get_matching_phase(sweep)


        pivot = (

            panel_d_df[panel_d_df["sweep"] == sweep]

            .pivot(index="seed", columns="phase", values="normalised_sensitivity")

            .reset_index()

        )


        contrasts = []


        for _, row in pivot.iterrows():

            if not all(phase in row and np.isfinite(row[phase]) for phase in ["A", "B", "C"]):

                continue


            match_value = float(row[matching_phase])

            nonmatch_phases = [p for p in ["A", "B", "C"] if p != matching_phase]

            nonmatch_mean = float(np.mean([row[p] for p in nonmatch_phases]))


            contrast = match_value - nonmatch_mean

            contrasts.append(contrast)


            contrast_rows.append({

                "seed": row["seed"],

                "sweep": sweep,

                "matching_phase": matching_phase,

                "matching_sensitivity": match_value,

                "nonmatching_mean_sensitivity": nonmatch_mean,

                "matching_minus_nonmatching": contrast,

            })


        contrasts = np.asarray(contrasts, dtype=float)

        p = one_sample_signflip_p_greater(contrasts, mu0=0.0)


        pvalue_rows.append({

            "panel": "2D",

            "sweep": sweep,

            "matching_phase": matching_phase,

            "metric": "matching phase sensitivity minus mean non-matching sensitivity",

            "test": "one-sided exact sign-flip test across seeds, matching > non-matching",

            "n_seeds": int(len(contrasts)),

            "mean_contrast": float(np.mean(contrasts)) if len(contrasts) else np.nan,

            "sd_contrast": float(np.std(contrasts, ddof=1)) if len(contrasts) > 1 else np.nan,

            "p_value": p,

            "p_value_formatted": format_p(p),

        })


    return pd.DataFrame(contrast_rows), pd.DataFrame(pvalue_rows)


# ============================================================

# Across-seed analysis

# ============================================================


def parse_seed_from_path(path: Path):

    match = re.search(r"seed(\d+)", path.name)

    if match:

        return int(match.group(1))

    return -1


def get_run_dir_for_seed(run_dirs: Sequence[Path], example_seed: int):

    candidates = [p for p in run_dirs if parse_seed_from_path(p) == example_seed]


    if len(candidates) == 0:

        raise RuntimeError(f"Could not find run directory for seed {example_seed}")


    return candidates[0]


def analyse_one_seed(

    run_dir: Path,

    args,

    device: torch.device,

):

    seed = parse_seed_from_path(run_dir)

    checkpoint = run_dir / "checkpoints" / "abc_rnn_final.pt"


    if not checkpoint.exists():

        raise FileNotFoundError(f"Missing checkpoint: {checkpoint}")


    model, metadata = load_checkpoint(checkpoint, device)


    a_id = args.a - 1

    b_id = args.b - 1

    c_id = args.c - 1


    exact_only = args.exact_only


    equal_conditions = build_equal_nmk_conditions(

        values=args.values,

        a_id=a_id,

        b_id=b_id,

        c_id=c_id,

    )


    equal_rollouts, equal_skipped = collect_rollouts_for_conditions(

        model=model,

        conditions=equal_conditions,

        metadata=metadata,

        device=device,

        extra_steps=args.extra_steps,

        exact_only=exact_only,

    )


    if args.zscore_quantification:

        equal_rollouts = zscore_rollouts(equal_rollouts)


    if len(equal_rollouts) >= 3:

        rho, qs_used, pair_rows = compute_joint_count_ordering(

            equal_rollouts,

            bins_per_phase=args.bins_per_phase,

        )

    else:

        rho = np.nan

        qs_used = []

        pair_rows = []


    panel_c_row = {

        "seed": seed,

        "run_dir": str(run_dir),

        "rho_hidden_distance_vs_count_distance": rho,

        "n_conditions_used": len(equal_rollouts),

        "counts_used": ",".join(map(str, qs_used)),

        "n_skipped": len(equal_skipped),

    }


    for row in pair_rows:

        row["seed"] = seed

        row["run_dir"] = str(run_dir)


    vary_conditions = build_vary_nmk_panels(

        values=args.values,

        fixed_n=args.fixed_n,

        fixed_m=args.fixed_m,

        fixed_k=args.fixed_k,

        a_id=a_id,

        b_id=b_id,

        c_id=c_id,

    )


    all_vary_conditions = []

    for sweep_name in ["vary_n", "vary_m", "vary_k"]:

        all_vary_conditions.extend(vary_conditions[sweep_name])


    all_vary_rollouts, vary_skipped = collect_rollouts_for_conditions(

        model=model,

        conditions=all_vary_conditions,

        metadata=metadata,

        device=device,

        extra_steps=args.extra_steps,

        exact_only=exact_only,

    )


    if args.zscore_quantification:

        all_vary_rollouts = zscore_rollouts(all_vary_rollouts)


    panel_rollouts = {}


    for sweep_name in ["vary_n", "vary_m", "vary_k"]:

        panel_rollouts[sweep_name] = {

            cond: all_vary_rollouts[cond]

            for cond in vary_conditions[sweep_name]

            if cond in all_vary_rollouts

        }


    enough_for_d = all(len(panel_rollouts[s]) >= 2 for s in ["vary_n", "vary_m", "vary_k"])


    panel_d_rows = []


    if enough_for_d:

        panel_d_rows = compute_phase_specific_sensitivity(

            panel_rollouts=panel_rollouts,

            bins_per_phase=args.bins_per_phase,

        )


        for row in panel_d_rows:

            row["seed"] = seed

            row["run_dir"] = str(run_dir)

            row["n_skipped"] = len(vary_skipped)

            row["n_conditions_used"] = sum(

                len(panel_rollouts[s])

                for s in ["vary_n", "vary_m", "vary_k"]

            )

    else:

        for sweep_name in ["vary_n", "vary_m", "vary_k"]:

            for phase in ["A", "B", "C"]:

                panel_d_rows.append({

                    "seed": seed,

                    "run_dir": str(run_dir),

                    "sweep": sweep_name,

                    "phase": phase,

                    "raw_sensitivity": np.nan,

                    "normalised_sensitivity": np.nan,

                    "n_skipped": len(vary_skipped),

                    "n_conditions_used": sum(

                        len(panel_rollouts[s])

                        for s in ["vary_n", "vary_m", "vary_k"]

                    ),

                })


    return panel_c_row, pair_rows, panel_d_rows


# ============================================================

# Panels A/B example seed

# ============================================================


def make_example_seed_pca_panels_for_values(

    model: nn.Module,

    metadata: dict,

    args,

    device: torch.device,

    out_dir: Path,

    values: Sequence[int],

    values_tag: str,

    title_suffix: str,

):

    a_id = args.a - 1

    b_id = args.b - 1

    c_id = args.c - 1


    exact_only = args.exact_only


    pca_info_rows = []


    for projection in args.projections:

        if projection not in PROJECTIONS:

            raise ValueError(f"Unknown projection {projection}. Use one of {list(PROJECTIONS)}.")


        pcx, pcy = PROJECTIONS[projection]


        vary_panel_conditions = build_vary_nmk_panels(

            values=values,

            fixed_n=args.fixed_n,

            fixed_m=args.fixed_m,

            fixed_k=args.fixed_k,

            a_id=a_id,

            b_id=b_id,

            c_id=c_id,

        )


        vary_all_conditions = []

        for panel_name in ["vary_n", "vary_m", "vary_k"]:

            vary_all_conditions.extend(vary_panel_conditions[panel_name])


        vary_rollouts, vary_skipped = collect_rollouts_for_conditions(

            model=model,

            conditions=vary_all_conditions,

            metadata=metadata,

            device=device,

            extra_steps=args.extra_steps,

            exact_only=exact_only,

        )


        vary_rollouts_raw = vary_rollouts

        if args.zscore_pca:

            vary_rollouts = zscore_rollouts(vary_rollouts)


        if len(vary_rollouts) < 3:

            print(f"Skipping panel B {projection} {values_tag}: not enough rollouts.")

        else:

            vary_pca = fit_pca_from_rollouts(vary_rollouts, n_components=max(pcx, pcy) + 1)

            vary_transformed = transform_rollouts(vary_pca, vary_rollouts)


            plot_vary_nmk_panel(

                panel_conditions=vary_panel_conditions,

                transformed=vary_transformed,
                raw_rollouts=vary_rollouts_raw,

                pca=vary_pca,

                values=values,

                pcx=pcx,

                pcy=pcy,

                out_dir=out_dir,

                filename=f"fig2B_{projection}_vary_n_m_k_{values_tag}_seed{args.example_seed}",

                font_size=args.font_size,

                marker_scale=args.marker_scale,

                title_suffix=title_suffix,

            )


            pca_info_rows.append({

                "panel": "B",

                "projection": projection,

                "values_tag": values_tag,

                "values": list(values),

                "explained_variance_ratio": [

                    float(x) for x in vary_pca.explained_variance_ratio_

                ],

                "num_valid_rollouts": int(len(vary_rollouts)),
                "pca_fit": "pooled timepoints of vary-n/m/k rollouts; refitted per count subset",

                "num_skipped": int(len(vary_skipped)),

            })


        equal_conditions = build_equal_nmk_conditions(

            values=values,

            a_id=a_id,

            b_id=b_id,

            c_id=c_id,

        )


        equal_rollouts, equal_skipped = collect_rollouts_for_conditions(

            model=model,

            conditions=equal_conditions,

            metadata=metadata,

            device=device,

            extra_steps=args.extra_steps,

            exact_only=exact_only,

        )


        equal_rollouts_raw = equal_rollouts

        if args.zscore_pca:

            equal_rollouts = zscore_rollouts(equal_rollouts)


        if len(equal_rollouts) < 2:

            print(f"Skipping panel A {projection} {values_tag}: not enough rollouts.")

        else:

            equal_pca = fit_pca_from_rollouts(equal_rollouts, n_components=max(pcx, pcy) + 1)

            equal_transformed = transform_rollouts(equal_pca, equal_rollouts)


            plot_equal_nmk_panel(

                conditions=equal_conditions,

                transformed=equal_transformed,
                raw_rollouts=equal_rollouts_raw,

                pca=equal_pca,

                values=values,

                pcx=pcx,

                pcy=pcy,

                out_dir=out_dir,

                filename=f"fig2A_{projection}_equal_nmk_{values_tag}_seed{args.example_seed}",

                font_size=args.font_size,

                legend_font_size=args.legend_font_size,

                marker_scale=args.marker_scale,

                title_suffix=title_suffix,

            )


            pca_info_rows.append({

                "panel": "A",

                "projection": projection,

                "values_tag": values_tag,

                "values": list(values),

                "explained_variance_ratio": [

                    float(x) for x in equal_pca.explained_variance_ratio_

                ],

                "num_valid_rollouts": int(len(equal_rollouts)),
                "pca_fit": "pooled timepoints of equal-nmk rollouts; refitted per count subset",

                "num_skipped": int(len(equal_skipped)),

            })


    return pca_info_rows


def make_example_seed_pca_panels(run_dir: Path, args, device: torch.device, out_dir: Path):

    checkpoint = run_dir / "checkpoints" / "abc_rnn_final.pt"

    model, metadata = load_checkpoint(checkpoint, device)


    all_values = list(args.values)

    no_extrapol_values = remove_extrapolation_values(all_values)


    pca_info = []


    pca_info.extend(

        make_example_seed_pca_panels_for_values(

            model=model,

            metadata=metadata,

            args=args,

            device=device,

            out_dir=out_dir,

            values=all_values,

            values_tag="with_extrapol",

            title_suffix="",

        )

    )


    return pca_info


# ============================================================

# Plot panels C/D

# ============================================================


def plot_panel_c(panel_c_df: pd.DataFrame, out_dir: Path, args):

    set_paper_style(args.font_size)


    df = panel_c_df.copy()

    df = df[np.isfinite(df["rho_hidden_distance_vs_count_distance"])]


    if len(df) == 0:

        raise RuntimeError("No valid panel C values to plot.")


    y = df["rho_hidden_distance_vs_count_distance"].to_numpy(dtype=float)


    mean = float(np.mean(y))

    sd = float(np.std(y, ddof=1)) if len(y) > 1 else 0.0


    fig, ax = plt.subplots(figsize=(5.4, 6.4))


    ax.bar(

        [0],

        [mean],

        yerr=[sd],

        width=0.52,

        color=HIROSHIGE_BLUE,

        edgecolor=AXIS_COLOR,

        linewidth=2.0,

        capsize=8,

        error_kw={"elinewidth": 2.0, "capthick": 2.0},

        alpha=0.88,

    )


    rng = np.random.default_rng(0)

    x = rng.normal(0, 0.055, size=len(y))


    ax.scatter(

        x,

        y,

        s=75,

        color=POINT_COLOR,

        edgecolor="white",

        linewidth=1.2,

        zorder=5,

    )


    ax.axhline(0, color=AXIS_COLOR, linewidth=1.4, alpha=0.65)


    ax.set_xlim(-0.65, 0.65)

    ax.set_ylim(-0.05, 1.05)

    ax.set_xticks([0])

    ax.set_xticklabels(["Joint\ncounts"])

    ax.set_ylabel(r"Count-ordering correlation, $\rho$")

    ax.set_title("Ordered count structure", fontsize=args.font_size + 2, pad=10)


    fig.tight_layout()

    save_figure(fig, out_dir / "fig2C_joint_count_ordering")


def plot_panel_d(panel_d_df: pd.DataFrame, out_dir: Path, args):

    set_paper_style(args.font_size)


    df = panel_d_df.copy()

    df = df[np.isfinite(df["normalised_sensitivity"])]


    if len(df) == 0:

        raise RuntimeError("No valid panel D values to plot.")


    sweep_order = ["vary_n", "vary_m", "vary_k"]

    sweep_labels = {

        "vary_n": r"vary $n$",

        "vary_m": r"vary $m$",

        "vary_k": r"vary $k$",

    }


    phase_order = ["A", "B", "C"]


    summary = (

        df.groupby(["sweep", "phase"])["normalised_sensitivity"]

        .agg(["mean", "std"])

        .reset_index()

    )


    fig, ax = plt.subplots(figsize=(10.2, 6.6))


    x_base = np.arange(len(sweep_order))

    width = 0.23

    offsets = {

        "A": -width,

        "B": 0.0,

        "C": width,

    }


    rng = np.random.default_rng(1)


    for phase in phase_order:

        means = []

        sds = []


        for sweep in sweep_order:

            row = summary[

                (summary["sweep"] == sweep)

                & (summary["phase"] == phase)

            ]


            means.append(float(row["mean"].iloc[0]))

            sds.append(float(row["std"].iloc[0]) if np.isfinite(row["std"].iloc[0]) else 0.0)


        xpos = x_base + offsets[phase]


        ax.bar(

            xpos,

            means,

            yerr=sds,

            width=width,

            color=PHASE_COLORS[phase],

            edgecolor=AXIS_COLOR,

            linewidth=1.8,

            capsize=6,

            error_kw={"elinewidth": 1.8, "capthick": 1.8},

            alpha=0.88,

            label=f"{phase} phase",

        )


        for i, sweep in enumerate(sweep_order):

            vals = df[

                (df["sweep"] == sweep)

                & (df["phase"] == phase)

            ]["normalised_sensitivity"].to_numpy(dtype=float)


            jitter = rng.normal(0, 0.018, size=len(vals))


            ax.scatter(

                np.full(len(vals), xpos[i]) + jitter,

                vals,

                s=42,

                color=POINT_COLOR,

                edgecolor="white",

                linewidth=0.8,

                zorder=5,

                alpha=0.85,

            )


    ax.set_xticks(x_base)

    ax.set_xticklabels([sweep_labels[s] for s in sweep_order])

    ax.set_ylim(0, 1.0)

    ax.set_ylabel("Normalised phase sensitivity")

    ax.set_title("Phase-specific count sensitivity", fontsize=args.font_size + 2, pad=10)


    ax.legend(

        frameon=False,

        ncol=3,

        loc="upper center",

        bbox_to_anchor=(0.5, -0.15),

        fontsize=args.legend_font_size,

    )


    fig.subplots_adjust(bottom=0.25, left=0.13, right=0.98, top=0.88)

    save_figure(fig, out_dir / "fig2D_phase_specific_count_sensitivity")


# ============================================================

# Main

# ============================================================


def main():

    parser = argparse.ArgumentParser()


    parser.add_argument(

        "--runs_glob",

        type=str,

        default="abc_rnn_runs/baseline_h100_seed*",

        help="Glob for seed run directories.",

    )


    parser.add_argument(

        "--example_seed",

        type=int,

        default=0,

        help="Seed used for representative PCA panels A/B.",

    )


    parser.add_argument(

        "--out_dir",

        type=str,

        default="figures/fig2_all_rollouts",

        help="Output directory.",

    )


    parser.add_argument(

        "--projections",

        type=str,

        nargs="+",

        default=["pca12", "pca23"],

        choices=["pca12", "pca23"],

        help="PCA projections for panels A/B.",

    )


    parser.add_argument(

        "--values",

        type=int,

        nargs="+",

        default=[2, 3, 4, 5, 6, 7, 8, 9, 10],

        help="Count values to use. Count 10 is treated as extrapolation.",

    )


    parser.add_argument("--fixed_n", type=int, default=5)

    parser.add_argument("--fixed_m", type=int, default=5)

    parser.add_argument("--fixed_k", type=int, default=5)


    parser.add_argument("--a", type=int, default=1)

    parser.add_argument("--b", type=int, default=1)

    parser.add_argument("--c", type=int, default=2)


    parser.add_argument(

        "--bins_per_phase",

        type=int,

        default=10,

        help="Number of phase-normalised bins per A/B/C phase for quantification.",

    )


    parser.add_argument(

        "--extra_steps",

        type=int,

        default=5,

        help="Extra free-rollout steps beyond target length.",

    )


    parser.add_argument(

        "--exact_only",

        action="store_true",

        help="Use only exact-correct rollouts. Default includes all rollouts.",

    )


    parser.add_argument(

        "--zscore_pca",

        action="store_true",

        help="Z-score hidden units before PCA panels A/B.",

    )


    parser.add_argument(

        "--no_zscore_quantification",

        action="store_true",

        help="Disable hidden-unit z-scoring for panels C/D quantification.",

    )


    parser.add_argument(

        "--skip_without_extrapol",

        action="store_true",
        default=True,

        help="Retained for compatibility; manuscript plots include extrapolation.",

    )


    parser.add_argument("--device", type=str, default="cpu")


    parser.add_argument("--font_size", type=int, default=30)

    parser.add_argument("--legend_font_size", type=int, default=21)

    parser.add_argument("--marker_scale", type=float, default=1.15)


    args = parser.parse_args()

    args.zscore_quantification = not args.no_zscore_quantification


    out_dir = Path(args.out_dir)

    out_dir.mkdir(parents=True, exist_ok=True)


    run_dirs = sorted(

        Path(".").glob(args.runs_glob),

        key=lambda p: parse_seed_from_path(p),

    )


    if len(run_dirs) == 0:

        raise RuntimeError(f"No run directories found for glob: {args.runs_glob}")


    device = torch.device(args.device)


    print("\nFig. 2 A-D generation")

    print("=" * 80)

    print(f"Run dirs:                  {len(run_dirs)}")

    print(f"Example seed:              {args.example_seed}")

    print(f"Output dir:                {out_dir.resolve()}")

    print(f"Device:                    {device}")

    print(f"Projections:               {args.projections}")

    print(f"Values with extrapol:      {args.values}")

    print(f"Values without extrapol:   {remove_extrapolation_values(args.values)}")

    print(f"Fixed n,m,k:               {args.fixed_n}, {args.fixed_m}, {args.fixed_k}")

    print(f"Fillers:                   A{args.a}/B{args.b}/C{args.c}")

    print(f"Exact only:                {args.exact_only}")

    print(f"Z-score PCA panels:        {args.zscore_pca}")

    print(f"Z-score quantification:    {args.zscore_quantification}")


    example_run_dir = get_run_dir_for_seed(run_dirs, args.example_seed)


    print("\nMaking panels A/B from representative seed")

    print("=" * 80)

    print(f"Example run dir: {example_run_dir}")


    pca_info = make_example_seed_pca_panels(

        run_dir=example_run_dir,

        args=args,

        device=device,

        out_dir=out_dir,

    )


    panel_c_rows = []

    pairwise_rows = []

    panel_d_rows = []

    failed = []


    print("\nRunning across-seed quantification for panels C/D")

    print("=" * 80)


    for run_dir in run_dirs:

        try:

            print(f"\nAnalysing {run_dir}")

            c_row, pair_rows, d_rows = analyse_one_seed(

                run_dir=run_dir,

                args=args,

                device=device,

            )


            panel_c_rows.append(c_row)

            pairwise_rows.extend(pair_rows)

            panel_d_rows.extend(d_rows)


            print(

                f"  Panel C rho = "

                f"{c_row['rho_hidden_distance_vs_count_distance']:.3f} "

                f"using counts {c_row['counts_used']}"

            )


        except Exception as e:

            print(f"  FAILED: {run_dir}: {e}")

            failed.append({"run_dir": str(run_dir), "error": str(e)})


    panel_c_df = pd.DataFrame(panel_c_rows)

    pairwise_df = pd.DataFrame(pairwise_rows)

    panel_d_df = pd.DataFrame(panel_d_rows)

    failed_df = pd.DataFrame(failed)


    panel_c_stats_df = compute_panel_c_statistics(panel_c_df)

    panel_d_contrasts_df, panel_d_stats_df = compute_panel_d_statistics(panel_d_df)


    panel_c_df.to_csv(out_dir / "fig2C_joint_count_ordering_across_seeds.csv", index=False)

    pairwise_df.to_csv(out_dir / "fig2C_pairwise_distances_across_seeds.csv", index=False)

    panel_d_df.to_csv(out_dir / "fig2D_phase_sensitivity_across_seeds.csv", index=False)


    panel_c_stats_df.to_csv(out_dir / "fig2C_statistics.csv", index=False)

    panel_d_contrasts_df.to_csv(out_dir / "fig2D_matching_phase_contrasts_by_seed.csv", index=False)

    panel_d_stats_df.to_csv(out_dir / "fig2D_matching_phase_statistics.csv", index=False)


    if len(failed_df) > 0:

        failed_df.to_csv(out_dir / "failed_seed_runs.csv", index=False)


    plot_panel_c(panel_c_df, out_dir=out_dir, args=args)

    plot_panel_d(panel_d_df, out_dir=out_dir, args=args)


    settings = {

        "runs_glob": args.runs_glob,

        "example_seed": args.example_seed,

        "projections": args.projections,

        "values_with_extrapol": args.values,

        "values_without_extrapol": remove_extrapolation_values(args.values),

        "fixed_n": args.fixed_n,

        "fixed_m": args.fixed_m,

        "fixed_k": args.fixed_k,

        "count_fillers": {

            "A": args.a,

            "B": args.b,

            "C": args.c,

        },

        "extra_steps": args.extra_steps,

        "exact_only": args.exact_only,

        "zscore_pca": args.zscore_pca,

        "zscore_quantification": args.zscore_quantification,

        "bins_per_phase": args.bins_per_phase,

        "font_size": args.font_size,

        "legend_font_size": args.legend_font_size,

        "marker_scale": args.marker_scale,

        "pca_info": pca_info,
        "trajectory_phase_markers": "Observed last decoded token of initial A/B/C contiguous blocks; no guessed missing phase endings",
        "panels_C_D_phase_windows": "Instructed target phase windows",

        "colors": {

            "A": PHASE_COLORS["A"],

            "B": PHASE_COLORS["B"],

            "C": PHASE_COLORS["C"],

            "count_cmap": list(st.PCA_COUNT_STOPS),
            "count_palette_name": "VanGogh1 1-to-10 continuous",
            "count_palette_domain": [1, 10],

        },

    }


    with (out_dir / "fig2_settings.json").open("w") as f:

        json.dump(settings, f, indent=2)


    print("\nP-values and summary statistics")

    print("=" * 80)


    c_row = panel_c_stats_df.iloc[0]

    print(

        f"Panel 2C: mean rho = {c_row['mean']:.4f}, "

        f"SD = {c_row['sd']:.4f}, "

        f"{c_row['p_value_formatted']}"

    )


    for _, row in panel_d_stats_df.iterrows():

        print(

            f"Panel 2D: {row['sweep']}, "

            f"{row['matching_phase']} phase > non-matching phases: "

            f"mean contrast = {row['mean_contrast']:.4f}, "

            f"SD = {row['sd_contrast']:.4f}, "

            f"{row['p_value_formatted']}"

        )


    print("\nSaved figure panels")

    print("=" * 80)


    for projection in args.projections:

        for values_tag in ["with_extrapol"]:

            if values_tag == "without_extrapol" and args.skip_without_extrapol:

                continue


            for name in [

                f"fig2A_{projection}_equal_nmk_{values_tag}_seed{args.example_seed}",

                f"fig2B_{projection}_vary_n_m_k_{values_tag}_seed{args.example_seed}",

            ]:

                print(out_dir / f"{name}.png")

                print(out_dir / f"{name}.svg")

                print(out_dir / f"{name}.pdf")


    for name in [

        "fig2C_joint_count_ordering",

        "fig2D_phase_specific_count_sensitivity",

    ]:

        print(out_dir / f"{name}.png")

        print(out_dir / f"{name}.svg")

        print(out_dir / f"{name}.pdf")


    print("\nSaved data/statistics")

    print("=" * 80)

    print(out_dir / "fig2C_joint_count_ordering_across_seeds.csv")

    print(out_dir / "fig2C_pairwise_distances_across_seeds.csv")

    print(out_dir / "fig2D_phase_sensitivity_across_seeds.csv")

    print(out_dir / "fig2C_statistics.csv")

    print(out_dir / "fig2D_matching_phase_contrasts_by_seed.csv")

    print(out_dir / "fig2D_matching_phase_statistics.csv")

    print(out_dir / "fig2_settings.json")


    if len(failed_df) > 0:

        print(out_dir / "failed_seed_runs.csv")


from types import SimpleNamespace
import sys

_PCA_DEFAULTS = {
    'PCA_TEXT_COLOR': '#596672',
    'PCA_SPINE_COLOR': '#89939D',
    'PCA_TICK_COLOR': '#68747E',
    'PCA_LIGHT_EDGE': '#CCD6DE',
    'PCA_NEUTRAL': '#8293B2',
    'PCA_POINT_COLOR': '#617182',
    'PCA_FIGSIZE': (7.0, 5.3),
    'PCA_THREE_PANEL_FIGSIZE': (19.8, 5.5),
    'PCA_SUMMARY_FIGSIZE': (7.0, 5.2),
    'PCA_FONT': 23.0,
    'PCA_LABEL_FONT': 30.0,
    'PCA_TICK_FONT': 22.0,
    'PCA_TITLE_FONT': 28.0,
    'PCA_LEGEND_FONT': 21.0,
    'PCA_LINEWIDTH': 2.15,
    'PCA_AXIS_WIDTH': 1.05,
    'PCA_TICK_LENGTH': 3.5,
    'PCA_START_SIZE': 36,
    'PCA_BOUNDARY_SIZE': 46,
    'PCA_END_SIZE': 64,
    'PCA_SEED_SIZE': 40,
    'PCA_SD_WIDTH': 2.3,
    'PCA_GRID': False,
    'SAVE_DPI': 400,
    'PCA_COUNT_STOPS': ('#454475', '#6D6CA3', '#989BC7', '#8EBCBD', '#8BAB7C', '#729954'),
    'PCA_PHASE_COLORS': {'A': '#C78FBE', 'B': '#F0B14A', 'C': '#73C0D4'},
}


st = SimpleNamespace()

for _key, _default in _PCA_DEFAULTS.items():
    if not hasattr(st, _key):
        setattr(st, _key, _default)


VANGOGH1_STOPS = (
    '#454475',  # dark indigo / count 1 end
    '#6D6CA3',  # violet-periwinkle
    '#989BC7',  # lavender
    '#8EBCBD',  # pale sea-glass turquoise
    '#8BAB7C',  # gentle sage
    '#729954',  # olive green / count 10 end
)
st.PCA_COUNT_STOPS = VANGOGH1_STOPS

def _fallback_apply_pca_style():
    mpl.rcParams.update({
        'text.usetex': False,
        'font.family': 'serif',
        'font.serif': ['cmr10', 'CMU Serif', 'Computer Modern Roman',
                       'Latin Modern Roman', 'STIXGeneral', 'DejaVu Serif'],
        'mathtext.fontset': 'cm',
        'axes.formatter.use_mathtext': True,
        'font.size': st.PCA_FONT,
        'axes.titlesize': st.PCA_TITLE_FONT,
        'axes.labelsize': st.PCA_LABEL_FONT,
        'xtick.labelsize': st.PCA_TICK_FONT,
        'ytick.labelsize': st.PCA_TICK_FONT,
        'legend.fontsize': st.PCA_LEGEND_FONT,
        'axes.linewidth': st.PCA_AXIS_WIDTH,
        'axes.edgecolor': st.PCA_SPINE_COLOR,
        'axes.labelcolor': st.PCA_TEXT_COLOR,
        'text.color': st.PCA_TEXT_COLOR,
        'xtick.color': st.PCA_TICK_COLOR,
        'ytick.color': st.PCA_TICK_COLOR,
        'axes.spines.top': False,
        'axes.spines.right': False,
        'axes.grid': st.PCA_GRID,
        'axes.unicode_minus': False,
        'xtick.major.size': st.PCA_TICK_LENGTH,
        'ytick.major.size': st.PCA_TICK_LENGTH,
        'xtick.major.width': st.PCA_AXIS_WIDTH,
        'ytick.major.width': st.PCA_AXIS_WIDTH,
        'xtick.minor.visible': False,
        'ytick.minor.visible': False,
        'svg.fonttype': 'none',
        'pdf.fonttype': 42,
        'ps.fonttype': 42,
        'figure.facecolor': 'white',
        'axes.facecolor': 'white',
        'savefig.facecolor': 'white',
    })

if not hasattr(st, 'apply_pca_style'):
    st.apply_pca_style = _fallback_apply_pca_style

# Module aliases for plotting functions.
analysis = sys.modules[__name__]
plots = sys.modules[__name__]


from pathlib import Path
import json
import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.ticker import MaxNLocator, FixedLocator, FormatStrFormatter


COUNT_CMAP = LinearSegmentedColormap.from_list('VanGogh1_count_1_to_10', list(st.PCA_COUNT_STOPS), N=256)
COUNT_DOMAIN = None  # enhanced script: shared colour normalisation across subsets
PHASES = ('A', 'B', 'C')
SWEEPS = ('vary_n', 'vary_m', 'vary_k')
SWEEP_LABELS = {'vary_n': r'Vary $n$', 'vary_m': r'Vary $m$', 'vary_k': r'Vary $k$'}


def _apply(*_args, **_kwargs):
    st.apply_pca_style()


def _axes(ax, pcx=None, pcy=None, pca=None):
    ax.grid(False)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.xaxis.set_major_locator(MaxNLocator(nbins=3))
    ax.yaxis.set_major_locator(MaxNLocator(nbins=3))
    ax.tick_params(axis='both', labelsize=st.PCA_TICK_FONT)
    if pca is not None:
        ax.set_xlabel(f'PC{pcx + 1} ({pca.explained_variance_ratio_[pcx]:.0%})')
        ax.set_ylabel(f'PC{pcy + 1} ({pca.explained_variance_ratio_[pcy]:.0%})')


def _save(fig, base: Path):
    base.parent.mkdir(parents=True, exist_ok=True)
    for ext in ('.svg', '.pdf', '.png'):
        fig.savefig(str(base) + ext, bbox_inches='tight', dpi=st.SAVE_DPI)
    plt.close(fig)


def _count_style(core, condition, panel_name, norm):
    value = core.swept_value(condition, panel_name)
    return COUNT_CMAP(norm(value)), core.linestyle_for_count(value), value


# Representative-seed rollout audit.
_OBSERVED_AUDIT = {}

def _decoded_phase_end_indices(pred):
    """Identify ends of the *first ordered contiguous A/B/C blocks*.

    A: token IDs 0-3; B: 4-7; C: 8-11; STOP: 12. A wrong filler
    within a phase remains in that phase; the phase is decoded from the
    actual predicted category, not the target count or expected filler.

    If the rollout skips a phase, starts mid-phase,
    loops back to an earlier phase, or emits STOP early, later phase
    boundaries are omitted. For example A A B B C C STOP yields the
    observed endpoints {A:1,B:3,C:5}; A A B STOP yields only A and B.
    """
    category = {**{i:'A' for i in range(0,4)},
                **{i:'B' for i in range(4,8)},
                **{i:'C' for i in range(8,12)}, 12:'STOP'}
    sequence = [category.get(int(token), 'UNKNOWN') for token in pred]
    if not sequence or sequence[0] != 'A':
        return {}
    endings = {}
    cursor = 0
    for phase in ('A','B','C'):
        if cursor >= len(sequence) or sequence[cursor] != phase:
            break
        while cursor < len(sequence) and sequence[cursor] == phase:
            cursor += 1
        endings[phase] = cursor - 1
    return endings

def _audit_observed_rollout(condition, record):
    if record is None:
        return
    n,m,k,aid,bid,cid = condition
    pred = record['pred']
    endpoints = _decoded_phase_end_indices(pred)
    _OBSERVED_AUDIT[tuple(condition)] = {
        'n':n,'m':m,'k':k,
        'a_id_1based':aid+1,'b_id_1based':bid+1,'c_id_1based':cid+1,
        'n_observed_steps':len(pred),
        'exact':bool(record['exact']),'stopped':bool(record['stopped']),
        'A_last_output_timestep_1based':endpoints.get('A',-1)+1 if 'A' in endpoints else '',
        'B_last_output_timestep_1based':endpoints.get('B',-1)+1 if 'B' in endpoints else '',
        'C_last_output_timestep_1based':endpoints.get('C',-1)+1 if 'C' in endpoints else '',
        'predicted_token_ids':','.join(map(str,pred)),
        'target_token_ids':','.join(map(str,record['target'])),
        'marker_semantics':'Observed ends of initial ordered contiguous phase blocks',
    }

def _draw_trajectory(core, ax, z, condition, panel_name, norm, pcx, pcy,
                     raw_record=None, enhanced=False, label_end=False):
    # One point per output timestep.
    color, linestyle, value = _count_style(core, condition, panel_name, norm)
    x, y = z[:, pcx], z[:, pcy]
    ax.plot(x, y, color=color, ls=linestyle, lw=st.PCA_LINEWIDTH,
            alpha=.95, solid_capstyle='round', zorder=3)
    ax.scatter(x, y, s=6, color=color, alpha=.5, edgecolors='none', zorder=4)
    ax.scatter([x[0]], [y[0]], s=st.PCA_START_SIZE,
               facecolors='white', edgecolors=color, linewidths=1.45, zorder=6)

    # Diamond: final output timestep.
    # Draw this BEFORE squares, so a square at the final timestep stays visible.
    ax.scatter([x[-1]], [y[-1]], marker='D', s=st.PCA_END_SIZE,
               facecolors=color, edgecolors=st.PCA_SPINE_COLOR,
               linewidths=.9, zorder=7)

    if raw_record is not None:
        if len(raw_record['pred']) != len(z):
            raise ValueError('Projected trajectory and predicted sequence length differ.')
        endings = _decoded_phase_end_indices(raw_record['pred'])
        _audit_observed_rollout(condition, raw_record)
        for phase, ix in endings.items():
            # Square: last output of the phase.

            ax.scatter([x[ix]], [y[ix]], marker='s',
                       s=st.PCA_BOUNDARY_SIZE, facecolors='white',
                       edgecolors=st.PCA_PHASE_COLORS[phase],
                       linewidths=1.8, zorder=9)

    if label_end:
        ax.annotate(str(value), (x[-1],y[-1]), xytext=(5,5),
                    textcoords='offset points',fontsize=st.PCA_TICK_FONT-2,
                    color=color,zorder=10)


def _norm(values):
    # Fixed mapping: count 1 = indigo; count 10 = olive green.
    # Use a common colour scale across count subsets.
    if min(values) < 1 or max(values) > 10:
        raise ValueError('VanGogh1 count colours are defined for counts 1..10.')
    return Normalize(vmin=1, vmax=10)


def _colorbar(fig, ax, norm, values, vertical=True):
    sm = mpl.cm.ScalarMappable(cmap=COUNT_CMAP, norm=norm)
    # Only the first / middle / last labels to avoid excessive tick density.
    used = sorted(set((min(values), values[len(values)//2], max(values))))
    cb = fig.colorbar(sm, ax=ax, fraction=.043, pad=.065, shrink=.8,
                      ticks=used)
    cb.ax.tick_params(labelsize=st.PCA_TICK_FONT - 2, colors=st.PCA_TICK_COLOR,
                      length=2.5, width=.7)
    cb.outline.set_edgecolor(st.PCA_LIGHT_EDGE)
    cb.outline.set_linewidth(.7)
    cb.set_label('Count', fontsize=st.PCA_LEGEND_FONT)


def _legend_handles(core, enhanced=False):
    gray = st.PCA_TEXT_COLOR
    return [
        Line2D([0],[0], lw=2.1, color=gray, ls='-', label='Trained count'),
        Line2D([0],[0], lw=2.1, color=gray, ls='--', label='Interpolation (4, 6)'),
        Line2D([0],[0], lw=2.1, color=gray, ls=':', label='Extrapolation (10)'),
        Line2D([0],[0], marker='o', ms=6, markerfacecolor='white',
               markeredgecolor=gray, lw=0, label='Start'),
        Line2D([0],[0], marker='s', ms=6, markerfacecolor='white',
               markeredgecolor=gray, lw=0, label='Observed phase end'),
        Line2D([0],[0], marker='D', ms=6, markerfacecolor=gray,
               markeredgecolor=gray, lw=0, label='Last rollout step'),
    ]


def _plot_equal(core, *, conditions, transformed, raw_rollouts, pca, values, pcx, pcy, out_dir,
                filename, font_size, legend_font_size, marker_scale, title_suffix,
                enhanced=False):
    _apply()
    fig, ax = plt.subplots(figsize=st.PCA_FIGSIZE)
    norm = _norm(values)
    for cond in conditions:
        if cond in transformed:
            _draw_trajectory(core, ax, transformed[cond], cond, 'equal_nmk', norm,
                             pcx, pcy, raw_record=raw_rollouts.get(cond))
    _axes(ax, pcx, pcy, pca)
    ax.set_title(r'$n=m=k$' + (f' {title_suffix}' if title_suffix else ''),
                 fontsize=st.PCA_TITLE_FONT, pad=13)
    _colorbar(fig, ax, norm, values)
    fig.subplots_adjust(left=.18, right=.92, bottom=.18, top=.85)
    _save(fig, Path(out_dir) / filename)


def _plot_vary(core, *, panel_conditions, transformed, raw_rollouts, pca, values, pcx, pcy,
               out_dir, filename, font_size, marker_scale, title_suffix,
               enhanced=False):
    _apply()
    fig, axes = plt.subplots(1, 3, figsize=st.PCA_THREE_PANEL_FIGSIZE)
    norm = _norm(values)
    for ax, sweep in zip(axes, SWEEPS):
        for cond in panel_conditions[sweep]:
            if cond in transformed:
                _draw_trajectory(core, ax, transformed[cond], cond, sweep, norm,
                                 pcx, pcy, raw_record=raw_rollouts.get(cond))
        _axes(ax, pcx, pcy, pca)
        ax.set_title(SWEEP_LABELS[sweep] + (f' {title_suffix}' if title_suffix else ''),
                     fontsize=st.PCA_TITLE_FONT, pad=13)
    fig.subplots_adjust(left=.055, right=.99, bottom=.2, top=.84, wspace=.36)
    _save(fig, Path(out_dir) / filename)
    if enhanced:
        # Separately editable panels are easier to arrange with the other paper figures.
        for sweep in SWEEPS:
            fig1, ax1 = plt.subplots(figsize=st.PCA_FIGSIZE)
            for cond in panel_conditions[sweep]:
                if cond in transformed:
                    _draw_trajectory(core, ax1, transformed[cond], cond, sweep, norm,
                                     pcx, pcy, enhanced=True)
            _axes(ax1, pcx, pcy, pca)
            ax1.set_title(SWEEP_LABELS[sweep] + (f' {title_suffix}' if title_suffix else ''),
                          fontsize=st.PCA_TITLE_FONT, pad=13)
            _colorbar(fig1, ax1, norm, values)
            fig1.subplots_adjust(left=.18, right=.92, bottom=.18, top=.85)
            _save(fig1, Path(out_dir) / f'{filename}_{sweep}')


def _summary_c(core, panel_c_df, out_dir, args, enhanced=False):
    _apply()
    y = panel_c_df['rho_hidden_distance_vs_count_distance'].to_numpy(dtype=float)
    y = y[np.isfinite(y)]
    if len(y) == 0:
        raise RuntimeError('Panel C has no valid seed values; refusing to plot.')
    mean = np.mean(y)
    sd = np.std(y, ddof=1) if len(y) > 1 else np.nan
    fig, ax = plt.subplots(figsize=st.PCA_SUMMARY_FIGSIZE)
    color = st.PCA_NEUTRAL
    if enhanced:
        # Replace the bar with an uncluttered mean ± SD and every observed seed.
        ax.errorbar([0], [mean], yerr=[sd] if np.isfinite(sd) else None,
                    fmt='o', color=st.PCA_TEXT_COLOR, mfc=color,
                    ms=11, capsize=7, lw=st.PCA_SD_WIDTH, zorder=5)
    else:
        ax.bar([0], [mean], width=.52, color=color, edgecolor='none', alpha=.82)
        if np.isfinite(sd):
            ax.errorbar([0], [mean], yerr=[sd], fmt='none', capsize=7,
                        color=st.PCA_TEXT_COLOR, lw=st.PCA_SD_WIDTH)
    # Deterministic jitter is purely positional; y is exact checkpoint-derived value.
    rng = np.random.default_rng(20)
    xs = rng.uniform(-.12, .12, size=len(y))
    ax.scatter(xs, y, s=st.PCA_SEED_SIZE, color=st.PCA_POINT_COLOR,
               edgecolor='white', linewidth=.7, zorder=7, alpha=.9)
    ax.axhline(0, color=st.PCA_LIGHT_EDGE, lw=.9, zorder=0)
    ax.set_xlim(-.58, .58)
    ax.set_ylim(-1.05, 1.05)  # Spearman rho may be negative; do not clip.
    ax.set_xticks([0], labels=['Count distance'])
    ax.set_yticks([-1, 0, 1])
    ax.set_ylabel(r'Spearman $\rho$')
    ax.set_title('Count ordering', fontsize=st.PCA_TITLE_FONT, pad=12)
    ax.spines['bottom'].set_color(st.PCA_SPINE_COLOR)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.grid(False)
    fig.subplots_adjust(left=.25, right=.94, bottom=.18, top=.85)
    _save(fig, Path(out_dir) / 'fig2C_joint_count_ordering')


def _summary_d(core, panel_d_df, out_dir, args, enhanced=False):
    _apply()
    df = panel_d_df.copy()
    df = df[np.isfinite(df['normalised_sensitivity'])]
    if df.empty:
        raise RuntimeError('Panel D has no valid seed values; refusing to plot.')
    fig, ax = plt.subplots(figsize=(9.5, 5.6))
    xs = np.arange(3)
    width = .23
    offsets = {'A': -width, 'B': 0, 'C': width}
    rng = np.random.default_rng(21)
    for ph in PHASES:
        means, sds, datas = [], [], []
        for sweep in SWEEPS:
            vals = df.loc[(df['sweep'] == sweep)&(df['phase'] == ph),
                          'normalised_sensitivity'].to_numpy(dtype=float)
            means.append(np.mean(vals) if len(vals) else np.nan)
            sds.append(np.std(vals, ddof=1) if len(vals) > 1 else np.nan)
            datas.append(vals)
        x = xs + offsets[ph]
        color = st.PCA_PHASE_COLORS[ph]
        if enhanced:
            # No bar obscures the per-seed distribution.
            ax.errorbar(x, means, yerr=[0 if not np.isfinite(v) else v for v in sds],
                        fmt='o', ms=9, mfc=color, mec=st.PCA_TEXT_COLOR,
                        mew=.6, ecolor=st.PCA_TEXT_COLOR, elinewidth=1.7,
                        capsize=4, linestyle='none', label=f'{ph} phase', zorder=4)
        else:
            ax.bar(x, means, width=width*.88, color=color, edgecolor='none',
                   alpha=.9, label=f'{ph} phase', zorder=2)
            ax.errorbar(x, means, yerr=[0 if not np.isfinite(v) else v for v in sds],
                        fmt='none', ecolor=st.PCA_TEXT_COLOR, capsize=4,
                        elinewidth=1.5, zorder=4)
        for i, vals in enumerate(datas):
            jitter = rng.uniform(-.055, .055, size=len(vals))
            ax.scatter(np.full(len(vals), x[i]) + jitter, vals,
                       s=st.PCA_SEED_SIZE*.75, color=st.PCA_TEXT_COLOR,
                       edgecolor='white', linewidth=.45, alpha=.68, zorder=5)
    ax.set_xticks(xs, labels=[r'Vary $n$', r'Vary $m$', r'Vary $k$'])
    ax.set_ylim(0, 1.03)
    ax.set_yticks([0, .5, 1])
    ax.set_ylabel('Normalised sensitivity')
    ax.set_title('Phase-specific count sensitivity', pad=12)
    ax.legend(frameon=False, loc='upper center', bbox_to_anchor=(.5, -.16),
              ncol=3, fontsize=st.PCA_LEGEND_FONT)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.grid(False)
    fig.subplots_adjust(left=.13, right=.98, bottom=.28, top=.83)
    _save(fig, Path(out_dir) / 'fig2D_phase_specific_count_sensitivity')


def save_legend(out_dir):
    _apply()
    fig, ax = plt.subplots(figsize=(9.5, 1.6))
    ax.axis('off')
    ax.legend(handles=_legend_handles(None), ncol=3, frameon=False,
              loc='center', fontsize=st.PCA_LEGEND_FONT,
              labelspacing=1.1, columnspacing=1.5)
    _save(fig, Path(out_dir) / 'fig2_trajectory_legend_only')


def install(core, enhanced: bool):
    """Register the plotting functions that use observed phase boundaries."""
    core.set_paper_style = _apply
    core.PHASE_COLORS = st.PCA_PHASE_COLORS.copy()
    core.make_count_cmap = lambda: COUNT_CMAP
    # Set colour metadata.
    (core.HIROSHIGE_DARK, core.HIROSHIGE_BLUE, core.HIROSHIGE_CYAN,
     core.HIROSHIGE_YELLOW, core.HIROSHIGE_ORANGE) = (
        st.PCA_COUNT_STOPS[0], st.PCA_COUNT_STOPS[1], st.PCA_COUNT_STOPS[2],
        st.PCA_COUNT_STOPS[3], st.PCA_COUNT_STOPS[-1])
    core.plot_equal_nmk_panel = lambda **kw: _plot_equal(core, enhanced=enhanced, **kw)
    core.plot_vary_nmk_panel = lambda **kw: _plot_vary(core, enhanced=enhanced, **kw)
    core.plot_panel_c = lambda df, out_dir, args: _summary_c(core, df, out_dir, args, enhanced)
    core.plot_panel_d = lambda df, out_dir, args: _summary_d(core, df, out_dir, args, enhanced)
    return core




# =========================================================================
# Entry point
# =========================================================================
# Install the active plotting implementation before any call to main().
install(analysis, enhanced=False)

if __name__ == '__main__':
    import argparse as _argparse
    import sys as _sys
    _font_parser = _argparse.ArgumentParser(add_help=False)
    _font_parser.add_argument('--font_size', type=int, default=30)
    _font_parser.add_argument('--legend_font_size', type=int, default=21)
    _pre, _rest = _font_parser.parse_known_args()

    st.PCA_LABEL_FONT = float(_pre.font_size)
    st.PCA_TITLE_FONT = float(max(20,_pre.font_size-2))
    st.PCA_TICK_FONT = float(max(13,round(_pre.font_size*.73)))
    st.PCA_LEGEND_FONT = float(_pre.legend_font_size)
    st.PCA_FONT = float(max(16,round(_pre.font_size*.77)))

    main()

    _out_parser = _argparse.ArgumentParser(add_help=False)
    _out_parser.add_argument('--out_dir', default='figures/fig2_all_rollouts')
    _opts,_ = _out_parser.parse_known_args()
    _output = Path(_opts.out_dir)
    save_legend(_output)
    if _OBSERVED_AUDIT:
        _audit_rows = list(_OBSERVED_AUDIT.values())
        pd.DataFrame(_audit_rows).sort_values(['n','m','k']).to_csv(
            _output/'fig2_observed_phase_endings_example_seed.csv', index=False)
        print(f'Observed phase-ending audit: {_output / "fig2_observed_phase_endings_example_seed.csv"}')
    print(f'Editable figure legend: {_output / "fig2_trajectory_legend_only.svg"}')
