#!/usr/bin/env python3
"""Continuous sequence generation (Figure 5b,c).

Trains a separate RNN on three or four uninterrupted repetitions of an ABC
sequence, without STOP, recurrent resets or a cycle-count instruction. Evaluates
longer sequences and analyses hidden states across successive cycles. Use
--pca_basis selected for the six-cycle PCA fit of the selected count condition.
Computes cycle-progress activity from fixed-total count allocations using
leave-one-allocation-out consistency. Fixed total duration does not establish
invariance across cycle lengths. Exports checkpoints, evaluation and analysis
tables, and recurrent trajectory and unit activity plots."""


from __future__ import annotations

import argparse
import csv
import itertools
import json
import random
import shutil
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence

# Same role-specific 12-symbol vocabulary as the original task.
A_TOKENS = tuple(range(0, 4))
B_TOKENS = tuple(range(4, 8))
C_TOKENS = tuple(range(8, 12))
VOCAB_SIZE = 12  # NO STOP class
PAD = 12         # only for target padding, never a predicted symbol
INPUT_SIZE = 15  # n,m,k + 4 A filler + 4 B filler + 4 C filler; NO r
TOKEN_NAMES = {i: f"{chr(65 + i // 4)}{1 + i % 4}" for i in range(12)}

# Condition: n,m,k and three role-specific filler IDs (0,1,2,3)
Condition = Tuple[int, int, int, int, int, int]
SPLIT_DEFS = {
    "train": ("train", "seen"),
    "count_interpolation": ("interp", "seen"),
    "compositional": ("train", "heldout"),
    "count_plus_compositional": ("interp", "heldout"),
    "count_extrapolation": ("extra", "seen"),
    "count_extrapolation_plus_compositional": ("extra", "heldout"),
}
SPLIT_ORDER = list(SPLIT_DEFS)


@dataclass
class ExperimentConfig:
    seed: int = 0
    output_dir: Optional[str] = None
    overwrite: bool = False
    max_n: int = 10
    max_m: int = 10
    max_k: int = 10
    train_values: Tuple[int, ...] = (1, 2, 3, 5, 7, 8, 9)
    interpolation_values: Tuple[int, ...] = (4, 6)
    heldout_rule: str = "balanced_mod4"
    hidden_size: int = 100
    batch_size: int = 64
    num_updates: int = 15000
    lr: float = 1e-3
    adamw_weight_decay: float = 1e-4
    lambda_weight_l1: float = 0.0
    lambda_weight_l2: float = 0.0
    lambda_activity_l1: float = 0.0
    lambda_activity_l2: float = 0.0
    # The number of training cycles is not an input.
    min_train_cycles: int = 3
    max_train_cycles: int = 4
    # Training horizons 3 and 4 also define short default evaluation horizons.
    eval_horizons: Tuple[int, ...] = (3, 4, 5, 6)
    evaluate_every: int = 250
    eval_max_conditions: int = 64       # per split, same examples at each eval
    final_eval_max_conditions: Optional[int] = 100  # per split; -1 = all
    eval_batch_size: int = 16
    examples_per_split: int = 3
    example_cycles: int = 6
    make_plots: bool = True
    analysis_conditions_per_split: int = 40
    analysis_plot_splits: Tuple[str, ...] = ("train", "compositional", "count_interpolation")
    analysis_cycles: int = 6
    shared_pca_counts: Tuple[int, ...] = (2, 3, 4, 5, 6, 7)
    shared_pca_fillers: Tuple[int, int, int] = (0, 0, 1)
    shared_pca_points_per_cycle: int = 0  # 0 = every observed state, no averaging
    device: str = "cpu"


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def validate_config(c: ExperimentConfig) -> None:
    if c.min_train_cycles < 2 or c.max_train_cycles < c.min_train_cycles:
        raise ValueError("Training needs >=2 cycles to supervise C->A; check train cycle bounds")
    if c.analysis_cycles < 3:
        raise ValueError("analysis_cycles must be >= 3 to compare cycles 2 and 3")
    if c.shared_pca_points_per_cycle < 0:
        raise ValueError("shared_pca_points_per_cycle must be >=0")
    if not c.eval_horizons or min(c.eval_horizons) < 1:
        raise ValueError("eval_horizons must be positive integers")
    if len(set(c.eval_horizons)) != len(c.eval_horizons):
        raise ValueError("eval_horizons must be unique")
    if c.eval_max_conditions < 1 or c.eval_batch_size < 1:
        raise ValueError("Evaluation sample and batch sizes must be positive")
    if c.final_eval_max_conditions is not None and c.final_eval_max_conditions < 1:
        raise ValueError("final_eval_max_conditions must be positive or None")
    if c.num_updates < 1 or c.batch_size < 1:
        raise ValueError("num_updates and batch_size must be positive")
    if not set(c.train_values).isdisjoint(c.interpolation_values):
        raise ValueError("Count interpolation values overlap training counts")
    if max(c.train_values + c.interpolation_values) >= min(c.max_n, c.max_m, c.max_k) + 1:
        raise ValueError("Count values exceed maximum counts")


def ensure_dirs(c: ExperimentConfig) -> Dict[str, Path]:
    if c.output_dir:
        p = Path(c.output_dir)
        if p.exists() and any(p.iterdir()):
            if not c.overwrite:
                raise FileExistsError(f"Nonempty output folder: {p}. Choose a new --output_dir or --overwrite")
            shutil.rmtree(p)
    else:
        p = Path("abc_continuous_loop_runs") / f"baseline_h{c.hidden_size}_seed{c.seed}"
        if p.exists() and any(p.iterdir()):
            i = 2
            while p.with_name(f"{p.name}_run{i:03d}").exists():
                i += 1
            p = p.with_name(f"{p.name}_run{i:03d}")
    c.output_dir = str(p)
    dirs = {"root": p, "checkpoints": p / "checkpoints",
            "figures": p / "figures", "tables": p / "tables"}
    for d in dirs.values():
        d.mkdir(parents=True, exist_ok=True)
    return dirs


def write_csv(path: Path, rows: Sequence[dict]) -> None:
    if not rows:
        return
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def build_splits(c: ExperimentConfig) -> dict:
    train, interp, extra = set(), set(), set()
    tr, ip = set(c.train_values), set(c.interpolation_values)
    for counts in itertools.product(range(1, c.max_n + 1),
                                    range(1, c.max_m + 1),
                                    range(1, c.max_k + 1)):
        if all(v in tr for v in counts):
            train.add(counts)
        elif all(v in (tr | ip) for v in counts):
            interp.add(counts)
        else:
            extra.add(counts)
    fillers = set(itertools.product(range(4), repeat=3))
    if c.heldout_rule != "balanced_mod4":
        raise ValueError(f"Unknown filler split: {c.heldout_rule}")
    heldout_fillers = {x for x in fillers if sum(x) % 4 == 0}
    seen_fillers = fillers - heldout_fillers
    count_sets = {"train": train, "interp": interp, "extra": extra}
    filler_sets = {"seen": seen_fillers, "heldout": heldout_fillers}
    pools = {}
    for name, (count_name, filler_name) in SPLIT_DEFS.items():
        pools[name] = tuple(sorted((*counts, *fills)
                                   for counts in count_sets[count_name]
                                   for fills in filler_sets[filler_name]))
    for name in SPLIT_ORDER[1:]:
        assert set(pools["train"]).isdisjoint(pools[name]), f"Train/test leakage: {name}"
    return {"condition_pools": pools,
            "count_splits": {k: sorted(v) for k, v in count_sets.items()},
            "filler_splits": {k: sorted(v) for k, v in filler_sets.items()}}


def instruction_and_cycle(condition: Condition, c: ExperimentConfig):
    n, m, k, a, b, f = condition
    instr = torch.zeros(INPUT_SIZE, dtype=torch.float32)
    instr[0] = n / c.max_n
    instr[1] = m / c.max_m
    instr[2] = k / c.max_k
    instr[3 + a] = 1.0
    instr[7 + b] = 1.0
    instr[11 + f] = 1.0
    one_cycle = [A_TOKENS[a]] * n + [B_TOKENS[b]] * m + [C_TOKENS[f]] * k
    return instr, one_cycle


def make_target(condition: Condition, cycles: int, c: ExperimentConfig):
    return instruction_and_cycle(condition, c)[1] * cycles  # no STOP


def make_training_batch(conditions: Sequence[Condition], c: ExperimentConfig,
                        device: torch.device):
    # Sample the number of training cycles.
    examples = []
    for condition in conditions:
        num_cycles = random.randint(c.min_train_cycles, c.max_train_cycles)
        instr, cycle = instruction_and_cycle(condition, c)
        examples.append((instr, torch.tensor(cycle * num_cycles, dtype=torch.long)))
    lengths = torch.tensor([len(y) for _, y in examples], dtype=torch.long)
    max_t = int(lengths.max())
    x = torch.zeros((len(examples), max_t, INPUT_SIZE), dtype=torch.float32)
    y = torch.full((len(examples), max_t), PAD, dtype=torch.long)
    for i, (instr, tgt) in enumerate(examples):
        T = len(tgt)
        x[i, :T] = instr  # instruction never changes during the trial
        y[i, :T] = tgt
    return x.to(device), y.to(device), lengths.to(device)


class VanillaRNN(nn.Module):
    def __init__(self, input_size: int, hidden_size: int, output_size: int):
        super().__init__()
        self.rnn = nn.RNN(input_size, hidden_size, nonlinearity="relu", batch_first=True)
        self.fc = nn.Linear(hidden_size, output_size)

    def forward(self, x: torch.Tensor, lengths: torch.Tensor):
        packed = pack_padded_sequence(x, lengths.cpu(), batch_first=True,
                                      enforce_sorted=False)
        packed_states, h_last = self.rnn(packed)
        states, _ = pad_packed_sequence(packed_states, batch_first=True,
                                       total_length=x.shape[1])
        logits = self.fc(states)
        return logits, states, h_last


def reg_loss(model: nn.Module, h: torch.Tensor, lengths: torch.Tensor,
             c: ExperimentConfig):
    penalty = h.new_zeros(())
    for coeff, power in ((c.lambda_weight_l1, 1), (c.lambda_weight_l2, 2)):
        if coeff:
            parts = [p.abs().mean() if power == 1 else p.square().mean()
                     for name, p in model.named_parameters() if "weight" in name]
            penalty = penalty + coeff * torch.stack(parts).mean()
    if c.lambda_activity_l1 or c.lambda_activity_l2:
        valid = (torch.arange(h.size(1), device=h.device)[None, :] <
                 lengths[:, None]).unsqueeze(-1)
        denom = valid.sum().clamp_min(1) * h.size(-1)
        if c.lambda_activity_l1:
            penalty = penalty + c.lambda_activity_l1 * (h.abs() * valid).sum() / denom
        if c.lambda_activity_l2:
            penalty = penalty + c.lambda_activity_l2 * (h.square() * valid).sum() / denom
    return penalty


@torch.inference_mode()
def rollout_fixed_horizon(model: VanillaRNN, conditions: Sequence[Condition],
                          cycles: int, c: ExperimentConfig, device: torch.device):
    """Autonomous output for a specified observation horizon, no token feedback.

    No STOP, no r, no target length input. The evaluator uses length to decide
    how many predicted tokens to keep. All conditions are run in a parallel batch.
    """
    if not conditions:
        return []
    model.eval()
    examples = [instruction_and_cycle(condition, c) for condition in conditions]
    lens = [len(cycle) * cycles for _, cycle in examples]
    xs = torch.stack([instr for instr, _ in examples]).to(device)
    # Batch-padded rollouts do not interact with each other in nn.RNN.
    full_x = xs.unsqueeze(1).expand(-1, max(lens), -1).contiguous()
    hidden_outputs, _ = model.rnn(full_x)
    tokens = model.fc(hidden_outputs).argmax(dim=-1).cpu().numpy()
    return [tokens[i, :length].tolist() for i, length in enumerate(lens)]


def select_conditions(pool: Sequence[Condition], n: Optional[int], seed: int):
    if n is None or n >= len(pool):
        return tuple(pool)
    return tuple(random.Random(seed).sample(pool, n))


def compute_metrics(conditions, predictions, c: ExperimentConfig, cycles: int):
    token_accs = []
    exact = 0
    good_c_to_a = 0
    boundary_count = 0
    exact_cycles = 0
    cycle_count = 0
    for condition, pred in zip(conditions, predictions):
        _, one_cycle = instruction_and_cycle(condition, c)
        period = len(one_cycle)
        target = one_cycle * cycles
        assert len(pred) == len(target), "Unexpected rollout length"
        token_accs.append(sum(a == b for a, b in zip(pred, target)) / len(target))
        exact += int(pred == target)
        for loop_index in range(cycles):
            start = loop_index * period
            exact_cycles += int(pred[start:start + period] == one_cycle)
            cycle_count += 1
        for boundary in range(1, cycles):
            t = boundary * period
            boundary_count += 1
            good_c_to_a += int(pred[t - 1] == one_cycle[-1] and
                               pred[t] == one_cycle[0])
    N = len(conditions)
    return {"num_conditions": N,
            "token_accuracy": float(np.mean(token_accs)) if N else float("nan"),
            "whole_rollout_accuracy": exact / N if N else float("nan"),
            "complete_cycle_accuracy": exact_cycles / cycle_count if cycle_count else float("nan"),
            "c_to_a_boundary_accuracy": good_c_to_a / boundary_count if boundary_count else float("nan"),
            "num_boundaries": boundary_count}


@torch.inference_mode()
def evaluate_all(model: VanillaRNN, pools: dict, c: ExperimentConfig,
                 device: torch.device, max_conditions: Optional[int], seed_base: int,
                 collect_cycles: bool = False):
    """Same sampled conditions at all horizons; generate only once at max horizon.

    Returns per-split/per-horizon scores, and optional per-cycle accuracy profiles.
    """
    horizons = tuple(sorted(c.eval_horizons))
    max_horizon = max(horizons)
    metrics_rows = []
    profile_rows = []
    for split_idx, split in enumerate(SPLIT_ORDER):
        sample = select_conditions(pools[split], max_conditions, seed_base + split_idx)
        outputs = []
        for start in range(0, len(sample), c.eval_batch_size):
            outputs += rollout_fixed_horizon(model, sample[start:start+c.eval_batch_size],
                                             max_horizon, c, device)
        for horizon in horizons:
            cut = [pred[:horizon * sum(condition[:3])]
                   for condition, pred in zip(sample, outputs)]
            metrics_rows.append({"split": split, "cycles": horizon,
                                 **compute_metrics(sample, cut, c, horizon)})
        if collect_cycles:
            for j in range(max_horizon):
                matched_tokens = full_cycles_correct = 0
                total_tokens = 0
                good_boundary = total_boundary = 0
                for condition, pred in zip(sample, outputs):
                    _, block = instruction_and_cycle(condition, c)
                    L = len(block)
                    part = pred[j*L:(j+1)*L]
                    matched_tokens += sum(a == b for a, b in zip(part, block))
                    total_tokens += L
                    full_cycles_correct += int(part == block)
                    if j > 0:
                        good_boundary += int(pred[j*L-1] == block[-1] and
                                             pred[j*L] == block[0])
                        total_boundary += 1
                profile_rows.append({
                    "split": split, "cycle_index": j+1,
                    "token_accuracy": matched_tokens/total_tokens if total_tokens else float("nan"),
                    "complete_cycle_accuracy": full_cycles_correct/len(sample) if sample else float("nan"),
                    "c_to_a_boundary_accuracy": good_boundary/total_boundary if total_boundary else float("nan"),
                    "num_conditions": len(sample)
                })
    return metrics_rows, profile_rows


def write_examples(path: Path, model: VanillaRNN, pools: dict,
                   c: ExperimentConfig, device: torch.device):
    lines = ["CONTINUOUS ABC: no STOP; no loop-count input.\n",
             "Prediction length selected externally for inspection; it is not shown to model.\n\n"]
    for i, split in enumerate(SPLIT_ORDER):
        sampled = select_conditions(pools[split], c.examples_per_split, 900+c.seed+i)
        preds = rollout_fixed_horizon(model, sampled, c.example_cycles, c, device)
        lines.append(f"\n{split}\n{'='*len(split)}\n")
        for cond, pred in zip(sampled, preds):
            _, block = instruction_and_cycle(cond, c)
            L = len(block)
            lines.append(f"\n(n,m,k,a_id,b_id,c_id)={cond}, cycle length={L}\n")
            for j in range(c.example_cycles):
                p = pred[j*L:(j+1)*L]
                correct = p == block
                lines.append(f"cycle {j+1:2d} target: " + " ".join(TOKEN_NAMES[z] for z in block) + "\n")
                lines.append(f"         pred:   " + " ".join(TOKEN_NAMES[z] for z in p) +
                             f" | {'CORRECT' if correct else 'ERROR'}\n")
                if j > 0:
                    prev = pred[j*L-1]
                    lines.append(f"         C->A boundary: {'OK' if prev == block[-1] and p[0] == block[0] else 'WRONG'}\n")
    path.write_text("".join(lines))


# =============================================================================


# =============================================================================

from matplotlib import ticker as mticker
from matplotlib.lines import Line2D
import hashlib

PHASE_NAMES = ("A", "B", "C")
PHASE_COLORS = ("#C78FBE", "#F0B14A", "#73C0D4")
GRAY_INK = "#454D56"
GRAY_SPINE = "#9AA3AD"
GRAY_GRID = "#E3E7EC"
PHASE_BACKGROUNDS = ("#ECD6E9", "#FCE5BD", "#D3ECF4")
HIGHLIGHT_COLORS = ("#5D7BA5", "#CC7D50", "#8C64A6", "#3D9185", "#D3A13A", "#A66A7A")

# Tune these values in one place. They are intentionally large for vector
# figures that will be assembled into a multi-panel manuscript PDF.


PAPER_FONTS = {"base": 50, "title": 64, "axis": 62, "ticks": 54,
               "legend": 52, "annotation": 50}
PAPER_LINEWIDTH = 7.5


PCA_FONTS = {"title": 70, "axis": 69, "ticks": 58, "legend": 58}


def apply_paper_style():
    plt.rcParams.update({
        "text.usetex": False,
        "font.family": "serif",
        "font.serif": ["cmr10", "CMU Serif", "Computer Modern Roman",
                       "Latin Modern Roman", "STIX Two Text", "STIXGeneral",
                       "DejaVu Serif"],
        "mathtext.fontset": "cm",
        "font.size": PAPER_FONTS["base"],
        "axes.titlesize": PAPER_FONTS["title"],
        "axes.labelsize": PAPER_FONTS["axis"],
        "xtick.labelsize": PAPER_FONTS["ticks"],
        "ytick.labelsize": PAPER_FONTS["ticks"],
        "legend.fontsize": PAPER_FONTS["legend"],
        "figure.facecolor": "white", "axes.facecolor": "white",
        "savefig.facecolor": "white",
        "text.color": GRAY_INK, "axes.labelcolor": GRAY_INK,
        "axes.titlecolor": GRAY_INK, "axes.edgecolor": GRAY_SPINE,
        "xtick.color": GRAY_INK, "ytick.color": GRAY_INK,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": False, "savefig.dpi": 240,
        "pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none",


        "axes.unicode_minus": False,
        "axes.formatter.use_mathtext": False,
    })


def style_axes(ax, grid=False):
    for k in ("top", "right"):
        ax.spines[k].set_visible(False)
    for k in ("left", "bottom"):
        ax.spines[k].set_color(GRAY_SPINE)
        ax.spines[k].set_linewidth(2.0)
    ax.tick_params(axis="both", direction="out", width=1.8, length=10,
                   color=GRAY_SPINE, labelcolor=GRAY_INK, pad=16)
    ax.set_axisbelow(True)
    if grid:
        ax.grid(axis="y", color=GRAY_GRID, linewidth=1.7)


def sparse_nice_ticks(lo, hi, max_ticks=3):
    """Sparse axis ticks.

    Prefer whole integers, never round tick text independently of its coordinate.
    Very narrow PCA ranges with no integer inside use regular 0.5/0.2/0.1...
    increments instead of misleading integer labels.
    """
    lo, hi = float(lo), float(hi)
    if not np.isfinite([lo, hi]).all() or hi <= lo:
        return []
    low_int, high_int = int(np.ceil(lo - 1e-10)), int(np.floor(hi + 1e-10))
    integers = high_int - low_int + 1
    if integers >= 1:
        if integers <= max_ticks:
            return list(range(low_int, high_int + 1))
        # A sparse regular integer step (1,2,3,5 x powers of ten).
        step_goal = (high_int - low_int) / (max_ticks - 1)
        magnitude = 10 ** np.floor(np.log10(max(step_goal, 1)))
        candidates = [v * magnitude for v in (1, 2, 3, 5, 10)]
        step = int(next(v for v in candidates if v >= step_goal))
        first = int(np.ceil(low_int / step) * step)
        vals = list(range(first, high_int + 1, step))
        return vals if vals else [int(np.rint((low_int + high_int)/2))]

    span = hi - lo
    goal = span / max(1, max_ticks - 1)
    decade = 10.0 ** np.floor(np.log10(max(goal, 1e-12)))
    step = next(mult * decade for mult in (1, 2, 2.5, 5, 10)
                if mult * decade >= goal * (1-1e-10))
    first = np.ceil((lo-1e-10*step) / step) * step
    vals = []
    for j in range(max_ticks+2):
        v = first + j * step
        if v > hi + step*1e-9:
            break
        vals.append(float(np.round(v, 10)))
    return vals[:max_ticks]


def sparse_tick_formatter(value, _):
    # No scientific offsets or inverted mathtext minus in SVG exports.
    return f"{int(round(value))}" if abs(value-round(value)) < 1e-8 else f"{value:g}"


def set_sparse_ticks(ax, *, x=None, y=None):
    if x is not None:
        ax.xaxis.set_major_locator(mticker.FixedLocator(x))
        ax.xaxis.set_major_formatter(mticker.FuncFormatter(sparse_tick_formatter))
    if y is not None:
        ax.yaxis.set_major_locator(mticker.FixedLocator(y))
        ax.yaxis.set_major_formatter(mticker.FuncFormatter(sparse_tick_formatter))


def save_paper_figure(fig, base: Path):
    base.parent.mkdir(parents=True, exist_ok=True)
    for suffix in ("pdf", "svg", "png"):
        fig.savefig(base.with_suffix("." + suffix), bbox_inches="tight",
                    pad_inches=.18, facecolor="white", dpi=240)
    plt.close(fig)
    print("  Figures:", base, "(.pdf/.svg/.png)", flush=True)


def write_table(path: Path, rows):
    rows = list(rows)
    if rows:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)


def checkpoint_sha256(path: Path):
    hasher = hashlib.sha256()
    with path.open("rb") as f:
        for piece in iter(lambda: f.read(1024 * 1024), b""):
            hasher.update(piece)
    return hasher.hexdigest()


def model_rollout(model: VanillaRNN, condition: Condition, cycles: int,
                  c: ExperimentConfig, device: torch.device):
    """Return states and predictions from one uninterrupted rollout.

    No recurrent reset within a trial; only static instructions provided.
    The evaluator determines observation length, not the RNN.
    """
    model.eval()
    instr, block = instruction_and_cycle(condition, c)
    L = len(block)
    T = cycles * L
    with torch.inference_mode():
        x = instr.to(device).reshape(1, 1, -1).expand(1, T, -1).contiguous()
        H, _ = model.rnn(x)
        prediction = model.fc(H).argmax(dim=-1)[0].cpu().numpy().astype(int)
        states = H[0].cpu().numpy().astype(np.float64)
    target = np.tile(np.asarray(block, dtype=int), cycles)
    return states, prediction, target


def get_fixed_total_allocations(total: int, c: ExperimentConfig):
    return sorted((n, m, k) for n in range(1, c.max_n + 1)
                  for m in range(1, c.max_m + 1)
                  for k in range(1, c.max_k + 1) if n + m + k == total)


def valid_paper_condition(cond, c):
    if len(cond) != 6:
        raise ValueError("Expected six integers n m k a_id b_id c_id")
    if any(not (1 <= v <= mx) for v, mx in
           zip(cond[:3], (c.max_n, c.max_m, c.max_k))):
        raise ValueError(f"Example counts {cond[:3]} outside checkpoint limits")
    if any(v not in range(4) for v in cond[3:]):
        raise ValueError("Filler indices must be zero-based 0..3")


def fit_shared_pca(model, c, device, cond, cycles, basis_mode, out_tables):
    """Fit PCA to pooled hidden-state samples."""
    total = sum(cond[:3])
    if basis_mode == "same_total":
        allocations = get_fixed_total_allocations(total, c)
        conditions = [(*nmks, *cond[3:]) for nmks in allocations]
    elif basis_mode == "selected":
        conditions = [cond]
    else:
        raise ValueError(f"Invalid PCA basis mode {basis_mode}")
    if not conditions:
        raise RuntimeError("No PCA conditions available")
    pooled = []
    audits = []
    for condition in conditions:
        states, prediction, target = model_rollout(model, condition, cycles, c, device)
        pooled.append(states)
        L = sum(condition[:3])
        audits.append({
            "n": condition[0], "m": condition[1], "k": condition[2],
            "a_id": condition[3], "b_id": condition[4], "c_id": condition[5],
            "all_cycles_aligned_symbol_accuracy": float(np.mean(prediction == target)),
            "all_cycles_exact": int(np.array_equal(prediction, target)),
            "first_cycle_accuracy": float(np.mean(prediction[:L] == target[:L])),
            "last_cycle_accuracy": float(np.mean(prediction[-L:] == target[-L:])),
            "selected_condition": int(condition == cond),
        })
    H = np.concatenate(pooled, axis=0)
    if H.shape[0] < 6 or H.shape[1] < 4:
        raise ValueError("Insufficient hidden states for 4-component PCA")
    mu = H.mean(axis=0)
    _, sv, vh = np.linalg.svd(H - mu, full_matrices=False)
    components = vh[:4, :]
    fractions = sv**2 / (sv**2).sum()
    np.savez_compressed(out_tables / "paper_shared_pca_basis.npz",
                        mean=mu, components=components,
                        explained_variance_ratio=fractions,
                        n_fit_states=np.asarray(len(H)),
                        pooled_conditions=np.asarray(conditions),
                        basis_mode=np.asarray(basis_mode))
    write_table(out_tables / "paper_pca_basis_accuracy_audit.csv", audits)
    return mu, components, fractions, audits


def phase_slices(cond, cycles):
    n, m, k = cond[:3]
    T = n + m + k
    for j in range(cycles):
        start = j * T
        yield j, [(start, start+n), (start+n, start+n+m), (start+n+m, start+T)]


def axis_pc(fractions, index):
    return f"PC{index+1} ({fractions[index]:.0%})"


def pca_endpoint_handles():
    """Legend: marker meanings; these are genuine first/last hidden states."""
    return [
        Line2D([0],[0],marker="o",markersize=21,ls="None",
               markerfacecolor=GRAY_INK,markeredgecolor="white",
               markeredgewidth=2.0,label="Start"),
        Line2D([0],[0],marker="o",markersize=21,ls="None",
               markerfacecolor="white",markeredgecolor=GRAY_INK,
               markeredgewidth=3.2,label="End"),
    ]


def plot_pca_cycle(ax, Z, cond, j, alpha=1., markers=True,
                   label_endpoints="none"):
    """Plot the projected states of one cycle.

    Start=hidden state at the FIRST A output timestep in this cycle.
    End=hidden state at the LAST C output timestep in this cycle.
    
    """
    L = sum(cond[:3])
    segments = list(phase_slices(cond, j+1))[-1][1]
    for phase, (lo, hi) in enumerate(segments):
        # Include next phase's first point to connect A->B and B->C.
        coords = Z[lo:min(hi+1, (j+1)*L), :2]
        ax.plot(coords[:, 0], coords[:, 1], color=PHASE_COLORS[phase],
                lw=PAPER_LINEWIDTH, alpha=alpha, solid_capstyle="round")
    if not markers:
        return
    s=Z[j*L, :2]
    e=Z[(j+1)*L-1, :2]

    ax.scatter([s[0]], [s[1]], s=330, marker="o",facecolor=GRAY_INK,
               edgecolor="white", linewidth=3.0,zorder=16)
    ax.scatter([e[0]], [e[1]], s=330, marker="o",facecolor="white",
               edgecolor=GRAY_INK, linewidth=4.0,zorder=17)
    if label_endpoints != "none":
        if label_endpoints == "full":
            start_text, end_text = "Start", "End"
            size = 43
        elif label_endpoints == "short":
            start_text, end_text = f"S{j+1}", f"E{j+1}"
            size = 34
        else:
            raise ValueError("label_endpoints must be none, full or short")

        offset = 19 + (j%3)*7 if label_endpoints=="short" else 19
        ax.annotate(start_text, xy=(s[0],s[1]), xytext=(offset, offset),
                    textcoords="offset points",fontsize=size, color=GRAY_INK,
                    ha="left",va="bottom",zorder=20,
                    bbox=dict(facecolor="white",edgecolor="none",alpha=.68,pad=.5))
        ax.annotate(end_text, xy=(e[0],e[1]), xytext=(-offset,-offset),
                    textcoords="offset points",fontsize=size, color=GRAY_INK,
                    ha="right",va="top",zorder=20,
                    bbox=dict(facecolor="white",edgecolor="none",alpha=.68,pad=.5))


def plot_figure_b_pca(model, c, device, cond, cycles, basis_mode, dirs):
    apply_paper_style()
    states, pred, target = model_rollout(model, cond, cycles, c, device)
    L = sum(cond[:3])
    mu, pcs, fractions, audits = fit_shared_pca(model, c, device, cond,
                                                  cycles, basis_mode, dirs["tables"])
    Z = (states - mu) @ pcs.T
    rows = []
    for j in range(cycles):
        s = slice(j*L, (j+1)*L)
        rows.append({"cycle": j+1, "n": cond[0], "m": cond[1], "k": cond[2],
                     "aligned_symbol_accuracy": float((pred[s] == target[s]).mean()),
                     "cycle_exact": int(np.array_equal(pred[s], target[s])),
                     "last_C_to_first_A_correct": int(
                        pred[j*L - 1] == target[j*L-1] and pred[j*L] == target[j*L]
                     ) if j else ""})
    write_table(dirs["tables"] / "fig5b_accuracy_by_cycle.csv", rows)
    np.savez_compressed(dirs["tables"] / "fig5b_selected_real_hidden_states.npz",
                        states=states, predicted_tokens=pred, target_tokens=target,
                        projected_pca=Z, condition=np.asarray(cond), cycles=np.asarray(cycles))
    # Independently auditable one-row-per-timestep predictions for the example.
    phase_names = ["A"] * cond[0] + ["B"] * cond[1] + ["C"] * cond[2]
    token_audit = []
    for t, (actual, wanted) in enumerate(zip(pred, target)):
        token_audit.append({
            "global_timestep_one_based": t+1,
            "cycle": 1+t//L,
            "timestep_within_cycle": 1+t%L,
            "instructed_phase": phase_names[t%L],
            "target_token": TOKEN_NAMES[int(wanted)],
            "predicted_token": TOKEN_NAMES[int(actual)],
            "correct": int(int(actual)==int(wanted)),
        })
    write_table(dirs["tables"] / "fig5b_predicted_vs_target_tokens.csv", token_audit)

    render_pca_overlay(Z[:, :2], fractions, cond, cycles, dirs,
                       dims=(0, 1), filename="fig5b_PCA_six_cycles_overlay")
    return states, pred, target, rows, fractions, Z


def pca_square_limits(Z2, padding=0.12):
    """One uniform plot-unit scale on x and y, shared by all six cycles.

    The limits are computed from projected hidden states. Setting
    equal spans and a 1:1 axis aspect prevents PCA trajectory distortion.
    """
    bounds = np.array([[float(np.min(Z2[:, j])), float(np.max(Z2[:, j]))]
                       for j in range(2)])
    centres = bounds.mean(axis=1)
    width = max(float(np.max(bounds[:, 1] - bounds[:, 0])), 1e-3)
    half = (1 + 2 * padding) * width / 2
    return [(float(c-half), float(c+half)) for c in centres]


def style_pca_ax(ax, limits):
    """Square axes with data aspect 1:1; no arbitrary rescaling of PCs."""
    ax.set_xlim(*limits[0])
    ax.set_ylim(*limits[1])
    ax.set_aspect("equal", adjustable="box")
    style_axes(ax)
    ax.tick_params(axis="both", labelsize=PCA_FONTS["ticks"], pad=18)

    set_sparse_ticks(ax, x=sparse_nice_ticks(*limits[0], max_ticks=3),
                     y=sparse_nice_ticks(*limits[1], max_ticks=3))
    ax.xaxis.get_offset_text().set_fontsize(PCA_FONTS["ticks"])
    ax.yaxis.get_offset_text().set_fontsize(PCA_FONTS["ticks"])


def pca_legend_handles():
    return ([Line2D([0], [0], color=PHASE_COLORS[i], lw=7.5,
                    label=PHASE_NAMES[i]) for i in range(3)]
            + pca_endpoint_handles())




def render_pca_overlay(Z2, fractions, cond, cycles, dirs, dims, filename):
    """Compact equal-scale 1-panel overlay; true C-to-A transitions."""
    apply_paper_style()
    limits = pca_square_limits(Z2)
    fig, ax = plt.subplots(figsize=(15.0, 14.0))
    L = sum(cond[:3])
    for j in range(cycles):
        plot_pca_cycle(ax, Z2, cond, j,
                       alpha=.40 if j == 0 else .82,
                       markers=True, label_endpoints="none")
    for boundary in range(1, cycles):
        a, b = Z2[boundary*L - 1], Z2[boundary*L]
        ax.plot([a[0], b[0]], [a[1], b[1]], color=GRAY_SPINE,
                lw=3.2, ls=(0, (2.0, 3.0)), alpha=.60, zorder=2)
    style_pca_ax(ax, limits)
    ax.set_xlabel(axis_pc(fractions, dims[0]),
                  fontsize=PCA_FONTS["axis"], labelpad=28)
    ax.set_ylabel(axis_pc(fractions, dims[1]),
                  fontsize=PCA_FONTS["axis"], labelpad=28)
    fig.legend(handles=pca_legend_handles(), ncol=5,
               loc="upper center", bbox_to_anchor=(.5, .95),
               frameon=False, fontsize=PCA_FONTS["legend"],
               handlelength=1.35, handletextpad=.35, columnspacing=.85)
    fig.subplots_adjust(left=.245, right=.95, top=.79, bottom=.18)
    save_paper_figure(fig, dirs["figures"] / filename)


def plot_figure_b_pc34(projected, fractions, cond, cycles, dirs):
    """PC3 vs PC4 from the exact SAME PCA fit as PC1 vs PC2."""
    if projected.ndim != 2 or projected.shape[1] < 4:
        raise ValueError("PC3/PC4 plotting requires at least four PCA dimensions")
    Z34 = projected[:, 2:4]
    render_pca_overlay(Z34, fractions, cond, cycles, dirs,
                       dims=(2, 3), filename="fig5b_PCA_PC3_PC4_overlay")



def select_phase_preferring_units(states, cond):
    """Select phase-preferring units using first-cycle hidden states."""
    n, m, k = cond[:3]
    H = states[:n+m+k, :]
    idx = np.arange(n+m+k)
    masks = [idx<n, (idx>=n)&(idx<n+m), idx>=n+m]
    phase_means = [H[msk].mean(axis=0) for msk in masks]   # compute once
    found = []
    scores = []
    for phase in range(3):
        others = [i for i in range(3) if i != phase]
        max_other = np.maximum(phase_means[others[0]], phase_means[others[1]])
        contrast = phase_means[phase] - max_other            # max, not mean
        ranking = np.argsort(contrast)[::-1]
        u = next((int(u) for u in ranking if int(u) not in found), None)
        if u is None:
            raise RuntimeError("Not enough distinct recurrent units")
        found.append(u)
        scores.append({"phase": PHASE_NAMES[phase], "unit_index_zero_based": u,
                       "first_cycle_preference_contrast": float(contrast[u])})
    return found, scores


def plot_figure_b_units(states, cond, cycles, dirs):
    apply_paper_style()
    n, m, k = cond[:3]
    L = n + m + k
    units, scores = select_phase_preferring_units(states, cond)
    write_table(dirs["tables"] / "fig5b_selected_phase_units.csv", scores)
    fig, axes = plt.subplots(3,1,figsize=(33,23.5),sharex=True)
    for phase, (ax,unit) in enumerate(zip(axes, units)):
        trace = states[:, unit]
        std = float(trace.std())
        z = ((trace - float(trace.mean())) / std if std > 1e-12
             else np.zeros_like(trace))
        for _, segments in phase_slices(cond, cycles):
            for part, (lo,hi) in enumerate(segments):
                ax.axvspan(lo-.5, hi-.5, facecolor=PHASE_BACKGROUNDS[part],
                           edgecolor="none", zorder=-3)
        for j in range(1,cycles):
            ax.axvline(j*L-.5, color=GRAY_SPINE, linewidth=1.8,
                       alpha=.7, linestyle=(0,(4,4)), zorder=0)
        ax.plot(np.arange(len(trace)), z, color=PHASE_COLORS[phase],
                lw=PAPER_LINEWIDTH, solid_capstyle="round")
        ax.set_ylabel("")  # One shared z-score axis label for the three rows.
        ax.text(.985,.90,f"{PHASE_NAMES[phase]}-preferring neuron {unit}",ha="right",va="top",
                transform=ax.transAxes, fontsize=PAPER_FONTS["annotation"],
                color=GRAY_INK)
        style_axes(ax)
        set_sparse_ticks(ax, y=sparse_nice_ticks(*ax.get_ylim(), max_ticks=3))
        if phase < 2:
            ax.tick_params(labelbottom=False)
    for j in range(cycles):
        axes[0].text((j+.5)*L-.5, 1.09, f"Cycle {j+1}",
                     transform=axes[0].get_xaxis_transform(),
                     ha="center", fontsize=PAPER_FONTS["annotation"],
                     color=GRAY_INK)
    axes[-1].set_xlim(-.5, len(states)-.5)
    axes[-1].set_xlabel("Timestep")
    set_sparse_ticks(axes[-1], x=sparse_nice_ticks(0, len(states), max_ticks=4))
    fig.text(.035,.50,"Z-scored activity",rotation=90,
             ha="center",va="center",fontsize=PAPER_FONTS["axis"],color=GRAY_INK)
    fig.subplots_adjust(left=.14,right=.985,bottom=.12,top=.86,hspace=.40)
    save_paper_figure(fig, dirs["figures"] / "fig5b_ABC_unit_activity_six_cycles")
    return units




# =============================================================================

# Leave-one-allocation-out consistency.

# =============================================================================


def normalise_shapes(raw):
    lo = raw.min(axis=1,keepdims=True)

    span = raw.max(axis=1, keepdims=True) - lo
    return (raw-lo) / np.maximum(span, 1e-12), span[:,0,:]


def leave_one_allocation_out(curves):
    # curves shape (allocation, t-within-cycle, unit)
    N,T,U=curves.shape
    if N<3:
        raise ValueError("Need >=3 count allocations to score cycle-progress consistency")
    others=(curves.sum(axis=0,keepdims=True)-curves)/(N-1)
    sse=((curves-others)**2).sum(axis=(0,1))
    baseline=others.mean(axis=1,keepdims=True)
    sst=((curves-baseline)**2).sum(axis=(0,1))
    r2=np.full(U,np.nan)
    good=sst>1e-12
    r2[good]=1-sse[good]/sst[good]
    A=curves-curves.mean(axis=1,keepdims=True)
    B=others-others.mean(axis=1,keepdims=True)
    numer=(A*B).sum(axis=1)
    denom=np.sqrt((A*A).sum(axis=1)*(B*B).sum(axis=1))
    corrs=np.full_like(numer,np.nan)
    np.divide(numer,denom,out=corrs,where=denom>1e-12)
    med=np.asarray([float(np.median(u[np.isfinite(u)])) if np.isfinite(u).any()
                    else np.nan for u in corrs.T])
    return r2,med


def score_progress(early, late, min_raw_range):
    en, erange=normalise_shapes(early)
    ln, lrange=normalise_shapes(late)
    er2,er=leave_one_allocation_out(en)
    lr2,lr=leave_one_allocation_out(ln)
    raw_er2,_=leave_one_allocation_out(early)
    raw_lr2,_=leave_one_allocation_out(late)
    minrange=np.minimum(erange.min(axis=0),lrange.min(axis=0))
    scores=[]
    for u in range(early.shape[2]):
        valid=bool(minrange[u]>=min_raw_range and all(np.isfinite(v) for v in
                   (er2[u],lr2[u],er[u],lr[u])))
        scores.append({
            "unit":u, "eligible":int(valid),
            "min_raw_peak_to_trough":float(minrange[u]),
            "shape_r2_cycles_2_4":float(er2[u]),
            "shape_r2_cycles_5_6":float(lr2[u]),
            "worst_window_shape_r2":float(min(er2[u],lr2[u])),
            "median_r_cycles_2_4":float(er[u]),
            "median_r_cycles_5_6":float(lr[u]),
            "worst_window_median_r":float(min(er[u],lr[u])),
            "raw_r2_cycles_2_4":float(raw_er2[u]),
            "raw_r2_cycles_5_6":float(raw_lr2[u]),
        })
    return scores,en,ln


def progress_highlights(allocations, max_lines=6):
    preferred=((2,3,7),(2,4,6),(4,2,6),(3,4,5),(7,3,2),(6,4,2))
    chosen=[allocations.index(a) for a in preferred if a in allocations]
    boundaries=np.asarray([[a,a+b] for a,b,c in allocations],float)
    if not chosen:
        chosen=[int(np.argmin(boundaries[:,0]))]
    while len(chosen)<min(max_lines,len(allocations)):
        remaining=[i for i in range(len(allocations)) if i not in chosen]
        chosen.append(max(remaining,key=lambda j:min(
            np.sum((boundaries[j]-boundaries[i])**2) for i in chosen)))
    return chosen[:max_lines]


def plot_progress_axis(ax, values, unit, allocations, highlights, title=None):
    X=np.arange(1,values.shape[1]+1)
    for i in range(len(allocations)):
        ax.plot(X,values[i,:,unit],color="#858D96", lw=2.4, alpha=.32)
    for idx,color in zip(highlights,HIGHLIGHT_COLORS):
        nm=allocations[idx]
        ax.plot(X,values[idx,:,unit],color=color,lw=6.5,
                alpha=.95,label=f"{nm[0]}:{nm[1]}:{nm[2]}")
    ax.plot(X,values[:,:,unit].mean(axis=0),color=GRAY_INK,
            linewidth=7.6,linestyle=(0,(5,3)),label="Mean")
    ax.set_xlim(1,len(X))
    ax.set_ylim(-.04,1.04)
    style_axes(ax,grid=True)
    positions = [1, int(round((len(X)+1)/2)), len(X)]
    set_sparse_ticks(ax, x=sorted(set(positions)), y=[0, 1])
    if title is not None:
        ax.set_title(title,pad=26)




def plot_progress_comparison(values, allocations, best, worst, out_dir):
    """Plot the selected cycle-progress and comparison neurons for cycles 5–6."""
    apply_paper_style()
    fig, axes = plt.subplots(2, 2, figsize=(36, 24), sharex=True)
    highlights = progress_highlights(allocations)
    for col, units in enumerate((best, worst)):
        for row, unit in enumerate(units):
            ax = axes[row, col]
            plot_progress_axis(ax, values, unit, allocations, highlights)
            if row == 0:
                ax.set_title(("Cycle-progress neurons", "Non-cycle-progress neurons")[col])
            else:
                ax.set_xlabel("Position in cycle")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=4, frameon=False,
               fontsize=PAPER_FONTS["legend"], bbox_to_anchor=(.5, .012))
    fig.text(.035, .53, "Min-max normalised activity", rotation=90,
             ha="center", va="center", fontsize=PAPER_FONTS["axis"])
    fig.subplots_adjust(left=.13, right=.98, bottom=.20, top=.92, hspace=.35, wspace=.28)
    save_paper_figure(fig, out_dir / "fig5c_progress_comparison")


def plot_figure_c_progress(model,c,device,cycles,total,fillers,rank_on,
                           min_raw_range,num_units,dirs):
    if cycles<6:
        raise ValueError("Progress analysis needs cycles >=6")
    allocs=get_fixed_total_allocations(total,c)
    trained=[a for a in allocs if all(v in c.train_values for v in a)]
    if len(allocs)<3 or len(trained)<3:
        raise ValueError(f"Insufficient allocations total={total}: all={len(allocs)}, trained={len(trained)}")
    first,second=[],[]
    audit=[]
    for n,m,k in allocs:
        cond=(n,m,k,*fillers)
        states,pred,target=model_rollout(model,cond,cycles,c,device)
        H=states.reshape(cycles,total,-1)
        correct=(pred==target).reshape(cycles,total)
        first.append(H[1:4].mean(axis=0))
        second.append(H[4:6].mean(axis=0))
        audit.append({
            "n":n,"m":m,"k":k,"total":total,
            "heldout_count_present":int(any(v not in c.train_values for v in (n,m,k))),
            "aligned_symbol_accuracy_cycles_2_4":float(correct[1:4].mean()),
            "aligned_symbol_accuracy_cycles_5_6":float(correct[4:6].mean()),
            "exact_cycle_fraction_cycles_2_4":float(correct[1:4].all(axis=1).mean()),
            "exact_cycle_fraction_cycles_5_6":float(correct[4:6].all(axis=1).mean()),
        })
    early=np.stack(first)
    late=np.stack(second)
    write_table(dirs["tables"] / "fig5c_accuracy_by_allocation.csv",audit)
    all_scores,ea,la=score_progress(early,late,min_raw_range)
    train_indices=[i for i,alloc in enumerate(allocs) if alloc in trained]
    trained_scores,_,_=score_progress(early[train_indices],late[train_indices],min_raw_range)
    write_table(dirs["tables"] / "fig5c_progress_scores_all_allocations.csv",all_scores)
    write_table(dirs["tables"] / "fig5c_progress_scores_trained_allocations.csv",trained_scores)

    selected_scores=all_scores if rank_on=="all" else trained_scores
    if rank_on=="trained":
        plotted_alloc=[allocs[i] for i in train_indices]
        plot_early,plot_late=early[train_indices],late[train_indices]
        en,_=normalise_shapes(plot_early);ln,_=normalise_shapes(plot_late)
    else:
        plotted_alloc=allocs
        en,ln=ea,la
    eligible=[r for r in selected_scores if r["eligible"]]
    if not eligible:
        raise RuntimeError("No sufficiently active progress-neuron candidates. "
                           "Inspect the checkpoint and, if justified, try a lower --min_raw_range.")
    eligible.sort(key=lambda r:(r["worst_window_shape_r2"],
                                r["worst_window_median_r"]),reverse=True)
    best=[int(r["unit"]) for r in eligible[:num_units]]
    taken=set(best)
    worst=[int(r["unit"]) for r in eligible[::-1] if int(r["unit"]) not in taken][:num_units]
    lookup={r["unit"]:r for r in selected_scores}
    rows=[]
    for group,selected in (("more_progress_like",best),("less_progress_like",worst)):
        for order,unit in enumerate(selected,1):
            rows.append({"group":group,"rank":order,**lookup[unit]})
    write_table(dirs["tables"] / "fig5c_selected_progress_units.csv",rows)
    np.savez_compressed(dirs["tables"] / "fig5c_actual_progress_activity.npz",
                        allocations=np.asarray(allocs),early_raw=early,late_raw=late,
                        early_normalised=ea,late_normalised=la,
                        fillers=np.asarray(fillers),total=np.asarray(total))

    if len(best) < 2 or len(worst) < 2:
        raise RuntimeError("Figure 5c requires two eligible units per group")
    plot_progress_comparison(ln, plotted_alloc, best[:2], worst[:2], dirs["figures"])
    return {"n_allocations_all":len(allocs),"n_allocations_trained":len(trained),
            "best_units":best,"less_progress_like_units":worst,"rank_on":rank_on,
            "min_raw_range":min_raw_range}




def load_existing_checkpoint(path,device):
    if not path.is_file():
        raise FileNotFoundError(path)
    try:
        saved=torch.load(path,map_location="cpu",weights_only=True)
    except TypeError:
        saved=torch.load(path,map_location="cpu")
    state=saved.get("model_state_dict",saved.get("state_dict"))
    if not isinstance(state,dict):
        raise ValueError("Checkpoint missing model_state_dict/state_dict")
    hidden=int(state["rnn.weight_hh_l0"].shape[0])
    input_dim=int(state["rnn.weight_ih_l0"].shape[1])
    outputs=int(state["fc.weight"].shape[0])
    if input_dim!=15 or outputs!=12:
        raise ValueError(f"Expected continuous ABC checkpoint with 15 inputs and 12 outputs; "
                         f"found input={input_dim}, output={outputs}")
    saved_cfg=saved.get("config",{})
    if not isinstance(saved_cfg,dict):
        raise ValueError("Checkpoint missing saved configuration dictionary")
    fields=set(ExperimentConfig.__dataclass_fields__)
    defaults={k:v for k,v in saved_cfg.items() if k in fields}
    cfg=ExperimentConfig(**defaults)
    cfg.hidden_size=hidden
    model=VanillaRNN(15,hidden,12).to(device)
    model.load_state_dict(state,strict=True)
    model.eval()
    return model,cfg,saved


def paper_figures_for_checkpoint(model,c,device,checkpoint,root,
                                 example_condition,cycles,pca_basis,
                                 progress_total,progress_fillers,rank_on,
                                 min_raw_range,num_units,plot_pc34=False):
    if cycles<6:
        raise ValueError("Both manuscript panels require at least 6 cycles")
    valid_paper_condition(example_condition,c)
    if any(v not in range(4) for v in progress_fillers):
        raise ValueError("Progress-analysis filler indices must be 0..3")
    dirs={"root":root,"figures":root/"figures","tables":root/"tables"}
    for p in dirs.values():
        p.mkdir(parents=True,exist_ok=True)
    print("\nGenerating Figure 5b,c from actual RNN activity...",flush=True)
    states, prediction, target, cycle_metrics, fractions, projected=plot_figure_b_pca(
        model,c,device,example_condition,cycles,pca_basis,dirs)
    if plot_pc34:
        plot_figure_b_pc34(projected,fractions,example_condition,cycles,dirs)
    units=plot_figure_b_units(states,example_condition,cycles,dirs)
    progress_info=plot_figure_c_progress(
        model,c,device,cycles,progress_total,progress_fillers,rank_on,
        min_raw_range,num_units,dirs)
    provenance={
        "checkpoint":str(checkpoint.resolve()),
        "checkpoint_sha256":checkpoint_sha256(checkpoint),
        "figures_generated_from_actual_checkpoint":True,
        "paper_figure_cycles":cycles,
        "example_condition_zero_based":list(example_condition),
        "example_condition_all_tokens_accuracy":float((prediction==target).mean()),
        "pca_basis":pca_basis,
        "pca_shared_across_cycles":True,
        "pca_cycle_boundary_segments_are_true_sequential_transitions":True,
        "pca_fit_averaged_before_projection":False,
        "pca_explained_variance_PC1_to_PC4":fractions[:4].tolist(),
        "pc34_figures_generated":bool(plot_pc34),
        "phase_colours":"instructed phases, not predicted phase labels",
        "progress_total_cycle_length":progress_total,
        "progress_fillers_zero_based":list(progress_fillers),
        "progress_ranking":progress_info,
        "progress_method":"LOAO R2 over min-max-normalised within-cycle trajectories, "
                          "rank by lower score of early cycles 2-4 and late cycles 5-6",
        "limitations":[
            "Fixed-total cycle-progress consistency may also reflect elapsed timestep",
            "Independent per-allocation shape normalisation removes amplitude differences",
            "Filler identities are fixed: symbol independence has not been tested",
            "Displayed example can have prediction errors; inspect accuracy CSVs",
            "Cycle-progress/comparison graph titles denote relative ranking, not validated neuron types",
        ],
        "outputs_are_recorded_or_derived_from_real_checkpoint":True,

    }
    (root/"paper_analysis_manifest.json").write_text(json.dumps(provenance,indent=2))
    return dirs


def run_final_experiment(args):
    c=ExperimentConfig(
        seed=args.seed,output_dir=args.output_dir,overwrite=args.overwrite,
        hidden_size=args.hidden_size,batch_size=args.batch_size,
        num_updates=args.num_updates,lr=args.lr,
        adamw_weight_decay=args.adamw_weight_decay,
        min_train_cycles=args.min_train_cycles,max_train_cycles=args.max_train_cycles,
        eval_horizons=tuple(args.eval_horizons),evaluate_every=args.evaluate_every,
        eval_max_conditions=args.eval_max_conditions,
        final_eval_max_conditions=(None if args.final_eval_max_conditions == -1
                                   else args.final_eval_max_conditions),
        eval_batch_size=args.eval_batch_size,
        analysis_cycles=args.cycles,device=args.device,
    )
    validate_config(c)
    set_seed(c.seed)
    device=torch.device("cuda" if c.device=="auto" and torch.cuda.is_available()
                        else "cpu" if c.device=="auto" else c.device)
    dirs=ensure_dirs(c)
    splits=build_splits(c)
    pools=splits["condition_pools"]
    model=VanillaRNN(INPUT_SIZE,c.hidden_size,VOCAB_SIZE).to(device)
    criterion=nn.CrossEntropyLoss(ignore_index=PAD)
    optimizer=torch.optim.AdamW(model.parameters(),lr=c.lr,
                                weight_decay=c.adamw_weight_decay)
    config_dump=asdict(c)
    config_dump.update({"actual_device":str(device),"input_size":15,"output_size":12,
                       "no_STOP":True,"no_cycle_counter_input":True,
                       "training_minibatch_cycle_count_random":True,
                       "testing_horizon_is_not_input_to_model":True,
                       "split_sizes":{k:len(v) for k,v in pools.items()},
                       "checkpoint_selection":"last training update (no early stopping)"})
    (dirs["root"]/"config.json").write_text(json.dumps(config_dump,indent=2))
    (dirs["root"]/"split_metadata.json").write_text(json.dumps(
        {k:v for k,v in splits.items() if k!="condition_pools"},indent=2))
    print("ABCABC continuous loop | 100-unit default ReLU RNN | no STOP",flush=True)
    print(f"Seed={c.seed}, learning rate={c.lr}, updates={c.num_updates}, device={device}")
    print(f"Train {c.min_train_cycles}-{c.max_train_cycles} cycles; "
          f"evaluate horizons {c.eval_horizons}. Output {dirs['root']}",flush=True)
    loss_rows=[];history_rows=[]
    for update in range(1,c.num_updates+1):
        model.train()

        batch=random.choices(pools["train"],k=c.batch_size)
        x,y,lengths=make_training_batch(batch,c,device)
        logits,states,_=model(x,lengths)
        ce=criterion(logits.transpose(1,2).contiguous(),y)
        regularizer=reg_loss(model,states,lengths,c)
        loss=ce+regularizer
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        loss_rows.append({"update":update,"loss":float(loss.item()),
                          "cross_entropy":float(ce.item()),
                          "regularisation":float(regularizer.item())})
        if update % c.evaluate_every==0 or update==c.num_updates:
            current,_=evaluate_all(model,pools,c,device,c.eval_max_conditions,400)
            history_rows.extend({"update":update,**row} for row in current)
            s=next(v for v in current if v["split"]=="train" and
                   v["cycles"]==max(c.eval_horizons))
            print(f"Update {update:5d}/{c.num_updates} | loss={loss.item():.4f} "
                  f"| train/{max(c.eval_horizons)} aligned={s['token_accuracy']:.3f}",
                  flush=True)
    checkpoint=dirs["checkpoints"]/"abc_continuous_rnn_final.pt"
    torch.save({"update":c.num_updates,"model_state_dict":model.state_dict(),
                "optimizer_state_dict":optimizer.state_dict(),"config":asdict(c),
                "token_names":TOKEN_NAMES,"count_splits":splits["count_splits"],
                "filler_splits":splits["filler_splits"],
                "split_definitions":SPLIT_DEFS},checkpoint)
    write_table(dirs["tables"]/"training_loss.csv",loss_rows)
    write_table(dirs["tables"]/"eval_history.csv",history_rows)
    final,cycle_profile=evaluate_all(model,pools,c,device,c.final_eval_max_conditions,
                                     1400,collect_cycles=True)
    write_table(dirs["tables"]/"final_summary_by_horizon.csv",final)
    write_table(dirs["tables"]/"final_per_cycle_metrics.csv",cycle_profile)
    write_examples(dirs["tables"]/"actual_vs_predicted_examples.txt",model,pools,c,device)
    paper_figures_for_checkpoint(model,c,device,checkpoint,dirs["root"],
        tuple(args.example_condition),args.cycles,args.pca_basis,
        args.progress_total,tuple(args.progress_fillers),args.progress_rank_on,
        args.min_raw_range,args.progress_num_units,args.plot_pc34)
    print(f"\nFinished. Checkpoint {checkpoint}")
    print(f"Paper figures {dirs['figures']}",flush=True)


def replot_checkpoint(args):
    checkpoint=Path(args.plot_only_checkpoint)
    device=torch.device("cuda" if args.device=="auto" and torch.cuda.is_available()
                        else "cpu" if args.device=="auto" else args.device)
    model,c,saved=load_existing_checkpoint(checkpoint,device)
    if args.output_dir:
        out=Path(args.output_dir)
        # Do not silently overwrite earlier paper figures.
        if out.exists() and any(out.iterdir()) and not args.overwrite:
            raise FileExistsError(f"Plot output folder is nonempty: {out}. "
                                  "Use a new output folder or --overwrite.")
        if out.exists() and any(out.iterdir()) and args.overwrite:
            shutil.rmtree(out)
    else:
        out=checkpoint.parent.parent/"paper_figures_posthoc"
        if out.exists() and any(out.iterdir()) and not args.overwrite:
            raise FileExistsError(f"Posthoc folder already exists: {out}. "
                                  "Specify a new --output_dir")
        if out.exists() and args.overwrite:
            shutil.rmtree(out)
    out.mkdir(parents=True,exist_ok=True)
    print(f"Loaded checkpoint: {checkpoint} (update {saved.get('update','unknown')})")
    print("Plot-only mode: training is NOT run",flush=True)
    paper_figures_for_checkpoint(model,c,device,checkpoint,out,
        tuple(args.example_condition),args.cycles,args.pca_basis,
        args.progress_total,tuple(args.progress_fillers),args.progress_rank_on,
        args.min_raw_range,args.progress_num_units,args.plot_pc34)
    print(f"Done. Plots: {out/'figures'}",flush=True)


def parse_paper_cli():
    p=argparse.ArgumentParser(description=__doc__,
                              formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--plot_only_checkpoint",type=str,default=None,
                   help="Load existing model checkpoint and make figures; no training")
    p.add_argument("--output_dir",type=str,default=None)
    p.add_argument("--overwrite",action="store_true")
    p.add_argument("--seed",type=int,default=0)
    p.add_argument("--num_updates",type=int,default=15000)
    p.add_argument("--hidden_size",type=int,default=100)
    p.add_argument("--batch_size",type=int,default=64)
    p.add_argument("--lr",type=float,default=1e-3)
    p.add_argument("--adamw_weight_decay",type=float,default=1e-4)
    p.add_argument("--min_train_cycles",type=int,default=3)
    p.add_argument("--max_train_cycles",type=int,default=4)
    p.add_argument("--eval_horizons",type=int,nargs="+",default=[3,4,5,6])
    p.add_argument("--evaluate_every",type=int,default=250)
    p.add_argument("--eval_max_conditions",type=int,default=64)
    p.add_argument("--final_eval_max_conditions",type=int,default=100,
                   help="Use -1 to evaluate all conditions (potentially slow)")
    p.add_argument("--eval_batch_size",type=int,default=16)
    p.add_argument("--example_condition",type=int,nargs=6,
                   default=[7,3,5,0,0,1],
                   metavar=("N","M","K","A_ID","B_ID","C_ID"))
    p.add_argument("--cycles",type=int,default=6)
    p.add_argument("--pca_basis",choices=["same_total","selected"],
                   default="selected")
    p.add_argument("--plot_pc34", action="store_true", default=True,
                   help="Export PC3/PC4 grid and overlay (enabled by default)")
    p.add_argument("--no_plot_pc34", action="store_false", dest="plot_pc34",
                   help="Skip optional PC3/PC4 figures")
    p.add_argument("--progress_total",type=int,default=12)
    p.add_argument("--progress_fillers",type=int,nargs=3,default=[0,0,1])
    p.add_argument("--progress_rank_on",choices=["all","trained"],default="all")
    p.add_argument("--min_raw_range",type=float,default=.1)
    p.add_argument("--progress_num_units",type=int,default=2)
    p.add_argument("--device",choices=["cpu","cuda","auto"],default="cpu")
    p.add_argument("--threads",type=int,default=2)
    args=p.parse_args()
    if args.cycles<6: p.error("--cycles must be at least 6 for manuscript figure panels")
    if args.progress_total<3:p.error("--progress_total must be >=3")
    if args.progress_num_units<1:p.error("--progress_num_units must be >=1")
    if args.min_raw_range<0:p.error("--min_raw_range must be nonnegative")
    if args.threads<1:p.error("--threads must be positive")
    if args.evaluate_every<1:p.error("--evaluate_every must be positive")
    return args


if __name__=="__main__":
    args=parse_paper_cli()
    torch.set_num_threads(args.threads)
    if args.plot_only_checkpoint:
        replot_checkpoint(args)
    else:
        run_final_experiment(args)
