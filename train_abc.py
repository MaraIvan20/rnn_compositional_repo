#!/usr/bin/env python3
"""Train and evaluate the ABC sequence-generation RNN (Figure 1).

The instruction is presented at every timestep. The target contains ordered
symbol repetitions followed by STOP. Training uses supervised sequence loss;
free-rollout evaluation does not feed output tokens back to the network.
The default rollout cap is n + m + k + extra_steps. Exports model checkpoints,
split definitions and recorded aligned-accuracy histories. See README for commands."""

from __future__ import annotations

import argparse
import csv
import itertools
import json
import random
import shutil
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence


# ============================================================
# Tokens and task constants
# ============================================================

A1, A2, A3, A4 = 0, 1, 2, 3
B1, B2, B3, B4 = 4, 5, 6, 7
C1, C2, C3, C4 = 8, 9, 10, 11
STOP = 12

A_TOKENS = [A1, A2, A3, A4]
B_TOKENS = [B1, B2, B3, B4]
C_TOKENS = [C1, C2, C3, C4]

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

# Padding token for targets only. It is not an output class.
PAD = 13

Condition = Tuple[int, int, int, int, int, int]
CountTriple = Tuple[int, int, int]
FillerTriple = Tuple[int, int, int]

SPLIT_ORDER = [
    "train",
    "count_interpolation",
    "compositional",
    "count_plus_compositional",
    "extrapolation",
    "extrapolation_plus_compositional",
]

SPLIT_LABELS = {
    "train": "Train",
    "count_interpolation": "Count interpolation",
    "compositional": "Compositional",
    "count_plus_compositional": "Count + compositional",
    "extrapolation": "Extrapolation",
    "extrapolation_plus_compositional": "Extrapolation + compositional",
}

SPLIT_LABELS_SHORT = {
    "train": "Train",
    "count_interpolation": "Count\ninterp.",
    "compositional": "Comp.",
    "count_plus_compositional": "Count+\ncomp.",
    "extrapolation": "Extra.",
    "extrapolation_plus_compositional": "Extra+\ncomp.",
}


# ============================================================
# Configuration
# ============================================================

@dataclass
class ExperimentConfig:
    seed: int = 0
    output_dir: Optional[str] = None
    overwrite: bool = False

    # Counts and splits.
    max_n: int = 10
    max_m: int = 10
    max_k: int = 10
    train_values: Tuple[int, ...] = (1, 2, 3, 5, 7, 8, 9)
    interpolation_values: Tuple[int, ...] = (4, 6)
    heldout_rule: str = "balanced_mod4"

    # Model/training.
    hidden_size: int = 100
    batch_size: int = 64
    num_updates: int = 4000
    lr: float = 1e-3
    adamw_weight_decay: float = 1e-4

    # Optional explicit regularisation terms.
    # Defaults reproduce the original model: no explicit activity/weight penalties,
    # only AdamW weight decay.
    lambda_weight_l2: float = 0.0
    lambda_weight_l1: float = 0.0
    lambda_activity_l2: float = 0.0
    lambda_activity_l1: float = 0.0

    # Evaluation.
    evaluate_every: int = 50
    eval_max_conditions: int = 1000
    final_eval_max_conditions: Optional[int] = None
    free_rollout_extra_steps: int = 5

    # Plot/output.
    make_plots: bool = False
    qualitative_examples_per_split: int = 5


# ============================================================
# Reproducibility and IO
# ============================================================

def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def _format_float_for_name(value: float) -> str:
    """Compact float formatting for safe run folder names."""
    if value == 0:
        return "0"
    text = f"{value:.0e}" if abs(value) < 1e-2 else f"{value:g}"
    text = text.replace("e-0", "e-").replace("e+0", "e").replace(".", "p")
    return text


def make_default_output_dir(config: ExperimentConfig) -> Path:
    """Create a readable default run directory from the key experimental settings."""
    reg_tags = []


    if config.adamw_weight_decay != 1e-4:
        reg_tags.append(f"adamwd{_format_float_for_name(config.adamw_weight_decay)}")
    if config.lambda_weight_l2:
        reg_tags.append(f"wL2{_format_float_for_name(config.lambda_weight_l2)}")
    if config.lambda_weight_l1:
        reg_tags.append(f"wL1{_format_float_for_name(config.lambda_weight_l1)}")
    if config.lambda_activity_l2:
        reg_tags.append(f"aL2{_format_float_for_name(config.lambda_activity_l2)}")
    if config.lambda_activity_l1:
        reg_tags.append(f"aL1{_format_float_for_name(config.lambda_activity_l1)}")

    prefix = "baseline" if len(reg_tags) == 0 else "reg_" + "_".join(reg_tags)
    return Path("abc_rnn_runs") / f"{prefix}_h{config.hidden_size}_seed{config.seed}"


def make_unique_output_dir(base_dir: Path) -> Path:
    """Return base_dir if available; otherwise append _run002, _run003, ..."""
    if not base_dir.exists() or not any(base_dir.iterdir()):
        return base_dir

    for idx in range(2, 10000):
        candidate = base_dir.with_name(f"{base_dir.name}_run{idx:03d}")
        if not candidate.exists() or not any(candidate.iterdir()):
            return candidate

    raise RuntimeError(f"Could not find an unused output directory based on {base_dir}")


def ensure_output_dirs(config: ExperimentConfig) -> Dict[str, Path]:
    explicit_output_dir = config.output_dir is not None and str(config.output_dir).strip() != ""
    base_dir = Path(config.output_dir) if explicit_output_dir else make_default_output_dir(config)

    if explicit_output_dir:
        output_dir = base_dir
        if output_dir.exists() and any(output_dir.iterdir()):
            if not config.overwrite:
                raise FileExistsError(
                    f"Output directory already exists and is not empty: {output_dir}\n"
                    "Use a new --output_dir or pass --overwrite."
                )
            shutil.rmtree(output_dir)
    else:

        output_dir = make_unique_output_dir(base_dir)

    config.output_dir = str(output_dir)

    dirs = {
        "output": output_dir,
        "figures": output_dir / "figures",
        "checkpoints": output_dir / "checkpoints",
        "tables": output_dir / "tables",
    }
    for directory in dirs.values():
        directory.mkdir(parents=True, exist_ok=True)
    return dirs


def write_csv_dicts(path: Path, rows: List[Dict]) -> None:
    if not rows:
        return
    fieldnames = list(rows[0].keys())
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def save_json(path: Path, obj: dict) -> None:
    with path.open("w") as f:
        json.dump(obj, f, indent=2)


def pretty_sequence(seq: Sequence[int]) -> str:
    return " ".join(TOKEN_NAMES.get(int(token), str(int(token))) for token in seq)


# ============================================================
# Split construction
# ============================================================

def build_count_splits(config: ExperimentConfig) -> Tuple[set, set, set]:
    """Build train, interpolation, and extrapolation count triples."""
    train_values = set(config.train_values)
    inter_values = set(config.interpolation_values)
    in_range_values = train_values | inter_values

    train_nmk_triples = set()
    test_inter_nmk_triples = set()
    test_extra_nmk_triples = set()

    for n, m, k in itertools.product(
        range(1, config.max_n + 1),
        range(1, config.max_m + 1),
        range(1, config.max_k + 1),
    ):
        if n in train_values and m in train_values and k in train_values:
            train_nmk_triples.add((n, m, k))
        elif n in in_range_values and m in in_range_values and k in in_range_values:
            # At least one count is an interpolation value, and none is 10.
            test_inter_nmk_triples.add((n, m, k))
        else:
            # In this setup, these are count-10 cases: at least one count is 10.
            test_extra_nmk_triples.add((n, m, k))

    return train_nmk_triples, test_inter_nmk_triples, test_extra_nmk_triples


def build_filler_splits(config: ExperimentConfig) -> Tuple[set, set]:
    """Build seen and held-out ABC filler triples."""
    all_filler_triples = set(itertools.product(range(4), range(4), range(4)))

    if config.heldout_rule == "balanced_mod4":
        heldout_filler_triples = {
            (a_id, b_id, c_id)
            for (a_id, b_id, c_id) in all_filler_triples
            if (a_id + b_id + c_id) % 4 == 0
        }
    else:
        raise ValueError(f"Unknown heldout_rule: {config.heldout_rule}")

    train_filler_triples = all_filler_triples - heldout_filler_triples
    return train_filler_triples, heldout_filler_triples


def make_conditions(
    count_triples: Iterable[CountTriple],
    filler_triples: Iterable[FillerTriple],
) -> set:
    return {
        (n, m, k, a_id, b_id, c_id)
        for (n, m, k) in count_triples
        for (a_id, b_id, c_id) in filler_triples
    }


def check_split_sanity(
    split_conditions: Dict[str, set],
    train_filler_triples: set,
    heldout_filler_triples: set,
) -> None:
    """Basic checks to avoid accidental leakage."""
    assert train_filler_triples.isdisjoint(heldout_filler_triples)
    train_conditions = split_conditions["train"]

    for split_name, conditions in split_conditions.items():
        if split_name == "train":
            continue
        overlap = train_conditions.intersection(conditions)
        assert len(overlap) == 0, f"Leakage: {split_name} overlaps with train."

    # Every individual filler appears in both training and held-out triples.
    assert {a for a, _, _ in train_filler_triples} == {0, 1, 2, 3}
    assert {b for _, b, _ in train_filler_triples} == {0, 1, 2, 3}
    assert {c for _, _, c in train_filler_triples} == {0, 1, 2, 3}
    assert {a for a, _, _ in heldout_filler_triples} == {0, 1, 2, 3}
    assert {b for _, b, _ in heldout_filler_triples} == {0, 1, 2, 3}
    assert {c for _, _, c in heldout_filler_triples} == {0, 1, 2, 3}


def build_all_splits(config: ExperimentConfig) -> Dict:
    train_nmk, inter_nmk, extra_nmk = build_count_splits(config)
    train_fillers, heldout_fillers = build_filler_splits(config)

    split_conditions = {
        "train": make_conditions(train_nmk, train_fillers),
        "count_interpolation": make_conditions(inter_nmk, train_fillers),
        "compositional": make_conditions(train_nmk, heldout_fillers),
        "count_plus_compositional": make_conditions(inter_nmk, heldout_fillers),
        "extrapolation": make_conditions(extra_nmk, train_fillers),
        "extrapolation_plus_compositional": make_conditions(extra_nmk, heldout_fillers),
    }

    check_split_sanity(split_conditions, train_fillers, heldout_fillers)

    condition_pools = {
        split_name: tuple(sorted(conditions))
        for split_name, conditions in split_conditions.items()
    }

    return {
        "train_nmk_triples": train_nmk,
        "test_inter_nmk_triples": inter_nmk,
        "test_extra_nmk_triples": extra_nmk,
        "train_filler_triples": train_fillers,
        "heldout_filler_triples": heldout_fillers,
        "split_conditions": split_conditions,
        "condition_pools": condition_pools,
    }


# ============================================================
# Data generation
# ============================================================

def make_example_from_condition(
    condition: Condition,
    config: ExperimentConfig,
) -> Tuple[torch.Tensor, torch.Tensor]:
    n, m, k, a_id, b_id, c_id = condition

    instr = torch.zeros(INPUT_SIZE, dtype=torch.float32)
    instr[0] = n / config.max_n
    instr[1] = m / config.max_m
    instr[2] = k / config.max_k

    a_offset = 3
    b_offset = 3 + NUM_A_FILLERS
    c_offset = 3 + NUM_A_FILLERS + NUM_B_FILLERS

    instr[a_offset + a_id] = 1.0
    instr[b_offset + b_id] = 1.0
    instr[c_offset + c_id] = 1.0

    target = torch.tensor(
        [A_TOKENS[a_id]] * n
        + [B_TOKENS[b_id]] * m
        + [C_TOKENS[c_id]] * k
        + [STOP],
        dtype=torch.long,
    )
    return instr, target


def generate_batch(
    batch_size: int,
    conditions: Sequence[Condition],
    config: ExperimentConfig,
) -> Tuple[List[torch.Tensor], List[torch.Tensor]]:
    instrs, targets = [], []
    for _ in range(batch_size):
        condition = random.choice(conditions)
        instr, target = make_example_from_condition(condition, config)
        instrs.append(instr)
        targets.append(target)
    return instrs, targets


def pad_batch(
    instrs: Sequence[torch.Tensor],
    targets: Sequence[torch.Tensor],
    device: torch.device,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    batch_size = len(instrs)
    lengths = torch.tensor([len(target) for target in targets], dtype=torch.long)
    max_len = int(lengths.max().item())

    x_batch = torch.zeros(batch_size, max_len, INPUT_SIZE, dtype=torch.float32)
    target_batch = torch.full((batch_size, max_len), PAD, dtype=torch.long)

    for i, (instr, target) in enumerate(zip(instrs, targets)):
        seq_len = len(target)
        # The same instruction is provided at every supervised timestep.
        x_batch[i, :seq_len, :] = instr.unsqueeze(0).repeat(seq_len, 1)
        target_batch[i, :seq_len] = target

    return x_batch.to(device), target_batch.to(device), lengths.to(device)


# ============================================================
# Model
# ============================================================

class VanillaRNN(nn.Module):
    """A simple ReLU RNN followed by a linear readout."""

    def __init__(self, input_size: int, hidden_size: int, output_size: int):
        super().__init__()
        self.rnn = nn.RNN(
            input_size=input_size,
            hidden_size=hidden_size,
            batch_first=True,
            nonlinearity="relu",
        )
        self.fc = nn.Linear(hidden_size, output_size)

    def forward(
        self,
        x: torch.Tensor,
        lengths: torch.Tensor,
        h0: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        packed = pack_padded_sequence(
            x,
            lengths.cpu(),
            batch_first=True,
            enforce_sorted=False,
        )
        packed_out, hn = self.rnn(packed, h0)
        h_seq, _ = pad_packed_sequence(packed_out, batch_first=True)
        logits = self.fc(h_seq)
        return logits, h_seq, hn


# ============================================================
# Regularisation
# ============================================================

def weight_penalty(model: nn.Module, power: int = 2) -> torch.Tensor:
    """Mean L1/L2 penalty on trainable weight parameters only; biases excluded."""
    penalties = []
    for name, param in model.named_parameters():
        if param.requires_grad and "weight" in name:
            if power == 1:
                penalties.append(param.abs().mean())
            elif power == 2:
                penalties.append(param.pow(2).mean())
            else:
                raise ValueError("power must be 1 or 2")

    if not penalties:
        return torch.zeros((), device=next(model.parameters()).device)
    return torch.stack(penalties).mean()


def activity_penalty(h_seq: torch.Tensor, lengths: torch.Tensor, power: int = 2) -> torch.Tensor:
    """Mean L1/L2 hidden-activity penalty over valid, unpadded timesteps."""
    max_len = h_seq.size(1)
    time = torch.arange(max_len, device=h_seq.device).unsqueeze(0)
    mask = (time < lengths.unsqueeze(1)).float().unsqueeze(-1)

    valid_count = (mask.sum() * h_seq.size(-1)).clamp_min(1.0)

    if power == 1:
        return (h_seq.abs() * mask).sum() / valid_count
    if power == 2:
        return (h_seq.pow(2) * mask).sum() / valid_count
    raise ValueError("power must be 1 or 2")


def compute_regularisation_loss(
    model: nn.Module,
    h_seq: torch.Tensor,
    lengths: torch.Tensor,
    config: ExperimentConfig,
) -> Dict[str, torch.Tensor]:
    device = h_seq.device
    zero = torch.zeros((), device=device)

    w_l2 = weight_penalty(model, power=2) if config.lambda_weight_l2 != 0 else zero
    w_l1 = weight_penalty(model, power=1) if config.lambda_weight_l1 != 0 else zero
    a_l2 = activity_penalty(h_seq, lengths, power=2) if config.lambda_activity_l2 != 0 else zero
    a_l1 = activity_penalty(h_seq, lengths, power=1) if config.lambda_activity_l1 != 0 else zero

    weighted = (
        config.lambda_weight_l2 * w_l2
        + config.lambda_weight_l1 * w_l1
        + config.lambda_activity_l2 * a_l2
        + config.lambda_activity_l1 * a_l1
    )

    return {
        "weight_l2": w_l2,
        "weight_l1": w_l1,
        "activity_l2": a_l2,
        "activity_l1": a_l1,
        "weighted_regularisation": weighted,
    }


# ============================================================
# Free-rollout evaluation
# ============================================================

@torch.no_grad()
def decode_freely(
    model: nn.Module,
    condition: Condition,
    config: ExperimentConfig,
    device: torch.device,
) -> Tuple[List[int], List[int]]:
    """
    Free rollout until STOP or safety cutoff.

    The previous predicted token is not fed back. The same instruction vector is
    provided at every timestep; recurrent state carries sequence progress.
    """
    model.eval()
    n, m, k, *_ = condition
    max_steps = n + m + k + config.free_rollout_extra_steps

    instr, target = make_example_from_condition(condition, config)
    instr = instr.to(device)
    x_step = instr.view(1, 1, -1)

    h = None
    pred = []

    for _ in range(max_steps):
        out, h = model.rnn(x_step, h)
        logits = model.fc(out[:, 0, :])
        token = int(logits.argmax(dim=-1).item())
        pred.append(token)
        if token == STOP:
            break

    return pred, target.cpu().tolist()


def aligned_token_accuracy(pred: Sequence[int], target: Sequence[int]) -> float:
    """Position-wise token accuracy with missing/extra positions counted wrong."""
    max_len = max(len(pred), len(target))
    if max_len == 0:
        return 1.0
    correct = 0
    for i in range(max_len):
        p = pred[i] if i < len(pred) else None
        t = target[i] if i < len(target) else None
        correct += int(p == t)
    return correct / max_len


def sample_conditions(
    conditions: Sequence[Condition],
    max_items: Optional[int],
    seed: int,
) -> Tuple[Condition, ...]:
    conditions = tuple(conditions)
    if max_items is None or len(conditions) <= max_items:
        return conditions
    rng = random.Random(seed)
    return tuple(rng.sample(conditions, max_items))


@torch.no_grad()
def evaluate_free_rollout(
    model: nn.Module,
    conditions: Sequence[Condition],
    config: ExperimentConfig,
    device: torch.device,
    max_items: Optional[int],
    seed: int,
) -> Dict[str, float]:
    eval_conditions = sample_conditions(conditions, max_items=max_items, seed=seed)

    if len(eval_conditions) == 0:
        return {
            "num_eval_conditions": 0,
            "aligned_token_accuracy": float("nan"),
            "aligned_token_error": float("nan"),
            "exact_match_accuracy_diagnostic": float("nan"),
            "stop_accuracy_diagnostic": float("nan"),
            "length_accuracy_diagnostic": float("nan"),
            "mean_pred_length_diagnostic": float("nan"),
            "mean_target_length_diagnostic": float("nan"),
        }

    aligned_accs = []
    exact_correct = 0
    stop_correct = 0
    length_correct = 0
    pred_lengths = []
    target_lengths = []

    for condition in eval_conditions:
        pred, target = decode_freely(model, condition, config, device)
        aligned_accs.append(aligned_token_accuracy(pred, target))
        exact_correct += int(pred == target)
        stop_correct += int(len(pred) > 0 and pred[-1] == STOP)
        length_correct += int(len(pred) == len(target))
        pred_lengths.append(len(pred))
        target_lengths.append(len(target))

    aligned_acc = float(np.mean(aligned_accs))
    return {
        "num_eval_conditions": len(eval_conditions),
        "aligned_token_accuracy": aligned_acc,
        "aligned_token_error": 1.0 - aligned_acc,
        # Diagnostics are saved but not plotted as the main paper metric.
        "exact_match_accuracy_diagnostic": exact_correct / len(eval_conditions),
        "stop_accuracy_diagnostic": stop_correct / len(eval_conditions),
        "length_accuracy_diagnostic": length_correct / len(eval_conditions),
        "mean_pred_length_diagnostic": float(np.mean(pred_lengths)),
        "mean_target_length_diagnostic": float(np.mean(target_lengths)),
    }


def evaluate_all_splits(
    model: nn.Module,
    condition_pools: Dict[str, Sequence[Condition]],
    config: ExperimentConfig,
    device: torch.device,
    max_items: Optional[int],
    seed_offset: int,
) -> Dict[str, float]:
    row: Dict[str, float] = {}
    for i, split_name in enumerate(SPLIT_ORDER):
        metrics = evaluate_free_rollout(
            model=model,
            conditions=condition_pools[split_name],
            config=config,
            device=device,
            max_items=max_items,
            seed=seed_offset + i,
        )
        for metric_name, value in metrics.items():
            row[f"{split_name}_{metric_name}"] = value
    return row


# ============================================================
# Saving checkpoints and qualitative examples
# ============================================================

def save_checkpoint(
    path: Path,
    model: nn.Module,
    optimizer: optim.Optimizer,
    update: int,
    config: ExperimentConfig,
    split_data: Dict,
    eval_row: Optional[Dict[str, float]] = None,
) -> None:
    torch.save(
        {
            "update": update,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "config": asdict(config),
            "eval_row": eval_row,
            "token_names": TOKEN_NAMES,
            "train_nmk_triples": sorted(split_data["train_nmk_triples"]),
            "test_inter_nmk_triples": sorted(split_data["test_inter_nmk_triples"]),
            "test_extra_nmk_triples": sorted(split_data["test_extra_nmk_triples"]),
            "train_filler_triples": sorted(split_data["train_filler_triples"]),
            "heldout_filler_triples": sorted(split_data["heldout_filler_triples"]),
            "split_conditions": {
                name: sorted(list(conditions))
                for name, conditions in split_data["split_conditions"].items()
            },
        },
        path,
    )


def write_qualitative_examples(
    path: Path,
    model: nn.Module,
    condition_pools: Dict[str, Sequence[Condition]],
    config: ExperimentConfig,
    device: torch.device,
) -> None:
    lines = ["Qualitative free-rollout examples\n", "=" * 80 + "\n\n"]
    for split_name in SPLIT_ORDER:
        examples = sample_conditions(
            condition_pools[split_name],
            max_items=config.qualitative_examples_per_split,
            seed=900 + config.seed,
        )
        lines.append(f"\n{split_name}\n")
        lines.append("-" * len(split_name) + "\n")
        for condition in examples:
            n, m, k, a_id, b_id, c_id = condition
            pred, target = decode_freely(model, condition, config, device)
            lines.append(
                f"(n={n}, m={m}, k={k}, "
                f"A=A{a_id + 1}, B=B{b_id + 1}, C=C{c_id + 1})\n"
            )
            lines.append(f"pred: {pretty_sequence(pred)}\n")
            lines.append(f"tgt:  {pretty_sequence(target)}\n")
            lines.append(f"exact diagnostic: {pred == target}\n")
            lines.append(f"aligned token accuracy: {aligned_token_accuracy(pred, target):.4f}\n\n")
    path.write_text("".join(lines))


# ============================================================
# Training and evaluation

def run_experiment(config: ExperimentConfig) -> None:
    set_seed(config.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dirs = ensure_output_dirs(config)

    split_data = build_all_splits(config)
    condition_pools = split_data["condition_pools"]
    train_pool = condition_pools["train"]

    config_dict = asdict(config)
    config_dict.update({
        "device": str(device),
        "input_size": INPUT_SIZE,
        "vocab_size": VOCAB_SIZE,
        "pad_token": PAD,
        "stop_token": STOP,
        "split_sizes": {name: len(condition_pools[name]) for name in SPLIT_ORDER},
        "num_train_count_triples": len(split_data["train_nmk_triples"]),
        "num_interpolation_count_triples": len(split_data["test_inter_nmk_triples"]),
        "num_extrapolation_count_triples": len(split_data["test_extra_nmk_triples"]),
        "num_train_filler_triples": len(split_data["train_filler_triples"]),
        "num_heldout_filler_triples": len(split_data["heldout_filler_triples"]),
        "heldout_filler_triples_readable": [
            f"A{a + 1}_B{b + 1}_C{c + 1}"
            for a, b, c in sorted(split_data["heldout_filler_triples"])
        ],
        "main_checkpoint_policy": "final trained checkpoint",
        "main_metric": "aligned_token_accuracy",
        "rollout_max_steps": "n + m + k + free_rollout_extra_steps",
    })
    save_json(dirs["output"] / "config.json", config_dict)

    model = VanillaRNN(INPUT_SIZE, config.hidden_size, VOCAB_SIZE).to(device)
    optimizer = optim.AdamW(
        model.parameters(),
        lr=config.lr,
        weight_decay=config.adamw_weight_decay,
    )
    criterion = nn.CrossEntropyLoss(ignore_index=PAD)

    print("\nABC compositional RNN experiment")
    print("=" * 80)
    print(f"Device:       {device}")
    print(f"Output:       {dirs['output']}")
    print(f"Seed:         {config.seed}")
    print(f"Hidden size:  {config.hidden_size}")
    print(f"Updates:      {config.num_updates}")
    print(f"AdamW wd:     {config.adamw_weight_decay}")
    print(f"Explicit reg: wL2={config.lambda_weight_l2:g}, wL1={config.lambda_weight_l1:g}, "
          f"aL2={config.lambda_activity_l2:g}, aL1={config.lambda_activity_l1:g}")
    print("\nSplit sizes:")
    for split_name in SPLIT_ORDER:
        print(f"  {split_name:34s}: {len(condition_pools[split_name]):6d}")

    eval_history: List[Dict] = []
    loss_history: List[Dict] = []

    # Initial evaluation before training.
    initial_eval = evaluate_all_splits(
        model=model,
        condition_pools=condition_pools,
        config=config,
        device=device,
        max_items=config.eval_max_conditions,
        seed_offset=100,
    )
    initial_eval["update"] = 0
    initial_eval["train_loss"] = float("nan")
    eval_history.append(initial_eval)

    print("\nStarting training...\n")
    for update in range(1, config.num_updates + 1):
        model.train()
        instrs, targets = generate_batch(config.batch_size, train_pool, config)
        x_batch, target_batch, lengths = pad_batch(instrs, targets, device)

        logits, h_seq, _ = model(x_batch, lengths)
        logits_for_loss = logits.permute(0, 2, 1).contiguous()
        ce_loss = criterion(logits_for_loss, target_batch)

        reg_terms = compute_regularisation_loss(model, h_seq, lengths, config)
        loss = ce_loss + reg_terms["weighted_regularisation"]

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        loss_row = {
            "update": update,
            "loss": float(loss.item()),
            "cross_entropy_loss": float(ce_loss.item()),
            "weighted_regularisation": float(reg_terms["weighted_regularisation"].item()),
            "weight_l2_penalty": float(reg_terms["weight_l2"].item()),
            "weight_l1_penalty": float(reg_terms["weight_l1"].item()),
            "activity_l2_penalty": float(reg_terms["activity_l2"].item()),
            "activity_l1_penalty": float(reg_terms["activity_l1"].item()),
        }
        loss_history.append(loss_row)

        if update % config.evaluate_every == 0 or update == config.num_updates:
            eval_row = evaluate_all_splits(
                model=model,
                condition_pools=condition_pools,
                config=config,
                device=device,
                max_items=config.eval_max_conditions,
                seed_offset=200,
            )
            eval_row["update"] = update
            eval_row["train_loss"] = float(loss.item())
            eval_history.append(eval_row)

            print(
                f"Update {update:5d} | "
                f"loss {loss.item():.4f} | "
                f"train {eval_row['train_aligned_token_accuracy']:.3f} | "
                f"count {eval_row['count_interpolation_aligned_token_accuracy']:.3f} | "
                f"comp {eval_row['compositional_aligned_token_accuracy']:.3f} | "
                f"count+comp {eval_row['count_plus_compositional_aligned_token_accuracy']:.3f} | "
                f"extra {eval_row['extrapolation_aligned_token_accuracy']:.3f} | "
                f"extra+comp {eval_row['extrapolation_plus_compositional_aligned_token_accuracy']:.3f}"
            )

    print("\nTraining complete. Saving final trained checkpoint...")

    final_eval_row = eval_history[-1]
    final_model_path = dirs["checkpoints"] / "abc_rnn_final.pt"
    save_checkpoint(
        final_model_path,
        model=model,
        optimizer=optimizer,
        update=config.num_updates,
        config=config,
        split_data=split_data,
        eval_row=final_eval_row,
    )

    write_csv_dicts(dirs["tables"] / "loss_history.csv", loss_history)
    write_csv_dicts(dirs["tables"] / "free_rollout_eval_history.csv", eval_history)

    print(f"Saved final checkpoint: {final_model_path}")
    print(f"Saved config:           {dirs['output'] / 'config.json'}")

    print("\nRunning final full/deterministic free-rollout evaluation...")
    final_summary: List[Dict] = []
    for i, split_name in enumerate(SPLIT_ORDER):
        metrics = evaluate_free_rollout(
            model=model,
            conditions=condition_pools[split_name],
            config=config,
            device=device,
            max_items=config.final_eval_max_conditions,
            seed=1000 + i,
        )
        row = {"split": split_name}
        row.update(metrics)
        final_summary.append(row)
        print(
            f"{split_name:34s} | "
            f"N={int(metrics['num_eval_conditions']):6d} | "
            f"aligned={metrics['aligned_token_accuracy']:.4f} | "
            f"exact diagnostic={metrics['exact_match_accuracy_diagnostic']:.4f} | "
            f"stop diagnostic={metrics['stop_accuracy_diagnostic']:.4f}"
        )

    write_csv_dicts(dirs["tables"] / "final_free_rollout_summary.csv", final_summary)
    write_qualitative_examples(
        dirs["tables"] / "qualitative_free_rollout_examples.txt",
        model=model,
        condition_pools=condition_pools,
        config=config,
        device=device,
    )

    print("\nDone.")


# ============================================================
# CLI
# ============================================================

def parse_args() -> ExperimentConfig:
    parser = argparse.ArgumentParser(
        description="Self-contained ABC compositional RNN runner."
    )

    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output_dir", type=str, default=None, help="Run folder. If omitted, a unique folder under abc_rnn_runs/ is created automatically.")
    parser.add_argument("--overwrite", action="store_true")

    parser.add_argument("--hidden_size", type=int, default=100)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--num_updates", type=int, default=4000)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--adamw_weight_decay", type=float, default=1e-4)

    parser.add_argument("--lambda_weight_l2", type=float, default=0.0)
    parser.add_argument("--lambda_weight_l1", type=float, default=0.0)
    parser.add_argument("--lambda_activity_l2", type=float, default=0.0)
    parser.add_argument("--lambda_activity_l1", type=float, default=0.0)

    parser.add_argument("--evaluate_every", type=int, default=50)
    parser.add_argument("--eval_max_conditions", type=int, default=1000)
    parser.add_argument(
        "--final_eval_max_conditions",
        type=int,
        default=-1,
        help="Use -1 for all conditions; otherwise evaluate a deterministic subset.",
    )
    parser.add_argument("--free_rollout_extra_steps", type=int, default=5)
    parser.add_argument("--no_plots", action="store_true")
    parser.add_argument("--qualitative_examples_per_split", type=int, default=5)

    args = parser.parse_args()

    final_eval_max_conditions = (
        None if args.final_eval_max_conditions < 0 else args.final_eval_max_conditions
    )

    return ExperimentConfig(
        seed=args.seed,
        output_dir=args.output_dir,
        overwrite=args.overwrite,
        hidden_size=args.hidden_size,
        batch_size=args.batch_size,
        num_updates=args.num_updates,
        lr=args.lr,
        adamw_weight_decay=args.adamw_weight_decay,
        lambda_weight_l2=args.lambda_weight_l2,
        lambda_weight_l1=args.lambda_weight_l1,
        lambda_activity_l2=args.lambda_activity_l2,
        lambda_activity_l1=args.lambda_activity_l1,
        evaluate_every=args.evaluate_every,
        eval_max_conditions=args.eval_max_conditions,
        final_eval_max_conditions=final_eval_max_conditions,
        free_rollout_extra_steps=args.free_rollout_extra_steps,
        make_plots=False,
        qualitative_examples_per_split=args.qualitative_examples_per_split,
    )


if __name__ == "__main__":
    run_experiment(parse_args())
