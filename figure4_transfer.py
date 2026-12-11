#!/usr/bin/env python3
"""Transfer of learned recurrent dynamics to simultaneous ABC and DEF sequences (Figure 4).

Loads a trained ABC checkpoint from train_abc.py and expands the input from
15 to 27 dimensions, with independently sampled symbol identities and shared
counts. Two readouts generate ABC and DEF sequences from the recurrent core.
Compares pretrained and randomly initialised networks with trainable or frozen
recurrent weights and biases. In core_only mode, input mappings and readouts
remain trainable. In legacy_interface mode, the original ABC input columns and
readout are additionally frozen for the pretrained frozen model.
Each update uses one minibatch. Exports measured evaluation histories,
checkpoints and plots. The optional plot-only mode reads saved evaluation CSVs."""

from __future__ import annotations

import argparse
import copy
import csv
import itertools
import json
import random
import re
import shutil
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import ticker
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence


# =============================================================================
# Constants matching the original ABC task
# =============================================================================

NUM_FILLERS = 4
NUM_ROLES_PER_STREAM = 3
COUNT_DIMS = 3

OLD_INPUT_SIZE = COUNT_DIMS + 3 * NUM_FILLERS       # 15
DUAL_INPUT_SIZE = COUNT_DIMS + 6 * NUM_FILLERS      # 27
STREAM_VOCAB_SIZE = 13                               # 4 role1 + 4 role2 + 4 role3 + STOP
STOP = 12
PAD = 13

ABC_TOKEN_NAMES = {
    0: "A1", 1: "A2", 2: "A3", 3: "A4",
    4: "B1", 5: "B2", 6: "B3", 7: "B4",
    8: "C1", 9: "C2", 10: "C3", 11: "C4",
    STOP: "STOP",
}

DEF_TOKEN_NAMES = {
    0: "D1", 1: "D2", 2: "D3", 3: "D4",
    4: "E1", 5: "E2", 6: "E3", 7: "E4",
    8: "F1", 9: "F2", 10: "F3", 11: "F4",
    STOP: "STOP",
}

MODEL_ORDER = [
    "pretrained_frozen",
    "pretrained_finetune",
    "scratch",
    "random_frozen",
]

TRANSFER_SPLITS = [
    "train",
    "count_interpolation",
    "def_compositional",
    "count_plus_def_compositional",
    "extrapolation",
    "extrapolation_plus_def_compositional",
]

TRANSFER_SPLIT_LABELS = {
    "train": "Train",
    "count_interpolation": "Count interpolation",
    "def_compositional": "New DEF combinations",
    "count_plus_def_compositional": "Count + new DEF",
    "extrapolation": "Extrapolation",
    "extrapolation_plus_def_compositional": "Extrapolation + new DEF",
}

# condition = n,m,k,a,b,c,d,e,f
DualCondition = Tuple[int, int, int, int, int, int, int, int, int]
CountTriple = Tuple[int, int, int]
FillerTriple = Tuple[int, int, int]


# =============================================================================
# Configuration
# =============================================================================

@dataclass
class TransferConfig:
    run_dir: Optional[str] = None
    checkpoint: Optional[str] = None
    output_dir: Optional[str] = None
    overwrite: bool = False

    transfer_seed: int = 1000
    num_updates: int = 15000
    batch_size: int = 64
    lr: float = 3e-4
    adamw_weight_decay: float = 1e-4

    evaluate_every: int = 250
    eval_conditions_per_split: int = 96
    final_eval_conditions_per_split: int = 800
    free_rollout_extra_steps: int = 5

    models: Tuple[str, ...] = tuple(MODEL_ORDER)
    device: str = "auto"
    make_plots: bool = True
    qualitative_examples: int = 8
    # core_only is a matched 2x2 (frozen recurrent weights/biases in BOTH frozen groups).
    # legacy_interface reproduces original ABC-preserving transfer setup.
    freeze_mode: str = "core_only"
    plot_only_run_dir: Optional[str] = None


# =============================================================================
# Reproducibility / IO
# =============================================================================

def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def safe_torch_load(path: Path, device: torch.device):
    try:
        return torch.load(path, map_location=device, weights_only=False)
    except TypeError:
        return torch.load(path, map_location=device)


def write_csv_dicts(path: Path, rows: List[Dict]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(rows[0].keys())
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def save_json(path: Path, obj: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as f:
        json.dump(obj, f, indent=2)


def resolve_device(device_arg: str) -> torch.device:
    if device_arg == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device_arg)


def resolve_checkpoint(config: TransferConfig) -> Path:
    if config.checkpoint:
        path = Path(config.checkpoint)
    elif config.run_dir:
        run_dir = Path(config.run_dir)
        candidates = [
            run_dir / "checkpoints" / "abc_rnn_final.pt",
            run_dir / "abc_rnn_final.pt",
        ]
        path = next((p for p in candidates if p.exists()), None)
        if path is None:
            raise FileNotFoundError(
                f"Could not find abc_rnn_final.pt inside {run_dir}. Tried: {candidates}"
            )
    else:
        raise ValueError("Provide either --run_dir or --checkpoint.")

    if not path.exists():
        raise FileNotFoundError(path)
    return path


def default_output_dir(config: TransferConfig, checkpoint_path: Path) -> Path:
    if config.output_dir:
        return Path(config.output_dir)

    if config.run_dir:
        base = Path(config.run_dir)
    else:
        # .../checkpoints/abc_rnn_final.pt -> run directory if possible
        base = checkpoint_path.parent.parent if checkpoint_path.parent.name == "checkpoints" else checkpoint_path.parent

    return base / f"dual_stream_transfer_15k_paper_seed{config.transfer_seed}"


def prepare_output_dirs(config: TransferConfig, checkpoint_path: Path) -> Dict[str, Path]:
    out = default_output_dir(config, checkpoint_path)
    if out.exists() and any(out.iterdir()):
        if not config.overwrite:
            raise FileExistsError(
                f"Output directory already exists and is not empty: {out}\n"
                "Use a new --output_dir or pass --overwrite."
            )
        shutil.rmtree(out)

    dirs = {
        "output": out,
        "figures": out / "figures",
        "tables": out / "tables",
        "checkpoints": out / "checkpoints",
    }
    for d in dirs.values():
        d.mkdir(parents=True, exist_ok=True)
    return dirs


# =============================================================================
# Original ABC checkpoint utilities
# =============================================================================

def get_state_dict(ckpt: dict) -> dict:
    if "model_state_dict" in ckpt:
        return ckpt["model_state_dict"]
    if "state_dict" in ckpt:
        return ckpt["state_dict"]
    raise KeyError("Checkpoint has neither 'model_state_dict' nor 'state_dict'.")


def extract_original_metadata(ckpt: dict, state: dict) -> Dict:
    old_input_size = int(state["rnn.weight_ih_l0"].shape[1])
    hidden_size = int(state["rnn.weight_hh_l0"].shape[1])
    old_output_size = int(state["fc.weight"].shape[0])

    if old_input_size != OLD_INPUT_SIZE:
        raise ValueError(
            f"Expected original input size {OLD_INPUT_SIZE}, got {old_input_size}. "
            "This transfer script is written for the ABC baseline supplied by the user."
        )
    if old_output_size != STREAM_VOCAB_SIZE:
        raise ValueError(
            f"Expected original output size {STREAM_VOCAB_SIZE}, got {old_output_size}."
        )

    cfg = ckpt.get("config", {})
    max_n = int(cfg.get("max_n", ckpt.get("max_n", 10)))
    max_m = int(cfg.get("max_m", ckpt.get("max_m", 10)))
    max_k = int(cfg.get("max_k", ckpt.get("max_k", 10)))
    train_values = tuple(int(x) for x in cfg.get("train_values", (1, 2, 3, 5, 7, 8, 9)))
    interpolation_values = tuple(int(x) for x in cfg.get("interpolation_values", (4, 6)))
    heldout_rule = str(cfg.get("heldout_rule", "balanced_mod4"))

    return {
        "hidden_size": hidden_size,
        "max_n": max_n,
        "max_m": max_m,
        "max_k": max_k,
        "train_values": train_values,
        "interpolation_values": interpolation_values,
        "heldout_rule": heldout_rule,
        "original_seed": int(cfg.get("seed", -1)),
    }


# =============================================================================
# Dual-stream model
# =============================================================================

class DualStreamRNN(nn.Module):
    """Shared ReLU recurrent core with independent ABC and DEF output heads."""

    def __init__(self, hidden_size: int):
        super().__init__()
        self.rnn = nn.RNN(
            input_size=DUAL_INPUT_SIZE,
            hidden_size=hidden_size,
            batch_first=True,
            nonlinearity="relu",
        )
        self.abc_head = nn.Linear(hidden_size, STREAM_VOCAB_SIZE)
        self.def_head = nn.Linear(hidden_size, STREAM_VOCAB_SIZE)

    def forward(
        self,
        x: torch.Tensor,
        lengths: torch.Tensor,
        h0: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        packed = pack_padded_sequence(
            x,
            lengths.cpu(),
            batch_first=True,
            enforce_sorted=False,
        )
        packed_out, hn = self.rnn(packed, h0)
        h_seq, _ = pad_packed_sequence(packed_out, batch_first=True)
        abc_logits = self.abc_head(h_seq)
        def_logits = self.def_head(h_seq)
        return abc_logits, def_logits, h_seq, hn


def initialize_pretrained_dual(
    state: dict,
    hidden_size: int,
    init_seed: int,
    device: torch.device,
) -> DualStreamRNN:
    """
    Create an expanded dual-stream model and copy all compatible ABC parameters.

    The old 15 input columns map exactly to the first 15 columns of the new input:
        counts + A + B + C
    New D/E/F columns (15:27) keep their fresh random initialization.
    The ABC output head is copied exactly; the DEF head is newly initialized.
    """
    set_seed(init_seed)
    model = DualStreamRNN(hidden_size).to(device)

    with torch.no_grad():
        model.rnn.weight_hh_l0.copy_(state["rnn.weight_hh_l0"])
        model.rnn.bias_ih_l0.copy_(state["rnn.bias_ih_l0"])
        model.rnn.bias_hh_l0.copy_(state["rnn.bias_hh_l0"])
        model.rnn.weight_ih_l0[:, :OLD_INPUT_SIZE].copy_(state["rnn.weight_ih_l0"])

        model.abc_head.weight.copy_(state["fc.weight"])
        model.abc_head.bias.copy_(state["fc.bias"])

    return model


def initialize_random_dual(hidden_size: int, init_seed: int, device: torch.device) -> DualStreamRNN:
    set_seed(init_seed)
    return DualStreamRNN(hidden_size).to(device)


def freeze_recurrent_core(model: DualStreamRNN) -> None:
    model.rnn.weight_hh_l0.requires_grad_(False)
    model.rnn.bias_ih_l0.requires_grad_(False)
    model.rnn.bias_hh_l0.requires_grad_(False)


def configure_pretrained_frozen(model: DualStreamRNN) -> Dict[str, torch.Tensor]:
    """
    Freeze the old circuit/interface and train only:
        - new DEF input columns 15:27 in rnn.weight_ih_l0
        - DEF output head

    PyTorch parameters cannot freeze only selected columns directly, so a gradient mask
    is registered for the old input columns, and they are restored exactly after each
    optimizer step to protect them from AdamW's decoupled weight decay.
    """
    freeze_recurrent_core(model)

    for p in model.abc_head.parameters():
        p.requires_grad_(False)

    model.rnn.weight_ih_l0.requires_grad_(True)
    mask = torch.zeros_like(model.rnn.weight_ih_l0)
    mask[:, OLD_INPUT_SIZE:] = 1.0
    model.rnn.weight_ih_l0.register_hook(lambda grad: grad * mask)

    snapshots = {
        "old_input_columns": model.rnn.weight_ih_l0[:, :OLD_INPUT_SIZE].detach().clone(),
    }
    return snapshots


def restore_pretrained_frozen_parts(model: DualStreamRNN, snapshots: Dict[str, torch.Tensor]) -> None:
    with torch.no_grad():
        model.rnn.weight_ih_l0[:, :OLD_INPUT_SIZE].copy_(snapshots["old_input_columns"])


def configure_random_frozen(model: DualStreamRNN) -> None:
    # Random recurrent dynamics remain fixed; both input mappings and both readouts learn.
    freeze_recurrent_core(model)


def trainable_parameter_count(model: nn.Module) -> int:
    return int(sum(p.numel() for p in model.parameters() if p.requires_grad))


def total_parameter_count(model: nn.Module) -> int:
    return int(sum(p.numel() for p in model.parameters()))


# =============================================================================
# Stage-2 task construction
# =============================================================================

def build_count_splits(meta: Dict) -> Tuple[Tuple[CountTriple, ...], Tuple[CountTriple, ...], Tuple[CountTriple, ...]]:
    train_values = set(meta["train_values"])
    inter_values = set(meta["interpolation_values"])
    in_range = train_values | inter_values

    train, interp, extra = [], [], []
    for n, m, k in itertools.product(
        range(1, meta["max_n"] + 1),
        range(1, meta["max_m"] + 1),
        range(1, meta["max_k"] + 1),
    ):
        if n in train_values and m in train_values and k in train_values:
            train.append((n, m, k))
        elif n in in_range and m in in_range and k in in_range:
            interp.append((n, m, k))
        else:
            extra.append((n, m, k))

    return tuple(train), tuple(interp), tuple(extra)


def build_filler_splits(meta: Dict) -> Tuple[Tuple[FillerTriple, ...], Tuple[FillerTriple, ...]]:
    all_triples = set(itertools.product(range(NUM_FILLERS), repeat=3))
    rule = meta["heldout_rule"]
    if rule != "balanced_mod4":
        raise ValueError(
            f"This script currently implements heldout_rule='balanced_mod4', got {rule!r}."
        )

    heldout = {
        (x, y, z)
        for (x, y, z) in all_triples
        if (x + y + z) % 4 == 0
    }
    train = all_triples - heldout
    return tuple(sorted(train)), tuple(sorted(heldout))


def build_split_components(meta: Dict) -> Dict[str, Dict[str, Tuple]]:
    train_counts, interp_counts, extra_counts = build_count_splits(meta)
    train_fillers, heldout_fillers = build_filler_splits(meta)

    # ABC fillers remain from the original training set in every stage-2 split.
    # Thus the central compositional manipulation is whether the NEW DEF filler triple
    # was seen during transfer training.
    return {
        "train": {
            "counts": train_counts,
            "abc_fillers": train_fillers,
            "def_fillers": train_fillers,
        },
        "count_interpolation": {
            "counts": interp_counts,
            "abc_fillers": train_fillers,
            "def_fillers": train_fillers,
        },
        "def_compositional": {
            "counts": train_counts,
            "abc_fillers": train_fillers,
            "def_fillers": heldout_fillers,
        },
        "count_plus_def_compositional": {
            "counts": interp_counts,
            "abc_fillers": train_fillers,
            "def_fillers": heldout_fillers,
        },
        "extrapolation": {
            "counts": extra_counts,
            "abc_fillers": train_fillers,
            "def_fillers": train_fillers,
        },
        "extrapolation_plus_def_compositional": {
            "counts": extra_counts,
            "abc_fillers": train_fillers,
            "def_fillers": heldout_fillers,
        },
    }


def make_dual_condition(
    counts: CountTriple,
    abc_fillers: FillerTriple,
    def_fillers: FillerTriple,
) -> DualCondition:
    n, m, k = counts
    a, b, c = abc_fillers
    d, e, f = def_fillers
    return (n, m, k, a, b, c, d, e, f)


def make_dual_example(condition: DualCondition, meta: Dict) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    n, m, k, a, b, c, d, e, f = condition

    instr = torch.zeros(DUAL_INPUT_SIZE, dtype=torch.float32)
    instr[0] = n / meta["max_n"]
    instr[1] = m / meta["max_m"]
    instr[2] = k / meta["max_k"]

    offsets = {
        "A": 3,
        "B": 3 + 1 * NUM_FILLERS,
        "C": 3 + 2 * NUM_FILLERS,
        "D": 3 + 3 * NUM_FILLERS,
        "E": 3 + 4 * NUM_FILLERS,
        "F": 3 + 5 * NUM_FILLERS,
    }

    instr[offsets["A"] + a] = 1.0
    instr[offsets["B"] + b] = 1.0
    instr[offsets["C"] + c] = 1.0
    instr[offsets["D"] + d] = 1.0
    instr[offsets["E"] + e] = 1.0
    instr[offsets["F"] + f] = 1.0

    target_abc = torch.tensor(
        [a] * n + [4 + b] * m + [8 + c] * k + [STOP],
        dtype=torch.long,
    )
    target_def = torch.tensor(
        [d] * n + [4 + e] * m + [8 + f] * k + [STOP],
        dtype=torch.long,
    )

    return instr, target_abc, target_def


def sample_conditions_from_components(
    components: Dict[str, Tuple],
    num_items: int,
    seed: int,
    unique: bool = True,
) -> Tuple[DualCondition, ...]:
    counts = components["counts"]
    abc_fillers = components["abc_fillers"]
    def_fillers = components["def_fillers"]

    total = len(counts) * len(abc_fillers) * len(def_fillers)
    if total == 0 or num_items == 0:
        return tuple()

    if num_items < 0 or num_items >= total:
        return tuple(
            make_dual_condition(c, a, d)
            for c, a, d in itertools.product(counts, abc_fillers, def_fillers)
        )

    rng = random.Random(seed)

    if not unique:
        return tuple(
            make_dual_condition(
                rng.choice(counts),
                rng.choice(abc_fillers),
                rng.choice(def_fillers),
            )
            for _ in range(num_items)
        )

    chosen = set()
    while len(chosen) < num_items:
        chosen.add(
            make_dual_condition(
                rng.choice(counts),
                rng.choice(abc_fillers),
                rng.choice(def_fillers),
            )
        )
    return tuple(sorted(chosen))


def make_training_batch(
    batch_size: int,
    train_components: Dict[str, Tuple],
    meta: Dict,
    device: torch.device,
    seed: int,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    # Use the same minibatch for all model conditions.
    conditions = sample_conditions_from_components(
        train_components,
        num_items=batch_size,
        seed=seed,
        unique=False,
    )

    instrs, abc_targets, def_targets = [], [], []
    for cond in conditions:
        instr, abc_tgt, def_tgt = make_dual_example(cond, meta)
        instrs.append(instr)
        abc_targets.append(abc_tgt)
        def_targets.append(def_tgt)

    lengths = torch.tensor([len(t) for t in abc_targets], dtype=torch.long)
    max_len = int(lengths.max().item())

    x = torch.zeros(batch_size, max_len, DUAL_INPUT_SIZE, dtype=torch.float32)
    abc_y = torch.full((batch_size, max_len), PAD, dtype=torch.long)
    def_y = torch.full((batch_size, max_len), PAD, dtype=torch.long)

    for i, (instr, a_tgt, d_tgt) in enumerate(zip(instrs, abc_targets, def_targets)):
        T = len(a_tgt)
        x[i, :T, :] = instr.unsqueeze(0).repeat(T, 1)
        abc_y[i, :T] = a_tgt
        def_y[i, :T] = d_tgt

    return x.to(device), abc_y.to(device), def_y.to(device), lengths.to(device)


# =============================================================================
# Evaluation
# =============================================================================

def aligned_accuracy(pred: Sequence[int], target: Sequence[int]) -> float:
    L = max(len(pred), len(target))
    if L == 0:
        return 1.0
    correct = 0
    for i in range(L):
        p = pred[i] if i < len(pred) else None
        t = target[i] if i < len(target) else None
        correct += int(p == t)
    return correct / L


def pretty_sequence(seq: Sequence[int], names: Dict[int, str]) -> str:
    return " ".join(names.get(int(x), str(int(x))) for x in seq)


@torch.no_grad()
def decode_dual_freely(
    model: DualStreamRNN,
    condition: DualCondition,
    meta: Dict,
    device: torch.device,
    extra_steps: int,
) -> Dict:
    model.eval()
    n, m, k, *_ = condition
    instr, abc_target, def_target = make_dual_example(condition, meta)
    instr = instr.to(device)
    x_step = instr.view(1, 1, -1)

    max_steps = n + m + k + extra_steps
    h = None
    abc_pred: List[int] = []
    def_pred: List[int] = []
    abc_done = False
    def_done = False

    for _ in range(max_steps):
        out, h = model.rnn(x_step, h)
        hidden = out[:, 0, :]
        abc_token = int(model.abc_head(hidden).argmax(dim=-1).item())
        def_token = int(model.def_head(hidden).argmax(dim=-1).item())

        if not abc_done:
            abc_pred.append(abc_token)
            if abc_token == STOP:
                abc_done = True

        if not def_done:
            def_pred.append(def_token)
            if def_token == STOP:
                def_done = True

        if abc_done and def_done:
            break

    abc_target_list = abc_target.tolist()
    def_target_list = def_target.tolist()

    return {
        "abc_pred": abc_pred,
        "def_pred": def_pred,
        "abc_target": abc_target_list,
        "def_target": def_target_list,
        "abc_aligned_accuracy": aligned_accuracy(abc_pred, abc_target_list),
        "def_aligned_accuracy": aligned_accuracy(def_pred, def_target_list),
        "abc_exact": abc_pred == abc_target_list,
        "def_exact": def_pred == def_target_list,
        "abc_stopped": len(abc_pred) > 0 and abc_pred[-1] == STOP,
        "def_stopped": len(def_pred) > 0 and def_pred[-1] == STOP,
    }


@torch.no_grad()
def evaluate_model_on_conditions(
    model: DualStreamRNN,
    conditions: Sequence[DualCondition],
    meta: Dict,
    device: torch.device,
    extra_steps: int,
    eval_batch_size: int = 192,
) -> Dict[str, float]:
    """Vectorized, behaviorally equivalent free rollout (no previous-token feedback).

    Each instruction is constant in time, so all timesteps can be evaluated with
    one recurrent call per batch. STOP is located independently per output head.
    At most n+m+k+extra_steps predictions are retained per condition, precisely
    as in the original stepwise decode_dual_freely function.
    """
    if not conditions:
        return {k: (0 if k == "num_conditions" else float("nan")) for k in (
            "num_conditions", "abc_aligned_accuracy", "def_aligned_accuracy",
            "joint_mean_aligned_accuracy", "abc_exact_accuracy", "def_exact_accuracy",
            "joint_exact_accuracy", "abc_stop_accuracy", "def_stop_accuracy")}

    model.eval()
    sum_abc = sum_def = 0.0
    exact_abc = exact_def = exact_both = stop_abc = stop_def = 0
    for offset in range(0, len(conditions), eval_batch_size):
        chunk = conditions[offset:offset + eval_batch_size]
        triplets = [make_dual_example(cond, meta) for cond in chunk]
        instr = torch.stack([p[0] for p in triplets]).to(device)
        horizon = [sum(cond[:3]) + extra_steps for cond in chunk]
        Tmax = max(horizon)
        x = instr.unsqueeze(1).expand(-1, Tmax, -1).contiguous()
        h, _ = model.rnn(x)
        pa = model.abc_head(h).argmax(dim=-1).cpu().numpy()
        pd = model.def_head(h).argmax(dim=-1).cpu().numpy()
        for i, (inp, abc_tgt, def_tgt) in enumerate(triplets):
            ab = pa[i, :horizon[i]].tolist()
            de = pd[i, :horizon[i]].tolist()
            if STOP in ab:
                ab = ab[:ab.index(STOP) + 1]
            if STOP in de:
                de = de[:de.index(STOP) + 1]
            ta, td = abc_tgt.tolist(), def_tgt.tolist()
            sum_abc += aligned_accuracy(ab, ta)
            sum_def += aligned_accuracy(de, td)
            a_ok, d_ok = (ab == ta), (de == td)
            exact_abc += a_ok
            exact_def += d_ok
            exact_both += a_ok and d_ok
            stop_abc += bool(ab and ab[-1] == STOP)
            stop_def += bool(de and de[-1] == STOP)

    N = len(conditions)
    abc_mean, def_mean = sum_abc / N, sum_def / N
    return {
        "num_conditions": N,
        "abc_aligned_accuracy": abc_mean,
        "def_aligned_accuracy": def_mean,
        "joint_mean_aligned_accuracy": 0.5 * (abc_mean + def_mean),
        "abc_exact_accuracy": exact_abc / N,
        "def_exact_accuracy": exact_def / N,
        "joint_exact_accuracy": exact_both / N,
        "abc_stop_accuracy": stop_abc / N,
        "def_stop_accuracy": stop_def / N,
    }


def build_eval_condition_sets(
    split_components: Dict[str, Dict[str, Tuple]],
    num_conditions: int,
    seed_base: int,
) -> Dict[str, Tuple[DualCondition, ...]]:
    return {
        split: sample_conditions_from_components(
            split_components[split],
            num_items=num_conditions,
            seed=seed_base + 101 * i,
            unique=True,
        )
        for i, split in enumerate(TRANSFER_SPLITS)
    }


def evaluate_all_models(
    models: Dict[str, DualStreamRNN],
    eval_sets: Dict[str, Sequence[DualCondition]],
    meta: Dict,
    device: torch.device,
    extra_steps: int,
    update: int,
) -> List[Dict]:
    rows: List[Dict] = []
    for model_name in models:
        for split in TRANSFER_SPLITS:
            metrics = evaluate_model_on_conditions(
                models[model_name],
                eval_sets[split],
                meta,
                device,
                extra_steps,
            )
            rows.append({
                "update": update,
                "model": model_name,
                "split": split,
                **metrics,
            })
    return rows


# =============================================================================


# Each model has its own hue; frozen models are dotted and hatched in bar plots.
# =============================================================================

PLOT_INK = "#444C56"
PLOT_SPINE = "#969EA7"
PLOT_GRID = "#E1E5E9"
PLOT_PANEL = "#FFFFFF"
PRETRAINED_COLOR = "#F4BB5C"
PRETRAINED_FROZEN_COLOR = "#C75A7A"
SCRATCH_COLOR = "#3D9B8F"
SCRATCH_FROZEN_COLOR = "#B17BC3"
FROZEN_LINESTYLE = (0, (1.2, 2.2))  # round-capped dots, not dashes


TRANSFER_BASE_FONT = 38.0
TRANSFER_TITLE_FONT = 46.0
TRANSFER_LABEL_FONT = 44.0
TRANSFER_TICK_FONT = 37.0
TRANSFER_LEGEND_FONT = 35.0
TRANSFER_LINEWIDTH = 5.0


def apply_transfer_style() -> None:
    """Configure plotting parameters."""
    plt.rcParams.update({
        "text.usetex": False,
        "font.family": "serif",
        "font.serif": [
            "cmr10", "CMU Serif", "Computer Modern Roman", "Latin Modern Roman",
            "STIX Two Text", "STIXGeneral", "DejaVu Serif"
        ],
        "mathtext.fontset": "cm",
        "font.size": TRANSFER_BASE_FONT,
        "axes.titlesize": TRANSFER_TITLE_FONT,
        "axes.labelsize": TRANSFER_LABEL_FONT,
        "xtick.labelsize": TRANSFER_TICK_FONT,
        "ytick.labelsize": TRANSFER_TICK_FONT,
        "legend.fontsize": TRANSFER_LEGEND_FONT,
        "lines.linewidth": TRANSFER_LINEWIDTH,
        "axes.edgecolor": PLOT_SPINE,
        "axes.labelcolor": PLOT_INK,
        "axes.titlecolor": PLOT_INK,
        "xtick.color": PLOT_INK,
        "ytick.color": PLOT_INK,
        "text.color": PLOT_INK,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "figure.facecolor": "white",
        "axes.facecolor": PLOT_PANEL,
        "savefig.facecolor": "white",
        "axes.axisbelow": True,
        "grid.color": PLOT_GRID,
        "grid.alpha": 0.85,
        "grid.linewidth": 1.25,
        "xtick.direction": "out",
        "ytick.direction": "out",
        "savefig.dpi": 260,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "svg.fonttype": "none",
    })

# =============================================================================

# =============================================================================

MODEL_STYLE = {
    "pretrained_finetune": ("ABC pretrained (plastic)", PRETRAINED_COLOR, "-"),
    "pretrained_frozen": ("ABC pretrained (frozen)", PRETRAINED_FROZEN_COLOR, FROZEN_LINESTYLE),
    "scratch": ("Scratch (plastic)", SCRATCH_COLOR, "-"),
    "random_frozen": ("Scratch (frozen)", SCRATCH_FROZEN_COLOR, FROZEN_LINESTYLE),
}
# Legend/table order is independent of plotting order and training model order.
MODEL_LEGEND_ORDER = (
    "pretrained_finetune",
    "pretrained_frozen",
    "scratch",
    "random_frozen",
)
# Matplotlib draws later artists on top. Draw the orange plastic curve LAST
# so it stays visible over the pink frozen curve when measurements overlap.
MODEL_DRAW_ORDER = tuple(reversed(MODEL_LEGEND_ORDER))
METRIC_LABELS = {
    "def_aligned_accuracy": "DEF aligned symbol accuracy",
    "def_exact_accuracy": "DEF exact-sequence accuracy",
    "abc_aligned_accuracy": "ABC aligned symbol accuracy",
    "abc_exact_accuracy": "ABC exact-sequence accuracy",
    "joint_exact_accuracy": "Joint exact-sequence accuracy",
    "joint_mean_aligned_accuracy": "Mean ABC / DEF aligned symbol accuracy",
}


def set_plot_style() -> None:
    apply_transfer_style()
    plt.rcParams.update({
        "axes.grid": False,   # horizontal grid added in _prettify(), not across data
        "axes.linewidth": 1.5,
        "xtick.major.width": 1.4,
        "ytick.major.width": 1.4,
        "xtick.major.size": 9.0,
        "ytick.major.size": 9.0,
        "axes.titlepad": 24.0,
        "axes.labelpad": 17.0,
        "legend.frameon": False,
    })


def save_figure(fig: plt.Figure, base: Path) -> None:
    base.parent.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "svg", "png"):
        fig.savefig(base.with_suffix("." + ext), bbox_inches="tight", pad_inches=0.20,
                    dpi=260, facecolor="white")
    plt.close(fig)


def _prettify(ax: plt.Axes, accuracy: bool = True, numeric_x: bool = True) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(PLOT_SPINE)
    ax.spines["bottom"].set_color(PLOT_SPINE)
    ax.spines["left"].set_linewidth(1.5)
    ax.spines["bottom"].set_linewidth(1.5)
    ax.tick_params(axis="both", direction="out", pad=13, color=PLOT_SPINE,
                   labelcolor=PLOT_INK)
    ax.set_axisbelow(True)
    ax.grid(True, axis="y", color=PLOT_GRID, linewidth=1.25, alpha=.85)
    ax.grid(False, axis="x")
    if accuracy:
        ax.set_ylim(-0.025, 1.025)
        ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
        ax.yaxis.set_major_formatter(ticker.FormatStrFormatter("%.2g"))
    else:
        ax.set_ylim(bottom=0)
    if numeric_x:
        ax.xaxis.set_major_locator(ticker.MaxNLocator(nbins=5, integer=True))
        ax.set_xlim(left=0)


def _model_names(history: List[Dict]) -> List[str]:
    """Stable DISPLAY order for legends and final accuracy bars."""
    known = {r["model"] for r in history}
    unknown = known - set(MODEL_STYLE)
    if unknown:
        raise ValueError(f"Unexpected model names in transfer history: {sorted(unknown)}")
    return [m for m in MODEL_LEGEND_ORDER if m in known]


def _ordered_legend_entries(axes: Sequence[plt.Axes]):
    """Explicit legend order, regardless of the order artists were drawn."""
    entries = {}
    for ax in axes:
        handles, labels = ax.get_legend_handles_labels()
        for handle, label in zip(handles, labels):
            entries.setdefault(label, handle)
    desired = [MODEL_STYLE[m][0] for m in MODEL_LEGEND_ORDER]
    labels = [s for s in desired if s in entries]
    labels += [s for s in entries if s not in labels]
    return [entries[label] for label in labels], labels


def _plot_model_lines(ax: plt.Axes, history: List[Dict], split: str, metric: str,
                      models: Sequence[str] | None = None) -> int:
    displayed = 0
    selected = set(models) if models is not None else set(_model_names(history))
    unknown = selected - set(MODEL_STYLE)
    if unknown:
        raise ValueError(f"Unknown model names in plotting selection: {sorted(unknown)}")

    # Later curves lie above earlier ones; yellow/orange pretrained plastic is on top.
    for model in MODEL_DRAW_ORDER:
        if model not in selected:
            continue
        samples = sorted((r for r in history if r["model"] == model and r["split"] == split
                          and metric in r), key=lambda r: int(r["update"]))
        if not samples:
            continue
        updates = [int(r["update"]) for r in samples]
        ys = [float(r[metric]) for r in samples]
        if len(set(updates)) != len(updates):
            raise ValueError(f"Duplicate measured updates: {model}, {split}, {metric}")
        if not np.isfinite(ys).all():
            raise ValueError(f"Non-finite measured accuracy for {model}, {split}, {metric}")
        if metric in METRIC_LABELS and not all(0.0 <= v <= 1.0 for v in ys):
            raise ValueError(f"Accuracy out of [0,1] range: {model}, {split}, {metric}")
        label, color, ls = MODEL_STYLE[model]
        ax.plot(updates, ys, color=color, ls=ls, lw=TRANSFER_LINEWIDTH,
                label=label, marker=None, solid_capstyle="round", dash_capstyle="round",
                 zorder=10 if model == "pretrained_finetune" else 5)
        displayed += 1
    return displayed


def _legend_for_axes(fig: plt.Figure, axes: Sequence[plt.Axes], columns: int = 2,
                     anchor=(0.5, -0.03)) -> None:
    handles, labels = _ordered_legend_entries(axes)
    if handles:


        if columns == 2 and len(labels) == 4:
            permutation = (0, 2, 1, 3)
            handles = [handles[i] for i in permutation]
            labels = [labels[i] for i in permutation]
        fig.legend(handles, labels, loc="upper center",
                   bbox_to_anchor=anchor, ncol=min(columns, len(labels)),
                   fontsize=TRANSFER_LEGEND_FONT,
                   frameon=False, handlelength=3.2, columnspacing=1.65,
                   labelspacing=0.8, handletextpad=0.8)








def plot_joint_count_symbol_generalisation(eval_history: List[Dict], fig_dir: Path) -> None:
    """Joint count and symbol generalisation for each model.

    At each recorded update, this figure averages the two DEF aligned
    symbol accuracies from:
      1) count_plus_def_compositional
      2) extrapolation_plus_def_compositional

    The plotted value is therefore the mean of joint count+symbol
    interpolation/generalisation and joint count+symbol extrapolation, using
    only recorded values from transfer_eval_history.csv. No smoothing or
    interpolation between recorded evaluations is performed.
    """
    set_plot_style()

    target_splits = (
        "count_plus_def_compositional",
        "extrapolation_plus_def_compositional",
    )

    fig, ax = plt.subplots(1, 1, figsize=(16.2, 10.4))
    displayed = 0

    for model in _model_names(eval_history):
        by_update = {}
        for row in eval_history:
            if row["model"] != model:
                continue
            if row["split"] not in target_splits:
                continue
            value = row.get("def_aligned_accuracy", None)
            if value is None:
                continue
            update = int(row["update"])
            by_update.setdefault(update, {})[row["split"]] = float(value)

        updates = []
        means = []
        for update in sorted(by_update):
            vals = by_update[update]
            if all(split in vals for split in target_splits):
                updates.append(update)
                means.append(sum(vals[split] for split in target_splits) / 2.0)

        if not updates:
            continue

        label, color, ls = MODEL_STYLE[model]
        ax.plot(updates, means, color=color, ls=ls, lw=TRANSFER_LINEWIDTH,
                label=label, marker=None, solid_capstyle="round",
                dash_capstyle="round",
                zorder=10 if model == "pretrained_finetune" else 5)
        displayed += 1

    if not displayed:
        ax.text(.5, .5, "No recorded evaluations", ha="center", va="center",
                transform=ax.transAxes, fontsize=TRANSFER_TICK_FONT)

    ax.set_title("Joint count and symbol generalisation",
                 fontsize=TRANSFER_TITLE_FONT, pad=20)
    ax.set_xlabel("Transfer training updates")
    ax.set_ylabel("DEF aligned symbol accuracy")
    _prettify(ax)
    ax.legend(*_ordered_legend_entries([ax]), loc="lower right",
              fontsize=TRANSFER_LEGEND_FONT, handlelength=3.1,
              labelspacing=.45, frameon=False)
    fig.subplots_adjust(left=.14, right=.985, top=.89, bottom=.16)
    save_figure(fig, fig_dir / "fig4_DEF_joint_count_symbol_generalisation")








PAPER_GROUPS = {
    "two_plastic": ("pretrained_finetune", "scratch"),
    "four_conditions": MODEL_LEGEND_ORDER,
}








def read_recorded_csv(path: Path) -> List[Dict]:
    """Read recorded transfer evaluations."""
    if not path.is_file():
        raise FileNotFoundError(f"Measured transfer file missing: {path}")
    with path.open("r", newline="") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        raise ValueError(f"Empty measured transfer file: {path}")
    if not {"model", "update"}.issubset(rows[0]):
        raise ValueError(f"Malformed transfer CSV: missing model or update: {path}")
    return rows


def replot_existing_run(run_dir: Path, out_dir: Path | None = None) -> None:
    """Plot a saved evaluation history."""
    tables = run_dir / "tables"
    measured_eval = read_recorded_csv(tables / "transfer_eval_history.csv")
    if "split" not in measured_eval[0]:
        raise ValueError("transfer_eval_history.csv is missing the 'split' column")
    seen = set()
    for r in measured_eval:
        key = (r["model"], r["split"], int(r["update"]))
        if key in seen:
            raise ValueError(f"Duplicate measured evaluation row: {key}")
        seen.add(key)
    loss_path = tables / "transfer_loss_history.csv"
    loss = read_recorded_csv(loss_path) if loss_path.is_file() else []
    final_path = tables / "final_transfer_summary.csv"
    final = read_recorded_csv(final_path) if final_path.is_file() else []
    destination = out_dir if out_dir is not None else run_dir / "figures" / "replot"
    if destination.resolve() == (run_dir / "figures").resolve():
        raise ValueError("Use a separate --output_dir; do not overwrite the original figures in place")
    destination.mkdir(parents=True, exist_ok=True)
    print(f"READING RESULTS: {(tables / 'transfer_eval_history.csv').resolve()}")
    print(f"WRITING FIGURES: {destination.resolve()}")
    print("LEGEND ORDER:", " | ".join(MODEL_STYLE[m][0] for m in MODEL_LEGEND_ORDER))
    plot_joint_count_symbol_generalisation(measured_eval, destination)
    save_json(destination / "figure_provenance.json", {
        "source_eval_csv": str((tables / "transfer_eval_history.csv").resolve()),
        "source_loss_csv": str(loss_path.resolve()) if loss else None,
        "source_final_csv": str(final_path.resolve()) if final else None,
        "no_retraining": True,

        "losses_unsmoothed": True,
        "comparison_models": sorted({r["model"] for r in measured_eval}),
    })
    print(f"Paper-style plots exported from measured CSVs to {destination}")


# =============================================================================
# Qualitative outputs and checkpoint saving
# =============================================================================

def save_transfer_checkpoint(
    path: Path,
    model: DualStreamRNN,
    optimizer: optim.Optimizer,
    model_name: str,
    config: TransferConfig,
    meta: Dict,
    pretrained_checkpoint: Path,
) -> None:
    torch.save(
        {
            "model_name": model_name,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "transfer_config": asdict(config),
            "original_metadata": meta,
            "pretrained_checkpoint": str(pretrained_checkpoint),
            "dual_input_size": DUAL_INPUT_SIZE,
            "stream_vocab_size": STREAM_VOCAB_SIZE,
            "abc_token_names": ABC_TOKEN_NAMES,
            "def_token_names": DEF_TOKEN_NAMES,
        },
        path,
    )


def write_qualitative_examples(
    path: Path,
    models: Dict[str, DualStreamRNN],
    conditions: Sequence[DualCondition],
    meta: Dict,
    device: torch.device,
    extra_steps: int,
) -> None:
    lines = []
    for model_name, model in models.items():
        lines.append("=" * 90 + "\n")
        lines.append(f"MODEL: {model_name}\n")
        lines.append("=" * 90 + "\n\n")

        for cond in conditions:
            n, m, k, a, b, c, d, e, f = cond
            out = decode_dual_freely(model, cond, meta, device, extra_steps)
            lines.append(
                f"n={n}, m={m}, k={k} | "
                f"ABC=A{a+1}/B{b+1}/C{c+1} | "
                f"DEF=D{d+1}/E{e+1}/F{f+1}\n"
            )
            lines.append(f"ABC tgt : {pretty_sequence(out['abc_target'], ABC_TOKEN_NAMES)}\n")
            lines.append(f"ABC pred: {pretty_sequence(out['abc_pred'], ABC_TOKEN_NAMES)}\n")
            lines.append(f"DEF tgt : {pretty_sequence(out['def_target'], DEF_TOKEN_NAMES)}\n")
            lines.append(f"DEF pred: {pretty_sequence(out['def_pred'], DEF_TOKEN_NAMES)}\n")
            lines.append(
                f"ABC aligned={out['abc_aligned_accuracy']:.4f} | "
                f"DEF aligned={out['def_aligned_accuracy']:.4f} | "
                f"joint exact={out['abc_exact'] and out['def_exact']}\n\n"
            )

    path.write_text("".join(lines))


# =============================================================================
# Main experiment
# =============================================================================

def build_model_conditions(
    requested_models: Sequence[str],
    state: dict,
    meta: Dict,
    transfer_seed: int,
    device: torch.device,
    freeze_mode: str = "core_only",
) -> Tuple[Dict[str, DualStreamRNN], Dict[str, Dict[str, torch.Tensor]]]:
    requested_models = tuple(requested_models)
    unknown = sorted(set(requested_models) - set(MODEL_ORDER))
    if unknown:
        raise ValueError(f"Unknown model conditions: {unknown}. Choices: {MODEL_ORDER}")

    models: Dict[str, DualStreamRNN] = {}
    restore_snapshots: Dict[str, Dict[str, torch.Tensor]] = {}

    # Use identical fresh DEF initialization for both pretrained conditions.
    pretrained_template = initialize_pretrained_dual(
        state,
        hidden_size=meta["hidden_size"],
        init_seed=transfer_seed + 11,
        device=device,
    )

    if "pretrained_frozen" in requested_models:
        m = copy.deepcopy(pretrained_template)
        if freeze_mode == "core_only":
            # Matched frozen-core 2x2 design: same *set* of trainable parameter
            # types as random_frozen; inherited ABC input/head may adapt.
            freeze_recurrent_core(m)
        elif freeze_mode == "legacy_interface":
            # Freeze the ABC interface and train the DEF interface.
            restore_snapshots["pretrained_frozen"] = configure_pretrained_frozen(m)
        else:
            raise ValueError(f"Unknown freeze_mode: {freeze_mode}")
        models["pretrained_frozen"] = m

    if "pretrained_finetune" in requested_models:
        models["pretrained_finetune"] = copy.deepcopy(pretrained_template)

    # Use identical random initialization for scratch and random-frozen controls.
    random_template = initialize_random_dual(
        hidden_size=meta["hidden_size"],
        init_seed=transfer_seed + 29,
        device=device,
    )

    if "scratch" in requested_models:
        models["scratch"] = copy.deepcopy(random_template)

    if "random_frozen" in requested_models:
        m = copy.deepcopy(random_template)
        configure_random_frozen(m)
        models["random_frozen"] = m

    # Preserve requested ordering.
    models = {name: models[name] for name in MODEL_ORDER if name in models}
    return models, restore_snapshots


def run_transfer_experiment(config: TransferConfig) -> None:
    if config.num_updates < 1 or config.evaluate_every < 1:
        raise ValueError("--num_updates and --evaluate_every must be positive")
    device = resolve_device(config.device)
    checkpoint_path = resolve_checkpoint(config)
    dirs = prepare_output_dirs(config, checkpoint_path)

    ckpt = safe_torch_load(checkpoint_path, device)
    state = get_state_dict(ckpt)
    meta = extract_original_metadata(ckpt, state)

    set_seed(config.transfer_seed)
    split_components = build_split_components(meta)

    models, restore_snapshots = build_model_conditions(
        config.models,
        state,
        meta,
        config.transfer_seed,
        device,
        freeze_mode=config.freeze_mode,
    )

    optimizers: Dict[str, optim.Optimizer] = {}
    for name, model in models.items():
        trainable = [p for p in model.parameters() if p.requires_grad]
        if not trainable:
            raise RuntimeError(f"Model {name} has no trainable parameters.")
        optimizers[name] = optim.AdamW(
            trainable,
            lr=config.lr,
            weight_decay=config.adamw_weight_decay,
        )

    criterion = nn.CrossEntropyLoss(ignore_index=PAD)

    print("\nABC -> dual-stream ABC/DEF transfer experiment")
    print("=" * 90)
    print(f"Pretrained checkpoint: {checkpoint_path}")
    print(f"Original seed:         {meta['original_seed']}")
    print(f"Transfer seed:         {config.transfer_seed}")
    print(f"Device:                {device}")
    print(f"Hidden size:           {meta['hidden_size']}")
    print(f"Original input size:   {OLD_INPUT_SIZE}")
    print(f"Dual input size:       {DUAL_INPUT_SIZE}")
    print(f"Output directory:      {dirs['output']}")
    print(f"Frozen-core mode:      {config.freeze_mode}")
    print("\nModel conditions:")
    for name, model in models.items():
        print(
            f"  {name:24s} | trainable={trainable_parameter_count(model):7d} "
            f"/ total={total_parameter_count(model):7d}"
        )

    settings = {
        "transfer_config": asdict(config),
        "pretrained_checkpoint": str(checkpoint_path),
        "original_metadata": meta,
        "task_definition": {
            "input": "[n,m,k] + A/B/C/D/E/F one-hot filler selectors",
            "dual_input_size": DUAL_INPUT_SIZE,
            "abc_target": "A_a^n B_b^m C_c^k STOP",
            "def_target": "D_d^n E_e^m F_f^k STOP",
            "abc_and_def_fillers_sampled_independently": True,
            "shared_counts_across_streams": True,
            "shared_recurrent_core": True,
            "separate_output_heads": True,
        },
        "model_trainable_parameter_counts": {
            name: trainable_parameter_count(model) for name, model in models.items()
        },
    }
    save_json(dirs["output"] / "transfer_config.json", settings)

    # Fixed evaluation conditions so every model is compared on exactly the same trials.
    eval_sets = build_eval_condition_sets(
        split_components,
        num_conditions=config.eval_conditions_per_split,
        seed_base=config.transfer_seed + 50000,
    )

    eval_history: List[Dict] = []
    loss_history: List[Dict] = []

    print("\nInitial evaluation before transfer training...")
    initial_rows = evaluate_all_models(
        models,
        eval_sets,
        meta,
        device,
        config.free_rollout_extra_steps,
        update=0,
    )
    eval_history.extend(initial_rows)

    # Print the central new-stream metric at update 0.
    for name in models:
        row = next(r for r in initial_rows if r["model"] == name and r["split"] == "train")
        print(
            f"  {name:24s} | ABC={row['abc_aligned_accuracy']:.3f} | "
            f"DEF={row['def_aligned_accuracy']:.3f}"
        )

    print("\nStarting transfer training...\n")
    train_components = split_components["train"]

    for update in range(1, config.num_updates + 1):
        x, abc_y, def_y, lengths = make_training_batch(
            config.batch_size,
            train_components,
            meta,
            device,
            seed=config.transfer_seed + update,
        )

        for model_name, model in models.items():
            model.train()
            optimizer = optimizers[model_name]

            abc_logits, def_logits, _, _ = model(x, lengths)
            abc_loss = criterion(abc_logits.permute(0, 2, 1).contiguous(), abc_y)
            def_loss = criterion(def_logits.permute(0, 2, 1).contiguous(), def_y)

            # Equal weighting keeps the scale comparable between the two streams.
            loss = 0.5 * (abc_loss + def_loss)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            if model_name == "pretrained_frozen" and model_name in restore_snapshots:
                restore_pretrained_frozen_parts(model, restore_snapshots[model_name])

            loss_history.append({
                "update": update,
                "model": model_name,
                "loss": float(loss.item()),
                "abc_cross_entropy": float(abc_loss.item()),
                "def_cross_entropy": float(def_loss.item()),
            })

        if update % config.evaluate_every == 0 or update == config.num_updates:
            rows = evaluate_all_models(
                models,
                eval_sets,
                meta,
                device,
                config.free_rollout_extra_steps,
                update=update,
            )
            eval_history.extend(rows)
            # Persist measured histories during long runs, even before final evaluation.
            write_csv_dicts(dirs["tables"] / "transfer_loss_history.csv", loss_history)
            write_csv_dicts(dirs["tables"] / "transfer_eval_history.csv", eval_history)

            print(f"Update {update:5d}")
            for name in models:
                tr = next(r for r in rows if r["model"] == name and r["split"] == "train")
                dc = next(r for r in rows if r["model"] == name and r["split"] == "def_compositional")
                ci = next(r for r in rows if r["model"] == name and r["split"] == "count_interpolation")
                print(
                    f"  {name:24s} | train DEF={tr['def_aligned_accuracy']:.3f} "
                    f"| new-DEF={dc['def_aligned_accuracy']:.3f} "
                    f"| count={ci['def_aligned_accuracy']:.3f} "
                    f"| ABC retention={tr['abc_aligned_accuracy']:.3f}"
                )

    print("\nTransfer training complete. Running final evaluation...")

    final_eval_sets = build_eval_condition_sets(
        split_components,
        num_conditions=config.final_eval_conditions_per_split,
        seed_base=config.transfer_seed + 90000,
    )
    final_rows = evaluate_all_models(
        models,
        final_eval_sets,
        meta,
        device,
        config.free_rollout_extra_steps,
        update=config.num_updates,
    )

    # Save tables.
    write_csv_dicts(dirs["tables"] / "transfer_loss_history.csv", loss_history)
    write_csv_dicts(dirs["tables"] / "transfer_eval_history.csv", eval_history)
    write_csv_dicts(dirs["tables"] / "final_transfer_summary.csv", final_rows)

    # Save final models.
    for name, model in models.items():
        save_transfer_checkpoint(
            dirs["checkpoints"] / f"{name}_final.pt",
            model,
            optimizers[name],
            name,
            config,
            meta,
            checkpoint_path,
        )

    # Qualitative examples use fixed held-out DEF combinations where possible.
    qualitative_pool = final_eval_sets["def_compositional"]
    if not qualitative_pool:
        qualitative_pool = final_eval_sets["train"]
    qualitative_conditions = tuple(qualitative_pool[: config.qualitative_examples])
    write_qualitative_examples(
        dirs["tables"] / "qualitative_dual_stream_examples.txt",
        models,
        qualitative_conditions,
        meta,
        device,
        config.free_rollout_extra_steps,
    )

    if config.make_plots:
        plot_joint_count_symbol_generalisation(eval_history, dirs["figures"])

    print("\nFinal DEF aligned symbol accuracy")
    print("=" * 90)
    for name in models:
        print(f"\n{name}")
        for split in TRANSFER_SPLITS:
            row = next(r for r in final_rows if r["model"] == name and r["split"] == split)
            print(
                f"  {split:36s} | N={int(row['num_conditions']):5d} "
                f"| ABC={row['abc_aligned_accuracy']:.4f} "
                f"| DEF={row['def_aligned_accuracy']:.4f} "
                f"| joint={row['joint_mean_aligned_accuracy']:.4f}"
            )

    print("\nDone.")
    print(f"Outputs: {dirs['output']}")


# =============================================================================
# CLI
# =============================================================================

def parse_args() -> TransferConfig:
    parser = argparse.ArgumentParser(
        description="Transfer an already-trained ABC RNN to a simultaneous ABC/DEF dual-stream task."
    )

    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument(
        "--run_dir",
        type=str,
        help="Original ABC run directory containing checkpoints/abc_rnn_final.pt.",
    )
    source.add_argument("--plot_only_run_dir", type=str,
                        help="Replot an EXISTING transfer run with measured CSVs, no training")
    source.add_argument(
        "--checkpoint",
        type=str,
        help="Direct path to the original abc_rnn_final.pt checkpoint.",
    )

    parser.add_argument("--output_dir", type=str, default=None)
    parser.add_argument("--overwrite", action="store_true")

    parser.add_argument("--transfer_seed", type=int, default=1000)
    parser.add_argument("--num_updates", type=int, default=15000,
                        help="Stochastic minibatch gradient updates (not full-dataset epochs)")
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--adamw_weight_decay", type=float, default=1e-4)

    parser.add_argument("--evaluate_every", type=int, default=250)
    parser.add_argument("--eval_conditions_per_split", type=int, default=96)
    parser.add_argument(
        "--final_eval_conditions_per_split",
        type=int,
        default=800,
        help="Use -1 to exhaustively evaluate the full Cartesian split (can be very slow).",
    )
    parser.add_argument("--free_rollout_extra_steps", type=int, default=5)

    parser.add_argument(
        "--models",
        nargs="+",
        default=MODEL_ORDER,
        choices=MODEL_ORDER,
        help="Model conditions to run.",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="auto",
        help="auto, cpu, cuda, cuda:0, etc.",
    )
    parser.add_argument("--no_plots", action="store_true")
    parser.add_argument("--qualitative_examples", type=int, default=8)
    parser.add_argument("--freeze_mode", choices=("core_only", "legacy_interface"),
                        default="core_only", help="core_only: matched recurrent-only freeze in both frozen models; "
                        "legacy_interface: reproduce earlier setup (also freeze old ABC interface when pretrained)")

    args = parser.parse_args()

    return TransferConfig(
        run_dir=args.run_dir,
        checkpoint=args.checkpoint,
        output_dir=args.output_dir,
        overwrite=args.overwrite,
        transfer_seed=args.transfer_seed,
        num_updates=args.num_updates,
        batch_size=args.batch_size,
        lr=args.lr,
        adamw_weight_decay=args.adamw_weight_decay,
        evaluate_every=args.evaluate_every,
        eval_conditions_per_split=args.eval_conditions_per_split,
        final_eval_conditions_per_split=args.final_eval_conditions_per_split,
        free_rollout_extra_steps=args.free_rollout_extra_steps,
        models=tuple(args.models),
        device=args.device,
        make_plots=not args.no_plots,
        qualitative_examples=args.qualitative_examples,
        freeze_mode=args.freeze_mode,
        plot_only_run_dir=args.plot_only_run_dir,
    )


if __name__ == "__main__":
    import sys
    print(f"RUNNING SCRIPT: {Path(__file__).resolve()}")
    cfg = parse_args()
    try:
        if cfg.plot_only_run_dir:
            replot_existing_run(Path(cfg.plot_only_run_dir),
                                Path(cfg.output_dir) if cfg.output_dir else None)
        else:
            run_transfer_experiment(cfg)
    except (FileNotFoundError, FileExistsError, ValueError, RuntimeError) as exc:
        print(f"\nABC→DEF experiment: {exc}\n", file=sys.stderr)
        sys.exit(2)
