#!/usr/bin/env python3
"""Changing instructed cycle lengths during continuous generation (Figure 5d).

Loads an existing continuous-ABC checkpoint without further training. The default
schedule contains two (3,2,5), two (9,2,5), and two (3,2,5) cycles in a single
uninterrupted rollout. By default, fits PCA once to all 72 switching-trial states;
constant-count controls are projected into this basis but excluded from the fit.
Exports trajectories, instructed and generated sequences, and full-state
recurrence metrics."""
from __future__ import annotations
import argparse, csv, itertools, json, random, hashlib
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import ticker as mticker
from matplotlib.lines import Line2D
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

def write_csv(path: Path, rows: Sequence[dict]) -> None:
    if not rows:
        return
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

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

def checkpoint_sha256(path: Path):
    hasher = hashlib.sha256()
    with path.open("rb") as f:
        for piece in iter(lambda: f.read(1024 * 1024), b""):
            hasher.update(piece)
    return hasher.hexdigest()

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

def make_schedule_batch(schedules, c, device):
    """Concatenate per-cycle instruction arrays and targets; no resets or marker."""
    examples = []
    for schedule in schedules:
        xs, ys = [], []
        for condition in schedule:
            instr, block = instruction_and_cycle(condition, c)
            xs.append(instr.unsqueeze(0).expand(len(block), -1))
            ys.extend(block)
        examples.append((torch.cat(xs, dim=0), torch.tensor(ys, dtype=torch.long)))
    lengths = torch.tensor([len(y) for _, y in examples], dtype=torch.long)
    x = torch.zeros(len(examples), int(lengths.max()), INPUT_SIZE)
    y = torch.full((len(examples), int(lengths.max())), PAD, dtype=torch.long)
    for i, (inp, target) in enumerate(examples):
        x[i, :len(target)] = inp
        y[i, :len(target)] = target
    return x.to(device), y.to(device), lengths.to(device)

def boundaries(schedule):
    return np.r_[0,np.cumsum([sum(cond[:3]) for cond in schedule])]

def cycle_record(p,t,cond,j,offset):
    n,m,k = cond[:3]
    d = {'cycle':j+1,'n':n,'m':m,'k':k,'a_id':cond[3],'b_id':cond[4],
         'c_id':cond[5],'start_timestep_1based':offset+1,
         'end_timestep_1based':offset+len(t),
         'aligned_symbol_accuracy':float(np.mean(p==t)),
         'exact_cycle':int(np.array_equal(p,t))}
    for name,lo,hi in [('A',0,n),('B',n,n+m),('C',n+m,n+m+k)]:
        d[f'{name}_aligned_accuracy'] = float(np.mean(p[lo:hi]==t[lo:hi]))
        d[f'predicted_{name}_tokens_in_window'] = int(np.sum(p//4 == PHASE_NAMES.index(name)))
    return d

@torch.inference_mode()
def rollout_states(model,schedule,c,device):
    model.eval()
    x,y,lengths=make_schedule_batch([schedule],c,device)
    H,_=model.rnn(x) # h0 defaults to zero once; no reset anywhere within sequence
    p=model.fc(H).argmax(-1)[0].cpu().numpy()
    return {'schedule':schedule,'states':H[0].cpu().numpy().astype(np.float64),
            'prediction':p,'target':y[0].cpu().numpy(),'inputs':x[0].cpu().numpy(),
            'cuts':boundaries(schedule)}

def fit_pca(results, fit_trial_names):
    # Fit on selected trials; project all trials into the same basis.
    # No averaging, smoothing, or per-cycle fitting.
    H=np.concatenate([results[name]['states'] for name in fit_trial_names],axis=0)
    if not np.isfinite(H).all(): raise FloatingPointError('Non-finite hidden states; inspect checkpoint')
    mu=H.mean(0)
    _,s,vh=np.linalg.svd(H-mu,full_matrices=False)
    total=np.sum(s*s)
    if total<=0: raise ValueError('PCA undefined: constant hidden activity')
    pcs=vh[:4]; frac=s*s/total
    for r in results.values(): r['pca']=(r['states']-mu)@pcs.T
    return mu,pcs,frac

def paper_style():
    plt.rcParams.update({'text.usetex':False,'font.family':'serif',
        'font.serif':['cmr10','CMU Serif','Computer Modern Roman','Latin Modern Roman','STIXGeneral','DejaVu Serif'],
        'mathtext.fontset':'cm','font.size':26,'axes.titlesize':30,'axes.labelsize':30,
        'xtick.labelsize':26,'ytick.labelsize':26,'legend.fontsize':24,
        'text.color':GRAY_INK,'axes.labelcolor':GRAY_INK,'axes.titlecolor':GRAY_INK,
        'xtick.color':GRAY_INK,'ytick.color':GRAY_INK,'axes.edgecolor':GRAY_SPINE,
        'axes.spines.top':False,'axes.spines.right':False,'axes.linewidth':1.5,
        'axes.unicode_minus':False,'axes.formatter.use_mathtext':False,
        'svg.fonttype':'none','pdf.fonttype':42,'ps.fonttype':42,
        'figure.facecolor':'white','axes.facecolor':'white','savefig.facecolor':'white'})

def save_fig(fig,base):
    for ext in ('svg','pdf','png'):
        fig.savefig(base.with_suffix('.'+ext),bbox_inches='tight',pad_inches=.15,dpi=150)
    plt.close(fig)

def generated_phase_labels(r):
    """Output role: A=0, B=1, C=2 (four symbols per role)."""
    return np.asarray(r['prediction'], dtype=int) // 4

def generated_cycle_restart_indices(r):
    """First A timestep following a C output, NOT proof of a complete cycle."""
    ph = generated_phase_labels(r)
    return np.flatnonzero((ph[:-1] == 2) & (ph[1:] == 0)) + 1

def generated_segments(r, start, end):
    ph = generated_phase_labels(r)
    cuts = np.r_[start, np.flatnonzero(ph[start+1:end] != ph[start:end-1]) + start + 1, end]
    return [(int(ph[lo]), int(lo), int(hi)) for lo, hi in zip(cuts[:-1], cuts[1:])]

def generated_windows(r):
    # Keep all samples, including initial and terminal observation windows.
    cuts = np.r_[0, generated_cycle_restart_indices(r), len(r['prediction'])]
    return [(int(lo), int(hi)) for lo, hi in zip(cuts[:-1], cuts[1:])]

def instruction_change_indices(r):
    return np.asarray([int(r['cuts'][j]) for j in range(1, len(r['schedule']))
                       if r['schedule'][j] != r['schedule'][j-1]], dtype=int)

def export_generated_audit(results,tables):
    windows=[]; events=[]; lines=[]
    for mode,r in results.items():
        ph=generated_phase_labels(r); restarts=generated_cycle_restart_indices(r)
        target_cuts=np.asarray(r['cuts'][1:-1],dtype=int)
        lines.append(f'\n{mode}: {len(restarts)} observed C-to-A transitions\n')
        for j in range(len(r['schedule'])):
            lo,hi=map(int,r['cuts'][j:j+2]); n,m,k=r['schedule'][j][:3]
            lines.append(f'Instructed cycle {j+1} (n,m,k={n},{m},{k}):\n')
            lines.append('  Target:    '+' '.join(TOKEN_NAMES[int(v)] for v in r['target'][lo:hi])+'\n')
            lines.append('  Generated: '+' '.join(TOKEN_NAMES[int(v)] for v in r['prediction'][lo:hi])+'\n')
        for i,(lo,hi) in enumerate(generated_windows(r)):
            seg=generated_segments(r,lo,hi); roles=[role for role,_,_ in seg]
            windows.append({'mode':mode,'output_window':i+1,'start_timestep':lo+1,'end_timestep':hi,
                'length':hi-lo,'starts_after_observed_C_to_A':int(lo>0),
                'ends_before_observed_C_to_A':int(hi<len(ph)),
                'phase_runs':' '.join(f'{PHASE_NAMES[role]}{b-a}' for role,a,b in seg),
                'ABC_order_only':int(roles==[0,1,2]),
                'generated_symbols':' '.join(TOKEN_NAMES[int(v)] for v in r['prediction'][lo:hi]),
                'aligned_target_symbols':' '.join(TOKEN_NAMES[int(v)] for v in r['target'][lo:hi])})
        for t in restarts:
            nearest=int(target_cuts[np.argmin(abs(target_cuts-t))]) if len(target_cuts) else None
            events.append({'mode':mode,'restart_timestep':int(t)+1,
                'previous_symbol':TOKEN_NAMES[int(r['prediction'][t-1])],
                'new_symbol':TOKEN_NAMES[int(r['prediction'][t])],
                'instructed_cycle':int(np.searchsorted(r['cuts'],t,side='right')),
                'nearest_instructed_start':nearest+1 if nearest is not None else '',
                'offset_from_nearest_start':int(t-nearest) if nearest is not None else ''})
    write_csv(tables/'generated_windows.csv',windows)
    # Always write a header even if the model never produces C-to-A.
    with (tables/'observed_restarts.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=['mode','restart_timestep','previous_symbol','new_symbol',
                      'instructed_cycle','nearest_instructed_start','offset_from_nearest_start'])
        writer.writeheader(); writer.writerows(events)
    (tables/'generated_sequence_examples.txt').write_text(''.join(lines))

PHASE_NAMES = ('A', 'B', 'C')
PHASE_COLORS = ('#C78FBE', '#F0B14A', '#73C0D4')
GRAY_INK, GRAY_SPINE = '#454D56', '#9AA3AD'
GROUP_COLORS = ('#5C6F91', '#2D8F85', '#9B6AA9')


def shared_limits(results, dims):
    pooled = np.concatenate([r['pca'][:, list(dims)] for r in results.values()])
    lo, hi = pooled.min(0), pooled.max(0)
    center = (lo + hi) / 2
    half = max(float((hi-lo).max()) * .60, 1e-4)
    return [(v-half, v+half) for v in center]


def format_pca(ax, limits):
    ax.set(xlim=limits[0], ylim=limits[1], aspect='equal')
    ax.xaxis.set_major_locator(mticker.MaxNLocator(3))
    ax.yaxis.set_major_locator(mticker.MaxNLocator(3))


def count_styles(r):
    counts = list(dict.fromkeys(tuple(c[:3]) for c in r['schedule']))
    styles = [(0, (5, 2.5)), '-', (0, (1, 2)), '-.']
    return {c: styles[i] for i,c in enumerate(counts)}


def regime_groups(r):
    """Chronological contiguous instruction regimes, not unique counts."""
    groups=[]
    for j,cond in enumerate(r['schedule']):
        key=tuple(cond[:3])
        if not groups or groups[-1]['counts']!=key:
            groups.append({'counts':key,'cycles':[]})
        groups[-1]['cycles'].append(j)
    styles=[(0,(7,3)), '-', (0,(1.2,2.5)), '-.', (0,(8,2,2,2)), (0,(3,2))]
    seen=set()
    for i,g in enumerate(groups):
        key=g['counts']
        label='Initial' if i==0 else 'Return' if key in seen else 'Switched'
        a,b=g['cycles'][0]+1,g['cycles'][-1]+1
        g.update(style=styles[i%len(styles)], label=f'{label} ({key[0]}, {key[1]}, {key[2]})',
                 cycle_label=f'cycle {a}' if a==b else f'cycles {a}-{b}', index=i)
        seen.add(key)
    return groups


def regime_handles(r, groups=None):
    return [Line2D([0],[0],color=GRAY_INK,ls=g['style'],lw=7.5,
                   label=f"{g['label']} ({g['cycle_label']})")
            for g in (regime_groups(r) if groups is None else groups)]

def group_handles(groups=None, labels_only=False):
    hs=[]
    if groups is None:
        return hs
    for i,g in enumerate(groups):
        color = GROUP_COLORS[i % len(GROUP_COLORS)]
        hs.append(Line2D([0],[0], color=color, lw=3.8, label=f"{g['label']} ({g['cycle_label']})"))
    return hs


def draw_window(ax, r, lo, hi, dims, ls='-', annotate=True,
                mark_starts=True, mark_restarts=True, alpha=.9):
    z = r['pca'][:, list(dims)]
    ph = generated_phase_labels(r)
    # Colour each edge by its source output role.
    for role, a, b in generated_segments(r, lo, hi):
        q = z[a:min(b+1,hi)]
        if len(q)>1:
            ax.plot(q[:,0],q[:,1],color=PHASE_COLORS[role],lw=3.6,ls=ls,
                    alpha=alpha,solid_capstyle='round',dash_capstyle='round',zorder=3)
        else:
            ax.scatter(*z[a],s=20,color=PHASE_COLORS[role],alpha=alpha,zorder=3)
    if annotate and mark_starts:
        ax.scatter(*z[lo],s=75,facecolor=PHASE_COLORS[ph[lo]],edgecolor=GRAY_INK,lw=1.4,zorder=5)
        ax.scatter(*z[hi-1],s=75,facecolor='white',edgecolor=PHASE_COLORS[ph[hi-1]],lw=2,zorder=5)
    if annotate:
        changes=instruction_change_indices(r)
        changes=changes[(changes>=lo)&(changes<hi)]
        if len(changes):
            ax.scatter(z[changes,0],z[changes,1],marker='s',s=145,facecolor='none',edgecolor=GRAY_INK,lw=1.7,zorder=6)
    if annotate and mark_restarts:
        events=generated_cycle_restart_indices(r)
        events=events[(events>=lo)&(events<hi)]
        if len(events):
            ax.scatter(z[events,0],z[events,1],marker='*',s=150,facecolor=PHASE_COLORS[0],edgecolor=GRAY_INK,lw=1,zorder=7)


def marker_handles(mark_starts=True, mark_restarts=True):
    h=[Line2D([0],[0],marker='s',ls='None',markerfacecolor='none',markeredgecolor=GRAY_INK,markersize=9,label='Instruction change')]
    if mark_starts:
        h += [Line2D([0],[0],marker='o',ls='None',color=GRAY_INK,markersize=8,label='Window start'),
              Line2D([0],[0],marker='o',ls='None',markerfacecolor='white',markeredgecolor=GRAY_INK,markersize=8,label='Window end')]
    if mark_restarts:
        h.append(Line2D([0],[0],marker='*',ls='None',markerfacecolor=PHASE_COLORS[0],markeredgecolor=GRAY_INK,markersize=11,label='Observed C to A'))
    return h


def phase_handles():
    return [Line2D([0],[0],color=c,lw=4,label=f'Generated {p}') for p,c in zip(PHASE_NAMES,PHASE_COLORS)]


def draw_controls(ax, results, dims, styles, cycle=None):
    # Grey constant-count controls: no generated-phase interpretation of grey edges.
    for name, r in results.items():
        if name=='switch': continue
        ls=styles[tuple(r['schedule'][0][:3])]
        indices=range(len(r['schedule'])) if cycle is None else [cycle]
        for j in indices:
            lo,hi=map(int,r['cuts'][j:j+2]); z=r['pca'][lo:hi][:,list(dims)]
            ax.plot(z[:,0],z[:,1],color=GRAY_SPINE,ls=ls,lw=1.7,alpha=.5,zorder=1)


def draw_overlay_boundaries(ax, r, dims, events=False, mark_restarts=True):
    """Mark instructed cycle endpoints and generated C-to-A transitions.

    Start is the first output state, end is the last output state in each
    instructed window. Neither marker implies a hidden-state reset. A star
    marks the first actual A following C (if present), not a verified cycle.
    """
    z = r['pca'][:, list(dims)]
    starts = np.asarray(r['cuts'][:-1], dtype=int)
    ends = np.asarray(r['cuts'][1:], dtype=int) - 1
    if events:
        changes = instruction_change_indices(r)
        if len(changes):
            ax.scatter(*z[changes].T, marker='s', s=580, facecolor='none',
                       edgecolor=GRAY_INK, linewidth=2.3, zorder=11)
    # Large hollow rings and smaller solid disks remain distinguishable
    # even when a start and an end coincide. All points are unshifted.
    ax.scatter(*z[ends].T, marker='o', s=240, facecolor='white',
               edgecolor=GRAY_INK, linewidth=2.7, zorder=12)
    ax.scatter(*z[starts].T, marker='o', s=100, facecolor=GRAY_INK,
               edgecolor='white', linewidth=1.4, zorder=13)
    if events and mark_restarts:
        restarts = generated_cycle_restart_indices(r)
        if len(restarts):
            ax.scatter(*z[restarts].T, marker='*', s=330,
                       facecolor='none', edgecolor=PHASE_COLORS[0],
                       linewidth=2.2, zorder=14)


def overlay_boundary_handles(events=False, mark_restarts=True):
    handles = [
        Line2D([0],[0], marker='o', ls='None', markerfacecolor=GRAY_INK,
               markeredgecolor='white', markersize=10, label='Instructed cycle start'),
        Line2D([0],[0], marker='o', ls='None', markerfacecolor='white',
               markeredgecolor=GRAY_INK, markeredgewidth=2, markersize=13,
               label='Instructed cycle end')]
    if events:
        handles += [Line2D([0],[0], marker='s', ls='None', markerfacecolor='none',
                           markeredgecolor=GRAY_INK, markersize=14, label='Instruction change')]
    if events and mark_restarts:
        handles += [Line2D([0],[0], marker='*', ls='None', markerfacecolor='none',
                           markeredgecolor=PHASE_COLORS[0], markeredgewidth=1.8,
                           markersize=14, label='Generated C to A')]
    return handles


def plot_overlay(results, frac, path, dims=(0,1), annotate=False, controls=False,
                 mark_restarts=True, mark_starts=True, boundaries_only=False):
    paper_style()
    r=results['switch']; styles=count_styles(r)
    fig,ax=plt.subplots(figsize=(13,11),layout='constrained')
    if controls: draw_controls(ax,results,dims,styles)
    for g in regime_groups(r):
        for j in g['cycles']:
            lo,hi=map(int,r['cuts'][j:j+2])
            draw_window(ax,r,lo,hi,dims,ls=g['style'],annotate=False)
    if (annotate or boundaries_only) and mark_starts:
        draw_overlay_boundaries(ax, r, dims, events=annotate and not boundaries_only, mark_restarts=mark_restarts)
    elif annotate and not mark_starts:
        # Keep the old --no_starts option useful without drawing boundary disks.
        z=r['pca'][:, list(dims)]
        changes=instruction_change_indices(r)
        if len(changes):
            ax.scatter(*z[changes].T, marker='s', s=200, facecolor='none', edgecolor=GRAY_INK, lw=2, zorder=11)
        if mark_restarts:
            restarts=generated_cycle_restart_indices(r)
            if len(restarts):
                ax.scatter(*z[restarts].T, marker='*', s=220, facecolor='none', edgecolor=PHASE_COLORS[0], lw=2, zorder=12)
    format_pca(ax,shared_limits(results,dims))
    ax.set_xlabel(f'PC{dims[0]+1} ({frac[dims[0]]:.0%})')
    ax.set_ylabel(f'PC{dims[1]+1} ({frac[dims[1]]:.0%})')
    fig.legend(handles=phase_handles(),loc='outside upper center',ncol=3,frameon=False,fontsize=22)
    handles=regime_handles(r)
    if controls: handles.append(Line2D([0],[0],color=GRAY_SPINE,lw=2,label='Constant controls (grey)'))
    if (annotate or boundaries_only) and mark_starts:
        handles += overlay_boundary_handles(events=annotate and not boundaries_only, mark_restarts=mark_restarts)
    elif annotate:
        handles += marker_handles(False,mark_restarts)
    fig.legend(handles=handles,loc='outside lower center',ncol=2,frameon=False,fontsize=19)
    save_fig(fig,path)







def return_history_audit(results,tables):
    """Compare same instructed lengths at matched ordinal timesteps in full state space.

    Constant-count controls at matching cycle indices estimate ordinary drift.
    Timing errors can contribute to these distances; they are not proof of
    different dynamics at matched generated phase or of hysteresis.
    """
    r=results['switch']; groups=regime_groups(r); initial=groups[0]
    ref=results[f"constant_n{initial['counts'][0]}"]
    baseline=initial['cycles'][-1] # excludes first-cycle transient when possible
    def window(record,j):
        lo,hi=map(int,record['cuts'][j:j+2]); return record['states'][lo:hi]
    def distances(a,b):
        d=np.linalg.norm(a-b,axis=1)
        return float(d[0]),float(d[-1]),float(d.mean())
    rows=[]
    for g in groups[1:]:
        if g['counts']!=initial['counts']: continue
        for j in g['cycles']:
            a,b,c=distances(window(r,baseline),window(r,j))
            d,e,f=distances(window(ref,baseline),window(ref,j))
            h,i,k=distances(window(ref,j),window(r,j))
            lo,hi=map(int,r['cuts'][j:j+2]); clo,chi=map(int,ref['cuts'][j:j+2])
            rows.append({'initial_reference_cycle':baseline+1,'return_cycle':j+1,
                         'n':g['counts'][0],'m':g['counts'][1],'k':g['counts'][2],
                         'initial_vs_return_first_state_L2':a,'initial_vs_return_last_state_L2':b,
                         'initial_vs_return_mean_timestep_L2':c,
                         'constant_control_same_indices_first_state_L2':d,
                         'constant_control_same_indices_last_state_L2':e,
                         'constant_control_same_indices_mean_timestep_L2':f,
                         'return_vs_matched_constant_first_state_L2':h,
                         'return_vs_matched_constant_last_state_L2':i,
                         'return_vs_matched_constant_mean_timestep_L2':k,
                         'return_aligned_accuracy':float(np.mean(r['prediction'][lo:hi]==r['target'][lo:hi])),
                         'control_aligned_accuracy':float(np.mean(ref['prediction'][clo:chi]==ref['target'][clo:chi])),
                         'return_start_phase':PHASE_NAMES[int(r['prediction'][lo]//4)],
                         'control_start_phase':PHASE_NAMES[int(ref['prediction'][clo]//4)]})
    write_csv(tables/'initial_vs_return_full_state.csv',rows)

def recurrence_audit(r, tables):
    """Full-state recurrence, independent of PCA and output labels.

    H[t] is the state AFTER processing input t (zero-based).
    Boundary state before an instructed cycle is H[lo-1] (h0=0 for first).
    H[hi-1] is exactly n+m+k updates later, BEFORE any next instruction.
    This avoids conflating the recurrence measure with a change in input.
    First-output-state distances are separate; a new input may shift them.
    Distances use the observed states in their original coordinates.
    """
    H = r['states']; cuts = r['cuts']; p = r['prediction']
    starts = H[cuts[:-1]]
    pre = np.vstack([np.zeros((1,H.shape[1])), H[cuts[1:-1]-1]])
    rows = []
    for j, cond in enumerate(r['schedule']):
        lo, hi = map(int,cuts[j:j+2])
        before = pre[j]; after = H[hi-1]
        dist = float(np.linalg.norm(after-before))
        span = float(np.linalg.norm(H[lo:hi]-before,axis=1).max())
        has_next = j+1<len(r['schedule'])
        rows.append({'cycle':j+1,'n':cond[0],'m':cond[1],'k':cond[2],
                     'instructed_steps':hi-lo,'initial_transient_cycle':int(j==0),
                     'boundary_return_L2':dist,
                     'max_excursion_from_boundary_L2':span,
                     'return_over_max_excursion':dist/span if span>1e-12 else '',
                     'first_output_state_to_next_first_output_state_L2':float(np.linalg.norm(H[hi]-H[lo])) if has_next else '',
                     'next_instruction_changed':int(tuple(cond)!=tuple(r['schedule'][j+1])) if has_next else '',
                     'generated_start_phase':PHASE_NAMES[int(p[lo]//4)],
                     'generated_end_phase':PHASE_NAMES[int(p[hi-1]//4)],
                     'aligned_symbol_accuracy':float(np.mean(p[lo:hi]==r['target'][lo:hi]))})
    write_csv(tables/'full_state_recurrence_by_cycle.csv',rows)
    pairs=[]
    for i in range(len(starts)):
        for j in range(i+1,len(starts)):
            pairs.append({'cycle_i':i+1,'cycle_j':j+1,
                          'n_i':r['schedule'][i][0],'n_j':r['schedule'][j][0],
                          'pre_input_boundary_L2':float(np.linalg.norm(pre[i]-pre[j])),
                          'first_output_state_L2':float(np.linalg.norm(starts[i]-starts[j]))})
    write_csv(tables/'full_state_start_pairwise_distances.csv',pairs)
    return rows


def save_instruction_schematic(schedule, path):
    """Editable SVG of the instructed schedule, not the generated outputs."""
    from xml.sax.saxutils import escape
    unit, gap, change_gap, margin = 14, 26, 46, 20
    positions, switches = [], []
    x = margin
    for j, cond in enumerate(schedule):
        if j:
            changed = cond != schedule[j-1]
            if changed:
                switches.append(x + change_gap/2)
            x += change_gap if changed else gap
        positions.append(x)
        x += unit * sum(cond[:3])
    width = x + margin
    height = 190
    out = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
           '<title>Instructed counts during continuous testing</title>',
           '<g font-family="STIXGeneral, Times New Roman, serif" font-size="25" fill="#454D56">']
    for j,(left,cond) in enumerate(zip(positions,schedule)):
        counts = cond[:3]
        center = left + unit*sum(counts)/2
        out.append(f'<g id="cycle-{j+1}"><text x="{center}" y="30" text-anchor="middle">Cycle {j+1}</text>')
        xx = left
        for phase,(count,col) in enumerate(zip(counts, PHASE_COLORS)):
            w = unit*count
            out.append(f'<rect id="cycle-{j+1}-{PHASE_NAMES[phase]}" x="{xx}" y="48" width="{w}" height="40" fill="{col}" stroke="white" stroke-width="1.2"/>')
            xx += w
        text = ', '.join(map(str, counts))
        out.append(f'<text x="{center}" y="117" text-anchor="middle">{text}</text></g>')
    for xx in switches:
        out.append(f'<path d="M{xx} 40 V130" fill="none" stroke="#7A8087" stroke-width="1.7" stroke-dasharray="6 5"/>')

    for g in regime_groups({'schedule':schedule}):
        j0,j1=g['cycles'][0],g['cycles'][-1]
        left=positions[j0]; right=positions[j1]+unit*sum(schedule[j1][:3]); center=(left+right)/2
        style=g['style']; dash='' if style=='-' else (' stroke-dasharray="'+ ' '.join(map(str,style[1]))+'"' if isinstance(style,tuple) else ' stroke-dasharray="8 3 2 3"')
        out.append(f'<path d="M{left} 133 H{right}" stroke="#454D56" stroke-width="2.5"{dash} fill="none"/>')
        out.append(f'<text x="{center}" y="161" text-anchor="middle" font-size="23">{g["label"]}</text>')
    out.append('</g></svg>')
    path.write_text(''.join(out), encoding='utf-8')




def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint',type=Path,required=True)
    p.add_argument('--output_dir',type=Path,required=True)
    p.add_argument('--device',default='auto')
    p.add_argument('--n_values',type=int,nargs='+',default=[3,9,3],help='A counts, in temporal order (can increase or decrease)')
    p.add_argument('--m',type=int,default=2)
    p.add_argument('--k',type=int,default=5)
    p.add_argument('--cycles_per_count',type=int,default=2)
    p.add_argument('--fillers',type=int,nargs=3,default=[0,0,1])
    p.add_argument('--pca_fit', choices=['switch_only', 'pooled'], default='switch_only',
                   help='Fit PCA on the switch trial only (default), or pool switch and constant controls.')
    p.add_argument('--paper_only',action='store_true',help='Retained for compatibility; only manuscript plots are generated')
    p.add_argument('--plot_pc34',action='store_true',help='Also export PC3-PC4 from the same PCA fit')
    p.add_argument('--no_restarts',action='store_true',help='Hide observed C-to-A markers on annotated overlay')
    p.add_argument('--no_starts',action='store_true',help='Hide instructed start markers on annotated overlay')
    args=p.parse_args()
    if min(*args.n_values,args.m,args.k,args.cycles_per_count)<1 or len(set(args.n_values))<2 or len(set(args.n_values))>4 or any(v not in range(4) for v in args.fillers):
        p.error('Positive counts/cycle numbers, 2 to 4 distinct A counts, fillers in 0..3 required.')
    torch.set_num_threads(2)
    device=torch.device(('cuda' if torch.cuda.is_available() else 'cpu') if args.device=='auto' else args.device)
    if args.output_dir.exists() and any(args.output_dir.iterdir()):
        raise FileExistsError(f'Use a new output directory: {args.output_dir}')
    model,c,saved=load_existing_checkpoint(args.checkpoint,device)
    schedule=tuple((n,args.m,args.k,*args.fillers) for n in args.n_values for _ in range(args.cycles_per_count))
    r=rollout_states(model,schedule,c,device)
    # Each control starts from zero and runs for the same number of cycles
    # as the switching trial, with its instruction constant throughout.
    results={}
    for n in dict.fromkeys(args.n_values):
        control=tuple((n,args.m,args.k,*args.fillers) for _ in schedule)
        results[f'constant_n{n}']=rollout_states(model,control,c,device)
    results['switch']=r
    # Controls remain available for the numerical audits and optional overlays.
    fit_trial_names = ['switch'] if args.pca_fit == 'switch_only' else list(results)
    fit_description = ('raw hidden states from the switch trial only; controls projected but excluded from fit'
                       if args.pca_fit == 'switch_only' else
                       'pooled raw hidden states from switch trial and one constant-count control per distinct n')
    mu,pcs,frac=fit_pca(results, fit_trial_names)
    print(f'PCA fit: {args.pca_fit}; trials: {fit_trial_names}; states: {sum(len(results[name]["states"]) for name in fit_trial_names)}')
    out=args.output_dir
    tables=out/'tables'; figures=out/'figures'
    tables.mkdir(parents=True,exist_ok=True); figures.mkdir(parents=True,exist_ok=True)
    save_instruction_schematic(schedule, figures/'instructed_cycle_schedule.svg')
    np.savez_compressed(tables/'switch_raw_and_pca.npz',**{key:np.asarray(val) for key,val in r.items()},pca_mean=mu,pca_components=pcs,explained_variance_ratio=frac)
    for mode,record in results.items():
        if mode=='switch': continue
        np.savez_compressed(tables/f'{mode}_raw_and_pca.npz',**{key:np.asarray(val) for key,val in record.items()},pca_mean=mu,pca_components=pcs,explained_variance_ratio=frac)
    np.savez_compressed(tables/'shared_pca_basis.npz',mean=mu,components=pcs,explained_variance_ratio=frac,fit_trial_names=np.asarray(fit_trial_names),fit_state_counts=np.asarray([len(results[name]['states']) for name in fit_trial_names]))
    export_generated_audit(results,tables)
    rows=[]
    for j,cond in enumerate(schedule):
        lo,hi=map(int,r['cuts'][j:j+2]); pred=r['prediction'][lo:hi]; target=r['target'][lo:hi]
        rows.append({**cycle_record(pred,target,cond,j,lo),
                     'target':' '.join(TOKEN_NAMES[int(v)] for v in target),
                     'prediction':' '.join(TOKEN_NAMES[int(v)] for v in pred)})
    write_csv(tables/'accuracy_by_cycle.csv',rows)
    all_rows=[]
    for mode,record in results.items():
        for j,cond in enumerate(record['schedule']):
            lo,hi=map(int,record['cuts'][j:j+2])
            all_rows.append({'trial':mode,**cycle_record(record['prediction'][lo:hi],record['target'][lo:hi],cond,j,lo)})
    write_csv(tables/'all_trials_accuracy_by_cycle.csv',all_rows)
    (out/'manifest.json').write_text(json.dumps({'checkpoint':str(args.checkpoint.resolve()),'checkpoint_sha256':checkpoint_sha256(args.checkpoint),'training_mode':saved.get('training_mode','not recorded; verify checkpoint source'),'schedule':schedule,'pca_fit':fit_description + '; no averaging, resampling, translation or alignment','pca_fit_mode':args.pca_fit,'pca_fit_trial_state_counts':{name:len(results[name]['states']) for name in fit_trial_names},'phase_colour':'actual generated role; edges use source role','line_style':'chronological instruction regime, including distinct style for returned count','return_comparison':'same absolute PCA projection; full-state distances at matched instructed timesteps compared against constant-count control drift; no evidence of hysteresis without further analysis','cycle_windows':'externally scheduled instruction windows, not observed restarts','input_scale':[c.max_n,c.max_m,c.max_k],'recurrence_metric':'L2 between state before first update of an instructed window and state after its final update; no next instruction applied; first cycle includes zero initialisation'},indent=2))
    recurrence = recurrence_audit(r,tables)
    return_history_audit(results,tables)
    plot_overlay(results, frac, figures/'switch_return_overlay_phasecolored_PC1_PC2', dims=(0,1), boundaries_only=True)
    print('\nFull-state boundary recurrence (L2; first cycle includes initial transient):')
    for row in recurrence:
        print(f"  Cycle {row['cycle']}: {row['boundary_return_L2']:.4f} (relative to max excursion: {row['return_over_max_excursion']})")
    for row in rows:
        print(f"Cycle {row['cycle']}: ({row['n']},{row['m']},{row['k']}) | accuracy {row['aligned_symbol_accuracy']:.1%}")
        print('  Target:    ',row['target'])
        print('  Generated: ',row['prediction'])
    print(f'Saved: {figures / "switch_return_overlay_phasecolored_PC1_PC2.svg"}')


if __name__=='__main__':
    main()
