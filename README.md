# Interpretable and reusable dynamics emerge through sequence learning
Mara-Ioana Ivan, Emmanouil Giannakakis, Carlos Wert-Carvajal and Claudia Clopath.

This repository contains the training, evaluation and analysis scripts for the five main figures and supplementary numerical analyses. Run commands from the repository root. The task schematics and final multi-panel manuscript assemblies are separate from these analyses.

## Installation

Use Python 3.10 or later and install the dependencies:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Install the PyTorch distribution appropriate to your hardware. Replace `--device cuda` or `--device cuda:0` with `--device cpu` if necessary. Keep `paper_plot_style.py` beside the other scripts.

## Figure 1 — Sequence generation and generalisation

```bash
bash run_seeds.sh
python figure1_accuracy.py --runs_dir abc_rnn_runs --expected-seeds 10 --out_dir figures/figure1
```

`run_seeds.sh` trains ten independent RNNs (seeds 0–9) and saves checkpoints and evaluation histories. The accuracy analysis reads the recorded CSVs and computes equal-weight split averages within each seed, then mean and sample SD across seeds. It does not interpolate missing evaluations. Existing runs are not overwritten by the shell script.

## Figure 2 — Recurrent state geometry

```bash
python figure2ab_count_pca.py --runs_glob 'abc_rnn_runs/baseline_h100_seed*' --example_seed 0 --values 2 3 4 5 6 7 8 9 10 --projections pca12 pca23 --out_dir figures/figure2ab
python figure2c_role_symbol.py --example_seed 0 --out_dir figures/figure2c
```

Count-dependent trajectories use separate PCA fits for equal-count and vary-one-count sweeps. Phase-end markers use decoded output roles; supplementary count quantification uses instructed phase windows resampled to a common number of bins. Role–symbol geometry uses matched exact-correct trials and a shared PCA across the selected symbol combinations (12 by default). Lines connecting phase centroids are guides, not temporal trajectories.

## Figure 3 — Between-phase connectivity and within-phase progress

```bash
python figure3ab_connectivity.py --example_seed 0 --pref_split count_interpolation --trial_condition 4 4 4 1 0 3 --out_dir figures/figure3ab
python figure3c_ordinal.py --example_seed 0 --split all_counts --max_conditions -1 --top_k_per_role 3 --font_size 50 --out_dir figures/figure3c
```

The connectivity analysis computes mean signed weights between phase-preferring populations. The display has sending groups as rows and receiving groups as columns; the underlying PyTorch weight convention is retained in the original matrix export. The ordinal analysis exports `figure3c_one_neuron_per_phase` and the three supplementary cross-phase grids. Phase preferences in the two commands are computed separately using the indicated trial pools. Unit IDs are zero-based.

## Figure 4 — Transfer to new symbol sequences

```bash
python figure4_transfer.py --run_dir abc_rnn_runs/baseline_h100_seed0 --num_updates 15000 --batch_size 64 --lr 0.0003 --evaluate_every 250 --eval_conditions_per_split 96 --freeze_mode core_only --device cuda:0
```

The four model conditions compare pretrained and randomly initialised recurrent cores with plastic or frozen recurrent weights. In `core_only` mode, input mappings and readouts remain trainable. The joint count–symbol curve averages recorded joint interpolation and extrapolation scores. The horizontal axis denotes gradient updates, not epochs.

To replot recorded transfer results, use `python figure4_transfer.py --plot_only_run_dir PATH_TO_TRANSFER_RUN --output_dir figures/figure4`.

## Figure 5 — Continuous sequence generation

```bash
python figure5_continuous_cycles.py --seed 0 --device cuda --num_updates 15000 --lr 0.001 --batch_size 64 --min_train_cycles 3 --max_train_cycles 4 --eval_horizons 3 4 5 6 --evaluate_every 250 --example_condition 7 3 5 0 0 1 --pca_basis selected --cycles 6 --plot_pc34 --progress_total 12 --progress_rank_on all --min_raw_range 0.1 --progress_num_units 5 --output_dir abc_continuous_loop_runs/abcabc_15k_lr1e3_seed0
```

The continuous network is trained independently, without STOP. The selected PCA uses the 90 hidden-state samples from the six cycles of the (7,3,5) condition. Cycle-progress analysis uses fixed-total count allocations and compares normalised temporal activity across allocations. To analyse an existing checkpoint instead of training, use `--plot_only_checkpoint PATH` with the same analysis options and a separate output directory.

```bash
python figure5_variable_cycles.py --checkpoint abc_continuous_loop_runs/abcabc_15k_lr1e3_seed0/checkpoints/abc_continuous_rnn_final.pt --device cuda --n_values 3 9 3 --m 2 --k 5 --cycles_per_count 2 --fillers 0 0 1 --pca_fit switch_only --paper_only --output_dir abc_variable_cycle_runs/final_325_925_325_switch_only
```

The switching experiment applies the instruction schedule (3,2,5), (3,2,5), (9,2,5), (9,2,5), (3,2,5), (3,2,5) to a single uninterrupted rollout. PCA is fitted to its 72 hidden-state samples only. Constant-count controls are projected into this basis for comparison. The manuscript panel is `switch_return_overlay_phasecolored_PC1_PC2.svg`; markers indicate the first and last output states of the instructed windows. The instructed schedule is also exported as a schematic SVG.

## Supplementary analyses

| Analysis | Script |
|---|---|
| Across-seed count ordering and phase sensitivity (S1) | `figure2ab_count_pca.py` |
| Additional principal components (S2) | `figure2ab_count_pca.py`, `figure2c_role_symbol.py` |
| Ablations of phase-selective neurons (S3) | `supplementary_phase_neuron_ablation_S3.py` |
| Cross-phase ordinal tuning (S4–S6) | `figure3c_ordinal.py` |

Only the numerical figure panels used in the main and supplementary figures are rendered. Numerical CSVs, model checkpoints and analysis metadata are retained for reproducibility. Figure 5c displays the two highest- and two lowest-ranked eligible comparison units from the existing selection procedure, using the normalised profiles for cycles 5–6; both analysis windows remain in the saved arrays.

## Figure files

The commands above generate the following figure components (PDF/SVG/PNG unless otherwise specified).

| Panel | Output stem |
|---|---|
| 1b | `fig1_MAIN_three_generalisation_types` |
| 2a,b | `fig2A_pca12_*`, `fig2B_pca12_*` |
| 2c | `fig2c_blob_grid_only_pc12`, `fig2c_many_ABC_centroids_pc12` |
| 3a,b | `fig3_phase_units_ONE_trial`, `mean_signed_connectivity_cassatt1` |
| 3c | `figure3c_one_neuron_per_phase` |
| 4b | `fig4_DEF_joint_count_symbol_generalisation` |
| 5b | `fig5b_ABC_unit_activity_six_cycles`, `fig5b_PCA_six_cycles_overlay`, `fig5b_PCA_PC3_PC4_overlay` |
| 5c | `fig5c_progress_comparison` |
| 5d | `switch_return_overlay_phasecolored_PC1_PC2`, `instructed_cycle_schedule.svg` |
| S1a,b | `fig2C_joint_count_ordering`, `fig2D_phase_specific_count_sensitivity` |
| S2a,b | `fig2A_pca23_*`, `fig2B_pca23_*` |
| S2c | `fig2c_blob_grid_only_pc34`, `fig2c_many_ABC_centroids_pc34` |
| S3 | `supplementary_ablations` |
| S4–S6 | `supp_ordinal_position_cross_phase_*_preferring_units` |

The count-trajectory legend is exported separately for figure assembly. The standalone task schematics are not included.

## Reproduction notes

- The archive contains source code, not model checkpoints, evaluation CSVs or pre-rendered results. Training creates the inputs needed for the analyses. Original checkpoints and histories can also be used with the analysis commands.
- Commands specify the intended manuscript settings. For exact numerical reproduction, retain the original run configurations, checkpoints, CSVs and software environment. Four analysis scripts retain a rollout cap of target length (including STOP) plus `--extra_steps`; this is one step longer than the baseline cap for the same `extra_steps`. Set the analysis argument to 4 to match the baseline cap of `n+m+k+5`, only if this is consistent with the original run settings.
- Check the across-seed statistics and failure reports: an early STOP can leave an empty instructed phase window, excluding a seed from the count quantification. The reported sample sizes identify the retained seeds.
- All numerical plots are computed from model weights, model outputs or evaluation histories. Normalisation, averaging, phase resampling for supplementary statistics and scatter jitter are documented analysis or display operations. Network diagrams are illustrations, not measured connectivity.
