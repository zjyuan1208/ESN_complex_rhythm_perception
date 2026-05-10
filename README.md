# ESN Complex Rhythm Perception

Code and checkpoint for reproducing the complex rhythm perception experiments in:

**Oscillatory Hierarchical Reservoirs for Human-like Rhythm Perception and Anticipation**

## Main Entry Points

- `timeserie_prediction/human_like_prediction_complex.py` generates the main Tatum, Tactus, Motor, and Higher Cognition outputs.
- `figure_complex_rhythm/plot.py` generates the main complex-rhythm figures and metrics.
- `figure_complex_rhythm/plot_convert_tables_into_figures_sa.py` converts table values into comparison figures.
- `figure_complex_rhythm/figure8.py` runs the delta-beta analysis.
- `figure_complex_rhythm/test_beta.py` runs additional beta-band diagnostic analysis.

## Checkpoint

The main script expects:

```text
checkpoint/euler_human_like_esn_0.03_1000samples_4.pt
```

This checkpoint is tracked with Git LFS because it is larger than GitHub's normal file-size limit.

## Minimal Reproduction Flow

```bash
python timeserie_prediction/human_like_prediction_complex.py
python figure_complex_rhythm/plot.py
python figure_complex_rhythm/plot_convert_tables_into_figures_sa.py
python figure_complex_rhythm/figure8.py
```

Before running the full workflow, check the hard-coded paths in the scripts and update them if your local project directory differs from `/home/zhyuan/Desktop/ESN`.
