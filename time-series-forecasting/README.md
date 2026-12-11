# Time-series forecasting with transformers

From-scratch PyTorch implementations of PatchTST, iTransformer and TimeMixer for long-horizon multivariate forecasting, built from `nn.Module` primitives beside a linear baseline, with a shared dataset loader and unit tests for every model. All are evaluated on ETTh1 under the standard chronological split of Nie et al. (ICLR 2023) and Liu et al. (ICLR 2024).

At horizon 336 the from-scratch PatchTST records a test MSE of 0.467 against 0.485 for the linear baseline. At horizon 96 the linear baseline is ahead, 0.389 against 0.398.

![Forecast against ground truth on the ETTh1 test split at horizon 336](results/plots/forecast_vs_truth_pred336.png)

## Problem and data

Given a look-back window of `seq_len` timesteps across all variates, each model predicts the next `pred_len` steps for all variates jointly, scored by element-wise MSE and MAE over all variates and steps of the held-out test split.

ETTh1 (Electricity Transformer Temperature, hourly) has 17,420 hourly rows of seven variates from a transformer station, the high-, medium- and low-load usage at full and partial capacity (HUFL, HULL, MUFL, MULL, LUFL, LULL) and oil temperature (OT). The source is `ETTh1.csv` from the [ETDataset repository](https://github.com/zhouhaoyi/ETDataset).

| split | rows | indices |
|:--|--:|:--|
| train | 8,640 | 0 - 8,639 |
| val | 2,880 | 8,640 - 11,519 |
| test | 2,880 | 11,520 - 14,399 |

Normalisation is a per-channel z-score fitted on train rows only and applied to val and test. On the train split the seven variates have a mean absolute Pearson correlation of 0.31, from 0.98 for the strongest pair (HUFL, MUFL) to about 0.04 for the weakest.

## Architectures

```mermaid
%%{init: {"theme": "base", "themeVariables": {"lineColor": "#94a3b8", "fontSize": "14px", "primaryTextColor": "#1f2937", "edgeLabelBackground": "#ffffff"}}}%%
flowchart LR
    D["ETTh1 window<br/>seq_len × 7"] --> P["PatchTST<br/>time patches per channel"]
    D --> T["iTransformer<br/>one token per variate"]
    D --> M["TimeMixer<br/>multi-scale MLP mixing"]
    D --> L["linear baseline"]
    P --> F["forecast<br/>pred_len × 7"]
    T --> F
    M --> F
    L --> F
    classDef io fill:#eef2ff,stroke:#a5b4fc,stroke-width:1px,color:#1f2937
    classDef conv fill:#ecfdf5,stroke:#6ee7b7,stroke-width:1px,color:#1f2937
    classDef pool fill:#f5f3ff,stroke:#c4b5fd,stroke-width:1px,color:#1f2937
    classDef add fill:#f8fafc,stroke:#cbd5e1,stroke-width:1px,color:#1f2937
    class D,F io
    class P,T conv
    class M pool
    class L add
```

PatchTST (Nie et al., ICLR 2023) cuts each variate's look-back window into overlapping patches of length 16 with stride 8, projects them to `d_model` with a learned linear layer and sinusoidal positional encodings, and runs a pre-norm transformer encoder over the patches of each variate with shared weights. On ETTh1 it uses seq_len 512, d_model 128, 16 heads, 3 layers, dropout 0.2 and batch size 128, with AdamW (lr 1e-4, weight decay 1e-4), a 10-epoch linear warmup then cosine annealing, early stopping on validation MSE with patience 10, and seed 42.

iTransformer (Liu et al., ICLR 2024) projects each variate's full history to a single `d_model` token, so attention runs across variates, and a per-variate linear head maps `d_model` to `pred_len`. ETTh1 uses the paper's default seq_len of 96.

TimeMixer (Wang et al., ICLR 2024) uses no attention. It average-pools the input into a pyramid of resolutions and splits each scale into seasonal and trend parts. Past-Decomposable-Mixing aggregates seasonal parts from fine to coarse and trend parts from coarse to fine, and Future-Multipredictor-Mixing applies a linear predictor at each scale and ensembles the outputs.

## Results

ETTh1 multivariate test metrics at seed 42. Look-back windows differ by model (512 for PatchTST and TimeMixer, 96 for iTransformer), so figures compare across horizons within a model and not across models.

| model | H=96 | H=192 | H=336 | H=720 |
|:--|--:|--:|--:|--:|
| PatchTST MSE | 0.398 | 0.442 | 0.467 | 0.542 |
| PatchTST MAE | 0.421 | 0.449 | 0.467 | 0.526 |
| iTransformer MSE | 0.484 | 0.545 | 0.611 | 0.717 |
| iTransformer MAE | 0.483 | 0.517 | 0.564 | 0.628 |
| TimeMixer MSE | 0.454 | 0.499 | 0.543 | 0.675 |
| TimeMixer MAE | 0.452 | 0.481 | 0.514 | 0.602 |

The linear baseline (look-back 512) records MSE 0.389 and MAE 0.405 at horizon 96, and MSE 0.485 and MAE 0.471 at horizon 336. Zeng et al. (AAAI 2023) show that simple linear models are strong on these benchmarks, so a transformer that trails one at a given horizon is in line with the literature. PatchTST's error rises steadily with prediction length, the horizon scaling Nie et al. report. All figures are single-seed under a fixed training budget, and the full comparison is in [`benchmark_results.md`](results/benchmark_results.md).

## Anomaly detection

`anomaly/detect.py` loads a trained PatchTST checkpoint and runs sliding-window one-step-ahead inference over the ETTh1 test split. The score at each timestep is the MSE between prediction and observation, and the threshold is the 95th percentile of reconstruction errors on the validation split alone. Two synthetic anomaly types are injected for evaluation, point anomalies (Gaussian noise at 5x the channel std at 20 random timesteps) and contextual anomalies (a 24-hour window zeroed at 3 random places). Precision, recall and F1 per type are in [`anomaly_etth1.md`](results/anomaly_etth1.md). This is reconstruction-error detection, and purpose-built models such as Anomaly Transformer (Xu et al., ICLR 2022) train on anomaly-specific objectives.

## Reproduction

Setup is in the root README. Training runs in Kaggle T4 sessions with ETTh1 attached, one notebook per model, and analysis of the downloaded outputs runs locally on CPU. `python analyze_results.py --model_type patchtst --pred_len 96` draws the plots and per-channel analysis, and `pytest tests/ -v` needs no data. Notebooks are committed without outputs (`nbstripout *.ipynb`).

<details>
<summary>Layout</summary>

```
time-series-forecasting/
├── data/
│   └── ett_dataset.py            -- ETTh1Dataset: sliding window, normalisation, split
├── models/
│   ├── patchtst.py               -- PatchTST from scratch
│   ├── itransformer.py           -- iTransformer from scratch
│   └── timemixer.py              -- TimeMixer from scratch
├── baselines/
│   └── linear_baseline.py        -- Channel-independent linear baseline (DLinear-style)
├── anomaly/
│   └── detect.py                 -- Reconstruction-error anomaly detection
├── synthetic/
│   └── generate.py               -- Multivariate AR(1) generator
├── results/
│   ├── patchtst_etth1.csv        -- PatchTST test metrics, all horizons
│   ├── itransformer_etth1.csv    -- iTransformer test metrics
│   ├── timemixer_etth1.csv       -- TimeMixer test metrics
│   ├── linear_etth1.csv          -- Linear baseline results
│   ├── anomaly_etth1.md          -- Anomaly detection evaluation
│   └── plots/                    -- Forecast and per-channel figures
├── tests/
│   ├── test_patchtst.py
│   ├── test_itransformer.py
│   ├── test_timemixer.py
│   ├── test_ett_dataset.py
│   └── test_generate.py
├── patchtst_train_etth1.ipynb    -- Kaggle T4: all four horizons
├── itransformer_train_etth1.ipynb
├── timemixer_train_etth1.ipynb
└── analyze_results.py            -- CPU: plots and per-channel analysis
```

</details>

## References

Nie, Y., Nguyen, N. H., Sinthong, P., & Kalagnanam, J. (2023). A time series is
worth 64 words: Long-term forecasting with transformers. *ICLR 2023*.
https://arxiv.org/abs/2211.14730

Liu, Y., Hu, T., Zhang, H., Wu, H., Wang, S., Ma, L., & Long, M. (2024).
iTransformer: Inverted transformers are effective for time series forecasting.
*ICLR 2024*. https://arxiv.org/abs/2310.06625

Wang, S., Wu, H., Shi, X., Hu, T., Luo, H., Ma, L., Zhang, J. Y., & Zhou, J.
(2024). TimeMixer: Decomposable multiscale mixing for time series forecasting.
*ICLR 2024*. https://arxiv.org/abs/2405.14616

Zeng, A., Chen, M., Zhang, L., & Xu, Q. (2023). Are transformers effective for
time series forecasting? *AAAI 2023*. https://arxiv.org/abs/2205.13504

Xu, J., Wu, H., Wang, J., & Long, M. (2022). Anomaly transformer: Time series
anomaly detection with association discrepancy. *ICLR 2022*.
https://arxiv.org/abs/2110.02642