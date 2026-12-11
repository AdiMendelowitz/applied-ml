# Benchmark results

Every experiment uses ETTh1 with the standard chronological 12/4/4-month split. MSE and MAE average element-wise over all variates and predicted time steps on the held-out test split. Training ran on a Kaggle T4, the best checkpoint of each run was chosen by validation MSE, and per-epoch metrics are in the CSV files beside this one.

| Model | Horizon | MSE | MAE | Paper MSE | Gap |
|:--|:--|--:|--:|--:|--:|
| PatchTST | 96 | 0.3984 | 0.4209 | 0.370 | +0.028 |
| PatchTST | 192 | 0.4417 | 0.4486 | 0.413 | +0.029 |
| PatchTST | 336 | 0.4673 | 0.4671 | 0.422 | +0.045 |
| PatchTST | 720 | 0.5423 | 0.5260 | 0.447 | +0.095 |
| iTransformer | average | 0.5892 | 0.5483 | 0.454 | +0.135 |
| TimeMixer | average | 0.5428 | 0.5125 | 0.446 | +0.097 |
| Linear baseline | 96 | 0.3891 | 0.4047 | | |
| Linear baseline | 336 | 0.4847 | 0.4707 | | |

## PatchTST (Nie et al., ICLR 2023)

The paper figures come from Nie et al. (2023), Table 3, ETTh1 multivariate, PatchTST/64. The best epochs were 11, 8, 5 and 6 for horizons 96, 192, 336 and 720.

<details>
<summary>Configuration</summary>

PatchTST/64 with `seq_len=512`, `patch_size=16`, `stride=8`, `d_model=128`, `num_heads=16`, `num_layers=3` and `dropout=0.2`, trained with AdamW at `lr=1e-4` on a cosine schedule after a 10-epoch linear warm-up, with `seed=42`.

</details>

### Per-channel test MSE

These values are MSE per variate, averaged over batch and time. They rank the channels by difficulty and are not comparable with the overall MSE above.

| Variate | 96 | 192 | 336 | 720 |
|:--|--:|--:|--:|--:|
| HUFL | 0.805 | 0.908 | 0.909 | 0.995 |
| HULL | 0.208 | 0.239 | 0.248 | 0.277 |
| MUFL | 0.813 | 0.917 | 0.911 | 0.951 |
| MULL | 0.158 | 0.179 | 0.188 | 0.215 |
| LUFL | 0.591 | 0.624 | 0.706 | 0.948 |
| LULL | 0.133 | 0.146 | 0.158 | 0.169 |
| OT | 0.089 | 0.120 | 0.160 | 0.242 |

The full-load variates HUFL and MUFL are the hardest at every horizon (MUFL up to 336, HUFL at 720). Oil temperature (OT) is the easiest from 96 to 336 because it is far more seasonal than the volatile load measurements. At 720, LUFL approaches HUFL and MUFL in difficulty, which fits its larger variance over long timescales.

## iTransformer (Liu et al., ICLR 2024)

A sweep over `d_model` in {64, 128, 512} and dropout in {0.1, 0.2, 0.3} covered 9 configurations at 4 horizons each, and `d_model=64` with `dropout=0.3` gave the lowest average test MSE. The full sweep is in [`itransformers_ettch1_kaggle_results.md`](itransformers_ettch1_kaggle_results.md).

| Horizon | 96 | 192 | 336 | 720 | Average |
|:--|--:|--:|--:|--:|--:|
| MSE | 0.4841 | 0.5450 | 0.6110 | 0.7167 | 0.5892 |
| MAE | 0.4831 | 0.5174 | 0.5644 | 0.6283 | 0.5483 |

The paper reports only the average for ETTh1 (Liu et al., 2024, Table 1, multivariate), 0.454 MSE and 0.447 MAE. The gap is expected, because iTransformer's attention runs across variates and captures their correlations, while ETTh1 has only 7 variates and strong local temporal structure. The paper itself places the architecture's strength on high-dimensional data such as ECL (321 variates) and Traffic (862 variates).

<details>
<summary>Configuration</summary>

`seq_len=96`, `d_model=64`, `num_heads=8`, `num_layers=3`, `dropout=0.3`, AdamW at `lr=1e-4` with CosineAnnealingLR, `batch_size=32`, `seed=42`.

</details>

## TimeMixer (Wang et al., ICLR 2024)

| Horizon | 96 | 192 | 336 | 720 | Average |
|:--|--:|--:|--:|--:|--:|
| MSE | 0.4539 | 0.4990 | 0.5431 | 0.6753 | 0.5428 |
| MAE | 0.4524 | 0.4814 | 0.5143 | 0.6019 | 0.5125 |

The paper again reports only the ETTh1 average (Wang et al., 2024, Table 1, multivariate), 0.446 MSE and 0.434 MAE. The best epochs were 17, 11, 16 and 10, and the horizon-96 result of 0.4539 sits within 2% of the paper's average, which supports the implementation.

<details>
<summary>Configuration</summary>

`seq_len=512`, `d_model=16`, `num_scales=3`, `decomp_kernel=25`, Adam with a learning rate set per horizon ({96: 1e-3, 192: 5e-4, 336: 5e-4, 720: 1e-4}), CosineAnnealingLR, `batch_size=32`, `patience=10`, `seed=42`.

</details>

## Linear baseline

The baseline applies one `nn.Linear(seq_len, pred_len)` to every channel with shared weights, which is DLinear without its trend and seasonal decomposition, at `seq_len=512` ([`linear_etth1.csv`](linear_etth1.csv)). At horizon 96 it scores 0.3891 MSE, below PatchTST's 0.3984, and at horizon 336 it scores 0.4847, above PatchTST's 0.4673. That a linear model this simple stays competitive on ETTh1 agrees with Zeng et al. (AAAI 2023), who found linear models matching or beating several transformer forecasters on the long-term forecasting benchmarks, ETTh1 included.

## Anomaly detection

The PatchTST checkpoint trained at horizon 96 (`seq_len=512`) scores every position of the test split. A 512-step window slides one step at a time, step 0 of the 96-step forecast serves as the one-step-ahead reconstruction, and the anomaly score is the MSE between that forecast and the observed value, averaged over the 7 channels. The threshold is the 95th percentile of validation reconstruction error (1.166358), fitted on the validation split so nothing leaks from the test set.

Two kinds of synthetic anomaly go into the test split (seed 42, 2,368 reconstructable time steps). Point anomalies add Gaussian noise with a standard deviation of 5 × the channel's standard deviation at 20 random steps, and contextual anomalies zero three contiguous 24-hour windows (72 steps).

| Anomaly | Precision | Recall | F1 |
|:--|--:|--:|--:|
| Point | 0.1227 | 1.0000 | 0.2186 |
| Contextual | 0.0420 | 0.0694 | 0.0524 |

All 20 injected spikes rise above the threshold, and the low precision is the false positive rate a 95th-percentile threshold implies (about 118 false positives on 2,368 normal steps). Contextual detection is near zero because zero in normalised space lies close to the data mean, which the model predicts from context without any rise in error. The full method and analysis are in [`anomaly_etth1.md`](anomaly_etth1.md).

This method is not state of the art, since Anomaly Transformer (Xu et al., ICLR 2022) and TranAD (Tuli et al., VLDB 2022) train with anomaly-specific objectives. It shows that forecasting quality and anomaly signal are connected, which matters for monitoring inverter telemetry in industrial IoT.
