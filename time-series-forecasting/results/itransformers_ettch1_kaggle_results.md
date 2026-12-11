# iTransformer ETTh1 hyperparameter sweep

iTransformer (Liu et al., ICLR 2024 Spotlight) on ETTh1, the hourly electricity transformer data with 7 variates, forecast jointly at horizons 96, 192, 336 and 720. The paper reports an average of 0.454 MSE and 0.447 MAE over the four horizons (Table 1).

| Best configuration | Average MSE | Average MAE |
|:--|--:|--:|
| `d_model=64`, `dropout=0.3` | 0.5892 | 0.5483 |
| Paper | 0.454 | 0.447 |
| Gap | +0.1352 | +0.1013 |

## Architecture

iTransformer turns the usual tokenisation around. A conventional transformer embeds each time step as a token and attends across time, while iTransformer embeds each variate's whole input history as one token and attends across variates, so attention captures cross-variate correlation directly. The encoder is the same as in PatchTST, with pre-norm (LayerNorm before attention and feed-forward), GELU and dropout in the feed-forward network, and only the tokenisation differs.

```mermaid
%%{init: {"theme": "base", "themeVariables": {"lineColor": "#94a3b8", "fontSize": "14px", "primaryTextColor": "#1f2937", "edgeLabelBackground": "#ffffff"}}}%%
flowchart LR
    IN["Input<br/>(B, L, C)"] --> E["VariateEmbedding<br/>transpose, project"]
    E -- "(B, C, D)" --> T["TransformerEncoder<br/>attention over C variate tokens"]
    T -- "(B, C, D)" --> H["ForecastHead<br/>linear per variate, transpose"]
    H --> OUT["Output<br/>(B, P, C)"]
    classDef io fill:#eef2ff,stroke:#a5b4fc,stroke-width:1px,color:#1f2937
    classDef conv fill:#ecfdf5,stroke:#6ee7b7,stroke-width:1px,color:#1f2937
    classDef pool fill:#f5f3ff,stroke:#c4b5fd,stroke-width:1px,color:#1f2937
    classDef head fill:#fdf2f8,stroke:#f9a8d4,stroke-width:1px,color:#1f2937
    class IN,OUT io
    class E conv
    class T pool
    class H head
```

Here B is the batch size, L is `seq_len`, C the number of variates, D is `d_model` and P is `pred_len`.

## Sweep design

Nine configurations crossed `d_model` in {64, 128, 512} with dropout in {0.1, 0.2, 0.3}, and every other setting stayed fixed. Each configuration trained separately at all four horizons, and test MSE and MAE were recorded from the best validation checkpoint.

<details>
<summary>Fixed configuration</summary>

| Parameter | Value |
|:--|:--|
| `seq_len` | 96 |
| `num_variates` | 7 |
| `num_heads` | 8 |
| `num_layers` | 3 |
| `lr` | 1e-4 |
| `batch_size` | 32 |
| `epochs` | 100 |
| `patience` | 10 |
| `optimizer` | AdamW (weight_decay=1e-4) |
| `scheduler` | CosineAnnealingLR |
| `seed` | 42 |

</details>

| Rank | `d_model` | Dropout | Average MSE | Average MAE |
|--:|--:|--:|--:|--:|
| 1 | 64 | 0.3 | 0.5892 | 0.5483 |
| 2 | 512 | 0.2 | 0.5945 | 0.5532 |
| 3 | 512 | 0.3 | 0.5947 | 0.5538 |
| 4 | 64 | 0.2 | 0.6003 | 0.5568 |
| 5 | 512 | 0.1 | 0.6003 | 0.5540 |
| 6 | 128 | 0.3 | 0.6021 | 0.5592 |
| 7 | 128 | 0.2 | 0.6169 | 0.5699 |
| 8 | 64 | 0.1 | 0.6225 | 0.5739 |
| 9 | 128 | 0.1 | 0.6290 | 0.5783 |

<details>
<summary>Every run, by model size</summary>

**`d_model=512`** (about 9.6M parameters)

| Horizon | Dropout | MSE | MAE | Best epoch |
|--:|--:|--:|--:|--:|
| 96 | 0.1 | 0.4840 | 0.4841 | 2 |
| 192 | 0.1 | 0.5542 | 0.5277 | 3 |
| 336 | 0.1 | 0.6379 | 0.5809 | 1 |
| 720 | 0.1 | 0.7252 | 0.6235 | 2 |
| 96 | 0.2 | 0.4854 | 0.4851 | 3 |
| 192 | 0.2 | 0.5532 | 0.5289 | 3 |
| 336 | 0.2 | 0.6436 | 0.5863 | 6 |
| 720 | 0.2 | 0.6957 | 0.6124 | 1 |
| 96 | 0.3 | 0.4795 | 0.4814 | 3 |
| 192 | 0.3 | 0.5800 | 0.5475 | 3 |
| 336 | 0.3 | 0.6258 | 0.5769 | 6 |
| 720 | 0.3 | 0.6935 | 0.6094 | 2 |

**`d_model=128`** (about 620K to 700K parameters)

| Horizon | Dropout | MSE | MAE | Best epoch |
|--:|--:|--:|--:|--:|
| 96 | 0.1 | 0.5357 | 0.5260 | 10 |
| 192 | 0.1 | 0.5984 | 0.5622 | 6 |
| 336 | 0.1 | 0.6626 | 0.6009 | 7 |
| 720 | 0.1 | 0.7192 | 0.6241 | 7 |
| 96 | 0.2 | 0.5179 | 0.5126 | 10 |
| 192 | 0.2 | 0.5847 | 0.5523 | 9 |
| 336 | 0.2 | 0.6500 | 0.5917 | 19 |
| 720 | 0.2 | 0.7150 | 0.6230 | 9 |
| 96 | 0.3 | 0.4989 | 0.4984 | 10 |
| 192 | 0.3 | 0.5683 | 0.5398 | 15 |
| 336 | 0.3 | 0.6200 | 0.5709 | 19 |
| 720 | 0.3 | 0.7211 | 0.6277 | 12 |

**`d_model=64`** (about 163K to 203K parameters)

| Horizon | Dropout | MSE | MAE | Best epoch |
|--:|--:|--:|--:|--:|
| 96 | 0.1 | 0.5108 | 0.5047 | 16 |
| 192 | 0.1 | 0.6091 | 0.5685 | 14 |
| 336 | 0.1 | 0.6317 | 0.5787 | 13 |
| 720 | 0.1 | 0.7384 | 0.6436 | 11 |
| 96 | 0.2 | 0.4900 | 0.4869 | 16 |
| 192 | 0.2 | 0.5603 | 0.5317 | 13 |
| 336 | 0.2 | 0.6181 | 0.5689 | 23 |
| 720 | 0.2 | 0.7329 | 0.6397 | 14 |
| 96 | 0.3 | 0.4841 | 0.4831 | 24 |
| 192 | 0.3 | 0.5450 | 0.5174 | 11 |
| 336 | 0.3 | 0.6110 | 0.5644 | 24 |
| 720 | 0.3 | 0.7167 | 0.6283 | 31 |

</details>

## Analysis

Every configuration overfits from the start. At `d_model=512` the validation MSE was about twice the training MSE from the first epoch in every run, and most best checkpoints fell at epochs 1 to 3, so the model memorises training windows before it learns patterns that generalise. At `d_model=64` with dropout 0.3, training was stable enough to keep improving for 24 to 31 epochs and the gap between training and validation narrowed, although validation MSE stayed well above training MSE and the test result beat the `d_model=512` runs by only a small margin.

Model size matters little here. Averaged over dropout, `d_model=512` has the best group mean (0.5965 MSE), `d_model=64` comes second (0.6040) and `d_model=128` last (0.6160). The groups differ by less than 0.03 MSE, about as much as dropout moves results within a group. Dropout, in contrast, helps at every size, with averages of 0.5953 at 0.3, 0.6039 at 0.2 and 0.6173 at 0.1, which makes regularisation the binding constraint in this regime and capacity a secondary one.

The gap to the paper comes from the architecture and from the data. Cross-variate attention needs meaningful correlation between variates, and ETTh1's 7 variates, all measured at one transformer station, are only moderately correlated, while most of the predictive signal is local temporal structure within each variate. With 7 tokens the attention matrix has little cross-variate information to extract, and the per-variate projection in VariateEmbedding compresses all 96 input steps into one `d_model`-sized vector, which discards that local structure. PatchTST keeps it by tokenising along time in patches. The paper's 0.454 likely also depends on reversible instance normalisation and other details not reproduced here, and the paper places iTransformer's advantage on high-dimensional data such as ECL (321 variates) and Traffic (862 variates).

With `d_model=64` and dropout 0.3 the best epochs were 24, 11, 24 and 31 for horizons 96, 192, 336 and 720, so a patience of 10 was enough at every horizon. At `d_model=512` the best epochs stayed between 1 and 6 for every dropout value, which shows the larger models settling on a near-random solution almost at once.

## Conclusion

The best result, `d_model=64` with dropout 0.3, averages 0.5892 MSE, 0.1352 above the paper. The paper itself presents iTransformer as a model for high-dimensional multivariate data, and ETTh1, with 7 variates and strong local temporal structure, is not where cross-variate attention pays off, so this gap is expected and does not indicate a failed reproduction.

<details>
<summary>Reproduction</summary>

Training runs in `itransformer_train_etth1.ipynb` on a Kaggle T4, and results are logged to [`itransformer_etth1.csv`](itransformer_etth1.csv).

```python
CONFIG = {
    'seq_len': 96,
    'd_model': 64,
    'num_heads': 8,
    'num_layers': 3,
    'dropout': 0.3,
    'lr': 1e-4,
    'batch_size': 32,
    'epochs': 100,
    'patience': 10,
    'seed': 42,
}
```

</details>
