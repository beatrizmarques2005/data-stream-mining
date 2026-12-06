# Data provenance

No data file is stored in this repository. The synthetic streams are generated in code, and the only real dataset (Elec2) is downloaded by `river` on the first run.

## Elec2 (real stream)

| Field | Value |
|---|---|
| Provider | `river.datasets.Elec2` (river 0.26.1) |
| Source file | `electricity.csv`, downloaded from <https://maxhalford.github.io/files/datasets/electricity.zip> into `~/river_data/Elec2/` |
| Original data | M. Harries, *SPLICE-2 Comparative Evaluation: Electricity Pricing*, University of New South Wales, 1999. This is the normalised version used by MOA and river ([DataHub description](https://datahub.io/machine-learning/electricity)) |
| Retrieved | 26 Nov 2026 (date of the cached file used for the reported results) |
| Time range | 7 May 1996 – 5 Dec 1998, New South Wales (Australia) electricity market |
| One observation | One 30-minute period: 48 per day, 45 312 in total, in time order |
| Label | `class`: `UP` (1) or `DOWN` (0), whether the NSW price is above or below its moving average over the last 24 hours. 42.5% UP |
| Missing values | No empty cells. But `vicprice`, `vicdemand` and `transfer` are constant for the first 17 424 observations (about the first year): the Victoria data is missing there and the provider filled it with a single value. We keep the file as it is |

Features, in the order they are used:

| Feature | Meaning | Range in the file |
|---|---|---|
| `date` | Day of the observation, normalised | 0 – 1 |
| `day` | Day of the week | 1 – 7 |
| `period` | Half-hour of the day (0 = 00:00, 1 = 23:30), normalised | 0 – 1 |
| `nswprice` | NSW electricity price, normalised | 0 – 1 |
| `nswdemand` | NSW electricity demand, normalised | 0 – 1 |
| `vicprice` | Victoria electricity price, normalised | 0 – 1 |
| `vicdemand` | Victoria electricity demand, normalised | 0 – 1 |
| `transfer` | Scheduled transfer between the two states, normalised | 0 – 1 |

The provider already normalised the original units (prices in AUD/MWh, demand in MW) to [0, 1], so the original units cannot be recovered from this file.

**Preprocessing in this project** (`extension/streams.py`, `load_elec2`, and section 3.2 of `notebooks/complete.ipynb`):

1. All 8 features are kept, as in the baseline's `Elec2_real` stream. `date` is a time index, so it lets a model know where it is in the stream. We keep it to stay identical to the baseline; it is the same input for every detector.
2. Every feature is min–max scaled to [0, 1] with the minimum and maximum of the whole stream, as in the baseline. This uses information from the future (an offline step) and only matters for `day`; the other features are already in [0, 1].
3. The stream is read once, in its original order. The loader stops with an error if the file can't be downloaded, has a different number of rows, or contains non-numeric values.

## Synthetic streams

Generated with `river.datasets.synth` in `extension/streams.py`, with the seeds listed in the notebook's `CONFIG` (saved to `results/experiment_config.json`):

| Stream | Generator | Drift |
|---|---|---|
| SEA_Abrupt | `SEA(variant=k, noise=0.1, seed=seed+k)`, concept k = 0..3 | abrupt at 3000, 6000, 9000 |
| SEA_Gradual | same four concepts | sigmoid transitions of width 1000 centred at 3000, 6000, 9000 |
| Sine_Recurring | `Sine(classification_function=k % 2, balance_classes=True, seed=seed+k)` | abrupt at 3000, 6000, 9000, concepts F0 → F1 → F0 → F1 |
| Hyperplane | `Hyperplane(n_features=6, n_drift_features=4, mag_change=0.001, noise_percentage=0.05, sigma=0.1, seed=seed)` | continuous rotation, no drift point (control) |

Each stream has 12 000 samples. In SEA and Sine only the labelling rule changes at a drift (P(y|x)); the distribution of x stays the same.
