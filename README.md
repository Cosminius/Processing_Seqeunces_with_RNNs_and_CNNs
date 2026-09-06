# Processing Sequences with RNNs and CNNs

Chapter 13 of **Hands-On Machine Learning with Scikit-Learn and PyTorch** (Aurélien Géron) — the **PyTorch** edition, not the TensorFlow/Keras one.

This repo holds the chapter's main notebook (time series forecasting) plus the three end-of-chapter exercises. Everything runs on `device = "mps"` (Apple Silicon) using PyTorch + `torchmetrics`.

## Notebooks

### `TimeSeriesForecasting.ipynb` — the chapter 13 notebook

Forecasting on the CTA Chicago ridership dataset (daily bus + rail boardings, downloaded automatically from `ageron/data`).

- **Analysis and baselines**: plotting the series, seasonal differencing (`diff(7)`, `diff(12)`), rolling averages, naive forecasting (MAE / MAPE), plus a **SARIMA** model (`statsmodels`) refit in a loop for every day of the validation period.
- **`TimeSeriesDataset`** — a custom `Dataset` that slices the series into sliding windows (56-day window → target is the next day); later subclassed for the multivariate, multi-task, 14-step-ahead and seq2seq variants.
- **Models, in the order the book introduces them**:
  - a linear model (`Flatten` + `Linear`) as the neural baseline;
  - a simple RNN written **by hand** (memory cell = `Linear + Tanh`, looping over time steps), then the same model using `nn.RNN`;
  - a deep RNN (`num_layers=3`);
  - a **multivariate** RNN (rail + bus + one-hot `day_type` = 5 features) and a **multi-task** variant predicting rail and bus at once;
  - **multi-step forecasting**: iterative (feeding predictions back in) vs. direct (a 14-value output);
  - **seq2seq** using `unfold` to build targets at every time step, evaluated per horizon from +1 to +14;
  - `LayerNorm` inside a custom RNN cell, **LSTM** (both `nn.LSTM` and a manual `nn.LSTMCell` loop), **GRU** (`nn.GRU` and `nn.GRUCell`);
  - **downsampling** with `Conv1d` (stride 2) before a GRU;
  - **WaveNet** — `CausalConv1d` (left-side padding only) with dilations `(1,2,4,8) × 2`.
- **Exercise 9** (end of the notebook): the seq2seq model extended to predict **28 values** — both rail *and* bus for the next 14 days, with the output reshaped to `(B, L, 2, 14)` and both forecasts plotted.

Shared infrastructure: `train()` / `evaluate_tm()` with `HuberLoss`, SGD with momentum, `ReduceLROnPlateau`, and MAE from `torchmetrics`; `fit_and_evaluate()` returns the best validation MAE (in riders).

### `Bach_CHORALES.ipynb` — Exercise 10: generating Bach-like music

The JSB Chorales dataset (382 chorales, each time step being 4 notes as piano indices, 0 = silence).

- Loads the CSVs into tensors, plus **audio playback** helpers inside the notebook (notes → frequencies → summed sine waves, `IPython.display.Audio`) and WAV export via `soundfile`.
- Preprocessing: notes are flattened into a single sequence, shifted into the 0–47 range, one-hot encoded over 48 classes, then augmented with three positional features (position in the chord `idx % 4`, position in the bar `idx % 16 // 4`, and relative progress through the piece) — 51 features per time step.
- **Model**: a stack of 4 dilated `CausalConv1d` layers (dilations 1, 2, 4, 8) with ReLU + `BatchNorm1d`, followed by an `LSTM` and a linear head over the 48 notes — i.e. WaveNet + RNN, trained as next-note prediction with `CrossEntropyLoss` and `NAdam`.
- **Generation**: starting from a few seed chords, the model predicts the next note and it gets appended to the sequence — two variants, `argmax` (deterministic) and **temperature** sampling (0.6 / 1.0 / 1.1), each played back as audio.

> Note: the accuracy in the stored outputs reads ~0. That was a metric bug, not a training problem — the model outputs `(B, n_notes, L)`, and flattening it with `reshape(-1, n_notes)` put one class across many timesteps in each row instead of all classes at one timestep. `evaluate_tm` and `train` now transpose the class axis last before flattening, and `ReduceLROnPlateau` uses `mode="max"` since it is fed accuracy. Re-run the training cells to refresh the outputs.

### `QuickDrawClassifcaiton.ipynb` — Exercise 11: QuickDraw sketch classification

A 3-class problem (`bicycle`, `book`, `broccoli`) using the simplified QuickDraw dataset (`.ndjson`, 2000 samples kept per class, only `recognized` drawings).

- Each sketch is a list of strokes; these are concatenated into a **single sequence** where every time step carries 3 features: `x`, `y` (normalized by /255) and the **progress along the current stroke** (0→1), exactly as the exercise suggests. Sequences are truncated/padded to 150 steps.
- **Model**: a 2-layer `LSTM`, hidden size 128, dropout 0.2, classifying from the last hidden state; Adam + `CrossEntropyLoss`, 50 epochs.
- Result: ~**97%** validation accuracy.

### `NO-Classificator.ipynb` — Exercise 12: "yes" / "no" audio classification

Binary classification on self-recorded audio (`datasets/yes_no/yes.wav`, `no.wav`), each file containing many repetitions of the word separated by pauses.

- `torchaudio` / `torchcodec` didn't work in this environment, so loading is done with **`soundfile`** and word segmentation is implemented **by hand** instead of `torchaudio.transforms.Vad`: signal envelope (convolution with a 900-sample moving average) → threshold → transition detection → merging nearby segments (< 4400 samples) → dropping the too-short ones. Different thresholds for "yes" (0.1) and "no" (0.03).
- Each word is cropped/padded to 22050 samples (0.5 s at 44.1 kHz) → 113 examples, split 90 / 23.
- **`WordNet` model**: 6 stride-2 `Conv1d` layers (1→16→32→64→128→256→512) with `BatchNorm1d` + ReLU, downsampling the raw waveform instead of using a Mel spectrogram, followed by a 2-layer `LSTM` and a linear head; `BCEWithLogitsLoss` + Adam, 30 epochs.
- Result: 100% test accuracy — though the test set is only 23 examples, so take that number with a grain of salt.

## Data

The `datasets/` folder (partly ignored by `.gitignore` — `*.csv` and `*.tgz` aren't tracked) contains:

| Folder | Contents | Source |
|---|---|---|
| `ridership/` | CTA Daily Boarding Totals | downloaded by the notebook |
| `jsb_chorales/` | 382 Bach chorales (train/valid/test) | downloaded automatically (`homl.info/bach`) |
| `QuickDraw_dataset/` | `full_simplified_{bicycle,book,broccoli}.ndjson` | downloaded manually |
| `yes_no/` | `yes.wav`, `no.wav` | own recordings |

## Dependencies

`torch`, `torchmetrics`, `pandas`, `numpy`, `matplotlib`, `scikit-learn`, `statsmodels`, `soundfile`.
