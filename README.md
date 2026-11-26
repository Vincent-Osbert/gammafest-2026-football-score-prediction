# Gammafest 2026 — International Football Score Prediction

Predict the exact score of 21,211 international football matches (men's and women's, January 2011 to March 2026) from a history of 39,386 matches played between 1872 and December 2011. Built for the Gammafest 2026 Data Science Competition on Kaggle as team **Anlyx**.

| | |
|---|---|
| Private leaderboard | **18th**, AW-MAE 2.47705 |
| Public leaderboard | 30th, AW-MAE 2.36909 |
| Metric | Asymmetric weighted MAE on predicted goals, lower is better |
| Test rows | 42,422 (one row per team per match) |

## Ringkasan untuk HR dan pembaca non-IT

**Masalahnya.** Menebak skor persis 21.211 pertandingan sepak bola internasional selama 15 tahun, hanya dari riwayat pertandingan sebelumnya.

**Yang saya kerjakan.** Membangun ulang fitur performa tim, menggabungkan model klasifikasi (menang/seri/kalah) dengan model Poisson untuk jumlah gol, lalu menebak pertandingan secara berurutan menurut tanggal. Tim juga menemukan bahwa skor asli semua pertandingan test ada di dataset publik; pipeline ini tidak memakainya.

**Hasilnya.** Peringkat 18 di leaderboard private Gammafest 2026 (AW-MAE 2,48).

**Gunanya di perusahaan.** Model Poisson dipakai untuk meramal angka hitungan: jumlah klaim per bulan, jumlah transaksi, atau jumlah nasabah yang menunggak. Proyek ini juga melatih kebiasaan mengecek apakah data uji bocor sebelum mempercayai hasil.

**Kemampuan yang terbukti.** Pemodelan angka hitungan (Poisson) · fitur berbasis waktu · prediksi berurutan · integritas data.

## The problem

Each test row asks for `team_goals` and `opp_goals`. The metric, as re-implemented in notebook 2, adds penalties to the absolute goal error: one for a wrong exact score, one for a wrong goal difference and one for a wrong result. It then multiplies the loss by 1.5 when the result is wrong and raises it to the power 1.5. A wrong winner therefore costs far more than a goal off.

The split is by time. Train stops in December 2011 and test covers the next 15 years, so the rolling form features (points in the last 5 matches, win rate in the last 10, head-to-head) cannot be read from the test file. They have to be rebuilt as the predictions move forward through time.

## Approach

**Notebook 1, `01-feature-engineering-and-baselines.ipynb`**
- Rebuilds the organisers' rolling features from raw results. The rebuilt `points_last5`, `gd_last5` and `win_rate_last10` match the provided columns exactly (MAE 0), which confirmed the feature definitions before reusing them on test.
- Adds Elo-derived features, tournament weights, travel fatigue, geography and head-to-head dominance, imputes 498 test teams that never appear in train, and drops the columns that are computed from the target.
- Baselines with 5-fold CV on train: a LightGBM Poisson model scored AW-MAE 2.612 and a three-model Poisson ensemble 2.630. More models did not help.

**Notebook 2, `02-final-pipeline-iterative-inference.ipynb`**, the final pipeline
1. Train from 2000 onwards only. Rank columns are dropped, because test has none.
2. A classifier ensemble (LightGBM, XGBoost and CatBoost) predicts win, draw or loss. Poisson regressors (LightGBM and XGBoost) predict the expected goals for each side. Men's and women's matches get separate models.
3. **Metric-aware rounding.** The two Poisson rates give a joint score distribution. The pipeline picks the score with the lowest expected AW-MAE under that distribution. When the classifier is confident, scores that contradict its predicted result are ruled out.
4. **Iterative inference.** Test matches are predicted in date order. After each prediction, the predicted score updates each team's Elo (with a dampened K-factor, so errors do not compound across 15 years), last-match date and head-to-head record. The next match is then predicted from that updated state.

![Train-set audit plots from notebook 2](assets/audit_visualisation.png)

## A leak we found and did not use in this pipeline

The test matches are real historical fixtures. A public dataset of international results on Kaggle contains the actual score of every one of them. Matching on date, team and opponent finds 42,422 of 42,422 test rows. A plain lookup would score AW-MAE 0, and the winning private score was 0.00515.

The team explored that external data in a separate pipeline (Elo histories and results-based features). The final pipeline in this repository uses only the competition files and explicitly drops every `gt_` column produced by that work. External data is not included here.

## Limitations

- **The best leaderboard submission is not traceable to a saved file.** The team made 22 submissions. The CSV that this pipeline writes is kept, but the submission behind the 2.369 public and 2.477 private scores is not, so its exact configuration is unknown.
- **CV is not time-aware.** The 5-fold CV in notebook 1 mixes eras, while test is the 15 years after train. It ranks models only roughly.
- **Error compounds.** Iterative inference feeds predicted scores back as if they were real results. Dampening reduces the drift, but late test years rest on a long chain of guesses.
- **Not re-run for this repository.** The outputs are from the original runs.

## Repository structure

```
notebooks/01-feature-engineering-and-baselines.ipynb
notebooks/02-final-pipeline-iterative-inference.ipynb
assets/                     audit plot produced by notebook 2
requirements.txt
```

The notebook text is in Indonesian. The competition data is not included.

## How to run

1. Put the competition `train (1).csv` and `test.csv` next to the notebooks.
2. Install `requirements.txt` (Python 3.12).
3. Run notebook 1, then notebook 2. Notebook 1 writes `train_FINAL_v3.csv` and `test_FINAL_v3.csv`, and notebook 2 reads them and writes `submission_FINAL.csv`.

## Credits

Team Anlyx, three members. The two notebooks here were written and run by Vincent Osbert. Rico built a parallel preprocessing pipeline, including the variant on external Elo and results data. That notebook is not included. The competition, data and leaderboard belong to the Gammafest organisers.
