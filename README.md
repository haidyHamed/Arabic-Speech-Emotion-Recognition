# Arabic Speech Emotion Recognition — LOSO experiments

Source code and experimental results for the within-corpus speaker-independent evaluation of acoustic, textual, and spectrogram representations, early fusion, decision-level fusion, and two adapted external baselines. The final V3 experimental outputs for the proposed framework are provided in the SER_results_v3/ directory. Preliminary non-LOSO experiments, original datasets, trained models, and credentials are not distributed. No cross-corpus transfer experiment is implemented.

## Environment

Use Python 3.10 and `python -m pip install -r requirements.txt` in an isolated environment. TensorFlow 2.10.1 and librosa 0.10.2.post1 are documented in the supplied baseline notes; other pins are suggested compatibility choices, not a recovered historical environment. Native Windows GPU training with TensorFlow 2.10 uses CUDA 11.2 and cuDNN 8.1. CPU training is possible but may be slow. The proposed dependency set has not been installed and tested end to end here.

## Data preparation

Obtain EYASE (579 utterances, six speakers, four classes) and YSED (1,432 utterances, 67 participants, five classes) from their authorized providers. Use original WAV files. EYASE filenames follow `fm01_ang (1).wav` or `ml01_ang (1).wav`; YSED filenames follow `emotion-sentence-repetition-gender-participant.wav`. YSED codes a5/f2/h3/s4/n1 map to ang/fear/hap/sad/neu. Class indices: hap=0, ang=1, neu=2, sad=3, fear=4 (YSED only).

Run each command from the repository root, substituting your own paths:

```sh
python feature_extraction/EYASE/extract_audio_features.py --dataset-root /path/to/EYASE-wav --output-dir data/EYASE
python feature_extraction/EYASE/generate_transcripts.py --dataset-root /path/to/EYASE-wav --output-dir data/EYASE
python feature_extraction/EYASE/generate_spectrograms.py --dataset-root /path/to/EYASE-wav --output-dir data/EYASE
python feature_extraction/YSED/extract_audio_features.py --dataset-root /path/to/YSED-wav --output-dir data/YSED
python feature_extraction/YSED/generate_transcripts.py --dataset-root /path/to/YSED-wav --output-dir data/YSED
python feature_extraction/YSED/generate_spectrograms.py --dataset-root /path/to/YSED-wav --output-dir data/YSED
```

Google Speech-to-Text requires an authorized project and Application Default Credentials. Set `GOOGLE_APPLICATION_CREDENTIALS` externally if using a service-account key; never commit it. API calls may incur charges. EYASE uses LINEAR16 WAV input; YSED converts to mono PCM16 in memory at the original sample rate. Both request ar-EG and automatic punctuation. YSED resumes nonempty transcripts from its output CSV. ASR responses may change over time; retain original authorized transcripts locally for exact replication. Inspect errors and missing recordings before training.

Acoustic extraction: mono 22,050 Hz; 81 features comprising duration, RMS (mean/std/min/max), ZCR (mean/std), 13 MFCCs (mean/std), spectral centroid, bandwidth, rolloff (mean/std each), seven spectral contrast bands (mean/std), 12 chroma bins (mean/std), pYIN pitch (mean/std/min/max, C2–C7, zero if no valid voiced frames). Unspecified library arguments retain library defaults. Spectrograms: mono 22,050 Hz, 128 Mel bands, Nyquist upper frequency, power-to-dB relative to maximum, matplotlib 6×4 figure, axes hidden, tight layout and PNG export. The classifier reads PNGs directly, resizes to 64×64 RGB and divides by 255.

Expected data-root layout:

```text
data/EYASE/audio_features.csv
data/EYASE/text_transcripts.csv
data/EYASE/spectrograms.csv
data/EYASE/spectrograms/*.png
data/YSED/YSED_audio_features.csv
data/YSED/YSED_transcripts.csv
data/YSED/YSED_spectrograms.csv
data/YSED/YSED_spectrograms/*.png
```

Audio CSV requires utterance_id, emotion, speaker (EYASE) or participant_id (YSED), and numeric acoustic features. Text CSV requires utterance_id and transcript; spectrogram CSV requires utterance_id and spectrogram_path. Unimodal runs also require speaker and emotion metadata in their respective CSV. The loader aligns modalities by unique utterance ID, checks labels and speaker metadata where present, rejects incomplete corpora, nonfinite acoustic features and empty normalized transcripts. Spectrogram paths are resolved by basename in the specified image directory. Use the final 81-feature acoustic CSVs, not preliminary OpenSMILE or Weka inputs.

## Evaluation and model settings

Outer LOSO holds out one speaker per fold. Text-containing models exclude development utterances whose normalized transcripts exactly match held-out transcripts. Normalization uses NFKC, casefold, non-word punctuation replacement and whitespace collapse. This is exact normalized matching, not semantic deduplication. Acoustic-only and spectrogram-only runs do not filter transcripts. Inner GroupKFold uses up to five speaker-disjoint folds; text-containing inner training partitions exclude matching validation transcripts. Inner fits select late-fusion weights only; fixed-setting unimodal and early-fusion models audit inner partitions without fitting inner models.

| Model | Configuration |
|---|---|
| Acoustic SVM | StandardScaler; RBF SVC, C=10, gamma=scale, probability=True, random_state=42 |
| Text CNN-BiLSTM | Training-only tokenizer, 10,000 vocabulary cap, OOV token, 100 tokens post-pad/truncate; embedding 128, Conv1D 128/kernel 3/ReLU, BiLSTM 64 per direction, dropout .3, dense 64/ReLU, dropout .3, softmax |
| Spectrogram CNN | 64×64×3 input; Conv2D 32/64/128, kernel 3/ReLU, maxpool 2 after each, flatten, dense 128/ReLU, dropout .3, softmax |
| CNN training | Adam, sparse categorical cross-entropy, text 15 epochs, spectrogram 20 epochs, batch 32, fixed epochs, seed 42 |
| Early fusion | Acoustic median imputation and scaling; training-only unigram TF-IDF max 300; flattened spectrogram median imputation, variance filtering and PCA up to 300 components; concatenate then scale; same RBF SVC |
| Late fusion | Shared transcript-filtered development partition; weighted class probabilities from acoustic, spectrogram and text classifiers |

All fitted preprocessing is training-only. Early-fusion PCA applies exclusively to spectrograms before concatenation (nominal 81+300+300=681 dimensions; actual dimensions recorded). SVM and CNN hyperparameters are fixed, not grid-searched in this LOSO implementation. Late fusion searches all 66 nonnegative weight triples summing to one on a 0.1 grid, maximizing pooled inner out-of-fold accuracy (first candidate wins ties). Retrain on the outer development partition, predict held-out speaker using probability argmax. Ablations use equal three-stream weights, equal pairwise weights (0.5 each), and shared-partition unimodal predictions; pairwise weights are not optimized.

## Run experiments

```sh
python strict_loso.py --dataset EYASE --model late_fusion --data-root data/EYASE --output-root results --inner-folds 5 --text-epochs 15 --spec-epochs 20 --batch 32 --seed 42
```

Repeat with `audio_only`, `text_only`, `spectrogram_only`, `early_fusion`, `late_fusion` and both datasets, changing data-root accordingly. Outputs include outer_predictions.csv, split_audit.csv, experiment_configuration.json, confusion matrix, classification report and speaker performance. Early fusion saves dimensions and explained variance; late fusion saves modality probabilities, fusion comparisons and weight stability. Use a fresh output directory for a new experiment. Source/data fingerprints prevent incompatible checkpoint reuse. An interruption inside a fold requires recomputing that fold; ancillary inner OOF checkpoint reconciliation has a known limitation (it filters by utterance speaker rather than outer fold). For complete audit evidence use uninterrupted runs or restart in a fresh directory. Do not overwrite historical results.

## Adapted external baselines

Abd and Alfarag are adapted implementations, not exact reproductions. See [Abd notes](documentation/README_Abd.md) and [Alfarag notes](documentation/README_Alfarag.md) for architecture and adaptation choices. Both require a local WAV map CSV with `utterance_id,wav_path` (one original recording per aligned ID, paths absolute or relative to map). Run after the late-fusion experiment. Keep all three training scripts together.

```sh
python abd_loso.py --dataset EYASE --data-root data/EYASE --wav-map data/EYASE/wav_map.csv --v3-predictions results/EYASE/late_fusion/outer_predictions.csv --output-root results --epochs 9 --batch 8 --augment 9 --seed 42
python alfarag_loso.py --dataset EYASE --data-root data/EYASE --wav-map data/EYASE/wav_map.csv --v3-predictions results/EYASE/late_fusion/outer_predictions.csv --v3-audit results/EYASE/late_fusion/split_audit.csv --output-root results --epochs 30 --batch 32 --augment 7 --seed 42
```

Repeat for YSED. Alfarag supports `--audit-only`. Both use fixed settings and training-only augmentation, original held-out recordings, and aligned outer test IDs. Alfarag additionally reconstructs inner audit counts and speaker sets.

## Statistical analysis

```sh
python statistical_analysis.py --dataset EYASE --output-root results --bootstrap 20000 --seed 42
python external_baseline_statistics.py --dataset EYASE --primary results/EYASE/late_fusion/outer_predictions.csv --compare Abd results/EYASE/abd2026_adapted/outer_predictions.csv --compare Alfarag results/EYASE/alfarag2026/outer_predictions.csv --output results/EYASE/external_statistics --bootstrap 20000
```

Repeat for YSED. The original statistics script computes exact two-sided McNemar tests and Holm adjustment across all included late-fusion comparisons (including ablations when present), and percentile 95% speaker-cluster bootstrap intervals. Its default is 5,000 bootstrap iterations; the commands request 20,000 as reported in the manuscript. The new external statistics utility calculates macro metrics and paired tests, adjusting within the explicitly supplied comparison family. For the four principal baselines use the same utility with four `--compare NAME CSV` arguments. For early versus text use `--primary-name early_fusion --primary ... --compare text_only ...`. A single comparison has no multiplicity adjustment beyond its raw p-value. Correction families must be stated explicitly; historical numerical equivalence of the new utility has not been verified. McNemar does not account for within-speaker clustering; bootstrap intervals do, and six EYASE clusters limit precision.

Optional ASR quality evaluation (requires genuine human reference transcripts):

```sh
python asr_quality.py --references /path/to/reference_pairs.csv --output results/asr_quality
```

CSV columns: utterance_id, reference_transcript, asr_transcript. Computes micro WER/CER after normalization.

## Validation and scope

```sh
python -m unittest discover -s tests -v
```
## Reproduction of Manuscript Statistical Tables

Tables 8–10 can be reproduced directly from the saved outer-LOSO predictions without retraining any models.

## Tables 8 and 9 — Principal-model pairwise statistical comparisons

python statistical_analysis.py --dataset both --output-root SER_results_v3 --bootstrap 5000 --seed 42

The script performs exact two-sided McNemar tests, Holm correction across ten principal-model comparisons per dataset, and speaker-cluster bootstrap confidence interval estimation.

## Table 10 — External baseline comparisons

python verify_table10.py --results-root SER_results_v3 --external-root SER_external_baselines --output Table_10_statistics --bootstrap 20000 --seed 42

The script calculates classification performance metrics and paired statistical comparisons against the adapted external baselines, with Holm correction across two comparisons per dataset.

Formatted tables, full-precision statistical results, and reproducibility metadata are provided for both datasets.

The eight original unit tests pass in the packaging environment. No full training or exact numerical replication was performed during packaging. The six extraction scripts have configurable paths; original model algorithms and settings are retained. The statistical comparison utility was added for reproducibility. Dataset access, historical package versions and the original statistical correction families must be confirmed independently. No license is assigned here; authors should confirm distribution rights and choose a license before public release.
