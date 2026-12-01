# -*- coding: utf-8 -*-
"""
Created on Sun Sep 13 01:28:58 2026

@author: Haidy
"""

# -*- coding: utf-8 -*-
"""
YSED - Acoustic Feature Extraction

Uses the same acoustic feature extraction methodology
as the EYASE experiment.

Gender is intentionally ignored.
Participant ID is used as the speaker ID.
"""

import os
import numpy as np
import pandas as pd
import librosa

# ============================================================
# SETTINGS
# ============================================================

import argparse
parser = argparse.ArgumentParser(description="Generate YSED extract audio features")
parser.add_argument("--dataset-root", required=True)
parser.add_argument("--output-dir", required=True)
args = parser.parse_args()
os.makedirs(args.output_dir, exist_ok=True)

YSED_ROOT = args.dataset_root

OUTPUT_FILE = os.path.join(args.output_dir, 'YSED_audio_features.csv')

SAMPLE_RATE = 22050
N_MFCC = 13


# ============================================================
# EMOTION MAPPING
# ============================================================

EMOTION_MAP = {
    "a5": "ang",
    "f2": "fear",
    "h3": "hap",
    "s4": "sad",
    "n1": "neu"
}


# ============================================================
# PARSE YSED FILENAME
# ============================================================

def parse_filename(filename):

    # YSED format:
    #
    # emotion-sentence-repetition-gender-participant.wav
    #
    # Example:
    # n1-02-01-01-15.wav

    name = os.path.splitext(filename)[0]

    parts = name.split("-")

    if len(parts) != 5:
        return None

    emotion_code = parts[0]
    sentence = parts[1]
    repetition = parts[2]

    # Gender is deliberately ignored
    gender_code = parts[3]

    participant_id = parts[4]

    if emotion_code not in EMOTION_MAP:
        return None

    try:
        sentence = int(sentence)
        repetition = int(repetition)
        participant_id = int(participant_id)
    except ValueError:
        return None

    emotion = EMOTION_MAP[emotion_code]

    return {
        "utterance_id": name,
        "speaker": str(participant_id),
        "participant_id": participant_id,
        "emotion": emotion,
        "sentence": sentence,
        "repetition": repetition
    }


# ============================================================
# EXTRACT FEATURES
# ============================================================

def extract_features(audio_path):

    y, sr = librosa.load(
        audio_path,
        sr=SAMPLE_RATE,
        mono=True
    )

    features = {}

    # --------------------------------------------------------
    # Duration
    # --------------------------------------------------------

    features["duration"] = len(y) / sr

    # --------------------------------------------------------
    # Energy
    # --------------------------------------------------------

    rms = librosa.feature.rms(y=y)[0]

    features["energy_mean"] = np.mean(rms)
    features["energy_std"] = np.std(rms)
    features["energy_min"] = np.min(rms)
    features["energy_max"] = np.max(rms)

    # --------------------------------------------------------
    # Zero Crossing Rate
    # --------------------------------------------------------

    zcr = librosa.feature.zero_crossing_rate(y)[0]

    features["zcr_mean"] = np.mean(zcr)
    features["zcr_std"] = np.std(zcr)

    # --------------------------------------------------------
    # MFCC
    # --------------------------------------------------------

    mfcc = librosa.feature.mfcc(
        y=y,
        sr=sr,
        n_mfcc=N_MFCC
    )

    for i in range(N_MFCC):

        features[f"mfcc_{i+1}_mean"] = np.mean(
            mfcc[i]
        )

        features[f"mfcc_{i+1}_std"] = np.std(
            mfcc[i]
        )

    # --------------------------------------------------------
    # Spectral Centroid
    # --------------------------------------------------------

    centroid = librosa.feature.spectral_centroid(
        y=y,
        sr=sr
    )[0]

    features["spectral_centroid_mean"] = np.mean(
        centroid
    )

    features["spectral_centroid_std"] = np.std(
        centroid
    )

    # --------------------------------------------------------
    # Spectral Bandwidth
    # --------------------------------------------------------

    bandwidth = librosa.feature.spectral_bandwidth(
        y=y,
        sr=sr
    )[0]

    features["spectral_bandwidth_mean"] = np.mean(
        bandwidth
    )

    features["spectral_bandwidth_std"] = np.std(
        bandwidth
    )

    # --------------------------------------------------------
    # Spectral Rolloff
    # --------------------------------------------------------

    rolloff = librosa.feature.spectral_rolloff(
        y=y,
        sr=sr
    )[0]

    features["spectral_rolloff_mean"] = np.mean(
        rolloff
    )

    features["spectral_rolloff_std"] = np.std(
        rolloff
    )

    # --------------------------------------------------------
    # Spectral Contrast
    # --------------------------------------------------------

    contrast = librosa.feature.spectral_contrast(
        y=y,
        sr=sr
    )

    for i in range(contrast.shape[0]):

        features[f"spectral_contrast_{i+1}_mean"] = np.mean(
            contrast[i]
        )

        features[f"spectral_contrast_{i+1}_std"] = np.std(
            contrast[i]
        )

    # --------------------------------------------------------
    # Chroma
    # --------------------------------------------------------

    chroma = librosa.feature.chroma_stft(
        y=y,
        sr=sr
    )

    for i in range(chroma.shape[0]):

        features[f"chroma_{i+1}_mean"] = np.mean(
            chroma[i]
        )

        features[f"chroma_{i+1}_std"] = np.std(
            chroma[i]
        )

    # --------------------------------------------------------
    # Pitch
    # --------------------------------------------------------

    f0, voiced_flag, voiced_prob = librosa.pyin(
        y,
        fmin=librosa.note_to_hz("C2"),
        fmax=librosa.note_to_hz("C7"),
        sr=sr
    )

    valid_f0 = f0[~np.isnan(f0)]

    if len(valid_f0) > 0:

        features["pitch_mean"] = np.mean(valid_f0)
        features["pitch_std"] = np.std(valid_f0)
        features["pitch_min"] = np.min(valid_f0)
        features["pitch_max"] = np.max(valid_f0)

    else:

        features["pitch_mean"] = 0
        features["pitch_std"] = 0
        features["pitch_min"] = 0
        features["pitch_max"] = 0

    return features


# ============================================================
# PROCESS YSED
# ============================================================

records = []

for root, dirs, files in os.walk(YSED_ROOT):

    for filename in sorted(files):

        if not filename.lower().endswith(".wav"):
            continue

        parsed = parse_filename(filename)

        if parsed is None:

            print(
                "WARNING - filename not recognized:",
                filename
            )

            continue

        audio_path = os.path.join(
            root,
            filename
        )

        print("Processing:", filename)

        try:

            features = extract_features(
                audio_path
            )

            record = {
                "utterance_id": parsed["utterance_id"],
                "speaker": parsed["speaker"],
                "participant_id": parsed["participant_id"],
                "emotion": parsed["emotion"],
                "sentence": parsed["sentence"],
                "repetition": parsed["repetition"]
            }

            record.update(features)

            records.append(record)

        except Exception as e:

            print(
                "ERROR:",
                filename,
                e
            )


# ============================================================
# CREATE DATAFRAME
# ============================================================

df = pd.DataFrame(records)

df = df.sort_values(
    by=[
        "participant_id",
        "emotion",
        "utterance_id"
    ]
).reset_index(drop=True)


# ============================================================
# CHECK DUPLICATES
# ============================================================

duplicates = df[
    df["utterance_id"].duplicated(
        keep=False
    )
]

if len(duplicates) > 0:

    print("\n========================================")
    print("DUPLICATE UTTERANCE IDs FOUND")
    print("========================================")

    print(
        duplicates[
            [
                "utterance_id",
                "speaker",
                "emotion",
                "participant_id"
            ]
        ].to_string(index=False)
    )

    raise ValueError(
        "Duplicate utterance IDs detected."
    )


# ============================================================
# CHECK FEATURE COUNT
# ============================================================

metadata_columns = [
    "utterance_id",
    "speaker",
    "participant_id",
    "emotion",
    "sentence",
    "repetition"
]

feature_columns = [
    c for c in df.columns
    if c not in metadata_columns
]

print("\n========================================")
print("YSED ACOUSTIC FEATURE EXTRACTION")
print("========================================")

print("Number of recordings:", len(df))
print("Number of participants:", df["participant_id"].nunique())
print("Number of acoustic features:", len(feature_columns))

print("\nClass distribution:")
print(df["emotion"].value_counts())

print("\nParticipant distribution:")
print(df["participant_id"].value_counts().sort_index())

print("\nMissing values:")
print(df.isnull().sum().sum())

# ============================================================
# SAVE
# ============================================================

df.to_csv(
    OUTPUT_FILE,
    index=False,
    encoding="utf-8-sig"
)

print("\nSaved to:")
print(OUTPUT_FILE)

print("\n========================================")
print("COMPLETE")
print("========================================")