# -*- coding: utf-8 -*-
"""
Created on Fri Sep  4 02:02:43 2026

@author: Haidy
"""

# ============================================================
# 01 - CREATE AUDIO FEATURES
# ============================================================

import os
import re
import numpy as np
import pandas as pd
import librosa

# ============================================================
# SETTINGS
# ============================================================

import argparse
parser = argparse.ArgumentParser(description="Generate EYASE extract audio features")
parser.add_argument("--dataset-root", required=True)
parser.add_argument("--output-dir", required=True)
args = parser.parse_args()
os.makedirs(args.output_dir, exist_ok=True)

DATASET_ROOT = args.dataset_root

OUTPUT_FILE = os.path.join(args.output_dir, 'audio_features.csv')

SAMPLE_RATE = 22050
N_MFCC = 13


# ============================================================
# PARSE FILE NAME
# ============================================================

def parse_filename(filename):

    # Example:
    # fm01_ang (1).wav
    # mm03_sad (12).wav

    name = os.path.splitext(filename)[0]

    pattern = r"^(fm|ml)(\d+)_(ang|hap|neu|sad)\s*\((\d+)\)$"

    match = re.match(pattern, name, re.IGNORECASE)

    if match is None:
        return None

    gender = match.group(1).lower()
    speaker_number = match.group(2)
    emotion = match.group(3).lower()
    utterance_number = int(match.group(4))

    speaker = gender + speaker_number

    utterance_id = (
        f"{speaker}_{emotion}_{utterance_number}"
    )

    return {
        "utterance_id": utterance_id,
        "speaker": speaker,
        "emotion": emotion,
        "utterance_number": utterance_number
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
    # Basic statistics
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
    # Zero crossing rate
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
    # Spectral centroid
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
    # Spectral bandwidth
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
    # Spectral rolloff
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
    # Spectral contrast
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
# PROCESS DATASET
# ============================================================

records = []

for root, dirs, files in os.walk(DATASET_ROOT):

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
                "emotion": parsed["emotion"],
                "utterance_number": parsed[
                    "utterance_number"
                ]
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
        "speaker",
        "emotion",
        "utterance_number"
    ]
).reset_index(drop=True)


# ============================================================
# CHECK DUPLICATES
# ============================================================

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
                "utterance_number"
            ]
        ].to_string(index=False)
    )

    print("\nDuplicate ID counts:")

    print(
        duplicates[
            "utterance_id"
        ].value_counts()
    )

    print(
        "\nThe script will STOP so we can "
        "inspect the filename structure."
    )

    raise ValueError(
        "Duplicate utterance IDs detected."
    )


# ============================================================
# SAVE
# ============================================================

df.to_csv(
    OUTPUT_FILE,
    index=False
)

print("\n========================================")
print("AUDIO FEATURE EXTRACTION COMPLETE")
print("========================================")

print("Number of utterances:", len(df))
print("Number of speakers:", df["speaker"].nunique())

print("\nClass distribution:")
print(df["emotion"].value_counts())

print("\nSaved to:")
print(OUTPUT_FILE)