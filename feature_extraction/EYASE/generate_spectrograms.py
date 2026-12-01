# -*- coding: utf-8 -*-
"""
Created on Fri Sep  4 02:49:42 2026

@author: Haidy
"""

# ============================================================
# 02 - CREATE SPECTROGRAMS
# ============================================================

import os
import re
import numpy as np
import pandas as pd
import librosa
import librosa.display
import matplotlib.pyplot as plt


# ============================================================
# SETTINGS
# ============================================================

import argparse
parser = argparse.ArgumentParser(description="Generate EYASE generate spectrograms")
parser.add_argument("--dataset-root", required=True)
parser.add_argument("--output-dir", required=True)
args = parser.parse_args()
os.makedirs(args.output_dir, exist_ok=True)

DATASET_ROOT = args.dataset_root

SPECTROGRAM_ROOT = os.path.join(args.output_dir, 'spectrograms')

OUTPUT_FILE = os.path.join(args.output_dir, 'spectrograms.csv')

SAMPLE_RATE = 22050


# ============================================================
# CREATE OUTPUT DIRECTORY
# ============================================================

os.makedirs(
    SPECTROGRAM_ROOT,
    exist_ok=True
)


# ============================================================
# PARSE FILE NAME
# ============================================================

def parse_filename(filename):

    name = os.path.splitext(filename)[0]

    pattern = r"^(fm|ml)(\d+)_(ang|hap|neu|sad)\s*\((\d+)\)$"

    match = re.match(
        pattern,
        name,
        re.IGNORECASE
    )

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
# PROCESS WAV FILES
# ============================================================

records = []

for root, dirs, files in os.walk(DATASET_ROOT):

    # Do not process previously generated spectrograms
    if os.path.abspath(root).startswith(
        os.path.abspath(SPECTROGRAM_ROOT)
    ):
        continue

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

        print("Creating:", filename)

        try:

            y, sr = librosa.load(
                audio_path,
                sr=SAMPLE_RATE,
                mono=True
            )

            # ------------------------------------------------
            # Mel spectrogram
            # ------------------------------------------------

            mel = librosa.feature.melspectrogram(
                y=y,
                sr=sr,
                n_mels=128,
                fmax=sr // 2
            )

            mel_db = librosa.power_to_db(
                mel,
                ref=np.max
            )

            # ------------------------------------------------
            # Save image
            # ------------------------------------------------

            image_name = (
                parsed["utterance_id"] + ".png"
            )

            image_path = os.path.join(
                SPECTROGRAM_ROOT,
                image_name
            )

            plt.figure(
                figsize=(6, 4)
            )

            librosa.display.specshow(
                mel_db,
                sr=sr,
                x_axis="time",
                y_axis="mel"
            )

            plt.axis("off")
            plt.tight_layout(pad=0)

            plt.savefig(
                image_path,
                bbox_inches="tight",
                pad_inches=0
            )

            plt.close()

            # ------------------------------------------------
            # Record mapping
            # ------------------------------------------------

            records.append({
                "utterance_id":
                    parsed["utterance_id"],

                "speaker":
                    parsed["speaker"],

                "emotion":
                    parsed["emotion"],

                "utterance_number":
                    parsed["utterance_number"],

                "spectrogram_path":
                    image_path
            })

        except Exception as e:

            print(
                "ERROR:",
                filename,
                e
            )


# ============================================================
# SAVE CSV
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
# DUPLICATE CHECK
# ============================================================

if df["utterance_id"].duplicated().any():

    raise ValueError(
        "Duplicate utterance IDs detected."
    )


df.to_csv(
    OUTPUT_FILE,
    index=False
)


# ============================================================
# SUMMARY
# ============================================================

print("\n========================================")
print("SPECTROGRAM CREATION COMPLETE")
print("========================================")

print("Number of spectrograms:", len(df))
print("Number of speakers:", df["speaker"].nunique())

print("\nClass distribution:")
print(df["emotion"].value_counts())

print("\nSaved CSV:")
print(OUTPUT_FILE)

print("\nSpectrogram directory:")
print(SPECTROGRAM_ROOT)