# -*- coding: utf-8 -*-
"""
Created on Mon Sep 14 23:31:02 2026

@author: Haidy
"""

# -*- coding: utf-8 -*-
"""
YSED - CREATE SPECTROGRAMS
Adapted from the EYASE spectrogram extraction methodology
"""

# ============================================================
# IMPORTS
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
parser = argparse.ArgumentParser(description="Generate YSED generate spectrograms")
parser.add_argument("--dataset-root", required=True)
parser.add_argument("--output-dir", required=True)
args = parser.parse_args()
os.makedirs(args.output_dir, exist_ok=True)

DATASET_ROOT = args.dataset_root

SPECTROGRAM_ROOT = os.path.join(args.output_dir, 'YSED_spectrograms')

OUTPUT_FILE = os.path.join(args.output_dir, 'YSED_spectrograms.csv')

SAMPLE_RATE = 22050


# ============================================================
# CREATE OUTPUT DIRECTORY
# ============================================================

os.makedirs(
    SPECTROGRAM_ROOT,
    exist_ok=True
)


# ============================================================
# PARSE YSED FILE NAME
# ============================================================

def parse_filename(filename):

    name = os.path.splitext(filename)[0]

    # --------------------------------------------------------
    # YSED format:
    #
    # emotion-sentence-repetition-gender-participant
    #
    # Example:
    # a5-01-01-01-25.wav
    #
    # a5 = anger
    # 01 = sentence
    # 01 = repetition
    # 01 = gender
    # 25 = participant
    # --------------------------------------------------------

    pattern = (
        r"^(a5|s4|h3|f2|n1)"
        r"-(\d+)"
        r"-(\d+)"
        r"-(\d+)"
        r"-(\d+)$"
    )

    match = re.match(
        pattern,
        name,
        re.IGNORECASE
    )

    if match is None:
        return None

    emotion_code = match.group(1).lower()

    sentence = int(match.group(2))
    repetition = int(match.group(3))
    gender = int(match.group(4))
    participant_id = int(match.group(5))

    # --------------------------------------------------------
    # Emotion mapping
    # --------------------------------------------------------

    emotion_map = {
        "h3": "hap",
        "a5": "ang",
        "n1": "neu",
        "s4": "sad",
        "f2": "fear"
    }

    emotion = emotion_map[
        emotion_code
    ]

    # --------------------------------------------------------
    # Preserve the original filename as the
    # unique utterance identifier
    # --------------------------------------------------------

    utterance_id = name

    return {
        "utterance_id":
            utterance_id,

        "participant_id":
            participant_id,

        "emotion":
            emotion,

        "sentence":
            sentence,

        "repetition":
            repetition,

        "gender":
            gender
    }


# ============================================================
# PROCESS WAV FILES
# ============================================================

records = []

for root, dirs, files in os.walk(DATASET_ROOT):

    # --------------------------------------------------------
    # Do not process previously generated spectrograms
    # --------------------------------------------------------

    if os.path.abspath(root).startswith(
        os.path.abspath(SPECTROGRAM_ROOT)
    ):
        continue

    for filename in sorted(files):

        if not filename.lower().endswith(".wav"):
            continue

        parsed = parse_filename(
            filename
        )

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

        print(
            "Creating:",
            filename
        )

        try:

            # ------------------------------------------------
            # Load audio
            # Same sampling rate as EYASE
            # ------------------------------------------------

            y, sr = librosa.load(
                audio_path,
                sr=SAMPLE_RATE,
                mono=True
            )

            # ------------------------------------------------
            # Mel spectrogram
            # Same parameters as EYASE
            # ------------------------------------------------

            mel = librosa.feature.melspectrogram(
                y=y,
                sr=sr,
                n_mels=128,
                fmax=sr // 2
            )

            # ------------------------------------------------
            # Convert to dB
            # ------------------------------------------------

            mel_db = librosa.power_to_db(
                mel,
                ref=np.max
            )

            # ------------------------------------------------
            # Save image
            # ------------------------------------------------

            image_name = (
                parsed["utterance_id"] +
                ".png"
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

            plt.tight_layout(
                pad=0
            )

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

                "participant_id":
                    parsed["participant_id"],

                "emotion":
                    parsed["emotion"],

                "sentence":
                    parsed["sentence"],

                "repetition":
                    parsed["repetition"],

                "gender":
                    parsed["gender"],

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

df = pd.DataFrame(
    records
)

if len(df) == 0:

    raise ValueError(
        "No spectrograms were created."
    )


df = df.sort_values(
    by=[
        "participant_id",
        "emotion",
        "sentence",
        "repetition"
    ]
).reset_index(
    drop=True
)


# ============================================================
# DUPLICATE CHECK
# ============================================================

if df[
    "utterance_id"
].duplicated().any():

    duplicates = df[
        df["utterance_id"].duplicated(
            keep=False
        )
    ]

    print(
        "\nDUPLICATE UTTERANCE IDs:"
    )

    print(
        duplicates
    )

    raise ValueError(
        "Duplicate utterance IDs detected."
    )


# ============================================================
# SAVE METADATA
# ============================================================

df.to_csv(
    OUTPUT_FILE,
    index=False,
    encoding="utf-8-sig"
)


# ============================================================
# SUMMARY
# ============================================================

print("\n")
print("=" * 60)
print("YSED SPECTROGRAM CREATION COMPLETE")
print("=" * 60)

print(
    "Number of spectrograms:",
    len(df)
)

print(
    "Number of participants:",
    df["participant_id"].nunique()
)

print("\nClass distribution:")

print(
    df["emotion"].value_counts()
    .sort_index()
)

print("\nParticipant distribution:")

print(
    df["participant_id"]
    .value_counts()
    .sort_index()
)

print("\nSaved CSV:")

print(
    OUTPUT_FILE
)

print("\nSpectrogram directory:")

print(
    SPECTROGRAM_ROOT
)