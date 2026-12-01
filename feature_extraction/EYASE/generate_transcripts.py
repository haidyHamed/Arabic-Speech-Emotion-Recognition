# -*- coding: utf-8 -*-
"""
Created on Fri Sep  4 02:54:37 2026

@author: Haidy
"""

# ============================================================
# 03 - CREATE TRANSCRIPTS USING GOOGLE SPEECH-TO-TEXT
# ============================================================

import os
import re
import pandas as pd

from google.cloud import speech


# ============================================================
# SETTINGS
# ============================================================

import argparse
parser = argparse.ArgumentParser(description="Generate EYASE generate transcripts")
parser.add_argument("--dataset-root", required=True)
parser.add_argument("--output-dir", required=True)
args = parser.parse_args()
os.makedirs(args.output_dir, exist_ok=True)

DATASET_ROOT = args.dataset_root

OUTPUT_FILE = os.path.join(args.output_dir, 'text_transcripts.csv')

# Your Google Cloud credentials
# Set this to your JSON credentials file.

# Credentials are resolved by Google Application Default Credentials.


# ============================================================
# GOOGLE SPEECH CLIENT
# ============================================================

client = speech.SpeechClient()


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
# TRANSCRIBE AUDIO
# ============================================================

def transcribe_audio(audio_path):

    with open(
        audio_path,
        "rb"
    ) as audio_file:

        content = audio_file.read()

    audio = speech.RecognitionAudio(
        content=content
    )

    config = speech.RecognitionConfig(
        encoding=speech.RecognitionConfig.AudioEncoding.LINEAR16,
        language_code="ar-EG",
        enable_automatic_punctuation=True
    )

    response = client.recognize(
        config=config,
        audio=audio
    )

    transcript_parts = []

    for result in response.results:

        transcript_parts.append(
            result.alternatives[0].transcript
        )

    return " ".join(
        transcript_parts
    )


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

        print("\nTranscribing:")
        print(filename)

        try:

            transcript = transcribe_audio(
                audio_path
            )

            print(
                "Transcript:",
                transcript
            )

            records.append({

                "utterance_id":
                    parsed["utterance_id"],

                "speaker":
                    parsed["speaker"],

                "emotion":
                    parsed["emotion"],

                "utterance_number":
                    parsed["utterance_number"],

                "transcript":
                    transcript
            })

        except Exception as e:

            print(
                "ERROR:",
                filename,
                e
            )

            records.append({

                "utterance_id":
                    parsed["utterance_id"],

                "speaker":
                    parsed["speaker"],

                "emotion":
                    parsed["emotion"],

                "utterance_number":
                    parsed["utterance_number"],

                "transcript": ""
            })


# ============================================================
# SAVE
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
    index=False,
    encoding="utf-8-sig"
)


# ============================================================
# SUMMARY
# ============================================================

print("\n========================================")
print("TRANSCRIPTION COMPLETE")
print("========================================")

print("Number of utterances:", len(df))
print("Number of speakers:", df["speaker"].nunique())

print("\nClass distribution:")
print(df["emotion"].value_counts())

print("\nSaved to:")
print(OUTPUT_FILE)