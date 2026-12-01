# -*- coding: utf-8 -*-
"""
YSED - GOOGLE SPEECH-TO-TEXT

Stereo YSED files are converted to mono in memory.
Original WAV files are NOT modified.

Gender is intentionally ignored.
Participant ID is the speaker identity.
"""

import os
import io
import wave
import pandas as pd
import librosa
import soundfile as sf

from google.cloud import speech


# ============================================================
# SETTINGS
# ============================================================

import argparse
parser = argparse.ArgumentParser(description="Generate YSED generate transcripts")
parser.add_argument("--dataset-root", required=True)
parser.add_argument("--output-dir", required=True)
args = parser.parse_args()
os.makedirs(args.output_dir, exist_ok=True)

DATASET_ROOT = args.dataset_root

OUTPUT_FILE = os.path.join(args.output_dir, 'YSED_transcripts.csv')

# Credentials are resolved by Google Application Default Credentials.

# Credentials are resolved by Google Application Default Credentials.


# ============================================================
# GOOGLE SPEECH CLIENT
# ============================================================

client = speech.SpeechClient()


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

    name = os.path.splitext(filename)[0]

    # Format:
    # emotion-sentence-repetition-gender-participant

    parts = name.split("-")

    if len(parts) != 5:
        return None

    emotion_code = parts[0]
    sentence = parts[1]
    repetition = parts[2]

    # Gender deliberately ignored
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

    return {

        "utterance_id":
            name,

        "participant_id":
            participant_id,

        "emotion":
            EMOTION_MAP[
                emotion_code
            ],

        "sentence":
            sentence,

        "repetition":
            repetition
    }


# ============================================================
# CONVERT AUDIO TO MONO 16-BIT WAV IN MEMORY
# ============================================================

def prepare_audio_for_google(audio_path):

    # Load audio
    y, sr = librosa.load(
        audio_path,
        sr=None,
        mono=True
    )

    # Convert to 16-bit PCM WAV in memory
    buffer = io.BytesIO()

    sf.write(
        buffer,
        y,
        sr,
        format="WAV",
        subtype="PCM_16"
    )

    buffer.seek(0)

    return buffer.read(), sr


# ============================================================
# TRANSCRIBE AUDIO
# ============================================================

def transcribe_audio(audio_path):

    content, sample_rate = (
        prepare_audio_for_google(
            audio_path
        )
    )

    audio = speech.RecognitionAudio(
        content=content
    )

    config = speech.RecognitionConfig(

        encoding=
            speech.RecognitionConfig
            .AudioEncoding.LINEAR16,

        sample_rate_hertz=
            sample_rate,

        audio_channel_count=1,

        language_code="ar-EG",

        enable_automatic_punctuation=True
    )

    response = client.recognize(
        config=config,
        audio=audio
    )

    transcript_parts = []

    for result in response.results:

        if len(
            result.alternatives
        ) > 0:

            transcript_parts.append(
                result.alternatives[
                    0
                ].transcript
            )

    return " ".join(
        transcript_parts
    ).strip()


# ============================================================
# LOAD EXISTING TRANSCRIPTS
# ============================================================

existing = {}

if os.path.exists(
    OUTPUT_FILE
):

    print("=" * 70)
    print("EXISTING TRANSCRIPT FILE FOUND")
    print("=" * 70)

    old_df = pd.read_csv(
        OUTPUT_FILE,
        encoding="utf-8-sig"
    )

    if (
        "utterance_id" in old_df.columns
        and
        "transcript" in old_df.columns
    ):

        for _, row in old_df.iterrows():

            transcript = str(
                row["transcript"]
            )

            if (
                transcript.strip() != ""
                and
                transcript != "nan"
            ):

                existing[
                    str(
                        row["utterance_id"]
                    )
                ] = row.to_dict()

    print(
        "Previously completed:",
        len(existing)
    )


# ============================================================
# FIND WAV FILES
# ============================================================

audio_files = []

for root, dirs, files in os.walk(
    DATASET_ROOT
):

    for filename in sorted(files):

        if filename.lower().endswith(
            ".wav"
        ):

            audio_files.append(
                os.path.join(
                    root,
                    filename
                )
            )


print(
    "\nTotal WAV files found:",
    len(audio_files)
)


# ============================================================
# PROCESS
# ============================================================

new_records = dict(existing)

processed_now = 0
skipped_existing = 0
errors = 0


for index, audio_path in enumerate(
    audio_files,
    start=1
):

    filename = os.path.basename(
        audio_path
    )

    parsed = parse_filename(
        filename
    )

    if parsed is None:

        print(
            "\nWARNING - filename not recognized:",
            filename
        )

        continue


    utterance_id = parsed[
        "utterance_id"
    ]


    # --------------------------------------------------------
    # SKIP SUCCESSFULLY TRANSCRIBED FILES
    # --------------------------------------------------------

    if utterance_id in existing:

        skipped_existing += 1

        continue


    print("\n" + "=" * 70)

    print(
        f"Progress: {index}/{len(audio_files)}"
    )

    print(
        "Transcribing:",
        filename
    )

    print(
        "Participant:",
        parsed[
            "participant_id"
        ]
    )

    print(
        "Emotion:",
        parsed["emotion"]
    )


    # --------------------------------------------------------
    # TRANSCRIBE
    # --------------------------------------------------------

    try:

        transcript = transcribe_audio(
            audio_path
        )

        print(
            "Transcript:",
            transcript
        )


        new_records[
            utterance_id
        ] = {

            "utterance_id":
                utterance_id,

            "participant_id":
                parsed[
                    "participant_id"
                ],

            "emotion":
                parsed[
                    "emotion"
                ],

            "sentence":
                parsed[
                    "sentence"
                ],

            "repetition":
                parsed[
                    "repetition"
                ],

            "transcript":
                transcript
        }


        processed_now += 1


    except Exception as e:

        errors += 1

        print(
            "ERROR:",
            filename
        )

        print(
            str(e)
        )


    # --------------------------------------------------------
    # SAVE EVERY 10 SUCCESSFUL TRANSCRIPTIONS
    # --------------------------------------------------------

    if (
        processed_now > 0
        and
        processed_now % 10 == 0
    ):

        temp_df = pd.DataFrame(
            list(
                new_records.values()
            )
        )

        if len(temp_df) > 0:

            temp_df.to_csv(
                OUTPUT_FILE,
                index=False,
                encoding="utf-8-sig"
            )

        print(
            "\nProgress saved."
        )


# ============================================================
# FINAL DATAFRAME
# ============================================================

df = pd.DataFrame(
    list(
        new_records.values()
    )
)


# ============================================================
# SORT ONLY IF DATA EXISTS
# ============================================================

if len(df) > 0:

    df = df.sort_values(
        by=[
            "participant_id",
            "emotion",
            "utterance_id"
        ]
    ).reset_index(
        drop=True
    )


# ============================================================
# DUPLICATE CHECK
# ============================================================

if (
    len(df) > 0
    and
    df[
        "utterance_id"
    ].duplicated().any()
):

    raise ValueError(
        "Duplicate utterance IDs detected."
    )


# ============================================================
# SAVE FINAL FILE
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
print("=" * 70)
print("YSED TRANSCRIPTION COMPLETE")
print("=" * 70)

print(
    "Total transcript records:",
    len(df)
)

print(
    "Unique participants:",
    (
        df["participant_id"].nunique()
        if len(df) > 0
        else 0
    )
)

print(
    "Successfully processed this run:",
    processed_now
)

print(
    "Previously completed/skipped:",
    skipped_existing
)

print(
    "Errors:",
    errors
)

if len(df) > 0:

    print(
        "\nEmpty transcripts:"
    )

    print(
        df[
            "transcript"
        ]
        .fillna("")
        .str.strip()
        .eq("")
        .sum()
    )

    print(
        "\nClass distribution:"
    )

    print(
        df[
            "emotion"
        ].value_counts()
    )


print("\nSaved to:")

print(
    OUTPUT_FILE
)

print("\n" + "=" * 70)
print("COMPLETE")
print("=" * 70)