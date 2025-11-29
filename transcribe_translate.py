#!/usr/bin/env python3
import os
import argparse
import tempfile
import subprocess
from pathlib import Path
from math import ceil
import whisper
from tqdm import tqdm

# Extract audio from video using ffmpeg

def extract_audio(input_path: str, output_path: str, sample_rate: int = 16000):
    cmd = [
        "ffmpeg", "-y", "-i", str(input_path),
        "-ac", "1", "-ar", str(sample_rate), "-vn", str(output_path)
    ]
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

# Write SRT file

def write_srt(segments, srt_path):
    def fmt_time(s):
        hours = int(s // 3600)
        minutes = int((s % 3600) // 60)
        seconds = int(s % 60)
        millis = int((s - int(s)) * 1000)
        return f"{hours:02d}:{minutes:02d}:{seconds:02d},{millis:03d}"

    with open(srt_path, "w", encoding="utf-8") as f:
        for i, seg in enumerate(segments, start=1):
            start = fmt_time(seg['start'])
            end = fmt_time(seg['end'])
            text = seg['text'].strip()
            # Proper SRT block
            f.write(f"{i}\n{start} --> {end}\n{text}\n\n")

def get_audio_duration(path):
    cmd = [
        "ffprobe", "-v", "error",
        "-show_entries", "format=duration",
        "-of", "default=noprint_wrappers=1:nokey=1",
        str(path)
    ]
    res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, check=True)
    return float(res.stdout.strip())

# Transcribe + translate using Whisper

def transcribe_with_whisper(audio_path: str, model_name: str = "medium", device: str = "auto", language: str = None):
    # Ensure we pass a string path to whisper (Path objects on Windows can cause type errors)
    audio_path = str(audio_path)

    print(f"Loading Whisper model '{model_name}'...")
    model = whisper.load_model(model_name, device=device)

    print("Transcribing + translating to English...")
    result = model.transcribe(audio_path, task="translate", language=language, verbose=False)

    return result["segments"], result.get("text", "")

# Main

def main():
    parser = argparse.ArgumentParser(description="Movie → English subtitle generator (Hindi/Kannada supported)")
    parser.add_argument("--input", "-i", required=True, help="Movie input file")
    parser.add_argument("--model", "-m", default="medium", help="Whisper model: tiny, base, small, medium, large")
    parser.add_argument("--output", "-o", help="Output SRT file")
    parser.add_argument("--device", default="auto", help="Device: auto, cpu, cuda:0")
    parser.add_argument("--language", "-l", help="Source language code (e.g. 'hi', 'kn')")
    args = parser.parse_args()

    input_path = Path(args.input)
    if not input_path.exists():
        raise SystemExit("Input movie file not found.")

    output_srt = Path(args.output) if args.output else input_path.with_suffix(".eng.srt")

    with tempfile.TemporaryDirectory() as td:
        audio_wav = Path(td) / "audio.wav"

        print("Extracting audio...")
        extract_audio(input_path, audio_wav)

        duration = get_audio_duration(audio_wav)
        print(f"Audio duration: {duration:.1f}s")

        segments, _ = transcribe_with_whisper(audio_wav, model_name=args.model, device=args.device, language=args.language)

        print(f"Writing SRT → {output_srt}")
        write_srt(segments, output_srt)

        print("Done.")
        print(f"Segments: {len(segments)}")
        print(f"Output saved: {output_srt}")


if __name__ == "__main__":
    main()

