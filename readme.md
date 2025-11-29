# Movie → English Subtitle Generator

This project extracts audio from Hindi or Kannada movie files and generates English SRT subtitles using Whisper.

## Features
- Accepts any movie file format (mp4, mkv, etc.)
- Extracts audio using ffmpeg
- Automatically detects spoken language
- Transcribes + translates to English
- Produces .srt subtitle file

## Requirements
- Python 3.8+
- ffmpeg installed on system
- Dependencies listed in `requirements.txt`

## Usage
python transcribe_translate.py --input movie.mp4 --model medium --output movie_eng.srt --device cuda --language kn

## Parameters
--input   : Path of the input .mp4 file
--model   : OpenAI Translation model (small, medium, large/-v2/-v3)
--output  : Define output file name
--device  : cpu (slower processing) cuda (if compatible NVidia GPU is present)
--language: define language of mp4

## Notes
- Larger Whisper models give better accuracy
- GPU recommended for faster processing
- You may replace translation pipeline with your own MT models

