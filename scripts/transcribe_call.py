#!/usr/bin/env python3
"""Extract speech from a call recording and write a timestamped transcript.

Prints the transcript path on the last line.
"""

from __future__ import annotations

import argparse
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

MODEL_URL = (
    "https://huggingface.co/ggerganov/whisper.cpp/resolve/main/"
    "ggml-large-v3-turbo.bin"
)
MODEL_NAME = "ggml-large-v3-turbo.bin"


def die(message: str) -> None:
    print(message, file=sys.stderr)
    raise SystemExit(1)


def run(cmd: list[str]) -> None:
    result = subprocess.run(cmd)
    if result.returncode != 0:
        die(f"Команда завершилась с кодом {result.returncode}: {' '.join(cmd)}")


def duration_seconds(media: Path) -> float:
    probe = shutil.which("ffprobe")
    if not probe:
        return 0
    result = subprocess.run(
        [
            probe,
            "-v",
            "error",
            "-show_entries",
            "format=duration",
            "-of",
            "default=noprint_wrappers=1:nokey=1",
            str(media),
        ],
        capture_output=True,
        text=True,
    )
    try:
        return float(result.stdout.strip())
    except ValueError:
        return 0


def format_duration(seconds: float) -> str:
    total = int(round(seconds))
    hours, rest = divmod(total, 3600)
    minutes, _ = divmod(rest, 60)
    if hours:
        return f"~{hours} ч {minutes} мин"
    return f"~{minutes} мин"


def skill_model_path() -> Path:
    return Path(__file__).resolve().parent.parent / "models" / MODEL_NAME


def cache_model_path() -> Path:
    return Path.home() / ".cache" / "whisper.cpp" / MODEL_NAME


def model_ready(path: Path) -> bool:
    return path.is_file() and path.stat().st_size > 100_000_000


def place_in_skill(source: Path) -> Path:
    destination = skill_model_path()
    if model_ready(destination):
        return destination
    destination.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.link(source, destination)
    except OSError:
        shutil.copy2(source, destination)
    if not model_ready(destination):
        die(f"Модель не сохранилась в навык: {destination}")
    return destination


def model_path() -> Path:
    local = skill_model_path()
    if model_ready(local):
        return local
    cache = cache_model_path()
    if model_ready(cache):
        return place_in_skill(cache)
    cache.parent.mkdir(parents=True, exist_ok=True)
    curl = shutil.which("curl")
    if not curl:
        die("Нет curl, модель whisper скачать нечем.")
    print(f"Скачиваю модель в {cache}", file=sys.stderr)
    run(["curl", "-L", "--fail", "-o", str(cache), MODEL_URL])
    if not model_ready(cache):
        die(f"Модель не скачалась: {cache}")
    return place_in_skill(cache)


def parse_srt(text: str) -> list[tuple[float, str]]:
    cues: list[tuple[float, str]] = []
    for block in re.split(r"\n\s*\n", text.strip()):
        lines = [line.strip() for line in block.splitlines() if line.strip()]
        if len(lines) < 2:
            continue
        match = re.match(r"(\d+):(\d+):(\d+),(\d+)", lines[1])
        if not match:
            continue
        hours, minutes, seconds, millis = (int(part) for part in match.groups())
        start = hours * 3600 + minutes * 60 + seconds + millis / 1000
        phrase = " ".join(lines[2:]).strip()
        if phrase:
            cues.append((start, phrase))
    return cues


def stamp(seconds: float) -> str:
    total = int(seconds)
    return f"{total // 3600:02d}:{(total % 3600) // 60:02d}:{total % 60:02d}"


def paragraphs(cues: list[tuple[float, str]]) -> list[tuple[float, str]]:
    paras: list[tuple[float, str]] = []
    buf: list[str] = []
    buf_start = 0.0
    for index, (start, text) in enumerate(cues):
        gap = start - cues[index - 1][0] if index else 0
        long_enough = sum(len(part) for part in buf) > 500
        new_sentence = bool(text) and text[0].isupper() and gap > 0.8
        if buf and (gap > 2.2 or (long_enough and new_sentence)):
            paras.append((buf_start, re.sub(r"\s+", " ", " ".join(buf)).strip()))
            buf = [text]
            buf_start = start
        else:
            if not buf:
                buf_start = start
            buf.append(text)
    if buf:
        paras.append((buf_start, re.sub(r"\s+", " ", " ".join(buf)).strip()))
    return paras


def write_transcript(
    destination: Path,
    cues: list[tuple[float, str]],
    seconds: float,
    source_name: str,
) -> None:
    lines = [
        f"Расшифровка созвона «{source_name}», {format_duration(seconds)}.",
        "Автоматическое распознавание речи (whisper large-v3-turbo). "
        "Спикеры не разделены: в записи один смешанный звуковой канал.",
        "",
    ]
    for start, text in paragraphs(cues):
        lines.append(f"[{stamp(start)}] {text}")
        lines.append("")
    destination.write_text("\n".join(lines).rstrip() + "\n", encoding="utf-8")


def transcribe(wav: Path, srt: Path, language: str, prompt: str) -> None:
    whisper = shutil.which("whisper-cli")
    if not whisper:
        die("Не найден whisper-cli. Нужен whisper.cpp из Homebrew.")
    threads = min(8, max(1, (os_cpu())))
    cmd = [
        whisper,
        "-m",
        str(model_path()),
        "-f",
        str(wav),
        "-l",
        language,
        "-t",
        str(threads),
        "-bs",
        "1",
        "-bo",
        "1",
        "--output-srt",
        "-of",
        str(srt.with_suffix("")),
        "-pp",
        "-np",
    ]
    if prompt:
        cmd.extend(["--prompt", prompt])
    run(cmd)
    if not srt.is_file():
        die(f"whisper-cli не записал субтитры: {srt}")


def os_cpu() -> int:
    return os.cpu_count() or 4


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("media", type=Path)
    parser.add_argument("--language", default="ru")
    parser.add_argument("--prompt", default="")
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()

    media = args.media.expanduser().resolve()
    if not media.is_file():
        die(f"Файл не найден: {media}")
    if not shutil.which("ffmpeg"):
        die("Не найден ffmpeg.")

    seconds = duration_seconds(media)
    out = args.out or media.with_name(f"{media.stem} — расшифровка.txt")

    with tempfile.TemporaryDirectory(prefix="call-transcript-") as tmp:
        tmp_path = Path(tmp)
        wav = tmp_path / "audio.wav"
        srt = tmp_path / "transcript.srt"
        run(
            [
                "ffmpeg",
                "-y",
                "-i",
                str(media),
                "-vn",
                "-ac",
                "1",
                "-ar",
                "16000",
                "-c:a",
                "pcm_s16le",
                str(wav),
            ]
        )
        transcribe(wav, srt, args.language, args.prompt)
        cues = parse_srt(srt.read_text(encoding="utf-8"))

    if not cues:
        die("В записи не распознано ни одной реплики.")
    write_transcript(out, cues, seconds, media.stem)
    print(out)


if __name__ == "__main__":
    main()
