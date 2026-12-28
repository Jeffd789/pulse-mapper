"""Map local video, motion and audio onto a projector canvas."""
import argparse
from bisect import bisect_right
import json
from pathlib import Path
import subprocess as sp
import sys

import cv2 as cv
import numpy as np

from palette import FilmColors
from wall import Wall, align, example, pattern, save_map, trace


def size_arg(value):
    w, h = map(int, value.lower().split("x"))
    if min(w, h) < 180 or max(w, h) > 8192 or w % 2 or h % 2:
        raise ValueError("Use even dimensions between 180 and 8192.")
    return w, h


def local(value):
    p = Path(value).expanduser()
    if not p.is_file():
        raise ValueError("Choose an existing local file.")
    return str(p.resolve())


def read_image(name):
    frame = cv.imread(local(name))
    if frame is None:
        raise ValueError("Could not read image.")
    return frame


def write_image(path, frame):
    if not cv.imwrite(str(path), frame):
        raise ValueError("Could not write image.")


def transcribe(source, model, output):
    from faster_whisper import WhisperModel
    if not model.is_dir():
        raise ValueError("Choose a downloaded faster-whisper model directory.")
    engine = WhisperModel(str(model.resolve()), device="cpu", compute_type="int8",
                          local_files_only=True)
    segments, _ = engine.transcribe(local(source), word_timestamps=True)
    words = [[w.start, w.end, w.word.strip()] for s in segments for w in (s.words or [])]
    output.write_text(json.dumps(words, indent=2, ensure_ascii=False), encoding="utf-8")


def levels(audio, count, fps):
    """Peak-normalized energy in twelve logarithmic bands."""
    curves = np.zeros((count, 12), np.float32)
    if not len(audio):
        return curves
    win = np.hanning(2048)
    padded = np.pad(audio, (1024, 1024))
    edges = np.round(np.geomspace(30, 7800, 13) * 2048 / 16000).astype(int)
    for i in range(count):
        start = round(i*16000/fps)
        if start >= len(audio):
            break
        power = abs(np.fft.rfft(padded[start:start+2048] * win))**2
        curves[i] = np.sqrt(np.add.reduceat(power, edges)[:-1])
    peak = np.maximum(.05, np.percentile(curves, 98, axis=0))
    return np.float32(np.minimum(1., curves/peak))


def analyze(source, fps):
    media = local(source)
    args = ["ffmpeg", "-nostdin", "-v", "error", "-protocol_whitelist", "file,pipe", "-i", media]
    raw = sp.check_output(args + ["-vf", f"fps={fps},scale=48:27", "-an",
                                  "-pix_fmt", "bgr24", "-f", "rawvideo", "-"])
    frames = np.frombuffer(raw, np.uint8).reshape(-1, 27, 48, 3)
    if not len(frames):
        raise ValueError("Video is empty.")
    film = FilmColors(np.arange(len(frames))/fps, frames)
    probe = sp.check_output(["ffprobe", "-v", "error", "-select_streams", "a:0",
                             "-protocol_whitelist", "file,pipe", "-show_entries",
                             "stream=index", "-of", "csv=p=0", media])
    audio = np.empty(0, np.float32)
    if probe.strip():
        pcm = sp.check_output(args + ["-map", "0:a:0", "-ac", "1", "-ar", "16000",
                                      "-vn", "-f", "f32le", "-"])
        audio = np.frombuffer(pcm, "<f4")
    return film, levels(audio, len(frames), fps), bool(probe.strip())


def demo(t):
    # Deliberately synthetic color swatches and a silent travelling wave.
    colors = np.float32([[214, 88, 72], [255, 209, 20], [177, 255, 80],
                         [53, 186, 255], [98, 70, 252], [228, 52, 215]]) / 255
    fields = np.array([np.roll(colors, shift, axis=0) for shift in (1, 0, -1)])
    phase = t*2*np.pi/6
    bands = .5 + .5*np.cos(phase*2 - np.arange(12)*.6)
    return fields, bands, .25 + .25*np.sin(phase*3)


def render(args, size):
    dest = args.output.resolve()
    if dest.exists():
        raise ValueError("Choose a new output filename.")
    fps = args.fps
    has_audio = False
    times, captions = [], []
    if args.command == "demo":
        regions = example(size)
        count = 6*fps
        if args.map:
            if args.map.exists():
                raise ValueError("Choose a new map filename.")
            save_map(args.map, size, regions)
    else:
        layout = json.loads(args.map.read_text(encoding="utf-8"))
        size = size_arg("x".join(map(str, layout["size"])))
        regions = layout["regions"]
        if args.words:
            captions = sorted(json.loads(args.words.read_text(encoding="utf-8")))
            times = [row[0] for row in captions]
        film, energy, has_audio = analyze(args.source, fps)
        count = len(film.frames)
        print(count, "frames,", len(film.cuts), "cuts,", len(captions), "words")
    wall = Wall(size, regions, args.mode)
    command = ["ffmpeg", "-v", "error", "-n", "-f", "rawvideo", "-pix_fmt", "bgr24",
               "-s", "%dx%d" % size, "-r", str(fps), "-i", "-"]
    if has_audio and args.audio:
        command += ["-protocol_whitelist", "file,pipe", "-i", local(args.source),
                    "-map", "0:v:0", "-map", "1:a:0", "-c:a", "aac", "-t", str(count/fps)]
    command += ["-c:v", "libx264", "-preset", "veryfast", "-crf", "17",
                "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(dest)]
    with sp.Popen(command, stdin=sp.PIPE) as encoder:
        for i in range(count):
            t = i/fps
            label = ""
            if args.command == "demo":
                swatches, bands, beat = demo(t)
            else:
                swatches, _ = film.sample(t)
                cues, motion, _ = film.meters(t)
                bands = np.maximum(energy[i], motion*.48) if has_audio else motion
                beat = max(cues[0], float(energy[i, :3].mean()))
                k = bisect_right(times, t) - 1
                if k >= 0 and t < captions[k][1]:
                    label = captions[k][2]
            frame = wall.draw(t, swatches, bands, beat, label)
            encoder.stdin.write(frame.tobytes())
    if encoder.returncode:
        raise ValueError("Encoding failed. Check FFmpeg and available disk space.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    cmds = parser.add_subparsers(dest="command", required=True)
    for name in ["pattern", "trace", "demo", "render", "words"]:
        sub = cmds.add_parser(name)
        if name in ("render", "words"):
            sub.add_argument("source", type=Path)
        if name == "trace":
            sub.add_argument("photo", help="Upright photo of the projected checkerboard")
            sub.add_argument("--clean", help="Photo with the pattern off from the exact same camera")
        if name == "words":
            sub.add_argument("--model", type=Path, required=True)
        if name in ("pattern", "trace", "demo"):
            sub.add_argument("--size", type=size_arg, default=(1280, 720))
        if name in ("demo", "render"):
            sub.add_argument("--map", type=Path, required=name == "render")
            sub.add_argument("--fps", type=int, choices=[24, 25, 30, 60], default=30)
            sub.add_argument("--mode", choices=["fill", "edges", "glow"], default="glow")
        if name == "render":
            sub.add_argument("--audio", action="store_true", help="Include the source audio")
            sub.add_argument("--words", type=Path, help="Timed text JSON")
        sub.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.parent.mkdir(exist_ok=True, parents=True)
    if args.command == "pattern":
        write_image(args.output, pattern(args.size)[0])
    elif args.command == "trace":
        photo = read_image(args.photo)
        matrix = align(photo, args.size)
        clean = read_image(args.clean) if args.clean else photo
        if clean.shape != photo.shape:
            raise ValueError("Photos must have the same size and framing.")
        trace(args.output, cv.warpPerspective(clean, matrix, args.size), args.size)
    elif args.command == "words":
        transcribe(args.source, args.model, args.output)
    else:
        render(args, getattr(args, "size", None))


if __name__ == "__main__":
    try:
        main()
    except (ValueError, OSError, KeyError, ImportError, sp.CalledProcessError) as error:
        sys.exit(str(error))
