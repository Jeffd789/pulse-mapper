# Pulse Mapper

Turn a local video into a light show that fits your wall. Trace the shapes you want to light up, then let the video's colors, cuts and bass drive them.

![A synthetic grid of stone outlines lit by the demo](preview.png)

## Try it without a projector

Use Python 3.11 or 3.12 with a virtual environment. Install FFmpeg with libx264 and make sure both `ffmpeg` and `ffprobe` are on your PATH. Run these commands from the repository folder.

```sh
python -m pip install -r requirements.txt
python mapper.py demo work/demo.mp4 --map work/demo.json
python -m unittest -v
```

Play `work/demo.mp4` to see a silent six-second animation on an invented wall. You can use `work/demo.json` with your own media to test the renderer before calibrating. Choose fresh video filenames when rerunning.

## Map your own room

1. Connect the projector as an extended display. Set its native resolution and turn off cropping or overscan. Replace `1920x1080` below with your actual resolution.
2. Generate a checkerboard and display the PNG full screen on the projector. Keep the entire pattern visible.
3. Take an upright, landscape photo showing all four corners with a camera or webcam. Keep the camera fixed. Turn the pattern off and take another photo with the wall evenly lit. Save both locally.
4. Run the tracing tool. It aligns the second photo to projector pixels using the corners of the first.

```sh
python mapper.py pattern work/board.png --size 1920x1080
python mapper.py trace work/pattern-photo.jpg work/wall.json --clean work/plain-photo.jpg --size 1920x1080
```

**Click** around a shape and press **Enter** to close it. Start with three or four stones. Press **Z** to undo, **S** to save closed outlines, or **Esc** to cancel. Rerun the command to edit a saved map. Recalibrate after moving the projector.

This edition models one mostly flat surface. Deep relief and corners can cause drift. Try a straighter camera angle, a flatter section of wall or smaller polygons. The demo layout is separate from your calibration.

## Make a show

Use a short local video you have permission to use. The renderer samples 18 color regions per frame, detects changes between shots and measures 12 audio bands. It switches to motion cues for a silent source. Analysis runs in memory, so start with a short clip.

```sh
python mapper.py render work/input.mp4 work/show.mp4 --map work/wall.json --mode edges --audio
```

Play the resulting MP4 full screen on the projector at the same resolution as the pattern. Use `edges` for narrow outlines, `fill` for solid faces, or `glow` for light that spills across the seams. Omit `--audio` for a silent export. The analysis still uses the source audio.

## Optional words

Install `faster-whisper` separately and supply a local CTranslate2 Whisper model directory containing the tokenizer. Review the word timings by ear before using them. Singing can confuse speech recognition.

```sh
python -m pip install faster-whisper
python mapper.py words work/input.mp4 work/timing.json --model work/model
python mapper.py render work/input.mp4 work/captioned.mp4 --map work/wall.json --words work/timing.json --audio
```

You can also supply your own JSON such as `[[0.2, 0.8, "Hello"], [0.9, 1.5, "world"]]`. Times are in seconds. The basic subtitle layer uses ASCII text across the center of the canvas, including outside the polygons.

## What you configure

Each map contains a `size` pair in pixels and a `regions` list. Each region is an ordered polygon of `[x, y]` points with its origin at the upper left. Keep your photos, profiles, media and models in the ignored `work/` folder.

This is the standalone calibration and offline rendering edition. It runs without Home Assistant, TV pairing, device discovery or any account. If you use home automation, your own player can start a finished MP4. Live casting, automatic room scanning and hardware controls are outside this release.

## Change the look

- `palette.py` samples color and motion while preserving sharp cuts.
- `wall.py` handles camera alignment, tracing, masking and drawing.
- `mapper.py` handles analysis, optional word timing and video export.

The code is available under the [MIT license](LICENSE). No recordings, room profiles, models or music are bundled.
