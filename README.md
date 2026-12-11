# Super8 Fixer

A local Windows application (GUI + command line) for repairing digitized **Super 8 / 8 mm / small-gauge film** on your own computer.

**What it does:**
- **Detects and repairs frame-line slips:** when film slips in the scanner gate, the dark frame line moves into the picture. Super8 Fixer finds slips, realigns frames, and reconstructs the missing strip from neighboring frames.
- **Cleans up the image:** dust/dirt removal and faded color restoration.
- **Lets you review before rendering:** run table + before/after preview, manual corrections, and side-by-side comparison clips.

**Author:** [kebabkenraali](https://github.com/kebabkenraali) (Super8 Fixer). Implementation assistance in collaboration with Claude (Anthropic AI).

**[Download Super8 Fixer for Windows](https://github.com/kebabkenraali/super8-fixer/releases/latest)** (64-bit zip, about 26 MB) · [all releases](https://github.com/kebabkenraali/super8-fixer/releases)

![Super8 Fixer workflow](assets/readme_workflow.png)

## Example: frame-line slip and repair target

![Before: frame-line slip. Reference: intact frame](assets/readme_before_after.png)

*Left: an emulated example where the frame line/seam has slipped into the picture area. Right: a reference frame (the repair target). Example generated synthetically with the training emulator.*

![Earlier before/after example](assets/before_after.png)

*Earlier before/after example (emulated slips created from Prelinger Archives source material).*

## What's new in 1.6.1

- **Splice frames are matched in brightness**: a frame replaced at a splice takes the exposure of the frame it replaces, so the replacement does not jump (measured on a test film: result luma 104.6 -> 96.8 where the original is 96.6).
- **Choose the classifier model** (`--classifier NAME`, or the *Classifier model* field in the window): a conservative model for a film transferred without slips, a sensitive one for a film with many slips.
- **The auto crop report shows its source**: how much of the cut on each side comes from leftover slips rather than the normal gate line.
- **Upscale the output** (`--scale N`, 1 to 4): the repaired picture is enlarged with lanczos (no new detail is invented) - useful for a projector or a TV.
- **Frame interpolation** (`--smooth N`, 1 to 4): writes N−1 interpolated frames between film frames using the RIFE v4.25 ONNX model, raising the output rate (e.g. 18 fps → 36/54/72 fps) for smooth playback on modern displays. The model (`models/rife_v425lite.onnx`, MIT licensed) must be present; without it `--smooth > 1` gives a clear error.

## What's new in 1.6.0

- **Works on the real film frames**: film shot at 16-24 frames per second is usually digitized into
  a 25 or 30 fps video by repeating some of the frames (18 fps film in a 25 fps video: 7 of every 25
  frames are repeats). The analysis now finds the repeats and follows their pattern through the
  whole video, also across cuts and joins. The repair, the dust removal and the stabilization are
  done once per film frame, with real film frames as neighbours, and the repeats are put back when
  the video is written. A film with repeats renders about a third faster. A video without repeats
  is processed as before. *Work on the real film frames* / `--no-cadence` turns this off.
- **The film's own frame rate**: *Write at the film's own frame rate* (`--film-rate`) leaves the
  repeats out, so the repaired video runs at for example 18 fps and every frame is a real film
  frame. The length stays exactly the same and the sound stays in step.
- **Stabilization** (on by default in the window, `--stabilize` on the command line): *Stabilize the picture* steadies gate weave,
  the film never sitting in exactly the same place twice, and camera shake; pans stay. The movement
  of the whole picture is measured between film frames by phase correlation and every frame is
  moved onto a smooth path with sub-pixel accuracy. Where the movement cannot be measured reliably
  (cuts, blur, dark or flat pictures) the frames are left exactly as they are. The picture is moved
  by at most the *Border* (1.5 % by default), which is cut from every side of the repaired video.
  The stabilization shows in the side-by-side clip, not in the Before/After pictures; the clip cuts
  the same border from both halves. Dark and flat pictures, which have too little detail for a
  reliable measurement, are left as they are, and the correction of slow camera shake approaches the
  border gradually and changes only so fast, so the picture does not slide when the camera moves
  violently.
- **Side-by-side of the whole video**: *Side-by-side length* under Output chooses how much
  **3. Side-by-side** writes: 10 seconds, 30 seconds, 1 minute, 5 minutes or the whole video. The
  whole video keeps its sound and is written as `video_compare_full.mp4` (`compare VIDEO --all` on
  the command line). It takes about as long as the repair and the file is large, about 90 MB per
  minute for a 1440 x 1080 source.
- **Fewer needless repairs near the edge**: when the frame line only drifts a few rows past the
  edge limit and the auto crop hides it anyway, the run is no longer repaired. Rolling those frames
  moved the picture by a few pixels for the length of the run and filled the edge from a neighbour,
  which could break a good picture. Real slips near the edge (the line jumps into the picture), runs
  you ticked and runs the classifier judged are repaired as before. The report marks the runs left
  to the crop; with *Auto crop* off nothing changes. In the test film 19 of 91 repaired runs (648
  frames) are now left as they are, and the crop stays the same.
- **Self-check of the repair**: before a run the classifier accepted is repaired, its frames are
  rolled as the repair would roll them and judged again. A real slip looks normal afterwards; a
  straight edge in the picture that was taken for a frame line (the top of a bus or car window, a
  shadow) leaves a new seam in the middle of the picture. When the classifier is at least as sure of
  a slip after the roll as before it, the run is not repaired (`--after-repair-p`, default 0.5; 1
  turns the check off); a clear score (0.7 or more) that drops by less than 0.25 is rejected too.
  An independent check measures the row step at the tracked line before and after the roll: when
  the seam is still there (the strongest step is at least 85 % of the line's), the run is not
  repaired even if the classifier likes the result. The report shows the value in the *after*
  column and the measured seam. In the test film this removed 2 wrong repairs and kept every real
  slip that was checked by eye.
- **Colours: Restore faded** (`--colour restore`): faded film often has a cast that changes with
  brightness, for example red shadows and green highlights, because the dye layers fade
  differently. *Natural* stretches every channel between its ends and leaves such a cast in the
  mid-tones; *Restore faded* corrects every channel with a tone curve at nine points from the
  shadows to the highlights. It moves a channel at most about 12 levels, leaves the deep shadows alone
  (blacks stay black) and is smoothed over each scene. Scenes of one strong colour can come out a
  little toned down; *Restore faded* is the default, *Natural* stays closer to the original.
- **Black side bars** (a 4:3 film in a 16:9 video) are found automatically. Only the picture
  between them is analysed and processed, so the bars no longer distort the colour restoration,
  the slip detection or the stabilization, and they are put back in the repaired video
  (`--no-side-bars` processes the whole frame).
- **Smaller auto crop**: a run the classifier rejected, is unsure of, or that the self-check found
  to be an edge in the picture no longer sets the crop for the whole film. In films transferred
  without slips the crop went from 10 % to 0–7 % of the height.
- **Repair frame-line slips** can be turned off (`--no-slips`): for a film transferred without
  slips, where every detected run is an edge in the picture, only dust, colours, stabilization and
  the other picture steps are done.
- **Repair only** (`--repair-only`) for a second pass on a video that was already processed: only
  the slip repair is done, without dust, colours, denoise, flicker, debanding, crop or
  stabilization, so nothing is applied twice.
- **Reduce grain and noise** (experimental, off by default; `--denoise`, `--denoise-strength`):
  every pixel is averaged with the same place in the neighbouring film frames where they agree,
  so moving things do not smear, and a fifth of the grain is kept so the picture still looks like
  film. On a grainy hand-held film the grain went down by about 30 % without ghosting. It costs
  about 0.1 s per film frame.
- **Even out exposure flicker** (off by default; `--deflicker`, `--deflicker-strength`): the
  median brightness of every film frame is measured, smoothed over each scene and every frame is
  moved a few grey levels toward that trend, so the frame-to-frame brightness jumps of the scan
  are removed. Slow fades and pans are kept, scenes are not mixed, and the gain is limited to
  0.75-1.33 so a single dark or bright frame cannot spoil the picture. `--deflicker-strength`
  scales the correction: 0.5 is gentle, 1.0 the default, 2.0 strong.
- **Smooth banding** (off by default; `--deband`): flat areas that end in a single-level step --
  false contours in skies, walls and skin tones -- are averaged with their 5x5 neighbourhood when
  the local grey range is at most 3 levels. Real edges and film grain stay as they are.
- The analysis cache has a new format: the first analysis of a video with 1.6.0 runs in full.

## What was new in 1.5.1

- **Preserve aspect ratio works**: in 1.5.0 the step failed and the output stayed at the cropped
  size. Now the sides are cut in the same proportion as the top and bottom and the picture is scaled
  back to the original size, in the same encoding pass as the repair (no second encode, audio
  untouched). Nothing is stretched and no black bars are added.
- **Crop limits per side**: the *Top, at most* and *Bottom, at most* sliders (0-20 % of the height,
  `--max-crop-top-share` / `--max-crop-bottom-share` on the command line) set the most the auto crop
  cuts from each side. 0 never cuts that side (1.5.0 could still cut 8 rows).
- **Side-by-side clip**: the clip is made around the frame shown in the preview again, and it is
  no longer rotated unless you tick *Rotate the side-by-side clip 90°* (`--rotate`).

## What was new in 1.5.0

- **Auto crop top and bottom**: after the repair, the output is cut at the top and the bottom so a
  frame line the repair left near the edge (a skipped run, a frame the classifier left as it is, or
  the normal frame line of the gate) stays out of the picture. At most 10 % of the height is cut
  from one side by default. A tracked edge in the picture (a horizon) does not set the cut. On by
  default; turn it off with the checkbox or `--no-crop`. The yellow lines in Before show the cut.
- **Preserve aspect ratio**: after cropping, the output is brought back to the original size and
  aspect ratio. On by default; turn it off with the checkbox or `--no-preserve-aspect-ratio`.
- **Output folder**: the repaired video, the side-by-side clips and the repair report can be written
  into a folder you choose in the settings panel. The default is the folder of the video.
- **FFmpeg check**: on the first start the program checks for ffmpeg and downloads the latest build
  from GitHub when it is missing or older. The *Check / download ffmpeg* button runs the same
  check.

## What was new in 1.3.0

- Short runs at a splice (a joint in the film, where the picture changes) are replaced with the nearest
  clean frame of the same shot, which removes the strip of the other shot at the joint.
- Single frames outside the detected runs can be shifted vertically by hand in the run editor, and the
  shifts are saved with the edits.
- The side-by-side clip (original | result, 10 s around the current frame) is in the main toolbar as
  "3. Side-by-side clip".
- Neighbouring frames up to three frames away are used for the missing part of a repair.

## What was new in 1.2.0

- The slip classifier also recognises slips close to the picture edge and slips with a thin or light
  frame line that shows only as a seam, with fewer false alarms on slip-free films.
- The classifier decides runs with the frame line at 5-95 % of the picture height (was 12-88 %).
- Stricter dust and dirt removal: no smears on moving or blurred pictures.
- In runs you tick yourself, frames the classifier sees as clearly normal are not cut.
- Since 1.1: dust and dirt removal, colour restoration, side-by-side clips; stabilization was removed.

## Features

- **Detection**: the frame line is tracked through the whole film (per-row features + Viterbi
  tracking). A small neural network (the *slip classifier*) tells real slips from straight
  horizontal edges in the picture, such as horizons, window frames and pavement edges.
- **Repair**: every slipped frame is rolled back into place. The missing strip is taken from the
  neighbouring frame (up to three frames away) that continues the picture best, aligned vertically and
  horizontally, matched in brightness and blended in. A leftover dark frame-line band is filled.
At a splice (a joint in the film) a short run is replaced with the nearest clean frame of the same shot.
- **Review before rendering**: a table of all detected runs with a before/after preview of every
  frame. Untick false alarms, tick missed slips, and correct runs by hand in the run editor:
  - click the real frame line in the *Before* picture to place the seam there,
  - move the seam of the whole run or a single frame, copy it from the previous frame,
  - choose where the missing part comes from (automatic / previous / next frame / roll only / clean neighbour frame),
  - shift a single frame up or down, for frames outside the detected runs,
  - nudge the filled part vertically and horizontally.

  Edits are saved next to the video (`VIDEO.s8edits.json`) and reapplied after a new analysis.
  Tick only runs that really are slips: repairing an intact picture cuts it in two. In a run you
  ticked although the analysis judged it not a slip, frames the classifier sees as clearly normal are
  left as they are.
- **Dust and dirt removal**: spots that are in one film frame only (dust, hairs, dirt, small
  scratches) are replaced from the aligned previous and next film frames. Only small spots are
  touched, so moving objects stay.
- **Film cadence**: the frames that only repeat the previous film frame (18 fps film in a 25 fps
  video) are found, everything is done on the real film frames, and the video is written either at
  the rate of the source, with the repeats put back, or at the film's own rate without them.
- **Stabilization** (optional): steadies gate weave and camera shake without touching pans; frames
  whose movement cannot be measured reliably are left as they are.
- **Colour restoration**: every colour channel is stretched between its darkest and brightest values,
  which removes the cast of faded film and restores contrast; the levels are smoothed over each scene so
  that the picture does not flicker. *Natural* stays close to the original, *Vivid* adds contrast and
  saturation, *Restore faded* also corrects a cast that changes with brightness (per-channel tone
  curves).
- **Flicker leveling and debanding** (optional): `--deflicker` evens out exposure flicker between
  film frames while keeping slow fades, and `--deband` smooths false contours in flat areas without
  touching grain or edges.
- **3. Side-by-side clip**: a 10-second clip with the original on the left and the result on the right,
  for checking or showing the repair.
- **Learns from your corrections** (optional): `training/finetune_from_edits.py` fine-tunes the slip
  classifier with the runs you accepted or rejected. The personal model stays on your computer.

## Download and run

Requirements: Windows 10 or 11 (64-bit). A DirectX 12 GPU speeds up the classifier but is not required.

1. Download `Super8Fixer-<version>-win64.zip` from the
   [Releases page](https://github.com/kebabkenraali/super8-fixer/releases/latest) and extract it.
2. FFmpeg: on the first start the program checks for ffmpeg and downloads the latest build from
   GitHub when it is missing or older (*Check / download ffmpeg* in the settings panel does the same).
   You can also run `get-ffmpeg.cmd`, or copy `ffmpeg.exe` and `ffprobe.exe` into `Super8Fixer\ffmpeg\bin\`
   yourself (any recent build with libx264, for example from
   <https://github.com/BtbN/FFmpeg-Builds/releases> or <https://www.gyan.dev/ffmpeg/builds/>).
   ffmpeg on the PATH works too.
3. Start `Super8Fixer.exe`, or drop a video onto it.

## Use

1. Choose a video and press **1. Analyze**. A short film takes about a minute, a 30-minute film a few
   minutes.
2. Check the run table. Selecting a run shows a frame before and after the repair; the slider and the
   arrow keys step through the frames of the run, Page Up / Page Down move between runs. The *Repair*
   tick decides whether the run is repaired. Correct runs in the run editor when needed.
3. Choose the picture settings (dust removal, colours); the preview shows their effect.
   **3. Side-by-side clip** writes a comparison around the current frame, 10 seconds long unless
   *Side-by-side length* says otherwise; *Whole video* writes the entire film side by side.
4. Press **2. Repair**. The results are written next to the video, or into the folder chosen under
   *Output folder* in the settings panel:

   | file | content |
   |---|---|
   | `video_repaired.mp4` | slips repaired, dust removed, colours restored |
   | `video_compare_MMmSSs.mp4` | side-by-side clips |
   | `video_compare_full.mp4` | the whole video side by side, with its sound |
   | `video_repair_report.txt` | runs, confidence values and actions |
   | `video.s8edits.json` | your manual edits |

   Audio is copied from the original as it is. `video.s8analysis.bin` is a cache that makes a new
   analysis of the same video fast; it can be deleted. The repaired video, the side-by-side clip and
   the report go to the chosen output folder; the edit file (`video.s8edits.json`) and the analysis
   cache stay next to the source video.

![The Super8 Fixer window](assets/screenshot.png)

*The window: the settings panel with the output folder and the ffmpeg check. The run table and the
before/after preview appear after Analyze.*

## Command line

```
Super8Fixer.exe repair VIDEO [options]       repair, remove dust, restore colours -> VIDEO_repaired.mp4
Super8Fixer.exe compare VIDEO --at 05:10     10 s side by side -> VIDEO_compare_05m10s.mp4
Super8Fixer.exe help                         all options
```

Examples:

```
Super8Fixer.exe repair film.mp4 --analyze-only
Super8Fixer.exe repair film.mp4 --skip 03:37-03:44 --force 10:56-10:58
Super8Fixer.exe repair film.mp4 --colour vivid --dust-strength 1.5
Super8Fixer.exe repair film.mp4 --output-dir D:\repaired
Super8Fixer.exe repair film.mp4 --max-crop-top-share 0 --max-crop-bottom-share 0.02
Super8Fixer.exe repair film.mp4 --stabilize --film-rate
Super8Fixer.exe repair film_repaired.mp4 --repair-only
Super8Fixer.exe compare film.mp4 --at 10:56
Super8Fixer.exe compare film.mp4 --all --stabilize
```

`--repair-only` repairs slips only, for a second pass on a video that was already processed: no
colours, stabilization, crop, dust, denoise, flicker or debanding is applied again.

`--max-crop-top-share` and `--max-crop-bottom-share` (0 to 0.2, default 0.01) limit the auto crop on
each side; `--no-crop` turns it off. `--no-preserve-aspect-ratio` keeps the cropped size instead of
restoring the original size.

`--stabilize` steadies the picture (on by default in the window); `--stabilize-smoothing` (1 to 12 film frames, default 4) sets
how slow a movement is still steadied and `--stabilize-border` (0.005 to 0.05, default 0.015) the
most the picture is moved, which is also what is cut from every side. `--film-rate` writes the
video at the film's own frame rate; `--no-cadence` processes every video frame on its own.

`--output-dir DIR` writes the repaired video, the report and the before/after image into `DIR`
(the GUI has the same setting in the settings panel). The edit file and the analysis cache always
stay next to the source video.

`--classifier NAME` chooses the slip classifier model (a file, or a name inside the `models`
folder; the window has the same field). A film transferred without slips does better with a
conservative model, a film with many slips with a sensitive one.

`--scale N` (1 to 4) enlarges the written picture by that factor after the crop (lanczos; no new
detail is invented).
`--smooth N` (1 to 4) writes N−1 interpolated frames between every two film frames (e.g. 2 inserts an
interpolated frame) using the RIFE ONNX model; when `--smooth > 1` and the model file is missing the
run stops with a clear error saying where to put it (default 1 = no interpolation). The window's
Output panel has the same two settings (**Output size**, **Frame interpolation**).

## Building from source

Requirements: Rust 1.85 or newer (edition 2024) with the MSVC toolchain.

```
cargo build --release
```

Run the unit tests with `cargo test`.

Then copy `target\release\Super8Fixer.exe` and `target\release\DirectML.dll` into a folder with
`models\slip_classifier.onnx`, or run `scripts\package.ps1`, which builds the release folder and zip.
ONNX Runtime is linked statically by the `ort` crate (its prebuilt binaries are downloaded during the
first build).

## Training the slip classifier

The shipped model was trained only on **emulated** data: slips, frame lines, film grain and scanner
traits were generated on top of public-domain and CC BY amateur films and home movies from the
Prelinger Archives
(see [MODEL_CARD.md](MODEL_CARD.md)). No private home movies were used. The tools are in
[`training/`](training/README.md):

- `emulate.py` turns film transfers without slips into test and training videos with exact ground truth,
- `train_emulated.py` trains the classifier on them, `export_onnx.py` converts it for the application,
- `finetune_from_edits.py` fine-tunes it with your own corrections.

## Privacy

Super8Fixer.exe does not connect to the network. Videos, analyses and edits stay on your computer.
On the first start, and when you press *Check / download ffmpeg*, the program compares the installed
ffmpeg build date with the latest BtbN build on GitHub and downloads it when it is missing or older.
Nothing else is downloaded.

## Author and contributors

- **kebabkenraali** — author and creator of the Super8 Fixer application and model work in this project; idea, project lead, testing on real film transfers, review of results, and release decisions.
- **Claude** (Anthropic AI) — code, slip classifier, training tools, and documentation, in collaboration with kebabkenraali.

See [AUTHORS.md](AUTHORS.md).

## License

- **Application/source code:** [MIT License](LICENSE.md) — open for use, modification, redistribution, and further development. Copyright (c) 2026 **kebabkenraali** (Super8 Fixer). The copyright/license notice must be preserved.
- **Publishable ML models / model documentation:** [CC BY 4.0](MODEL-LICENSE.md) — open for use, modification, redistribution, and further development, **with attribution to kebabkenraali**. See [MODEL_CARD.md](MODEL_CARD.md) for model details and training-data provenance. Training-data sources keep their own licenses/terms (e.g., CC BY-SA attribution/ShareAlike obligations where applicable).
- **Local personal models** (`*_personal.onnx`): not intended for distribution; keep provenance/rights constraints in mind.

Third-party components keep their own licenses: see [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
