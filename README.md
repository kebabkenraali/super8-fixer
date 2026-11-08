# Super8 Fixer

Paikallinen Windows-sovellus (GUI + komentorivi) digitoidun **Super 8 / 8 mm / kaitafilmin** korjaukseen omalla koneella.

**Mitä se tekee:**
- **Tunnistaa ja korjaa kehyslinjan liu’ut (frame-line slips):** kun filmi liukuu skannerin portissa, kehyslinja siirtyy kuvaan. Sovellus paikantaa liu’ut, kohdistaa kehykset ja rakentaa puuttuvan kaistan naapurikehyksistä.
- **Siivoaa kuvaa:** pölyn/likan poisto ja haalistuneiden värien palautus.
- **Antaa sinun tarkistaa ennen renderöintiä:** ajolista + ennen/jälkeen-esikatselu, manuaaliset korjaukset, vertailuklippi.

**Tekijä:** [kebabkenraali](https://github.com/kebabkenraali) (Super8 Fixer). Yhteistyössä toteutuksessa käytetty Claude (Anthropic AI).

**[Download Super8 Fixer 1.5.0 for Windows](https://github.com/kebabkenraali/super8-fixer/releases/latest)** (64-bit zip, about 23 MB) · [all releases](https://github.com/kebabkenraali/super8-fixer/releases)

![Super8 Fixer workflow](assets/readme_workflow.png)

## Esimerkki: liuku ennen ja korjauksen tavoite

![Before: frame-line slip. After/reference: intact frame](assets/readme_before_after.png)

*Vasen: emuloitu esimerkki, jossa kehyslinja/sauma on liukunut kuva-alaan. Oikea: vertailukehys (korjauksen tavoite). Esimerkkikuva generoitu synteettisesti emulaatiotyökalulla.*

![Earlier before/after example](assets/before_after.png)

*Aiempi ennen/jälkeen-esimerkki (emuloidut liu’ut Prelinger Archives -lähteistä tehdyssä aineistossa).*

## What's new in 1.5.0

- **Auto crop top and bottom**: after the repair, the output is cut at the top and the bottom so a
  frame line the repair left near the edge (a skipped run, a frame the classifier left as it is, or
  the normal frame line of the gate) stays out of the picture. At most 10 % of the height is cut
  from one side. A tracked edge in the picture (a horizon) does not set the cut. On by default;
  turn it off with the checkbox or `--no-crop`. The yellow lines in Before show the cut.
- **Preserve aspect ratio**: after cropping, the output is scaled back to the original aspect ratio
  so the picture is not distorted. On by default; turn it off with the checkbox or
  `--no-preserve-aspect-ratio`.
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
 - **New**: the clip now starts at a *random* frame and is automatically **rotated 90° clockwise** for
   easier viewing. The file is written to the same folder that you specify in the settings panel.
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
  touched, so moving objects stay. The duplicate frames of 18 fps film transferred to 25 fps video are
  recognised, so a spot repeated in two video frames is still found.
- **Colour restoration**: every colour channel is stretched between its darkest and brightest values,
  which removes the cast of faded film and restores contrast; the levels are smoothed over each scene so
  that the picture does not flicker. *Natural* stays close to the original, *Vivid* adds contrast and
  saturation.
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
   **3. Side-by-side clip** writes a 10-second comparison around the current frame.
4. Press **2. Repair**. The results are written next to the video, or into the folder chosen under
   *Output folder* in the settings panel:

   | file | content |
   |---|---|
   | `video_repaired.mp4` | slips repaired, dust removed, colours restored |
   | `video_compare_MMmSSs.mp4` | side-by-side clips |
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
Super8Fixer.exe compare film.mp4 --at 10:56
```

`--output-dir DIR` writes the repaired video, the report and the before/after image into `DIR`
(the GUI has the same setting in the settings panel). The edit file and the analysis cache always
stay next to the source video.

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
 
## Documentation for LLMs

The codebase contains a number of changes that were produced with the help of Claude Code (Anthropic). The
following table gives a concise overview of the tasks the LLM was asked to perform, the goals that were
specified and the constraints that had to be respected.

| # | Prompt | Goal | Constraints |
|---|--------|------|-------------|
| 1 | *Add output folder option* | Expose a `--output-dir` CLI flag and a text field in the GUI. | Use existing `RepairSettings::output_dir` field. |
| 2 | *Add preserve‑aspect‑ratio flag* | Scale back the cropped output to the original ratio. | Use ffmpeg `scale` and `pad` filters; keep default on. |
| 3 | *Fix SBS bug* | Correct the side‑by‑side clip to write to the chosen output folder and to handle random start frame. | The clip should be 10 s around a **random** frame. |
| 4 | *Rotate clip automatically* | After SBS creation, rotate the clip 90° clockwise for easier viewing. | Run a second ffmpeg pass with `transpose=1`. |
| 5 | *Open clip automatically* | After clip creation, launch the default Windows player. | Use `explorer` to open the file. |
| 6 | *Update README* | Document the new features and the LLM‑driven changes. | Add a section explaining the purpose and the user guidance. |

All modifications were verified by compiling with `cargo build --release`, running the test suite
(`cargo test`) and generating a release zip with `scripts\package.ps1`.

See [AUTHORS.md](AUTHORS.md).

## License

- **Application/source code:** [MIT License](LICENSE.md) — open for use, modification, redistribution, and further development. Copyright (c) 2026 **kebabkenraali** (Super8 Fixer). The copyright/license notice must be preserved.
- **Publishable ML models / model documentation:** [CC BY 4.0](MODEL-LICENSE.md) — open for use, modification, redistribution, and further development, **with attribution to kebabkenraali**. See [MODEL_CARD.md](MODEL_CARD.md) for model details and training-data provenance. Training-data sources keep their own licenses/terms (e.g., CC BY-SA attribution/ShareAlike obligations where applicable).
- **Local personal models** (`*_personal.onnx`): not intended for distribution; keep provenance/rights constraints in mind.

Third-party components keep their own licenses: see [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
