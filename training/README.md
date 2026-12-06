# Training tools

Python tools for making test videos with ground truth and for training the slip classifier.
The application itself does not need Python.

Requirements: Python 3.10+, `pip install numpy pillow torch onnx` (a CUDA build of PyTorch makes
training much faster), and ffmpeg (on the PATH, or in `..\Super8Fixer\ffmpeg\bin\`).

## Emulated test and training videos

`emulate.py` turns film transfers *without* slips into "badly scanned film" with exact ground truth:

```
python emulate.py --videos sources -o test1 --duration 60 --seed 31
```

writes `test1.mp4` (with slips, weave, duplicate frames and a film look), `test1_reference.mp4` (the
same without slips: the ideal repair result) and `test1_truth.npz` (frame-line row, slip, weave,
duplicate and scene of every frame). `--images FOLDER` makes camera moves over still pictures instead.

When a source video has a repair report next to it, its false alarms are used more often, which
gives hard negative examples:

```
Super8Fixer.exe repair sources\film.mp4 --analyze-only --no-model
```

## Training the shareable model

```
for /L %s in (1,1,12) do python emulate.py --videos sources -o emu\e%s --duration 90 --seed %s --no-reference
python train_emulated.py emu\e1 emu\e2 ... emu\e12 --negatives sources -o slip_classifier.pt --steps 5000
python export_onnx.py slip_classifier.pt ..\Super8Fixer\models
```

`--negatives` adds original frames of slip-free transfers as negatives as they are; without them the
model tends to learn the look of the emulator and raises false alarms in busy scenes. Keep one or two
sources out of training to measure the false alarms on them.

The model outputs a per-frame probability; the application averages it over up to 12 frames of a
run. `slip_classifier.json` next to the model (`{"operating_point": 0.3}`) tells the application
which mean probability counts as 0.5; `export_onnx.py` copies it next to the ONNX file.

Use only sources that you may use (for example public-domain films); the model learns from them.
The shipped model and its sources are described in [../MODEL_CARD.md](../MODEL_CARD.md).

## Learning from your own corrections (local, private frames)

After you have reviewed a film in Super8Fixer.exe (unticked false alarms, ticked missed slips):

```
python finetune_from_edits.py D:\films\film1.mp4 D:\films\film2.mp4 --app ..\Super8Fixer
```

This reads frames from those videos and writes `Super8Fixer\models\slip_classifier_personal.onnx`,
which the application uses instead of the shipped model. **Keep this personal model for yourself.**
Delete the file to return to the shipped model.

## Finding public 8mm/Super 8 sources (license-filtered)

`fetch_ia_public.py` lists and optionally downloads Internet Archive videos, filtering to allowed
licenses (default: PDM, CC0, CC BY, CC BY-SA) and saving `metadata.jsonl`, `metadata.csv`, and
per-item `ia_metadata.json`.

```
python fetch_ia_public.py --query "8mm home movie mediatype:movies" --require-gauge --csv --list-only --rows 60 --max-items 25 --out D:\PUBLIC_8MM
python fetch_ia_public.py --query "identifier:(Wildwood60s OR KodakCompilation)" --download --csv --max-mb 300 --out D:\PUBLIC_8MM
```

**Always verify each item's license on its Archive.org page and keep license metadata with any
published model/dataset.** The script is a metadata filter, not a legal guarantee.

## Privacy-safe alternative: emulate the same problem on public sources

If you do **not** want private video frames in training data (and do not want to publish a model
trained on your own video), use `emulate_from_report.py` or the all-in-one
`teach_privacy_safe.py`. They read **only** the text repair report (and optionally
`.s8edits.json`) — timestamps, actions, confidences, frame-line positions — and render slips with a
similar pattern onto **public / slip-free** source footage that you provide. No pixels are read from
your private film.

```
python emulate_from_report.py ^
  --report "D:\films\myfilm_repair_report.txt" ^
  --edits  "D:\films\myfilm.s8edits.json" ^
  --videos D:\public-slipfree-sources ^
  --out emu\myfilm_like --seed 1 --no-reference

python train_emulated.py emu\myfilm_like [emu\other ...] ^
  --negatives D:\public-slipfree-sources -o slip_classifier_ft.pt --steps 3000

python export_onnx.py slip_classifier_ft.pt ..\Super8Fixer\models --name slip_classifier.onnx
```

Notes:
- `--videos`/`--images` must point to **non-private, licensed/public** material (never your own film).
- The report is metadata; keep the report private if you consider timing/content sensitive.
- Training on synthetic/public data avoids embedding your private frames into the training set. A
  classifier's weights can still carry statistical influence, but this is far safer than
  fine-tuning on extracted private frames; do not publish `slip_classifier_personal.onnx` produced
  by `finetune_from_edits.py`.
- For best results, combine: public-domain emulated data (general) + a few `myfilm_like` emulated
  runs (problem-specific) + public slip-free negatives.

## Evaluating and comparing models

`evaluate_models.py` judges classifiers on held-out emulated videos and writes TP/FP/FN, precision,
recall and F1 per video and model to JSON:

```
python evaluate_models.py out.json ..\models\slip_classifier.pt slip_classifier_ft.pt
```

`valitse_malli.py out.json MODEL...` prints the model with the best mean F1. `regression_check.py`
runs the app's analyze-only with the old and a candidate model on a public video (the candidate is
installed temporarily and everything is restored):

```
python regression_check.py regression.json ..\models\candidate.onnx
```

## The automatic 10-hour run

`koulutus_10h.ps1` chains emulation, two fine-tunes, evaluation, model selection, ONNX export, the
Rust tests, regression and the final report, skipping finished steps on a restart. It is
privacy-safe: it reads only the text repair report of a film (never its frames) and draws the slips
onto public footage:

```
powershell -ExecutionPolicy Bypass -File koulutus_10h.ps1 -Report D:\films\myfilm_repair_report.txt
```

`kirjoita_raportti.py` composes the final report from the phase outputs.
