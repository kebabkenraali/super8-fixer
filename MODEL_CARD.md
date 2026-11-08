# Model card: slip classifier

**Author:** kebabkenraali (Super8 Fixer).  
**Project license (application code):** MIT ([LICENSE.md](LICENSE.md)).  
**Model license (publishable project models):** CC BY 4.0 with attribution required ([MODEL-LICENSE.md](MODEL-LICENSE.md)).  
**Note:** Training-data sources keep their own licenses/attribution/ShareAlike terms; see provenance below. Do not distribute `*_personal.onnx` local models.

## What it does

Given a downscaled video frame (144 x 96 RGB), the model outputs the probability that a film frame
line is visible inside the picture (a frame-line slip) rather than a straight horizontal edge that
belongs to the picture (a horizon, a window frame, the edge of a table or pavement). Super8 Fixer
uses it to decide runs whose frame line is between 5 % and 95 % of the picture height; runs nearer the
edges are decided by the tracker's confidence value.

Architecture: five 3x3 convolution layers (32-128 channels) with batch normalization and max
pooling, global max pooling, one linear output. The input is augmented with a vertical difference
image that emphasizes horizontal seams. Input `images`: B x 144 x 96 x 3 float 0..255 RGB;
output `p`: B probabilities.

## Training data

Only emulated data generated with `training/emulate.py` from these amateur films and home movies of
the Prelinger Archives (Rick Prelinger) at the Internet Archive. The films themselves are not
distributed; the model contains no images.

Public domain (Creative Commons Public Domain Dedication):

| identifier | title |
|---|---|
| Medicusc1939_4 | Amateur film: Medicus collection: New York World's Fair, 1939-40 (Reel 4, Part I) |
| Summersc1941 | Amateur film: Summers collection: San Francisco, California, 1941 (Part I) |
| TexasFar1952 | Amateur film: Texas Farm Family |
| GoldenGa1939 | Amateur film: Golden Gate Bridge |
| Paradeof1941 | Amateur film: Parade of Krewe of Rex, New Orleans, February 25, 1941 |
| Wathenco1939 | Amateur film: Wathen collection: New York World's Fair, 1939-40 (Part I) |
| Sagaofth1957 | Amateur film: "Saga of the Happy Wanderers" |
| amateur_northwest | Amateur Film: Northwest |

Creative Commons Attribution 3.0 (<https://creativecommons.org/licenses/by/3.0/>), by Prelinger
Archives, from <https://archive.org/details/prelingerhomemovies>; used unchanged as source material
for the emulated training videos:

| identifier | title |
|---|---|
| HomeMoviesCan11261DetroitFamilyEarly1960s | Home Movies: Can 11261: Detroit Family, Early 1960s |
| HomeMoviesCan11268DetroitMichiganFamilyPostalWorkersCa.1955 | Home Movies: Can 11268: Detroit, Michigan Family, Postal Workers, ca. 1955 |
| HomeMoviesCan11269DetroitFamilyScenesAndVacation | Home Movies: Can 11269: Detroit Family Scenes and Vacation |
| HomeMoviesCan11283NiagaraFallsHomeScenesBirthdayParty | Home Movies: Can 11283: Niagara Falls, Home Scenes, Birthday Party |
| HomeMoviesCan11302DetroitMichiganFamily | Home Movies: Can 11302: Detroit, Michigan Family |
| HomeMoviesCan11339ALittlePicnic | Home Movies: Can 11339: A Little Picnic |
| HomeMoviesCan11243DetroitMichiganFamilyAndTravelFilm | Home Movies: Can 11243: Detroit, Michigan Family and Travel Film |
| HomeMoviesCan11309VisitToDetroitMichiganAndMilwaukeeWisconsin | Home Movies: Can 11309: Visit to Detroit, Michigan and Milwaukee, Wisconsin, 1951 |

The emulator draws for every training video its own film and scanner: frame-line thickness, tone
and softness, perforation hole, scan window over-height (frame line visible or cropped), exposure,
grain, vignette, sharpness and compression, and inserts slips of three kinds (slides, rolls, small
constant offsets, also close to the picture edge) and gate weave. Some films get a thin (3-10 px) or a
light frame line, which shows only as a seam when the film slips. 48 videos of 90 s each were used:
seeds 1-12 and 25-36 from the public-domain films, seeds 13-24 and 37-48 from the CC BY home movies. Places where the
tracker alone raised false alarms in the source films (horizons, sign edges) were sampled more often
as hard negative examples, and artificial brightness steps without a frame line were added as
negatives. Original, unprocessed frames of 14 of the 16 source films (400 per film) were used as
negatives too, so that the model does not learn the look of the emulator; Paradeof1941 and
HomeMoviesCan11283 were held out for evaluation. 5000 training steps of 128 examples.

`models/slip_classifier.json` sets the operating point 0.3: Super8Fixer.exe calibrates the mean
probability of a run so that 0.3 becomes 0.5, the default classifier threshold.

## Evaluation

On the two held-out films, which have no slips (every repaired run is a false alarm), with the
default settings:

| film | length | runs repaired | frames repaired |
|---|---|---|---|
| Paradeof1941 | 9.5 min | 4 | 70 |
| HomeMoviesCan11283 | 12.7 min | 5 | 395 |

In a private home-movie transfer with known real slips (not used for training) all 10 known slip
runs were detected and 7 of 10 known false-alarm runs rejected; a slip with the frame line at 6 % of
the height, which the previous model missed, is now detected.

No private home movies were used for training, and the model contains no images.

## Limitations

- Trained on emulation. Real scanners and films differ; review the run table before rendering.
- A frame line hidden by the scanner crop and a picture edge that happens to line up with it can
  still be confused. Use the run editor, or fine-tune a personal model with
  `training/finetune_from_edits.py`.

## Personal local model (not for distribution)

After you review a film you can teach the application your corrections with
`training/finetune_from_edits.py` (uses private frames — keep local) or use
`training/teach_privacy_safe.py` (uses only report/edits metadata + public sources). Keep the
resulting `*_personal.onnx` model for yourself; `scripts/package.ps1` excludes it from distribution.

## Public verified-source model (`slip_classifier_public.onnx`)

`models/slip_classifier_public.onnx` (same architecture as the shipped classifier) is a model
fine-tuned from the shipped `slip_classifier.pt` using **only synthetic/emulated training data**
generated from the verified public Internet Archive sources listed below. It used **no private video
frames** and **no private repair-report timing/profile metadata**. This is separate from
`slip_classifier_personal.onnx` (private/local, report-derived workflow; not for distribution).

Training (local run, 2026-11-07/08): 3×60 s emulated variants (`emulate.py --no-reference`, seeds 1–3,
`training/emu/public_verified/e1-e3`, generated from verified public sources) + original frames from
the **open-license verified** sources below as negatives (`--negatives-per-video 300`),
`train_emulated.py --start-from ../models/slip_classifier.pt --steps 2000 --lr 3e-4`, exported via
`export_onnx.py --name slip_classifier_public.onnx`. Operating-point metadata copied from the shipped
`slip_classifier.json`.

### Open-license verified sources used for publishable/public model (Internet Archive)

| identifier | URL | license (from IA metadata URL) | notes |
|---|---|---|---|
| `KodakCompilation` | https://archive.org/details/KodakCompilation | CC0 1.0 (`publicdomain/zero/1.0`) | Metadata shows CC0 dedication. Verify on Archive.org; compilations may include third-party elements. |
| `MickeyMouse-RunawayTrain` | https://archive.org/details/MickeyMouse-RunawayTrain | CC0 1.0 (`publicdomain/zero/1.0`) | Metadata shows CC0. Verify license/content on Archive.org. |
| `Wildwood60s` | https://archive.org/details/Wildwood60s | CC BY-SA 3.0 | **Attribution required.** ShareAlike may apply to redistribution/adaptation of the source material; if you distribute a model/dataset derived from it, document sources and seek legal/licensing review as appropriate. Verify exact terms/attribution on Archive.org. |

### Excluded from open-license publishable training

| identifier | URL | reason |
|---|---|---|
| `cscrm_00008` | https://archive.org/details/cscrm_00008 | IA `rights` metadata states **copyright status unknown** and may be protected/restricted (see `public_8mm_sources/cscrm_00008/ia_metadata.json`). The user indicated local use was OK (2026-11-08), but **this does not constitute a verified open license**; excluded from the open-license publishable/public model build. |

Source selection/filtering was done by `training/fetch_ia_public.py` +
`public_8mm_sources/metadata.jsonl`, `ia_metadata.json`, and `public_8mm_sources/README.md`. The
fetch script is a metadata filter, **not a legal guarantee** — verify every source on Archive.org and
retain provenance metadata if publishing.
