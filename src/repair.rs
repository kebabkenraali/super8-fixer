//! Repair pipeline: analysis -> classifier -> decisions -> seam refinement -> user edits -> report
//! -> rendering.

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::path::{Path, PathBuf};

use anyhow::Result;
use serde::{Deserialize, Serialize};

use crate::analysis::{self, AH, Run};
use crate::assemble::{self, Fill, FrameJob, NEIGHBOURS, Size};
use crate::cadence::{Cadence, Film};
use crate::enhance::{self, Colour, EnhanceSettings, Enhancer, Levels};
use crate::model::{self, Classifier};
use crate::stabilize::{StabilizeSettings, Stabilizer};
use crate::video::{Reader, VideoInfo, Writer, parse_range, seek_time};

#[derive(Clone, Debug)]
pub struct RepairSettings {
    /// confidence needed to repair a run (when the classifier does not decide)
    pub threshold: f32,
    pub use_model: bool,
    pub model_threshold: f32,
    /// time ranges "03:37-03:44": never repair / always repair
    pub skip: Vec<String>,
    pub force: Vec<String>,
    /// rebuild the frame from neighbours (otherwise only roll)
    pub assemble: bool,
    /// automatic seam refinement against neighbouring frames
    pub refine: bool,
    /// dust removal and colour restoration
    pub enhance: EnhanceSettings,
    /// cut a border from the top and bottom of the output (hides what the repair left behind)
    pub auto_crop: bool,
    /// output folder for the report, the before/after image and the repaired video (None = next to the video)
    pub output_dir: Option<String>,
    /// largest share of the frame height the auto crop may cut from the top (0 = never cut the top)
    pub max_crop_top_share: f64,
    /// largest share of the frame height the auto crop may cut from the bottom (0 = never cut the bottom)
    pub max_crop_bottom_share: f64,
    /// after cropping, cut the sides in proportion and scale the output back to the original size
    pub preserve_aspect_ratio: bool,
    /// turn the side-by-side clip 90 degrees clockwise
    pub rotate_compare: bool,
    /// work on the real film frames: frames that only repeat the previous one are not processed
    /// on their own but get the result of the film frame they repeat
    pub cadence: bool,
    /// write the video at the film's own rate, without the repeated frames (same length, the sound
    /// stays in step); otherwise at the rate of the source video
    pub film_rate: bool,
    /// steady the picture: gate weave and camera shake
    pub stabilize: StabilizeSettings,
    /// find black bars on the sides and process only the picture between them
    pub side_bars: bool,
    /// repair frame-line slips; off for a film transferred without them (only the other steps run)
    pub repair_slips: bool,
    pub crf: u32,
    pub preset: String,
    pub gpu: bool,
    /// whether the seam information should be shown in the preview panel (GUI-only)
    #[allow(dead_code)]
    pub show_seam: bool,
    /// a frame is left as it is when its calibrated classifier probability is below this
    pub frame_normal_p: f32,
    /// demote an auto run when this share of judged frames are clearly normal
    pub demote_normal_share: f32,
    /// minimum number of judged frames before demotion is considered
    pub demote_min_judged: usize,
    /// do not demote a run whose mean classifier probability is at or above this
    pub demote_max_p: f32,
    /// reject a splice repair when the classifier is at or below this and confidence is low
    pub splice_reject_p: f32,
    /// minimum confidence that keeps a splice repair despite a very low classifier score
    pub splice_min_confidence: f32,
    /// minimum heuristic confidence required even when the classifier accepts (sanity check)
    pub model_min_confidence: f32,
    /// confidence required for runs the classifier did not judge (e.g. near the edge)
    pub edge_confidence: f32,
    /// a run is not repaired when its frames, rolled as the repair would roll them, still look
    /// like a slip to the classifier at least this much
    pub after_repair_p: f32,
    /// which classifier model to use (a path, or a name inside the models folder); None = the
    /// personal model if present, else the shipped one
    pub classifier: Option<String>,
    /// the output is scaled up by this factor after the crop (1 = the original size)
    pub scale: usize,
    /// frames written for every film frame (2 = one interpolated frame in between, 1 = off)
    pub smooth: usize,
}

impl Default for RepairSettings {
    fn default() -> Self {
        RepairSettings {
            threshold: 0.45,
            use_model: true,
            // Local evaluation (arvioi_luokitin.py): 0.45 recovers 16/17 labelled slips (94%,
            // vs 14/17 at 0.5) with only 10.2% false accepts on slip-free transfers (8.9% at 0.5).
            // 19:50-type picture edges are already accepted at both levels and are left to the
            // self-check / user edits, so lowering the threshold does not make them worse.
            model_threshold: 0.45,
            skip: vec![],
            force: vec![],
            assemble: true,
            refine: true,
            enhance: EnhanceSettings::default(),
            auto_crop: true,
            output_dir: None,
            preserve_aspect_ratio: true,
            rotate_compare: false,
            cadence: true,
            film_rate: true,
            stabilize: StabilizeSettings::default(),
            side_bars: true,
            repair_slips: true,
            // the old 10 % cut away up to 108 px of the picture; most films need only a few rows
            max_crop_top_share: 0.01,
            max_crop_bottom_share: 0.01,
            crf: 16,
            preset: "medium".into(),
            gpu: true,
            show_seam: true,
            frame_normal_p: 0.1,
            demote_normal_share: 0.75,
            demote_min_judged: 3,
            demote_max_p: 0.7,
            splice_reject_p: 0.05,
            splice_min_confidence: 0.5,
            model_min_confidence: 0.12,
            edge_confidence: 0.55,
            after_repair_p: 0.5,
            classifier: None,
            scale: 1,
            smooth: 1,
        }
    }
}

/// Rows cut from the top and bottom of every output frame (auto crop).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Crop {
    pub top: usize,
    pub bottom: usize,
}

impl Crop {
    pub fn is_off(&self) -> bool {
        self.top == 0 && self.bottom == 0
    }
}

/// The user's changes to one run. Saved next to the video (<video>.s8edits.json) so that they
/// survive a new analysis.
#[derive(Serialize, Deserialize, Clone, Debug, Default, PartialEq)]
#[serde(default)]
pub struct RunEdit {
    pub start: usize,
    pub end: usize,
    /// None = automatic decision
    pub repair: Option<bool>,
    /// seam position correction for the whole run (video rows, + moves the picture down)
    pub offset: i64,
    /// additional correction for single frames (video rows)
    pub frame_offsets: BTreeMap<usize, i64>,
    /// where the missing part of the frame is taken from
    pub fill: Fill,
    /// alignment correction of the filled part (video pixels)
    pub nudge_y: i64,
    pub nudge_x: i64,
    /// ignore the automatic seam refinement in this run
    pub no_refine: bool,
    /// repair every frame of the run, also those the classifier judged normal
    pub no_gate: bool,
}

impl RunEdit {
    fn for_run(r: &Run) -> RunEdit {
        RunEdit { start: r.start, end: r.end, ..Default::default() }
    }
    pub fn is_default(&self) -> bool {
        let d = RunEdit { start: self.start, end: self.end, ..Default::default() };
        *self == d
    }
}

#[derive(Serialize, Deserialize, Default)]
struct EditFile {
    app: String,
    runs: Vec<RunEdit>,
    /// single frames outside the tracked runs: vertical shift in video rows (+ moves the picture down)
    #[serde(default)]
    frame_fixes: BTreeMap<usize, i64>,
}

/// Analysis result; runs and edits can be changed before rendering.
#[derive(Clone)]
pub struct Analysis {
    pub info: VideoInfo,
    pub path: Vec<i32>,
    pub runs: Vec<Run>,
    /// normal frame-line position (analysis rows) for every run
    pub reference: Vec<i32>,
    /// automatic seam refinement per frame (video rows)
    pub auto_adjust: Vec<i64>,
    pub edits: Vec<RunEdit>,
    /// repair decision of the analysis itself, before the user's changes
    pub auto_repair: Vec<bool>,
    /// the automatic seam refinement was run
    pub refined: bool,
    /// slip repair is on: with it off no run is repaired automatically and none sets the crop
    pub repair_slips: bool,
    /// single-frame vertical fixes outside the tracked runs (frame -> rows)
    pub frame_fixes: BTreeMap<usize, i64>,
    /// frames the classifier judged clearly normal: left as they are in runs ticked by the user
    pub keep: Vec<bool>,
    /// which video frames are new film frames and which repeat the previous one
    pub cadence: Cadence,
}

impl Analysis {
    /// Tracked shift (video rows) of frame `k` in run `ri`, before refinement and edits.
    pub fn base_shift(&self, ri: usize, k: usize) -> i64 {
        let s = (self.reference[ri] - self.path[k]).rem_euclid(AH as i32);
        analysis::rows_to_px(s, self.info.h)
    }

    /// Final shift (video rows, 0..h) of frame `k` in run `ri`.
    pub fn shift(&self, ri: usize, k: usize) -> usize {
        let e = &self.edits[ri];
        let mut s = self.base_shift(ri, k) + e.offset + e.frame_offsets.get(&k).copied().unwrap_or(0);
        if !e.no_refine {
            s += self.auto_adjust[k];
        }
        s.rem_euclid(self.info.h as i64) as usize
    }

    /// Sets the frame offsets of frames `from..to` of run `ri` so that their final shift is `target`.
    pub fn set_shift(&mut self, ri: usize, from: usize, to: usize, target: i64) {
        let h = self.info.h as i64;
        for k in from..to {
            self.edits[ri].frame_offsets.remove(&k);
            let now = self.shift(ri, k) as i64;
            let mut d = (target - now).rem_euclid(h);
            if d > h / 2 {
                d -= h;
            }
            if d != 0 {
                self.edits[ri].frame_offsets.insert(k, d);
            }
        }
    }

    /// Shift that puts a frame line seen at `row` of frame `k` where the normal frames have it.
    pub fn shift_for_line(&self, ri: usize, row: usize) -> i64 {
        let h = self.info.h as i64;
        // the tracked frame line of a frame maps to the reference position: shift = reference - line
        (analysis::rows_to_px(self.reference[ri], self.info.h) - row as i64).rem_euclid(h)
    }

    /// The film frames of the video; with `cadence` off every video frame is taken as one.
    pub fn film(&self, cadence: bool) -> Film {
        if cadence && self.cadence.ratio.is_some() && self.cadence.repeat.len() == self.path.len() {
            Film::new(&self.cadence.repeat)
        } else {
            Film::plain(self.path.len())
        }
    }

    /// What to do with every film frame. The copies of a film frame are the same picture, so one
    /// job serves them all: that of a copy the user placed by hand, else of a copy that is repaired.
    pub fn film_jobs(&self, assemble: bool, film: &Film) -> Vec<FrameJob> {
        let jobs = self.jobs(assemble);
        if film.len() == jobs.len() {
            return jobs;
        }
        let placed: BTreeSet<usize> = self.frame_fixes.keys().chain(self.edits.iter().flat_map(|e| e.frame_offsets.keys())).copied().collect();
        (0..film.len())
            .map(|u| {
                let copies = film.copies(u);
                let k = copies.clone().find(|k| placed.contains(k)).or_else(|| copies.clone().find(|&k| jobs[k].changes())).unwrap_or(copies.start);
                let mut job = jobs[k];
                // a replacement counts video frames: turn it into film frames
                if let Some(o) = job.replace {
                    let src = (k as i64 + o).clamp(0, jobs.len() as i64 - 1) as usize;
                    job.replace = Some(film.of[src] as i64 - u as i64);
                }
                job
            })
            .collect()
    }

    /// What to do with every video frame under the current decisions and edits.
    pub fn jobs(&self, assemble: bool) -> Vec<FrameJob> {
        let mut j = self.run_jobs(assemble);
        // single-frame fixes: a plain vertical roll of an unrecognised frame, the rest of the picture untouched
        for (&k, &d) in &self.frame_fixes {
            if k < j.len() {
                j[k] = FrameJob { shift: d.rem_euclid(self.info.h as i64) as usize, fill: Fill::RollOnly, ..Default::default() };
            }
        }
        j
    }

    fn run_jobs(&self, assemble: bool) -> Vec<FrameJob> {
        let mut j = vec![FrameJob::default(); self.path.len()];
        for (ri, r) in self.runs.iter().enumerate() {
            if !r.repair {
                continue;
            }
            let e = &self.edits[ri];
            // a splice (or a run the user set to "clean neighbour frame"): replace the frames with
            // the nearest clean frame of the same shot
            let auto_splice = e.fill == Fill::Auto && e.offset == 0 && e.frame_offsets.is_empty();
            if (r.splice.is_some() && auto_splice) || e.fill == Fill::Replace {
                let src = r.splice.unwrap_or(if r.start > 0 { r.start - 1 } else { r.end });
                if (r.start..r.end).all(|k| src.abs_diff(k) <= NEIGHBOURS) {
                    for k in r.start..r.end {
                        j[k] = FrameJob { replace: Some(src as i64 - k as i64), ..Default::default() };
                    }
                    continue;
                }
            }
            for k in r.start..r.end {
                // a frame the classifier judges clearly normal is left as it is, unless the user placed
                // its seam or asked to repair every frame of the run
                if self.keep[k] && !e.frame_offsets.contains_key(&k) && !e.no_gate {
                    continue;
                }
                j[k] = FrameJob {
                    shift: self.shift(ri, k),
                    fill: if assemble { e.fill } else { Fill::RollOnly },
                    nudge: (e.nudge_y, e.nudge_x),
                    replace: None,
                };
            }
        }
        j
    }

    pub fn repaired_count(&self) -> (usize, usize) {
        let r: Vec<&Run> = self.runs.iter().filter(|r| r.repair).collect();
        (r.len(), r.iter().map(|r| r.end - r.start).sum())
    }

    /// Rows cut from the top and bottom of every output frame (auto crop). `auto` hides what the
    /// repair left near the edge: the normal frame line of the gate, and a leftover slip that was
    /// not repaired (a skipped run, or a frame the classifier left as it is) when it still looks
    /// like a frame line. A tracked edge in the picture (a horizon) does not set the cut. At most
    /// `max_top_share` / `max_bottom_share` of the height is cut from that side; 0 never cuts it.
    pub fn crop(&self, auto: bool, max_top_share: f64, max_bottom_share: f64) -> Crop {
        self.crop_with(auto, max_top_share, max_bottom_share, true)
    }

    /// The crop from the normal frame line of the gate alone, without the leftover slips (for the
    /// report: the difference to `crop` is what the unrepaired slips cost in picture).
    pub fn crop_gate(&self, auto: bool, max_top_share: f64, max_bottom_share: f64) -> Crop {
        self.crop_with(auto, max_top_share, max_bottom_share, false)
    }

    fn crop_with(&self, auto: bool, max_top_share: f64, max_bottom_share: f64, include_runs: bool) -> Crop {
        const LINE_CONF: f32 = 0.45; // a leftover run counts when the tracker is at least this sure
        const LINE_P: f32 = 0.5; // ...or the classifier still judges it a slip
        const LINE_MIN_CONF: f32 = 0.12; // ...and the tracker sees a line at all
        let h = self.info.h;
        if !auto || h < 64 {
            return Crop::default();
        }
        // the largest cut on one side in rows: even (x264, yuv420p), 0 when the side is not to be cut
        let cap = |share: f64| -> usize {
            if !(share > 0.0) {
                return 0;
            }
            (((h as f64 * share) as usize).min(h.saturating_sub(48) / 2) / 2 * 2).max(2)
        };
        let (cap_top, cap_bottom) = (cap(max_top_share), cap(max_bottom_share));
        let margin = crop_margin(h);
        let mut rows: Vec<i64> = Vec::new();
        // the normal frame line at the edge of the picture (the ordinary frames)
        if !self.reference.is_empty() {
            let mut v: Vec<i64> = self.reference.iter().map(|&r| analysis::rows_to_px(r, h)).collect();
            v.sort_unstable();
            rows.push(v[v.len() / 2]);
        }
        // a leftover slip near the edge: not repaired, and not a random edge in the picture
        let counted = if include_runs { self.runs.len() } else { 0 };
        for ri in 0..counted {
            let r = &self.runs[ri];
            // a run the classifier judged is counted only when it still sees a slip in it; the
            // heuristic confidence decides only the runs it did not judge
            // (not when the self-check found the line to be an edge in the picture, nor when the user
            // decided it is not a slip): a run the classifier is unsure of does not crop the whole film
            let plausible = match r.p {
                Some(p) => p >= LINE_P && r.confidence >= LINE_MIN_CONF && !r.p_after.is_some_and(|after| after >= p) && !(r.manual && !r.repair),
                None => r.confidence >= LINE_CONF,
            };
            // with slip repair off, a run is a slip only when the user ticked it
            if !plausible || (!self.repair_slips && !r.repair) {
                continue;
            }
            // frames of a repaired run left as they are because the classifier judged them normal
            // have no frame line to hide
            let normal = |k: usize| r.repair && self.keep.get(k).copied().unwrap_or(false);
            let left: Vec<usize> = (r.start..r.end.min(self.path.len())).filter(|&k| !self.frame_repaired(ri, k) && !normal(k)).collect();
            if std::env::var_os("SUPER8FIXER_DUMP").is_some() && !left.is_empty() {
                let near = left.iter().map(|&k| analysis::rows_to_px(self.path[k], h)).filter(|&l| l <= cap_top as i64 || l >= (h - cap_bottom) as i64).count();
                if near > 0 {
                    eprintln!("crop: run {}-{} ({} frames near the edge, p {:?}, confidence {:.2})", r.start, r.end, near, r.p, r.confidence);
                }
            }
            // one stray frame does not crop the whole film, unless the tracker is very sure
            if left.len() < 2 && r.confidence < 0.7 && r.p.is_none_or(|p| p < 0.5) {
                continue;
            }
            for k in left {
                rows.push(analysis::rows_to_px(self.path[k], h));
            }
        }
        let (mut top, mut bottom) = (0usize, 0usize);
        for line in rows {
            if line <= cap_top as i64 {
                top = top.max((line.max(0) as usize + margin).min(cap_top));
            } else if line >= h as i64 - cap_bottom as i64 {
                bottom = bottom.max(((h as i64 - line) as usize + margin).min(cap_bottom));
            }
        }
        // even, and never past the cap
        Crop { top: (top.div_ceil(2) * 2).min(cap_top), bottom: (bottom.div_ceil(2) * 2).min(cap_bottom) }
    }

    /// Leaves runs near the edge to the auto crop. A frame line that slowly drifts a few rows past
    /// the edge limit is not a slip: rolling those frames moves the picture by a few pixels for the
    /// length of the run (a jump at both ends) and fills the edge from a neighbour, while the crop
    /// hides the line anyway. Only runs the classifier did not judge, that the user did not touch,
    /// whose frame line stays inside the crop that is cut in any case and moves at most EDGE_DRIFT
    /// rows on the way in or out. Returns how many runs were left.
    fn leave_to_crop(&mut self, a: &RepairSettings, force: &[(usize, usize)]) -> usize {
        const EDGE_DRIFT: i32 = 8; // analysis rows: 1.5 % of the height
        if !a.auto_crop {
            return 0;
        }
        let c = self.crop(true, a.max_crop_top_share, a.max_crop_bottom_share);
        let h = self.info.h;
        let margin = crop_margin(h);
        let mut left = 0;
        for ri in 0..self.runs.len() {
            let r = &self.runs[ri];
            let untouched = !r.manual && self.edits[ri].is_default() && !analysis::overlaps(r.start, r.end, force);
            // the crop counts the run only when it is long or sure enough (see `crop`)
            let counted = r.confidence >= 0.45 && (r.end - r.start >= 2 || r.confidence >= 0.7);
            if !r.repair || r.p.is_some() || r.splice.is_some() || !untouched || !counted {
                continue;
            }
            let top = r.position < AH as i32 / 2;
            let cut = if top { c.top } else { c.bottom };
            let hidden = (r.start..r.end.min(self.path.len())).all(|k| {
                let px = analysis::rows_to_px(self.path[k], h).clamp(0, h as i64) as usize;
                let (side, dist) = if px < h / 2 { (true, px) } else { (false, h - px) };
                side == top && dist + margin <= cut
            });
            if hidden && analysis::edge_step(&self.path, r) <= EDGE_DRIFT {
                self.runs[ri].repair = false;
                self.runs[ri].note = "left to the crop: the frame line only drifted past the edge and the crop hides it".into();
                self.auto_repair[ri] = false;
                left += 1;
            }
        }
        left
    }

    /// True when frame `k` of run `ri` is actually rewritten (same rule as `jobs`).
    fn frame_repaired(&self, ri: usize, k: usize) -> bool {
        if let Some(&d) = self.frame_fixes.get(&k) {
            return d.rem_euclid(self.info.h as i64) != 0;
        }
        let r = &self.runs[ri];
        if !r.repair || k >= self.path.len() {
            return false;
        }
        let e = &self.edits[ri];
        let auto_splice = e.fill == Fill::Auto && e.offset == 0 && e.frame_offsets.is_empty();
        if (r.splice.is_some() && auto_splice) || e.fill == Fill::Replace {
            let src = r.splice.unwrap_or(if r.start > 0 { r.start - 1 } else { r.end });
            if (r.start..r.end).all(|k| src.abs_diff(k) <= NEIGHBOURS) {
                return true;
            }
        }
        if self.keep.get(k).copied().unwrap_or(false) && !e.frame_offsets.contains_key(&k) && !e.no_gate {
            return false;
        }
        self.shift(ri, k) != 0
    }

    /// Height of the output frames: the picture with the crop removed.
    pub fn out_h(&self, c: Crop) -> usize {
        let h = self.info.h.saturating_sub(c.top + c.bottom);
        // x264 (yuv420p) needs an even height
        (if h % 2 == 1 { h - 1 } else { h }).max(2)
    }

    /// Sets the user's repair decision of run `ri`.
    pub fn set_repair(&mut self, ri: usize, repair: bool) {
        self.runs[ri].repair = repair;
        self.runs[ri].manual = repair != self.auto_repair[ri];
        self.edits[ri].repair = if repair == self.auto_repair[ri] { None } else { Some(repair) };
    }

    pub fn edit_file(&self) -> PathBuf {
        Path::new(&self.info.path).with_extension("s8edits.json")
    }

    /// Saves the non-default edits next to the video (removes the file when there are none).
    pub fn save_edits(&self) -> Result<()> {
        let runs: Vec<RunEdit> = self.edits.iter().filter(|e| !e.is_default()).cloned().collect();
        let p = self.edit_file();
        if runs.is_empty() && self.frame_fixes.is_empty() {
            let _ = std::fs::remove_file(&p);
            return Ok(());
        }
        let f = EditFile { app: format!("Super8 Fixer {}", env!("CARGO_PKG_VERSION")), runs, frame_fixes: self.frame_fixes.clone() };
        std::fs::write(&p, serde_json::to_string_pretty(&f)?)?;
        Ok(())
    }

    /// Applies saved edits to the runs they overlap most (at least half of either run).
    fn load_edits(&mut self) {
        let Ok(t) = std::fs::read_to_string(self.edit_file()) else { return };
        let Ok(f) = serde_json::from_str::<EditFile>(&t) else {
            crate::log("The edit file could not be read; it is ignored.");
            return;
        };
        self.frame_fixes = f.frame_fixes.iter().filter(|(k, _)| **k < self.path.len()).map(|(k, v)| (*k, *v)).collect();
        let mut used = 0;
        for saved in f.runs {
            let best = self
                .runs
                .iter()
                .enumerate()
                .map(|(i, r)| (i, saved.end.min(r.end).saturating_sub(saved.start.max(r.start))))
                .max_by_key(|&(_, o)| o);
            let Some((i, o)) = best else { continue };
            let r = &self.runs[i];
            if o * 2 < (r.end - r.start).min(saved.end - saved.start).max(1) {
                continue;
            }
            let mut e = saved.clone();
            e.start = r.start;
            e.end = r.end;
            e.frame_offsets.retain(|k, _| (r.start..r.end).contains(k));
            if let Some(rep) = e.repair {
                self.runs[i].repair = rep;
                self.runs[i].manual = rep != self.auto_repair[i];
                if self.runs[i].manual {
                    // the user's decision: the reason of the automatic one no longer applies
                    self.runs[i].note.clear();
                }
            }
            self.edits[i] = e;
            used += 1;
        }
        if used > 0 {
            crate::log(&format!("Applied the saved edits of {used} runs: {}", self.edit_file().display()));
        }
    }
}

/// The picture rolled down by `by` rows (the rows that leave at the bottom come in at the top).
fn roll_rows(img: &[u8], row: usize, by: usize) -> Vec<u8> {
    let n = img.len() / row.max(1);
    if n == 0 {
        return img.to_vec();
    }
    let by = by % n;
    let mut out = Vec::with_capacity(img.len());
    out.extend_from_slice(&img[(n - by) * row..]);
    out.extend_from_slice(&img[..(n - by) * row]);
    out
}

/// Mean absolute difference between every pair of neighbouring rows (grey levels, RGB input).
fn row_steps(img: &[u8], row: usize) -> Vec<f32> {
    let n = img.len() / row.max(1);
    let mut out = Vec::with_capacity(n.saturating_sub(1));
    for y in 0..n.saturating_sub(1) {
        let (a, b) = (&img[y * row..(y + 1) * row], &img[(y + 1) * row..(y + 2) * row]);
        let s: u32 = a.iter().zip(b).map(|(&x, &y)| x.abs_diff(y) as u32).sum();
        out.push(s as f32 / row as f32);
    }
    out
}

/// Strength of the strongest horizontal seam in the picture, leaving `edge` rows at the top and
/// bottom out (the rows a repair wraps to the edges).
pub fn seam_strength(img: &[u8], row: usize, edge: usize) -> f32 {
    let st = row_steps(img, row);
    let end = st.len().saturating_sub(edge);
    st.iter().take(end).skip(edge).fold(0.0, |m, &v| m.max(v))
}

/// Strength of the strongest row step within `radius` rows of `at`.
pub fn seam_at(img: &[u8], row: usize, at: usize, radius: usize) -> f32 {
    let st = row_steps(img, row);
    let a = at.saturating_sub(radius);
    let b = (at + radius + 1).min(st.len());
    if a >= b {
        return 0.0;
    }
    st[a..b].iter().fold(0.0, |m, &v| m.max(v))
}

/// A run's frame line counts as the strongest step of its picture at this share of the maximum.
const SEAM_LINE_SHARE: f32 = 0.7;
/// The seam counts as kept when the strongest step after the roll is this share of the line step.
const SEAM_KEEP: f32 = 0.85;

/// The seam at the tracked line, before and after the roll, for one frame: (line step,
/// strongest step after the roll). None when the line is not the strongest step of the picture
/// (then the numbers say nothing) or the seam is too weak to measure.
fn seam_of_roll(frame: &[u8], row: usize, line_row: usize, rolled: &[u8], edge: usize) -> Option<(f32, f32)> {
    let max_before = seam_strength(frame, row, edge);
    if max_before < 3.0 {
        return None;
    }
    let at_line = seam_at(frame, row, line_row, 2);
    if at_line < SEAM_LINE_SHARE * max_before {
        return None;
    }
    Some((at_line, seam_strength(rolled, row, edge)))
}

/// Whether the seam clearly stayed after the roll: the median of the after/before ratios of the
/// sampled frames is at least `SEAM_KEEP`. Returns (median ratio, median line step before, median
/// step after). None when no frame could be measured.
fn seam_residual(pairs: &mut [(f32, f32)]) -> Option<(f32, f32, f32)> {
    if pairs.is_empty() {
        return None;
    }
    let mut ratio: Vec<f32> = pairs.iter().map(|&(b, a)| if b > 0.0 { a / b } else { 0.0 }).collect();
    let mut before: Vec<f32> = pairs.iter().map(|&(b, _)| b).collect();
    let mut after: Vec<f32> = pairs.iter().map(|&(_, a)| a).collect();
    ratio.sort_by(|a, b| a.partial_cmp(b).unwrap());
    before.sort_by(|a, b| a.partial_cmp(b).unwrap());
    after.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let med = |v: &[f32]| v[v.len() / 2];
    Some((med(&ratio), med(&before), med(&after)))
}

/// Replaces the top and bottom `e` rows with the nearest row inside.
fn fill_edges(img: &mut [u8], row: usize, e: usize) {
    let n = img.len() / row.max(1);
    if e == 0 || 2 * e >= n {
        return;
    }
    for y in 0..e {
        img.copy_within(e * row..(e + 1) * row, y * row);
        img.copy_within((n - e - 1) * row..(n - e) * row, (n - 1 - y) * row);
    }
}

/// Picture kept past a frame line by the auto crop (rows).
fn crop_margin(h: usize) -> usize {
    ((h as f64 * 0.02) as usize).max(8)
}

pub fn stem(video: &str) -> PathBuf {
    let p = Path::new(video);
    p.with_file_name(p.file_stem().unwrap_or_default())
}

pub fn with_suffix(stem: &Path, suffix: &str) -> String {
    format!("{}{suffix}", stem.display())
}

/// Output file next to the video or in the chosen output folder.
pub fn output_path(video: &str, out_dir: Option<&str>, suffix: &str) -> String {
    let stem = stem(video);
    match out_dir.filter(|d| !d.trim().is_empty()) {
        Some(d) => Path::new(d)
            .join(format!("{}{suffix}", stem.file_name().unwrap_or_default().to_string_lossy()))
            .to_string_lossy()
            .into_owned(),
        None => with_suffix(&stem, suffix),
    }
}

/// Creates the chosen output folder when one is given.
pub fn ensure_output_dir(out_dir: Option<&str>) -> Result<()> {
    if let Some(d) = out_dir.filter(|d| !d.trim().is_empty()) {
        std::fs::create_dir_all(d)?;
    }
    Ok(())
}

/// Reads downscaled frames (MH x MW RGB) at the given indices in one pass.
pub fn read_small(v: &VideoInfo, indices: &BTreeSet<usize>) -> Result<HashMap<usize, Vec<u8>>> {
    let mut out = HashMap::new();
    let Some(&last) = indices.iter().next_back() else {
        return Ok(out);
    };
    let filter = format!("scale={}:{}:flags=area", model::MW, model::MH);
    let mut r = Reader::new(v, Some(&filter), "rgb24", model::MW * model::MH * 3, None, Some(last + 1))?;
    let mut i = 0;
    while let Some(b) = r.next_frame() {
        if indices.contains(&i) {
            out.insert(i, b);
        }
        i += 1;
        if i % 2000 == 0 {
            crate::check_stop()?;
            crate::progress(&format!("Frames for the classifier: {i} / {}", last + 1), i, last + 1);
        }
        if i > last {
            break;
        }
    }
    Ok(out)
}

/// Whether the rolled frames convince the self-check that the tracked line was not a frame line.
/// The first condition is the original rule: after the repair the picture still shows a seam at
/// least as clearly as before. The second catches a long run whose classifier score was weak to
/// begin with while the roll still leaves a seam: the tracker locked onto an edge in the picture
/// (a horizon, a window) instead of a slip. Verified slips are either clear before the roll or
/// become clearly normal after it, so they survive both conditions.
fn self_check_rejects(before: f32, after: f32, frames: usize, after_repair_p: f32) -> bool {
    // the original rule: after the roll the picture still shows a seam at least as clearly as before
    if after >= after_repair_p && after >= before {
        return true;
    }
    // a clear opinion followed by a barely smaller one is no evidence of a repair: real slips
    // drop far (they become normal), an edge in the picture hardly changes
    if before >= 0.7 && after >= after_repair_p && after >= before - 0.25 {
        return true;
    }
    // a long run whose classifier score was weak to begin with while the roll still leaves a seam
    frames > 100 && before < 0.7 && after >= 0.35
}

pub fn analyze(video: &str, a: &RepairSettings) -> Result<Analysis> {
    ensure_output_dir(a.output_dir.as_deref())?;
    let mut v = VideoInfo::read(video)?;
    if a.side_bars {
        if let Some((x, w)) = crate::video::detect_side_bars(&v) {
            crate::log(&format!(
                "Black bars on the sides: only the picture between them ({w} px from x = {x}) is processed; the bars are put back in the repaired video."
            ));
            v.use_bars(x, w);
        }
    }
    crate::log(&format!(
        "Video: {}x{}, {:.3} fps, {:.1} min, audio: {}",
        v.w,
        v.h,
        v.fps,
        v.duration / 60.0,
        if v.audio { "yes" } else { "no" }
    ));
    let analysis::Measured { rows: s, hist, diff } = analysis::analyze(&v)?;
    let cadence = Cadence::detect(&diff, v.fps);
    crate::log(&cadence.describe(v.fps));
    if cadence.jumps > 0 {
        crate::log(&format!("(The pattern of the repeats changes its phase at {} places: cuts or joins made after the transfer.)", cadence.jumps));
    }
    // development aid: SUPER8FIXER_DUMP=1 writes the frame differences and the cadence decisions
    if std::env::var_os("SUPER8FIXER_DUMP").is_some() {
        let t: String = (0..diff.len()).map(|i| format!("{i},{:.4},{},{}\n", diff[i], u8::from(cadence.repeat[i]), u8::from(cadence.drop[i]))).collect();
        let _ = std::fs::write(output_path(video, a.output_dir.as_deref(), "_cadence.csv"), format!("frame,diff,repeat,drop\n{t}"));
    }
    crate::log("Tracking the frame line...");
    let path = analysis::track(&s);
    if std::env::var_os("SUPER8FIXER_DUMP").is_some() {
        let t: String = path.iter().zip(&s).map(|(p, f)| format!("{p},{:.3}\n", f[*p as usize])).collect();
        let _ = std::fs::write(output_path(video, a.output_dir.as_deref(), "_path.csv"), format!("row,feature\n{t}"));
    }
    let ranges = |x: &[String]| -> Result<Vec<(usize, usize)>> { x.iter().map(|r| parse_range(r, v.fps)).collect() };
    let (skip, force) = (ranges(&a.skip)?, ranges(&a.force)?);
    let none = HashMap::new();
    let preliminary = analysis::decide(&s, &path, a.threshold, &skip, &force, &none, a.model_threshold, a.model_min_confidence, a.edge_confidence);
    let mut model_p = HashMap::new();
    let mut frame_p: HashMap<usize, f32> = HashMap::new();
    // the classifier, its frames and the frames sampled from every run: kept for the check after the decisions
    let mut judge: Option<(Classifier, HashMap<usize, Vec<u8>>, HashMap<(usize, usize), Vec<usize>>)> = None;
    if a.use_model {
        if !model::model_path(model::MODEL_FILE).is_file() && !model::model_path(model::PERSONAL_FILE).is_file() {
            crate::log(&format!("(Classifier models\\{} not found: using the confidence value only)", model::MODEL_FILE));
        } else {
            let samples = analysis::model_samples(&path, &preliminary.runs);
            let mut need: BTreeSet<usize> = samples.iter().flat_map(|(_, v)| v.iter().copied()).collect();
            // every frame of a run whose frame line is inside the picture is also judged on its own
            let zone = |p: i32| (analysis::model_zone() * AH as f64) as i32 <= p && p <= ((1.0 - analysis::model_zone()) * AH as f64) as i32;
            let single: Vec<usize> = preliminary.runs.iter().flat_map(|r| (r.start..r.end).filter(|&k| zone(path[k]))).collect();
            need.extend(single.iter().copied());
            if !need.is_empty() {
                let mut c = Classifier::load(a.gpu, a.classifier.as_deref())?;
                let frames = read_small(&v, &need)?;
                let idx: Vec<usize> = single.iter().copied().filter(|k| frames.contains_key(k)).collect();
                for chunk in idx.chunks(512) {
                    let imgs: Vec<Vec<u8>> = chunk.iter().map(|k| frames[k].clone()).collect();
                    for (&k, p) in chunk.iter().zip(c.predict(&imgs)?) {
                        frame_p.insert(k, c.calibrate(p));
                    }
                }
                for (key, idx) in &samples {
                    let k: Vec<Vec<u8>> = idx.iter().filter_map(|i| frames.get(i).cloned()).collect();
                    if k.is_empty() {
                        continue;
                    }
                    let p = c.predict(&k)?;
                    let mean = p.iter().map(|&x| x as f64).sum::<f64>() as f32 / p.len() as f32;
                    model_p.insert(*key, c.calibrate(mean));
                }
                judge = Some((c, frames, samples.into_iter().collect()));
            }
        }
    }
    let mut d = analysis::decide(&s, &path, a.threshold, &skip, &force, &model_p, a.model_threshold, a.model_min_confidence, a.edge_confidence);
    // slips at splices are repaired by replacing the frames, unless the evidence clearly rules
    // out a slip (avoids replacing a working section at an ordinary cut)
    let change = analysis::shot_changes(&hist);
    let mut splices = 0;
    for r in d.runs.iter_mut() {
        let src = analysis::splice_source(r, &change);
        if let Some(s) = src {
            let strongly_rejected = r.p.is_some_and(|p| p <= a.splice_reject_p) && r.confidence < a.splice_min_confidence;
            if !strongly_rejected && !analysis::overlaps(r.start, r.end, &skip) {
                r.splice = Some(s);
                r.repair = true;
                r.note = "splice".into();
                splices += 1;
            } else if r.splice.is_none() {
                r.note = "splice rejected".into();
            }
        }
    }
    if splices > 0 {
        crate::log(&format!("{splices} short runs at splices: their frames are replaced with the nearest clean frame of the same shot."));
    }
    let n = path.len();
    let mut keep = vec![false; n];
    for (&k, &p) in &frame_p {
        keep[k] = p < a.frame_normal_p;
    }
    // demote auto-repaired runs when frame-level classifier evidence shows they are mostly normal
    // (avoids repairing a working section that only looks like a slip on average)
    let mut demoted = 0;
    for r in d.runs.iter_mut() {
        if !r.repair || r.splice.is_some() || analysis::overlaps(r.start, r.end, &force) {
            continue;
        }
        let judged: Vec<bool> = (r.start..r.end).filter_map(|k| frame_p.get(&k).map(|&p| p < a.frame_normal_p)).collect();
        if judged.len() >= a.demote_min_judged {
            let normal = judged.iter().filter(|&&k| k).count();
            let share = normal as f32 / judged.len() as f32;
            if share >= a.demote_normal_share && r.p.is_none_or(|p| p < a.demote_max_p) {
                r.repair = false;
                r.note = format!("demoted: {}/{} frames normal", normal, judged.len());
                demoted += 1;
            }
        }
    }
    if demoted > 0 {
        crate::log(&format!("{demoted} runs left unrepaired: the classifier judged most of their frames normal."));
    }
    // Self-check: the frames of every run the classifier accepted are rolled as the repair would
    // roll them and judged again. A real slip looks normal afterwards (its frame line goes to the
    // edge); an edge in the picture taken for a frame line (a window, a shadow) leaves a new seam in
    // the middle of the picture, and the classifier sees a slip at least as clearly as before.
    if let Some((c, frames, samples)) = judge.as_mut() {
        let mut undone = 0;
        for (ri, r) in d.runs.iter_mut().enumerate() {
            let Some(idx) = samples.get(&(r.start, r.end)) else { continue };
            if !r.repair || r.p.is_none() || r.splice.is_some() || r.manual || analysis::overlaps(r.start, r.end, &force) {
                continue;
            }
            let rolled: Vec<Vec<u8>> = idx
                .iter()
                .filter_map(|&k| {
                    let s = (d.reference[ri] - path[k]).rem_euclid(AH as i32) as usize;
                    frames.get(&k).map(|f| {
                        // the frame line itself ends up at the edges, often split between them and
                        // wider than the classifier knows as normal: those rows are left out
                        let mut x = roll_rows(f, model::MW * 3, (s * model::MH + AH / 2) / AH);
                        fill_edges(&mut x, model::MW * 3, model::MH * 6 / 100);
                        x
                    })
                })
                .collect();
            if rolled.is_empty() {
                continue;
            }
            // independent check: does the seam at the tracked line actually go away when the
            // repair rolls it to the edge? The classifier can be wrong about an edge in the
            // picture; a row step that stays is direct evidence that nothing was repaired.
            let edge = model::MH * 6 / 100;
            let mut seams: Vec<(f32, f32)> = Vec::new();
            for (&k, rframe) in idx.iter().zip(&rolled) {
                let Some(f) = frames.get(&k) else { continue };
                let line_row = ((path[k] as f64 * model::MH as f64 / AH as f64).round() as usize).min(model::MH - 1);
                if let Some(pair) = seam_of_roll(f, model::MW * 3, line_row, rframe, edge) {
                    seams.push(pair);
                }
            }
            let seam = seam_residual(&mut seams);
            let p = c.predict(&rolled)?;
            let after = c.calibrate(p.iter().map(|&x| x as f64).sum::<f64>() as f32 / p.len() as f32);
            r.p_after = Some(after);
            // the repair must make the frames look more normal: a seam that stays visible, or a
            // long run whose score was weak even before the roll, is an edge in the picture
            let seam_note = seam.map(|(_, b, a)| format!("seam {b:.0} -> {a:.0}"));
            if self_check_rejects(r.p.unwrap(), after, r.end - r.start, a.after_repair_p) {
                r.repair = false;
                r.note = match &seam_note {
                    Some(s) => format!("not repaired: rolled as the repair would, the picture still has a seam (p {after:.2}, {s}): an edge in the picture, not a frame line"),
                    None => format!("not repaired: rolled as the repair would, the picture still has a seam (p {after:.2}): an edge in the picture, not a frame line"),
                };
                undone += 1;
            } else if a.after_repair_p < 1.0 {
                if let Some((ratio, b, af)) = seam {
                    if ratio >= SEAM_KEEP {
                        r.repair = false;
                        r.note = format!("not repaired: the seam at the line stayed after the roll ({b:.0} -> {af:.0} row step): an edge in the picture, not a frame line");
                        undone += 1;
                    }
                }
            }
            if r.repair && r.note.is_empty() {
                if let Some(s) = seam_note {
                    r.note = s;
                }
            }
        }
        if undone > 0 {
            crate::log(&format!("{undone} runs left unrepaired: after the repair they would still show a seam, so the tracked line is an edge in the picture."));
        }
    }
    if !a.repair_slips {
        for r in d.runs.iter_mut() {
            if r.repair && !analysis::overlaps(r.start, r.end, &force) {
                r.repair = false;
                r.note = "slip repair is off".into();
            }
        }
        crate::log("Slip repair is off: no run is repaired unless you tick it.");
    }
    let auto_repair = d.runs.iter().map(|r| r.repair).collect();
    let edits = d.runs.iter().map(RunEdit::for_run).collect();
    let mut an =
        Analysis { info: v, path, runs: d.runs, reference: d.reference, auto_adjust: vec![0; n], edits, auto_repair, refined: a.refine, keep, frame_fixes: BTreeMap::new(), cadence, repair_slips: a.repair_slips };
    if a.refine && !an.runs.is_empty() {
        crate::log("Refining the seam positions against neighbouring frames...");
        let jobs: Vec<(usize, usize, Vec<usize>)> = an
            .runs
            .iter()
            .enumerate()
            .map(|(ri, r)| (r.start, r.end, (r.start..r.end).map(|k| an.base_shift(ri, k).rem_euclid(an.info.h as i64) as usize).collect()))
            .collect();
        let adj = crate::refine::refine(&an.info, &jobs)?;
        let mut changed = 0;
        for (r, a) in an.runs.iter().zip(adj) {
            for (k, d) in (r.start..r.end).zip(a) {
                an.auto_adjust[k] = d;
                changed += usize::from(d != 0);
            }
        }
        crate::log(&format!("Seam refinement changed {changed} frames."));
        // development aid: SUPER8FIXER_DUMP=1 writes the tracked and refined shift of every run frame
        if std::env::var_os("SUPER8FIXER_DUMP").is_some() {
            let mut t = String::from("frame,base,adjust,keep\n");
            for (ri, r) in an.runs.iter().enumerate() {
                for k in r.start..r.end {
                    t += &format!("{k},{},{},{}\n", an.base_shift(ri, k).rem_euclid(an.info.h as i64), an.auto_adjust[k], u8::from(an.keep[k]));
                }
            }
            let _ = std::fs::write(with_suffix(&stem(video), "_shifts.csv"), t);
        }
    }
    an.load_edits();
    let left = an.leave_to_crop(a, &force);
    if left > 0 {
        crate::log(&format!("{left} runs near the edge left to the auto crop: their frame line only drifted past the edge limit and the crop hides it."));
    }
    if a.auto_crop {
        let c = an.crop(true, a.max_crop_top_share, a.max_crop_bottom_share);
        if c.is_off() {
            crate::log("Auto crop: the frame line stays at the edge, nothing to cut.");
        } else {
            let g = an.crop_gate(true, a.max_crop_top_share, a.max_crop_bottom_share);
            crate::log(&format!(
                "Auto crop: top {} px ({} from leftover slips), bottom {} px ({} from leftover slips), output {}x{}.",
                c.top,
                c.top.saturating_sub(g.top),
                c.bottom,
                c.bottom.saturating_sub(g.bottom),
                an.info.w,
                an.out_h(c)
            ));
        }
    }
    let (nr, nf) = an.repaired_count();
    let rep = output_path(video, a.output_dir.as_deref(), "_repair_report.txt");
    analysis::report(Path::new(&rep), &an.runs, an.info.fps)?;
    if a.auto_crop {
        let c = an.crop(true, a.max_crop_top_share, a.max_crop_bottom_share);
        let g = an.crop_gate(true, a.max_crop_top_share, a.max_crop_bottom_share);
        if let Ok(mut f) = std::fs::OpenOptions::new().append(true).open(&rep) {
            use std::io::Write;
            let _ = writeln!(
                f,
                "auto crop: top {} px ({} from leftover slips), bottom {} px ({} from leftover slips), output {}x{}",
                c.top,
                c.top.saturating_sub(g.top),
                c.bottom,
                c.bottom.saturating_sub(g.bottom),
                an.info.w,
                an.out_h(c)
            );
        }
    }
    crate::log(&format!("Found {} runs where the frame line is away from the edge; repairing {nr} runs ({nf} frames). Report: {rep}", an.runs.len()));
    Ok(an)
}

pub struct Preview {
    pub original: Vec<u8>,
    pub repaired: Vec<u8>,
    /// size of the repaired frame (the picture with the crop removed)
    pub w: usize,
    pub h: usize,
    /// row of the frame line in the original, and of the seam in the repaired frame (None = not repaired)
    pub seam: Option<(usize, usize)>,
}

/// The output frame: `top` rows cut from the top, `out_h` rows kept.
fn cut(frame: &[u8], w: usize, top: usize, out_h: usize) -> Vec<u8> {
    let row = w * 3;
    let s = (top * row).min(frame.len());
    let n = (out_h * row).min(frame.len().saturating_sub(s));
    frame[s..s + n].to_vec()
}

type Originals = std::collections::VecDeque<(usize, Vec<u8>)>;

/// Repairs and enhances the film frames `start..start+count` (to the end of the video when
/// `count` is None) and calls `sink(film frame, original, result)` for every one in order.
/// Frames that only repeat the previous film frame are not read into the pipeline at all.
/// `levels`: colour levels per video frame starting at video frame `levels.1`, or one entry for
/// all frames. `stabilize`: also steady the picture when the settings ask for it (not for single
/// preview frames: it needs the frames around).
#[allow(clippy::too_many_arguments)]
fn process(
    an: &Analysis,
    a: &RepairSettings,
    film: &Film,
    start: usize,
    count: Option<usize>,
    levels: (Vec<Levels>, usize),
    stabilize: bool,
    progress: Option<&str>,
    mut sink: impl FnMut(usize, &[u8], Vec<u8>) -> Result<()>,
) -> Result<usize> {
    let v = &an.info;
    let jobs = an.film_jobs(a.assemble, film);
    let k = Size { w: v.w, h: v.h };
    let size = v.w * v.h * 3;
    let mut stab = (stabilize && a.stabilize.on).then(|| Stabilizer::new(a.stabilize, v.w, v.h));
    // the dust removal and the stabilization need finished frames on both sides, the repair NEIGHBOURS more
    let reach = if a.enhance.dust { enhance::REACH } else { 0 } + stab.as_ref().map_or(0, |s| s.reach());
    let lead = start.saturating_sub(reach);
    let end = count.map(|c| start + c);
    let read_from = lead.saturating_sub(NEIGHBOURS);
    let read_to = end.map_or(film.len(), |e| (e + reach + NEIGHBOURS).min(film.len()));
    let mut video_frame = film.first.get(read_from).copied().unwrap_or(0);
    let mut r = Reader::new(v, None, "rgb24", size, seek_time(video_frame, v.fps), None)?;
    let mut film_frame = read_from;
    // the next film frame from the reader: the repeats are skipped
    let mut next = move || -> Option<Vec<u8>> {
        while film_frame < read_to {
            let b = r.next_frame()?;
            let new = film.first[film_frame] == video_frame;
            video_frame += 1;
            if new {
                film_frame += 1;
                return Some(b);
            }
        }
        None
    };
    // colour levels of the film frames from `lead` on
    let lv: Vec<Levels> = if levels.0.len() <= 1 {
        levels.0
    } else {
        (lead..read_to).map(|u| levels.0[film.first[u].saturating_sub(levels.1).min(levels.0.len() - 1)]).collect()
    };
    let mut enh = a.enhance.active().then(|| Enhancer::new(a.enhance, v.w, v.h, lv, lead).starting_at(lead));
    let mut originals: Originals = Default::default();
    let mut done = 0usize;
    let mut emit = |outs: Vec<Vec<u8>>, originals: &mut Originals, done: &mut usize| -> Result<()> {
        for o in outs {
            let (i, orig) = originals.pop_front().unwrap();
            if i >= start && end.is_none_or(|e| i < e) {
                sink(i, &orig, o)?;
                *done += 1;
            }
        }
        Ok(())
    };
    const BATCH: usize = 24;
    // window[0] = film frame `pos - NEIGHBOURS`
    let mut window: Vec<Option<Vec<u8>>> = vec![None; NEIGHBOURS - (lead - read_from)];
    let mut pos = lead;
    let mut ended = false;
    loop {
        crate::check_stop()?;
        while !ended && window.len() < NEIGHBOURS + BATCH + NEIGHBOURS {
            match next() {
                Some(b) => window.push(Some(b)),
                None => ended = true,
            }
        }
        let available = window.len().saturating_sub(NEIGHBOURS);
        let n = if ended { available } else { available.saturating_sub(NEIGHBOURS).min(BATCH) };
        if n == 0 {
            break;
        }
        let repaired: Vec<Vec<u8>> = if jobs[pos.min(jobs.len())..(pos + n).min(jobs.len())].iter().all(|j| !j.changes()) {
            (0..n).map(|d| window[NEIGHBOURS + d].clone().unwrap()).collect()
        } else {
            // at the end of the video there are no frames in the neighbour slots
            while window.len() < NEIGHBOURS + n + NEIGHBOURS {
                window.push(None);
            }
            assemble::repair_batch(&window, pos, n, k, &jobs)
        };
        for (d, f) in repaired.into_iter().enumerate() {
            originals.push_back((pos + d, window[NEIGHBOURS + d].clone().unwrap()));
            let mut outs = match &mut enh {
                Some(e) => e.push(f),
                None => vec![f],
            };
            if let Some(s) = &mut stab {
                outs = outs.into_iter().flat_map(|f| s.push(f)).collect();
            }
            emit(outs, &mut originals, &mut done)?;
        }
        pos += n;
        if let Some(p) = progress {
            let total = count.unwrap_or(film.len());
            crate::progress(&format!("{p}: {done} / {total} film frames"), done, total.max(done));
        }
        if ended {
            break;
        }
        window.drain(..n);
    }
    let mut outs = enh.as_mut().map_or(vec![], |e| e.finish());
    if let Some(s) = &mut stab {
        outs = outs.into_iter().flat_map(|f| s.push(f)).collect();
        outs.extend(s.finish());
    }
    emit(outs, &mut originals, &mut done)?;
    if progress.is_some() {
        if let Some(e) = enh.as_ref().filter(|_| a.enhance.dust) {
            crate::log(&format!("Dust and dirt: {} spots removed.", e.spots));
        }
        if let Some(e) = enh.as_ref().filter(|_| a.enhance.denoise) {
            let (sum, n) = e.noise;
            crate::log(&format!("Noise reduction: {n} film frames, grain and noise {:.1} gray levels on average before.", sum / n.max(1) as f64));
        }
        if let Some(s) = &stab {
            crate::log(&s.summary());
            // development aid: SUPER8FIXER_DUMP=1 writes what the stabilizer measured and did
            if std::env::var_os("SUPER8FIXER_DUMP").is_some() {
                let t: String = s.trace.iter().map(|r| format!("{:.3},{:.3},{:.4},{:.3},{},{:.3},{:.3},{:.2}\n", r[0], r[1], r[2], r[3], r[4], r[5], r[6], r[7])).collect();
                let _ = std::fs::write(output_path(&v.path, a.output_dir.as_deref(), "_stabilize.csv"), format!("step_x,step_y,peak,off,reliable,move_x,move_y,contrast\n{t}"));
            }
        }
    }
    Ok(done)
}

/// One repaired and enhanced frame for the preview, at full size. The stabilization is not
/// shown: it needs the frames around, and shows only in motion (see the side-by-side clip).
pub fn preview(an: &Analysis, i: usize, a: &RepairSettings) -> Result<Preview> {
    let v = &an.info;
    let film = an.film(a.cadence);
    let u = film.of.get(i).copied().ok_or_else(|| anyhow::anyhow!("frame {i} is outside the video"))?;
    let levels = if a.enhance.colour != Colour::Off { local_levels(v, i)? } else { vec![] };
    let mut res = None;
    process(an, a, &film, u, Some(1), (levels, 0), false, None, |_, o, f| {
        res = Some((o.to_vec(), f));
        Ok(())
    })?;
    let (original, repaired) = res.ok_or_else(|| anyhow::anyhow!("frame {i} could not be read"))?;
    let c = an.crop(a.auto_crop, a.max_crop_top_share, a.max_crop_bottom_share);
    let h = an.out_h(c);
    let repaired = cut(&repaired, v.w, c.top, h);
    let s = an.film_jobs(a.assemble, &film).get(u).map(|j| j.shift).unwrap_or(0);
    let seam = (s != 0).then(|| ((v.h - s) % v.h, s));
    Ok(Preview { original, repaired, w: v.w, h, seam })
}

/// Colour levels from a few frames around `i` (one entry, used for all frames).
fn local_levels(v: &VideoInfo, i: usize) -> Result<Vec<Levels>> {
    let a = i.saturating_sub(6);
    let mut r = Reader::new(v, None, "rgb24", v.w * v.h * 3, seek_time(a, v.fps), Some(13))?;
    let mut f = Vec::new();
    while let Some(b) = r.next_frame() {
        f.push(b);
    }
    let refs: Vec<&[u8]> = f.iter().step_by(3).map(|x| &x[..]).collect();
    Ok(if refs.is_empty() { vec![] } else { vec![enhance::levels_of(&refs, v.w, v.h)] })
}

/// Before/after page with the middle frame of every repaired run.
pub fn before_after(an: &Analysis, path: &str, a: &RepairSettings) -> Result<()> {
    let v = &an.info;
    let rows: Vec<&Run> = an.runs.iter().filter(|r| r.repair).collect();
    if rows.is_empty() {
        return Ok(());
    }
    let c = an.crop(a.auto_crop, a.max_crop_top_share, a.max_crop_bottom_share);
    let h = an.out_h(c);
    let (tw, th) = (360u32, (360 * h / v.w) as u32);
    let mut page = image::RgbImage::from_pixel(tw * 2 + 10, (th + 4) * rows.len() as u32, image::Rgb([40, 40, 40]));
    for (n, r) in rows.iter().enumerate() {
        crate::check_stop()?;
        let i = (r.start + r.end) / 2;
        let p = preview(an, i, a)?;
        for (x0, img) in [(0u32, cut(&p.original, v.w, c.top, h)), (tw + 10, p.repaired)] {
            let im = image::RgbImage::from_raw(v.w as u32, h as u32, img).unwrap();
            let mut small = image::imageops::resize(&im, tw, th, image::imageops::FilterType::Triangle);
            crate::font::draw(&mut small, 4, 4, &format!("{} #{i}", crate::video::timestamp(i, v.fps)), [255, 255, 0]);
            image::imageops::replace(&mut page, &small, x0 as i64, (n as u32 * (th + 4)) as i64);
        }
        crate::progress(&format!("Before/after images: {} / {}", n + 1, rows.len()), n + 1, rows.len());
    }
    page.save(path)?;
    Ok(())
}

/// Renders the repaired (and enhanced) video.
pub fn render(an: &Analysis, a: &RepairSettings, out: &str) -> Result<usize> {
    let v = &an.info;
    let film = an.film(a.cadence);
    let mut c = an.crop(a.auto_crop, a.max_crop_top_share, a.max_crop_bottom_share);
    if c.is_off() {
        crate::log("Auto crop: nothing to cut (the frame line stays at the edge of the picture).");
    } else {
        crate::log(&format!("Auto crop: {}x{} -> {}x{} (top {} px, bottom {} px)", v.w, v.h, v.w, an.out_h(c), c.top, c.bottom));
    }
    // the stabilization moves the picture by at most its border, which is cut from every side
    let (side, rows) = if a.stabilize.on { a.stabilize.border_px(v.w, v.h) } else { (0, 0) };
    if a.stabilize.on {
        c.top += rows;
        c.bottom += rows;
        crate::log(&format!("Stabilization: {side} px are cut from the sides and {rows} px from the top and the bottom."));
    }
    let h = an.out_h(c);
    let levels = if a.enhance.colour != Colour::Off { enhance::colour_levels(v, 0, None)? } else { vec![] };
    let mut ov = v.clone();
    ov.h = h;
    // the film's own rate: only the film frames are written, the length stays the same
    let smooth = a.smooth.clamp(1, 4);
    let film_rate = (a.film_rate || smooth > 1) && film.len() <= an.path.len();
    if film_rate {
        ov.fps_text = an.cadence.film_rate_text(v);
        ov.fps = an.cadence.film_fps(v.fps);
        if smooth > 1 {
            ov.fps_text = times_text(&ov.fps_text, smooth);
            ov.fps *= smooth as f64;
        }
        crate::log(&format!("Frame rate: the film's own {:.2} fps, without the repeated frames ({}).", an.cadence.film_fps(v.fps), ov.fps_text));
    } else if film.len() < an.path.len() {
        crate::log(&format!("Frame rate: {:.2} fps as in the video; the {} film frames are processed once and the repeats are put back.", v.fps, film.len()));
    }
    let mut interp = if smooth > 1 { crate::rife::Rife::load(a.gpu)? } else { None };
    if smooth > 1 && interp.is_none() {
        anyhow::bail!(
            "Frame interpolation needs models\\{}: put a RIFE ONNX model there (see the README) or leave --smooth at 1.",
            crate::rife::RIFE_FILE
        );
    }
    if smooth > 1 {
        crate::log(&format!("Interpolation: {} frames per film frame at {:.2} fps.", smooth, ov.fps));
    }
    // the sides are cut and the original size restored in the same encoding pass
    let filter = output_filter(v.w, v.h, h, side, a.preserve_aspect_ratio, a.scale);
    let filter = match (filter, v.pad_filter(a.scale)) {
        (Some(f), Some(p)) => Some(format!("{f},{p}")),
        (f, p) => f.or(p),
    };
    if a.preserve_aspect_ratio && filter.is_some() {
        crate::log(&format!("Preserve aspect ratio: the sides are cut in proportion and the picture is scaled back to {}x{}.", v.w, v.h));
    }
    let mut w = Writer::new(out, &ov, a.crf, &a.preset, v.audio.then_some(v.path.as_str()), filter.as_deref())?;
    let mut written = 0usize;
    let mut prev: Option<Vec<u8>> = None;
    process(an, a, &film, 0, None, (levels, 0), true, Some("Rendering"), |u, _, f| {
        let img = cut(&f, v.w, c.top, h);
        let times = if film_rate { usize::from(!an.cadence.drop[film.first[u]]) } else { film.copies(u).len() };
        // interpolated frames between the previous film frame and this one
        if smooth > 1 {
            if let (Some(r), Some(p)) = (interp.as_mut(), prev.as_ref()) {
                for j in 1..smooth {
                    let mid = r.between(p, &img, v.w, h, j as f32 / smooth as f32)?;
                    w.write(&mid)?;
                    written += 1;
                }
            }
        }
        for _ in 0..times {
            w.write(&img)?;
        }
        written += times;
        prev = Some(img.to_vec());
        Ok(())
    })?;
    w.finish()?;
    crate::log(&format!("Done: {out} ({written} frames)"));
    Ok(written)
}

/// "a/b" times `n` -> "a*n/b" (the frame rate of interpolated output).
fn times_text(t: &str, n: usize) -> String {
    let mut f = t.split('/');
    let a: u64 = f.next().and_then(|x| x.parse().ok()).unwrap_or(25);
    let b: u64 = f.next().and_then(|x| x.parse().ok()).unwrap_or(1).max(1);
    format!("{}/{}", a * n as u64, b)
}

/// ffmpeg filter for a `w` x `out_h` picture (rows cut from the top and bottom of a `w` x `h`
/// frame). `side` columns are cut from both sides in any case (the stabilization border). With
/// `preserve` the sides are cut in the same proportion as the height and the picture is scaled
/// back to `w` x `h`, so nothing is distorted. `scale` > 1 enlarges the result by that factor
/// (lanczos: no new detail, but a bigger picture for a projector or a TV). None when there is
/// nothing to do.
pub fn output_filter(w: usize, h: usize, out_h: usize, side: usize, preserve: bool, scale: usize) -> Option<String> {
    let widest = w.saturating_sub(2 * side).max(2);
    let s = scale.clamp(1, 4);
    // the picture is cropped to this size first
    let (cw, ch) = if preserve && out_h < h && h > 0 {
        ((((out_h as f64 * w as f64 / h as f64).round() as usize) / 2 * 2).clamp(2, widest), out_h)
    } else {
        (widest, out_h)
    };
    // the size shown: the original size with preserve, otherwise the cropped size; scaled once
    let (dw, dh) = if preserve && out_h < h && h > 0 { (w, h) } else { (cw, ch) };
    let (tw, th) = if s > 1 { ((dw * s + 1) & !1, (dh * s + 1) & !1) } else { (dw, dh) }; // even, for x264
    let mut f = String::new();
    if cw < w {
        f = format!("crop={cw}:{ch}:{}:0", (w - cw) / 2);
    }
    if tw != cw || th != ch {
        if !f.is_empty() {
            f.push(',');
        }
        f += &format!("scale={tw}:{th}:flags=lanczos,setsar=1");
    }
    (!f.is_empty()).then_some(f)
}

/// A side-by-side video: the original on the left, the result on the right. With `seconds` a clip
/// of that length around frame `centre`, written as VIDEO_compare_MMmSSs.mp4; with None the whole
/// video with its sound, written as VIDEO_compare_full.mp4. The file goes to `out_dir` (or next to
/// the video when None); returns the path.
pub fn compare_clip(an: &Analysis, a: &RepairSettings, centre: usize, seconds: Option<f64>, out_dir: Option<&Path>) -> Result<String> {
    let v = &an.info;
    let total = an.path.len().max(1);
    let len = seconds.map_or(total, |s| ((s * v.fps).round() as usize).clamp(1, total));
    let whole = len == total;
    let start = centre.saturating_sub(len / 2).min(total - len);
    let secs = (centre as f64 / v.fps) as u64;
    let stem = stem(&v.path);
    let suffix = if whole { "_compare_full.mp4".to_string() } else { format!("_compare_{:02}m{:02}s.mp4", secs / 60, secs % 60) };
    let out = match out_dir {
        Some(d) => d.join(format!("{}{suffix}", stem.file_name().unwrap_or_default().to_string_lossy())).to_string_lossy().into_owned(),
        None => with_suffix(&stem, &suffix),
    };
    let levels = if a.enhance.colour != Colour::Off { enhance::colour_levels(v, start, Some(len))? } else { vec![] };
    let mut c = an.crop(a.auto_crop, a.max_crop_top_share, a.max_crop_bottom_share);
    // the stabilization border is cut from both halves, as from the repaired video: the halves
    // stay the same size and the moving edges of the steadied picture do not show
    let (side, rows) = if a.stabilize.on { a.stabilize.border_px(v.w, v.h) } else { (0, 0) };
    c.top += rows;
    c.bottom += rows;
    let h = an.out_h(c);
    let hw = v.w - 2 * side;
    let mut sv = v.clone();
    sv.w = hw * 2;
    sv.h = h;
    // the whole video keeps its sound: the length is the same, so it stays in step
    let audio = (whole && v.audio).then_some(v.path.as_str());
    let mut w = Writer::new(&out, &sv, a.crf.max(18), "fast", audio, a.rotate_compare.then_some("transpose=1"))?;
    let row = hw * 3;
    let scale = (h / 180).max(2) as u32;
    // the film frames shown in the video frames start..start+len; every one is written as many
    // times as the video shows it
    let film = an.film(a.cadence);
    let (first, last) = (film.of[start], film.of[start + len - 1]);
    let mut n = 0usize;
    let name = if whole { "Side-by-side video" } else { "Side-by-side clip" };
    process(an, a, &film, first, Some(last + 1 - first), (levels, start), true, Some(name), |u, o, f| {
        let left = cut(o, v.w, c.top, h);
        let right = cut(&f, v.w, c.top, h);
        let mut both = vec![0u8; sv.w * h * 3];
        let (from, full) = (side * 3, v.w * 3);
        for y in 0..h {
            both[y * 2 * row..y * 2 * row + row].copy_from_slice(&left[y * full + from..y * full + from + row]);
            both[y * 2 * row + row..(y + 1) * 2 * row].copy_from_slice(&right[y * full + from..y * full + from + row]);
        }
        let mut img = image::RgbImage::from_raw(sv.w as u32, h as u32, both).unwrap();
        crate::font::label(&mut img, 8 * scale, 8 * scale, "ORIGINAL", scale);
        crate::font::label(&mut img, hw as u32 + 8 * scale, 8 * scale, "REPAIRED", scale);
        let copies = film.copies(u);
        for _ in copies.start.max(start)..copies.end.min(start + len) {
            w.write(img.as_raw())?;
            n += 1;
        }
        Ok(())
    })?;
    w.finish()?;
    crate::log(&format!("{name}: {out} ({n} frames)"));
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn info(h: usize) -> VideoInfo {
        VideoInfo {
            path: "C:\\films\\test.mp4".into(),
            w: 100,
            h,
            fps: 25.0,
            fps_text: "25/1".into(),
            duration: 1.0,
            n: 25,
            audio: false,
            full_range: false, bars: None, full_w: 0,
        }
    }

    fn analysis(h: usize) -> Analysis {
        Analysis {
            info: info(h),
            path: vec![],
            runs: vec![],
            reference: vec![],
            auto_adjust: vec![],
            edits: vec![],
            auto_repair: vec![],
            refined: false,
            repair_slips: true,
            frame_fixes: BTreeMap::new(),
            keep: vec![],
            cadence: Cadence::default(),
        }
    }

    /// Frame line `px` rows from the top of a 1000-row frame, as an analysis row.
    fn line(px: usize) -> i32 {
        (px * AH / 1000) as i32
    }

    #[test]
    fn crop_hides_a_frame_line_at_the_top_and_respects_the_limit() {
        let mut an = analysis(1000);
        an.reference.push(30); // about 56 px from the top
        let c = an.crop(true, 0.10, 0.10);
        // the line plus the 2 % margin
        assert!((70..=80).contains(&c.top), "top = {}", c.top);
        assert_eq!(c.top % 2, 0);
        assert_eq!(c.bottom, 0);
    }

    #[test]
    fn crop_never_cuts_more_than_the_share_of_each_side() {
        let mut an = analysis(1000);
        an.reference.push(line(90)); // would need 90 + 20 rows
        assert_eq!(an.crop(true, 0.10, 0.10).top, 100);
        assert_eq!(an.crop(true, 0.20, 0.10).top, 110);
        // a small cap that the line is outside of: nothing to hide within the limit
        assert_eq!(an.crop(true, 0.05, 0.10).top, 0);
        let mut an = analysis(1000);
        an.reference.push(line(990)); // 10 rows from the bottom, would need 10 + 20 rows
        assert_eq!(an.crop(true, 0.10, 0.10), Crop { top: 0, bottom: 32 });
        assert_eq!(an.crop(true, 0.10, 0.015), Crop { top: 0, bottom: 14 });
    }

    #[test]
    fn the_report_shows_how_much_of_the_crop_comes_from_leftover_slips() {
        let mut an = analysis(1000);
        an.reference.push(30); // the normal gate line, about 56 px from the top
        an.path = vec![line(70); 10]; // an unrepaired run, deeper in the picture
        an.runs = vec![Run { start: 0, end: 10, confidence: 0.9, position: line(70), repair: false, p: Some(0.9), manual: false, splice: None, note: String::new(), p_after: None }];
        an.edits = vec![RunEdit::default()];
        an.auto_repair = vec![false];
        an.keep = vec![false; 10];
        let c = an.crop(true, 0.10, 0.10);
        let g = an.crop_gate(true, 0.10, 0.10);
        assert!((70..=80).contains(&g.top), "gate = {}", g.top);
        assert!(c.top > g.top, "crop {} gate {}", c.top, g.top);
        // nearly the whole cut comes from the leftover slip
        assert!(c.top - g.top >= 10, "crop {} gate {}", c.top, g.top);
    }

    #[test]
    fn a_zero_share_never_cuts_that_side() {
        let mut an = analysis(1000);
        an.reference.push(0); // the frame line exactly at the top edge
        assert_eq!(an.crop(true, 0.0, 0.10).top, 0);
        assert!(an.crop(true, 0.10, 0.10).top > 0);
        let mut an = analysis(1000);
        an.reference.push(line(995));
        assert_eq!(an.crop(true, 0.10, 0.0), Crop::default());
        assert_eq!(an.crop(true, 0.0, 0.0), Crop::default());
    }

    #[test]
    fn crop_is_off_without_auto() {
        let mut an = analysis(1000);
        an.reference.push(30);
        assert_eq!(an.crop(false, 0.10, 0.10), Crop::default());
    }

    #[test]
    fn output_filter_cuts_the_sides_in_proportion_and_restores_the_size() {
        assert_eq!(output_filter(1440, 1080, 1080, 0, true, 1), None);
        // 1034 / 1080 of the width: 1378.67 -> 1378 (even), centred
        assert_eq!(output_filter(1440, 1080, 1034, 0, true, 1).as_deref(), Some("crop=1378:1034:31:0,scale=1440:1080:flags=lanczos,setsar=1"));
        assert_eq!(output_filter(1920, 1080, 876, 0, true, 1).as_deref(), Some("crop=1556:876:182:0,scale=1920:1080:flags=lanczos,setsar=1"));
        assert_eq!(output_filter(1440, 1080, 1034, 0, false, 1), None);
    }

    #[test]
    fn output_filter_cuts_the_stabilization_border_from_the_sides() {
        // 2 % border: 22 rows from the top and the bottom, 28 columns from both sides
        assert_eq!(output_filter(1440, 1080, 1036, 28, false, 1).as_deref(), Some("crop=1384:1036:28:0"));
        // in proportion the sides lose 30 columns each, which covers the border
        assert_eq!(output_filter(1440, 1080, 1036, 28, true, 1).as_deref(), Some("crop=1380:1036:30:0,scale=1440:1080:flags=lanczos,setsar=1"));
        // the proportional cut is never narrower than the border
        assert_eq!(output_filter(1440, 1080, 1078, 28, true, 1).as_deref(), Some("crop=1384:1078:28:0,scale=1440:1080:flags=lanczos,setsar=1"));
        // a 2x upscale: one scale step, even sizes
        assert_eq!(output_filter(1440, 1080, 1034, 0, true, 2).as_deref(), Some("crop=1378:1034:31:0,scale=2880:2160:flags=lanczos,setsar=1"));
        assert_eq!(output_filter(1440, 1080, 1036, 28, false, 2).as_deref(), Some("crop=1384:1036:28:0,scale=2768:2072:flags=lanczos,setsar=1"));
    }

    fn run(start: usize, end: usize, position: i32, confidence: f32, repair: bool, p: Option<f32>) -> Run {
        Run { start, end, confidence, position, repair, p, manual: false, splice: None, note: String::new(), p_after: None }
    }

    /// A 1000-row film: the frame line normally at row 18 (of 540) near the top; frames 10..20 are
    /// an edge run at row `line` (rows `before` just in front of it), and frames 30..35 a deeper
    /// leftover that makes the crop cut 100 rows (the 10 % limit) in any case.
    fn edge_film(line: i32, before: i32) -> Analysis {
        let mut an = analysis(1000);
        an.path = (0..60).map(|k| match k {
            0..10 => before,
            10..20 => line,
            30..35 => 50,
            _ => 18,
        }).collect();
        an.runs = vec![run(10, 20, line, 0.8, true, None), run(30, 35, 50, 0.9, false, None)];
        an.reference = vec![9, 9];
        an.auto_adjust = vec![0; 60];
        an.edits = an.runs.iter().map(RunEdit::for_run).collect();
        an.auto_repair = vec![true, false];
        an.keep = vec![false; 60];
        an
    }

    #[test]
    fn rolling_moves_the_bottom_rows_to_the_top() {
        let img: Vec<u8> = (0..12).collect(); // 4 rows of 3
        assert_eq!(roll_rows(&img, 3, 1), vec![9, 10, 11, 0, 1, 2, 3, 4, 5, 6, 7, 8]);
        assert_eq!(roll_rows(&img, 3, 4), img);
        assert_eq!(roll_rows(&img, 3, 0), img);
        let mut x: Vec<u8> = (0..6).collect(); // 6 rows of 1
        fill_edges(&mut x, 1, 2);
        assert_eq!(x, vec![2, 2, 2, 3, 3, 3]);
    }

    #[test]
    fn a_frame_line_that_drifts_past_the_edge_is_left_to_the_crop() {
        let mut an = edge_film(22, 18);
        assert_eq!(an.crop(true, 0.10, 0.10).top, 100);
        let wide_crop = RepairSettings { max_crop_top_share: 0.10, max_crop_bottom_share: 0.10, ..RepairSettings::default() };
        assert_eq!(an.leave_to_crop(&wide_crop, &[]), 1);
        assert!(!an.runs[0].repair && !an.auto_repair[0]);
        assert!(an.runs[0].note.starts_with("left to the crop"));
        // the crop does not grow: the line is inside the cut
        assert_eq!(an.crop(true, 0.10, 0.10).top, 100);
    }

    #[test]
    fn a_run_the_classifier_rejected_does_not_set_the_crop() {
        let mut an = edge_film(22, 18);
        an.runs[0].repair = true;
        // the deeper leftover: the tracker is sure, the classifier sees no slip
        an.runs[1].p = Some(0.05);
        assert!(an.crop(true, 0.10, 0.10).top < 50);
        // ...nor one it is unsure of
        an.runs[1].p = Some(0.45);
        assert!(an.crop(true, 0.10, 0.10).top < 50);
        // ...and when the classifier still sees one, it does
        an.runs[1].p = Some(0.6);
        assert_eq!(an.crop(true, 0.10, 0.10).top, 100);
        // ...unless the self-check found the line to be an edge in the picture
        an.runs[1].p_after = Some(0.7);
        assert!(an.crop(true, 0.10, 0.10).top < 50);
    }

    #[test]
    fn the_self_check_rejects_picture_edges_but_keeps_real_slips() {
        // a bus window in the reference film: the seam is still visible after the roll
        assert!(self_check_rejects(0.60, 0.75, 105, 0.5));
        // a long run in a transfer without slips: weak evidence before, still a seam after
        assert!(self_check_rejects(0.53, 0.49, 815, 0.5));
        // a clear opinion that hardly changes after the roll: not a repair (the margin trades
        // this case, a real slip the classifier is wrong about, for the false repairs at 01:33
        // and 24:27 where after stayed at 0.86 / 0.62)
        assert!(self_check_rejects(1.00, 0.90, 130, 0.5));
        // verified slips: clearly a slip before, or clearly normal after the roll
        assert!(!self_check_rejects(0.91, 0.30, 54, 0.5));
        assert!(!self_check_rejects(0.88, 0.01, 113, 0.5));
        // short runs are left to the classifier alone
        assert!(!self_check_rejects(0.60, 0.40, 10, 0.5));
    }

    #[test]
    fn the_seam_check_measures_the_row_step() {
        // 8 rows x 2 px grey picture: a step of 40 levels at row 4
        let row = 2;
        let mut img = vec![100u8; 8 * row * 3];
        for y in 4..8 {
            for x in 0..row * 3 {
                img[y * row * 3 + x] = 140;
            }
        }
        assert!((seam_strength(&img, row * 3, 1) - 40.0).abs() < 0.01);
        assert!((seam_at(&img, row * 3, 4, 1) - 40.0).abs() < 0.01);
        assert_eq!(seam_at(&img, row * 3, 1, 1), 0.0);
        // with no step at all there is no seam
        assert_eq!(seam_strength(&vec![100u8; 8 * row * 3], row * 3, 1), 0.0);
    }

    #[test]
    fn a_seam_that_stays_after_the_roll_is_recognised() {
        // the line went to the edge: the strongest step fell to a quarter
        let mut fixed = vec![(40.0, 10.0), (36.0, 8.0), (44.0, 12.0)];
        let (ratio, b, a) = seam_residual(&mut fixed).unwrap();
        assert!((ratio - 0.25).abs() < 0.01 && b == 40.0 && a == 10.0);
        assert!(ratio < SEAM_KEEP);
        // an edge in the picture: the step stayed
        let mut kept = vec![(40.0, 38.0), (36.0, 36.0), (44.0, 40.0)];
        let (ratio, _, _) = seam_residual(&mut kept).unwrap();
        assert!(ratio >= SEAM_KEEP);
        // nothing measurable
        assert!(seam_residual(&mut []).is_none());
    }

    #[test]
    fn a_slip_near_the_edge_is_still_repaired() {
        // the frame line jumps from the edge into the picture
        let mut an = edge_film(22, 2);
        an.path[20..30].iter_mut().for_each(|p| *p = 2);
        assert_eq!(an.leave_to_crop(&RepairSettings::default(), &[]), 0);
        assert!(an.runs[0].repair);
    }

    #[test]
    fn edge_runs_are_repaired_when_the_crop_would_not_hide_them() {
        let a = RepairSettings::default();
        // the crop is off
        let mut an = edge_film(22, 18);
        assert_eq!(an.leave_to_crop(&RepairSettings { auto_crop: false, ..a.clone() }, &[]), 0);
        // the cut is smaller than the line (no deeper leftover: the crop would only hide the gate line)
        let mut an = edge_film(22, 18);
        an.runs[1].confidence = 0.1;
        an.runs[1].p = Some(0.0);
        assert_eq!(an.leave_to_crop(&a, &[]), 0);
        // the user ticked the run, or forced it, or the classifier judged it
        let mut an = edge_film(22, 18);
        an.runs[0].manual = true;
        assert_eq!(an.leave_to_crop(&a, &[]), 0);
        let mut an = edge_film(22, 18);
        assert_eq!(an.leave_to_crop(&a, &[(12, 14)]), 0);
        let mut an = edge_film(22, 18);
        an.runs[0].p = Some(0.9);
        assert_eq!(an.leave_to_crop(&a, &[]), 0);
    }

    #[test]
    fn the_copies_of_a_film_frame_share_one_job() {
        let mut an = analysis(1000);
        an.path = vec![0, 0, 270, 270, 0, 0];
        an.runs = vec![Run { start: 2, end: 4, confidence: 0.9, position: 270, repair: true, p: None, manual: false, splice: None, note: String::new(), p_after: None }];
        an.reference = vec![0];
        an.auto_adjust = vec![0; 6];
        an.edits = vec![RunEdit { start: 2, end: 4, ..Default::default() }];
        an.auto_repair = vec![true];
        // frame 3 repeats frame 2; the classifier left frame 2 alone but not its copy
        an.keep = vec![false, false, true, false, false, false];
        an.cadence = Cadence { repeat: vec![false, true, false, true, false, false], drop: vec![false; 6], ratio: Some((2, 3)), jumps: 0 };
        let film = an.film(true);
        assert_eq!(film.first, vec![0, 2, 4, 5]);
        let jobs = an.film_jobs(true, &film);
        assert_eq!(jobs.len(), 4);
        assert_eq!(jobs[1].shift, 500);
        assert!(!jobs[0].changes() && !jobs[2].changes());
        // the user placed the seam of frame 2 by hand: that copy decides
        an.edits[0].frame_offsets.insert(2, -100);
        assert_eq!(an.film_jobs(true, &film)[1].shift, 400);
        // a splice replacement counts film frames
        an.edits[0].frame_offsets.clear();
        an.runs[0].splice = Some(1);
        assert_eq!(an.film_jobs(true, &film)[1].replace, Some(-1));
        // without the cadence every video frame is its own film frame
        assert_eq!(an.film(false).len(), 6);
    }

    #[test]
    fn out_h_is_even_and_at_least_two() {
        let an = analysis(1001);
        assert_eq!(an.out_h(Crop { top: 0, bottom: 0 }), 1000);
        assert_eq!(an.out_h(Crop { top: 10, bottom: 20 }), 970);
        assert_eq!(an.out_h(Crop { top: 1001, bottom: 0 }), 2);
    }

    #[test]
    fn cut_removes_the_top_rows() {
        let w = 2;
        let row = w * 3;
        let frame: Vec<u8> = (0..row * 3).map(|v| v as u8).collect();
        let out = cut(&frame, w, 1, 2);
        assert_eq!(out.len(), row * 2);
        assert_eq!(out, frame[row..row * 3].to_vec());
    }

    #[test]
    fn cut_clamps_to_the_frame() {
        let w = 1;
        let row = 3;
        let frame = vec![1u8; row * 2];
        assert!(cut(&frame, w, 5, 1).is_empty());
        assert_eq!(cut(&frame, w, 1, 10).len(), row);
    }

    #[test]
    fn stem_and_suffix_build_the_output_name() {
        let s = stem("C:\\films\\My film.mp4");
        assert_eq!(with_suffix(&s, "_repaired.mp4"), "C:\\films\\My film_repaired.mp4");
    }

    #[test]
    fn output_path_uses_the_chosen_folder() {
        assert_eq!(output_path("C:\\films\\My film.mp4", None, "_repaired.mp4"), "C:\\films\\My film_repaired.mp4");
        assert_eq!(output_path("C:\\films\\My film.mp4", Some(""), "_repaired.mp4"), "C:\\films\\My film_repaired.mp4");
        assert_eq!(output_path("C:\\films\\My film.mp4", Some("D:\\out"), "_repaired.mp4"), "D:\\out\\My film_repaired.mp4");
    }

}

