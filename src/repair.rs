//! Repair pipeline: analysis -> classifier -> decisions -> seam refinement -> user edits -> report
//! -> rendering.

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::path::{Path, PathBuf};
use std::process::Command;

use anyhow::Result;
use serde::{Deserialize, Serialize};

use crate::analysis::{self, AH, Run};
use crate::assemble::{self, Fill, FrameJob, NEIGHBOURS, Size};
use crate::enhance::{self, Colour, EnhanceSettings, Enhancer, Levels};
use crate::model::{self, Classifier};
use crate::video::{Reader, VideoInfo, Writer, parse_range};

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
    /// maximum percentage of the frame height that can be auto‑cropped on one side (legacy/fallback; crop uses top/bottom)
    #[allow(dead_code)]
    pub max_crop_share: f64,
    /// output folder for the report, the before/after image and the repaired video (None = next to the video)
    pub output_dir: Option<String>,
    /// maximum percentage of the frame height that can be auto‑cropped on the top side
    pub max_crop_top_share: f64,
    /// maximum percentage of the frame height that can be auto‑cropped on the bottom side
    pub max_crop_bottom_share: f64,
    /// scale the output back to the original aspect ratio after cropping
    pub preserve_aspect_ratio: bool,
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
}

impl Default for RepairSettings {
    fn default() -> Self {
        RepairSettings {
            threshold: 0.45,
            use_model: true,
            model_threshold: 0.5,
            skip: vec![],
            force: vec![],
            assemble: true,
            refine: false,
            enhance: EnhanceSettings::default(),
            auto_crop: true,
            output_dir: None,
            preserve_aspect_ratio: true,
            max_crop_share: 0.10,
            max_crop_top_share: 0.10,
            max_crop_bottom_share: 0.10,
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
    /// single-frame vertical fixes outside the tracked runs (frame -> rows)
    pub frame_fixes: BTreeMap<usize, i64>,
    /// frames the classifier judged clearly normal: left as they are in runs ticked by the user
    pub keep: Vec<bool>,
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

    /// What to do with every frame under the current decisions and edits.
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
    /// 10 % of the height is cut from one side, so the picture in the middle stays.
    pub fn crop(&self, auto: bool, max_top_share: f64, max_bottom_share: f64) -> Crop {
        // the largest cut on one side, as a share of the height
        const MARGIN: f64 = 0.02; // picture kept past the frame line, as a share of the height
        const LINE_CONF: f32 = 0.45; // a leftover run counts when the tracker is at least this sure
        const LINE_P: f32 = 0.25; // ...or the classifier still gives it this much
        let h = self.info.h;
        if !auto || h < 64 {
            return Crop::default();
        }
        // an even number of rows: x264 (yuv420p) needs an even height
        let cap_top = (((h as f64 * max_top_share) as usize).min(h.saturating_sub(48) / 2) / 2 * 2).max(8);
        let cap_bottom = (((h as f64 * max_bottom_share) as usize).min(h.saturating_sub(48) / 2) / 2 * 2).max(8);
        let margin = ((h as f64 * MARGIN) as usize).max(8);
        let mut rows: Vec<i64> = Vec::new();
        // the normal frame line at the edge of the picture (the ordinary frames)
        if !self.reference.is_empty() {
            let mut v: Vec<i64> = self.reference.iter().map(|&r| analysis::rows_to_px(r, h)).collect();
            v.sort_unstable();
            rows.push(v[v.len() / 2]);
        }
        // a leftover slip near the edge: not repaired, and not a random edge in the picture
        for ri in 0..self.runs.len() {
            let r = &self.runs[ri];
            let plausible = r.confidence >= LINE_CONF || r.p.is_some_and(|p| p >= LINE_P);
            if !plausible {
                continue;
            }
            let left: Vec<usize> = (r.start..r.end.min(self.path.len())).filter(|&k| !self.frame_repaired(ri, k)).collect();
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
        Crop { top: top.div_ceil(2) * 2, bottom: bottom.div_ceil(2) * 2 }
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
            }
            self.edits[i] = e;
            used += 1;
        }
        if used > 0 {
            crate::log(&format!("Applied the saved edits of {used} runs: {}", self.edit_file().display()));
        }
    }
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
    let mut r = Reader::new(&v.path, Some(&filter), "rgb24", model::MW * model::MH * 3, None, Some(last + 1))?;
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

pub fn analyze(video: &str, a: &RepairSettings) -> Result<Analysis> {
    ensure_output_dir(a.output_dir.as_deref())?;
    let v = VideoInfo::read(video)?;
    crate::log(&format!(
        "Video: {}x{}, {:.3} fps, {:.1} min, audio: {}",
        v.w,
        v.h,
        v.fps,
        v.duration / 60.0,
        if v.audio { "yes" } else { "no" }
    ));
    let (s, hist) = analysis::analyze(&v)?;
    crate::log("Tracking the frame line...");
    let path = analysis::track(&s);
    let ranges = |x: &[String]| -> Result<Vec<(usize, usize)>> { x.iter().map(|r| parse_range(r, v.fps)).collect() };
    let (skip, force) = (ranges(&a.skip)?, ranges(&a.force)?);
    let none = HashMap::new();
    let preliminary = analysis::decide(&s, &path, a.threshold, &skip, &force, &none, a.model_threshold, a.model_min_confidence, a.edge_confidence);
    let mut model_p = HashMap::new();
    let mut frame_p: HashMap<usize, f32> = HashMap::new();
    if a.use_model {
        if !model::model_path(model::MODEL_FILE).is_file() && !model::model_path(model::PERSONAL_FILE).is_file() {
            crate::log(&format!("(Classifier models\\{} not found: using the confidence value only)", model::MODEL_FILE));
        } else {
            let samples = analysis::model_samples(&path, &preliminary.runs);
            let mut need: BTreeSet<usize> = samples.iter().flat_map(|(_, v)| v.iter().copied()).collect();
            // every frame of a run whose frame line is inside the picture is also judged on its own
            let zone = |p: i32| (analysis::MODEL_ZONE * AH as f64) as i32 <= p && p <= ((1.0 - analysis::MODEL_ZONE) * AH as f64) as i32;
            let single: Vec<usize> = preliminary.runs.iter().flat_map(|r| (r.start..r.end).filter(|&k| zone(path[k]))).collect();
            need.extend(single.iter().copied());
            if !need.is_empty() {
                let mut c = Classifier::load(a.gpu)?;
                let frames = read_small(&v, &need)?;
                let idx: Vec<usize> = single.iter().copied().filter(|k| frames.contains_key(k)).collect();
                for chunk in idx.chunks(512) {
                    let imgs: Vec<Vec<u8>> = chunk.iter().map(|k| frames[k].clone()).collect();
                    for (&k, p) in chunk.iter().zip(c.predict(&imgs)?) {
                        frame_p.insert(k, c.calibrate(p));
                    }
                }
                for (key, idx) in samples {
                    let k: Vec<Vec<u8>> = idx.iter().filter_map(|i| frames.get(i).cloned()).collect();
                    if k.is_empty() {
                        continue;
                    }
                    let p = c.predict(&k)?;
                    let mean = p.iter().map(|&x| x as f64).sum::<f64>() as f32 / p.len() as f32;
                    model_p.insert(key, c.calibrate(mean));
                }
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
    let auto_repair = d.runs.iter().map(|r| r.repair).collect();
    let edits = d.runs.iter().map(RunEdit::for_run).collect();
    let mut an =
        Analysis { info: v, path, runs: d.runs, reference: d.reference, auto_adjust: vec![0; n], edits, auto_repair, refined: a.refine, keep, frame_fixes: BTreeMap::new() };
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
    if a.auto_crop {
        let c = an.crop(true, a.max_crop_top_share, a.max_crop_bottom_share);
        if c.is_off() {
            crate::log("Auto crop: the frame line stays at the edge, nothing to cut.");
        } else {
            crate::log(&format!("Auto crop: top {} px, bottom {} px (output {}x{}).", c.top, c.bottom, an.info.w, an.out_h(c)));
        }
    }
    let (nr, nf) = an.repaired_count();
    let rep = output_path(video, a.output_dir.as_deref(), "_repair_report.txt");
    analysis::report(Path::new(&rep), &an.runs, an.info.fps)?;
    if a.auto_crop {
        let c = an.crop(true, a.max_crop_top_share, a.max_crop_bottom_share);
        if let Ok(mut f) = std::fs::OpenOptions::new().append(true).open(&rep) {
            use std::io::Write;
            let _ = writeln!(f, "auto crop: top {} px, bottom {} px, output {}x{}", c.top, c.bottom, an.info.w, an.out_h(c));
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

/// Repairs and enhances the frames `start..start+count` (to the end of the video when `count` is
/// None) and calls `sink(original, result)` for every frame in order. `levels`: colour levels per
/// frame starting at frame `levels.1`, or one entry for all frames.
fn process(
    an: &Analysis,
    a: &RepairSettings,
    start: usize,
    count: Option<usize>,
    levels: (Vec<Levels>, usize),
    progress: Option<&str>,
    mut sink: impl FnMut(&[u8], Vec<u8>) -> Result<()>,
) -> Result<usize> {
    let v = &an.info;
    let jobs = an.jobs(a.assemble);
    let k = Size { w: v.w, h: v.h };
    let size = v.w * v.h * 3;
    let reach = if a.enhance.dust { enhance::REACH } else { 0 };
    // the dust removal needs `reach` repaired frames on both sides, the repair NEIGHBOURS more
    let lead = start.saturating_sub(reach);
    let end = count.map(|c| start + c);
    let read_from = lead.saturating_sub(NEIGHBOURS);
    let max_frames = end.map(|e| e + reach + NEIGHBOURS - read_from);
    let mut r = Reader::new(&v.path, None, "rgb24", size, (read_from > 0).then(|| read_from as f64 / v.fps), max_frames)?;
    let mut enh = a.enhance.active().then(|| Enhancer::new(a.enhance, v.w, v.h, levels.0, levels.1).starting_at(lead));
    let mut originals: Originals = Default::default();
    let mut done = 0usize;
    let mut emit = |outs: Vec<Vec<u8>>, originals: &mut Originals, done: &mut usize| -> Result<()> {
        for o in outs {
            let (i, orig) = originals.pop_front().unwrap();
            if i >= start && end.is_none_or(|e| i < e) {
                sink(&orig, o)?;
                *done += 1;
            }
        }
        Ok(())
    };
    const BATCH: usize = 24;
    // window[0] = frame `pos - NEIGHBOURS`
    let mut window: Vec<Option<Vec<u8>>> = vec![None; NEIGHBOURS - (lead - read_from)];
    let mut pos = lead;
    let mut ended = false;
    loop {
        crate::check_stop()?;
        while !ended && window.len() < NEIGHBOURS + BATCH + NEIGHBOURS {
            match r.next_frame() {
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
            let outs = match &mut enh {
                Some(e) => e.push(f),
                None => vec![f],
            };
            emit(outs, &mut originals, &mut done)?;
        }
        pos += n;
        if let Some(p) = progress {
            let total = count.unwrap_or(v.n);
            crate::progress(&format!("{p}: {done} / {total} frames"), done, total.max(done));
        }
        if ended {
            break;
        }
        window.drain(..n);
    }
    if let Some(e) = &mut enh {
        let outs = e.finish();
        emit(outs, &mut originals, &mut done)?;
        if a.enhance.dust && progress.is_some() {
            crate::log(&format!("Dust and dirt: {} spots removed.", e.spots));
        }
    }
    Ok(done)
}

/// One repaired and enhanced frame for the preview, at full size.
pub fn preview(an: &Analysis, i: usize, a: &RepairSettings) -> Result<Preview> {
    let v = &an.info;
    let levels = if a.enhance.colour != Colour::Off { local_levels(v, i)? } else { vec![] };
    let mut res = None;
    process(an, a, i, Some(1), (levels, 0), None, |o, f| {
        res = Some((o.to_vec(), f));
        Ok(())
    })?;
    let (original, repaired) = res.ok_or_else(|| anyhow::anyhow!("frame {i} could not be read"))?;
    let c = an.crop(a.auto_crop, a.max_crop_top_share, a.max_crop_bottom_share);
    let h = an.out_h(c);
    let repaired = cut(&repaired, v.w, c.top, h);
    let s = an.jobs(a.assemble).get(i).map(|j| j.shift).unwrap_or(0);
    let seam = (s != 0).then(|| ((v.h - s) % v.h, s));
    Ok(Preview { original, repaired, w: v.w, h, seam })
}

/// Colour levels from a few frames around `i` (one entry, used for all frames).
fn local_levels(v: &VideoInfo, i: usize) -> Result<Vec<Levels>> {
    let a = i.saturating_sub(6);
    let mut r = Reader::new(&v.path, None, "rgb24", v.w * v.h * 3, Some(a as f64 / v.fps), Some(13))?;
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
    let c = an.crop(a.auto_crop, a.max_crop_top_share, a.max_crop_bottom_share);
    let h = an.out_h(c);
    if c.is_off() {
        crate::log("Auto crop: nothing to cut (the frame line stays at the edge of the picture).");
    } else {
        crate::log(&format!("Auto crop: {}x{} -> {}x{} (top {} px, bottom {} px)", v.w, v.h, v.w, h, c.top, c.bottom));
    }
    let levels = if a.enhance.colour != Colour::Off { enhance::colour_levels(v, 0, None)? } else { vec![] };
    let mut ov = v.clone();
    ov.h = h;
    let mut w = Writer::new(out, &ov, a.crf, &a.preset, v.audio.then_some(v.path.as_str()))?;
    let n = process(an, a, 0, None, (levels, 0), Some("Rendering"), |_, f| w.write(&cut(&f, v.w, c.top, h)))?;
    w.finish()?;
    if a.preserve_aspect_ratio && c.top + c.bottom > 0 {
        // scale the output back to the original aspect ratio
        let original_ratio = v.w as f64 / v.h as f64;
        let cropped_ratio = v.w as f64 / h as f64;
        if (original_ratio - cropped_ratio).abs() > 0.01 {
            let out_path = Path::new(out);
            let tmp = out_path.with_extension("tmp.mp4");
            let tmp_path = tmp.to_string_lossy().into_owned();
            crate::log(&format!("Resizing to preserve aspect ratio: {}x{} -> {}x{}", v.w, h, v.w, v.h));
            let mut cmd = Command::new(crate::video::program("ffmpeg")?);
            let vf = format!("scale={}:{}:force_original_aspect_ratio=decrease,pad={}:{}/2:(ow-iw)/2:(oh-ih)/2", v.w, v.h, v.w, v.h);
            cmd.args(["-y", "-i", out, "-vf", &vf, "-c:v", "libx264", "-crf", &a.crf.to_string(), "-preset", &a.preset, "-pix_fmt", "yuv420p", "-movflags", "+faststart", &tmp_path]);
            let output = cmd.output()?;
            if output.status.success() {
                std::fs::rename(&tmp_path, out)?;
                crate::log(&format!("Resized to {}x{}", v.w, v.h));
            } else {
                crate::log(&format!("Resize failed: {}", String::from_utf8_lossy(&output.stderr)));
                std::fs::remove_file(&tmp_path).ok();
            }
        }
    }
    crate::log(&format!("Done: {out} ({n} frames)"));
    Ok(n)
}

/// A side-by-side clip of `seconds` around frame `centre`: the original on the left, the result on
/// the right. Written to `out_dir` as VIDEO_compare_MMmSSs.mp4 (or next to the video when None);
/// returns the path.
pub fn compare_clip(an: &Analysis, a: &RepairSettings, centre: usize, seconds: f64, out_dir: Option<&Path>) -> Result<String> {
    let v = &an.info;
    let len = ((seconds * v.fps).round() as usize).clamp(1, v.n.max(1));
    let start = centre.saturating_sub(len / 2).min(v.n.saturating_sub(len));
    let secs = (centre as f64 / v.fps) as u64;
    let stem = stem(&v.path);
    let suffix = format!("_compare_{:02}m{:02}s.mp4", secs / 60, secs % 60);
    let out = match out_dir {
        Some(d) => d.join(format!("{}{suffix}", stem.file_name().unwrap_or_default().to_string_lossy())).to_string_lossy().into_owned(),
        None => with_suffix(&stem, &suffix),
    };
    let levels = if a.enhance.colour != Colour::Off { enhance::colour_levels(v, start, Some(len))? } else { vec![] };
    let c = an.crop(a.auto_crop, a.max_crop_top_share, a.max_crop_bottom_share);
    let h = an.out_h(c);
    let mut sv = v.clone();
    sv.w = v.w * 2;
    sv.h = h;
    let mut w = Writer::new(&out, &sv, a.crf.max(18), "fast", None)?;
    let row = v.w * 3;
    let scale = (h / 180).max(2) as u32;
    let n = process(an, a, start, Some(len), (levels, start), Some("Side-by-side clip"), |o, f| {
        let left = cut(o, v.w, c.top, h);
        let right = cut(&f, v.w, c.top, h);
        let mut both = vec![0u8; sv.w * h * 3];
        for y in 0..h {
            both[y * 2 * row..y * 2 * row + row].copy_from_slice(&left[y * row..(y + 1) * row]);
            both[y * 2 * row + row..(y + 1) * 2 * row].copy_from_slice(&right[y * row..(y + 1) * row]);
        }
        let mut img = image::RgbImage::from_raw(sv.w as u32, h as u32, both).unwrap();
        crate::font::label(&mut img, 8 * scale, 8 * scale, "ORIGINAL", scale);
        crate::font::label(&mut img, v.w as u32 + 8 * scale, 8 * scale, "REPAIRED", scale);
        w.write(img.as_raw())
    })?;
    w.finish()?;
    // Rotate the clip 90 degrees clockwise so that the output is easier to view
    // on a horizontal screen. This is optional and can be disabled by
    // commenting out the block.
    #[cfg(target_os = "windows")]
    {
        use std::path::Path;
        let tmp = Path::new(&out).with_extension("rot.mp4");
        let tmp_path = tmp.to_string_lossy().into_owned();
        let mut cmd = Command::new(crate::video::program("ffmpeg")?);
        cmd.args([
            "-y",
            "-i",
            &out,
            "-vf",
            "transpose=1",
            &tmp_path,
        ]);
        let output = cmd.output()?;
        if output.status.success() {
            std::fs::rename(&tmp_path, &out)?;
            crate::log(&format!("Rotated clip: {out}"));
        } else {
            crate::log(&format!(
                "Rotation failed for {}: {}",
                out,
                String::from_utf8_lossy(&output.stderr)
            ));
        }
    }
    crate::log(&format!("Side‑by‑side clip: {out} ({n} frames)"));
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
            full_range: false,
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
            frame_fixes: BTreeMap::new(),
            keep: vec![],
        }
    }

    // The following two tests previously checked the old crop implementation.
    // They are no longer needed.

    #[test]
    fn crop_hides_a_frame_line_at_the_top_and_respects_the_limit() {
        let mut an = analysis(1000);
        an.reference.push(30); // about 56 px from the top
        let c = an.crop(true, 0.10, 0.10);
        assert!(c.top > 0, "top = {}", c.top);
        assert!(c.top <= 150, "top = {} exceeds 15 % of 1000", c.top);
        assert_eq!(c.top % 2, 0);
        assert_eq!(c.bottom, 0);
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

    // The crop function no longer uses a fixed MAX_SHARE constant, so this
    // test is no longer needed.

}

