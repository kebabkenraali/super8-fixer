//! The window (egui): video, settings, run table with repair decisions, run editor for manual
//! corrections, before/after preview, picture enhancement settings, repair and side-by-side clips in
//! a background thread, progress and log.

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::process::Command;
use std::sync::mpsc::{Receiver, channel};
use std::sync::{Arc, Mutex};

use anyhow::Result;
use eframe::egui::{self, Color32, RichText, TextureHandle};
use serde::{Deserialize, Serialize};

use crate::assemble::Fill;
use crate::repair::{self, Analysis, Preview, RepairSettings};
use crate::enhance::{Colour, EnhanceSettings};
use crate::stabilize::StabilizeSettings;
use crate::video::timestamp;

#[derive(Serialize, Deserialize, Clone)]
#[serde(default)]
struct Settings {
    video: String,
    threshold: f32,
    use_model: bool,
    /// repair frame-line slips
    #[serde(default = "default_on")]
    repair_slips: bool,
    model_threshold: f32,
    assemble: bool,
    refine: bool,
    dust: bool,
    dust_strength: f32,
    colour: Colour,
    /// temporal noise reduction
    #[serde(default)]
    denoise: bool,
    #[serde(default = "default_denoise_strength")]
    denoise_strength: f32,
    /// cut the top and bottom so a leftover frame line stays out of the picture
    #[serde(default = "default_on")]
    auto_crop: bool,
    /// folder for the report, the before/after image and the repaired video (empty = next to the video)
    #[serde(default)]
    output_dir: String,
    /// slip classifier model to use (empty = the shipped one, or a personal model if present)
    #[serde(default)]
    classifier: String,
    /// scale the output back to the original aspect ratio after cropping
    #[serde(default = "default_on")]
    preserve_aspect_ratio: bool,
    crf: u32,
    /// turn the side-by-side clip 90 degrees clockwise
    #[serde(default)]
    rotate_compare: bool,
    /// largest share of the height the auto crop cuts from the top / the bottom (0 = never)
    #[serde(default = "default_max_share")]
    max_crop_top_share: f64,
    #[serde(default = "default_max_share")]
    max_crop_bottom_share: f64,
    preset: String,
    gpu: bool,
    show_seam: bool,
    /// work on the real film frames (frames that only repeat the previous one are found)
    #[serde(default = "default_on")]
    cadence: bool,
    /// write the video at the film's own rate, without the repeated frames
    #[serde(default)]
    film_rate: bool,
    /// steady the picture: gate weave and camera shake
    #[serde(default)]
    stabilize: bool,
    #[serde(default = "default_smoothing")]
    stabilize_smoothing: f32,
    #[serde(default = "default_border")]
    stabilize_border: f32,
    /// length of the side-by-side clip in seconds; 0 = the whole video
    #[serde(default = "default_compare_seconds")]
    compare_seconds: f64,
    /// exposure flicker correction
    #[serde(default)]
    deflicker: bool,
    #[serde(default = "default_deflicker_strength")]
    deflicker_strength: f32,
    /// remove banding: long flat runs that end in a single-level step
    #[serde(default)]
    deband: bool,
    /// enlarge the written picture by this factor after the crop (1..=4)
    #[serde(default = "default_factor")]
    scale: usize,
    /// frames written for every film frame (1..=4); above 1 needs the RIFE model
    #[serde(default = "default_smooth")]
    smooth: usize,
}

impl Default for Settings {
    fn default() -> Self {
        let r = RepairSettings::default();
        let e = EnhanceSettings::default();
        Settings {
            video: String::new(),
            threshold: r.threshold,
            use_model: r.use_model,
            repair_slips: r.repair_slips,
            model_threshold: r.model_threshold,
            assemble: r.assemble,
            refine: r.refine,
            dust: e.dust,
            dust_strength: e.dust_strength,
            colour: e.colour,
            denoise: e.denoise,
            denoise_strength: e.denoise_strength,
            deflicker: e.deflicker,
            deflicker_strength: e.deflicker_strength,
            deband: e.deband,
            auto_crop: true,
            output_dir: String::new(),
            classifier: String::new(),
            preserve_aspect_ratio: true,
            crf: r.crf,
            max_crop_top_share: r.max_crop_top_share,
            max_crop_bottom_share: r.max_crop_bottom_share,
            rotate_compare: false,
            preset: r.preset,
            gpu: true,
            show_seam: true,
            cadence: r.cadence,
            film_rate: r.film_rate,
            stabilize: r.stabilize.on,
            stabilize_smoothing: r.stabilize.smoothing,
            stabilize_border: r.stabilize.border,
            compare_seconds: default_compare_seconds(),
            scale: r.scale,
            smooth: r.smooth,
        }
    }
}

fn default_on() -> bool {
    true
}
fn default_denoise_strength() -> f32 {
    1.0
}
fn default_deflicker_strength() -> f32 {
    1.0
}
fn default_factor() -> usize {
    RepairSettings::default().scale
}
fn default_smooth() -> usize {
    RepairSettings::default().smooth
}
fn default_smoothing() -> f32 {
    StabilizeSettings::default().smoothing
}
fn default_border() -> f32 {
    StabilizeSettings::default().border
}
fn default_compare_seconds() -> f64 {
    10.0
}

/// The lengths offered for the side-by-side video: seconds (0 = the whole video) and label.
const COMPARE_LENGTHS: [(f64, &str); 5] = [(10.0, "10 seconds"), (30.0, "30 seconds"), (60.0, "1 minute"), (300.0, "5 minutes"), (0.0, "Whole video")];

fn compare_label(seconds: f64) -> &'static str {
    COMPARE_LENGTHS.iter().find(|l| l.0 == seconds).map_or("10 seconds", |l| l.1)
}
fn default_max_share() -> f64 {
    RepairSettings::default().max_crop_top_share
}

fn settings_file() -> PathBuf {
    crate::video::app_dir().join("super8fixer_settings.json")
}

impl Settings {
    fn load() -> Settings {
        std::fs::read_to_string(settings_file()).ok().and_then(|t| serde_json::from_str(&t).ok()).unwrap_or_default()
    }
    fn save(&self) {
        if let Ok(t) = serde_json::to_string_pretty(self) {
            let _ = std::fs::write(settings_file(), t);
        }
    }
    /// Folder for the repaired video and the side-by-side clip: the chosen folder, or the folder
    /// of the video when none is chosen.
    fn output_base(&self, video: &str) -> PathBuf {
        if !self.output_dir.trim().is_empty() {
            PathBuf::from(self.output_dir.trim())
        } else {
            Path::new(video).parent().map(|p| p.to_path_buf()).unwrap_or_else(|| PathBuf::from("."))
        }
    }
    /// The chosen output folder, or None for "next to the video".
    fn chosen_output_dir(&self) -> Option<PathBuf> {
        (!self.output_dir.trim().is_empty()).then(|| PathBuf::from(self.output_dir.trim()))
    }
    // Returns the current settings as a `RepairSettings` instance for use in the repair logic.
    fn repair(&self) -> repair::RepairSettings {
        repair::RepairSettings {
            threshold: self.threshold,
            use_model: self.use_model,
            repair_slips: self.repair_slips,
            model_threshold: self.model_threshold,
            skip: vec![],
            force: vec![],
            assemble: self.assemble,
            refine: self.refine,
            enhance: EnhanceSettings { dust: self.dust, dust_strength: self.dust_strength, colour: self.colour, denoise: self.denoise, denoise_strength: self.denoise_strength, deflicker: self.deflicker, deflicker_strength: self.deflicker_strength, deband: self.deband },
            auto_crop: self.auto_crop,
            preserve_aspect_ratio: self.preserve_aspect_ratio,
            max_crop_top_share: self.max_crop_top_share,
            max_crop_bottom_share: self.max_crop_bottom_share,
            rotate_compare: self.rotate_compare,
            cadence: self.cadence,
            film_rate: self.film_rate,
            stabilize: StabilizeSettings { on: self.stabilize, smoothing: self.stabilize_smoothing, border: self.stabilize_border },
            output_dir: Some(self.output_dir.clone()),
            classifier: (!self.classifier.trim().is_empty()).then(|| self.classifier.trim().to_string()),
            crf: self.crf,
            preset: self.preset.clone(),
            gpu: self.gpu,
            show_seam: self.show_seam,
            scale: self.scale.clamp(1, 4),
            smooth: self.smooth.clamp(1, 4),
            ..repair::RepairSettings::default()
        }
    }
}

enum JobResult {
    Analysis(Box<Analysis>),
    Done(String),
    Error(String),
}

struct PreviewTextures {
    frame: usize,
    before: TextureHandle,
    after: TextureHandle,
}

#[derive(Clone, Copy, PartialEq)]
enum Show {
    All,
    Repaired,
    Skipped,
    Edited,
}

struct App {
    s: Settings,
    log: Arc<Mutex<Vec<String>>>,
    status: Arc<Mutex<(String, f32)>>,
    /// an ffmpeg download is running
    ffmpeg_downloading: Arc<AtomicBool>,
    job: Option<Receiver<JobResult>>,
    analysis: Option<Analysis>,
    selected: Option<usize>,
    frame: usize,
    preview: Option<PreviewTextures>,
    preview_job: Option<(usize, Receiver<Result<Preview, String>>)>,
    /// another preview was requested while one was running
    preview_again: bool,
    last_output: Option<String>,
    show: Show,
    /// seam tools also change the following frames of the run
    to_run_end: bool,
    /// test run (SUPER8FIXER_TEST=1): the analysis starts by itself
    test_start: bool,
}

pub fn run(video: Option<String>, need_ffmpeg: bool) -> Result<()> {
    let viewport = egui::ViewportBuilder::default()
        .with_title("Super8 Fixer")
        .with_inner_size([1400.0, 900.0])
        .with_min_inner_size([1000.0, 640.0])
        .with_drag_and_drop(true);
    let options = eframe::NativeOptions { viewport, ..Default::default() };
    eframe::run_native("super8fixer", options, Box::new(move |cc| Ok(Box::new(App::new(cc, video, need_ffmpeg)))))
        .map_err(|e| anyhow::anyhow!("{e}"))
}

const VIDEO_TYPES: &[&str] = &["mp4", "mkv", "avi", "mov", "m4v", "webm", "mpg", "ts"];

/// Downscales an RGB frame for display. `seam` is a dashed red row, `crop` two yellow rows
/// (the top and bottom that auto crop will cut).
fn display_image(rgb: &[u8], w: usize, h: usize, width: usize, seam: Option<usize>, crop: Option<(usize, usize)>) -> egui::ColorImage {
    let im = image::RgbImage::from_raw(w as u32, h as u32, rgb.to_vec()).unwrap();
    let k = (width as f64 / w as f64).min(1.0);
    let mut p = image::imageops::resize(&im, (w as f64 * k) as u32, (h as f64 * k) as u32, image::imageops::FilterType::Triangle);
    let mark = |p: &mut image::RgbImage, row: usize, colour: [u8; 3]| {
        if row >= h {
            return;
        }
        let y = ((row as f64 * k) as u32).min(p.height().saturating_sub(1));
        for x in 0..p.width() {
            if (x / 6) % 2 == 0 {
                p.put_pixel(x, y, image::Rgb(colour));
            }
        }
    };
    if let Some(row) = seam {
        mark(&mut p, row, [255, 40, 40]);
    }
    if let Some((top, bottom)) = crop {
        if top > 0 {
            mark(&mut p, top, [255, 210, 40]);
        }
        if bottom > 0 && h > bottom {
            mark(&mut p, h - bottom, [255, 210, 40]);
        }
    }
    egui::ColorImage::from_rgb([p.width() as usize, p.height() as usize], p.as_raw())
}

impl App {
    fn new(cc: &eframe::CreationContext, video: Option<String>, need_ffmpeg: bool) -> App {
        let log = Arc::new(Mutex::new(Vec::new()));
        let status = Arc::new(Mutex::new((String::from("Ready."), 0.0f32)));
        let (l, t, ctx) = (log.clone(), status.clone(), cc.egui_ctx.clone());
        crate::set_receiver(Box::new(move |m| {
            match m {
                crate::Message::Log(s) => {
                    let mut l = l.lock().unwrap();
                    l.push(s);
                    let n = l.len();
                    if n > 2000 {
                        l.drain(..n - 2000);
                    }
                }
                crate::Message::Status(s, i, n) => *t.lock().unwrap() = (s, i as f32 / n.max(1) as f32),
            }
            ctx.request_repaint();
        }));
        let mut s = Settings::load();
        if let Some(v) = video {
            s.video = v;
        }
        crate::log(&format!("Super8 Fixer {} - application folder {}", env!("CARGO_PKG_VERSION"), crate::video::app_dir().display()));
        let app = App {
            s,
            log,
            status,
            ffmpeg_downloading: Arc::new(AtomicBool::new(false)),
            job: None,
            analysis: None,
            selected: None,
            frame: 0,
            preview: None,
            preview_job: None,
            preview_again: false,
            last_output: None,
            show: Show::All,
            to_run_end: false,
            test_start: std::env::var_os("SUPER8FIXER_TEST").is_some(),
        };
        if need_ffmpeg {
            app.start_ffmpeg_download();
        }
        app
    }

    /// Checks the installed ffmpeg against the latest BtbN build and downloads it when missing or
    /// older. The script output is shown in the log.
    fn start_ffmpeg_download(&self) {
        if self.ffmpeg_downloading.swap(true, Ordering::Relaxed) {
            return;
        }
        let Some(script) = crate::video::ffmpeg_script() else {
            *self.status.lock().unwrap() = ("get-ffmpeg.ps1 was not found".into(), 0.0);
            self.ffmpeg_downloading.store(false, Ordering::Relaxed);
            return;
        };
        let dir = crate::video::app_dir();
        let status = self.status.clone();
        let downloading = self.ffmpeg_downloading.clone();
        *self.status.lock().unwrap() = ("Checking the ffmpeg version...".into(), 0.0);
        std::thread::spawn(move || {
            let local = crate::video::ffmpeg_build_date();
            let latest = crate::video::latest_ffmpeg_build_date();
            let mut force = false;
            match (local, latest) {
                (Some(l), Some(r)) if l >= r => {
                    crate::log(&format!("ffmpeg is up to date (build {l}, latest {r})."));
                    *status.lock().unwrap() = ("ffmpeg is up to date.".into(), 1.0);
                    downloading.store(false, Ordering::Relaxed);
                    return;
                }
                (Some(l), Some(r)) => {
                    crate::log(&format!("A newer ffmpeg is available (build {l} -> {r}); updating..."));
                    force = true;
                }
                (Some(l), None) => {
                    crate::log(&format!("ffmpeg is installed (build {l}); the latest version could not be checked."));
                    *status.lock().unwrap() = ("ffmpeg is installed; update check failed.".into(), 0.5);
                    downloading.store(false, Ordering::Relaxed);
                    return;
                }
                (None, Some(r)) => crate::log(&format!("ffmpeg is missing; downloading the latest build ({r}).")),
                (None, None) => crate::log("ffmpeg is missing; downloading the latest build."),
            }
            *status.lock().unwrap() = ("Downloading ffmpeg (latest build)...".into(), 0.0);
            let mut cmd = Command::new("powershell");
            cmd.args(["-NoProfile", "-ExecutionPolicy", "Bypass", "-File"]).arg(&script).arg(&dir);
            if force {
                cmd.arg("-Force");
            }
            let output = cmd.current_dir(&dir).output();
            match output {
                Ok(o) => {
                    let mut text = String::from_utf8_lossy(&o.stdout).into_owned();
                    text.push_str(&String::from_utf8_lossy(&o.stderr));
                    for line in text.lines().map(str::trim).filter(|l| !l.is_empty()) {
                        crate::log(line);
                    }
                    if o.status.success() && crate::video::program("ffmpeg").is_ok() && crate::video::program("ffprobe").is_ok() {
                        crate::log("ffmpeg is ready.");
                        *status.lock().unwrap() = ("ffmpeg is ready.".into(), 1.0);
                    } else if !o.status.success() {
                        crate::log(&format!("ffmpeg download failed (exit code {:?}).", o.status.code()));
                        *status.lock().unwrap() = ("ffmpeg download failed. See the log.".into(), 0.0);
                    } else {
                        crate::log("ffmpeg download finished but ffmpeg.exe/ffprobe.exe were not found.");
                        *status.lock().unwrap() = ("ffmpeg files were not found after the download.".into(), 0.0);
                    }
                }
                Err(e) => {
                    crate::log(&format!("Could not start the ffmpeg download: {e}"));
                    *status.lock().unwrap() = (format!("Could not download ffmpeg: {e}"), 0.0);
                }
            }
            downloading.store(false, Ordering::Relaxed);
        });
    }

    fn start_job(&mut self, f: impl FnOnce() -> Result<JobResult> + Send + 'static) {
        crate::STOP.store(false, Ordering::Relaxed);
        let (tx, rx) = channel();
        std::thread::spawn(move || {
            let r = match std::panic::catch_unwind(std::panic::AssertUnwindSafe(f)) {
                Ok(Ok(t)) => t,
                Ok(Err(e)) => JobResult::Error(format!("{e:#}")),
                Err(_) => JobResult::Error("Unexpected error (panic).".into()),
            };
            let _ = tx.send(r);
        });
        self.job = Some(rx);
        self.s.save();
    }

    fn analyze(&mut self) {
        let video = self.s.video.clone();
        let a = self.s.repair();
        self.analysis = None;
        self.selected = None;
        self.preview = None;
        crate::log(&format!("- Analysis: {video}"));
        self.start_job(move || Ok(JobResult::Analysis(Box::new(repair::analyze(&video, &a)?))));
    }

    fn repair(&mut self) {
        let Some(an) = self.analysis.clone() else { return };
        let a = self.s.repair();
        let out_dir = self.s.output_base(&an.info.path);
        if let Err(e) = std::fs::create_dir_all(&out_dir) {
            crate::log(&format!("Cannot use the output folder {}: {e}", out_dir.display()));
            *self.status.lock().unwrap() = (format!("Cannot use the output folder: {e}"), 0.0);
            return;
        }
        let file_stem = Path::new(&an.info.path).file_stem().unwrap_or_default().to_string_lossy().into_owned();
        let video = an.info.path.clone();
        let _ = crate::analysis::report(&out_dir.join(format!("{file_stem}_repair_report.txt")), &an.runs, an.info.fps);
        let _ = an.save_edits();
        crate::log(&format!("- Repair: {video} -> {}", out_dir.display()));
        self.start_job(move || {
            let o = out_dir.join(format!("{file_stem}_repaired.mp4")).to_string_lossy().into_owned();
            repair::render(&an, &a, &o)?;
            Ok(JobResult::Done(o))
        });
    }

    /// A 10-second clip around the current frame: original and result side by side.
    fn compare_clip(&mut self) {
        let Some(an) = self.analysis.clone() else { return };
        let a = self.s.repair();
        // the frame shown in the preview
        let frame = self.frame.min(an.info.n.saturating_sub(1));
        let out_dir = self.s.chosen_output_dir();
        if let Some(d) = &out_dir {
            if let Err(e) = std::fs::create_dir_all(d) {
                crate::log(&format!("Cannot use the output folder {}: {e}", d.display()));
                *self.status.lock().unwrap() = (format!("Cannot use the output folder: {e}"), 0.0);
                return;
            }
        }
        let _ = an.save_edits();
        // a length that is not on the list (an edited settings file) counts as 10 seconds
        let seconds = COMPARE_LENGTHS.iter().find(|l| l.0 == self.s.compare_seconds).map_or(10.0, |l| l.0);
        let seconds = (seconds > 0.0).then_some(seconds);
        match seconds {
            Some(s) => crate::log(&format!("- Side-by-side clip of {s:.0} s at {}", timestamp(frame, an.info.fps))),
            None => crate::log("- Side-by-side video of the whole film"),
        }
        self.start_job(move || {
            let od = out_dir.as_deref();
            Ok(JobResult::Done(repair::compare_clip(&an, &a, frame, seconds, od)?))
        });
    }

    fn request_preview(&mut self, frame: usize) {
        let Some(an) = &self.analysis else { return };
        if self.preview_job.is_some() {
            self.preview_again = true;
            return;
        }
        let an = an.clone();
        let a = self.s.repair();
        let (tx, rx) = channel();
        std::thread::spawn(move || {
            let _ = tx.send(repair::preview(&an, frame, &a).map_err(|e| format!("{e:#}")));
        });
        self.preview_job = Some((frame, rx));
    }

    /// The user changed something in the analysis: save the edits and refresh the preview.
    fn edited(&mut self) {
        if let Some(an) = &self.analysis {
            if let Err(e) = an.save_edits() {
                crate::log(&format!("Saving the edits failed: {e}"));
            }
        }
        self.request_preview(self.frame);
    }

    fn handle_results(&mut self, ctx: &egui::Context) {
        if let Some(rx) = &self.job {
            if let Ok(t) = rx.try_recv() {
                self.job = None;
                match t {
                    JobResult::Analysis(a) => {
                        self.analysis = Some(*a);
                        *self.status.lock().unwrap() = ("Analysis done. Check the runs, then repair.".into(), 1.0);
                        let first = self.analysis.as_ref().and_then(|a| a.runs.iter().position(|r| r.repair));
                        if let Some(i) = first {
                            self.select(i);
                        }
                    }
                    JobResult::Done(p) => {
                        *self.status.lock().unwrap() = (format!("Done: {p}"), 1.0);
                        self.last_output = Some(p.clone());
                        // If the job produced a side‑by‑side clip, open it immediately.
                        if p.contains("_compare_") {
                            let _ = std::process::Command::new("explorer").arg(&p).spawn();
                        }
                    }
                    JobResult::Error(e) => {
                        crate::log(&format!("ERROR: {e}"));
                        *self.status.lock().unwrap() = (format!("Interrupted: {e}"), 0.0);
                    }
                }
            }
        }
        if let Some((frame, rx)) = &self.preview_job {
            if let Ok(r) = rx.try_recv() {
                let frame = *frame;
                self.preview_job = None;
                match r {
                    Ok(p) => {
                        let an = self.analysis.as_ref().unwrap();
                        let (w, h) = (an.info.w, an.info.h);
        let c = an.crop(self.s.auto_crop, self.s.max_crop_top_share, self.s.max_crop_bottom_share);
                        let (sb, sa) = match (self.s.show_seam, p.seam) {
                            (true, Some((b, a))) => (Some(b), (a >= c.top && a < c.top + p.h).then_some(a - c.top)),
                            _ => (None, None),
                        };
                        let crop = (!c.is_off()).then_some((c.top, c.bottom));
                        self.preview = Some(PreviewTextures {
                            frame,
                            before: ctx.load_texture("before", display_image(&p.original, w, h, 960, sb, crop), egui::TextureOptions::LINEAR),
                            after: ctx.load_texture("after", display_image(&p.repaired, p.w, p.h, 960, sa, None), egui::TextureOptions::LINEAR),
                        });
                    }
                    Err(e) => crate::log(&format!("Preview failed: {e}")),
                }
                if self.preview_again {
                    self.preview_again = false;
                    self.request_preview(self.frame);
                }
            }
        }
    }

    fn select(&mut self, i: usize) {
        self.selected = Some(i);
        if let Some(an) = &self.analysis {
            let r = &an.runs[i];
            self.frame = (r.start + r.end) / 2;
            self.request_preview(self.frame);
        }
    }

    fn settings_panel(&mut self, ui: &mut egui::Ui) {
        let busy = self.job.is_some();
        ui.heading("Repair");
        ui.add_enabled_ui(!busy, |ui| {
            ui.checkbox(&mut self.s.repair_slips, "Repair frame-line slips")
                .on_hover_text("Off for a film transferred without slips (the frame line never moves into the picture): no run is repaired unless you tick it, and only dust, colours, stabilization and the other picture steps are done. Takes effect on the next analysis.");
            ui.checkbox(&mut self.s.use_model, "Slip classifier (neural network)")
                .on_hover_text("Tells real slips from straight horizontal edges (horizons, window frames). models\\slip_classifier.onnx");
            ui.horizontal(|ui| {
                ui.label("Classifier threshold");
                ui.add(egui::DragValue::new(&mut self.s.model_threshold).range(0.05..=0.95).speed(0.01));
            });
            ui.horizontal(|ui| {
                ui.label("Confidence threshold");
                ui.add(egui::DragValue::new(&mut self.s.threshold).range(0.05..=1.2).speed(0.01))
                    .on_hover_text("Runs near the picture edge are decided by this (default 0.45)");
            });
            ui.checkbox(&mut self.s.assemble, "Rebuild frames from neighbours")
                .on_hover_text("The missing part is taken from the neighbouring frame that continues the picture best, so the seam does not show. Off: roll only.");
            ui.checkbox(&mut self.s.refine, "Automatic seam refinement (experimental)")
                .on_hover_text("Checks every repaired frame against the previous one and corrects the seam position when the tracker locked onto an edge in the picture. Takes effect on the next analysis.");
        });
        ui.separator();
        ui.heading("Picture");
        let picture = |s: &Settings| (s.dust, s.dust_strength, s.denoise, s.denoise_strength, s.colour, s.auto_crop, s.max_crop_top_share, s.max_crop_bottom_share, s.cadence);
        let before = picture(&self.s);
        ui.add_enabled_ui(!busy, |ui| {
            ui.checkbox(&mut self.s.dust, "Remove dust and dirt")
                .on_hover_text("Removes spots that are in one film frame only (dust, hairs, dirt). Moving objects are left alone.");
            ui.add_enabled_ui(self.s.dust, |ui| {
                ui.horizontal(|ui| {
                    ui.label("Sensitivity");
                    ui.add(egui::Slider::new(&mut self.s.dust_strength, 0.5..=2.0).step_by(0.1))
                        .on_hover_text("Higher also removes faint spots, lower only clear ones");
                });
            });
            ui.checkbox(&mut self.s.denoise, "Reduce grain and noise")
                .on_hover_text("Averages every pixel with the same place in the neighbouring film frames where they agree, so grain and video noise go down while moving things are left alone. A little grain is kept so that the picture still looks like film. Slower.");
            ui.add_enabled_ui(self.s.denoise, |ui| {
                ui.horizontal(|ui| {
                    ui.label("Strength");
                    ui.add(egui::Slider::new(&mut self.s.denoise_strength, 0.5..=2.0).step_by(0.1))
                        .on_hover_text("Higher removes more grain; very high can soften fine detail in motion");
                });
            });
            ui.horizontal(|ui| {
                ui.label("Colours");
                egui::ComboBox::from_id_salt("colour").selected_text(self.s.colour.label()).show_ui(ui, |ui| {
                    for c in Colour::ALL {
                        ui.selectable_value(&mut self.s.colour, c, c.label());
                    }
                })
                .response
                .on_hover_text("Natural: removes the colour cast of faded film and restores contrast. Vivid: stronger contrast and colours. Restore faded: tone curves per colour channel, also for a cast that changes with brightness (for example red shadows and green highlights); may tone down strongly coloured scenes.");
            });
             ui.checkbox(&mut self.s.auto_crop, "Auto crop top and bottom")
                 .on_hover_text("Cuts the top and the bottom so the gate line, and a leftover slip near the edge, stay out of the picture. A horizon does not set the cut. The sliders set the most that is cut from each side. The yellow lines in Before show the cut.");
             if self.s.auto_crop {
                 ui.horizontal(|ui| {
                     ui.label("Top, at most");
                     ui.add(egui::Slider::new(&mut self.s.max_crop_top_share, 0.0..=0.2).step_by(0.005).custom_formatter(|n, _| format!("{:.1} %", n * 100.0)))
                         .on_hover_text("The most the auto crop cuts from the top, as a share of the height. 0 never cuts the top.");
                 });
                 ui.horizontal(|ui| {
                     ui.label("Bottom, at most");
                     ui.add(egui::Slider::new(&mut self.s.max_crop_bottom_share, 0.0..=0.2).step_by(0.005).custom_formatter(|n, _| format!("{:.1} %", n * 100.0)))
                         .on_hover_text("The most the auto crop cuts from the bottom, as a share of the height. 0 never cuts the bottom.");
                 });
             }
            if let Some(an) = &self.analysis {
        let c = an.crop(self.s.auto_crop, self.s.max_crop_top_share, self.s.max_crop_bottom_share);
                let note = if !self.s.auto_crop {
                    "off".to_string()
                } else if c.is_off() {
                    "nothing to cut".to_string()
                } else {
                    format!("top {} px, bottom {} px, output {}x{}", c.top, c.bottom, an.info.w, an.out_h(c))
                };
                ui.label(RichText::new(note).small().color(Color32::GRAY));
            }
        });
        ui.separator();
        ui.heading("Film frames");
        ui.add_enabled_ui(!busy, |ui| {
            ui.checkbox(&mut self.s.cadence, "Work on the real film frames")
                .on_hover_text("Film shot at 16-24 frames per second is usually digitized into a 25 or 30 fps video by repeating some frames. The repeats are found, the repair, the dust removal and the stabilization are done on the real film frames, and the repeats are put back when the video is written. Off: every video frame is processed on its own.");
            if let Some(an) = &self.analysis {
                let note = match an.cadence.ratio {
                    Some((m, p)) => format!("{:.2} fps film in a {:.2} fps video: {} of every {p} frames are repeats", an.cadence.film_fps(an.info.fps), an.info.fps, p - m),
                    None => "no repeated frames: every video frame is a film frame".to_string(),
                };
                ui.label(RichText::new(note).small().color(Color32::GRAY));
            }
            let found = self.analysis.as_ref().is_none_or(|an| an.cadence.ratio.is_some());
            ui.add_enabled_ui(self.s.cadence && found, |ui| {
                ui.checkbox(&mut self.s.film_rate, "Write at the film's own frame rate")
                    .on_hover_text("Leaves the repeated frames out, so the repaired video runs at the film's own rate (for example 18 fps) and every frame is a real film frame. The length stays the same and the sound stays in step. Off: the same frame rate as the source video.");
            });
            ui.checkbox(&mut self.s.stabilize, "Stabilize the picture")
                .on_hover_text("Steadies gate weave (the film never sits in exactly the same place twice) and camera shake; pans stay. The picture is moved by at most the border, which is cut from every side of the repaired video. Not shown in the Before/After pictures: make a side-by-side clip to see it.");
            if self.s.stabilize {
                ui.horizontal(|ui| {
                    ui.label("Smoothing");
                    ui.add(egui::Slider::new(&mut self.s.stabilize_smoothing, 1.0..=12.0).step_by(0.5))
                        .on_hover_text("How many film frames the path of the picture is smoothed over. Low: only the frame-to-frame weave is removed. High: slower camera shake too.");
                });
                ui.horizontal(|ui| {
                    ui.label("Border");
                    ui.add(egui::Slider::new(&mut self.s.stabilize_border, 0.005..=0.05).step_by(0.005).custom_formatter(|n, _| format!("{:.1} %", n * 100.0)))
                        .on_hover_text("The most the picture is moved, as a share of its width and height. This much is cut from every side of the repaired video.");
                });
            }
        });
        if before != picture(&self.s) {
            self.request_preview(self.frame);
        }
        ui.separator();
        ui.heading("Output");
        ui.add_enabled_ui(!busy, |ui| {
            ui.horizontal(|ui| {
                ui.label("Quality (CRF)");
                ui.add(egui::DragValue::new(&mut self.s.crf).range(0..=40));
            });
        ui.horizontal(|ui| {
            ui.label("Speed");
            egui::ComboBox::from_id_salt("preset").selected_text(self.s.preset.clone()).show_ui(ui, |ui| {
                for p in ["ultrafast", "veryfast", "fast", "medium", "slow", "slower"] {
                    ui.selectable_value(&mut self.s.preset, p.to_string(), p);
                }
            });
        });
        ui.checkbox(&mut self.s.gpu, "Use the GPU for the classifier (DirectML)");
        ui.checkbox(&mut self.s.preserve_aspect_ratio, "Preserve aspect ratio")
            .on_hover_text("After cropping the top and the bottom, cuts the sides in the same proportion and scales the picture back to the original size, so the output keeps the size and shape of the original and nothing is stretched. Off: the output is the cropped size.");
        ui.horizontal(|ui| {
            ui.label("Output size");
            let label = match self.s.scale.clamp(1, 4) {
                2 => "2x",
                3 => "3x",
                4 => "4x",
                _ => "Original size",
            };
            egui::ComboBox::from_id_salt("output_scale").selected_text(label).show_ui(ui, |ui| {
                for (v, label) in [(1, "Original size"), (2, "2x"), (3, "3x"), (4, "4x")] {
                    ui.selectable_value(&mut self.s.scale, v, label);
                }
            })
            .response
            .on_hover_text("Enlarges the written picture by this factor after the crop (lanczos; no new detail is invented).");
        });
        ui.horizontal(|ui| {
            ui.label("Frame interpolation");
            let label = match self.s.smooth.clamp(1, 4) {
                2 => "2 frames per film frame",
                3 => "3 frames per film frame",
                4 => "4 frames per film frame",
                _ => "Off",
            };
            egui::ComboBox::from_id_salt("frame_smooth").selected_text(label).show_ui(ui, |ui| {
                for (v, label) in [(1, "Off"), (2, "2 frames per film frame"), (3, "3 frames per film frame"), (4, "4 frames per film frame")] {
                    ui.selectable_value(&mut self.s.smooth, v, label);
                }
            })
            .response
            .on_hover_text("Writes interpolated frames between film frames with the RIFE model (models\\rife_v425lite.onnx) and raises the frame rate accordingly. Above Off it needs that model file; without it the repair stops with an error.");
        });
        ui.horizontal(|ui| {
            ui.label("Side-by-side length");
            egui::ComboBox::from_id_salt("compare_length").selected_text(compare_label(self.s.compare_seconds)).show_ui(ui, |ui| {
                for (seconds, label) in COMPARE_LENGTHS {
                    ui.selectable_value(&mut self.s.compare_seconds, seconds, label);
                }
            })
            .response
            .on_hover_text("How much of the film 3. Side-by-side writes with the original on the left and the result on the right: a clip around the current frame, or the whole video with its sound (takes about as long as the repair, and the file is large).");
        });
        ui.checkbox(&mut self.s.rotate_compare, "Rotate the side-by-side clip 90\u{b0}")
            .on_hover_text("Turns the side-by-side clip 90 degrees clockwise, for viewing on an upright screen.");

            ui.horizontal(|ui| {
                ui.label("Output folder");
                let w = (ui.available_width() - 90.0).max(60.0);
                ui.add(egui::TextEdit::singleline(&mut self.s.output_dir).desired_width(w).hint_text("Same folder as the video"));
            });
            ui.horizontal(|ui| {
                if ui.button("Browse...").clicked() {
                    let mut d = rfd::FileDialog::new().set_title("Choose the output folder");
                    let start = if !self.s.output_dir.trim().is_empty() {
                        Some(PathBuf::from(self.s.output_dir.trim()))
                    } else {
                        Path::new(&self.s.video).parent().filter(|p| p.is_dir()).map(|p| p.to_path_buf())
                    };
                    if let Some(p) = start {
                        d = d.set_directory(p);
                    }
                    if let Some(p) = d.pick_folder() {
                        self.s.output_dir = p.to_string_lossy().into_owned();
                        self.s.save();
                    }
                }
                if !self.s.output_dir.trim().is_empty() && ui.button("Same as video").clicked() {
                    self.s.output_dir.clear();
                    self.s.save();
                }
                let note = if self.s.output_dir.trim().is_empty() {
                    "next to the video".to_string()
                } else {
                    self.s.output_dir.clone()
                };
                ui.label(RichText::new(note).small().color(Color32::GRAY));
            });
            ui.horizontal(|ui| {
                ui.label("Classifier model");
                let w = (ui.available_width() - 150.0).max(60.0);
                ui.add(egui::TextEdit::singleline(&mut self.s.classifier).desired_width(w).hint_text("The shipped model"));
                if !self.s.classifier.trim().is_empty() && ui.button("Shipped model").clicked() {
                    self.s.classifier.clear();
                    self.s.save();
                }
            });
            ui.label(RichText::new("A conservative model for a film without slips, a sensitive one for a film with many.").small().color(Color32::GRAY));

            // FFmpeg: check and download the latest build when missing
            if ui.button("Check / download ffmpeg").clicked() {
                self.start_ffmpeg_download();
            }
        });
        ui.separator();
        if ui.button("Restore defaults").clicked() {
            let video = self.s.video.clone();
            self.s = Settings { video, ..Default::default() };
        }
    }

    fn runs_panel(&mut self, ui: &mut egui::Ui) {
        let Some(an) = &mut self.analysis else {
            ui.add_space(30.0);
            ui.vertical_centered(|ui| {
                ui.label(RichText::new("Choose a video and press Analyze.").size(18.0));
                ui.label("The program finds the places where the frame line has slipped into the picture and lists them here.");
                ui.label("You can check every run in the preview, decide whether it is repaired, and correct it by hand.");
            });
            return;
        };
        let fps = an.info.fps;
        let (nr, nf) = an.repaired_count();
        let mut changed = false;
        ui.horizontal(|ui| {
            ui.label(RichText::new(format!("{} runs, repairing {nr} ({nf} frames)", an.runs.len())).strong());
            if ui
                .small_button("All")
                .on_hover_text("Ticks every run, also the ones the analysis judged not to be slips. Repairing a run that is not a slip cuts an intact picture in two - check those runs in the preview first.")
                .clicked()
            {
                for i in 0..an.runs.len() {
                    an.set_repair(i, true);
                }
                changed = true;
            }
            if ui.small_button("None").clicked() {
                for i in 0..an.runs.len() {
                    an.set_repair(i, false);
                }
                changed = true;
            }
            ui.separator();
            ui.label("Show:");
            for (v, t) in [(Show::All, "all"), (Show::Repaired, "repaired"), (Show::Skipped, "skipped"), (Show::Edited, "edited")] {
                ui.selectable_value(&mut self.show, v, t);
            }
        });
        let mut pick = None;
        let show = self.show;
        egui::ScrollArea::vertical().id_salt("runs").max_height(ui.available_height() * 0.34).auto_shrink([false, true]).show(ui, |ui| {
            egui::Grid::new("run_table").striped(true).num_columns(9).spacing([14.0, 3.0]).show(ui, |ui| {
                for h in ["Repair", "Start", "End", "Frames", "Confidence", "Model", "Frame line", "Status", "Edits"] {
                    ui.label(RichText::new(h).strong());
                }
                ui.end_row();
                for i in 0..an.runs.len() {
                    let edited = !an.edits[i].is_default();
                    let visible = match show {
                        Show::All => true,
                        Show::Repaired => an.runs[i].repair,
                        Show::Skipped => !an.runs[i].repair,
                        Show::Edited => edited,
                    };
                    if !visible {
                        continue;
                    }
                    let mut rep = an.runs[i].repair;
                    if ui.checkbox(&mut rep, "").changed() {
                        an.set_repair(i, rep);
                        changed = true;
                    }
                    let r = &an.runs[i];
                    if ui.selectable_label(self.selected == Some(i), timestamp(r.start, fps)).clicked() {
                        pick = Some(i);
                    }
                    ui.label(timestamp(r.end, fps));
                    ui.label(format!("{}", r.end - r.start));
                    ui.label(format!("{:.2}", r.confidence));
                    ui.label(r.p.map(|p| format!("{p:.2}")).unwrap_or_else(|| "-".into()));
                    ui.label(format!("{:.0} %", 100.0 * r.position as f64 / crate::analysis::AH as f64));
                    let (t, c) = match (r.repair, r.manual, r.p) {
                        (true, _, _) if r.splice.is_some() => ("splice (frames replaced)", Color32::from_rgb(200, 160, 60)),
                        (true, true, _) => ("slip (by user)", Color32::from_rgb(90, 150, 220)),
                        (true, false, _) => ("slip", Color32::from_rgb(90, 180, 90)),
                        (false, true, _) => ("skipped by user", Color32::from_rgb(220, 150, 60)),
                        (false, false, Some(_)) => ("not a slip (model)", Color32::GRAY),
                        (false, false, None) => ("not a slip", Color32::GRAY),
                    };
                    ui.label(RichText::new(t).color(c));
                    let refined = (r.start..r.end).filter(|&k| an.auto_adjust[k] != 0).count();
                    let mut note = String::new();
                    if edited {
                        note.push_str("edited ");
                    }
                    if refined > 0 && !an.edits[i].no_refine {
                        note.push_str(&format!("auto {refined}"));
                    }
                    ui.label(RichText::new(note).small());
                    ui.end_row();
                }
            });
        });
        if let Some(i) = pick {
            self.select(i);
        }
        if changed {
            self.edited();
        }
        ui.separator();
        self.preview_panel(ui);
    }

    fn run_editor(&mut self, ui: &mut egui::Ui, ri: usize) {
        let frame = self.frame;
        let Some(an) = &mut self.analysis else { return };
        let mut changed = false;
        let auto = an.auto_adjust[frame];
        let base = an.base_shift(ri, frame);
        let refined = an.refined;
        let (rs, re) = (an.runs[ri].start, an.runs[ri].end);
        let kept = (rs..re).filter(|&k| an.keep[k]).count();
        let gated = !an.auto_repair[ri];
        let kept = if gated { kept } else { 0 };
        let this_kept = gated && an.keep[frame] && !an.edits[ri].frame_offsets.contains_key(&frame) && !an.edits[ri].no_gate;
        let final_shift = an.shift(ri, frame);
        let edit_file = an.edit_file().file_name().unwrap_or_default().to_string_lossy().into_owned();
        let mut set_prev = false;
        let mut to_end = self.to_run_end;
        let e = &mut an.edits[ri];
        egui::Grid::new("editor").num_columns(2).spacing([10.0, 4.0]).show(ui, |ui| {
            ui.label("Seam, whole run").on_hover_text("Moves the picture of every frame in the run up (-) or down (+), in video rows. Use this when the repaired frames are too high or too low.");
            ui.horizontal(|ui| {
                for (t, d) in [("-10", -10), ("-1", -1)] {
                    if ui.small_button(t).clicked() {
                        e.offset += d;
                        changed = true;
                    }
                }
                changed |= ui.add(egui::DragValue::new(&mut e.offset).range(-400..=400).suffix(" px")).changed();
                for (t, d) in [("+1", 1), ("+10", 10)] {
                    if ui.small_button(t).clicked() {
                        e.offset += d;
                        changed = true;
                    }
                }
            });
            ui.end_row();
            ui.label("Seam, this frame").on_hover_text("An extra correction for the current frame only.");
            ui.horizontal(|ui| {
                let mut f = e.frame_offsets.get(&frame).copied().unwrap_or(0);
                let before = f;
                for (t, d) in [("-10", -10), ("-1", -1)] {
                    if ui.small_button(t).clicked() {
                        f += d;
                    }
                }
                ui.add(egui::DragValue::new(&mut f).range(-400..=400).suffix(" px"));
                for (t, d) in [("+1", 1), ("+10", 10)] {
                    if ui.small_button(t).clicked() {
                        f += d;
                    }
                }
                if f != before {
                    if f == 0 {
                        e.frame_offsets.remove(&frame);
                    } else {
                        e.frame_offsets.insert(frame, f);
                    }
                    changed = true;
                }
            });
            ui.end_row();
            ui.label("Fill missing part from");
            egui::ComboBox::from_id_salt("fill").selected_text(e.fill.label()).show_ui(ui, |ui| {
                for f in Fill::ALL {
                    changed |= ui.selectable_value(&mut e.fill, f, f.label()).changed();
                }
            });
            ui.end_row();
            ui.label("Filled part offset").on_hover_text("Moves the filled part (vertical, horizontal) when it does not line up with the rest of the picture.");
            ui.horizontal(|ui| {
                ui.label("Y");
                changed |= ui.add(egui::DragValue::new(&mut e.nudge_y).range(-100..=100).suffix(" px")).changed();
                ui.label("X");
                changed |= ui.add(egui::DragValue::new(&mut e.nudge_x).range(-200..=200).suffix(" px")).changed();
            });
            ui.end_row();
            ui.label("Seam tools").on_hover_text("Click the real frame line in the Before picture to place the seam there. The buttons and the click change this frame, or with the tick also the rest of the run.");
            ui.horizontal(|ui| {
                ui.add_enabled_ui(frame > e.start, |ui| {
                    if ui.button("Same as previous frame").clicked() {
                        set_prev = true;
                    }
                });
                ui.checkbox(&mut to_end, "to run end").on_hover_text("Also change the following frames of the run");
            });
            ui.end_row();
            if refined {
                ui.label("Automatic refinement");
                ui.horizontal(|ui| {
                    let mut use_auto = !e.no_refine;
                    if ui.checkbox(&mut use_auto, "use").changed() {
                        e.no_refine = !use_auto;
                        changed = true;
                    }
                    ui.label(RichText::new(format!("this frame: {auto:+} px")).small().color(Color32::GRAY));
                });
                ui.end_row();
            }
            ui.label("Classifier check").on_hover_text("In a run you ticked although the analysis judged it not a slip, frames that the classifier judges clearly normal are left as they are, so that an intact picture is not cut. Untick to repair every frame.");
            ui.horizontal(|ui| {
                let mut gate = !e.no_gate;
                if ui.checkbox(&mut gate, "leave normal frames").changed() {
                    e.no_gate = !gate;
                    changed = true;
                }
                ui.label(RichText::new(format!("{kept} frames left, this frame {}", if this_kept { "left as is" } else { "repaired" })).small().color(Color32::GRAY));
            });
            ui.end_row();
            ui.label("Tracked shift");
            ui.label(RichText::new(format!("{base} px, final {final_shift} px")).color(Color32::GRAY));
            ui.end_row();
        });
        ui.horizontal(|ui| {
            if ui.button("Reset this run").clicked() {
                let (s, en, rep) = (e.start, e.end, e.repair);
                *e = repair::RunEdit { start: s, end: en, repair: rep, ..Default::default() };
                changed = true;
            }
            ui.label(RichText::new(format!("Edits are saved next to the video: {edit_file}")).small().color(Color32::GRAY));
        });
        self.to_run_end = to_end;
        if set_prev {
            let end = if to_end { an.runs[ri].end } else { frame + 1 };
            let target = an.shift(ri, frame - 1) as i64;
            an.set_shift(ri, frame, end, target);
            changed = true;
        }
        if changed {
            self.edited();
        }
    }

    fn preview_panel(&mut self, ui: &mut egui::Ui) {
        let (Some(an), Some(i)) = (&self.analysis, self.selected) else {
            ui.label("Select a run in the table to see the preview.");
            return;
        };
        let r = an.runs[i].clone();
        let fps = an.info.fps;
        let n_runs = an.runs.len();
        let h = an.info.h;
        let mut frame = self.frame;
        let mut go_run: Option<usize> = None;
        // keyboard: left/right = frame, page up/down = run (not while typing)
        if !ui.ctx().egui_wants_keyboard_input() {
            ui.input(|inp| {
                if inp.key_pressed(egui::Key::ArrowLeft) && frame > r.start {
                    frame -= 1;
                }
                if inp.key_pressed(egui::Key::ArrowRight) && frame + 1 < r.end {
                    frame += 1;
                }
                if inp.key_pressed(egui::Key::PageUp) && i > 0 {
                    go_run = Some(i - 1);
                }
                if inp.key_pressed(egui::Key::PageDown) && i + 1 < n_runs {
                    go_run = Some(i + 1);
                }
            });
        }
        ui.horizontal(|ui| {
            if ui.small_button("< Run").on_hover_text("Previous run (Page Up)").clicked() && i > 0 {
                go_run = Some(i - 1);
            }
            if ui.small_button("<").on_hover_text("Previous frame (Left arrow)").clicked() && frame > r.start {
                frame -= 1;
            }
            let resp = ui.add(egui::Slider::new(&mut frame, r.start..=r.end.saturating_sub(1)).show_value(false));
            if ui.small_button(">").on_hover_text("Next frame (Right arrow)").clicked() && frame + 1 < r.end {
                frame += 1;
            }
            if ui.small_button("Run >").on_hover_text("Next run (Page Down)").clicked() && i + 1 < n_runs {
                go_run = Some(i + 1);
            }
            ui.label(format!("{} (#{frame}, {} / {})", timestamp(frame, fps), frame - r.start + 1, r.end - r.start));
            // while dragging only the number follows; the preview is computed on release
            if resp.dragged() {
                self.frame = frame;
            } else if frame != self.frame || (resp.drag_stopped() && self.preview.as_ref().is_none_or(|p| p.frame != frame)) {
                self.frame = frame;
                self.request_preview(frame);
            }
            if ui.checkbox(&mut self.s.show_seam, "Show seam").changed() {
                self.request_preview(self.frame);
            }
            if self.preview_job.is_some() {
                ui.spinner();
            }
            if !r.repair {
                ui.label(RichText::new("This run is not repaired - the right side shows the same picture").color(Color32::GRAY));
            }
        });
        if let Some(g) = go_run {
            self.select(g);
            return;
        }
        const EDITOR_W: f32 = 430.0;
        let room = ui.available_size();
        let pictures_w = (room.x - EDITOR_W - 24.0).max(200.0);
        let mut clicked_row = None;
        ui.horizontal_top(|ui| {
            ui.vertical(|ui| {
                ui.set_width(pictures_w);
                clicked_row = self.pictures(ui, egui::vec2(pictures_w, room.y - 24.0), r.repair, h, fps);
            });
            ui.separator();
            ui.vertical(|ui| {
                ui.set_width(EDITOR_W);
                ui.label(RichText::new("Run editor - manual corrections").strong());
                ui.add_enabled_ui(r.repair, |ui| self.run_editor(ui, i));
                if r.repair {
                    ui.label(RichText::new("Tip: click the real frame line in the Before picture.").small().color(Color32::GRAY));
                } else {
                    ui.label(RichText::new("Tick Repair in the table to edit this run.").color(Color32::GRAY));
                }
            });
        });
        if let (Some(row), Some(an)) = (clicked_row, &mut self.analysis) {
            let frame = self.frame;
            let end = if self.to_run_end { an.runs[i].end } else { frame + 1 };
            let target = an.shift_for_line(i, row);
            an.set_shift(i, frame, end, target);
            self.edited();
        }
    }

    /// The before/after pictures in `room`. Returns the video row clicked in the Before picture.
    fn pictures(&self, ui: &mut egui::Ui, room: egui::Vec2, clickable: bool, h: usize, fps: f64) -> Option<usize> {
        let p = self.preview.as_ref()?;
        let width = ((room.x - 16.0) / 2.0).max(100.0);
        let size = p.before.size_vec2();
        let k = (width / size.x).min(room.y.max(80.0) / (size.y + 24.0));
        let shown = size * k;
        let mut clicked = None;
        ui.horizontal(|ui| {
            for (title, t) in [("Before", &p.before), ("After", &p.after)] {
                ui.vertical(|ui| {
                    ui.label(RichText::new(format!("{title} - {}", timestamp(p.frame, fps))).strong());
                    let img = egui::Image::new(egui::load::SizedTexture::new(t.id(), shown));
                    if title == "Before" && clickable {
                        let resp = ui.add(img.sense(egui::Sense::click())).on_hover_text("Click the real frame line to place the seam there");
                        if let Some(pos) = resp.interact_pointer_pos().filter(|_| resp.clicked()) {
                            let y = ((pos.y - resp.rect.top()) / resp.rect.height()).clamp(0.0, 1.0);
                            clicked = Some(((y * h as f32) as usize).min(h - 1));
                        }
                        if resp.hovered() {
                            ui.ctx().set_cursor_icon(egui::CursorIcon::Crosshair);
                        }
                    } else {
                        ui.add(img);
                    }
                });
            }
        });
        clicked
    }
}

impl eframe::App for App {
    fn logic(&mut self, ctx: &egui::Context, _frame: &mut eframe::Frame) {
        self.handle_results(ctx);
        if self.test_start && Path::new(&self.s.video).is_file() {
            self.test_start = false;
            self.analyze();
        }
        if self.job.is_some() || self.preview_job.is_some() {
            ctx.request_repaint_after(std::time::Duration::from_millis(100));
        }
        let dropped: Option<PathBuf> = ctx.input(|i| i.raw.dropped_files.iter().map(|f| f.path().to_path_buf()).find(|p| !p.as_os_str().is_empty()));
        if let Some(p) = dropped {
            if self.job.is_none() {
                self.s.video = p.to_string_lossy().into_owned();
                self.analysis = None;
                self.preview = None;
            }
        }
        if ctx.input(|i| i.viewport().close_requested()) {
            crate::STOP.store(true, Ordering::Relaxed);
            self.s.save();
        }
    }

    fn ui(&mut self, ui: &mut egui::Ui, _frame: &mut eframe::Frame) {
        let busy = self.job.is_some();
        egui::Panel::top("top").show(ui, |ui| {
            ui.add_space(6.0);
            ui.horizontal(|ui| {
                ui.label(RichText::new("Super8 Fixer").size(20.0).strong());
                ui.separator();
                ui.label("Video:");
                let w = (ui.available_width() - 330.0).max(200.0);
                ui.add_enabled(!busy, egui::TextEdit::singleline(&mut self.s.video).desired_width(w).hint_text("Choose or drop a video file into the window"));
                if ui.add_enabled(!busy, egui::Button::new("Browse...")).clicked() {
                    let mut d = rfd::FileDialog::new().set_title("Choose a digitized film").add_filter("Video", VIDEO_TYPES);
                    if let Some(k) = Path::new(&self.s.video).parent().filter(|p| p.is_dir()) {
                        d = d.set_directory(k);
                    }
                    if let Some(p) = d.pick_file() {
                        self.s.video = p.to_string_lossy().into_owned();
                        self.analysis = None;
                        self.preview = None;
                    }
                }
            });
            ui.add_space(4.0);
            ui.horizontal(|ui| {
                let has_video = Path::new(&self.s.video).is_file();
                if ui.add_enabled(!busy && has_video, egui::Button::new(RichText::new("1. Analyze").strong())).clicked() {
                    self.analyze();
                }
                if ui.add_enabled(!busy && self.analysis.is_some(), egui::Button::new(RichText::new("2. Repair").strong())).clicked() {
                    self.repair();
                }
                if ui
                    .add_enabled(!busy && self.analysis.is_some(), egui::Button::new(if self.s.compare_seconds == 0.0 { "3. Side-by-side video" } else { "3. Side-by-side clip" }))
                    .on_hover_text("Original on the left, result on the right: a clip around the current frame, or the whole video. The length is chosen under Output (Side-by-side length).")
                    .clicked()
                {
                    self.compare_clip();
                }
                if ui.add_enabled(busy, egui::Button::new("Stop")).clicked() {
                    crate::STOP.store(true, Ordering::Relaxed);
                }
                if let Some(p) = self.last_output.clone() {
                    ui.separator();
                    if ui.button("Open result").clicked() {
                        let _ = std::process::Command::new("explorer").arg(&p).spawn();
                    }
                    if ui.button("Show in folder").clicked() {
                        let _ = std::process::Command::new("explorer").arg(format!("/select,{p}")).spawn();
                    }
                }
            });
            ui.add_space(4.0);
        });
        egui::Panel::bottom("bottom").resizable(true).default_size(130.0).show(ui, |ui| {
            let (t, p) = self.status.lock().unwrap().clone();
            ui.add_space(4.0);
            ui.add(egui::ProgressBar::new(p).desired_height(14.0));
            ui.label(t);
            egui::ScrollArea::vertical().stick_to_bottom(true).auto_shrink([false, false]).show(ui, |ui| {
                for row in self.log.lock().unwrap().iter() {
                    ui.label(RichText::new(row).monospace().size(12.0));
                }
            });
        });
        egui::Panel::left("settings").resizable(false).default_size(280.0).show(ui, |ui| {
            egui::ScrollArea::vertical().show(ui, |ui| self.settings_panel(ui));
        });
        egui::CentralPanel::default().show(ui, |ui| self.runs_panel(ui));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn output_folder_is_empty_by_default() {
        let s = Settings::default();
        assert!(s.output_dir.is_empty());
        assert!(s.chosen_output_dir().is_none());
    }

    #[test]
    fn output_base_defaults_to_the_video_folder() {
        let s = Settings::default();
        assert_eq!(s.output_base("C:\\films\\a.mp4"), PathBuf::from("C:\\films"));
    }

    #[test]
    fn chosen_output_folder_is_used() {
        let mut s = Settings::default();
        s.output_dir = "D:\\out".into();
        assert_eq!(s.output_base("C:\\films\\a.mp4"), PathBuf::from("D:\\out"));
        assert_eq!(s.chosen_output_dir(), Some(PathBuf::from("D:\\out")));
    }

    #[test]
    fn old_settings_files_get_an_empty_output_folder() {
        let s: Settings = serde_json::from_str("{}").unwrap();
        assert!(s.output_dir.is_empty());
        assert!(s.classifier.is_empty());
        assert!(s.auto_crop);
        assert!(!s.rotate_compare);
    }

    #[test]
    fn the_chosen_classifier_reaches_the_repair() {
        let mut s: Settings = serde_json::from_str(r#"{"classifier":"slip_classifier_kf_v2.onnx"}"#).unwrap();
        assert_eq!(s.repair().classifier.as_deref(), Some("slip_classifier_kf_v2.onnx"));
        // an empty field means the shipped model (or a personal one)
        s.classifier = "   ".into();
        assert_eq!(s.repair().classifier, None);
    }

    #[test]
    fn the_chosen_output_scale_and_smooth_reach_the_repair() {
        let mut s: Settings = serde_json::from_str(r#"{"scale":3,"smooth":4}"#).unwrap();
        let r = s.repair();
        assert_eq!((r.scale, r.smooth), (3, 4));
        // values from an edited settings file are kept inside the supported range
        s.scale = 0;
        s.smooth = 99;
        let r = s.repair();
        assert_eq!((r.scale, r.smooth), (1, 4));
    }

    #[test]
    fn older_settings_get_the_output_defaults() {
        let s: Settings = serde_json::from_str("{}").unwrap();
        assert_eq!((s.scale, s.smooth), (1, 1));
        assert_eq!((s.repair().scale, s.repair().smooth), (1, 1));
    }

    #[test]
    fn settings_of_1_5_0_are_read_and_the_crop_limits_reach_the_repair() {
        // 1.5.0 also wrote "max_crop_share", which is no longer used
        let s: Settings = serde_json::from_str(r#"{"max_crop_share":0.1,"max_crop_top_share":0.0,"max_crop_bottom_share":0.015}"#).unwrap();
        let r = s.repair();
        assert_eq!(r.max_crop_top_share, 0.0);
        assert_eq!(r.max_crop_bottom_share, 0.015);
        assert!(!r.rotate_compare);
    }

    #[test]
    fn older_settings_get_the_new_defaults() {
        let s: Settings = serde_json::from_str(r#"{"max_crop_top_share":0.05}"#).unwrap();
        let r = s.repair();
        // film cadence on, the frame rate of the source, no stabilization, a 10-second clip
        // (old settings files keep no stabilization; new ones get StabilizeSettings::default())
        assert!(r.cadence && !r.film_rate && !r.stabilize.on);
        assert_eq!(r.stabilize, StabilizeSettings { on: false, ..StabilizeSettings::default() });
        assert_eq!(s.compare_seconds, 10.0);
        assert_eq!(compare_label(s.compare_seconds), "10 seconds");
        assert_eq!(compare_label(0.0), "Whole video");
        // a length that is not on the list shows as the default
        assert_eq!(compare_label(17.0), "10 seconds");
    }
}

