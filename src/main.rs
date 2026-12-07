//! Super8 Fixer: repairs frame-line slips in digitized Super 8 / 8 mm film, removes dust and dirt
//! and restores faded colours, as a native Windows application. Without arguments (or with a video
//! file as the only argument) the window opens; command line:
//!   Super8Fixer.exe {repair|compare} VIDEO [options]

#![windows_subsystem = "windows"]

mod analysis;
mod assemble;
mod cadence;
mod enhance;
mod font;
mod gui;
mod model;
mod refine;
mod repair;
mod rife;
mod stabilize;
mod video;

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Mutex, OnceLock};

use anyhow::{Result, anyhow, bail};

pub enum Message {
    Log(String),
    Status(String, usize, usize),
}

type Receiver = Box<dyn Fn(Message) + Send + Sync>;

fn receiver() -> &'static Mutex<Option<Receiver>> {
    static R: OnceLock<Mutex<Option<Receiver>>> = OnceLock::new();
    R.get_or_init(|| Mutex::new(None))
}

pub fn set_receiver(f: Receiver) {
    *receiver().lock().unwrap() = Some(f);
}

/// The console shows a progress line that has not been ended yet.
static OPEN_LINE: AtomicBool = AtomicBool::new(false);

pub fn log(t: &str) {
    match &*receiver().lock().unwrap() {
        Some(f) => f(Message::Log(t.to_string())),
        None => {
            if OPEN_LINE.swap(false, Ordering::Relaxed) {
                println!();
            }
            println!("{t}")
        }
    }
}

pub fn progress(t: &str, i: usize, n: usize) {
    match &*receiver().lock().unwrap() {
        Some(f) => f(Message::Status(t.to_string(), i, n)),
        None => {
            use std::io::Write;
            print!("\r{t}   ");
            let _ = std::io::stdout().flush();
            if i >= n {
                println!();
            }
            OPEN_LINE.store(i < n, Ordering::Relaxed);
        }
    }
}

/// Stops the running job (the Stop button).
pub static STOP: AtomicBool = AtomicBool::new(false);

pub fn check_stop() -> Result<()> {
    if STOP.load(Ordering::Relaxed) {
        bail!("Stopped.");
    }
    Ok(())
}

// --------------------------------------------------------------------------
// Command line
// --------------------------------------------------------------------------
struct Args(Vec<String>);

impl Args {
    fn value(&mut self, name: &str) -> Option<String> {
        let i = self.0.iter().position(|a| a == name)?;
        if i + 1 >= self.0.len() {
            return None;
        }
        let v = self.0.remove(i + 1);
        self.0.remove(i);
        Some(v)
    }
    fn values(&mut self, name: &str) -> Vec<String> {
        let mut v = Vec::new();
        while let Some(x) = self.value(name) {
            v.push(x);
        }
        v
    }
    fn flag(&mut self, name: &str) -> bool {
        match self.0.iter().position(|a| a == name) {
            Some(i) => {
                self.0.remove(i);
                true
            }
            None => false,
        }
    }
    fn number<T: std::str::FromStr>(&mut self, name: &str, default: T) -> Result<T> {
        match self.value(name) {
            Some(v) => v.parse().map_err(|_| anyhow!("invalid value {name} {v}")),
            None => Ok(default),
        }
    }
}

const HELP: &str = "Usage:
  Super8Fixer.exe [VIDEO]                    open the window
  Super8Fixer.exe repair VIDEO [options]     repair slips, remove dust, restore colours -> VIDEO_repaired.mp4
  Super8Fixer.exe compare VIDEO --at 05:10   10 s side by side: original | result -> VIDEO_compare_05m10s.mp4

Repair:
  --analyze-only         only the report and the before/after image
  --threshold 0.45       confidence needed to repair a run (when the classifier does not decide)
  --skip 03:37-03:44     never repair runs in this range (repeatable)
  --force 03:37-03:44    always repair runs in this range (repeatable)
  --no-model             do not use the slip classifier
  --model-threshold 0.45 classifier probability needed to repair a run
  --model-min-confidence 0.12  minimum heuristic confidence even when the classifier accepts
  --edge-confidence 0.55  confidence required when the classifier did not judge the run
  --frame-normal-p 0.1   a frame is left as it is below this calibrated probability
  --demote-normal-share 0.75  demote an auto run when this share of judged frames are normal
  --demote-min-judged 3  minimum judged frames before demotion
  --demote-max-p 0.7     do not demote a run at or above this mean probability
  --splice-reject-p 0.05 reject a splice repair at or below this classifier score...
  --splice-min-confidence 0.5  ...unless heuristic confidence reaches this
  --after-repair-p 0.5   do not repair a run whose frames, rolled as the repair would roll them,
                         look like a slip at least this much and no less than before (1 = never undo);
                         a clear score (>= 0.7) that drops by less than 0.25 is also rejected
  --classifier NAME      use this slip classifier model (a file, or a name in the models folder)
                         instead of the shipped one. A film without slips does better with a
                         conservative model, a film with many slips with a sensitive one.
  --scale 1              enlarge the output by this factor after the crop (1 .. 4). Lanczos: the
                         picture gets bigger, no new detail is invented.
  --smooth 1             frames written per film frame (1 .. 4): 2 inserts an interpolated frame
                         between every two (RIFE model in the models folder, writes at the film rate)
  --no-slips             do not repair frame-line slips (a film transferred without them): only
                         dust, colours, stabilization and the other picture steps
  --repair-only          repair slips only: no dust, colours, denoise, flicker, debanding, crop or
                         stabilization (for a second pass on a video that was already processed)
  --roll-only            only roll the frames, do not rebuild them from neighbours
  --refine               experimental: automatic seam refinement against neighbouring frames
  Edits saved in the window (VIDEO.s8edits.json) are applied automatically.
Picture:
  --no-dust              do not remove dust and dirt
  --dust-strength 1.0    dust sensitivity, 0.5 (clear spots only) .. 2.0 (also faint ones)
  --denoise              reduce film grain and noise with the neighbouring film frames (moving
                         things are left alone, a little grain is kept)
  --denoise-strength 1.0 0.5 (gentle) .. 2.0 (strong)
  --deflicker            even out exposure flicker between film frames (slow fades are kept)
  --deflicker-strength 1.0 0.5 (gentle) .. 2.0 (strong)
  --deband               smooth false contours (banding) in flat areas; grain and edges stay
  --colour restore       colour restoration: off, natural, vivid or restore (tone curves for
                         faded film: also removes a cast that changes with brightness)
  --no-crop              do not crop the top and bottom (auto crop is on by default)
  --max-crop-top-share 0.01    largest share of the height the auto crop cuts from the top (0 .. 0.2, 0 = never)
  --max-crop-bottom-share 0.01 the same for the bottom
  --no-preserve-aspect-ratio   keep the cropped size; by default the sides are cut in proportion
                         and the picture is scaled back to the original size
Film frames:
  --no-cadence           process every video frame on its own; by default frames that only repeat
                         the previous one (18 fps film in a 25 fps video) are found, the work is
                         done on the real film frames and the repeats are put back at the end
  --film-rate            write the video at the film's own rate, without the repeated frames
                         (same length, the sound stays in step)
  --no-side-bars         process the whole frame; by default black bars on the left and the right
                         (a 4:3 film in a 16:9 video) are found and only the picture between them
                         is processed
  --stabilize            steady the picture: gate weave and camera shake
  --stabilize-smoothing 4      film frames the path of the picture is smoothed over (1 .. 12)
  --stabilize-border 0.015     the most the picture is moved, as a share of its size (0.005 .. 0.05);
                         this much is cut from every side of the repaired video
Compare:
  --at 05:10             centre of the clip (default: the middle of the first repaired run)
  --seconds 10           length of the clip
  --all                  the whole video side by side, with its sound -> VIDEO_compare_full.mp4
  --rotate               turn the clip 90 degrees clockwise
Common:
  -o FILE                output file (repair)
  --output-dir DIR       write the report, the before/after image and the repaired video into DIR
  --crf 16  --preset medium   x264 quality
  --cpu                  do not use the GPU";

/// A crop limit as a share of the height: 0 .. 0.2, the range of the sliders in the window.
fn share(v: f64, name: &str) -> Result<f64> {
    if !(0.0..=0.2).contains(&v) {
        bail!("{name} must be between 0 and 0.2 (a share of the height, 0.1 = 10 %)");
    }
    Ok(v)
}

fn within(v: f32, lo: f32, hi: f32, name: &str) -> Result<f32> {
    if !(lo..=hi).contains(&v) {
        bail!("{name} must be between {lo} and {hi}");
    }
    Ok(v)
}

fn command_line(args: Vec<String>) -> Result<()> {
    let mut a = Args(args);
    let cmd = a.0.remove(0);
    if matches!(cmd.as_str(), "-h" | "--help" | "help") {
        println!("{HELP}");
        return Ok(());
    }
    if !matches!(cmd.as_str(), "repair" | "compare") {
        bail!("Unknown command {cmd}\n{HELP}");
    }
    let out = a.value("-o").or_else(|| a.value("--output"));
    let output_dir = a.value("--output-dir").or_else(|| a.value("--outdir"));
    let colour = match a.value("--colour").or_else(|| a.value("--color")) {
        Some(c) => enhance::Colour::parse(&c).ok_or_else(|| anyhow!("--colour must be off, natural, vivid or restore"))?,
        None => enhance::Colour::default(),
    };
    let mut rs = repair::RepairSettings {
        threshold: a.number("--threshold", 0.45f32)?,
        use_model: !a.flag("--no-model"),
        model_threshold: a.number("--model-threshold", 0.45f32)?,
        skip: a.values("--skip"),
        force: a.values("--force"),
        assemble: !a.flag("--roll-only"),
        refine: a.flag("--refine"),
        enhance: enhance::EnhanceSettings {
            dust: !a.flag("--no-dust"),
            dust_strength: a.number("--dust-strength", 1.0f32)?,
            colour,
            denoise: a.flag("--denoise"),
            denoise_strength: within(a.number("--denoise-strength", 1.0f32)?, 0.5, 2.0, "--denoise-strength")?,
            deflicker: a.flag("--deflicker"),
            deflicker_strength: a.number("--deflicker-strength", 1.0f32)?,
            deband: a.flag("--deband"),
        },
        auto_crop: !a.flag("--no-crop"),
        output_dir: output_dir.clone(),
        max_crop_top_share: share(a.number("--max-crop-top-share", 0.01f64)?, "--max-crop-top-share")?,
        max_crop_bottom_share: share(a.number("--max-crop-bottom-share", 0.01f64)?, "--max-crop-bottom-share")?,
        preserve_aspect_ratio: !a.flag("--no-preserve-aspect-ratio"),
        rotate_compare: a.flag("--rotate"),
        cadence: !a.flag("--no-cadence"),
        film_rate: a.flag("--film-rate"),
        side_bars: !a.flag("--no-side-bars"),
        repair_slips: !a.flag("--no-slips"),
        stabilize: stabilize::StabilizeSettings {
            on: a.flag("--stabilize"),
            smoothing: within(a.number("--stabilize-smoothing", 4.0f32)?, 1.0, 12.0, "--stabilize-smoothing")?,
            border: within(a.number("--stabilize-border", 0.015f32)?, 0.005, 0.05, "--stabilize-border")?,
        },
        crf: a.number("--crf", 16u32)?,
        preset: a.value("--preset").unwrap_or_else(|| "medium".into()),
        gpu: !a.flag("--cpu"),
        show_seam: true,
        frame_normal_p: a.number("--frame-normal-p", 0.1f32)?,
        demote_normal_share: a.number("--demote-normal-share", 0.75f32)?,
        demote_min_judged: a.number("--demote-min-judged", 3usize)?,
        demote_max_p: a.number("--demote-max-p", 0.7f32)?,
        splice_reject_p: a.number("--splice-reject-p", 0.05f32)?,
        splice_min_confidence: a.number("--splice-min-confidence", 0.5f32)?,
        model_min_confidence: a.number("--model-min-confidence", 0.12f32)?,
        edge_confidence: a.number("--edge-confidence", 0.55f32)?,
        after_repair_p: a.number("--after-repair-p", 0.5f32)?,
        classifier: a.value("--classifier"),
        scale: a.number("--scale", 1usize)?,
        smooth: a.number("--smooth", 1usize)?,
    };
    // a second pass on an already processed video: only the slip repair, nothing that would be
    // applied twice (colours, stabilization, crop, dust) or re-encoded for nothing
    if a.flag("--repair-only") {
        let e = &rs.enhance;
        rs.enhance = enhance::EnhanceSettings {
            dust: false,
            dust_strength: e.dust_strength,
            colour: enhance::Colour::Off,
            denoise: false,
            denoise_strength: e.denoise_strength,
            deflicker: false,
            deflicker_strength: e.deflicker_strength,
            deband: false,
        };
        rs.auto_crop = false;
        rs.stabilize.on = false;
    }
    let analyze_only = a.flag("--analyze-only");
    let at = a.value("--at");
    let seconds = a.number("--seconds", 10.0f64)?;
    let all = a.flag("--all");
    if let Some(x) = a.0.iter().find(|x| x.starts_with("--")) {
        bail!("Unknown option {x}\n{HELP}");
    }
    let video = a.0.first().cloned().ok_or_else(|| anyhow!("the video is missing\n{HELP}"))?;
    let an = repair::analyze(&video, &rs)?;
    if cmd == "compare" {
        let centre = match at {
            Some(t) => video::parse_range(&format!("{t}-{t}"), an.info.fps)?.0,
            None if all => 0,
            None => an.runs.iter().find(|r| r.repair).map(|r| (r.start + r.end) / 2).ok_or_else(|| anyhow!("no repaired runs; give --at"))?,
        };
        repair::compare_clip(&an, &rs, centre, (!all).then_some(seconds), output_dir.as_deref().map(std::path::Path::new))?;
        return Ok(());
    }
    let img = repair::output_path(&video, output_dir.as_deref(), "_before_after.png");
    repair::before_after(&an, &img, &rs)?;
    if an.runs.iter().any(|r| r.repair) {
        log(&format!("Before/after images: {img}"));
    }
    if analyze_only {
        return Ok(());
    }
    let o = out.unwrap_or_else(|| repair::output_path(&video, output_dir.as_deref(), "_repaired.mp4"));
    repair::render(&an, &rs, &o)?;
    Ok(())
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let gui = args.is_empty() || (args.len() == 1 && std::path::Path::new(&args[0]).is_file());
    if gui {
        let need_ffmpeg = crate::video::program("ffmpeg").is_err() || crate::video::program("ffprobe").is_err();
        if let Err(e) = gui::run(args.first().cloned(), need_ffmpeg) {
            rfd::MessageDialog::new()
                .set_title("Super8 Fixer")
                .set_description(format!("Could not start:\n{e}"))
                .show();
        }
        return;
    }
    unsafe {
        windows_sys::Win32::System::Console::AttachConsole(windows_sys::Win32::System::Console::ATTACH_PARENT_PROCESS);
    }
    if let Err(e) = command_line(args) {
        eprintln!("\nERROR: {e:#}");
        std::process::exit(1);
    }
}

