//! Video input and output through ffmpeg (raw frames over pipes; audio is copied from the source).

use std::io::{Read, Write};
use std::os::windows::process::CommandExt;
use std::path::{Path, PathBuf};
use std::process::{Child, ChildStdin, ChildStdout, Command, Stdio};

use anyhow::{Context, Result, anyhow, bail};

const CREATE_NO_WINDOW: u32 = 0x0800_0000;

/// Application folder: the folder of the exe, holding models\ and ffmpeg\bin\. In a development
/// build (inside a target folder) the parent folders are searched for a Super8Fixer\ or models\ folder.
pub fn app_dir() -> PathBuf {
    static D: std::sync::OnceLock<PathBuf> = std::sync::OnceLock::new();
    D.get_or_init(|| {
        let exe = std::env::current_exe().ok().and_then(|p| p.parent().map(|p| p.to_path_buf())).unwrap_or_else(|| PathBuf::from("."));
        if !exe.components().any(|c| c.as_os_str().eq_ignore_ascii_case("target")) {
            return exe;
        }
        let mut d = exe.clone();
        for _ in 0..6 {
            if d.join("Super8Fixer").join("models").is_dir() {
                return d.join("Super8Fixer");
            }
            if d.join("models").is_dir() {
                return d;
            }
            match d.parent() {
                Some(p) => d = p.to_path_buf(),
                None => break,
            }
        }
        exe
    })
    .clone()
}

/// The ffmpeg download script: in the release folder next to the exe, or in `scripts/` in a
/// source tree. None when neither exists.
pub fn ffmpeg_script() -> Option<PathBuf> {
    let d = app_dir();
    [d.join("get-ffmpeg.ps1"), d.join("scripts").join("get-ffmpeg.ps1")].into_iter().find(|p| p.is_file())
}

/// Finds a program: <app>\ffmpeg\bin, <app>\ffmpeg, <app>, then PATH.
pub fn program(name: &str) -> Result<PathBuf> {
    let d = app_dir();
    let file = format!("{name}.exe");
    for p in [d.join("ffmpeg").join("bin"), d.join("ffmpeg"), d.clone()] {
        let c = p.join(&file);
        if c.is_file() {
            return Ok(c);
        }
    }
    if let Ok(path) = std::env::var("PATH") {
        for p in std::env::split_paths(&path) {
            let c = p.join(&file);
            if c.is_file() {
                return Ok(c);
            }
        }
    }
    bail!(
        "{file} not found. Run get-ffmpeg.cmd in {} to download ffmpeg, or copy ffmpeg.exe and ffprobe.exe to {}",
        d.display(),
        d.join("ffmpeg").join("bin").display()
    )
}

fn command(name: &str) -> Result<Command> {
    let mut c = Command::new(program(name)?);
    c.creation_flags(CREATE_NO_WINDOW);
    Ok(c)
}

/// Parses the YYYYMMDD build date from the first line of `ffmpeg -version`
/// (BtbN builds print it at the end, e.g. `...-20261107`).
pub fn parse_ffmpeg_build_date(line: &str) -> Option<u32> {
    let b = line.as_bytes();
    for i in 0..b.len().saturating_sub(7) {
        if b[i] == b'2' && b[i..i + 8].iter().all(u8::is_ascii_digit) {
            if let Ok(d) = line[i..i + 8].parse::<u32>() {
                return Some(d);
            }
        }
    }
    None
}

/// The build date of the installed ffmpeg, as YYYYMMDD.
pub fn ffmpeg_build_date() -> Option<u32> {
    let exe = program("ffmpeg").ok()?;
    let out = Command::new(exe).arg("-version").output().ok()?;
    let text = String::from_utf8_lossy(&out.stdout);
    parse_ffmpeg_build_date(text.lines().next()?)
}

/// The release date of the latest BtbN win64 GPL build, as YYYYMMDD.
pub fn latest_ffmpeg_build_date() -> Option<u32> {
    let script = "$r = Invoke-RestMethod 'https://api.github.com/repos/BtbN/FFmpeg-Builds/releases/latest' -Headers @{ 'User-Agent' = 'Super8Fixer' }; $r.published_at";
    let mut c = Command::new("powershell");
    c.creation_flags(CREATE_NO_WINDOW);
    let out = c.args(["-NoProfile", "-Command", script]).output().ok()?;
    if !out.status.success() {
        return None;
    }
    let text = String::from_utf8_lossy(&out.stdout);
    let date = text.trim().get(0..10)?;
    let digits: String = date.chars().filter(|c| c.is_ascii_digit()).collect();
    digits.parse().ok()
}

#[derive(Clone, Debug)]
pub struct VideoInfo {
    pub path: String,
    pub w: usize,
    pub h: usize,
    pub fps: f64,
    /// frame rate as a fraction for ffmpeg (-r), e.g. "25/1"
    pub fps_text: String,
    pub duration: f64,
    /// estimated number of frames
    pub n: usize,
    pub audio: bool,
    /// the picture uses the full 0-255 range (pc / yuvj); otherwise TV range 16-235
    pub full_range: bool,
    /// black bars on the sides: only this part of the frame (x, width) is read and processed;
    /// `w` is then the width of that part, and the bars are put back when the video is written
    pub bars: Option<(usize, usize)>,
    /// width of the whole frame (with the bars)
    pub full_w: usize,
}

impl VideoInfo {
    pub fn read(path: &str) -> Result<VideoInfo> {
        if !Path::new(path).is_file() {
            bail!("File not found: {path}");
        }
        let o = command("ffprobe")?
            .args(["-v", "error", "-print_format", "json", "-show_streams", "-show_format"])
            .arg(path)
            .output()
            .context("ffprobe did not start")?;
        if !o.status.success() {
            bail!("Cannot read the video: {path}\n{}", String::from_utf8_lossy(&o.stderr));
        }
        let j: serde_json::Value = serde_json::from_slice(&o.stdout)?;
        let streams = j["streams"].as_array().cloned().unwrap_or_default();
        let v = streams.iter().find(|s| s["codec_type"] == "video").ok_or_else(|| anyhow!("The file has no video stream: {path}"))?;
        let w = v["width"].as_u64().unwrap_or(0) as usize;
        let h = v["height"].as_u64().unwrap_or(0) as usize;
        let fraction = |s: &str| -> (u64, u64) {
            let mut o = s.split('/');
            (o.next().and_then(|x| x.parse().ok()).unwrap_or(0), o.next().and_then(|x| x.parse().ok()).unwrap_or(1).max(1))
        };
        let (mut a, mut b) = fraction(v["avg_frame_rate"].as_str().unwrap_or("0/1"));
        if a == 0 {
            (a, b) = fraction(v["r_frame_rate"].as_str().unwrap_or("25/1"));
        }
        if a == 0 {
            (a, b) = (25, 1);
        }
        let fps = a as f64 / b as f64;
        let mut duration: f64 = v["duration"].as_str().and_then(|s| s.parse().ok()).unwrap_or(0.0);
        if duration == 0.0 {
            duration = j["format"]["duration"].as_str().and_then(|s| s.parse().ok()).unwrap_or(0.0);
        }
        let n = v["nb_frames"].as_str().and_then(|s| s.parse().ok()).unwrap_or((duration * fps).round() as usize);
        let audio = streams.iter().any(|s| s["codec_type"] == "audio");
        let full_range = v["color_range"] == "pc" || v["pix_fmt"].as_str().is_some_and(|p| p.starts_with("yuvj"));
        if w == 0 || h == 0 {
            bail!("Could not determine the video size: {path}");
        }
        Ok(VideoInfo { path: path.to_string(), w, h, fps, fps_text: format!("{a}/{b}"), duration, n, audio, full_range, bars: None, full_w: w })
    }

    /// Only the picture between the black side bars is read from now on.
    pub fn use_bars(&mut self, x: usize, w: usize) {
        self.bars = Some((x, w));
        self.w = w;
    }

    /// ffmpeg filter that cuts the bars off a frame read from the file.
    fn bar_filter(&self) -> Option<String> {
        self.bars.map(|(x, w)| format!("crop={w}:{}:{x}:0", self.h))
    }

    /// ffmpeg filter that puts the bars back around a written frame (`out_w` x `out_h`), centred.
    /// `scale` is the output upscale factor (the frame was scaled by it already).
    pub fn pad_filter(&self, scale: usize) -> Option<String> {
        let s = scale.clamp(1, 4);
        self.bars.map(|_| format!("pad={}:{}:(ow-iw)/2:(oh-ih)/2:black", self.full_w * s, self.h * s))
    }
}

/// Finds black bars on the left and the right of the picture (a 4:3 film in a 16:9 video).
/// A column belongs to a bar when it stays dark in nearly all of 15 frames spread over the video.
/// Returns (x, width) of the picture between the bars, None when there are no clear bars on both sides.
pub fn detect_side_bars(v: &VideoInfo) -> Option<(usize, usize)> {
    const SW: usize = 480;
    const SAMPLES: usize = 15;
    const DARK: u8 = 32;
    if v.w < 64 || v.h < 64 || v.duration <= 0.0 {
        return None;
    }
    let sh = (SW * v.h / v.w).max(2) / 2 * 2;
    let filter = format!("scale={SW}:{sh}:flags=area");
    let mut brightest: Vec<Vec<u8>> = vec![Vec::new(); SW];
    for k in 0..SAMPLES {
        let t = v.duration * (k as f64 + 0.5) / SAMPLES as f64;
        let Ok(mut r) = Reader::open(&v.path, Some(&filter), "gray", SW * sh, Some(t), Some(1)) else { return None };
        if let Some(f) = r.next_frame() {
            for (x, col) in brightest.iter_mut().enumerate() {
                col.push((0..sh).map(|y| f[y * SW + x]).max().unwrap_or(0));
            }
        }
    }
    if brightest[0].len() < SAMPLES / 2 {
        return None;
    }
    let dark: Vec<bool> = brightest
        .into_iter()
        .map(|mut c| {
            c.sort_unstable();
            c[c.len() * 9 / 10] < DARK
        })
        .collect();
    bars_from_dark_columns(&dark).map(|(a, b)| {
        // one column of margin on both sides (the edge of a bar is soft), even numbers for x264
        let x = ((a + 1) * v.w / SW).div_ceil(2) * 2;
        let end = ((SW - b - 1) * v.w / SW) / 2 * 2;
        (x, end.saturating_sub(x))
    })
}

/// (dark columns on the left, on the right) when both sides have a bar of at least 2 % of the width.
fn bars_from_dark_columns(dark: &[bool]) -> Option<(usize, usize)> {
    let n = dark.len();
    let left = dark.iter().take_while(|&&d| d).count();
    let right = dark.iter().rev().take_while(|&&d| d).count();
    (left >= n / 50 && right >= n / 50 && left + right < n / 2).then_some((left, right))
}

/// Raw frame reader: every frame is `size` bytes.
pub struct Reader {
    child: Child,
    out: ChildStdout,
    pub size: usize,
}

impl Reader {
    /// Frames of the video `v`: only the picture between its black side bars when it has them.
    /// `filter`: ffmpeg -vf after that (e.g. "scale=64:540:flags=area"), `pix_fmt`: "rgb24", "gray" or "yuv420p".
    pub fn new(v: &VideoInfo, filter: Option<&str>, pix_fmt: &str, size: usize, start_s: Option<f64>, max_frames: Option<usize>) -> Result<Reader> {
        let vf = match (v.bar_filter(), filter) {
            (Some(b), Some(f)) => Some(format!("{b},{f}")),
            (b, f) => b.or_else(|| f.map(str::to_string)),
        };
        Reader::open(&v.path, vf.as_deref(), pix_fmt, size, start_s, max_frames)
    }

    /// Frames of the file `path` as they are.
    pub fn open(path: &str, filter: Option<&str>, pix_fmt: &str, size: usize, start_s: Option<f64>, max_frames: Option<usize>) -> Result<Reader> {
        let mut c = command("ffmpeg")?;
        c.args(["-v", "error"]);
        if let Some(a) = start_s {
            c.args(["-ss", &format!("{a:.4}")]);
        }
        c.arg("-i").arg(path);
        if let Some(n) = max_frames {
            c.args(["-frames:v", &n.to_string()]);
        }
        if let Some(s) = filter {
            c.args(["-vf", s]);
        }
        c.args(["-f", "rawvideo", "-pix_fmt", pix_fmt, "-"]);
        let mut child = c.stdout(Stdio::piped()).stderr(Stdio::null()).stdin(Stdio::null()).spawn().context("ffmpeg did not start")?;
        let out = child.stdout.take().unwrap();
        Ok(Reader { child, out, size })
    }

    /// Reads the next frame into `buf`; false when the video has ended.
    pub fn read(&mut self, buf: &mut [u8]) -> bool {
        self.out.read_exact(&mut buf[..self.size]).is_ok()
    }

    pub fn next_frame(&mut self) -> Option<Vec<u8>> {
        let mut b = vec![0u8; self.size];
        if self.read(&mut b) { Some(b) } else { None }
    }
}

impl Drop for Reader {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

/// x264 writer; audio is copied from the source when one is given. `filter` is an ffmpeg video
/// filter applied to the frames before encoding (scaling, rotation), in the same encoding pass.
pub struct Writer {
    child: Child,
    stdin: Option<ChildStdin>,
    path: String,
}

impl Writer {
    pub fn new(path: &str, v: &VideoInfo, crf: u32, preset: &str, audio_source: Option<&str>, filter: Option<&str>) -> Result<Writer> {
        let mut c = command("ffmpeg")?;
        c.args(["-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", &format!("{}x{}", v.w, v.h), "-r", &v.fps_text, "-i", "-"]);
        if let Some(a) = audio_source {
            c.arg("-i").arg(a).args(["-map", "0:v", "-map", "1:a", "-c:a", "copy"]);
        }
        if let Some(f) = filter {
            c.args(["-vf", f]);
        }
        c.args(["-c:v", "libx264", "-crf", &crf.to_string(), "-preset", preset, "-pix_fmt", "yuv420p", "-movflags", "+faststart"]);
        c.arg(path);
        let mut child = c.stdin(Stdio::piped()).stdout(Stdio::null()).stderr(Stdio::piped()).spawn().context("ffmpeg did not start")?;
        let stdin = child.stdin.take();
        Ok(Writer { child, stdin, path: path.to_string() })
    }

    pub fn write(&mut self, frame: &[u8]) -> Result<()> {
        self.stdin.as_mut().unwrap().write_all(frame).map_err(|e| anyhow!("Writing the video was interrupted ({}): {e}", self.path))
    }

    pub fn finish(mut self) -> Result<()> {
        drop(self.stdin.take());
        let mut err = String::new();
        if let Some(mut e) = self.child.stderr.take() {
            let _ = e.read_to_string(&mut err);
        }
        let s = self.child.wait()?;
        if !s.success() {
            bail!("ffmpeg failed ({}): {}", self.path, err.trim());
        }
        Ok(())
    }
}

/// Time to seek to so that a reader starts exactly at video frame `i`: half a frame early, as a
/// time right on a frame boundary can round to either side.
pub fn seek_time(i: usize, fps: f64) -> Option<f64> {
    (i > 0).then(|| (i as f64 - 0.5) / fps)
}

/// "mm:ss.ss"
pub fn timestamp(i: usize, fps: f64) -> String {
    let s = i as f64 / fps;
    format!("{:02}:{:05.2}", (s / 60.0).floor() as u64, s % 60.0)
}

/// "03:37-03:44" or "217.5-224" -> (first frame, end frame)
pub fn parse_range(v: &str, fps: f64) -> Result<(usize, usize)> {
    let secs = |s: &str| -> Result<f64> {
        let mut t = 0.0;
        for (k, o) in s.trim().split(':').rev().enumerate() {
            t += o.trim().parse::<f64>().map_err(|_| anyhow!("invalid time: {s}"))? * 60f64.powi(k as i32);
        }
        Ok(t)
    };
    let (a, b) = v.split_once('-').ok_or_else(|| anyhow!("range must be START-END, e.g. 03:37-03:44: {v}"))?;
    Ok(((secs(a)? * fps) as usize, (secs(b)? * fps) as usize + 1))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_the_btbn_build_date() {
        let line = "ffmpeg version N-128560-g967f0ffb10-20261107 Copyright (c) 2000-2026 the FFmpeg developers";
        assert_eq!(parse_ffmpeg_build_date(line), Some(20261107));
    }

    #[test]
    fn side_bars_need_a_dark_edge_on_both_sides() {
        let cols = |l: usize, r: usize| -> Vec<bool> { (0..100).map(|x| x < l || x >= 100 - r).collect() };
        assert_eq!(bars_from_dark_columns(&cols(12, 12)), Some((12, 12)));
        assert_eq!(bars_from_dark_columns(&cols(12, 0)), None);
        assert_eq!(bars_from_dark_columns(&cols(1, 1)), None);
        // a dark picture is not a bar
        assert_eq!(bars_from_dark_columns(&cols(40, 40)), None);
    }

    #[test]
    fn the_bars_are_cut_on_reading_and_put_back_on_writing() {
        let mut v = VideoInfo { path: String::new(), w: 1920, h: 1080, fps: 17.0, fps_text: "17/1".into(), duration: 1.0, n: 17, audio: false, full_range: false, bars: None, full_w: 1920 };
        assert_eq!(v.bar_filter(), None);
        assert_eq!(v.pad_filter(1), None);
        v.use_bars(234, 1452);
        assert_eq!(v.w, 1452);
        assert_eq!(v.bar_filter().as_deref(), Some("crop=1452:1080:234:0"));
        assert_eq!(v.pad_filter(1).as_deref(), Some("pad=1920:1080:(ow-iw)/2:(oh-ih)/2:black"));
        assert_eq!(v.pad_filter(2).as_deref(), Some("pad=3840:2160:(ow-iw)/2:(oh-ih)/2:black"));
    }

    #[test]
    fn parses_a_version_without_a_date() {
        assert_eq!(parse_ffmpeg_build_date("ffmpeg version 6.1.1"), None);
    }
}

