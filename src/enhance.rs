//! Picture enhancement after the slip repair: dust and dirt removal and colour restoration.
//!
//! Dust, hairs and dirt on film are in one film frame only. A spot is removed where the frame is
//! clearly darker (or brighter) than both its previous and next film frame while those two agree
//! with each other; the neighbours are aligned to the frame first. Only small spots are touched, so
//! moving objects are left alone.
//!
//! Colour restoration stretches every colour channel between its darkest and brightest values,
//! which removes the colour cast of faded film (typically red or magenta) and restores contrast.
//! The levels are measured per frame and smoothed over each scene, so that the picture does not flicker.
//!
//! Faded film often has a cast that changes with brightness (red shadows, green highlights): the
//! dye layers fade differently. *Restore faded* corrects every channel with a tone curve: the
//! brightness distribution of each channel is moved towards the common one at nine points from the
//! shadows to the highlights, which neutralises such a cast as well.
//!
//! Faded film can flicker: the exposure drifts from frame to frame even when nothing moves. The
//! deflicker stage measures the median brightness of every frame, smooths it over each scene, and
//! shifts each frame towards that trend in steps of a few grey levels at most. Slow changes such as
//! fades survive; the fast frame-to-frame jumps are removed.
//!
//! Debanding smooths long flat runs that end in a single-level step (false contours on skies, walls,
//! skin) into gentle gradients, without touching grain or sharp edges.

use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use anyhow::Result;

use crate::video::{Reader, VideoInfo, seek_time};

#[derive(Serialize, Deserialize, Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Colour {
    Off,
    /// cast removal and contrast, close to the original look
    Natural,
    /// stronger contrast and saturation
    Vivid,
    /// per-channel tone curves: also removes a cast that changes with brightness (faded dyes)
    #[default]
    Restore,
}

impl Colour {
    pub const ALL: [Colour; 4] = [Colour::Off, Colour::Natural, Colour::Vivid, Colour::Restore];
    pub fn label(self) -> &'static str {
        match self {
            Colour::Off => "Off",
            Colour::Natural => "Natural",
            Colour::Vivid => "Vivid",
            Colour::Restore => "Restore faded",
        }
    }
    pub fn parse(s: &str) -> Option<Colour> {
        if s.eq_ignore_ascii_case("restore") {
            return Some(Colour::Restore);
        }
        Colour::ALL.into_iter().find(|c| c.label().eq_ignore_ascii_case(s))
    }
}

#[derive(Clone, Copy, Debug)]
pub struct EnhanceSettings {
    pub dust: bool,
    /// dust sensitivity, 0.5 (only clear spots) .. 2.0 (also faint ones)
    pub dust_strength: f32,
    pub colour: Colour,
    /// temporal noise reduction
    pub denoise: bool,
    /// how strongly, 0.5 (gentle) .. 2.0 (strong)
    pub denoise_strength: f32,
    /// exposure flicker correction: shift every frame towards the trend of its brightness
    pub deflicker: bool,
    /// how strongly, 0.5 (gentle) .. 2.0 (strong)
    pub deflicker_strength: f32,
    /// remove banding: long flat runs that end in a single-level step
    pub deband: bool,
}

impl Default for EnhanceSettings {
    fn default() -> Self {
        EnhanceSettings { dust: true, dust_strength: 1.0, colour: Colour::default(), denoise: false, denoise_strength: 1.0, deflicker: false, deflicker_strength: 1.0, deband: false }
    }
}

impl EnhanceSettings {
    pub fn active(&self) -> bool {
        self.dust || self.denoise || self.colour != Colour::Off || self.deflicker || self.deband
    }

    /// The neighbouring frames are needed (dust removal, noise reduction).
    fn needs_neighbours(&self) -> bool {
        self.dust || self.denoise
    }
}

// ---------------------------------------------------------------------------------------------
// Colour
// ---------------------------------------------------------------------------------------------

const SW: usize = 160; // size of the copy the colour levels are measured on
const SH: usize = 120;
const SCENE_CUT: f64 = 0.35; // colour-histogram difference that starts a new scene
const LEVEL_SMOOTHING: f64 = 12.0; // frames

/// Points of the brightness distribution of a channel used by the tone curves (shares).
const QP: [f64; 9] = [0.005, 0.03, 0.10, 0.25, 0.50, 0.75, 0.90, 0.97, 0.995];
/// How far *Restore faded* moves every channel towards the common distribution.
/// 0.6 shifted a strongly saturated red sweater about 6 degrees toward pink (blue +22 levels);
/// 0.4 keeps most of the cast correction while limiting that shift to about 3-4 degrees.
const RESTORE: f32 = 0.4;
/// ...at most this many levels...
const MAX_MOVE: f32 = 30.0;
/// ...and fully only above this level (the deep shadows stay as they are).
const SHADOW: f32 = 48.0;

/// Deflicker: smooth the frame median luma over this many frames (sigma).
const FLICKER_SMOOTHING: f64 = 14.0;
/// Deflicker: do not correct frames darker than this median luma.
const FLICKER_MIN: f32 = 12.0;
/// Deflicker: gain will be clamped to this range even before strength scaling.
const FLICKER_GAIN_CLAMP: (f32, f32) = (0.75, 1.33);

/// Debanding: max flat-range in a 5x5 neighbourhood (gray levels) that is smoothed.
const DEBAND_RANGE: f32 = 3.0;
/// Debanding: neighbourhood radius for min/max and mean.
const DEBAND_RADIUS: usize = 2;

/// Colour levels of one frame: per channel the 0.5 % and 99.5 % points, and the points QP.
#[derive(Clone, Copy, Debug)]
pub struct Levels {
    lo: [f32; 3],
    hi: [f32; 3],
    q: [[f32; 9]; 3],
    /// exposure gain of the frame (deflicker), 1 = no change
    pub gain: f32,
}

impl Default for Levels {
    fn default() -> Self {
        Levels { lo: [0.0; 3], hi: [0.0; 3], q: [[0.0; 9]; 3], gain: 1.0 }
    }
}

fn measure_levels(rgb: &[u8]) -> (Levels, [f64; 48], f32) {
    let mut hist = [[0u32; 256]; 3];
    let mut luma = [0u32; 256];
    let n = (rgb.len() / 3) as u32;
    for p in rgb.chunks_exact(3) {
        for c in 0..3 {
            hist[c][p[c] as usize] += 1;
        }
        let l = (0.299 * p[0] as f32 + 0.587 * p[1] as f32 + 0.114 * p[2] as f32).round() as usize;
        luma[l.clamp(0, 255)] += 1;
    }
    let point = |h: &[u32; 256], q: f64| -> f32 {
        let target = (q * n as f64) as u32;
        let mut acc = 0;
        for (v, &k) in h.iter().enumerate() {
            acc += k;
            if acc > target {
                return v as f32;
            }
        }
        255.0
    };
    let mut l = Levels::default();
    let mut coarse = [0f64; 48];
    for c in 0..3 {
        for (k, &share) in QP.iter().enumerate() {
            l.q[c][k] = point(&hist[c], share);
        }
        l.lo[c] = l.q[c][0];
        l.hi[c] = l.q[c][8];
        for (v, &k) in hist[c].iter().enumerate() {
            coarse[c * 16 + v / 16] += k as f64 / n as f64;
        }
    }
    // median luma for deflicker
    let target = n / 2;
    let mut acc = 0u32;
    let mut median = 128f32;
    for (v, &k) in luma.iter().enumerate() {
        acc += k;
        if acc > target {
            median = v as f32;
            break;
        }
    }
    (l, coarse, median)
}

/// Colour levels for frames start..start+count (to the end when None), smoothed within scenes.
pub fn colour_levels(v: &VideoInfo, start: usize, count: Option<usize>) -> Result<Vec<Levels>> {
    let filter = format!("scale={SW}:{SH}:flags=area");
    let mut r = Reader::new(v, Some(&filter), "rgb24", SW * SH * 3, seek_time(start, v.fps), count)?;
    let mut raw = Vec::with_capacity(v.n + 16);
    let mut cut = Vec::with_capacity(v.n + 16);
    let mut medians = Vec::with_capacity(v.n + 16);
    let mut prev: Option<[f64; 48]> = None;
    while let Some(b) = r.next_frame() {
        let (l, h, median) = measure_levels(&b);
        let d = prev.map(|p| p.iter().zip(h.iter()).map(|(a, b)| (a - b).abs()).sum::<f64>() / 6.0).unwrap_or(1.0);
        cut.push(d > SCENE_CUT);
        raw.push(l);
        medians.push(median);
        prev = Some(h);
        if raw.len() % 500 == 0 {
            crate::check_stop()?;
            let total = count.unwrap_or(v.n);
            crate::progress(&format!("Measuring colours: {} / {total} frames", raw.len()), raw.len(), total.max(raw.len()));
        }
    }
    let gains = flicker_gains(&medians, &cut);
    let mut out = smooth_levels(&raw, &cut);
    for (l, g) in out.iter_mut().zip(gains) {
        l.gain = g;
    }
    Ok(out)
}

/// Gaussian smoothing of the levels inside each scene.
fn smooth_levels(raw: &[Levels], cut: &[bool]) -> Vec<Levels> {
    let n = raw.len();
    let mut out = raw.to_vec();
    let r = (3.0 * LEVEL_SMOOTHING) as i64;
    let k: Vec<f64> = (-r..=r).map(|i| (-0.5 * (i as f64 / LEVEL_SMOOTHING).powi(2)).exp()).collect();
    let mut starts: Vec<usize> = (0..n).filter(|&t| t == 0 || cut[t]).collect();
    starts.push(n);
    for w in starts.windows(2) {
        let (a, b) = (w[0], w[1]);
        for t in a..b {
            let (mut lo, mut hi, mut q, mut ws) = ([0f64; 3], [0f64; 3], [[0f64; 9]; 3], 0f64);
            for (j, kv) in k.iter().enumerate() {
                let at = t as i64 + j as i64 - r;
                if at < a as i64 || at >= b as i64 {
                    continue;
                }
                let l = &raw[at as usize];
                for c in 0..3 {
                    lo[c] += kv * l.lo[c] as f64;
                    hi[c] += kv * l.hi[c] as f64;
                    for (s, v) in q[c].iter_mut().zip(&l.q[c]) {
                        *s += kv * *v as f64;
                    }
                }
                ws += kv;
            }
            for c in 0..3 {
                out[t].lo[c] = (lo[c] / ws) as f32;
                out[t].hi[c] = (hi[c] / ws) as f32;
                for k in 0..9 {
                    out[t].q[c][k] = (q[c][k] / ws) as f32;
                }
            }
        }
    }
    out
}

/// Gain per frame that brings its median luma towards the smoothed trend of its scene.
/// Slow changes (fades, pans across uneven lighting) stay in the trend and are kept; the fast
/// frame-to-frame jumps are removed. Returns 1.0 for frames too dark to judge.
pub fn flicker_gains(med: &[f32], cut: &[bool]) -> Vec<f32> {
    let n = med.len();
    let mut out = vec![1.0f32; n];
    if n == 0 {
        return out;
    }
    let r = (3.0 * FLICKER_SMOOTHING) as i64;
    let k: Vec<f64> = (-r..=r).map(|i| (-0.5 * (i as f64 / FLICKER_SMOOTHING).powi(2)).exp()).collect();
    let mut starts: Vec<usize> = (0..n).filter(|&t| t == 0 || cut[t]).collect();
    starts.push(n);
    for w in starts.windows(2) {
        let (a, b) = (w[0], w[1]);
        for t in a..b {
            let m = med[t];
            if m < FLICKER_MIN {
                continue;
            }
            let (mut s, mut ws) = (0f64, 0f64);
            for (j, kv) in k.iter().enumerate() {
                let at = t as i64 + j as i64 - r;
                if at < a as i64 || at >= b as i64 {
                    continue;
                }
                s += kv * med[at as usize] as f64;
                ws += kv;
            }
            let trend = (s / ws) as f32;
            if trend < FLICKER_MIN {
                continue;
            }
            out[t] = (trend / m).clamp(FLICKER_GAIN_CLAMP.0, FLICKER_GAIN_CLAMP.1);
        }
    }
    out
}

/// Applies the deflicker exposure gain, blended by `strength` (0.5 gentle .. 2 strong).
pub fn apply_flicker(frame: &mut [u8], w: usize, gain: f32, strength: f32) {
    let g = (1.0 + strength.clamp(0.25, 4.0) * (gain - 1.0)).clamp(FLICKER_GAIN_CLAMP.0, FLICKER_GAIN_CLAMP.1);
    if (g - 1.0).abs() < 0.002 {
        return;
    }
    let mut lut = [0u8; 256];
    for (v, o) in lut.iter_mut().enumerate() {
        *o = ((v as f32 * g).round() as u16).min(255) as u8;
    }
    frame.par_chunks_mut(w * 3).for_each(|row| {
        for p in row.chunks_exact_mut(3) {
            p[0] = lut[p[0] as usize];
            p[1] = lut[p[1] as usize];
            p[2] = lut[p[2] as usize];
        }
    });
}

// ---------------------------------------------------------------------------------------------
// Debanding
// ---------------------------------------------------------------------------------------------

/// Separable box mean of a `w` x `h` plane over `2r+1` neighbourhoods (edges repeat).
fn box_mean(a: &[f32], w: usize, h: usize, r: usize) -> Vec<f32> {
    if r == 0 {
        return a.to_vec();
    }
    let mut rows = vec![0f32; w * h];
    rows.par_chunks_mut(w).enumerate().for_each(|(y, o)| {
        let src = &a[y * w..(y + 1) * w];
        for x in 0..w {
            let (mut s, mut n) = (0f32, 0u32);
            for xx in x.saturating_sub(r)..=(x + r).min(w - 1) {
                s += src[xx];
                n += 1;
            }
            o[x] = s / n as f32;
        }
    });
    let mut out = vec![0f32; w * h];
    out.par_chunks_mut(w).enumerate().for_each(|(y, o)| {
        for x in 0..w {
            let (mut s, mut n) = (0f32, 0u32);
            for yy in y.saturating_sub(r)..=(y + r).min(h - 1) {
                s += rows[yy * w + x];
                n += 1;
            }
            o[x] = s / n as f32;
        }
    });
    out
}

/// Separable min and max of a `w` x `h` plane over `2r+1` neighbourhoods (edges repeat).
fn box_minmax(a: &[f32], w: usize, h: usize, r: usize) -> (Vec<f32>, Vec<f32>) {
    let pass = |src: &[f32], horizontal: bool, min: bool| -> Vec<f32> {
        let mut out = vec![0f32; w * h];
        out.par_chunks_mut(w).enumerate().for_each(|(y, o)| {
            for x in 0..w {
                let (mut v, mut first) = (0f32, true);
                if horizontal {
                    for xx in x.saturating_sub(r)..=(x + r).min(w - 1) {
                        let t = src[y * w + xx];
                        if first || (min && t < v) || (!min && t > v) {
                            v = t;
                            first = false;
                        }
                    }
                } else {
                    for yy in y.saturating_sub(r)..=(y + r).min(h - 1) {
                        let t = src[yy * w + x];
                        if first || (min && t < v) || (!min && t > v) {
                            v = t;
                            first = false;
                        }
                    }
                }
                o[x] = v;
            }
        });
        out
    };
    let inner_min = pass(a, true, true);
    let inner_max = pass(a, true, false);
    (pass(&inner_min, false, true), pass(&inner_max, false, false))
}

/// Removes banding: a 5x5 neighbourhood whose gray range is at most `DEBAND_RANGE` (a flat run
/// ending in a single-level step, grain excluded) is replaced with its mean. Texture and edges
/// have a larger range and stay as they are.
pub fn deband(frame: &mut [u8], w: usize, h: usize, gray: &[f32]) {
    let r = DEBAND_RADIUS;
    let (lo, hi) = box_minmax(gray, w, h, r);
    let mean = box_mean(gray, w, h, r);
    frame.par_chunks_mut(w * 3).enumerate().for_each(|(y, row)| {
        for x in 0..w {
            let i = y * w + x;
            if hi[i] - lo[i] <= DEBAND_RANGE && mean[i] - gray[i] != 0.0 {
                // shift the colour by the same amount as the gray, so the hue stays
                let d = mean[i] - gray[i];
                for c in 0..3 {
                    row[x * 3 + c] = (row[x * 3 + c] as f32 + d).round().clamp(0.0, 255.0) as u8;
                }
            }
        }
    });
}

/// Lightweight gray plane from RGB.
fn quick_gray(rgb: &[u8]) -> Vec<f32> {
    rgb.par_chunks(3).map(|p| 0.299 * p[0] as f32 + 0.587 * p[1] as f32 + 0.114 * p[2] as f32).collect()
}

/// Levels measured from a few frames (for the preview).
pub fn levels_of(frames: &[&[u8]], w: usize, h: usize) -> Levels {
    let mut sum = Levels::default();
    for f in frames {
        let im = image::RgbImage::from_raw(w as u32, h as u32, f.to_vec()).unwrap();
        let small = image::imageops::resize(&im, SW as u32, SH as u32, image::imageops::FilterType::Triangle);
        let (l, _, _) = measure_levels(small.as_raw());
        for c in 0..3 {
            sum.lo[c] += l.lo[c] / frames.len() as f32;
            sum.hi[c] += l.hi[c] / frames.len() as f32;
            for k in 0..9 {
                sum.q[c][k] += l.q[c][k] / frames.len() as f32;
            }
        }
    }
    sum
}

/// Per-channel tone curves of *Restore faded*: every channel is stretched to 8..247 and moved
/// `strength` of the way towards the common distribution (the mean of the three channels) at the
/// points QP. A channel's range counts as at least 255 / 2.5 (a dark or flat channel is not
/// stretched without limit).
fn restore_lut(l: &Levels, strength: f32) -> [[f32; 256]; 3] {
    // the ends of every channel as in Natural: a nearly black or white channel keeps the range of
    // the others, so that a dark channel is not stretched into a colour that was never there
    let mut q = l.q;
    let mean_lo = (q[0][0] + q[1][0] + q[2][0]) / 3.0;
    let mean_hi = (q[0][8] + q[1][8] + q[2][8]) / 3.0;
    for qc in q.iter_mut() {
        qc[0] = qc[0].min(mean_lo + 40.0);
        qc[8] = qc[8].max(mean_hi - 40.0).max(qc[0] + 255.0 / 2.5);
        for k in 1..9 {
            qc[k] = qc[k].max(qc[k - 1] + 0.5);
        }
        for k in (1..8).rev() {
            qc[k] = qc[k].min(qc[k + 1] - 0.5);
        }
    }
    let mut target = [0f32; 9];
    for k in 0..9 {
        target[k] = (q[0][k] + q[1][k] + q[2][k]) / 3.0;
    }
    let span = (target[8] - target[0]).max(1.0);
    let target = target.map(|t| 8.0 + (t - target[0]) / span * 239.0);
    let interp = |v: f32, xs: &[f32], ys: &[f32]| -> f32 {
        if v <= xs[0] {
            return ys[0];
        }
        for k in 1..xs.len() {
            if v <= xs[k] {
                return ys[k - 1] + (v - xs[k - 1]) / (xs[k] - xs[k - 1]) * (ys[k] - ys[k - 1]);
            }
        }
        ys[ys.len() - 1]
    };
    let mut lut = [[0f32; 256]; 3];
    for c in 0..3 {
        for v in 0..256 {
            let x = v as f32;
            let matched = interp(x, &q[c], &target);
            let stretched = interp(x, &[q[c][0], q[c][8]], &[8.0, 247.0]);
            // the curve moves a channel at most MAX_MOVE levels (a scene of one strong colour is
            // not turned into its opposite), and not in the deep shadows, where a faded channel
            // has no picture left and lifting it would only colour the black
            let shadow = (stretched / SHADOW).clamp(0.0, 1.0);
            let shadow = shadow * shadow * (3.0 - 2.0 * shadow);
            lut[c][v] = stretched + strength * shadow * (matched - stretched).clamp(-MAX_MOVE, MAX_MOVE);
        }
    }
    lut
}

/// Applies the colour restoration in place.
pub fn apply_colour(frame: &mut [u8], w: usize, l: &Levels, mode: Colour) {
    if mode == Colour::Restore {
        let lut = restore_lut(l, RESTORE);
        apply_lut(frame, w, &lut, 1.1);
        return;
    }
    let (target, blend, sat, curve) = match mode {
        Colour::Off | Colour::Restore => return,
        Colour::Natural => ((8.0, 247.0), 0.8f32, 1.12f32, 0.0f32),
        Colour::Vivid => ((2.0, 253.0), 1.0, 1.3, 0.25),
    };
    // per-channel lookup table: stretch, at most 2.5x gain (dark or flat scenes stay natural)
    let mut lut = [[0f32; 256]; 3];
    let mean_lo = (l.lo[0] + l.lo[1] + l.lo[2]) / 3.0;
    let mean_hi = (l.hi[0] + l.hi[1] + l.hi[2]) / 3.0;
    for c in 0..3 {
        // a nearly black or white channel keeps the range of the others (a cast is removed, not invented)
        let lo = l.lo[c].min(mean_lo + 40.0);
        let hi = l.hi[c].max(mean_hi - 40.0).max(lo + 255.0 / 2.5);
        for v in 0..256 {
            let x = ((v as f32 - lo) / (hi - lo)).clamp(0.0, 1.0);
            let x = x + curve * (x * x * (3.0 - 2.0 * x) - x); // gentle S-curve
            let s = target.0 + x * (target.1 - target.0);
            lut[c][v] = v as f32 + blend * (s - v as f32);
        }
    }
    apply_lut(frame, w, &lut, sat);
}

/// Per-channel lookup tables and a saturation change around the luma.
fn apply_lut(frame: &mut [u8], w: usize, lut: &[[f32; 256]; 3], sat: f32) {
    frame.par_chunks_mut(w * 3).for_each(|row| {
        for p in row.chunks_exact_mut(3) {
            let r = lut[0][p[0] as usize];
            let g = lut[1][p[1] as usize];
            let b = lut[2][p[2] as usize];
            let y = 0.299 * r + 0.587 * g + 0.114 * b;
            p[0] = (y + sat * (r - y)).round().clamp(0.0, 255.0) as u8;
            p[1] = (y + sat * (g - y)).round().clamp(0.0, 255.0) as u8;
            p[2] = (y + sat * (b - y)).round().clamp(0.0, 255.0) as u8;
        }
    });
}

// ---------------------------------------------------------------------------------------------
// Dust and dirt
// ---------------------------------------------------------------------------------------------

const MW: usize = 480; // alignment resolution
const DUST_DIFF: f32 = 40.0; // a spot differs this much from both neighbours (gray levels, strength 1)
const AGREE: f32 = 8.0; // ...while the neighbours differ at most this much from each other
const MAX_AREA: f64 = 0.0006; // largest spot as a share of the picture area
const MIN_AREA: f64 = 0.000015; // smallest spot (10 px in a 960 x 720 picture); smaller ones are grain
const MAX_SIDE: f64 = 0.05; // largest spot side as a share of the picture width
const GROW: usize = 2; // the mask is grown by this many pixels around a spot
const MIN_FILL: f32 = 0.35; // a spot fills at least this share of its bounding box
const MAX_RESIDUAL: f32 = 9.0; // a neighbour is used only if it lines up this well (mean gray difference)

fn gray_full(rgb: &[u8]) -> Vec<f32> {
    rgb.par_chunks(3 * 1024).flat_map_iter(|c| c.chunks_exact(3).map(|p| (p[0] as f32 + p[1] as f32 + p[2] as f32) / 3.0)).collect()
}

/// Small gray copy for alignment (area average).
fn small_gray(rgb: &[u8], w: usize, h: usize) -> (Vec<f32>, usize, usize) {
    let mh = (h * MW / w).max(8);
    let mut g = vec![0f32; MW * mh];
    let (fx, fy) = (w as f32 / MW as f32, h as f32 / mh as f32);
    for y in 0..mh {
        for x in 0..MW {
            let (x0, y0) = ((x as f32 * fx) as usize, (y as f32 * fy) as usize);
            let x1 = (((x + 1) as f32 * fx) as usize).min(w).max(x0 + 1);
            let y1 = (((y + 1) as f32 * fy) as usize).min(h).max(y0 + 1);
            let mut s = 0f32;
            for yy in (y0..y1).step_by(2) {
                for xx in (x0..x1).step_by(2) {
                    let p = (yy * w + xx) * 3;
                    s += rgb[p] as f32 + rgb[p + 1] as f32 + rgb[p + 2] as f32;
                }
            }
            let n = (y1 - y0).div_ceil(2) * (x1 - x0).div_ceil(2);
            g[y * MW + x] = s / (3 * n) as f32;
        }
    }
    (g, MW, mh)
}

/// Integer translation (dx, dy) at full resolution so that `other(x - d)` matches `cur(x)`,
/// found coarse-to-fine on small copies; also returns the mean difference after alignment.
fn align(cur: &(Vec<f32>, usize, usize), other: &(Vec<f32>, usize, usize), scale: f32) -> ((i64, i64), f32) {
    let (a, w, h) = (&cur.0, cur.1, cur.2);
    let b = &other.0;
    let cost = |dx: i64, dy: i64, step: usize| -> f32 {
        let (mut e, mut n) = (0f32, 0usize);
        for y in (h / 10..h * 9 / 10).step_by(step) {
            let sy = y as i64 - dy;
            if sy < 0 || sy >= h as i64 {
                continue;
            }
            for x in (w / 10..w * 9 / 10).step_by(step) {
                let sx = x as i64 - dx;
                if sx < 0 || sx >= w as i64 {
                    continue;
                }
                e += (a[y * w + x] - b[sy as usize * w + sx as usize]).abs();
                n += 1;
            }
        }
        if n == 0 { f32::INFINITY } else { e / n as f32 }
    };
    let mut best = (cost(0, 0, 4), 0i64, 0i64);
    for dy in (-12..=12).step_by(2) {
        for dx in (-12..=12).step_by(2) {
            let e = cost(dx, dy, 4);
            if e < best.0 {
                best = (e, dx, dy);
            }
        }
    }
    let (cx, cy) = (best.1, best.2);
    let mut fine = (cost(cx, cy, 2), cx, cy);
    for dy in cy - 1..=cy + 1 {
        for dx in cx - 1..=cx + 1 {
            let e = cost(dx, dy, 2);
            if e < fine.0 {
                fine = (e, dx, dy);
            }
        }
    }
    (((fine.1 as f32 * scale).round() as i64, (fine.2 as f32 * scale).round() as i64), fine.0)
}

/// Removes dust and dirt from `cur` using the previous and next frames (already repaired),
/// `prevs` = [t-1, t-2], `nexts` = [t+1, t+2]. Returns the number of removed spots.
fn remove_dust(cur: &mut [u8], c: &Frame, prevs: &[Option<&Frame>], nexts: &[Option<&Frame>], w: usize, h: usize, strength: f32) -> usize {
    let scale = w as f32 / MW as f32;
    let gc = &c.gray;
    let (Some((p, dp)), Some((n, dn))) = (pick(c, prevs, w, h, scale), pick(c, nexts, w, h, scale)) else {
        return 0;
    };
    // pixel index of (x, y) in a neighbour shifted by d (edges repeat)
    let at = |x: usize, y: usize, d: (i64, i64)| -> usize {
        let sx = (x as i64 - d.0).clamp(0, w as i64 - 1) as usize;
        let sy = (y as i64 - d.1).clamp(0, h as i64 - 1) as usize;
        sy * w + sx
    };
    let t = DUST_DIFF / strength.clamp(0.3, 3.0);
    let border = (w / 100).max(4);
    let mut mask = vec![0u8; w * h];
    mask.par_chunks_mut(w).enumerate().for_each(|(y, row)| {
        if y < border || y >= h - border {
            return;
        }
        for x in border..w - border {
            let i = y * w + x;
            let (c, a, b) = (gc[i], p.gray[at(x, y, dp)], n.gray[at(x, y, dn)]);
            if (a - b).abs() > AGREE {
                continue;
            }
            let (d1, d2) = (c - a, c - b);
            if (d1 < -t && d2 < -t) || (d1 > t && d2 > t) {
                row[x] = 1;
            }
        }
    });
    // connected spots; keep only small ones
    let max_area = (MAX_AREA * (w * h) as f64) as usize;
    let max_side = (MAX_SIDE * w as f64) as usize;
    let min_area = ((MIN_AREA * (w * h) as f64) as usize).max(4);
    let mut label = vec![false; w * h];
    let mut stack = Vec::new();
    let mut spots: Vec<Vec<usize>> = Vec::new();
    for start in 0..w * h {
        if mask[start] == 0 || label[start] {
            continue;
        }
        let mut px = Vec::new();
        let (mut x0, mut x1, mut y0, mut y1) = (w, 0, h, 0);
        stack.push(start);
        label[start] = true;
        while let Some(i) = stack.pop() {
            px.push(i);
            let (x, y) = (i % w, i / w);
            (x0, x1, y0, y1) = (x0.min(x), x1.max(x), y0.min(y), y1.max(y));
            let left = if x > 0 { i - 1 } else { usize::MAX };
            let right = if x + 1 < w { i + 1 } else { usize::MAX };
            for j in [left, right, i.wrapping_sub(w), i + w] {
                if j < w * h && mask[j] == 1 && !label[j] {
                    label[j] = true;
                    stack.push(j);
                }
            }
        }
        // a single pixel is noise, a large or long area is picture content (moving objects)
        if px.len() < min_area || px.len() > max_area || x1 - x0 > max_side || y1 - y0 > max_side {
            continue;
        }
        // dust is a compact spot; thin strokes are the edges of something that moved
        let (bw, bh) = (x1 - x0 + 1, y1 - y0 + 1);
        if (px.len() as f32) < MIN_FILL * (bw * bh) as f32 || bw.max(bh) > 3 * bw.min(bh) + 3 {
            continue;
        }
        // the spot differs from its own surroundings, and the neighbours' picture fits into them
        let ring = ring_median(gc, w, h, (x0, x1, y0, y1), &label);
        let spot = px.iter().map(|&i| gc[i]).sum::<f32>() / px.len() as f32;
        let filled = px.iter().map(|&i| (p.gray[at(i % w, i / w, dp)] + n.gray[at(i % w, i / w, dn)]) / 2.0).sum::<f32>() / px.len() as f32;
        let contrast = (spot - ring).abs();
        if contrast < 0.5 * t || (filled - ring).abs() > 0.5 * contrast {
            continue;
        }
        spots.push(px);
    }
    let mut fill = vec![false; w * h];
    for s in &spots {
        for &i in s {
            let (x, y) = (i % w, i / w);
            for yy in y.saturating_sub(GROW)..(y + GROW + 1).min(h) {
                for xx in x.saturating_sub(GROW)..(x + GROW + 1).min(w) {
                    fill[yy * w + xx] = true;
                }
            }
        }
    }
    cur.par_chunks_mut(w * 3).enumerate().for_each(|(y, row)| {
        for x in 0..w {
            let i = y * w + x;
            if fill[i] {
                let (ip, inx) = (at(x, y, dp), at(x, y, dn));
                for ch in 0..3 {
                    row[x * 3 + ch] = ((p.rgb[ip * 3 + ch] as u16 + n.rgb[inx * 3 + ch] as u16) / 2) as u8;
                }
            }
        }
    });
    spots.len()
}

/// Median gray of a ring 3..6 px around the box (x0, x1, y0, y1), outside the marked pixels.
fn ring_median(g: &[f32], w: usize, h: usize, (x0, x1, y0, y1): (usize, usize, usize, usize), marked: &[bool]) -> f32 {
    let (ox0, ox1) = (x0.saturating_sub(6), (x1 + 6).min(w - 1));
    let (oy0, oy1) = (y0.saturating_sub(6), (y1 + 6).min(h - 1));
    let mut v = Vec::new();
    for y in oy0..=oy1 {
        for x in ox0..=ox1 {
            let inner = x + 3 > x0 && x < x1 + 3 && y + 3 > y0 && y < y1 + 3;
            if !inner && !marked[y * w + x] {
                v.push(g[y * w + x]);
            }
        }
    }
    if v.is_empty() {
        return 0.0;
    }
    let k = v.len() / 2;
    *v.select_nth_unstable_by(k, |a, b| a.partial_cmp(b).unwrap()).1
}

/// Refines a translation at full resolution within +-2 px; also returns the mean difference left.
fn refine_full(a: &[f32], b: &[f32], w: usize, h: usize, d: (i64, i64)) -> ((i64, i64), f32) {
    let cost = |dx: i64, dy: i64| -> f32 {
        let (mut e, mut n) = (0f32, 0usize);
        for y in (h / 8..h * 7 / 8).step_by(2) {
            let sy = (y as i64 - dy).clamp(0, h as i64 - 1) as usize;
            for x in (w / 8..w * 7 / 8).step_by(2) {
                let sx = (x as i64 - dx).clamp(0, w as i64 - 1) as usize;
                e += (a[y * w + x] - b[sy * w + sx]).abs();
                n += 1;
            }
        }
        e / n.max(1) as f32
    };
    let mut best = (cost(d.0, d.1), d);
    for dy in d.1 - 2..=d.1 + 2 {
        for dx in d.0 - 2..=d.0 + 2 {
            let e = cost(dx, dy);
            if e < best.0 {
                best = (e, (dx, dy));
            }
        }
    }
    (best.1, best.0)
}

/// The nearest neighbour in `list` that is a different film frame (18 -> 25 fps repeats frames),
/// with its translation relative to `c`.
fn pick<'a>(c: &Frame, list: &[Option<&'a Frame>], w: usize, h: usize, scale: f32) -> Option<(&'a Frame, (i64, i64))> {
    for f in list.iter().flatten() {
        let (d, e) = align(&c.small, &f.small, scale);
        if e > 1.2 {
            // a different film frame: use it only when it lines up well (no strong motion or blur)
            let (d, rest) = refine_full(&c.gray, &f.gray, w, h, d);
            return (rest < MAX_RESIDUAL).then_some((f, d));
        }
    }
    None
}

// ---------------------------------------------------------------------------------------------
// Noise
// ---------------------------------------------------------------------------------------------
//
// Film grain and video noise differ in every frame, the picture does not. Every pixel is averaged
// with the same place in the neighbouring film frames (aligned to the frame first), weighted by
// how well the neighbourhood of the pixel agrees: where something moved, the neighbour differs
// far more than the noise and takes no part, so moving things do not smear. A share of the removed
// grain is put back, so that the picture keeps the look of film instead of turning waxy.

const NR_MAX_RESIDUAL: f32 = 40.0; // a neighbour that lines up worse than this (a cut) is not used; motion is left to the weights
const GRAIN_KEEP: f32 = 0.2; // share of the removed grain that is put back

/// Mean of a w x h plane over 3 x 3 neighbourhoods (edges repeat).
fn box3(a: &[f32], w: usize, h: usize) -> Vec<f32> {
    let mut rows = vec![0f32; w * h];
    rows.par_chunks_mut(w).enumerate().for_each(|(y, o)| {
        let r = &a[y * w..(y + 1) * w];
        for x in 0..w {
            o[x] = (r[x.saturating_sub(1)] + r[x] + r[(x + 1).min(w - 1)]) / 3.0;
        }
    });
    let mut out = vec![0f32; w * h];
    out.par_chunks_mut(w).enumerate().for_each(|(y, o)| {
        let (u, c, d) = (y.saturating_sub(1), y, (y + 1).min(h - 1));
        for x in 0..w {
            o[x] = (rows[u * w + x] + rows[c * w + x] + rows[d * w + x]) / 3.0;
        }
    });
    out
}

/// Reduces the noise of `cur` (frame `c`, possibly already cleaned of dust) with the neighbouring
/// film frames `others`. Returns the noise level measured (gray levels), or None when no
/// neighbour lines up.
fn reduce_noise(cur: &mut [u8], c: &Frame, others: &[&Frame], w: usize, h: usize, strength: f32) -> Option<f32> {
    let scale = w as f32 / MW as f32;
    let at = |i: usize, d: (i64, i64)| -> usize {
        let (x, y) = ((i % w) as i64 - d.0, (i / w) as i64 - d.1);
        (y.clamp(0, h as i64 - 1) * w as i64 + x.clamp(0, w as i64 - 1)) as usize
    };
    let mut used: Vec<(&Frame, (i64, i64))> = Vec::new();
    for f in others {
        let (d, e) = align(&c.small, &f.small, scale);
        if e > NR_MAX_RESIDUAL {
            continue;
        }
        let (d, rest) = refine_full(&c.gray, &f.gray, w, h, d);
        if rest <= NR_MAX_RESIDUAL {
            used.push((f, d));
        }
    }
    if used.is_empty() {
        return None;
    }
    // the noise level: the typical difference to the neighbour that lines up best (motion only
    // raises it, so the smallest is taken); the median of |a - b| of two noisy values is 0.954 sigma
    let sigma = used
        .iter()
        .map(|(f, d)| {
            let mut v: Vec<f32> = (0..w * h).step_by(7).map(|i| (c.gray[i] - f.gray[at(i, *d)]).abs()).collect();
            let m = v.len() / 2;
            *v.select_nth_unstable_by(m, |a, b| a.partial_cmp(b).unwrap()).1 / 0.954
        })
        .fold(f32::INFINITY, f32::min)
        .clamp(0.5, 30.0);
    let scale_d = 3.0 * sigma * strength.clamp(0.25, 4.0);
    // per neighbour and pixel: how well the 3 x 3 neighbourhood agrees -> weight
    let weights: Vec<Vec<f32>> = used
        .iter()
        .map(|(f, d)| {
            let diff: Vec<f32> = (0..w * h).into_par_iter().map(|i| (c.gray[i] - f.gray[at(i, *d)]).abs()).collect();
            box3(&diff, w, h).into_par_iter().map(|m| (-(m / scale_d).powi(2)).exp()).collect()
        })
        .collect();
    cur.par_chunks_mut(w * 3).enumerate().for_each(|(y, row)| {
        for x in 0..w {
            let i = y * w + x;
            let mut sum = [row[x * 3] as f32, row[x * 3 + 1] as f32, row[x * 3 + 2] as f32];
            let own = sum;
            let mut ws = 1.0f32;
            for ((f, d), wk) in used.iter().zip(&weights) {
                let k = wk[i];
                if k < 0.01 {
                    continue;
                }
                let j = at(i, *d) * 3;
                for ch in 0..3 {
                    sum[ch] += k * f.rgb[j + ch] as f32;
                }
                ws += k;
            }
            for ch in 0..3 {
                let den = sum[ch] / ws;
                row[x * 3 + ch] = (den + GRAIN_KEEP * (own[ch] - den)).round().clamp(0.0, 255.0) as u8;
            }
        }
    });
    Some(sigma)
}

/// A frame with the gray copies the dust removal needs (computed once per frame).
struct Frame {
    rgb: Vec<u8>,
    gray: Vec<f32>,
    small: (Vec<f32>, usize, usize),
}

/// The enhancement stage of the rendering: frames go in in order, enhanced frames come out
/// REACH frames later (dust removal needs the neighbours on both sides).
pub struct Enhancer {
    s: EnhanceSettings,
    w: usize,
    h: usize,
    /// colour levels per frame from frame `level_start` on, or a single entry for every frame
    levels: Vec<Levels>,
    level_start: usize,
    /// frames first..first+len
    window: std::collections::VecDeque<Frame>,
    first: usize,
    /// index of the next frame to output
    emitted: usize,
    /// video index of the first pushed frame
    frame0: usize,
    pub spots: usize,
    /// noise level measured by the noise reduction: sum over frames, number of frames
    pub noise: (f64, usize),
}

/// Frames needed before and after a frame for the dust removal.
pub const REACH: usize = 2;

impl Enhancer {
    /// `first_frame`: video index of the first frame that will be pushed.
    pub fn new(s: EnhanceSettings, w: usize, h: usize, levels: Vec<Levels>, level_start: usize) -> Enhancer {
        Enhancer { s, w, h, levels, level_start, window: Default::default(), first: 0, emitted: 0, spots: 0, frame0: 0, noise: (0.0, 0) }
    }

    /// Video index of the first pushed frame (for the colour levels).
    pub fn starting_at(mut self, frame: usize) -> Enhancer {
        self.frame0 = frame;
        self
    }

    fn process(&mut self, e: usize) -> Vec<u8> {
        let k = e - self.first;
        let mut cur = self.window[k].rgb.clone();
        if self.s.dust {
            let prevs: Vec<Option<&Frame>> = (1..=REACH).map(|d| k.checked_sub(d).map(|j| &self.window[j])).collect();
            let nexts: Vec<Option<&Frame>> = (1..=REACH).map(|d| self.window.get(k + d)).collect();
            self.spots += remove_dust(&mut cur, &self.window[k], &prevs, &nexts, self.w, self.h, self.s.dust_strength);
        }
        if self.s.denoise {
            let others: Vec<&Frame> = (1..=REACH).flat_map(|d| [k.checked_sub(d).map(|j| &self.window[j]), self.window.get(k + d)]).flatten().collect();
            if let Some(sigma) = reduce_noise(&mut cur, &self.window[k], &others, self.w, self.h, self.s.denoise_strength) {
                self.noise.0 += sigma as f64;
                self.noise.1 += 1;
            }
        }
        if self.s.colour != Colour::Off {
            let l = if self.levels.len() == 1 { self.levels.first() } else { (self.frame0 + e).checked_sub(self.level_start).and_then(|i| self.levels.get(i)) };
            if let Some(l) = l {
                apply_colour(&mut cur, self.w, l, self.s.colour);
            }
        }
        if self.s.deflicker {
            let l = if self.levels.len() == 1 { self.levels.first() } else { (self.frame0 + e).checked_sub(self.level_start).and_then(|i| self.levels.get(i)) };
            if let Some(l) = l {
                apply_flicker(&mut cur, self.w, l.gain, self.s.deflicker_strength);
            }
        }
        if self.s.deband {
            // debanding: smooth flat areas where a run ends in a single-level step
            let gray = quick_gray(&cur);
            deband(&mut cur, self.w, self.h, &gray);
        }
        cur
    }

    fn advance(&mut self) {
        self.emitted += 1;
        while self.first + REACH < self.emitted {
            self.window.pop_front();
            self.first += 1;
        }
    }

    /// Adds the next frame; returns the frames that are ready.
    pub fn push(&mut self, f: Vec<u8>) -> Vec<Vec<u8>> {
        let frame = if self.s.needs_neighbours() {
            let (gray, small) = rayon::join(|| gray_full(&f), || small_gray(&f, self.w, self.h));
            Frame { rgb: f, gray, small }
        } else {
            Frame { rgb: f, gray: vec![], small: (vec![], 0, 0) }
        };
        self.window.push_back(frame);
        let mut out = Vec::new();
        while self.emitted + REACH < self.first + self.window.len() {
            out.push(self.process(self.emitted));
            self.advance();
        }
        out
    }

    /// Outputs the remaining frames at the end of the video.
    pub fn finish(&mut self) -> Vec<Vec<u8>> {
        let mut out = Vec::new();
        while self.emitted < self.first + self.window.len() {
            out.push(self.process(self.emitted));
            self.advance();
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A gray ramp seen through faded dyes: red lifted in the shadows, blue pressed down.
    fn faded_ramp() -> Vec<u8> {
        let mut f = Vec::new();
        for y in 0..64 {
            for x in 0..256 {
                let v = (x as f32 + y as f32 * 0.1) / 262.4;
                let (r, g, b) = (v.powf(0.7), v, v.powf(1.6));
                f.extend([(r * 255.0) as u8, (g * 255.0) as u8, (b * 255.0) as u8]);
            }
        }
        f
    }

    fn cast(f: &[u8], lo: f32, hi: f32) -> (f32, f32) {
        let (mut rg, mut bg, mut n) = (0f32, 0f32, 0f32);
        for p in f.chunks_exact(3) {
            let y = (p[0] as f32 + p[1] as f32 + p[2] as f32) / 3.0;
            if y >= lo && y < hi {
                rg += p[0] as f32 - p[1] as f32;
                bg += p[2] as f32 - p[1] as f32;
                n += 1.0;
            }
        }
        (rg / n, bg / n)
    }

    #[test]
    fn restore_reduces_a_cast_that_changes_with_brightness() {
        let mut f = faded_ramp();
        let (l, _, _) = measure_levels(&f);
        let before = (cast(&f, 40.0, 100.0), cast(&f, 100.0, 200.0));
        apply_colour(&mut f, 256, &l, Colour::Restore);
        let after = (cast(&f, 40.0, 100.0), cast(&f, 100.0, 200.0));
        for ((r0, b0), (r1, b1)) in [(before.0, after.0), (before.1, after.1)] {
            // 0.4 strength keeps a strongly saturated red from turning pink, so the cast is
            // reduced by about a third to a half rather than by more than half.
            assert!(r1.abs() < 0.7 * r0.abs() && b1.abs() < 0.7 * b0.abs(), "before ({r0:.1}, {b0:.1}), after ({r1:.1}, {b1:.1})");
        }
    }

    #[test]
    fn restore_keeps_a_neutral_picture_neutral() {
        let mut f: Vec<u8> = (0..256 * 32).flat_map(|i| [(i % 256) as u8; 3]).collect();
        let (l, _, _) = measure_levels(&f);
        apply_colour(&mut f, 256, &l, Colour::Restore);
        assert!(f.chunks_exact(3).all(|p| p[0].abs_diff(p[1]) <= 1 && p[2].abs_diff(p[1]) <= 1));
    }

    /// A frame from a gray picture `base` (w x h) with noise of `sigma` and the given seed.
    fn noisy(base: &[f32], sigma: f32, seed: u64) -> Frame {
        // independent noise for every pixel and frame (splitmix64 of the frame and the pixel)
        let rnd = |i: usize, j: u64| -> f32 {
            let mut z = (seed << 40) ^ ((i as u64) << 3) ^ j;
            z = z.wrapping_add(0x9E3779B97F4A7C15);
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58476D1CE4E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D049BB133111EB);
            ((z ^ (z >> 31)) >> 40) as f32 / (1u64 << 24) as f32 - 0.5
        };
        let rgb: Vec<u8> = base.iter().enumerate().flat_map(|(i, &v)| {
            let n = (0..4).map(|j| rnd(i, j)).sum::<f32>() * 1.732;
            let x = (v + sigma * n).round().clamp(0.0, 255.0) as u8;
            [x, x, x]
        }).collect();
        let (w, h) = (320usize, 240usize);
        let gray = gray_full(&rgb);
        let small = small_gray(&rgb, w, h);
        Frame { rgb, gray, small }
    }

    fn texture(dx: usize) -> Vec<f32> {
        (0..240).flat_map(|y| (0..320).map(move |x| {
            let (bx, by) = (((x + 1000 - dx) / 8) as i64, (y / 8) as i64);
            let v = ((bx.wrapping_mul(73856093) ^ by.wrapping_mul(19349663)).rem_euclid(120) + 60) as f32;
            v
        })).collect()
    }

    #[test]
    fn noise_is_reduced_in_a_still_picture() {
        let base = texture(0);
        let frames: Vec<Frame> = (0..5).map(|k| noisy(&base, 6.0, k)).collect();
        let mut cur = frames[2].rgb.clone();
        let others: Vec<&Frame> = [0, 1, 3, 4].iter().map(|&k| &frames[k]).collect();
        let sigma = reduce_noise(&mut cur, &frames[2], &others, 320, 240, 1.0).expect("neighbours line up");
        assert!((4.0..9.0).contains(&sigma), "measured noise {sigma}");
        let err = |f: &[u8]| (f.chunks_exact(3).zip(&base).map(|(p, b)| (p[0] as f32 - b).powi(2)).sum::<f32>() / base.len() as f32).sqrt();
        let (before, after) = (err(&frames[2].rgb), err(&cur));
        assert!(after < 0.7 * before, "noise {before:.2} -> {after:.2}");
    }

    #[test]
    fn a_moving_thing_does_not_smear() {
        // a bright square that jumps 40 px from frame to frame over a still background
        let pic = |sx: usize| -> Vec<f32> {
            let mut b = texture(0);
            for y in 100..140 {
                for x in sx..sx + 40 {
                    b[y * 320 + x] = 250.0;
                }
            }
            b
        };
        let frames: Vec<Frame> = (0..5).map(|k| noisy(&pic(40 + 40 * k as usize), 3.0, k as u64)).collect();
        let mut cur = frames[2].rgb.clone();
        let others: Vec<&Frame> = [0, 1, 3, 4].iter().map(|&k| &frames[k]).collect();
        reduce_noise(&mut cur, &frames[2], &others, 320, 240, 1.0);
        // inside the square of this frame the picture stays bright, and where the square was in the
        // other frames the background is not lit up
        let mean = |x0: usize, f: &[u8]| -> f32 {
            let mut s = 0f32;
            for y in 105..135 {
                for x in x0 + 5..x0 + 35 {
                    s += f[(y * 320 + x) * 3] as f32;
                }
            }
            s / 900.0
        };
        assert!(mean(120, &cur) > 240.0, "square {:.1}", mean(120, &cur));
        assert!((mean(80, &cur) - mean(80, &frames[2].rgb)).abs() < 6.0, "ghost {:.1} vs {:.1}", mean(80, &cur), mean(80, &frames[2].rgb));
    }

    #[test]
    fn restore_is_found_by_its_short_name_too() {
        assert_eq!(Colour::parse("restore"), Some(Colour::Restore));
        assert_eq!(Colour::parse("Restore faded"), Some(Colour::Restore));
    }


    #[test]
    fn deband_smooths_a_flat_step_but_keeps_grain_and_edges() {
        let w = 32;
        let h = 32;
        // left half value 100, right half 101: a single-level step in a flat area
        let mut frame = vec![0u8; w * h * 3];
        for y in 0..h {
            for x in 0..w {
                let v = if x < w / 2 { 100u8 } else { 101u8 };
                let i = (y * w + x) * 3;
                frame[i] = v;
                frame[i + 1] = v;
                frame[i + 2] = v;
            }
        }
        let gray: Vec<f32> = frame.chunks_exact(3).map(|p| p[0] as f32).collect();
        deband(&mut frame, w, h, &gray);
        // the step is smoothed: the two sides are no longer a hard 1-level edge
        let mid = (h / 2 * w + w / 2) * 3;
        let left = frame[mid - 3];
        let right = frame[mid];
        assert!(left.abs_diff(right) <= 1, "step remains: {left} vs {right}");

        // grain (a checkerboard of 100/140) has a big range and is kept
        let mut grain = vec![0u8; w * h * 3];
        for y in 0..h {
            for x in 0..w {
                let v = if (x + y) % 2 == 0 { 100u8 } else { 140u8 };
                let i = (y * w + x) * 3;
                grain[i] = v;
                grain[i + 1] = v;
                grain[i + 2] = v;
            }
        }
        let ggray: Vec<f32> = grain.chunks_exact(3).map(|p| p[0] as f32).collect();
        let before = grain.clone();
        deband(&mut grain, w, h, &ggray);
        assert_eq!(grain, before, "grain was smoothed");
    }
}
