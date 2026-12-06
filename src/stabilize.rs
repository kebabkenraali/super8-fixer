//! Picture stabilization: gate weave (the film never sits in exactly the same place in the gate
//! twice) and camera shake.
//!
//! The movement of the whole picture from one film frame to the next is measured by phase
//! correlation on a small gray copy of the middle of the picture. The steps add up to the path of
//! the picture; the path is smoothed over time, and every frame is moved onto the smooth path with
//! sub-pixel accuracy. Slow, intended camera movement (pans) stays, the fast unrest goes. The
//! picture is moved by at most the border, which is cut from every side of the output.
//!
//! Works on film frames: repeated frames must not reach the stabilizer (see cadence.rs).

use std::collections::VecDeque;

use rayon::prelude::*;

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct StabilizeSettings {
    pub on: bool,
    /// how many film frames the path of the picture is smoothed over: larger = steadier
    pub smoothing: f32,
    /// the most the picture is moved, as a share of the width and the height; this much is cut
    /// from every side of the output
    pub border: f32,
}

impl Default for StabilizeSettings {
    fn default() -> Self {
        StabilizeSettings { on: true, smoothing: 4.0, border: 0.015 }
    }
}

impl StabilizeSettings {
    /// Columns cut from both sides and rows cut from the top and the bottom (even numbers).
    pub fn border_px(&self, w: usize, h: usize) -> (usize, usize) {
        let px = |size: usize| ((size as f32 * self.border.clamp(0.0, 0.1)).ceil() as usize).div_ceil(2) * 2;
        (px(w), px(h))
    }
}

const N: usize = 512; // side of the measuring grid
const REGION: (f32, f32) = (0.72, 0.80); // the middle part of the picture that is measured (width, height)
const LOW_PASS: f32 = N as f32 / 8.0; // grain and noise above this frequency do not take part
const HIGH_PASS: f32 = 5.0; // ...nor the slowest shades below this one (vignetting, uneven light: they do not move)
const MIN_PEAK: f32 = 0.05; // a weaker correlation peak is not a measurement (cut, blur, fade)
const MAX_STEP: f32 = 0.08; // a larger step per frame is not believed (share of the measured region)
const AGREE: f32 = 1.5; // the two-frame measurement may differ this much from the two steps (px, + 10 % of the step)
const WEAVE: f32 = 1.5; // smoothing that removes the frame-to-frame weave alone (film frames)
const SLOW: f32 = 0.7; // share of the border the slow part of the correction may use
const RATE: f32 = 0.15; // ...and how much of the border it may change per film frame
const MIN_CONTRAST: f32 = 2.0; // band-passed contrast (gray levels) a frame needs to be measured: dark and flat pictures have less
const MIN_STRETCH: usize = 5; // shorter reliably measured stretches are left as they are

/// Radix-2 FFT of N points, and of an N x N plane.
struct Fft {
    rev: Vec<usize>,
    cos: Vec<f32>,
    sin: Vec<f32>,
}

impl Fft {
    fn new() -> Fft {
        let bits = N.trailing_zeros();
        let rev = (0..N).map(|i| i.reverse_bits() >> (usize::BITS - bits)).collect();
        let angle = |k: usize| -2.0 * std::f64::consts::PI * k as f64 / N as f64;
        Fft { rev, cos: (0..N / 2).map(|k| angle(k).cos() as f32).collect(), sin: (0..N / 2).map(|k| angle(k).sin() as f32).collect() }
    }

    fn line(&self, re: &mut [f32], im: &mut [f32]) {
        for i in 0..N {
            let j = self.rev[i];
            if i < j {
                re.swap(i, j);
                im.swap(i, j);
            }
        }
        let mut len = 2;
        while len <= N {
            let (half, step) = (len / 2, N / len);
            for start in (0..N).step_by(len) {
                for k in 0..half {
                    let (wr, wi) = (self.cos[k * step], self.sin[k * step]);
                    let (a, b) = (start + k, start + k + half);
                    let (tr, ti) = (re[b] * wr - im[b] * wi, re[b] * wi + im[b] * wr);
                    re[b] = re[a] - tr;
                    im[b] = im[a] - ti;
                    re[a] += tr;
                    im[a] += ti;
                }
            }
            len *= 2;
        }
    }

    fn plane(&self, re: &mut [f32], im: &mut [f32]) {
        let transpose = |a: &mut [f32]| {
            for y in 0..N {
                for x in y + 1..N {
                    a.swap(y * N + x, x * N + y);
                }
            }
        };
        for _ in 0..2 {
            re.par_chunks_mut(N).zip(im.par_chunks_mut(N)).for_each(|(r, i)| self.line(r, i));
            transpose(re);
            transpose(im);
        }
    }
}

type Spectrum = (Vec<f32>, Vec<f32>);

/// Lanczos-3 weights of the six pixels around a position `frac` (0..1) past the third of them.
fn taps(frac: f32) -> [f32; 6] {
    let l = |x: f32| -> f32 {
        if x.abs() < 1e-6 {
            1.0
        } else if x.abs() >= 3.0 {
            0.0
        } else {
            let p = std::f32::consts::PI * x;
            3.0 * p.sin() * (p / 3.0).sin() / (p * p)
        }
    };
    let mut w = [0f32; 6];
    for (k, v) in w.iter_mut().enumerate() {
        *v = l(k as f32 - 2.0 - frac);
    }
    let sum: f32 = w.iter().sum();
    w.map(|v| v / sum)
}

/// The picture moved by (dx, dy) pixels (+ = right / down), with sub-pixel accuracy; the edges repeat.
pub fn shift(frame: &[u8], w: usize, h: usize, dx: f32, dy: f32) -> Vec<u8> {
    if dx.abs() < 0.01 && dy.abs() < 0.01 {
        return frame.to_vec();
    }
    // out(x) = in(x - d): whole pixels and the fraction of the source position
    let split = |d: f32| -> (i64, [f32; 6]) {
        let i = (-d).floor();
        (i as i64, taps(-d - i))
    };
    let ((ix, wx), (iy, wy)) = (split(dx), split(dy));
    let row = w * 3;
    let mut mid = vec![0u8; frame.len()];
    mid.par_chunks_mut(row).zip(frame.par_chunks(row)).for_each(|(o, s)| {
        for x in 0..w {
            let mut acc = [0f32; 3];
            for (k, wk) in wx.iter().enumerate() {
                let sx = (x as i64 + ix + k as i64 - 2).clamp(0, w as i64 - 1) as usize * 3;
                for c in 0..3 {
                    acc[c] += wk * s[sx + c] as f32;
                }
            }
            for c in 0..3 {
                o[x * 3 + c] = acc[c].round().clamp(0.0, 255.0) as u8;
            }
        }
    });
    let mut out = vec![0u8; frame.len()];
    out.par_chunks_mut(row).enumerate().for_each(|(y, o)| {
        let mut acc = vec![0f32; row];
        for (k, wk) in wy.iter().enumerate() {
            let sy = (y as i64 + iy + k as i64 - 2).clamp(0, h as i64 - 1) as usize;
            for (a, &v) in acc.iter_mut().zip(&mid[sy * row..(sy + 1) * row]) {
                *a += wk * v as f32;
            }
        }
        for (o, a) in o.iter_mut().zip(&acc) {
            *o = a.round().clamp(0.0, 255.0) as u8;
        }
    });
    out
}

/// The next slow correction: towards `target`, but at most `rate` away from `prev`, and softly
/// limited to `limit` (it approaches the limit gradually instead of stopping at it).
fn limit_slow(prev: f32, target: f32, limit: f32, rate: f32) -> f32 {
    let soft = if limit > 0.0 { limit * (target / limit).tanh() } else { 0.0 };
    prev + (soft - prev).clamp(-rate, rate)
}

/// The stabilization stage of the rendering: film frames go in in order and come out `reach()`
/// frames later, moved onto the smooth path.
///
/// The stabilizer must never add movement of its own. A step is used only when the correlation
/// peak is clear and the movement measured over two frames agrees with the two single steps; an
/// unreliable step (a cut, blur, a dark or flat picture, something large moving in front of the
/// camera) ends the stretch. Every stretch is steadied on its own, and frames whose surroundings
/// could not be measured are left exactly as they are.
pub struct Stabilizer {
    s: StabilizeSettings,
    w: usize,
    h: usize,
    fft: Fft,
    /// Hann window of the measuring grid
    window: Vec<f32>,
    /// band-pass weights of the cross-power spectrum, and their sum
    weight: Vec<f32>,
    weight_sum: f32,
    /// spectra of the latest frame and the one before it
    prev: Option<Spectrum>,
    prev2: Option<Spectrum>,
    /// band-passed contrast of the latest frame
    prev_contrast: f32,
    /// the slow part of the latest correction (x, y)
    slow: (f32, f32),
    /// the step into the latest frame as measured, reliable or not
    raw: (f32, f32),
    /// position of the picture in every frame so far (pixels), within its stretch
    path: Vec<(f32, f32)>,
    /// the stretch every frame belongs to: a new one starts at every unreliable step
    stretch: Vec<u32>,
    /// the frames not yet output: `emitted..`
    frames: VecDeque<Vec<u8>>,
    emitted: usize,
    /// Gaussian weights by distance in frames: the whole smoothing, and the weave alone
    far: Vec<f32>,
    near: Vec<f32>,
    unmeasured: usize,
    left: usize,
    limited: usize,
    moved: f64,
    /// per frame: measured step (x, y), height of the correlation peak, disagreement of the
    /// two-frame measurement (px), reliable (1/0), applied correction (x, y), contrast
    pub trace: Vec<[f32; 8]>,
}

impl Stabilizer {
    pub fn new(s: StabilizeSettings, w: usize, h: usize) -> Stabilizer {
        let hann: Vec<f32> = (0..N).map(|i| 0.5 - 0.5 * (2.0 * std::f32::consts::PI * (i as f32 + 0.5) / N as f32).cos()).collect();
        let window = (0..N * N).map(|i| hann[i / N] * hann[i % N]).collect();
        // squared distance of a spectrum bin from zero frequency
        let f2 = |i: usize| ((i / N).min(N - i / N).pow(2) + (i % N).min(N - i % N).pow(2)) as f32;
        let weight: Vec<f32> = (0..N * N).map(|i| (-f2(i) / (2.0 * LOW_PASS * LOW_PASS)).exp() * (1.0 - (-f2(i) / (2.0 * HIGH_PASS * HIGH_PASS)).exp())).collect();
        let sigma = s.smoothing.clamp(1.0, 12.0);
        let gauss = |sigma: f32| -> Vec<f32> { (0..=(3.0 * sigma).ceil() as usize).map(|d| (-0.5 * (d as f32 / sigma).powi(2)).exp()).collect() };
        Stabilizer {
            s,
            w,
            h,
            fft: Fft::new(),
            window,
            weight_sum: weight.iter().sum(),
            weight,
            prev: None,
            prev2: None,
            prev_contrast: 0.0,
            slow: (0.0, 0.0),
            raw: (0.0, 0.0),
            path: Vec::new(),
            stretch: Vec::new(),
            frames: VecDeque::new(),
            emitted: 0,
            far: gauss(sigma),
            near: gauss(sigma.min(WEAVE)),
            unmeasured: 0,
            left: 0,
            limited: 0,
            moved: 0.0,
            trace: Vec::new(),
        }
    }

    /// Frames needed before and after a frame.
    pub fn reach(&self) -> usize {
        self.far.len() - 1
    }

    /// The measured region in pixels: (x0, y0, width, height).
    fn region(&self) -> (f32, f32, f32, f32) {
        let (rw, rh) = (self.w as f32 * REGION.0, self.h as f32 * REGION.1);
        ((self.w as f32 - rw) / 2.0, (self.h as f32 - rh) / 2.0, rw, rh)
    }

    /// Spectrum of the windowed gray copy of the middle of the picture.
    fn spectrum(&self, rgb: &[u8]) -> Spectrum {
        let (x0, y0, rw, rh) = self.region();
        let (w, h) = (self.w, self.h);
        // every grid cell is the exact area average of the pixels under it (pixels at the cell
        // edges count by the part that is inside): the copy moves evenly when the picture does
        let cells = |from: f32, size: f32, limit: usize| -> Vec<(usize, Vec<f32>)> {
            (0..N)
                .map(|g| {
                    let (a, b) = (from + g as f32 * size, from + (g + 1) as f32 * size);
                    let first = (a.floor() as usize).min(limit - 1);
                    let last = ((b.ceil() as usize).max(first + 1)).min(limit);
                    let part: Vec<f32> = (first..last).map(|p| ((p as f32 + 1.0).min(b) - (p as f32).max(a)).max(0.0)).collect();
                    let sum: f32 = part.iter().sum::<f32>().max(1e-6);
                    (first, part.iter().map(|v| v / sum).collect())
                })
                .collect()
        };
        let (cols, rows) = (cells(x0, rw / N as f32, w), cells(y0, rh / N as f32, h));
        let mut re = vec![0f32; N * N];
        re.par_chunks_mut(N).zip(&rows).for_each(|(row, (ya, wy))| {
            for (v, (xa, wx)) in row.iter_mut().zip(&cols) {
                let mut sum = 0f32;
                for (dy, ky) in wy.iter().enumerate() {
                    let line = &rgb[((ya + dy) * w + xa) * 3..];
                    for (p, kx) in line.chunks_exact(3).zip(wx) {
                        sum += ky * kx * (p[0] as f32 + 2.0 * p[1] as f32 + p[2] as f32);
                    }
                }
                *v = sum / 4.0;
            }
        });
        let mean = re.iter().sum::<f32>() / (N * N) as f32;
        for (v, wv) in re.iter_mut().zip(&self.window) {
            *v = (*v - mean) * wv;
        }
        let mut im = vec![0f32; N * N];
        self.fft.plane(&mut re, &mut im);
        (re, im)
    }

    /// How far the picture moved from `prev` to `cur` in pixels (+ = right / down); None when the
    /// two do not show the same picture clearly enough.
    #[cfg(test)]
    fn measure(&self, cur: &Spectrum, prev: &Spectrum) -> Option<(f32, f32)> {
        let (dx, dy, peak) = self.correlate(cur, prev);
        self.reliable(dx, dy, peak, 0.0).then_some((dx, dy))
    }

    /// The best-fitting movement from `prev` to `cur` in pixels, and the height of the
    /// correlation peak (1 = the same picture exactly, moved; near 0 = no common picture).
    fn correlate(&self, cur: &Spectrum, prev: &Spectrum) -> (f32, f32, f32) {
        let mut re = vec![0f32; N * N];
        let mut im = vec![0f32; N * N];
        for i in 0..N * N {
            let ((ar, ai), (br, bi)) = ((cur.0[i], cur.1[i]), (prev.0[i], prev.1[i]));
            let (xr, xi) = (ar * br + ai * bi, ai * br - ar * bi);
            let k = self.weight[i] / (xr * xr + xi * xi).sqrt().max(1e-9);
            // conjugated: the forward transform then gives the inverse one
            re[i] = xr * k;
            im[i] = -xi * k;
        }
        self.fft.plane(&mut re, &mut im);
        let mut at = 0;
        for i in 1..N * N {
            if re[i] > re[at] {
                at = i;
            }
        }
        let (py, px) = (at / N, at % N);
        // the peak is close to a Gaussian: fit one through the three values around it
        let fine = |l: f32, c: f32, r: f32| -> f32 {
            let d = if l > 0.0 && r > 0.0 {
                let (l, c, r) = (l.ln(), c.ln(), r.ln());
                0.5 * (l - r) / (l - 2.0 * c + r)
            } else {
                0.5 * (l - r) / (l - 2.0 * c + r)
            };
            if d.is_finite() { d.clamp(-0.5, 0.5) } else { 0.0 }
        };
        let dx = px as f32 + fine(re[py * N + (px + N - 1) % N], re[at], re[py * N + (px + 1) % N]);
        let dy = py as f32 + fine(re[((py + N - 1) % N) * N + px], re[at], re[((py + 1) % N) * N + px]);
        let wrap = |d: f32| if d > N as f32 / 2.0 { d - N as f32 } else { d };
        let (_, _, rw, rh) = self.region();
        (wrap(dx) * rw / N as f32, wrap(dy) * rh / N as f32, re[at] / self.weight_sum)
    }

    /// Contrast of a frame in the measured band: the RMS of the band-passed picture in gray levels.
    /// A dark or flat picture has too little for the measurement to mean anything.
    fn contrast(&self, s: &Spectrum) -> f32 {
        let e: f64 = s.0.iter().zip(&s.1).zip(&self.weight).map(|((r, i), w)| (*w as f64) * ((*r as f64).powi(2) + (*i as f64).powi(2))).sum();
        (e.sqrt() / (N * N) as f64) as f32
    }

    /// Whether the movement between two frames is a usable measurement.
    fn reliable(&self, dx: f32, dy: f32, peak: f32, off: f32) -> bool {
        let (_, _, rw, rh) = self.region();
        peak >= MIN_PEAK && dx.abs() <= MAX_STEP * rw && dy.abs() <= MAX_STEP * rh && off <= AGREE + 0.1 * dx.hypot(dy)
    }

    /// The frames around `t`, at most `reach` away, that belong to its stretch: (first, last).
    fn around(&self, t: usize, reach: usize) -> (usize, usize) {
        let same = |q: &usize| self.stretch[*q] == self.stretch[t];
        let from = (t.saturating_sub(reach)..t).rev().take_while(same).last().unwrap_or(t);
        let to = (t + 1..(t + reach + 1).min(self.path.len())).take_while(same).last().unwrap_or(t);
        (from, to)
    }

    /// Where the smooth path is at frame `t`: a straight line fitted to the path of the stretch
    /// around the frame with the Gaussian weights `kernel` (a line, not a mean, so that a steady
    /// pan is followed without lag near the end of a stretch).
    fn fit(&self, t: usize, kernel: &[f32]) -> (f32, f32) {
        let (from, to) = self.around(t, kernel.len() - 1);
        let (mut sw, mut sj, mut sjj) = (0f64, 0f64, 0f64);
        let (mut sp, mut sjp) = ([0f64; 2], [0f64; 2]);
        for q in from..=to {
            let (k, j) = (kernel[q.abs_diff(t)] as f64, q as f64 - t as f64);
            sw += k;
            sj += k * j;
            sjj += k * j * j;
            for (c, p) in [self.path[q].0, self.path[q].1].into_iter().enumerate() {
                sp[c] += k * p as f64;
                sjp[c] += k * j * p as f64;
            }
        }
        let d = sw * sjj - sj * sj;
        let at = |c: usize| if d > 1e-9 * sw * sw { ((sjj * sp[c] - sj * sjp[c]) / d) as f32 } else { (sp[c] / sw) as f32 };
        (at(0), at(1))
    }

    /// The next finished frame: moved from its place on the path onto the smooth path.
    fn fix(&mut self) -> Vec<u8> {
        let t = self.emitted;
        let p = self.path[t];
        let (bx, by) = (self.w as f32 * self.s.border, self.h as f32 * self.s.border);
        let (from, to) = self.around(t, self.reach());
        // frames to the nearer end of the stretch
        let ends = (t - from).min(to - t);
        let (cx, cy) = if to - from + 1 < MIN_STRETCH || ends < 2 {
            // nothing reliable to steady the frame against
            self.left += 1;
            self.slow = (0.0, 0.0);
            (0.0, 0.0)
        } else {
            // The weave (the fast part) is removed as it is. The slow part, camera shake, is
            // followed only as far as the border allows, and fades out towards the ends of the
            // stretch: where the measuring stops, the picture must be where it was filmed, or it
            // would jump there.
            let (near, far) = (self.fit(t, &self.near), self.fit(t, &self.far));
            let x = (ends as f32 / (2.0 * self.s.smoothing.clamp(1.0, 12.0))).min(1.0);
            let fade = x * x * (3.0 - 2.0 * x);
            let (sx, sy) = ((far.0 - near.0) * fade, (far.1 - near.1) * fade);
            self.limited += usize::from(sx.abs() > SLOW * bx || sy.abs() > SLOW * by);
            // the slow part approaches its limit smoothly and changes only so fast: a violent shake
            // is followed rather than fought, and the picture never slides when the limit is hit
            self.slow = (limit_slow(self.slow.0, sx, SLOW * bx, RATE * bx), limit_slow(self.slow.1, sy, SLOW * by, RATE * by));
            (near.0 - p.0 + self.slow.0, near.1 - p.1 + self.slow.1)
        };
        let (cx, cy) = (cx.clamp(-bx, bx), cy.clamp(-by, by));
        self.moved += (cx as f64).hypot(cy as f64);
        self.trace[t][5..7].copy_from_slice(&[cx, cy]);
        let f = self.frames.pop_front().unwrap();
        self.emitted += 1;
        shift(&f, self.w, self.h, cx, cy)
    }

    /// Adds the next film frame; returns the frames that are ready.
    pub fn push(&mut self, f: Vec<u8>) -> Vec<Vec<u8>> {
        let spec = self.spectrum(&f);
        let contrast = self.contrast(&spec);
        let mut row = [0f32; 8];
        row[7] = contrast;
        let mut sure = false;
        if let Some(p) = &self.prev {
            let (dx, dy, peak) = self.correlate(&spec, p);
            // the movement over two frames must be the sum of the two single steps
            let off = match &self.prev2 {
                Some(p2) => {
                    let (ex, ey, _) = self.correlate(&spec, p2);
                    (ex - dx - self.raw.0).hypot(ey - dy - self.raw.1)
                }
                None => 0.0,
            };
            sure = self.reliable(dx, dy, peak, off) && contrast.min(self.prev_contrast) >= MIN_CONTRAST;
            self.raw = (dx, dy);
            self.unmeasured += usize::from(!sure);
            row = [dx, dy, peak, off, f32::from(u8::from(sure)), 0.0, 0.0, contrast];
        }
        self.trace.push(row);
        let (x, y) = self.path.last().copied().unwrap_or((0.0, 0.0));
        let stretch = self.stretch.last().copied().unwrap_or(0);
        if sure {
            self.path.push((x + self.raw.0, y + self.raw.1));
            self.stretch.push(stretch);
        } else {
            self.path.push((x, y));
            self.stretch.push(stretch + 1);
        }
        self.prev2 = self.prev.replace(spec);
        self.prev_contrast = contrast;
        self.frames.push_back(f);
        let mut out = Vec::new();
        while self.emitted + self.reach() < self.path.len() {
            out.push(self.fix());
        }
        out
    }

    /// Outputs the remaining frames at the end of the video.
    pub fn finish(&mut self) -> Vec<Vec<u8>> {
        let mut out = Vec::new();
        while self.emitted < self.path.len() {
            out.push(self.fix());
        }
        out
    }

    pub fn summary(&self) -> String {
        format!(
            "Stabilization: {} film frames, moved by {:.1} px on average. {} were left as they are (the movement around them could not be measured reliably: cuts, blur, dark or flat pictures); in {} the camera moved more than the border allows and only the weave was removed.",
            self.emitted,
            self.moved / self.emitted.max(1) as f64,
            self.left,
            self.limited
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const W: usize = 640;
    const H: usize = 480;

    /// A picture of random blocks, moved by (dx, dy) pixels.
    fn picture(dx: i64, dy: i64) -> Vec<u8> {
        blocks(dx, dy, 6, 0)
    }

    fn blocks(dx: i64, dy: i64, size: i64, seed: i64) -> Vec<u8> {
        let mut f = vec![0u8; W * H * 3];
        for y in 0..H {
            for x in 0..W {
                let (bx, by) = ((x as i64 - dx + 6000) / size + seed, (y as i64 - dy + 6000) / size - seed);
                let v = ((bx.wrapping_mul(73856093) ^ by.wrapping_mul(19349663)).rem_euclid(180) + 40) as u8;
                f[(y * W + x) * 3..(y * W + x) * 3 + 3].copy_from_slice(&[v, v, v]);
            }
        }
        f
    }

    #[test]
    fn the_fft_of_a_single_point_is_flat() {
        let fft = Fft::new();
        let (mut re, mut im) = (vec![0f32; N], vec![0f32; N]);
        re[0] = 1.0;
        fft.line(&mut re, &mut im);
        assert!(re.iter().all(|v| (v - 1.0).abs() < 1e-5) && im.iter().all(|v| v.abs() < 1e-5));
    }

    #[test]
    fn measures_how_far_the_picture_moved() {
        let s = Stabilizer::new(StabilizeSettings::default(), W, H);
        let a = s.spectrum(&picture(0, 0));
        for (dx, dy) in [(5i64, -3i64), (-8, 2), (0, 7)] {
            let (mx, my) = s.measure(&s.spectrum(&picture(dx, dy)), &a).expect("the same picture");
            assert!((mx - dx as f32).abs() < 0.3 && (my - dy as f32).abs() < 0.3, "moved ({dx}, {dy}), measured ({mx:.2}, {my:.2})");
        }
    }

    #[test]
    fn a_different_picture_is_not_a_measurement() {
        let s = Stabilizer::new(StabilizeSettings::default(), W, H);
        let other = blocks(0, 0, 5, 977);
        let (_, _, peak) = s.correlate(&s.spectrum(&other), &s.spectrum(&picture(0, 0)));
        let (_, _, same) = s.correlate(&s.spectrum(&picture(3, 1)), &s.spectrum(&picture(0, 0)));
        println!("peaks: other {peak:.4}, same {same:.4}");
        assert_eq!(s.measure(&s.spectrum(&other), &s.spectrum(&picture(0, 0))), None);
    }

    #[test]
    fn shifting_by_whole_pixels_moves_the_picture_exactly() {
        let moved = shift(&picture(0, 0), W, H, 4.0, -2.0);
        let expect = picture(4, -2);
        // away from the edges, where the picture repeats its border
        for y in (10..H - 10).step_by(7) {
            for x in (10..W - 10).step_by(5) {
                assert_eq!(moved[(y * W + x) * 3], expect[(y * W + x) * 3], "at ({x}, {y})");
            }
        }
    }

    #[test]
    fn a_flat_picture_stays_flat_when_moved_by_a_fraction() {
        let flat = vec![117u8; 64 * 48 * 3];
        assert!(shift(&flat, 64, 48, 0.37, -1.62).iter().all(|&v| v == 117));
    }

    #[test]
    fn weave_is_removed_and_the_frames_keep_their_order() {
        let weave: [(i64, i64); 8] = [(3, -2), (-2, 1), (4, 2), (-3, -3), (1, 3), (-4, 0), (2, -1), (0, 2)];
        let mut s = Stabilizer::new(StabilizeSettings { on: true, smoothing: 4.0, border: 0.03 }, W, H);
        let mut out = Vec::new();
        for t in 0..40 {
            let (dx, dy) = weave[t % 8];
            out.extend(s.push(picture(dx, dy)));
        }
        out.extend(s.finish());
        assert_eq!(out.len(), 40);
        // measured between the results, the picture now stays nearly still
        let m = Stabilizer::new(StabilizeSettings::default(), W, H);
        let spectra: Vec<Spectrum> = out[12..28].iter().map(|f| m.spectrum(f)).collect();
        for p in spectra.windows(2) {
            let (dx, dy) = m.measure(&p[1], &p[0]).expect("the same picture");
            assert!(dx.abs() < 1.0 && dy.abs() < 1.0, "left over ({dx:.2}, {dy:.2})");
        }
    }

    #[test]
    fn the_slow_correction_is_limited_softly_and_changes_slowly() {
        // small corrections pass nearly as they are
        assert!((limit_slow(0.0, 2.0, 20.0, 5.0) - 2.0).abs() < 0.02);
        // a large one approaches the limit without reaching it
        let v = limit_slow(19.9, 100.0, 20.0, 5.0);
        assert!(v > 19.9 && v < 20.0);
        // and a sudden change is spread over several frames
        assert_eq!(limit_slow(0.0, 15.0, 20.0, 3.0), 3.0);
        assert_eq!(limit_slow(10.0, -15.0, 20.0, 3.0), 7.0);
    }

    #[test]
    fn a_dark_flat_picture_is_not_measured() {
        let mut s = Stabilizer::new(StabilizeSettings { on: true, smoothing: 4.0, border: 0.03 }, W, H);
        // nearly black, with faint noise
        let dark = |dx: i64| blocks(dx, 0, 6, 0).iter().map(|v| v / 90).collect::<Vec<u8>>();
        for t in 0..12 {
            s.push(dark(t % 3));
        }
        s.finish();
        assert!(s.trace[1..].iter().all(|r| r[4] == 0.0 && r[7] < MIN_CONTRAST), "{:?}", s.trace[1]);
        // every frame is left as it is
        assert!(s.trace.iter().all(|r| r[5] == 0.0 && r[6] == 0.0));
        // a normal picture has plenty
        let c = s.contrast(&s.spectrum(&picture(0, 0)));
        assert!(c > 3.0 * MIN_CONTRAST, "contrast {c}");
    }

    #[test]
    fn the_border_is_even_and_covers_the_share() {
        let s = StabilizeSettings { on: true, smoothing: 6.0, border: 0.02 };
        assert_eq!(s.border_px(1440, 1080), (30, 22));
        assert_eq!(s.border_px(1920, 1080), (40, 22));
    }
}
