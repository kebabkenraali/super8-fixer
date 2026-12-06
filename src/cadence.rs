//! Film cadence: which video frames are new film frames and which only repeat the previous one.
//!
//! Film shot at 16-24 frames per second is usually digitized into a 25 or 30 fps video by
//! repeating some of the frames in a regular pattern (18 fps in 25 fps: 7 of every 25 frames are
//! repeats). The repair, the dust removal and the stabilization work on the real film frames; the
//! repeats are put back when the video is written, or left out when it is written at the film's
//! own rate.
//!
//! A repeat differs from the frame before it only by compression noise, a new film frame also by
//! grain, weave and motion. Single frames are judged by comparing their difference with the
//! largest differences on both sides; the regular pattern is then followed through the whole video
//! (Viterbi), which settles the unclear frames and still or dark sections.

use crate::video::VideoInfo;

/// Speeds film was shot at (frames per second, as a fraction).
const FILM_RATES: [(usize, usize); 5] = [(16, 1), (50, 3), (18, 1), (24, 1), (25, 1)];

const SIDE: usize = 3; // differences looked at on both sides of a frame
const ACTIVE: f32 = 0.3; // the picture changes at least this much around the frame (gray levels)
const REPEAT_RATIO: f32 = 0.2; // difference / surrounding difference: at most this = clearly a repeat
const NEW_RATIO: f32 = 0.6; // ...at least this = clearly a new frame
const JUMP: f32 = 6.0; // price of changing the phase of the pattern
const MIN_SHARE: f64 = 0.03; // a smaller share of repeats is not a cadence
const MIN_AGREE: f64 = 0.9; // the pattern must explain this share of the clear frames

#[derive(Clone, Debug, Default)]
pub struct Cadence {
    /// the video frame repeats the previous film frame
    pub repeat: Vec<bool>,
    /// frames left out when the film is written at its own rate: the repeats, and where the video
    /// has no repeats, the frames that keep the timing
    pub drop: Vec<bool>,
    /// film frames per video frames, e.g. (18, 25); None = every frame is a film frame
    pub ratio: Option<(usize, usize)>,
    /// places where the pattern changed its phase (cuts, joins)
    pub jumps: usize,
}

/// Per frame +1 = repeats the previous frame .. -1 = a new frame; 0 = cannot be told.
fn evidence(diff: &[f32]) -> Vec<f32> {
    let n = diff.len();
    (0..n)
        .map(|i| {
            // the first frame is a new frame; its difference (to nothing) counts as large
            if i == 0 {
                return -1.0;
            }
            let side = |r: std::ops::Range<usize>| r.map(|k| if k == 0 { f32::INFINITY } else { diff[k] }).fold(0f32, f32::max);
            let left = side(i.saturating_sub(SIDE)..i);
            let right = if i + 1 < n { side(i + 1..(i + 1 + SIDE).min(n)) } else { f32::INFINITY };
            let around = left.min(right);
            if around <= ACTIVE || around.is_infinite() {
                return 0.0;
            }
            let q = diff[i] / around;
            let mid = (REPEAT_RATIO + NEW_RATIO) / 2.0;
            ((mid - q) / (mid - REPEAT_RATIO)).clamp(-1.0, 1.0)
        })
        .collect()
}

fn gcd(a: usize, b: usize) -> usize {
    if b == 0 { a } else { gcd(b, a % b) }
}

/// The evenly spread repeat pattern of `m` film frames in `p` video frames.
fn pattern(m: usize, p: usize) -> Vec<bool> {
    (1..=p).map(|j| j * m / p == (j - 1) * m / p).collect()
}

/// Follows the pattern through the video. States: the `p` phases of the pattern, and "no repeats
/// here". Returns the state of every frame and the total cost.
fn follow(e: &[f32], pat: &[bool]) -> (Vec<u8>, f64) {
    let (n, p) = (e.len(), pat.len());
    let states = p + 1;
    let emit = |s: usize, t: usize| -> f32 { if s < p && pat[(t + s) % p] { -e[t] } else { e[t] } };
    let mut cost: Vec<f32> = (0..states).map(|s| emit(s, 0)).collect();
    let mut back = vec![0u8; n * states];
    for t in 1..n {
        let (mut best, mut arg) = (f32::INFINITY, 0);
        for (s, &c) in cost.iter().enumerate() {
            if c < best {
                (best, arg) = (c, s);
            }
        }
        for s in 0..states {
            let (c, from) = if best + JUMP < cost[s] { (best + JUMP, arg) } else { (cost[s], s) };
            back[t * states + s] = from as u8;
            cost[s] = c + emit(s, t);
        }
    }
    let mut s = (0..states).min_by(|&a, &b| cost[a].partial_cmp(&cost[b]).unwrap()).unwrap_or(p);
    let total = cost.get(s).copied().unwrap_or(0.0) as f64;
    let mut path = vec![0u8; n];
    for t in (0..n).rev() {
        path[t] = s as u8;
        s = back[t * states + s] as usize;
    }
    (path, total)
}

impl Cadence {
    /// Every frame is a film frame.
    pub fn none(n: usize) -> Cadence {
        Cadence { repeat: vec![false; n], drop: vec![false; n], ratio: None, jumps: 0 }
    }

    /// `diff[i]`: mean gray difference of frame `i` to frame `i - 1`; `fps`: frame rate of the video.
    pub fn detect(diff: &[f32], fps: f64) -> Cadence {
        let n = diff.len();
        let e = evidence(diff);
        let clear = e.iter().filter(|v| v.abs() >= 0.99).count();
        let repeats = e.iter().filter(|&&v| v >= 0.99).count();
        let judged = e.iter().filter(|&&v| v != 0.0).count();
        let likely = e.iter().filter(|&&v| v > 0.0).count();
        if judged < 100 || (likely as f64) < MIN_SHARE * judged as f64 || repeats == 0 {
            return Cadence::none(n);
        }
        // the film speeds that fit the frame rate of the video; the one whose pattern fits best wins
        let container = fps.round().max(1.0) as usize;
        let mut candidates: Vec<(usize, usize)> = FILM_RATES
            .iter()
            .map(|&(a, b)| {
                let g = gcd(a, b * container);
                (a / g, b * container / g)
            })
            .filter(|&(m, p)| m < p && p <= 250)
            .collect();
        candidates.dedup();
        let none_cost: f64 = e.iter().map(|&v| v as f64).sum();
        let mut best: Option<((usize, usize), Vec<u8>, f64)> = None;
        for (m, p) in candidates {
            let (path, cost) = follow(&e, &pattern(m, p));
            if best.as_ref().is_none_or(|b| cost < b.2) {
                best = Some(((m, p), path, cost));
            }
        }
        let Some(((m, p), path, cost)) = best else { return Cadence::none(n) };
        let pat = pattern(m, p);
        let mut repeat: Vec<bool> = (0..n).map(|t| (path[t] as usize) < p && pat[(t + path[t] as usize) % p] && t > 0).collect();
        // the pattern must explain the clear frames, and be clearly better than "no repeats at all"
        let agree = (0..n).filter(|&t| e[t].abs() >= 0.99 && (e[t] > 0.0) == repeat[t]).count();
        if (agree as f64) < MIN_AGREE * clear as f64 || cost > none_cost - 0.02 * n as f64 {
            return Cadence::none(n);
        }
        let mut drop = repeat.clone();
        // The pattern is not always perfectly even: where it puts a repeat on a frame that is
        // clearly new, the real repeat is usually the frame next to it. The two change places (the
        // count, and so the timing, stays). A clearly new frame is never treated as a repeat: a
        // real film frame must not be lost.
        for t in 1..n {
            if !(repeat[t] && e[t] <= -0.99) {
                continue;
            }
            repeat[t] = false;
            let real = [t - 1, t + 1].into_iter().find(|&q| q > 0 && q < n && !repeat[q] && e[q] >= 0.99);
            if let Some(q) = real {
                repeat[q] = true;
                drop.swap(t, q);
            }
        }
        // where the video has no repeats, the pattern goes on in its last phase to keep the timing
        let (mut phase, mut jumps) = (path.iter().map(|&s| s as usize).find(|&s| s < p).unwrap_or(0), 0);
        for t in 1..n {
            let s = path[t] as usize;
            if s < p {
                jumps += usize::from(path[t - 1] != path[t] && (path[t - 1] as usize) < p);
                phase = s;
            } else {
                drop[t] = pat[(t + phase) % p];
            }
        }
        Cadence { repeat, drop, ratio: Some((m, p)), jumps }
    }

    /// Frames per second of the film itself.
    pub fn film_fps(&self, fps: f64) -> f64 {
        self.ratio.map_or(fps, |(m, p)| fps * m as f64 / p as f64)
    }

    /// Frame rate for ffmpeg when only the kept frames are written: the length of the video stays
    /// exactly the same, so the sound stays in step.
    pub fn film_rate_text(&self, v: &VideoInfo) -> String {
        let (n, kept) = (self.drop.len(), self.drop.iter().filter(|&&d| !d).count());
        let mut f = v.fps_text.split('/');
        let a: usize = f.next().and_then(|x| x.parse().ok()).unwrap_or(25);
        let b: usize = f.next().and_then(|x| x.parse().ok()).unwrap_or(1).max(1);
        if n == 0 || kept == 0 {
            return v.fps_text.clone();
        }
        let (num, den) = (a * kept, b * n);
        let g = gcd(num, den);
        format!("{}/{}", num / g, den / g)
    }

    pub fn describe(&self, fps: f64) -> String {
        match self.ratio {
            Some((m, p)) => format!(
                "Film cadence: {:.2} film frames per second in a {:.2} fps video ({} of every {p} frames repeat the previous one; {} of {} frames are repeats).",
                self.film_fps(fps),
                fps,
                p - m,
                self.repeat.iter().filter(|&&r| r).count(),
                self.repeat.len()
            ),
            None => "Film cadence: no repeated frames, every video frame is a film frame.".into(),
        }
    }
}

/// The film frames of a video.
pub struct Film {
    /// video index of the first copy of every film frame
    pub first: Vec<usize>,
    /// film frame shown in every video frame
    pub of: Vec<usize>,
}

impl Film {
    pub fn new(repeat: &[bool]) -> Film {
        let mut first = Vec::with_capacity(repeat.len());
        let mut of = Vec::with_capacity(repeat.len());
        for (i, &r) in repeat.iter().enumerate() {
            if !r || first.is_empty() {
                first.push(i);
            }
            of.push(first.len() - 1);
        }
        Film { first, of }
    }

    /// Every video frame is a film frame.
    pub fn plain(n: usize) -> Film {
        Film { first: (0..n).collect(), of: (0..n).collect() }
    }

    pub fn len(&self) -> usize {
        self.first.len()
    }

    /// The video frames that show film frame `u`.
    pub fn copies(&self, u: usize) -> std::ops::Range<usize> {
        self.first[u]..self.first.get(u + 1).copied().unwrap_or(self.of.len())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Differences of an 18 fps film in a 25 fps video: `phase` shifts the pattern.
    fn film_18_in_25(n: usize, phase: usize) -> Vec<f32> {
        let pat = pattern(18, 25);
        (0..n).map(|t| if pat[(t + phase) % 25] { 0.5 } else { 6.0 + (t % 7) as f32 }).collect()
    }

    #[test]
    fn the_pattern_of_18_in_25_has_7_repeats_3_or_4_apart() {
        let p = pattern(18, 25);
        assert_eq!(p.iter().filter(|&&r| r).count(), 7);
        let at: Vec<usize> = (0..50).filter(|&j| p[j % 25]).collect();
        assert!(at.windows(2).all(|w| w[1] - w[0] == 3 || w[1] - w[0] == 4));
    }

    #[test]
    fn finds_18_fps_in_a_25_fps_video() {
        let c = Cadence::detect(&film_18_in_25(1000, 4), 25.0);
        assert_eq!(c.ratio, Some((18, 25)));
        assert_eq!(c.repeat.iter().filter(|&&r| r).count(), 280);
        assert!((c.film_fps(25.0) - 18.0).abs() < 1e-9);
        assert_eq!(c.jumps, 0);
    }

    #[test]
    fn a_video_without_repeats_has_no_cadence() {
        let d: Vec<f32> = (0..1000).map(|t| 4.0 + (t % 5) as f32).collect();
        let c = Cadence::detect(&d, 17.0);
        assert_eq!(c.ratio, None);
        assert!(c.repeat.iter().all(|&r| !r));
    }

    #[test]
    fn a_still_section_keeps_the_pattern_and_a_join_changes_the_phase() {
        let mut d = film_18_in_25(600, 0);
        // a still, dark section: nothing can be told from the differences
        for v in d[200..300].iter_mut() {
            *v = 0.05;
        }
        // a join: from here on the pattern is two frames later
        let late = film_18_in_25(600, 2);
        d[450..].copy_from_slice(&late[450..]);
        let c = Cadence::detect(&d, 25.0);
        assert_eq!(c.ratio, Some((18, 25)));
        let pat = pattern(18, 25);
        assert!((200..300).all(|t| c.repeat[t] == pat[t % 25]));
        assert!((470..600).all(|t| c.repeat[t] == pat[(t + 2) % 25]));
        assert_eq!(c.jumps, 1);
    }

    #[test]
    fn a_section_without_repeats_keeps_every_frame_but_the_timing_goes_on() {
        let mut d = film_18_in_25(900, 0);
        for (t, v) in d.iter_mut().enumerate().take(600).skip(300) {
            *v = 5.0 + (t % 3) as f32;
        }
        let c = Cadence::detect(&d, 25.0);
        assert_eq!(c.ratio, Some((18, 25)));
        // (a few frames next to the borders may go either way)
        assert!((310..590).all(|t| !c.repeat[t]));
        let kept = c.drop.iter().filter(|&&x| !x).count();
        assert!((646..=650).contains(&kept), "kept = {kept}");
    }

    #[test]
    fn film_frames_and_their_copies() {
        let f = Film::new(&[false, true, false, false, true, true]);
        assert_eq!(f.first, vec![0, 2, 3]);
        assert_eq!(f.of, vec![0, 0, 1, 2, 2, 2]);
        assert_eq!(f.copies(0), 0..2);
        assert_eq!(f.copies(2), 3..6);
        assert_eq!(Film::plain(3).first, vec![0, 1, 2]);
    }

    #[test]
    fn the_film_rate_keeps_the_length_of_the_video() {
        let c = Cadence::detect(&film_18_in_25(1000, 4), 25.0);
        let v = VideoInfo { path: String::new(), w: 2, h: 2, fps: 25.0, fps_text: "25/1".into(), duration: 40.0, n: 1000, audio: false, full_range: false, bars: None, full_w: 0 };
        assert_eq!(c.film_rate_text(&v), "18/1");
    }
}
