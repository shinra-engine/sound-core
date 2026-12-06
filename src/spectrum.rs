//! Piano-roll spectrum analysis (`AnalyzeWaveData2` and helpers), F0 tracking,
//! and spectrum post-processing (`SmoothSndSpc`, `SharpSndSpc`, `AnalyzeFixFlg`,
//! `SetSsWeight`, `SpcFilter`, `GetWVol`, `AddWaveData`).
//!
//! Each bin is a direct single-frequency DFT on a decimated copy of the signal
//! with a window of a fixed number of cycles (constant-Q).

use std::f64::consts::{FRAC_PI_2, TAU};
use std::sync::OnceLock;

use crate::window_table::W1024;

/// Plane order in the output: `[frame][plane][bin]`.
pub const PLANES: usize = 5;
pub const PLANE_STEREO: usize = 0;
pub const PLANE_SIDE: usize = 1;
pub const PLANE_MID: usize = 2;
pub const PLANE_L: usize = 3;
pub const PLANE_R: usize = 4;

pub const FLAG_STEREO: u32 = 0x01;
pub const FLAG_SIDE: u32 = 0x02;
pub const FLAG_MID: u32 = 0x04;
pub const FLAG_L: u32 = 0x08;
pub const FLAG_R: u32 = 0x10;
pub const FLAG_F0: u32 = 0x20;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kernel {
    /// 34 cycles, table window.
    Table,
    /// 26 cycles, trapezoid window.
    Trapezoid,
}

/// Analysis parameters (the shared struct `P`).
#[derive(Clone, Debug)]
pub struct SpecParams {
    pub sr: i32,
    pub channels: usize,
    /// MIDI note of the lowest semitone.
    pub note_lo: i32,
    /// Number of semitones.
    pub n_semi: usize,
    /// Bins per semitone (1, 5 or 10).
    pub div: usize,
    /// Decimation factor: use the first pyramid level where `sr>>L < ovs*f`.
    pub ovs: i32,
    pub flags: u32,
    pub n_frames: usize,
    pub fps: i32,
    pub start_sample: i64,
    pub kernel: Kernel,
    /// F0 in 1/100 cent units instead of cents.
    pub f0_fine: bool,
    pub a4: f64,
}

impl SpecParams {
    /// Sensible defaults: C1..C8 range (84 semitones), 5 bins per semitone, 100 fps.
    pub fn new(sr: i32, channels: usize, n_samples: usize) -> Self {
        let fps = 100;
        SpecParams {
            sr,
            channels,
            note_lo: 24,
            n_semi: 84,
            div: 5,
            ovs: 8,
            flags: if channels == 2 {
                FLAG_STEREO | FLAG_SIDE | FLAG_MID | FLAG_L | FLAG_R
            } else {
                FLAG_L
            },
            n_frames: n_samples * fps as usize / sr.max(1) as usize,
            fps,
            start_sample: 0,
            kernel: Kernel::Table,
            f0_fine: false,
            a4: 440.0,
        }
    }

    #[inline]
    pub fn n_bins(&self) -> usize {
        self.n_semi * self.div
    }

    /// Fractional MIDI note of bin `b`.
    #[inline]
    pub fn bin_note(&self, b: usize) -> f64 {
        self.note_lo as f64 + (b as f64 - (self.div / 2) as f64) / self.div as f64
    }

    #[inline]
    pub fn bin_freq(&self, b: usize) -> f64 {
        self.a4 * 2f64.powf((self.bin_note(b) - 69.0) * 0.0833333333333333)
    }

    #[inline]
    fn cents_freq(&self, c: f64) -> f64 {
        2f64.powf((c - 6900.0) * 0.000833333333333333) * self.a4
    }
}

fn sin_table() -> &'static [f64] {
    static T: OnceLock<Vec<f64>> = OnceLock::new();
    T.get_or_init(|| (0..1280).map(|k| (TAU * k as f64 / 1024.0).sin()).collect())
}

// ---------------------------------------------------------------- pyramid

/// 8-level `[1,2,1]/4` decimation pyramid (level k has `n >> k` samples).
pub struct Pyramid {
    pub levels: Vec<Vec<i32>>,
}

impl Pyramid {
    fn build(level0: Vec<i32>) -> Self {
        let mut levels = vec![level0];
        for k in 1..8 {
            let y = &levels[k - 1];
            let len = levels[0].len() >> k;
            let mut z = vec![0i32; len];
            for j in 1..len {
                let a = y.get(2 * j - 1).copied().unwrap_or(0);
                let b = y.get(2 * j + 1).copied().unwrap_or(0);
                z[j] = ((a + b) >> 2) + (y[2 * j] >> 1);
            }
            levels.push(z);
        }
        Pyramid { levels }
    }
}

struct Pyramids {
    l: Pyramid,
    r: Option<Pyramid>,
    mid: Option<Pyramid>,
    side: Option<Pyramid>,
}

impl Pyramids {
    fn new(pcm: &[i16], p: &SpecParams) -> Self {
        let ch = p.channels;
        let n = pcm.len() / ch;
        if ch == 2 {
            let l = Pyramid::build((0..n).map(|i| pcm[2 * i] as i32).collect());
            let r = Pyramid::build((0..n).map(|i| pcm[2 * i + 1] as i32).collect());
            let combine = |f: fn(i32, i32) -> i32| Pyramid {
                levels: l
                    .levels
                    .iter()
                    .zip(&r.levels)
                    .map(|(a, b)| a.iter().zip(b).map(|(&x, &y)| f(x, y)).collect())
                    .collect(),
            };
            let f0 = p.flags & FLAG_F0 != 0;
            let side = (f0 && p.flags & FLAG_SIDE != 0).then(|| combine(|a, b| (a - b) >> 1));
            let mid = (f0 && p.flags & (FLAG_MID | FLAG_STEREO) != 0)
                .then(|| combine(|a, b| (a + b) >> 1));
            Pyramids {
                l,
                r: Some(r),
                mid,
                side,
            }
        } else {
            let l = Pyramid::build((0..n).map(|i| pcm[i * ch] as i32).collect());
            Pyramids {
                l,
                r: None,
                mid: None,
                side: None,
            }
        }
    }
}

// ---------------------------------------------------------------- kernels

fn level_for(p: &SpecParams, f: f64, max: usize) -> usize {
    let mut l = 0;
    while l < max && p.ovs as f64 * f <= (p.sr >> l) as f64 {
        l += 1;
    }
    l
}

/// Single-frequency DFT of `x` around sample `p` (unscaled by the final ×2).
fn kernel(x: &[i32], p: i64, sr_l: f64, f: f64, kind: Kernel) -> (f64, f64) {
    let t = sin_table();
    let len = x.len() as i64;
    let cycles = if kind == Kernel::Table { 34.0 } else { 26.0 };
    let n = (sr_l * cycles / f + 0.5) as i64;
    let s0 = (p - n / 2).max(0);
    let cnt = if s0 + n <= len { n } else { len - s0 };
    if cnt <= 0 {
        return (0.0, 0.0);
    }
    let ph_step = (f * 67108864.0 / sr_l + 0.5) as i64 as u32;
    let (mut c, mut s) = (0.0, 0.0);
    let mut ph: u32 = 0;
    let mut acc = |v: f64, ph: &mut u32| {
        let k = ((*ph >> 16) & 1023) as usize;
        c += v * t[k + 256];
        s += v * t[k];
        *ph = ph.wrapping_add(ph_step);
    };
    match kind {
        Kernel::Table => {
            let w_step = (0x400_0000 / cnt) as u32;
            let mut wph: u32 = 0;
            for i in s0..s0 + cnt {
                let v = x[i as usize] as f64 * W1024[((wph >> 16) & 1023) as usize];
                acc(v, &mut ph);
                wph = wph.wrapping_add(w_step);
            }
            let g = FRAC_PI_2 / cnt as f64;
            (g * c, g * s)
        }
        Kernel::Trapezoid => {
            let r = (cnt as f64 * 0.25 + 0.5) as i64;
            let mut w = 0.0;
            let inc = if r > 0 { 1.0 / r as f64 } else { 0.0 };
            for i in s0..s0 + r {
                w += inc;
                acc(x[i as usize] as f64 * w, &mut ph);
            }
            for i in s0 + r..s0 + cnt - r {
                acc(x[i as usize] as f64, &mut ph);
            }
            for i in (s0 + cnt - r).max(s0 + r)..s0 + cnt {
                w -= inc;
                acc(x[i as usize] as f64 * w, &mut ph);
            }
            let g = FRAC_PI_2 / (cnt as f64 * 0.75);
            (g * c, g * s)
        }
    }
}

// ---------------------------------------------------------------- AnalyzeWaveData2

/// Per-frame F0 info for one plane: `{pitch, min, max, amp_corr, peak_to_peak}`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct F0Info {
    /// Cents (MIDI*100), or 1/100 cents if `f0_fine`.
    pub pitch: i32,
    pub min: i32,
    pub max: i32,
    pub amp_corr: i32,
    pub peak_to_peak: i32,
}

pub struct Analysis {
    /// `[frame][PLANES][n_bins]` linear magnitudes.
    pub spec: Vec<u16>,
    /// `[frame][PLANES]` (only when `FLAG_F0`).
    pub f0: Vec<[F0Info; PLANES]>,
}

pub struct Analyzer<'a> {
    p: &'a SpecParams,
    pyr: Pyramids,
    nsub: Vec<usize>,
    freqs: Vec<f64>,
}

impl<'a> Analyzer<'a> {
    pub fn new(pcm: &[i16], p: &'a SpecParams) -> Self {
        let nb = p.n_bins();
        let freqs: Vec<f64> = (0..nb).map(|b| p.bin_freq(b)).collect();
        let hop = p.sr / p.fps.max(1);
        let nsub = freqs
            .iter()
            .map(|&f| {
                if 2.0 * f > p.sr as f64 {
                    0
                } else {
                    let win17 = (p.sr as f64 * 17.0 / f + 0.5) as i32;
                    ((2.0 * hop as f64 / win17.max(1) as f64 + 1.0) as i32).clamp(1, 8) as usize
                }
            })
            .collect();
        Analyzer {
            p,
            pyr: Pyramids::new(pcm, p),
            nsub,
            freqs,
        }
    }

    fn binspec(&self, pyr: &Pyramid, t: usize, buf: &mut [(f64, f64)]) {
        let p = self.p;
        for (b, &f) in self.freqs.iter().enumerate() {
            let dst = &mut buf[b * 8..b * 8 + 8];
            if 2.0 * f > p.sr as f64 {
                dst.fill((0.0, 0.0));
                continue;
            }
            let l = level_for(p, f, 7);
            let x = &pyr.levels[l];
            let sr_l = p.sr as f64 / (1 << l) as f64;
            let n = self.nsub[b];
            if n < 1 {
                continue;
            }
            let hop_s = (p.sr / (n as i32 * p.fps)) as i64;
            let mut pos = (t as f64 * p.sr as f64 / p.fps as f64) as i64 + p.start_sample
                - ((n as i64 - 1) * hop_s) / 2;
            for d in dst.iter_mut().take(n) {
                let (re, im) = kernel(x, pos >> l, sr_l, f, p.kernel);
                *d = (2.0 * re, 2.0 * im);
                pos += hop_s;
            }
        }
    }

    fn combine(&self, out: &mut [u16], a: &[(f64, f64)], b: Option<&[(f64, f64)]>) {
        let p = self.p;
        let nb = p.n_bins();
        let mag = |z: (f64, f64)| (z.0 * z.0 + z.1 * z.1).sqrt() as i64;
        for bin in 0..nb {
            let n = self.nsub[bin];
            let avg = |g: &dyn Fn(usize) -> (f64, f64)| -> u16 {
                if n == 0 {
                    return 0;
                }
                ((0..n).map(|s| mag(g(s))).sum::<i64>() / n as i64).min(0xFFFF) as u16
            };
            let ai = |s: usize| a[bin * 8 + s];
            match b {
                Some(b) => {
                    let bi = |s: usize| b[bin * 8 + s];
                    if p.flags & FLAG_SIDE != 0 {
                        out[PLANE_SIDE * nb + bin] =
                            avg(&|s| ((ai(s).0 - bi(s).0) * 0.5, (ai(s).1 - bi(s).1) * 0.5));
                    }
                    if p.flags & (FLAG_MID | FLAG_STEREO) != 0 {
                        out[PLANE_MID * nb + bin] =
                            avg(&|s| ((ai(s).0 + bi(s).0) * 0.5, (ai(s).1 + bi(s).1) * 0.5));
                    }
                    if p.flags & (FLAG_L | FLAG_STEREO) != 0 {
                        out[PLANE_L * nb + bin] = avg(&ai);
                    }
                    if p.flags & (FLAG_R | FLAG_STEREO) != 0 {
                        out[PLANE_R * nb + bin] = avg(&bi);
                    }
                    if p.flags & FLAG_STEREO != 0 {
                        out[PLANE_STEREO * nb + bin] = ((out[PLANE_R * nb + bin] as u32
                            + out[PLANE_L * nb + bin] as u32)
                            >> 1) as u16;
                    }
                }
                None => {
                    let v = avg(&ai);
                    for k in 0..PLANES {
                        out[k * nb + bin] = v;
                    }
                }
            }
        }
    }

    /// Compute one frame: writes `PLANES * n_bins` values into `out`.
    pub fn frame(&self, t: usize, out: &mut [u16]) -> Option<[F0Info; PLANES]> {
        let nb = self.p.n_bins();
        let mut a = vec![(0.0, 0.0); nb * 8];
        self.binspec(&self.pyr.l, t, &mut a);
        let b = self.pyr.r.as_ref().map(|r| {
            let mut b = vec![(0.0, 0.0); nb * 8];
            self.binspec(r, t, &mut b);
            b
        });
        self.combine(out, &a, b.as_deref());
        (self.p.flags & FLAG_F0 != 0).then(|| self.f0_frame(t, out))
    }

    /// `AnalyzeWaveData2`: all frames.
    pub fn run(&self) -> Analysis {
        let stride = PLANES * self.p.n_bins();
        let mut spec = vec![0u16; self.p.n_frames * stride];
        let mut f0 = Vec::new();
        for t in 0..self.p.n_frames {
            if let Some(info) = self.frame(t, &mut spec[t * stride..(t + 1) * stride]) {
                f0.push(info);
            }
        }
        Analysis { spec, f0 }
    }

    // ------------------------------------------------------------ F0

    fn f0_frame(&self, t: usize, frame: &[u16]) -> [F0Info; PLANES] {
        let p = self.p;
        let nb = p.n_bins();
        let mut g = [F0Info::default(); PLANES];
        let plane = |k: usize| &frame[k * nb..(k + 1) * nb];
        if let Some(pyr_r) = &self.pyr.r {
            if let (true, Some(s)) = (p.flags & FLAG_SIDE != 0, &self.pyr.side) {
                g[PLANE_SIDE] = self.chan_f0(plane(PLANE_SIDE), s, t);
            }
            if let (true, Some(m)) = (p.flags & (FLAG_MID | FLAG_STEREO) != 0, &self.pyr.mid) {
                g[PLANE_MID] = self.chan_f0(plane(PLANE_MID), m, t);
            }
            if p.flags & FLAG_L != 0 {
                g[PLANE_L] = self.chan_f0(plane(PLANE_L), &self.pyr.l, t);
            }
            if p.flags & FLAG_R != 0 {
                g[PLANE_R] = self.chan_f0(plane(PLANE_R), pyr_r, t);
            }
            if p.flags & FLAG_STEREO != 0 {
                let mut g0 = g[PLANE_MID];
                let cc = if p.f0_fine {
                    (g0.pitch + 50) / 100
                } else {
                    g0.pitch
                };
                let pl = self.minmax(&self.pyr.l.levels[0], cc, t).2;
                let pr = self.minmax(&pyr_r.levels[0], cc, t).2;
                g0.peak_to_peak = pl.max(pr);
                g[PLANE_STEREO] = g0;
            }
        } else {
            let info = self.chan_f0(plane(PLANE_L), &self.pyr.l, t);
            g = [info; PLANES];
        }
        g
    }

    fn chan_f0(&self, plane: &[u16], pyr: &Pyramid, t: usize) -> F0Info {
        let p = self.p;
        let (s, h) = self.coarse_pitch(plane);
        let off = [0, 0, 1200, 1902, 2400][h];
        let c = self.refine_spec(pyr, (s + p.note_lo) * 100 + off, t) - off;
        let (pitch, corr) = self.refine_amdf(&pyr.levels[0], c, t);
        let cc = if p.f0_fine { (pitch + 50) / 100 } else { pitch };
        let (min, max, pp) = self.minmax(&pyr.levels[0], cc, t);
        F0Info {
            pitch,
            min,
            max,
            amp_corr: (pp as f64 * corr) as i32,
            peak_to_peak: pp,
        }
    }

    fn coarse_pitch(&self, plane: &[u16]) -> (i32, usize) {
        let p = self.p;
        let n = p.n_semi;
        let mut a: Vec<f64> = (0..n)
            .map(|i| plane[i * p.div + p.div / 2] as f64)
            .collect();
        let mx = a.iter().copied().fold(0.0, f64::max);
        for v in &mut a {
            if *v < (mx as i64 / 100) as f64 {
                *v = 0.0;
            }
        }
        let k = harmonic_template();
        let mut best = (i32::MIN, 0usize);
        for o in 0..n {
            let lo = o.saturating_sub(36);
            let hi = (o + 36).min(n - 1);
            let sal: f64 = (lo..=hi)
                .map(|i| a[i] * k[(64 + i as i64 - o as i64) as usize])
                .sum();
            let sal = sal as i32;
            if sal > best.0 {
                best = (sal, o);
            }
        }
        let s = best.1;
        let at = |i: usize| a.get(i).copied().unwrap_or(0.0);
        let (v1, mut v2, mut v3, mut v4) = (at(s), at(s + 12), at(s + 19), at(s + 24));
        if (s as i32 + p.note_lo) < 3600 {
            v2 *= 4.0;
            v3 *= 4.0;
            v4 *= 8.0;
        }
        let (mut h, mut bv) = (1, v1);
        if bv < v2 {
            h = 2;
            bv = v2;
        }
        if bv < v3 {
            h = 3;
            bv = v3;
        }
        if bv < v4 {
            h = 4;
        }
        (s as i32, h)
    }

    fn refine_spec(&self, pyr: &Pyramid, mut c: i32, t: usize) -> i32 {
        let p = self.p;
        let f0 = p.cents_freq(c as f64);
        let l = level_for(p, f0, 7);
        let x = &pyr.levels[l];
        let sr_l = p.sr as f64 / (1 << l) as f64;
        let pos = ((t as f64 * p.sr as f64 / p.fps as f64) as i64 + p.start_sample) >> l;
        for step in [25, 5, 1] {
            let (mut best, mut best_pow) = (2, 0.0);
            for j in 0..5 {
                let f = p.cents_freq((c - 2 * step + j * step) as f64);
                let (re, im) = kernel(x, pos, sr_l, f, p.kernel);
                let pw = re * re + im * im;
                if pw > best_pow {
                    best_pow = pw;
                    best = j;
                }
            }
            c += (best - 2) * step;
        }
        c
    }

    fn refine_amdf(&self, x: &[i32], c: i32, t: usize) -> (i32, f64) {
        let p = self.p;
        let n = x.len() as i64;
        let sr = p.sr as f64;
        let f0 = p.cents_freq(c as f64);
        let s5 = sr * 5.0;
        let mut wn = (s5 / f0) as i64;
        let ctr = (t as f64 * sr / p.fps as f64) as i64 + p.start_sample;
        let s0 = (ctr - wn).max(0);
        let mut amdf = |cents: f64| -> f64 {
            let lag = s5 / p.cents_freq(cents);
            let li = lag as i64;
            let fr = ((lag - li as f64) * 256.0) as i64;
            if s0 + li + 1 + wn > n {
                wn = n - s0 - li - 1;
            }
            let mut sum = 0.0;
            for i in 0..wn.max(0) {
                let (a, b, c) = (
                    x[(s0 + li + i) as usize] as i64,
                    x[(s0 + li + i + 1) as usize] as i64,
                    x[(s0 + i) as usize] as i64,
                );
                sum += (a * (256 - fr) + b * fr - c * 256).abs() as f64;
            }
            sum
        };
        let argmin = |f: &mut dyn FnMut(i32) -> f64, lo: i32, hi: i32| {
            let (mut bk, mut bv) = (lo, f(lo));
            for k in lo + 1..=hi {
                let v = f(k);
                if v < bv {
                    bv = v;
                    bk = k;
                }
            }
            bk
        };
        let bc = c + argmin(&mut |k| amdf((c + k) as f64), -5, 5);
        let result = if p.f0_fine {
            let mut v = bc * 100;
            for step in [20, 4, 1] {
                let base = v;
                v = base + step * argmin(&mut |j| amdf((base + step * j) as f64 / 100.0), -2, 2);
            }
            v
        } else {
            bc
        };

        // Normalized correlation at one period of bc.
        let per = sr / p.cents_freq(bc as f64);
        let (pi, pf) = (per as i64, per - per.trunc());
        let mut w2 = (2.0 * sr / f0) as i64;
        let s = (ctr - (2 * w2) / 3).max(0);
        if s + pi + 1 + w2 > n {
            w2 = n - s - pi - 1;
        }
        let (mut sab, mut saa, mut sbb) = (0.0, 0.0, 0.0);
        for i in 0..w2.max(0) {
            let a = x[(s + i) as usize] as f64;
            let b = x[(s + pi + i) as usize] as f64 * (1.0 - pf)
                + x[(s + pi + i + 1) as usize] as f64 * pf;
            sab += a * b;
            saa += a * a;
            sbb += b * b;
        }
        let den = (saa * sbb).sqrt();
        let corr = if den == 0.0 {
            0.0
        } else {
            (sab / den).clamp(0.0, 1.0)
        };
        (result, corr)
    }

    fn minmax(&self, x: &[i32], c: i32, t: usize) -> (i32, i32, i32) {
        let p = self.p;
        let n = x.len() as i64;
        let sr = p.sr as i64;
        let fps = p.fps as i64;
        let hop = (sr - 1 + fps) / fps;
        let ctr = (t as f64 * p.sr as f64 / p.fps as f64) as i64;
        let range = |s: i64, len: i64| {
            let cnt = if s + len <= n { len } else { n - s };
            let (mut mn, mut mx) = (32767, -32768);
            for i in s..s + cnt.max(0) {
                mn = mn.min(x[i as usize]);
                mx = mx.max(x[i as usize]);
            }
            (mn, mx, cnt)
        };
        let s = (p.start_sample + ctr - hop / 2).max(0);
        let (mn, mx, cnt) = range(s, hop);
        let l2 = (p.sr as f64 * 1.25 / p.cents_freq(c as f64)) as i64;
        let pp = if cnt < l2 {
            let s2 = (p.start_sample + ctr - l2 / 2).max(0);
            let (mn2, mx2, _) = range(s2, l2);
            mx2 - mn2
        } else {
            mx - mn
        };
        (mn, mx, pp)
    }
}

fn harmonic_template() -> &'static [f64; 128] {
    static K: OnceLock<[f64; 128]> = OnceLock::new();
    K.get_or_init(|| {
        let mut k = [0.0f64; 128];
        for h in 1..=8 {
            for m in 1..=32 {
                let w = if h == 1 {
                    (1.0 / m as f64).sqrt()
                } else {
                    1.0 / (m * h) as f64
                };
                let x = (m as f64 / h as f64).ln() / 2f64.ln() * 12.0;
                let i = x as i64;
                let sign = if h == 1 { 1.0 } else { -1.0 };
                let (j, fr) = if x >= 0.0 {
                    (i + 1, (i as f64 + 1.0 - x).abs())
                } else {
                    (i - 1, (i as f64 - 1.0 - x).abs())
                };
                let (a, b) = ((64 + i) as usize, (64 + j) as usize);
                if a < 128 {
                    k[a] += sign * fr * w;
                }
                if b < 128 {
                    k[b] += sign * (1.0 - fr) * w;
                }
            }
        }
        for v in &mut k[101..] {
            *v = 0.0;
        }
        k
    })
}

/// Convenience: analyze interleaved i16 PCM.
pub fn analyze(pcm: &[i16], p: &SpecParams) -> Analysis {
    Analyzer::new(pcm, p).run()
}

// ---------------------------------------------------------------- post-processing

/// `SmoothSndSpc`: adaptive 3-tap temporal smoothing of rows `[start, start+count)`.
pub fn smooth_snd_spc(spec: &mut [u16], n_rows: usize, width: usize, start: usize, count: usize) {
    let count = count.min(n_rows.saturating_sub(start));
    let mut prev2 = vec![0i32; width];
    let mut prev1 = vec![0i32; width];
    for r in start..start + count {
        let orig: Vec<i32> = spec[r * width..(r + 1) * width]
            .iter()
            .map(|&v| v as i32)
            .collect();
        for j in 0..width {
            let x = orig[j];
            let n1 = if r + 1 < n_rows {
                spec[(r + 1) * width + j] as i32
            } else {
                0
            };
            let n2 = if r + 2 < n_rows {
                spec[(r + 2) * width + j] as i32
            } else {
                0
            };
            let m1 = (prev2[j] + prev1[j] + x) / 3;
            let m2 = if r + 1 < n_rows {
                (n1 + prev1[j] + x) / 3
            } else {
                0
            };
            let m3 = if r + 2 < n_rows { (n1 + n2 + x) / 3 } else { 0 };
            let (d1, d2, d3) = ((m1 - x).abs(), (m2 - x).abs(), (m3 - x).abs());
            let y = if d1 < d2 {
                if d3 <= d1 { m3 } else { m1 }
            } else if d2 < d3 {
                m2
            } else {
                m3
            };
            spec[r * width + j] = y as u16;
        }
        prev2 = std::mem::replace(&mut prev1, orig);
    }
}

/// `SharpSndSpc`: sharpen peaks along pitch and suppress the 2nd/3rd harmonics.
pub fn sharp_snd_spc(spec: &mut [u16], width: usize, start: usize, count: usize, div: usize) {
    for r in start..start + count {
        let row: Vec<i32> = spec[r * width..(r + 1) * width]
            .iter()
            .map(|&v| v as i32)
            .collect();
        for j in 1..width.saturating_sub(1) {
            let c = row[j];
            let mut v = c;
            if c < row[j + 1] {
                v = ((c * c) / row[j + 1] + c) / 2;
            }
            if c < row[j - 1] {
                v = ((v * c) / row[j - 1] + v) / 2;
            }
            let o12 = if j >= 12 * div { row[j - 12 * div] } else { 0 };
            let o19 = if j >= 19 * div { row[j - 19 * div] } else { 0 };
            spec[r * width + j] = (v - o12 / 6 - o19 / 12).clamp(0, 65535) as u16;
        }
    }
}

/// `AnalyzeFixFlg`: mark frames whose pitch is unreliable (1) vs valid (0).
pub fn analyze_fix_flg(pitch: &[i32], a: &[i32], b: &[i32], thr_a: i32, thr_b: i32) -> Vec<u8> {
    let n = pitch.len();
    let mut flg = vec![0u8; n];
    let mut state = 1u8;
    for i in 0..n {
        state = if state == 0 {
            ((a[i] as f64) < thr_a as f64 * 0.3981 || (b[i] as f64) < thr_b as f64 * 0.9) as u8
        } else {
            (a[i] < thr_a || (b[i] as f64) < thr_b as f64 * 1.1) as u8
        };
        flg[i] = state;
    }
    for i in 0..n.saturating_sub(1) {
        if (pitch[i] - pitch[i + 1]).abs() > 799 {
            flg[i] = 1;
            flg[i + 1] = 1;
        }
    }
    for l in 1..=10usize {
        if n < l + 2 {
            break;
        }
        for j in 0..n - l - 1 {
            if flg[j] == 0
                && flg[j + l + 1] == 0
                && (j..=j + l).all(|k| (pitch[k] - pitch[k + 1]).abs() <= 200)
            {
                flg[j + 1..=j + l].fill(0);
            }
        }
        for j in 0..n - l - 1 {
            if flg[j] == 1 && flg[j + l + 1] == 1 {
                flg[j + 1..=j + l].fill(1);
            }
        }
    }
    flg
}

/// `SetSsWeight`: harmonic-comb masks per track (16) for an FFT of size `n`.
/// `notes[128]` holds a 16-bit track mask per MIDI note. Returns `[16][n/2+1]`.
pub fn set_ss_weight(notes: &[u16; 128], sr: i32, n: usize) -> Vec<f64> {
    let nb = n / 2 + 1;
    let mut wt = vec![0.0; 16 * nb];
    let mut tot = vec![0.0; nb];
    for (note, &mask) in notes.iter().enumerate() {
        if mask == 0 {
            continue;
        }
        let f = 440.0 * 2f64.powf((100.0 * note as f64 - 6900.0) / 1200.0);
        for k in 0..16 {
            if mask & (1 << k) == 0 {
                continue;
            }
            for i in 0..nb {
                let h = i as f64 / (f / (sr as f64 / n as f64));
                if h > 32.0 {
                    break;
                }
                let hr = (h + 0.5) as i32;
                let (mut lo, mut hi) = (0.03, 0.06);
                if hr > 0 {
                    lo = f64::max(0.03, 7.5 / (hr as f64 * f));
                    hi = f64::max(0.06, 15.0 / (hr as f64 * f));
                }
                let d = (h - hr as f64).abs();
                let w = if d < lo {
                    1.0
                } else if d < hi {
                    1.0 - (d - lo) / (hi - lo)
                } else {
                    0.0
                };
                wt[k * nb + i] += w;
                tot[i] += w;
            }
        }
    }
    for i in 0..nb {
        if tot[i] > 1.0 {
            for k in 0..16 {
                wt[k * nb + i] /= tot[i];
            }
        }
    }
    wt
}

/// `SpcFilter`: multiply every frame of an `[frames][n/2+1]` spectrum by `filt`.
pub fn spc_filter(spec: &mut [f64], filt: &[f64]) {
    let nb = filt.len();
    for fr in spec.chunks_exact_mut(nb) {
        for (s, f) in fr.iter_mut().zip(filt) {
            *s *= f;
        }
    }
}

/// `GetWVol`: per-channel peak |sample| of `cnt` frames starting at frame `start`.
pub fn get_wvol(pcm: &[i16], ch: usize, start: usize, cnt: usize) -> (u32, u32) {
    let (mut l, mut r) = (0u32, 0u32);
    for i in start..start + cnt {
        if let Some(&v) = pcm.get(i * ch) {
            l = l.max(v.unsigned_abs() as u32);
        }
        if let (2, Some(&v)) = (ch, pcm.get(i * ch + 1)) {
            r = r.max(v.unsigned_abs() as u32);
        }
    }
    if ch != 2 {
        r = l;
    }
    (l, r)
}

/// `AddWaveData` (16-bit): mix `src` into `dst` (or subtract), saturating.
pub fn add_wave_data(dst: &mut [i16], src: &[i16], subtract: bool) {
    for (d, &s) in dst.iter_mut().zip(src) {
        *d = if subtract {
            d.saturating_sub(s)
        } else {
            d.saturating_add(s)
        };
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::f64::consts::PI;

    fn sine(freq: f64, sr: i32, secs: f64, amp: f64) -> Vec<i16> {
        (0..(sr as f64 * secs) as usize)
            .map(|i| (amp * (2.0 * PI * freq * i as f64 / sr as f64).sin()) as i16)
            .collect()
    }

    #[test]
    fn a4_sine_peaks_at_note_69() {
        let sr = 44100;
        let pcm = sine(440.0, sr, 1.0, 10000.0);
        let mut p = SpecParams::new(sr, 1, pcm.len());
        p.n_frames = 50;
        let a = analyze(&pcm, &p);
        let nb = p.n_bins();
        let frame = &a.spec[25 * PLANES * nb..25 * PLANES * nb + nb];
        let peak = (0..nb).max_by_key(|&b| frame[b]).unwrap();
        assert!(
            (p.bin_note(peak) - 69.0).abs() < 0.01,
            "peak note {}",
            p.bin_note(peak)
        );
        // Linear amplitude ~ A*pi/2.
        let v = frame[peak] as f64;
        assert!((v / (10000.0 * PI / 2.0) - 1.0).abs() < 0.1, "{v}");
    }

    #[test]
    fn f0_tracks_sine() {
        let sr = 44100;
        let pcm = sine(261.6256, sr, 1.0, 10000.0); // C4
        let mut p = SpecParams::new(sr, 1, pcm.len());
        p.n_frames = 50;
        p.flags |= FLAG_F0;
        let a = analyze(&pcm, &p);
        let pitch = a.f0[25][PLANE_L].pitch;
        assert!((pitch - 6000).abs() <= 2, "{pitch}");
    }

    #[test]
    fn stereo_planes() {
        let sr = 22050;
        let l = sine(440.0, sr, 0.5, 8000.0);
        let pcm: Vec<i16> = l.iter().flat_map(|&v| [v, 0]).collect();
        let mut p = SpecParams::new(sr, 2, l.len());
        p.n_frames = 20;
        let a = analyze(&pcm, &p);
        let nb = p.n_bins();
        let f = &a.spec[10 * PLANES * nb..11 * PLANES * nb];
        let bin = (69 - p.note_lo) as usize * p.div + p.div / 2;
        let (lv, rv, st) = (
            f[PLANE_L * nb + bin],
            f[PLANE_R * nb + bin],
            f[PLANE_STEREO * nb + bin],
        );
        assert!(lv > 10000 && rv < 100, "{lv} {rv}");
        assert_eq!(st as u32, (lv as u32 + rv as u32) / 2);
    }
}
