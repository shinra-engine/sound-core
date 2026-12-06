//! Playback DSP on interleaved 16-bit PCM: `TimeStretch` (SOLA), `PitchShift`
//! (linear resampler), `SetEqPrm`/`Equalize` (10-band peaking biquads),
//! `Matrix` (stereo ops / vocal cut) and `CreateSound` (note preview synth).

use std::f64::consts::{FRAC_PI_2, PI};

// ---------------------------------------------------------------- TimeStretch

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SyncMode {
    None,
    ZeroCross,
    Sad,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Fade {
    EqualPower,
    Linear,
    Mix,
}

/// Streaming SOLA time-stretcher (state of the original's `st[8]` block).
#[derive(Clone, Debug)]
pub struct TimeStretch {
    /// Block size parameter in frames (`st[0]`).
    pub n: usize,
    pub ch: usize,
    pub sync: SyncMode,
    pub fade: Fade,
    carry_len: usize,
    carry_off: usize,
    align_carry: i64,
}

impl TimeStretch {
    pub fn new(n: usize, ch: usize, flags: i32) -> Self {
        let sync = match flags.rem_euclid(4) {
            1 => SyncMode::ZeroCross,
            2 => SyncMode::Sad,
            _ => SyncMode::None,
        };
        let fade = match flags >> 2 {
            0 => Fade::EqualPower,
            1 => Fade::Linear,
            _ => Fade::Mix,
        };
        Self {
            n,
            ch,
            sync,
            fade,
            carry_len: 0,
            carry_off: 0,
            align_carry: 0,
        }
    }

    pub fn reset(&mut self) {
        self.carry_len = 0;
        self.carry_off = 0;
        self.align_carry = 0;
    }

    /// Frames produced per call for ratio `r_out`.
    pub fn out_len(&self, r_out: f64) -> usize {
        ((self.n / 2) as f64 * r_out) as usize
    }

    /// Frames `out` must hold (output plus the overflow carried to the next call).
    pub fn out_capacity(&self, r_out: f64) -> usize {
        self.out_len(r_out) + (self.n as f64 * r_out / 20.0) as usize + 2
    }

    /// One block. `src` is the whole interleaved signal, `pos` the current frame.
    /// Writes `out_len(r_out)` frames (plus carry) to `out`. Input advances by
    /// about `(n/2) * r_in` frames; the caller moves `pos` forward by that.
    pub fn process(
        &mut self,
        src: &[i16],
        pos: usize,
        out: &mut [i16],
        r_in: f64,
        r_out: f64,
    ) -> usize {
        let ch = self.ch;
        let out_len = self.out_len(r_out);
        let total = src.len() / ch;
        let get = |f: i64, c: usize| -> i32 {
            if f < 0 || f as usize >= total {
                0
            } else {
                src[f as usize * ch + c] as i32
            }
        };

        if r_in == r_out {
            for i in 0..out_len {
                for c in 0..ch {
                    out[i * ch + c] = get((pos + i) as i64, c) as i16;
                }
            }
            return out_len;
        }

        // Move last call's overflow to the front.
        out.copy_within(
            self.carry_off * ch..(self.carry_off + self.carry_len) * ch,
            0,
        );
        let mut o = self.carry_len;
        let l = ((self.n as f64 * r_out / 20.0) as usize).max(3);
        let x = 2 * l / 3;
        let q = l / 3;
        let pos = pos as i64;
        let w = FRAC_PI_2 / (l as f64 / 3.0);

        loop {
            let a = (o as f64 * r_in / r_out) as i64 + pos + self.align_carry;
            let next = o + l;
            self.align_carry = 0;
            let mut b = (next as f64 * r_in / r_out) as i64 + pos;
            match self.sync {
                SyncMode::Sad => {
                    let k = sad_search(
                        &get,
                        ch,
                        a + x as i64,
                        b - l as i64 + x as i64,
                        q,
                        l / 2 + 1,
                    );
                    b += k;
                    self.align_carry = k;
                }
                SyncMode::ZeroCross => {
                    let z1 = zero_cross(&get, ch, a + x as i64, q);
                    let z2 = zero_cross(&get, ch, b - l as i64 + x as i64, q);
                    if let (Some(z1), Some(z2)) = (z1, z2) {
                        let d = z2 as i64 - z1 as i64;
                        b += d;
                        self.align_carry = d;
                    }
                }
                SyncMode::None => {}
            }
            if out_len < next {
                self.carry_len = next - out_len;
                self.carry_off = out_len;
            } else {
                self.carry_len = 0;
                self.carry_off = 0;
            }
            for c in 0..ch {
                for i in 0..x {
                    out[(o + i) * ch + c] = get(a + i as i64, c) as i16;
                }
                for j in 0..l - x {
                    let av = get(a + (x + j) as i64, c) as f64;
                    let bv = get(b - l as i64 + (x + j) as i64, c) as f64;
                    let th = j as f64 * w;
                    let r = j as f64 * 3.0 / l as f64;
                    let eq = (th.cos() * av + th.sin() * bv) as i32;
                    let lin = ((1.0 - r) * av + r * bv) as i32;
                    let v = match self.fade {
                        Fade::EqualPower => eq,
                        Fade::Linear => lin,
                        Fade::Mix => (lin + eq) / 2,
                    };
                    out[(o + x + j) * ch + c] = v.clamp(-32768, 32767) as i16;
                }
            }
            o = next;
            if next >= out_len {
                break;
            }
        }
        out_len
    }
}

fn sad_search(
    get: &impl Fn(i64, usize) -> i32,
    ch: usize,
    refp: i64,
    cand0: i64,
    q: usize,
    range: usize,
) -> i64 {
    let step = (range / 600).max(1);
    let (mut best, mut best_sad) = (0i64, f64::INFINITY);
    let mut k = 0;
    while k < range {
        let mut sad = 0.0;
        for i in 0..q as i64 {
            for c in 0..ch {
                sad += (get(refp + i, c) - get(cand0 + k as i64 + i, c)).abs() as f64;
            }
        }
        if sad < best_sad {
            best_sad = sad;
            best = k as i64;
        }
        k += step;
    }
    best
}

/// Upward zero crossing following the deepest trough (16-bit: center 0).
fn zero_cross(get: &impl Fn(i64, usize) -> i32, ch: usize, start: i64, q: usize) -> Option<usize> {
    let val = |f: i64| (0..ch).map(|c| get(f, c)).sum::<i32>();
    let (mut run_min, mut best_depth, mut idx) = (0, 0, None);
    for i in 0..q {
        let v = val(start + i as i64);
        let m = run_min.min(v);
        if v < 0 && val(start + i as i64 + 1) >= 0 {
            run_min = 0;
            if m < best_depth {
                best_depth = m;
                idx = Some(i);
            }
        } else {
            run_min = m;
        }
    }
    idx
}

// ---------------------------------------------------------------- PitchShift

/// `PitchShift`: linear-interpolation resample of `src` (ns frames) into
/// `dst` (n frames), integer math. Combine with [`TimeStretch`] for pitch shift.
pub fn resample(src: &[i16], dst: &mut [i16], ch: usize) {
    let ns = src.len() / ch;
    let n = dst.len() / ch;
    if ns == n {
        dst.copy_from_slice(&src[..dst.len()]);
        return;
    }
    if n == 0 || ns == 0 {
        return;
    }
    let mut acc: i64 = 0;
    for i in 0..n {
        let idx = (acc / n as i64) as usize;
        let frac = acc % n as i64;
        for c in 0..ch {
            let s0 = src[idx.min(ns - 1) * ch + c] as i64;
            let s1 = src[(idx + 1).min(ns - 1) * ch + c] as i64;
            dst[i * ch + c] = ((s1 * frac + s0 * (n as i64 - frac)) / n as i64) as i16;
        }
        acc += ns as i64;
    }
}

/// Speed / pitch changer combining [`TimeStretch`] and [`resample`].
/// `speed` 0.5 = half speed; `semitones` = pitch shift.
pub struct SpeedPitch {
    ts: TimeStretch,
    buf: Vec<i16>,
    pub pos: f64,
}

impl SpeedPitch {
    pub fn new(block: usize, ch: usize, flags: i32) -> Self {
        Self {
            ts: TimeStretch::new(block, ch, flags),
            buf: Vec::new(),
            pos: 0.0,
        }
    }

    /// Produce `block/2` frames into `out`, advancing through `src`.
    pub fn process(&mut self, src: &[i16], out: &mut [i16], speed: f64, semitones: f64) {
        let ch = self.ts.ch;
        let ratio = 2f64.powf(semitones / 12.0);
        // Stretch to (n/2)*ratio frames covering (n/2)*speed*ratio input frames, then
        // resample down to n/2: time scales by speed, pitch by ratio.
        let r_out = ratio;
        let r_in = speed * ratio;
        let cap = self.ts.out_capacity(r_out);
        if self.buf.len() < cap * ch {
            self.buf.resize(cap * ch, 0);
        }
        let got = self
            .ts
            .process(src, self.pos as usize, &mut self.buf, r_in, r_out);
        resample(&self.buf[..got * ch], out, ch);
        self.pos += (self.ts.n / 2) as f64 * r_in;
    }
}

// ---------------------------------------------------------------- EQ

pub const EQ_BANDS: usize = 10;

#[derive(Clone, Copy, Debug, Default)]
struct Biquad {
    gain_db: f64,
    b: [f64; 3],
    a: [f64; 3],
    // per channel: x1, x2, y1, y2
    st: [[f64; 4]; 2],
}

/// 10-band peaking EQ (`SetEqPrm` / `Equalize`).
#[derive(Clone, Debug, Default)]
pub struct Equalizer {
    bands: [Biquad; EQ_BANDS],
    pub master: f64,
}

impl Equalizer {
    /// Common 10-band ISO centers.
    pub const DEFAULT_FREQS: [f64; EQ_BANDS] = [
        31.25, 62.5, 125.0, 250.0, 500.0, 1000.0, 2000.0, 4000.0, 8000.0, 16000.0,
    ];

    /// `SetEqPrm`: `bw` is the original's P parameter (RBJ Q = P/4).
    pub fn new(fs: f64, bw: f64, freqs: &[f64; EQ_BANDS], gains_db: &[f64; EQ_BANDS]) -> Self {
        let mut eq = Equalizer {
            master: 1.0,
            ..Default::default()
        };
        for k in 0..EQ_BANDS {
            let g = if freqs[k] < fs * 0.5 {
                gains_db[k]
            } else {
                0.0
            };
            let amp = 10f64.powf(g / 20.0);
            let w = 2.0 * freqs[k] * PI / fs;
            let al = 2.0 * w.sin() / bw;
            let c = -2.0 * w.cos();
            let (b0, b2, a0, a2) = if amp > 1.0 {
                (1.0 + al * amp, 1.0 - al * amp, 1.0 + al, 1.0 - al)
            } else {
                (1.0 + al, 1.0 - al, 1.0 + al / amp, 1.0 - al / amp)
            };
            eq.bands[k] = Biquad {
                gain_db: g,
                b: [b0, c, b2],
                a: [a0, c, a2],
                st: [[0.0; 4]; 2],
            };
        }
        eq
    }

    /// `Equalize`: filter interleaved PCM in place (streaming).
    pub fn process(&mut self, pcm: &mut [i16], ch: usize) {
        let frames = pcm.len() / ch;
        let mut work = vec![0.0f64; frames];
        for c in 0..ch.min(2) {
            for i in 0..frames {
                work[i] = pcm[i * ch + c] as f64;
            }
            for band in self.bands.iter_mut().filter(|b| b.gain_db != 0.0) {
                let [b0, b1, b2] = band.b;
                let [a0, a1, a2] = band.a;
                let inv = 1.0 / a0;
                let [mut x1, mut x2, mut y1, mut y2] = band.st[c];
                for v in work.iter_mut() {
                    let x = *v;
                    let y = (b0 * x + b1 * x1 + b2 * x2 - a1 * y1 - a2 * y2) * inv;
                    *v = y;
                    x2 = x1;
                    x1 = x;
                    y2 = y1;
                    y1 = y;
                }
                band.st[c] = [x1, x2, y1, y2];
            }
            for i in 0..frames {
                let v = if self.master != 1.0 {
                    work[i] * self.master
                } else {
                    work[i]
                };
                pcm[i * ch + c] = (v as i32).clamp(-32768, 32767) as i16;
            }
        }
    }
}

// ---------------------------------------------------------------- Matrix

/// `Matrix` modes on interleaved stereo i16.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StereoMode {
    /// L-R: removes center-panned vocals.
    CenterCancel = 1,
    Mono = 2,
    LeftOnly = 3,
    RightOnly = 4,
}

pub fn matrix(pcm: &mut [i16], mode: StereoMode) {
    for fr in pcm.as_chunks_mut::<2>().0 {
        let (l, r) = (fr[0] as i32, fr[1] as i32);
        match mode {
            StereoMode::CenterCancel => {
                let v = ((l - r) / 2) as i16;
                fr[0] = v;
                fr[1] = v;
            }
            StereoMode::Mono => {
                let v = ((l + r) / 2) as i16;
                fr[0] = v;
                fr[1] = v;
            }
            StereoMode::LeftOnly => fr[1] = fr[0],
            StereoMode::RightOnly => fr[0] = fr[1],
        }
    }
}

// ---------------------------------------------------------------- CreateSound

/// Preview voice (32-byte record in the original).
#[derive(Clone, Copy, Debug, Default)]
pub struct Voice {
    pub note: i32,
    pub velocity: i32,
    pub blocks_since_on: i32,
    pub blocks_since_off: i32,
    pub released: bool,
    pub on_ms: i32,
    pub off_ms: i32,
}

/// `CreateSound`: render one mono block of preview notes.
/// `wave`: 0 sine, 1 square, 2 saw. Envelope: 10 ms linear attack/release, onset delayed 10 ms.
pub fn create_sound(
    out: &mut [i16],
    voices: &mut [Voice],
    volume: i32,
    wave: i32,
    sr: i32,
    a4: f64,
) {
    let n = out.len() as i64;
    let sr64 = sr as i64;
    let ramp = (sr / 100).max(1) as i64;
    let mut acc = vec![0i32; out.len()];
    let mut tmp = vec![0i32; out.len()];
    for v in voices.iter_mut() {
        let f = a4 * 2f64.powf((v.note - 69) as f64 / 12.0);
        if f >= sr as f64 * 0.5 {
            continue;
        }
        let amp = v.velocity as f64 * 0.008 * v.velocity as f64 * volume as f64;
        let inc = f / sr as f64;
        let s0 = ((v.on_ms as i64 + 10) * sr64) / 1000 - v.blocks_since_on as i64 * n;
        let atk_end = s0 + ramp;
        let rel_start = if v.released {
            atk_end.max((v.off_ms as i64 * sr64) / 1000 - v.blocks_since_off as i64 * n)
        } else {
            n
        };
        let end = rel_start + ramp;
        tmp.fill(0);
        let (a, b) = (s0.max(0), end.min(n));
        for i in a..b {
            let k = (i - s0) as f64;
            let x = k * inc;
            let fr = x - x.trunc();
            tmp[i as usize] = match wave {
                1 => {
                    if fr >= 0.5 {
                        -(amp as i32)
                    } else {
                        amp as i32
                    }
                }
                2 => ((fr - 0.5) * 2.0 * amp) as i32,
                _ => ((k * (f * 6.28318530717958 / sr as f64)).sin() * amp) as i32,
            };
        }
        for i in a..atk_end.min(n) {
            tmp[i as usize] = ((i - s0) as f64 * tmp[i as usize] as f64 / ramp as f64) as i32;
        }
        for i in rel_start.max(0)..b {
            tmp[i as usize] = ((end - i) as f64 * tmp[i as usize] as f64 / ramp as f64) as i32;
        }
        for (a, t) in acc.iter_mut().zip(&tmp) {
            *a = a.wrapping_add(*t);
        }
        v.blocks_since_on += 1;
        if v.released {
            v.blocks_since_off += 1;
        }
    }
    for (o, a) in out.iter_mut().zip(&acc) {
        *o = (*a).clamp(-32768, 32767) as i16;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sine(freq: f64, sr: f64, frames: usize) -> Vec<i16> {
        (0..frames)
            .map(|i| (8000.0 * (2.0 * PI * freq * i as f64 / sr).sin()) as i16)
            .collect()
    }

    fn zero_crossings(x: &[i16]) -> usize {
        x.windows(2).filter(|w| w[0] < 0 && w[1] >= 0).count()
    }

    #[test]
    fn half_speed_keeps_pitch() {
        let sr = 44100.0;
        let src = sine(440.0, sr, 44100 * 2);
        let mut sp = SpeedPitch::new(4096, 1, 2);
        let mut out = Vec::new();
        let mut blk = vec![0i16; 2048];
        while (sp.pos as usize) + 8192 < src.len() {
            sp.process(&src, &mut blk, 0.5, 0.0);
            out.extend_from_slice(&blk);
        }
        // Twice as long, same pitch.
        assert!(out.len() > 44100 * 3);
        let secs = out.len() as f64 / sr;
        let hz = zero_crossings(&out) as f64 / secs;
        assert!((hz - 440.0).abs() < 15.0, "{hz}");
    }

    #[test]
    fn octave_up_same_length() {
        let sr = 44100.0;
        let src = sine(220.0, sr, 44100 * 2);
        let mut sp = SpeedPitch::new(4096, 1, 2);
        let mut out = Vec::new();
        let mut blk = vec![0i16; 2048];
        while (sp.pos as usize) + 16384 < src.len() {
            sp.process(&src, &mut blk, 1.0, 12.0);
            out.extend_from_slice(&blk);
        }
        let hz = zero_crossings(&out) as f64 / (out.len() as f64 / sr);
        assert!((hz - 440.0).abs() < 20.0, "{hz}");
    }

    #[test]
    fn eq_boost_peak() {
        let mut freqs = Equalizer::DEFAULT_FREQS;
        freqs[5] = 1000.0;
        let mut gains = [0.0; EQ_BANDS];
        gains[5] = 6.0;
        let mut eq = Equalizer::new(44100.0, 4.0, &freqs, &gains);
        let mut x = sine(1000.0, 44100.0, 44100);
        eq.process(&mut x, 1);
        let peak = x[22050..].iter().map(|v| v.unsigned_abs()).max().unwrap() as f64;
        assert!((peak / 8000.0 - 2.0).abs() < 0.1, "{peak}");
    }

    #[test]
    fn center_cancel() {
        let mut x = vec![1000i16, 1000, 500, -500];
        matrix(&mut x, StereoMode::CenterCancel);
        assert_eq!(x, vec![0, 0, 500, 500]);
    }
}
