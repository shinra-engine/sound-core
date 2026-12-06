//! Chord / tempo analysis: `AnlChord1`, `AnlChord2`, `wfd2dvol_awd`,
//! `dfttempo_awd`, `MeasKeyTempo`, `MeasKeyTime`.

use std::f64::consts::TAU;
use std::sync::OnceLock;

/// Piano-roll view used by the chroma extraction: `u16` magnitudes,
/// `frame_stride` values per frame, `div` sub-bins per semitone.
pub struct Roll<'a> {
    pub data: &'a [u16],
    pub n_notes: usize,
    pub frame_stride: usize,
    /// Note index of note 0 (only used for the octave-weight lookup).
    pub note_base: i32,
    pub div: usize,
}

impl Roll<'_> {
    #[inline]
    fn at(&self, f: usize, n: usize) -> u32 {
        self.data[f * self.frame_stride + self.div / 2 + n * self.div] as u32
    }
}

/// `AnlChord1`: chroma of frames `[f0, f1)`. Bin 0 is the pitch class of note 0.
pub fn anl_chord1(
    roll: &Roll,
    oct_weight: &[f64],
    f0: usize,
    f1: usize,
    time_weight: bool,
) -> [i32; 12] {
    let n_notes = roll.n_notes;
    let mut chroma = [0i32; 12];
    if f1 <= f0 {
        return chroma;
    }
    let frames = f1 - f0;
    let mut peak = vec![0.0f64; n_notes];
    let mut acc = vec![0.0f64; n_notes];

    for i in 0..frames {
        let f = f0 + i;
        for n in 0..n_notes {
            let v = roll.at(f, n) as f64;
            let mut m = 0u32;
            if n >= 2 {
                m = roll.at(f, n - 2);
            }
            if n >= 1 {
                m = m.max(roll.at(f, n - 1));
            }
            if n + 1 < n_notes {
                m = m.max(roll.at(f, n + 1));
            }
            if n + 2 < n_notes {
                m = m.max(roll.at(f, n + 2));
            }
            let m = m as f64;
            peak[n] = if m > v {
                0.0
            } else if 2.0 * v < 3.0 * m {
                (v - m) * 3.0
            } else {
                v
            };
        }
        for n in 0..n_notes {
            let a = if n > 11 { peak[n - 12] } else { 0.0 };
            let b = if n > 18 { peak[n - 19] } else { 0.0 };
            let mut d = peak[n] - (b + a) / 6.0;
            // Also maps NaN to 0, like the original.
            if d.is_nan() || d < 0.0 {
                d = 0.0;
            }
            acc[n] += if time_weight {
                d * (frames - i / 2) as f64 / frames as f64
            } else {
                d
            };
        }
    }

    for n in 0..n_notes {
        let oct = ((n as i32 + roll.note_base) / 12).max(0) as usize;
        let w = oct_weight.get(oct).copied().unwrap_or(1.0);
        chroma[n % 12] += (w * acc[n] / frames as f64) as i32;
    }
    chroma
}

/// `AnlChord2`: score `templates` (rows of 12) against `chroma`. Templates using
/// only notes of the major scale on `key_root` get `bonus_pct`% of the max bin.
pub fn anl_chord2(
    chroma: &[i32; 12],
    templates: &[[f64; 12]],
    key_root: i32,
    bonus_pct: i32,
) -> Vec<i32> {
    let mx = chroma.iter().copied().fold(0, i32::max);
    let key = key_root.rem_euclid(12) as usize;
    templates
        .iter()
        .map(|t| {
            let off_scale = [1, 3, 6, 8, 10].iter().any(|&o| t[(key + o) % 12] > 0.0);
            let bonus = if off_scale { 0 } else { mx * bonus_pct / 100 };
            let s: i32 = (0..12).map(|k| (chroma[k] as f64 * t[k]) as i32).sum();
            s + bonus
        })
        .collect()
}

/// Chord qualities; intervals in semitones from the root.
pub const CHORD_TYPES: &[(&str, &[usize])] = &[
    ("", &[0, 4, 7]),
    ("m", &[0, 3, 7]),
    ("7", &[0, 4, 7, 10]),
    ("m7", &[0, 3, 7, 10]),
    ("M7", &[0, 4, 7, 11]),
    ("6", &[0, 4, 7, 9]),
    ("m6", &[0, 3, 7, 9]),
    ("sus4", &[0, 5, 7]),
    ("aug", &[0, 4, 8]),
    ("dim", &[0, 3, 6]),
    ("dim7", &[0, 3, 6, 9]),
];

pub const NOTE_NAMES: [&str; 12] = [
    "C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B",
];

/// Default templates for every root × chord type (row = `type_index * 12 + root`).
///
/// These weight each chord tone by `1/sqrt(k)` (k = tone count) so a 4-note
/// chord doesn't automatically beat the triad inside it, and give non-chord
/// tones a small penalty.
pub fn default_templates() -> Vec<[f64; 12]> {
    let mut out = Vec::with_capacity(CHORD_TYPES.len() * 12);
    for (_, iv) in CHORD_TYPES {
        let w = 1.0 / (iv.len() as f64).sqrt();
        for root in 0..12 {
            let mut t = [-0.2 * w; 12];
            for &i in *iv {
                t[(root + i) % 12] = w;
            }
            out.push(t);
        }
    }
    out
}

pub fn chord_name(row: usize) -> String {
    let (suffix, _) = CHORD_TYPES[row / 12];
    format!("{}{}", NOTE_NAMES[row % 12], suffix)
}

/// `wfd2dvol_awd`: positive spectral flux, with local maxima (window `win/4`)
/// boosted by 1.5. Returns `(diff, out)`; `out` feeds [`dft_tempo`].
pub fn wfd2dvol(spec: &[u16], n_frames: usize, n_bins: usize, win: i32) -> (Vec<i32>, Vec<i32>) {
    let mut diff = vec![0i32; n_frames];
    for i in 0..n_frames.saturating_sub(1) {
        let (a, b) = (
            &spec[i * n_bins..(i + 1) * n_bins],
            &spec[(i + 1) * n_bins..(i + 2) * n_bins],
        );
        diff[i] = a
            .iter()
            .zip(b)
            .map(|(&x, &y)| (y as i32 - x as i32).max(0))
            .sum();
    }
    let w = (win / 4).max(1) as usize;
    let h = w / 2;
    let mut out = vec![0i32; n_frames];
    let mut argmax = 0usize;
    for j in 0..n_frames {
        let lo = j.saturating_sub(h);
        let hi = n_frames.min(lo + w);
        let mut best = 0;
        for k in lo..hi {
            if diff[k] > best {
                best = diff[k];
                argmax = k;
            }
        }
        out[j] = if argmax == j {
            diff[j] + diff[j] / 2
        } else {
            diff[j]
        };
    }
    (diff, out)
}

fn sincos_table() -> &'static (Vec<f64>, Vec<f64>) {
    static T: OnceLock<(Vec<f64>, Vec<f64>)> = OnceLock::new();
    T.get_or_init(|| {
        let a = |i: usize| i as f64 * 6.28318530717958 * 0.000244140625;
        (
            (0..4096).map(|i| a(i).sin()).collect(),
            (0..4096).map(|i| a(i).cos()).collect(),
        )
    })
}

pub struct TempoResult {
    /// Normalized tempo spectrum (180 values for 60..239 BPM, or 101 in refine mode).
    pub spectrum: Vec<f64>,
    pub bpm: f64,
    /// Time of the first downbeat in ms.
    pub offset_ms: i32,
}

/// `dfttempo_awd`: comb DFT of the onset curve. `fixed_bpm == 0` scans
/// 60..239 BPM; otherwise refines ±0.5 BPM around it in 0.01 steps.
pub fn dft_tempo(env: &[i32], fps: i32, fixed_bpm: i32) -> TempoResult {
    let (sin_t, cos_t) = sincos_table();
    let fps_f = fps as f64;
    let (count, mut best_bpm) = if fixed_bpm == 0 {
        (180, 120.0)
    } else {
        (101, fixed_bpm as f64)
    };
    let mut spectrum = vec![0.0; count];
    let mut best = 0.0;
    let mut phase = 0.0f64;

    for ci in 0..count {
        let bpm = if fixed_bpm == 0 {
            60.0 + ci as f64
        } else {
            (ci as f64 - 50.0) * 0.01 + fixed_bpm as f64
        };
        let step = 4096.0 / ((60.0 / (bpm + bpm)) * fps_f);
        let mut ph = 0.0f64;
        let (mut c1, mut s1, mut c2, mut s2) = (0.0, 0.0, 0.0, 0.0);
        for &e in env {
            let x = e as f64;
            let p = ph as i32;
            let i8 = (p & 0xFFF) as usize;
            let i4 = ((p >> 1) & 0xFFF) as usize;
            ph += step;
            c1 += x * cos_t[i4];
            s1 += x * sin_t[i4];
            c2 += x * cos_t[i8];
            s2 += x * sin_t[i8];
        }
        let mag = 0.5 * (s2 * s2 + c2 * c2).sqrt() + (s1 * s1 + c1 * c1).sqrt();
        spectrum[ci] = mag;
        if mag > best {
            best = mag;
            best_bpm = bpm;
            phase = (-s1).atan2(c1);
        }
    }
    if best == 0.0 {
        best = 1.0;
    }
    for v in &mut spectrum {
        *v /= best;
    }

    if phase < 0.0 {
        phase += TAU;
    }
    let period = 60.0 / best_bpm;
    let t0 = (-60.0 / best_bpm) * phase / TAU + 1.0 / fps_f + 0.03;
    let mut sum = [0.0f64; 4];
    let mut cnt = [0i32; 4];
    for (i, &e) in env.iter().enumerate() {
        let k = (((i as f64 / fps_f - t0) / period + 0.5) as i32).rem_euclid(4) as usize;
        sum[k] += e as f64;
        cnt[k] += 1;
    }
    let m: Vec<f64> = (0..4)
        .map(|k| {
            if cnt[k] > 0 {
                sum[k] / cnt[k] as f64
            } else {
                0.0
            }
        })
        .collect();
    let score =
        |k: usize| m[k] - 0.75 * m[(k + 1) % 4] + 0.5 * m[(k + 2) % 4] - 0.75 * m[(k + 3) % 4];
    let (mut best_k, mut bs) = (0usize, score(0).max(0.0));
    for k in 1..4 {
        if score(k) > bs {
            best_k = k;
            bs = score(k);
        }
    }
    let mut t = best_k as f64 * period + t0;
    if t < 0.0 {
        t += 4.0 * period;
    }
    TempoResult {
        spectrum,
        bpm: best_bpm,
        offset_ms: (t * 1000.0) as i32,
    }
}

fn measure_offset(tap_ms: &[i32], beats_per_measure: i32, bpm: f64) -> i32 {
    if tap_ms.is_empty() {
        return 0;
    }
    let per = 60000.0 / bpm;
    let n = tap_ms.len() as f64;
    let mean: f64 = tap_ms
        .iter()
        .enumerate()
        .map(|(i, &t)| (t as f64 - i as f64 * per) / n)
        .sum();
    let l = beats_per_measure as f64 * per;
    (mean - ((mean / l) as i32) as f64 * l) as i32
}

/// `MeasKeyTime`: measure offset (ms) of tapped beats at a given tempo.
pub fn meas_key_time(tap_ms: &[i32], beats_per_measure: i32, bpm: f64) -> i32 {
    measure_offset(tap_ms, beats_per_measure, bpm)
}

pub struct TapTempo {
    pub tap_spectrum: Vec<f64>,
    /// Tempo from taps fused 2:1 with the audio tempo spectrum.
    pub bpm: i32,
    pub offset_ms: i32,
    /// Tempo from taps only.
    pub tap_bpm: i32,
}

/// `MeasKeyTempo`: tempo from tap times (ms), fused with an optional
/// 180-value audio tempo spectrum from [`dft_tempo`].
pub fn meas_key_tempo(
    tap_ms: &[i32],
    audio_spec: Option<&[f64]>,
    beats_per_measure: i32,
) -> Option<TapTempo> {
    let n = tap_ms.len();
    if n < 2 {
        return None;
    }
    let avg = (tap_ms[n - 1] - tap_ms[0]) / (n as i32 - 1);
    if avg < 1 {
        return None;
    }
    let b0 = (avg / 2 + 60000) / avg;
    let span = b0 / 8;
    let lo = (b0 - b0 / 16).max(60);
    let rng = if lo + span < 240 { span } else { 240 - lo };
    if rng < 0 {
        return None;
    }
    let mut tap_spectrum = vec![0.0f64; 180];
    for b in lo..lo + rng {
        let per = 60000.0 / b as f64;
        let (mut c, mut s) = (0.0, 0.0);
        for &t in tap_ms {
            let a = t as f64 * 6.28318530717958 / per;
            c += a.cos();
            s += a.sin();
        }
        if let Some(slot) = tap_spectrum.get_mut((b - 60) as usize) {
            *slot = s * s + c * c;
        }
    }
    let mut mx = tap_spectrum.iter().copied().fold(0.0, f64::max);
    if mx == 0.0 {
        mx = 1.0;
    }
    for v in &mut tap_spectrum {
        *v /= mx;
    }
    let (mut best_f, mut bpm_f, mut best_t, mut bpm_t) = (0.0, 60, 0.0, 60);
    for k in 0..180 {
        let a = audio_spec.and_then(|s| s.get(k)).copied().unwrap_or(0.0);
        let f = 2.0 * tap_spectrum[k] + a;
        if f > best_f {
            best_f = f;
            bpm_f = 60 + k as i32;
        }
        if tap_spectrum[k] > best_t {
            best_t = tap_spectrum[k];
            bpm_t = 60 + k as i32;
        }
    }
    Some(TapTempo {
        offset_ms: measure_offset(tap_ms, beats_per_measure, bpm_f as f64),
        tap_spectrum,
        bpm: bpm_f,
        tap_bpm: bpm_t,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tempo_of_click_track() {
        // 100 fps onset curve with a click every 0.5 s = 120 BPM.
        let fps = 100;
        let env: Vec<i32> = (0..3000)
            .map(|i| if i % 50 == 0 { 1000 } else { 0 })
            .collect();
        let r = dft_tempo(&env, fps, 0);
        assert_eq!(r.bpm, 120.0);
        let r2 = dft_tempo(&env, fps, 120);
        assert!((r2.bpm - 120.0).abs() < 0.02);
    }

    #[test]
    fn tap_tempo() {
        let taps: Vec<i32> = (0..8).map(|i| 1000 + i * 500).collect();
        let r = meas_key_tempo(&taps, None, 4).unwrap();
        assert_eq!(r.tap_bpm, 120);
    }

    #[test]
    fn triad_beats_seventh_with_stray_bin() {
        let chroma = [1368, 0, 0, 2, 1353, 8, 3, 1424, 0, 0, 1, 1];
        let t = default_templates();
        let s = anl_chord2(&chroma, &t, 0, 0);
        let best = (0..s.len())
            .max_by_key(|&i| (s[i], usize::MAX - i))
            .unwrap();
        assert_eq!(chord_name(best), "C");
        // A-C-E-G with all four strong is Am7.
        let am7 = [950, 0, 0, 0, 900, 0, 0, 950, 0, 1000, 0, 0];
        let s = anl_chord2(&am7, &t, 0, 0);
        let best = (0..s.len())
            .max_by_key(|&i| (s[i], usize::MAX - i))
            .unwrap();
        assert_eq!(chord_name(best), "Am7");
    }

    #[test]
    fn c_major_chord() {
        let chroma = [100, 0, 0, 0, 90, 0, 0, 95, 0, 0, 0, 0];
        let t = default_templates();
        let s = anl_chord2(&chroma, &t, 0, 10);
        let best = (0..s.len())
            .max_by_key(|&i| (s[i], usize::MAX - i))
            .unwrap();
        assert_eq!(chord_name(best), "C");
    }
}
