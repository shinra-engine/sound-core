//! Pitch-track filtering and automatic transcription:
//! `PitchFilter1`, `DelDrum`, `VdToNote`, `CreateNoteTable`, `LimitNote`,
//! `CreateNoteData`, `SortNote`, `CheckUseTrack`.

/// Transcription parameters (the shared int struct `P`).
#[derive(Clone, Debug)]
pub struct NoteParams {
    /// Number of frames in the spectrum / semitone matrix.
    pub n_frames: usize,
    /// Number of semitone columns.
    pub n_cols: usize,
    /// Spectrum row stride in u16 values.
    pub spec_stride: usize,
    /// Spectrum start offset in u16 values.
    pub spec_offset: usize,
    /// Sub-bins per semitone in the spectrum.
    pub div: usize,
    /// Analysis frames per second.
    pub fps: i32,
    /// MIDI note number of column 0.
    pub note0: i32,
    /// Quantize division per whole note (16 = sixteenth notes).
    pub quantize: i32,
    /// Sensitivity; level threshold is `100000 / sensitivity`.
    pub sensitivity: i32,
    /// Lowest MIDI note to extract and number of notes to extract.
    pub low_note: i32,
    pub note_count: i32,
    /// `Some(v)` = fixed velocity, `None` = from level.
    pub fixed_velocity: Option<i32>,
    pub max_poly: usize,
    pub mono: bool,
}

impl NoteParams {
    #[inline]
    pub fn threshold(&self) -> i32 {
        100000 / self.sensitivity.max(1)
    }
    /// Ticks per grid row (960 ticks per quarter note).
    #[inline]
    pub fn ticks_per_row(&self) -> i32 {
        3840 / self.quantize.max(1)
    }
}

/// Raw note from [`vd_to_note`], in frames.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RawNote {
    pub start: i32,
    pub end: i32,
    pub col: i32,
    pub level: i32,
}

/// MIDI note in ticks (960 per quarter).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MidiNote {
    pub start_tick: i32,
    pub end_tick: i32,
    pub note: i32,
    pub velocity: i32,
    pub channel: i32,
}

impl MidiNote {
    /// `(velocity << 16) | (note << 8) | channel`, the original packed form.
    pub fn packed(&self) -> i32 {
        (self.velocity << 16) | (self.note << 8) | (self.channel & 0xFF)
    }
}

// ---------------------------------------------------------------- PitchFilter1

fn weighted_median(vals: &[i32], weights: &[i32]) -> i32 {
    let mut idx: Vec<usize> = (0..vals.len()).collect();
    idx.sort_by_key(|&i| vals[i]); // stable
    let total: f64 = weights.iter().map(|&w| w as f64).sum();
    if total <= 0.0 {
        return vals[idx[vals.len() / 2]];
    }
    let mut cum = 0.0;
    for &i in &idx {
        cum += weights[i] as f64;
        if cum >= total * 0.5 {
            return vals[i];
        }
    }
    vals[idx[idx.len() - 1]]
}

/// `PitchFilter1`: clean a per-frame pitch track (cents) in place.
/// `weight` is per-frame confidence; half window is `win / 20` frames.
pub fn pitch_filter1(pitch: &mut [i32], weight: &[i32], win: i32) {
    let n = pitch.len();
    if n == 0 {
        return;
    }
    let h = (win / 20).max(0) as usize;
    let mut a = pitch.to_vec();

    // A: octave / harmonic jump correction against a weighted median.
    for _ in 0..3 {
        let med: Vec<i32> = (0..n)
            .map(|i| {
                let lo = i.saturating_sub(h);
                let hi = (i + h).min(n - 1);
                weighted_median(&a[lo..=hi], &weight[lo..=hi])
            })
            .collect();
        for i in 0..n {
            let d = a[i] - med[i];
            if d.abs() > 899 {
                let harm = (2f64.powf(d.abs() as f64 / 1200.0) + 0.5) as i32;
                let c = ((harm as f64).ln() / 2f64.ln() * 1200.0 + 0.5) as i32;
                if med[i] < a[i] {
                    a[i] -= c;
                } else {
                    a[i] += c;
                }
            }
        }
    }

    // B: spike removal + 3-point median.
    for _ in 0..3 {
        if n >= 4 {
            for i in 1..n - 2 {
                let (p, x, y, q) = (a[i - 1], a[i], a[i + 1], a[i + 2]);
                if (x - y).abs() < 26 {
                    if x - p >= 100 && y - q >= 100 {
                        let v = p.max(q);
                        a[i] = v;
                        a[i + 1] = v;
                    } else if x - p <= -100 && y - q <= -100 {
                        let v = p.min(q);
                        a[i] = v;
                        a[i + 1] = v;
                    }
                }
            }
        }
        if n >= 5 {
            for i in 1..n - 3 {
                let (p, x, y, z, q) = (a[i - 1], a[i], a[i + 1], a[i + 2], a[i + 3]);
                if (x - y).abs() < 26 && (y - z).abs() < 26 {
                    if x - p >= 100 && z - q >= 100 {
                        a[i..=i + 2].fill(p.max(q));
                    } else if x - p <= -100 && z - q <= -100 {
                        a[i..=i + 2].fill(p.min(q));
                    }
                }
            }
        }
        if n >= 3 {
            let old = a.clone();
            for i in 1..n - 1 {
                let mut t = [old[i - 1], old[i], old[i + 1]];
                t.sort_unstable();
                a[i] = t[1];
            }
        }
    }

    // C: neighbour-gated smoothing.
    for _ in 0..2 {
        if n < 3 {
            break;
        }
        let old = a.clone();
        for i in 1..n - 1 {
            let c = old[i];
            let (mut sum, mut cnt) = (2 * c, 2);
            if (old[i - 1] - c).abs() < 50 {
                sum += old[i - 1];
                cnt += 1;
            }
            if (old[i + 1] - c).abs() < 50 {
                sum += old[i + 1];
                cnt += 1;
            }
            a[i] = (sum + cnt / 2) / cnt;
        }
    }
    pitch.copy_from_slice(&a);
}

// ---------------------------------------------------------------- DelDrum

/// `DelDrum`: sub-semitone spectrum → one value per semitone, keeping only
/// peaks along pitch (removes flat drum energy), then harmonic suppression
/// (poly) or a harmonic-sum single-note pick (mono). Output `[n_frames][n_cols]`.
pub fn del_drum(spec: &[u16], p: &NoteParams) -> Vec<u16> {
    let (nf, nb) = (p.n_frames, p.n_cols);
    let mut dst = vec![0u16; nf * nb];
    let s =
        |f: usize, k: usize| spec[p.spec_offset + p.div / 2 + f * p.spec_stride + k * p.div] as i32;
    for f in 0..nf {
        let row = &mut dst[f * nb..(f + 1) * nb];
        for k in 0..nb {
            let mut m = 0;
            if k >= 2 {
                m = s(f, k - 2);
            }
            if k >= 1 {
                m = m.max(s(f, k - 1));
            }
            if k + 1 < nb {
                m = m.max(s(f, k + 1));
            }
            if k + 2 < nb {
                m = m.max(s(f, k + 2));
            }
            let c = s(f, k);
            row[k] = if c < m {
                0
            } else if 2 * c < 3 * m {
                ((c - m) * 3) as u16
            } else {
                c as u16
            };
        }
        let t: Vec<i32> = row.iter().map(|&v| v as i32).collect();
        let g = |k: usize| t.get(k).copied().unwrap_or(0);
        if p.mono {
            let (mut best, mut arg) = (0, 0);
            for k in 0..nb {
                let v = (((g(k + 12) + g(k + 19) + g(k + 24)) * 3 + t[k] * 4) / 6).min(0xFFFF);
                if v > best {
                    best = v;
                    arg = k;
                }
            }
            row.fill(0);
            if nb > 0 {
                row[arg] = best as u16;
            }
        } else {
            for k in 0..nb {
                let a = if k >= 12 { t[k - 12] } else { 0 };
                let b = if k >= 19 { t[k - 19] } else { 0 };
                row[k] = (t[k] - a / 6 - b / 12).max(0) as u16;
            }
        }
    }
    dst
}

// ---------------------------------------------------------------- VdToNote

/// `VdToNote`: segment notes per semitone column with hysteresis
/// (start at avg >= Th, sustain while avg >= Th/2) over a ~1/4 s moving average.
pub fn vd_to_note(m: &[u16], p: &NoteParams) -> Vec<RawNote> {
    let (nf, nc) = (p.n_frames as i32, p.n_cols as i32);
    let mut notes = Vec::new();
    let c0 = p.low_note - p.note0;
    if c0 >= nc {
        return notes;
    }
    let (cstart, mut cnt) = if c0 < 0 {
        (0, p.note_count + c0)
    } else {
        (c0, p.note_count)
    };
    if cstart + cnt > nc {
        cnt = nc - cstart;
    }
    if cnt <= 0 {
        return notes;
    }
    let th = p.threshold();
    let w = ((p.fps + 2) / 4).max(1);
    let tmax = nf - w;
    let at = |f: i32, c: i32| m[(f * nc + c) as usize] as i32;

    for col in cstart..cstart + cnt {
        // Prefix sums for O(1) moving average.
        let mut pre = vec![0i64; nf as usize + 1];
        for f in 0..nf {
            pre[f as usize + 1] = pre[f as usize] + at(f, col) as i64;
        }
        let avg = |t: i32| ((pre[(t + w) as usize] - pre[t as usize]) / w as i64) as i32;

        let mut t = 0;
        while t < tmax {
            if avg(t) < th {
                t += 1;
                continue;
            }
            let mut s = t;
            while s > 0 && avg(s) >= th / 2 {
                s -= 1;
            }
            let (mut onset, mut best) = (s + w / 2, 0);
            for i in s..s + w - 1 {
                let d = at(i + 1, col) - at(i, col);
                if d > best {
                    best = d;
                    onset = i;
                }
            }
            let mut e = t;
            while e < tmax && avg(e) >= th / 2 {
                e += 1;
            }
            let (mut off, mut best) = (e + w / 2, 0);
            for i in e..(e + w - 1).min(nf - 1) {
                let d = at(i + 1, col) - at(i, col);
                if d < best {
                    best = d;
                    off = i;
                }
            }
            let off = off.min(nf);
            if onset < off {
                let (mut sum, mut mx) = (0i64, 0);
                for f in onset..off {
                    let v = at(f, col);
                    sum += v as i64;
                    mx = mx.max(v);
                }
                let level = ((sum / (off - onset) as i64) as i32 + mx) / 2;
                notes.push(RawNote {
                    start: onset,
                    end: off,
                    col,
                    level,
                });
                if notes.len() == 0x10000 {
                    return notes;
                }
            }
            t = off + 2;
        }
    }
    notes
}

// ---------------------------------------------------------------- tempo map / grid

/// One tempo-map segment (40-byte record in the original).
#[derive(Clone, Copy, Debug)]
pub struct TempoSeg {
    pub tick: f64,
    pub ms: f64,
    pub ticks_per_ms: f64,
}

impl TempoSeg {
    /// Constant tempo starting at 0.
    pub fn constant(bpm: f64, offset_ms: f64) -> Vec<TempoSeg> {
        vec![TempoSeg {
            tick: 0.0,
            ms: offset_ms,
            ticks_per_ms: 960.0 * bpm / 60000.0,
        }]
    }
}

/// `CreateNoteTable`: quantize raw notes onto a grid `[rows][n_cols]`.
/// Cells: >0 note-on (level), -1 sustain, 0 empty.
pub fn create_note_table(
    notes: &[RawNote],
    p: &NoteParams,
    tempo: &[TempoSeg],
) -> (Vec<i32>, usize) {
    let q = p.ticks_per_row();
    let fps = p.fps.max(1);
    let to_row = |frame: i32| -> i32 {
        let ms = ((frame as i64 * 1000) / fps as i64) as f64;
        let mut k = 0;
        while k + 1 < tempo.len() && ms >= tempo[k + 1].ms {
            k += 1;
        }
        let seg = tempo[k];
        let mut x = (ms - seg.ms) * seg.ticks_per_ms + seg.tick;
        x = if x <= 0.0 { x - 0.5 } else { x + 0.5 };
        ((x as i32 + q / 2) / q).max(0)
    };
    let rows: Vec<(i32, i32)> = notes
        .iter()
        .map(|n| (to_row(n.start), to_row(n.end)))
        .collect();
    let n_rows = rows.iter().map(|r| r.1).max().unwrap_or(0) as usize + 1;
    let nc = p.n_cols;
    let mut t = vec![0i32; n_rows * nc];
    for (n, &(r0, r1)) in notes.iter().zip(&rows) {
        if r0 < r1 {
            let c = n.col as usize;
            t[r0 as usize * nc + c] = n.level;
            for r in r0 + 1..r1 {
                t[r as usize * nc + c] = -1;
            }
        }
    }
    (t, n_rows)
}

/// `LimitNote`: limit polyphony per row, dropping the lowest-scoring notes.
pub fn limit_note(t: &mut [i32], p: &NoteParams, n_rows: usize) {
    let nc = p.n_cols;
    let maxp = if p.mono { 1 } else { p.max_poly };
    let cell = |t: &[i32], r: usize, c: usize| if r < n_rows { t[r * nc + c] } else { 0 };
    for r in 0..n_rows {
        let act: Vec<usize> = (0..nc).filter(|&c| t[r * nc + c] != 0).collect();
        if act.len() <= maxp {
            continue;
        }
        let mut items: Vec<(usize, i64, usize)> = act
            .iter()
            .map(|&c| {
                let mut o = r;
                while o > 0 && cell(t, o, c) < 0 {
                    o -= 1;
                }
                let vel = cell(t, o, c) as i64;
                let mut e = r + 1;
                while cell(t, e, c) < 0 {
                    e += 1;
                }
                let mut score = (e - r) as i64 * vel;
                if o == r {
                    score *= 3;
                }
                (c, score, e)
            })
            .collect();
        items.sort_by_key(|it| it.1); // stable, like the bubble sort
        for &(c, _, e) in items.iter().take(act.len() - maxp) {
            for rr in r..e.min(n_rows) {
                t[rr * nc + c] = 0;
            }
        }
    }
}

/// `CreateNoteData`: grid → MIDI notes (column-major order, faithful quirks kept).
pub fn create_note_data(t: &[i32], p: &NoteParams, n_rows: usize) -> Vec<MidiNote> {
    let q = p.ticks_per_row();
    let nc = p.n_cols;
    let th = p.threshold().max(1) as f64;
    let mut out = Vec::new();
    for c in 0..nc {
        let mut r = 0;
        while r < n_rows {
            let v = t[r * nc + c];
            if v == 0 {
                r += 1;
                continue;
            }
            let mut end = r;
            let mut e = r + 1;
            while e < n_rows {
                if t[e * nc + c] >= 0 {
                    end = e;
                    break;
                }
                e += 1;
            }
            let velocity = match p.fixed_velocity {
                Some(v) => v,
                None => (((v.max(0) as f64 / th).sqrt() * 64.0) as i32).min(127),
            };
            out.push(MidiNote {
                start_tick: r as i32 * q,
                end_tick: end as i32 * q,
                note: p.note0 + c as i32,
                velocity,
                channel: 0,
            });
            r = e + 1;
        }
    }
    out
}

/// `SortNote`: by start tick, then channel.
pub fn sort_note(notes: &mut [MidiNote]) {
    notes.sort_by_key(|n| (n.start_tick, n.channel & 0xF));
}

/// `CheckUseTrack`: which of 16 channel bits appear in a `[rows][128]` grid.
pub fn check_use_track(grid: &[u16]) -> [bool; 16] {
    let mut used = [false; 16];
    let all = grid.iter().fold(0u16, |a, &b| a | b);
    for (ch, u) in used.iter_mut().enumerate() {
        *u = all & (1 << ch) != 0;
    }
    used
}

/// Full transcription pipeline: DelDrum → VdToNote → CreateNoteTable → LimitNote
/// → CreateNoteData → SortNote.
pub fn transcribe(spec: &[u16], p: &NoteParams, tempo: &[TempoSeg]) -> Vec<MidiNote> {
    let m = del_drum(spec, p);
    let raw = vd_to_note(&m, p);
    let (mut t, rows) = create_note_table(&raw, p, tempo);
    limit_note(&mut t, p, rows);
    let mut out = create_note_data(&t, p, rows);
    sort_note(&mut out);
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn params(nf: usize, nc: usize) -> NoteParams {
        NoteParams {
            n_frames: nf,
            n_cols: nc,
            spec_stride: nc,
            spec_offset: 0,
            div: 1,
            fps: 100,
            note0: 36,
            quantize: 16,
            sensitivity: 100,
            low_note: 36,
            note_count: nc as i32,
            fixed_velocity: None,
            max_poly: 8,
            mono: false,
        }
    }

    #[test]
    fn single_note_transcribed() {
        let (nf, nc) = (400, 48);
        let p = params(nf, nc);
        let mut spec = vec![0u16; nf * nc];
        // note at column 24 (MIDI 60) from frame 100 to 300.
        for f in 100..300 {
            spec[f * nc + 24] = 5000;
        }
        let notes = transcribe(&spec, &p, &TempoSeg::constant(120.0, 0.0));
        assert_eq!(notes.len(), 1, "{notes:?}");
        assert_eq!(notes[0].note, 60);
        // 1 s at 120 BPM = 1920 ticks.
        assert!((notes[0].start_tick - 1920).abs() <= 240, "{:?}", notes[0]);
    }

    #[test]
    fn pitch_filter_fixes_octave_jump() {
        let mut p: Vec<i32> = vec![6000; 50];
        p[25] = 7200; // octave error
        let w = vec![1; 50];
        pitch_filter1(&mut p, &w, 100);
        assert_eq!(p[25], 6000);
    }
}
