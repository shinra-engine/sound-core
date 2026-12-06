//! C ABI exports for wasm. JS allocates buffers with `sc_alloc`, writes
//! into `memory.buffer`, calls a function, reads the result, then `sc_free`s.
//!
//! All pointers are byte offsets into wasm linear memory. Sizes are in bytes
//! for alloc/free and in elements elsewhere.

#![allow(clippy::missing_safety_doc)]

use std::alloc::{Layout, alloc_zeroed, dealloc};
use std::slice;

use crate::{fft, window};

const ALIGN: usize = 8;

#[unsafe(no_mangle)]
pub extern "C" fn sc_alloc(bytes: usize) -> *mut u8 {
    if bytes == 0 {
        return std::ptr::null_mut();
    }
    unsafe { alloc_zeroed(Layout::from_size_align_unchecked(bytes, ALIGN)) }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn sc_free(ptr: *mut u8, bytes: usize) {
    if !ptr.is_null() && bytes != 0 {
        unsafe { dealloc(ptr, Layout::from_size_align_unchecked(bytes, ALIGN)) }
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn sc_version() -> u32 {
    crate::VERSION
}

#[unsafe(no_mangle)]
pub extern "C" fn sc_note_freq(note: f64, a4: f64) -> f64 {
    crate::note_freq(note, a4)
}

/// `WndFunc(buf, frames, bits, channels, type)`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sc_wnd_func(
    buf: *mut u8,
    frames: i32,
    bits: i32,
    channels: i32,
    kind: i32,
) -> i32 {
    let Some(w) = window::Window::from_i32(kind) else {
        return -1;
    };
    let (frames, ch) = (frames as usize, channels as usize);
    unsafe {
        if bits == 8 {
            window::apply_u8(slice::from_raw_parts_mut(buf, frames * ch), frames, ch, w);
        } else {
            window::apply_i16(
                slice::from_raw_parts_mut(buf as *mut i16, frames * ch),
                frames,
                ch,
                w,
            );
        }
    }
    0
}

/// `FFTWave(pcm, mag_out, phase_out, n, channels)`; outputs `channels*(n/2+1)` f64 each.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sc_fft_wave(
    pcm: *const i16,
    mag: *mut f64,
    phase: *mut f64,
    n: i32,
    channels: i32,
) -> i32 {
    let (n, ch) = (n as usize, channels as usize);
    if !n.is_power_of_two() {
        return -1;
    }
    let bins = n / 2 + 1;
    unsafe {
        fft::fft_wave(
            slice::from_raw_parts(pcm, n * ch),
            ch,
            n,
            slice::from_raw_parts_mut(mag, bins * ch),
            slice::from_raw_parts_mut(phase, bins * ch),
        );
    }
    0
}

/// `InvFFTWave(mag, phase, pcm_out, n, channels)`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sc_inv_fft_wave(
    mag: *const f64,
    phase: *const f64,
    pcm: *mut i16,
    n: i32,
    channels: i32,
) -> i32 {
    let (n, ch) = (n as usize, channels as usize);
    if !n.is_power_of_two() {
        return -1;
    }
    let bins = n / 2 + 1;
    unsafe {
        fft::inv_fft_wave(
            slice::from_raw_parts(mag, bins * ch),
            slice::from_raw_parts(phase, bins * ch),
            ch,
            n,
            slice::from_raw_parts_mut(pcm, n * ch),
        );
    }
    0
}

// ======================================================================
// Spectrum analysis
// ======================================================================

use crate::{dsp, harmony, notes, spectrum};

/// Read the analysis params block: i32[10] =
/// `{note_lo, n_semi, div, ovs, flags, n_frames, fps, start_sample, kernel(1=table,0=trap), f0_fine}`.
unsafe fn spec_params(sr: i32, ch: i32, prm: *const i32, a4: f64) -> spectrum::SpecParams {
    let v = unsafe { slice::from_raw_parts(prm, 10) };
    spectrum::SpecParams {
        sr,
        channels: ch as usize,
        note_lo: v[0],
        n_semi: v[1] as usize,
        div: v[2].max(1) as usize,
        ovs: v[3].max(1),
        flags: v[4] as u32,
        n_frames: v[5] as usize,
        fps: v[6].max(1),
        start_sample: v[7] as i64,
        kernel: if v[8] == 1 {
            spectrum::Kernel::Table
        } else {
            spectrum::Kernel::Trapezoid
        },
        f0_fine: v[9] != 0,
        a4,
    }
}

/// `AnalyzeWaveData2`. `pcm`: interleaved i16, `frames` per channel.
/// `out`: u16 `[n_frames][5][n_semi*div]`. `f0_out` (nullable): i32 `[n_frames][5][5]`
/// = `{pitch, min, max, amp_corr, peak_to_peak}` per plane.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sc_analyze(
    pcm: *const i16,
    frames: i32,
    ch: i32,
    sr: i32,
    prm: *const i32,
    a4: f64,
    out: *mut u16,
    f0_out: *mut i32,
) -> i32 {
    let p = unsafe { spec_params(sr, ch, prm, a4) };
    let pcm = unsafe { slice::from_raw_parts(pcm, frames as usize * ch as usize) };
    let stride = spectrum::PLANES * p.n_bins();
    let out = unsafe { slice::from_raw_parts_mut(out, p.n_frames * stride) };
    let an = spectrum::Analyzer::new(pcm, &p);
    for t in 0..p.n_frames {
        let info = an.frame(t, &mut out[t * stride..(t + 1) * stride]);
        if let (Some(info), false) = (info, f0_out.is_null()) {
            let dst = unsafe { slice::from_raw_parts_mut(f0_out.add(t * 25), 25) };
            for (k, g) in info.iter().enumerate() {
                dst[k * 5..k * 5 + 5].copy_from_slice(&[
                    g.pitch,
                    g.min,
                    g.max,
                    g.amp_corr,
                    g.peak_to_peak,
                ]);
            }
        }
    }
    0
}

/// Analyze a range of frames `[t0, t1)` only (for progressive UI). Same layout,
/// `out` points at frame t0.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sc_analyze_range(
    pcm: *const i16,
    frames: i32,
    ch: i32,
    sr: i32,
    prm: *const i32,
    a4: f64,
    t0: i32,
    t1: i32,
    out: *mut u16,
) -> i32 {
    let p = unsafe { spec_params(sr, ch, prm, a4) };
    let pcm = unsafe { slice::from_raw_parts(pcm, frames as usize * ch as usize) };
    let stride = spectrum::PLANES * p.n_bins();
    let n = (t1 - t0).max(0) as usize;
    let out = unsafe { slice::from_raw_parts_mut(out, n * stride) };
    let an = spectrum::Analyzer::new(pcm, &p);
    for i in 0..n {
        an.frame(t0 as usize + i, &mut out[i * stride..(i + 1) * stride]);
    }
    0
}

/// `SmoothSndSpc` on a `[n_rows][width]` u16 matrix.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sc_smooth_spc(
    spec: *mut u16,
    n_rows: i32,
    width: i32,
    start: i32,
    count: i32,
) -> i32 {
    let s = unsafe { slice::from_raw_parts_mut(spec, (n_rows * width) as usize) };
    spectrum::smooth_snd_spc(
        s,
        n_rows as usize,
        width as usize,
        start as usize,
        count as usize,
    );
    0
}

/// `SharpSndSpc` on a `[rows][width]` u16 matrix.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sc_sharp_spc(
    spec: *mut u16,
    width: i32,
    start: i32,
    count: i32,
    div: i32,
) -> i32 {
    let s = unsafe { slice::from_raw_parts_mut(spec, ((start + count) * width) as usize) };
    spectrum::sharp_snd_spc(
        s,
        width as usize,
        start as usize,
        count as usize,
        div as usize,
    );
    0
}

/// `PitchFilter1` (cents track, in place).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sc_pitch_filter(
    pitch: *mut i32,
    weight: *const i32,
    n: i32,
    win: i32,
) -> i32 {
    let (p, w) = unsafe {
        (
            slice::from_raw_parts_mut(pitch, n as usize),
            slice::from_raw_parts(weight, n as usize),
        )
    };
    notes::pitch_filter1(p, w, win);
    0
}

/// Spectrum buffers passed to the analysis functions hold either all 5 planes per
/// frame (`planes == 5`, as `sc_analyze` writes them) or one plane (`planes == 1`).
/// Returns `(frame stride, offset of the plane)` in u16 values.
fn plane_layout(planes: i32, plane: i32, nb: usize) -> (usize, usize) {
    if planes == 1 {
        (nb, 0)
    } else {
        (spectrum::PLANES * nb, plane.clamp(0, 4) as usize * nb)
    }
}

// ======================================================================
// Transcription
// ======================================================================

/// Transcribe one plane of an analysis into MIDI notes.
/// `spec`: u16 analysis output; `prm` (i32[10]) as for `sc_analyze`; `planes` 1 or 5; `plane` 0..4.
/// `np` i32[8] = `{quantize, sensitivity, low_note, note_count, fixed_velocity(-1=auto), max_poly, mono, unused}`.
/// Tempo: constant `bpm`, first beat at `offset_ms`.
/// `out`: i32 `[max][5]` = `{start_tick, end_tick, note, velocity, channel}`. Returns count.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sc_transcribe(
    spec: *const u16,
    prm: *const i32,
    planes: i32,
    plane: i32,
    np: *const i32,
    bpm: f64,
    offset_ms: f64,
    out: *mut i32,
    max: i32,
) -> i32 {
    let sp = unsafe { spec_params(44100, 1, prm, 440.0) };
    let v = unsafe { slice::from_raw_parts(np, 8) };
    let nb = sp.n_bins();
    let (stride, off) = plane_layout(planes, plane, nb);
    let spec = unsafe { slice::from_raw_parts(spec, sp.n_frames * stride) };
    let p = notes::NoteParams {
        n_frames: sp.n_frames,
        n_cols: sp.n_semi,
        spec_stride: stride,
        spec_offset: off,
        div: sp.div,
        fps: sp.fps,
        note0: sp.note_lo,
        quantize: v[0].max(1),
        sensitivity: v[1].max(1),
        low_note: v[2],
        note_count: v[3],
        fixed_velocity: (v[4] >= 0).then_some(v[4]),
        max_poly: v[5].max(1) as usize,
        mono: v[6] != 0,
    };
    let res = notes::transcribe(spec, &p, &notes::TempoSeg::constant(bpm, offset_ms));
    let n = res.len().min(max.max(0) as usize);
    let dst = unsafe { slice::from_raw_parts_mut(out, n * 5) };
    for (i, m) in res.iter().take(n).enumerate() {
        dst[i * 5..i * 5 + 5].copy_from_slice(&[
            m.start_tick,
            m.end_tick,
            m.note,
            m.velocity,
            m.channel,
        ]);
    }
    n as i32
}

// ======================================================================
// Chord / tempo
// ======================================================================

/// Number of built-in chord templates (12 roots × chord types).
#[unsafe(no_mangle)]
pub extern "C" fn sc_chord_count() -> i32 {
    (harmony::CHORD_TYPES.len() * 12) as i32
}

/// Write the chord name of template `idx` as ASCII into `buf` (max `len`), returns length.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sc_chord_name(idx: i32, buf: *mut u8, len: i32) -> i32 {
    if idx < 0 || idx >= sc_chord_count() {
        return 0;
    }
    let name = harmony::chord_name(idx as usize);
    let n = name.len().min(len as usize);
    unsafe { slice::from_raw_parts_mut(buf, n).copy_from_slice(&name.as_bytes()[..n]) };
    n as i32
}

/// Chord of frames `[f0, f1)` of one plane. Writes chroma i32[12] (nullable) and
/// scores i32[sc_chord_count()] (nullable). Returns best template index or -1.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sc_chord(
    spec: *const u16,
    prm: *const i32,
    planes: i32,
    plane: i32,
    f0: i32,
    f1: i32,
    key_root: i32,
    bonus_pct: i32,
    chroma_out: *mut i32,
    scores_out: *mut i32,
) -> i32 {
    let sp = unsafe { spec_params(44100, 1, prm, 440.0) };
    let nb = sp.n_bins();
    let (stride, off) = plane_layout(planes, plane, nb);
    let all = unsafe { slice::from_raw_parts(spec, sp.n_frames * stride) };
    let roll = harmony::Roll {
        data: &all[off..],
        n_notes: sp.n_semi,
        frame_stride: stride,
        note_base: sp.note_lo,
        div: sp.div,
    };
    let f1 = (f1.max(0) as usize).min(sp.n_frames);
    let chroma = harmony::anl_chord1(&roll, &[1.0; 16], f0.max(0) as usize, f1, false);
    // Rotate so bin 0 = C regardless of the lowest note.
    let rot = sp.note_lo.rem_euclid(12) as usize;
    let mut c = [0i32; 12];
    for k in 0..12 {
        c[(k + rot) % 12] = chroma[k];
    }
    if c.iter().all(|&v| v == 0) {
        return -1;
    }
    let scores = harmony::anl_chord2(&c, &harmony::default_templates(), key_root, bonus_pct);
    if !chroma_out.is_null() {
        unsafe { slice::from_raw_parts_mut(chroma_out, 12).copy_from_slice(&c) };
    }
    if !scores_out.is_null() {
        unsafe { slice::from_raw_parts_mut(scores_out, scores.len()).copy_from_slice(&scores) };
    }
    let mut best = 0;
    for i in 1..scores.len() {
        if scores[i] > scores[best] {
            best = i;
        }
    }
    best as i32
}

/// Tempo of one plane: `wfd2dvol_awd` + `dfttempo_awd`.
/// `spec_out` (nullable): f64[180] (auto) or [101] (refine). Returns offset ms; bpm via `bpm_out`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sc_tempo(
    spec: *const u16,
    prm: *const i32,
    planes: i32,
    plane: i32,
    fixed_bpm: i32,
    spec_out: *mut f64,
    bpm_out: *mut f64,
) -> i32 {
    let sp = unsafe { spec_params(44100, 1, prm, 440.0) };
    let nb = sp.n_bins();
    let (stride, off) = plane_layout(planes, plane, nb);
    let all = unsafe { slice::from_raw_parts(spec, sp.n_frames * stride) };
    let mut flat = vec![0u16; sp.n_frames * nb];
    for t in 0..sp.n_frames {
        flat[t * nb..(t + 1) * nb].copy_from_slice(&all[t * stride + off..t * stride + off + nb]);
    }
    let (_, env) = harmony::wfd2dvol(&flat, sp.n_frames, nb, sp.fps);
    let r = harmony::dft_tempo(&env, sp.fps, fixed_bpm);
    if !spec_out.is_null() {
        unsafe {
            slice::from_raw_parts_mut(spec_out, r.spectrum.len()).copy_from_slice(&r.spectrum)
        };
    }
    if !bpm_out.is_null() {
        unsafe { *bpm_out = r.bpm };
    }
    r.offset_ms
}

/// `MeasKeyTempo`: taps in ms. `audio_spec` nullable f64[180]. `res` i32[3] = {bpm, offset_ms, tap_bpm}.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sc_tap_tempo(
    taps: *const i32,
    n: i32,
    audio_spec: *const f64,
    beats: i32,
    res: *mut i32,
) -> i32 {
    let taps = unsafe { slice::from_raw_parts(taps, n.max(0) as usize) };
    let audio = (!audio_spec.is_null()).then(|| unsafe { slice::from_raw_parts(audio_spec, 180) });
    match harmony::meas_key_tempo(taps, audio, beats) {
        Some(r) => {
            unsafe {
                slice::from_raw_parts_mut(res, 3).copy_from_slice(&[r.bpm, r.offset_ms, r.tap_bpm])
            };
            0
        }
        None => 1,
    }
}

// ======================================================================
// Playback DSP (handles are heap pointers)
// ======================================================================

#[unsafe(no_mangle)]
pub extern "C" fn sc_sp_new(block: i32, ch: i32, flags: i32) -> *mut dsp::SpeedPitch {
    Box::into_raw(Box::new(dsp::SpeedPitch::new(
        block.max(64) as usize,
        ch.max(1) as usize,
        flags,
    )))
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn sc_sp_free(h: *mut dsp::SpeedPitch) {
    if !h.is_null() {
        drop(unsafe { Box::from_raw(h) });
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn sc_sp_set_pos(h: *mut dsp::SpeedPitch, frame: f64) {
    unsafe { (*h).pos = frame };
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn sc_sp_pos(h: *const dsp::SpeedPitch) -> f64 {
    unsafe { (*h).pos }
}

/// Render `block/2` frames into `out` from `src` (`src_frames` frames, `ch` channels).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sc_sp_process(
    h: *mut dsp::SpeedPitch,
    src: *const i16,
    src_frames: i32,
    ch: i32,
    out: *mut i16,
    out_frames: i32,
    speed: f64,
    semitones: f64,
) -> i32 {
    let (src, out) = unsafe {
        (
            slice::from_raw_parts(src, (src_frames * ch) as usize),
            slice::from_raw_parts_mut(out, (out_frames * ch) as usize),
        )
    };
    unsafe { (*h).process(src, out, speed, semitones) };
    0
}

/// 10-band EQ. `freqs`, `gains_db`: f64[10]. `bw` = original P parameter (Q = bw/4).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sc_eq_new(
    fs: f64,
    bw: f64,
    freqs: *const f64,
    gains_db: *const f64,
    master: f64,
) -> *mut dsp::Equalizer {
    let mut f = [0.0; dsp::EQ_BANDS];
    let mut g = [0.0; dsp::EQ_BANDS];
    unsafe {
        f.copy_from_slice(slice::from_raw_parts(freqs, dsp::EQ_BANDS));
        g.copy_from_slice(slice::from_raw_parts(gains_db, dsp::EQ_BANDS));
    }
    let mut eq = dsp::Equalizer::new(fs, bw, &f, &g);
    eq.master = master;
    Box::into_raw(Box::new(eq))
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn sc_eq_free(h: *mut dsp::Equalizer) {
    if !h.is_null() {
        drop(unsafe { Box::from_raw(h) });
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn sc_eq_process(
    h: *mut dsp::Equalizer,
    pcm: *mut i16,
    frames: i32,
    ch: i32,
) -> i32 {
    let pcm = unsafe { slice::from_raw_parts_mut(pcm, (frames * ch) as usize) };
    unsafe { (*h).process(pcm, ch as usize) };
    0
}

/// `Matrix` on interleaved stereo: 1 L-R vocal cut, 2 mono, 3 left, 4 right.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sc_matrix(pcm: *mut i16, frames: i32, mode: i32) -> i32 {
    let mode = match mode {
        1 => dsp::StereoMode::CenterCancel,
        2 => dsp::StereoMode::Mono,
        3 => dsp::StereoMode::LeftOnly,
        4 => dsp::StereoMode::RightOnly,
        _ => return -1,
    };
    dsp::matrix(
        unsafe { slice::from_raw_parts_mut(pcm, (frames * 2) as usize) },
        mode,
    );
    0
}
