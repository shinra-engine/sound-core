//! sound-core: audio analysis and playback DSP for transcription tools,
//! built as a native library and as `sound_core.wasm`.
//!
//! The safe Rust API lives in the modules; `ffi` exposes a C ABI used by
//! JavaScript through WebAssembly linear memory.

// Faithful ports of the original's index-based loops and literal constants.
#![allow(clippy::needless_range_loop, clippy::approx_constant)]

pub mod dsp;
pub mod fft;
pub mod harmony;
pub mod notes;
pub mod spectrum;
pub mod window;
mod window_table;

pub mod ffi;

/// Frequency of a (possibly fractional) MIDI note number, `a4` = tuning of note 69.
#[inline]
pub fn note_freq(note: f64, a4: f64) -> f64 {
    a4 * 2f64.powf((note - 69.0) / 12.0)
}

/// Version tag, same role as `GetDllVer`.
pub const VERSION: u32 = 0x0001_0000;
