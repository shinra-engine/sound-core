//! Window functions (`WndFunc`).
//!
//! Types match the original: 0 = Hann, 1 = Hamming, 2 = triangular,
//! 3 = square-root Hann. Position runs `x = i / n` (not `n-1`).

use std::f64::consts::TAU;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Window {
    Hann = 0,
    Hamming = 1,
    Triangular = 2,
    SqrtHann = 3,
}

impl Window {
    pub fn from_i32(v: i32) -> Option<Self> {
        Some(match v {
            0 => Window::Hann,
            1 => Window::Hamming,
            2 => Window::Triangular,
            3 => Window::SqrtHann,
            _ => return None,
        })
    }

    /// Weight at normalized position `x` in `[0, 1)`.
    #[inline]
    pub fn weight(self, x: f64) -> f64 {
        match self {
            Window::Hann => 0.5 - 0.5 * (TAU * x).cos(),
            Window::Hamming => 0.54 - 0.46 * (TAU * x).cos(),
            Window::Triangular => 1.0 - 2.0 * (x - 0.5).abs(),
            Window::SqrtHann => (0.5 - 0.5 * (TAU * x).cos()).max(0.0).sqrt(),
        }
    }

    pub fn table(self, n: usize) -> Vec<f64> {
        (0..n).map(|i| self.weight(i as f64 / n as f64)).collect()
    }
}

/// `WndFunc` on 16-bit PCM: `frames` sample frames of `channels` interleaved
/// channels, windowed in place (truncated toward zero like the original).
pub fn apply_i16(buf: &mut [i16], frames: usize, channels: usize, w: Window) {
    for i in 0..frames {
        let g = w.weight(i as f64 / frames as f64);
        for c in 0..channels {
            let s = &mut buf[i * channels + c];
            *s = (g * *s as f64) as i16;
        }
    }
}

/// `WndFunc` on unsigned 8-bit PCM (centered at 128).
pub fn apply_u8(buf: &mut [u8], frames: usize, channels: usize, w: Window) {
    for i in 0..frames {
        let g = w.weight(i as f64 / frames as f64);
        for c in 0..channels {
            let s = &mut buf[i * channels + c];
            *s = (g * (*s as f64 - 128.0) + 128.0) as i32 as u8;
        }
    }
}

/// Apply a window to an `f64` buffer.
pub fn apply_f64(buf: &mut [f64], w: Window) {
    let n = buf.len();
    for (i, s) in buf.iter_mut().enumerate() {
        *s *= w.weight(i as f64 / n as f64);
    }
}
