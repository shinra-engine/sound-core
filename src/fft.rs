//! Radix-2 in-place complex FFT and the `FFTWave` /
//! `InvFFTWave` wrappers built on it.

use std::f64::consts::PI;

/// In-place radix-2 FFT on split real/imaginary buffers.
///
/// `dir = -1` is the forward transform (kernel `e^{-i}`), `dir = 1` the inverse,
/// which also divides by `n`, like the original. `n` must be a power of two.
pub fn fft_inplace(re: &mut [f64], im: &mut [f64], dir: i32) {
    let n = re.len();
    assert_eq!(n, im.len());
    assert!(n.is_power_of_two(), "fft size must be a power of two");
    if n < 2 {
        return;
    }

    // Bit-reversal permutation.
    let mut j = 0usize;
    for i in 0..n - 1 {
        if i < j {
            re.swap(i, j);
            im.swap(i, j);
        }
        let mut k = n >> 1;
        while k <= j {
            j -= k;
            k >>= 1;
        }
        j += k;
    }

    // Butterflies.
    let mut len = 2usize;
    while len <= n {
        let half = len >> 1;
        let step = -(dir as f64) * PI / half as f64;
        for m in 0..half {
            let ang = step * m as f64;
            let (wr, wi) = (ang.cos(), ang.sin());
            let mut a = m;
            while a < n {
                let b = a + half;
                let tr = re[b] * wr - im[b] * wi;
                let ti = re[b] * wi + im[b] * wr;
                re[b] = re[a] - tr;
                im[b] = im[a] - ti;
                re[a] += tr;
                im[a] += ti;
                a += len;
            }
        }
        len <<= 1;
    }

    if dir == 1 {
        let s = 1.0 / n as f64;
        for v in re.iter_mut().chain(im.iter_mut()) {
            *v *= s;
        }
    }
}

/// `FFTWave`: per channel, FFT `n` interleaved 16-bit samples and write
/// `n/2+1` magnitudes (`|X|/n`) and phases (atan2(im, re)) per channel.
///
/// Output layout is channel-major: `mag[ch * (n/2+1) + k]`.
pub fn fft_wave(pcm: &[i16], channels: usize, n: usize, mag: &mut [f64], phase: &mut [f64]) {
    let bins = n / 2 + 1;
    let mut re = vec![0.0; n];
    let mut im = vec![0.0; n];
    for ch in 0..channels {
        for i in 0..n {
            re[i] = pcm.get(i * channels + ch).copied().unwrap_or(0) as f64;
            im[i] = 0.0;
        }
        fft_inplace(&mut re, &mut im, -1);
        let inv_n = 1.0 / n as f64;
        for k in 0..bins {
            // The original normalizes the forward transform: mag = |X| / N.
            mag[ch * bins + k] = (re[k] * re[k] + im[k] * im[k]).sqrt() * inv_n;
            phase[ch * bins + k] = im[k].atan2(re[k]);
        }
    }
}

/// Inverse of [`fft_wave`]: rebuild `n` real samples per channel from
/// `n/2+1` magnitude/phase bins (Hermitian-symmetric spectrum), clamped to i16.
pub fn inv_fft_wave(mag: &[f64], phase: &[f64], channels: usize, n: usize, pcm: &mut [i16]) {
    let bins = n / 2 + 1;
    let mut re = vec![0.0; n];
    let mut im = vec![0.0; n];
    for ch in 0..channels {
        for k in 0..bins {
            let (m, p) = (mag[ch * bins + k], phase[ch * bins + k]);
            re[k] = m * p.cos();
            im[k] = m * p.sin();
            if k > 0 && k < n - k {
                re[n - k] = re[k];
                im[n - k] = -im[k];
            }
        }
        fft_inplace(&mut re, &mut im, 1);
        for i in 0..n {
            // Forward was scaled by 1/N, so the inverse is unscaled.
            pcm[i * channels + ch] = (re[i] * n as f64).trunc().clamp(-32768.0, 32767.0) as i16;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn roundtrip() {
        let n = 64;
        let mut re: Vec<f64> = (0..n).map(|i| (i as f64 * 0.3).sin()).collect();
        let orig = re.clone();
        let mut im = vec![0.0; n];
        fft_inplace(&mut re, &mut im, -1);
        fft_inplace(&mut re, &mut im, 1);
        for (a, b) in re.iter().zip(&orig) {
            assert!((a - b).abs() < 1e-9);
        }
    }

    #[test]
    fn sine_peak() {
        let n = 256;
        let pcm: Vec<i16> = (0..n)
            .map(|i| (10000.0 * (2.0 * PI * 8.0 * i as f64 / n as f64).sin()) as i16)
            .collect();
        let mut mag = vec![0.0; n / 2 + 1];
        let mut ph = vec![0.0; n / 2 + 1];
        fft_wave(&pcm, 1, n, &mut mag, &mut ph);
        let peak = (0..mag.len())
            .max_by(|&a, &b| mag[a].total_cmp(&mag[b]))
            .unwrap();
        assert_eq!(peak, 8);
    }
}
