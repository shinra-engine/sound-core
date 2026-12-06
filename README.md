# sound-core

Audio analysis and playback DSP for transcription tools, written in Rust and built as WebAssembly (`sound-core.wasm`, no JS glue).

| Module | What it does |
| --- | --- |
| `spectrum` | Piano-roll spectrum: one direct DFT per pitch bin on a decimated signal (constant-Q style); Stereo, L−R, L+R, L and R planes; per-frame F0 tracking |
| `notes` | Automatic transcription: harmonic suppression, note segmentation, grid quantization, polyphony limit, MIDI notes; pitch-track cleanup |
| `harmony` | Chroma and chord detection, tempo (60–239 BPM, refined to 0.01 BPM) and downbeat, tap tempo |
| `dsp` | Time-stretch (SOLA), pitch shift, 10-band peaking EQ, stereo matrix (L−R vocal cut), note preview synth |
| `fft`, `window` | FFT and window functions |
| `ffi` | C ABI exports (`sc_*`) for WebAssembly |

## Use

Download the latest build:

```sh
curl -LO https://github.com/shinra-engine/sound-core/releases/latest/download/sound-core.wasm
```

```js
const { instance } = await WebAssembly.instantiate(bytes, {});
const x = instance.exports; // sc_alloc, sc_free, sc_analyze, sc_tempo, sc_chord, sc_transcribe, sc_sp_*, sc_eq_*, ...
```

Buffers live in wasm memory: allocate with `sc_alloc(bytes)`, write through `x.memory.buffer`, call, read back, `sc_free(ptr, bytes)`. See the doc comments in `src/ffi.rs` for each export's layout.

## Build and test

```sh
docker build -t sound-core .          # fmt, clippy, tests, wasm build (output in /out)
cargo build --release --target wasm32-unknown-unknown
cargo test --target wasm32-wasip1     # without a native C toolchain: runs under Node's WASI
```

## Release

Push a `v*` tag. **Test** runs; when it passes, **Build and Release** attaches `sound-core.wasm` to that tag's GitHub release.

```sh
git tag v0.1.0 && git push origin v0.1.0
```
