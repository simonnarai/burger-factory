//! Deterministic NeMo audio decoding, radix-2 FFT, log-mel extraction,
//! per-feature normalization, and sinusoidal speaker-fusion kernel.

use std::f64::consts::PI;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicU64, Ordering};

use anyhow::{Context, Result, bail};

use super::config::MelConfig;

/// Log-zero guard matching NeMo's `MelFeatures` (`2^-24`).
pub const LOG_ZERO_GUARD: f32 = 1.0 / ((1u32 << 24) as f32);

/// Epsilon added to sample standard deviation in [`normalize_features`].
pub const NORM_EPS: f32 = 1e-5;

static TEMP_COUNTER: AtomicU64 = AtomicU64::new(0);

struct TempFileGuard(PathBuf);

impl Drop for TempFileGuard {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.0);
    }
}

fn unique_temp_path(ext: &str) -> PathBuf {
    let id = TEMP_COUNTER.fetch_add(1, Ordering::Relaxed);
    let pid = std::process::id();
    let clean_ext = ext.trim_start_matches('.');
    let name = if clean_ext.is_empty() {
        format!("bf_audio_{pid}_{id}")
    } else {
        format!("bf_audio_{pid}_{id}.{clean_ext}")
    };
    std::env::temp_dir().join(name)
}

/// Decode arbitrary audio bytes into mono `f32` PCM at `target_sr` Hz.
///
/// Uses a fast pure-Rust RIFF/WAV decoder for PCM 8/16/24/32-bit integer and
/// IEEE float 32/64-bit WAV inputs, falling back to `ffmpeg` (stdin pipe or
/// temp file for seekable containers like M4A/MP4/WebM/OGG) and then macOS
/// `afconvert` if `ffmpeg` is unavailable.
pub fn decode_audio_to_mono_16k(
    bytes: &[u8],
    filename_hint: Option<&str>,
    target_sr: u32,
) -> Result<Vec<f32>> {
    if target_sr == 0 {
        bail!("target sample rate must be positive");
    }
    if bytes.is_empty() {
        bail!("audio payload is empty");
    }

    if is_wav(bytes) {
        if let Ok((samples, sr)) = decode_wav_mono(bytes) {
            return Ok(if sr == target_sr {
                samples
            } else {
                resample_audio(&samples, sr, target_sr)
            });
        }
    }

    let ext = filename_hint
        .and_then(|h| Path::new(h).extension())
        .and_then(|e| e.to_str())
        .map(str::to_ascii_lowercase)
        .unwrap_or_default();

    let needs_seek = matches!(
        ext.as_str(),
        "m4a" | "mp4" | "mov" | "aac" | "webm" | "mkv" | "ogg" | "opus"
    ) || looks_like_seekable_container(bytes);

    match decode_with_ffmpeg(bytes, &ext, needs_seek, target_sr) {
        Ok(samples) => Ok(samples),
        Err(ffmpeg_err) => match decode_with_afconvert(bytes, &ext, target_sr) {
            Ok(samples) => Ok(samples),
            Err(afconvert_err) => bail!(
                "failed to decode audio (ffmpeg: {ffmpeg_err:#}; afconvert: {afconvert_err:#})"
            ),
        },
    }
}

fn is_wav(bytes: &[u8]) -> bool {
    bytes.len() >= 12 && &bytes[0..4] == b"RIFF" && &bytes[8..12] == b"WAVE"
}

fn looks_like_seekable_container(bytes: &[u8]) -> bool {
    if bytes.len() >= 8 && &bytes[4..8] == b"ftyp" {
        return true;
    }
    if bytes.len() >= 4 && (&bytes[0..4] == b"OggS" || &bytes[0..4] == b"\x1a\x45\xdf\xa3") {
        return true;
    }
    false
}

/// Pure-Rust WAV/RIFF PCM decoder returning `(mono_samples, sample_rate)`.
fn decode_wav_mono(bytes: &[u8]) -> Result<(Vec<f32>, u32)> {
    if !is_wav(bytes) {
        bail!("not a RIFF/WAVE file");
    }

    let mut pos = 12usize;
    let mut format: Option<(u16, u16, u32, u16)> = None;
    let mut data_slice: Option<&[u8]> = None;

    while pos + 8 <= bytes.len() {
        let chunk_id = &bytes[pos..pos + 4];
        let chunk_size = u32::from_le_bytes(bytes[pos + 4..pos + 8].try_into()?) as usize;
        pos += 8;
        if chunk_size > bytes.len() - pos {
            if chunk_id == b"data" {
                data_slice = Some(&bytes[pos..]);
                break;
            }
            bail!("truncated WAV chunk {:?}", String::from_utf8_lossy(chunk_id));
        }
        let chunk = &bytes[pos..pos + chunk_size];
        if chunk_id == b"fmt " {
            if chunk.len() < 16 {
                bail!("truncated WAV fmt chunk");
            }
            let mut audio_format = u16::from_le_bytes([chunk[0], chunk[1]]);
            let channels = u16::from_le_bytes([chunk[2], chunk[3]]);
            let sample_rate = u32::from_le_bytes([chunk[4], chunk[5], chunk[6], chunk[7]]);
            let bits_per_sample = u16::from_le_bytes([chunk[14], chunk[15]]);
            if audio_format == 0xFFFE {
                if chunk.len() < 40 {
                    bail!("truncated WAVE_FORMAT_EXTENSIBLE fmt chunk");
                }
                audio_format = u16::from_le_bytes([chunk[24], chunk[25]]);
            }
            if channels == 0 || sample_rate == 0 {
                bail!("invalid WAV channels={channels} or sample_rate={sample_rate}");
            }
            format = Some((audio_format, channels, sample_rate, bits_per_sample));
        } else if chunk_id == b"data" {
            data_slice = Some(chunk);
        }
        pos = pos.saturating_add(chunk_size);
        if chunk_size % 2 == 1 && pos < bytes.len() {
            pos += 1;
        }
    }

    let (audio_format, channels, sample_rate, bits) =
        format.context("WAV missing fmt chunk")?;
    let data = data_slice.context("WAV missing data chunk")?;
    let ch = channels as usize;

    let bytes_per_sample = match (audio_format, bits) {
        (1, 8) => 1usize,
        (1, 16) => 2,
        (1, 24) => 3,
        (1, 32) | (3, 32) => 4,
        (3, 64) => 8,
        (fmt, bps) => bail!("unsupported WAV format={fmt} bits_per_sample={bps}"),
    };
    let frame_bytes = ch * bytes_per_sample;
    let num_frames = data.len() / frame_bytes;
    let mut mono = Vec::with_capacity(num_frames);
    let inv_ch = 1.0f32 / ch as f32;

    for f in 0..num_frames {
        let frame = &data[f * frame_bytes..(f + 1) * frame_bytes];
        let mut sum = 0.0f32;
        for c in 0..ch {
            let s = &frame[c * bytes_per_sample..(c + 1) * bytes_per_sample];
            let val = match (audio_format, bits) {
                (1, 8) => (s[0] as f32 - 128.0) / 128.0,
                (1, 16) => i16::from_le_bytes([s[0], s[1]]) as f32 / 32768.0,
                (1, 24) => {
                    let raw = (s[0] as i32) | ((s[1] as i32) << 8) | ((s[2] as i32) << 16);
                    let signed = (raw << 8) >> 8;
                    signed as f32 / 8_388_608.0
                }
                (1, 32) => i32::from_le_bytes([s[0], s[1], s[2], s[3]]) as f32 / 2_147_483_648.0,
                (3, 32) => f32::from_le_bytes([s[0], s[1], s[2], s[3]]),
                (3, 64) => f64::from_le_bytes([
                    s[0], s[1], s[2], s[3], s[4], s[5], s[6], s[7],
                ]) as f32,
                _ => unreachable!(),
            };
            sum += val;
        }
        mono.push(if ch == 1 { sum } else { sum * inv_ch });
    }

    Ok((mono, sample_rate))
}

/// Bandlimited Hann-windowed sinc resampler (exact pass-through when rates match).
pub fn resample_audio(samples: &[f32], src_sr: u32, dst_sr: u32) -> Vec<f32> {
    if samples.is_empty() || src_sr == dst_sr {
        return samples.to_vec();
    }
    let ratio = dst_sr as f64 / src_sr as f64;
    let out_len = ((samples.len() as f64) * ratio).round().max(1.0) as usize;
    let cutoff = ratio.min(1.0);
    let half_taps = 16usize;
    let radius = (half_taps as f64) / cutoff;
    let len_f = samples.len() as isize;
    let mut out = Vec::with_capacity(out_len);

    for i in 0..out_len {
        let center = (i as f64) / ratio;
        let lo = (center - radius).floor() as isize;
        let hi = (center + radius).ceil() as isize;
        let mut acc = 0.0f64;
        let mut wsum = 0.0f64;
        let start = lo.max(0);
        let end = hi.min(len_f - 1);
        for j in start..=end {
            let dist = j as f64 - center;
            let norm = dist / radius;
            if norm.abs() >= 1.0 {
                continue;
            }
            let x = PI * dist * cutoff;
            let sinc = if x.abs() < 1e-12 { 1.0 } else { x.sin() / x };
            let hann = 0.5 * (1.0 + (PI * norm).cos());
            let w = sinc * hann;
            acc += samples[j as usize] as f64 * w;
            wsum += w;
        }
        out.push(if wsum.abs() > 1e-12 {
            (acc / wsum) as f32
        } else {
            0.0
        });
    }
    out
}

fn decode_with_ffmpeg(
    bytes: &[u8],
    ext: &str,
    needs_seek: bool,
    target_sr: u32,
) -> Result<Vec<f32>> {
    if !needs_seek {
        if let Ok(samples) = run_ffmpeg_pipe(bytes, target_sr) {
            return Ok(samples);
        }
    }
    let tmp = TempFileGuard(unique_temp_path(ext));
    std::fs::write(&tmp.0, bytes).with_context(|| format!("writing temp audio {:?}", tmp.0))?;
    let input_arg = tmp
        .0
        .to_str()
        .context("temp audio path is not valid UTF-8")?;
    let output = Command::new("ffmpeg")
        .args([
            "-nostdin",
            "-v",
            "error",
            "-i",
            input_arg,
            "-f",
            "f32le",
            "-ac",
            "1",
            "-ar",
        ])
        .arg(target_sr.to_string())
        .arg("pipe:1")
        .output()
        .context("spawning ffmpeg")?;
    if !output.status.success() {
        bail!(
            "ffmpeg exited with {}: {}",
            output.status,
            String::from_utf8_lossy(&output.stderr).trim()
        );
    }
    bytes_to_f32le(&output.stdout)
}

fn run_ffmpeg_pipe(bytes: &[u8], target_sr: u32) -> Result<Vec<f32>> {
    let mut child = Command::new("ffmpeg")
        .args([
            "-nostdin",
            "-v",
            "error",
            "-i",
            "pipe:0",
            "-f",
            "f32le",
            "-ac",
            "1",
            "-ar",
        ])
        .arg(target_sr.to_string())
        .arg("pipe:1")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .context("spawning ffmpeg")?;

    if let Some(mut stdin) = child.stdin.take() {
        let _ = stdin.write_all(bytes);
    }
    let output = child.wait_with_output().context("waiting on ffmpeg")?;
    if !output.status.success() {
        bail!(
            "ffmpeg pipe exited with {}: {}",
            output.status,
            String::from_utf8_lossy(&output.stderr).trim()
        );
    }
    bytes_to_f32le(&output.stdout)
}

fn decode_with_afconvert(bytes: &[u8], ext: &str, target_sr: u32) -> Result<Vec<f32>> {
    let in_tmp = TempFileGuard(unique_temp_path(ext));
    let out_tmp = TempFileGuard(unique_temp_path("wav"));
    std::fs::write(&in_tmp.0, bytes)
        .with_context(|| format!("writing temp input {:?}", in_tmp.0))?;
    let in_path = in_tmp.0.to_str().context("input path not UTF-8")?;
    let out_path = out_tmp.0.to_str().context("output path not UTF-8")?;
    let output = Command::new("afconvert")
        .args(["-f", "WAVE", "-d", &format!("LEI16@{target_sr}"), "-c", "1"])
        .args([in_path, out_path])
        .output()
        .context("spawning afconvert")?;
    if !output.status.success() {
        bail!(
            "afconvert exited with {}: {}",
            output.status,
            String::from_utf8_lossy(&output.stderr).trim()
        );
    }
    let wav = std::fs::read(&out_tmp.0).context("reading afconvert WAV output")?;
    let (samples, sr) = decode_wav_mono(&wav)?;
    Ok(if sr == target_sr {
        samples
    } else {
        resample_audio(&samples, sr, target_sr)
    })
}

fn bytes_to_f32le(bytes: &[u8]) -> Result<Vec<f32>> {
    if !bytes.len().is_multiple_of(4) {
        bail!("PCM f32le output byte length {} is not a multiple of 4", bytes.len());
    }
    let mut out = Vec::with_capacity(bytes.len() / 4);
    for chunk in bytes.chunks_exact(4) {
        out.push(f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
    }
    Ok(out)
}

// ---------------------------------------------------------------------------
// Radix-2 Cooley-Tukey real FFT (f64 twiddles -> f32 power bins)
// ---------------------------------------------------------------------------

struct Radix2Fft {
    n: usize,
    bit_rev: Vec<usize>,
    cos_tab: Vec<f64>,
    sin_tab: Vec<f64>,
}

impl Radix2Fft {
    fn new(n: usize) -> Self {
        assert!(n.is_power_of_two() && n >= 2, "n_fft must be a power of 2 >= 2 (got {n})");
        let log_n = n.trailing_zeros() as usize;
        let bit_rev = (0..n)
            .map(|i| i.reverse_bits() >> (usize::BITS as usize - log_n))
            .collect();
        let half = n / 2;
        let mut cos_tab = Vec::with_capacity(half);
        let mut sin_tab = Vec::with_capacity(half);
        for k in 0..half {
            let angle = -2.0 * PI * (k as f64) / (n as f64);
            cos_tab.push(angle.cos());
            sin_tab.push(angle.sin());
        }
        Self {
            n,
            bit_rev,
            cos_tab,
            sin_tab,
        }
    }

    fn rfft_power_into(&self, input: &[f32], re: &mut [f64], im: &mut [f64], out: &mut [f32]) {
        let n = self.n;
        debug_assert_eq!(input.len(), n);
        debug_assert_eq!(re.len(), n);
        debug_assert_eq!(im.len(), n);
        debug_assert_eq!(out.len(), n / 2 + 1);

        for (dst, &src) in self.bit_rev.iter().enumerate() {
            re[dst] = input[src] as f64;
            im[dst] = 0.0;
        }

        let mut len = 2usize;
        while len <= n {
            let half = len / 2;
            let step = n / len;
            let mut base = 0usize;
            while base < n {
                for j in 0..half {
                    let tw = j * step;
                    let wr = self.cos_tab[tw];
                    let wi = self.sin_tab[tw];
                    let i0 = base + j;
                    let i1 = i0 + half;
                    let tr = wr * re[i1] - wi * im[i1];
                    let ti = wr * im[i1] + wi * re[i1];
                    re[i1] = re[i0] - tr;
                    im[i1] = im[i0] - ti;
                    re[i0] += tr;
                    im[i0] += ti;
                }
                base += len;
            }
            len <<= 1;
        }

        for k in 0..=n / 2 {
            out[k] = (re[k] * re[k] + im[k] * im[k]) as f32;
        }
    }
}

/// Compute the one-sided power spectrum (`n_fft / 2 + 1` bins) of a real frame
/// via radix-2 Cooley-Tukey FFT using `f64` twiddles.
pub fn rfft_power(frame: &[f32], n_fft: usize) -> Vec<f32> {
    assert_eq!(
        frame.len(),
        n_fft,
        "frame length ({}) must equal n_fft ({n_fft})",
        frame.len()
    );
    let plan = Radix2Fft::new(n_fft);
    let mut re = vec![0.0f64; n_fft];
    let mut im = vec![0.0f64; n_fft];
    let mut out = vec![0.0f32; n_fft / 2 + 1];
    plan.rfft_power_into(frame, &mut re, &mut im, &mut out);
    out
}

/// Periodic Hann window matching `torch.hann_window(win_length, periodic=True)`.
pub fn hanning_periodic(win_length: usize) -> Vec<f32> {
    if win_length == 0 {
        return Vec::new();
    }
    let denom = win_length as f64;
    (0..win_length)
        .map(|i| (0.5 * (1.0 - (2.0 * PI * i as f64 / denom).cos())) as f32)
        .collect()
}

/// Construct a Slaney-scale, Slaney-normalized triangular mel filterbank of
/// shape `[n_mels, n_fft / 2 + 1]` matching `librosa` / `mlx_audio.dsp.mel_filters`.
pub fn slaney_mel_filterbank(sample_rate: u32, n_fft: usize, n_mels: usize) -> Vec<f32> {
    let n_bins = n_fft / 2 + 1;
    let f_min = 0.0f64;
    let f_max = (sample_rate as f64) * 0.5;
    let hz_to_mel = |f: f64| -> f64 {
        let f_sp = 200.0 / 3.0;
        let min_log_hz = 1000.0;
        let min_log_mel = min_log_hz / f_sp;
        let logstep = (6.4f64).ln() / 27.0;
        if f >= min_log_hz {
            min_log_mel + (f / min_log_hz).ln() / logstep
        } else {
            f / f_sp
        }
    };
    let mel_to_hz = |m: f64| -> f64 {
        let f_sp = 200.0 / 3.0;
        let min_log_hz = 1000.0;
        let min_log_mel = min_log_hz / f_sp;
        let logstep = (6.4f64).ln() / 27.0;
        if m >= min_log_mel {
            min_log_hz * (logstep * (m - min_log_mel)).exp()
        } else {
            m * f_sp
        }
    };

    let mel_min = hz_to_mel(f_min);
    let mel_max = hz_to_mel(f_max);
    let mel_pts: Vec<f64> = (0..=n_mels + 1)
        .map(|i| mel_to_hz(mel_min + (mel_max - mel_min) * (i as f64) / ((n_mels + 1) as f64)))
        .collect();
    let fft_freqs: Vec<f64> = (0..n_bins)
        .map(|k| (k as f64) * (sample_rate as f64) / (n_fft as f64))
        .collect();

    let mut fb = vec![0.0f32; n_mels * n_bins];
    for m in 0..n_mels {
        let f_lo = mel_pts[m];
        let f_mid = mel_pts[m + 1];
        let f_hi = mel_pts[m + 2];
        let enorm = 2.0 / (f_hi - f_lo);
        let row = &mut fb[m * n_bins..(m + 1) * n_bins];
        for (k, &f) in fft_freqs.iter().enumerate() {
            let lower = (f - f_lo) / (f_mid - f_lo);
            let upper = (f_hi - f) / (f_hi - f_mid);
            let val = lower.min(upper).max(0.0) * enorm;
            row[k] = val as f32;
        }
    }
    fb
}

/// Compute unnormalized NeMo log-mel spectrogram `[n_mels, valid_frames]`
/// matching `MelFeatures.__call__` bit-for-bit.
///
/// - `valid_frames = audio.len() / cfg.hop_length`
/// - Preemphasis (`cfg.preemphasis`) is applied **before** STFT zero padding,
///   with out-of-bounds positions `(pos < 0 || pos >= total_samples)` zeroed.
/// - `window` may have length `cfg.win_length` (center-padded into `cfg.n_fft`)
///   or already be padded to `cfg.n_fft`.
/// - `fb` has row-major shape `[cfg.feature_size, cfg.n_fft / 2 + 1]`.
pub fn compute_mel_features(
    audio: &[f32],
    cfg: &MelConfig,
    window: &[f32],
    fb: &[f32],
) -> (Vec<f32>, usize) {
    let valid_frames = audio.len() / cfg.hop_length;
    if valid_frames == 0 {
        return (Vec::new(), 0);
    }
    let feats = compute_mel_features_range(
        audio,
        cfg,
        window,
        fb,
        0,
        valid_frames,
        0,
        audio.len(),
    );
    (feats, valid_frames)
}

/// Compute global log-mel frames `[start_frame, start_frame + count)` from a
/// full waveform or retained streaming suffix, returning row-major
/// `[cfg.feature_size, count]`.
#[allow(clippy::too_many_arguments)]
pub fn compute_mel_features_range(
    audio: &[f32],
    cfg: &MelConfig,
    window: &[f32],
    fb: &[f32],
    start_frame: usize,
    count: usize,
    sample_offset: usize,
    total_samples: usize,
) -> Vec<f32> {
    let n_mels = cfg.feature_size;
    let n_fft = cfg.n_fft;
    let n_bins = n_fft / 2 + 1;
    assert_eq!(
        fb.len(),
        n_mels * n_bins,
        "mel filterbank must have shape [{n_mels}, {n_bins}]"
    );
    if count == 0 {
        return Vec::new();
    }

    let padded_window = if window.len() == n_fft {
        window.to_vec()
    } else if window.len() == cfg.win_length {
        let mut buf = vec![0.0f32; n_fft];
        let left_pad = (n_fft - cfg.win_length) / 2;
        buf[left_pad..left_pad + cfg.win_length].copy_from_slice(window);
        buf
    } else {
        panic!(
            "window length ({}) must equal win_length ({}) or n_fft ({n_fft})",
            window.len(),
            cfg.win_length
        );
    };

    let valid_frames = total_samples / cfg.hop_length;
    let half_fft = (n_fft / 2) as isize;
    let total_i = total_samples as isize;
    let offset_i = sample_offset as isize;
    let audio_len = audio.len();
    let preemph = cfg.preemphasis;

    let plan = Radix2Fft::new(n_fft);
    let mut frame = vec![0.0f32; n_fft];
    let mut re = vec![0.0f64; n_fft];
    let mut im = vec![0.0f64; n_fft];
    let mut power = vec![0.0f32; n_bins];
    let mut out = vec![0.0f32; n_mels * count];

    let gather = |pos: isize| -> f32 {
        if pos < 0 || pos >= total_i || audio_len == 0 {
            return 0.0;
        }
        let local = (pos - offset_i).clamp(0, (audio_len - 1) as isize) as usize;
        audio[local]
    };

    for t in 0..count {
        let frame_id = start_frame + t;
        if frame_id >= valid_frames {
            continue;
        }
        let base_pos = (frame_id * cfg.hop_length) as isize - half_fft;
        for (i, dst) in frame.iter_mut().enumerate() {
            let pos = base_pos + i as isize;
            if pos < 0 || pos >= total_i {
                *dst = 0.0;
            } else {
                let sample = gather(pos) - preemph * gather(pos - 1);
                *dst = sample * padded_window[i];
            }
        }
        plan.rfft_power_into(&frame, &mut re, &mut im, &mut power);
        for m in 0..n_mels {
            let fb_row = &fb[m * n_bins..(m + 1) * n_bins];
            let mut dot = 0.0f32;
            for (&p, &w) in power.iter().zip(fb_row.iter()) {
                dot += p * w;
            }
            out[m * count + t] = (dot + LOG_ZERO_GUARD).ln();
        }
    }

    out
}

/// NeMo per-feature normalization using reference-shifted mean and sample
/// standard deviation (`div max(1, n_frames - 1)`, `sqrt(var) + 1e-5`).
///
/// Input and output are row-major `[n_mels, n_frames]`.
pub fn normalize_features(features: &[f32], n_mels: usize, n_frames: usize) -> Vec<f32> {
    assert_eq!(
        features.len(),
        n_mels * n_frames,
        "features length ({}) must equal n_mels * n_frames ({})",
        features.len(),
        n_mels * n_frames
    );
    if n_frames == 0 || n_mels == 0 {
        return Vec::new();
    }
    let denom = (n_frames.saturating_sub(1)).max(1) as f64;
    let inv_n = 1.0 / n_frames as f64;
    let mut out = vec![0.0f32; features.len()];
    for m in 0..n_mels {
        let row = &features[m * n_frames..(m + 1) * n_frames];
        let reference = row[0] as f64;
        let diff_sum: f64 = row.iter().map(|&v| v as f64 - reference).sum();
        let mean = reference + diff_sum * inv_n;
        let var_sum: f64 = row
            .iter()
            .map(|&v| {
                let c = v as f64 - mean;
                c * c
            })
            .sum();
        let inv_std = 1.0 / ((var_sum / denom).sqrt() + NORM_EPS as f64);
        let dst = &mut out[m * n_frames..(m + 1) * n_frames];
        for (o, &v) in dst.iter_mut().zip(row.iter()) {
            *o = ((v as f64 - mean) * inv_std) as f32;
        }
    }
    out
}

/// Build the sinusoidal speaker-fusion kernel `[num_speakers, d_model]`
/// matching `ParallelExpertEncoder._diar_kernel`.
pub fn build_diarization_sinusoidal_kernel(num_speakers: usize, d_model: usize) -> Vec<f32> {
    assert!(
        d_model.is_multiple_of(2),
        "d_model must be even for sinusoidal speaker kernel (got {d_model})"
    );
    let half = d_model / 2;
    let scale = -(10_000.0f64.ln()) / (d_model as f64);
    let freqs: Vec<f64> = (0..half).map(|i| ((2 * i) as f64 * scale).exp()).collect();
    let mut kernel = vec![0.0f32; num_speakers * d_model];
    for s in 0..num_speakers {
        let pos = s as f64;
        let row = &mut kernel[s * d_model..(s + 1) * d_model];
        for (i, &freq) in freqs.iter().enumerate() {
            let angle = pos * freq;
            row[2 * i] = angle.sin() as f32;
            row[2 * i + 1] = angle.cos() as f32;
        }
    }
    kernel
}

#[cfg(test)]
mod tests {
    use super::*;

    fn make_wav_pcm16(samples: &[i16], channels: u16, sample_rate: u32) -> Vec<u8> {
        let data_len = (samples.len() * 2) as u32;
        let byte_rate = sample_rate * channels as u32 * 2;
        let block_align = channels * 2;
        let mut buf = Vec::with_capacity(44 + data_len as usize);
        buf.extend_from_slice(b"RIFF");
        buf.extend_from_slice(&(36 + data_len).to_le_bytes());
        buf.extend_from_slice(b"WAVE");
        buf.extend_from_slice(b"fmt ");
        buf.extend_from_slice(&16u32.to_le_bytes());
        buf.extend_from_slice(&1u16.to_le_bytes());
        buf.extend_from_slice(&channels.to_le_bytes());
        buf.extend_from_slice(&sample_rate.to_le_bytes());
        buf.extend_from_slice(&byte_rate.to_le_bytes());
        buf.extend_from_slice(&block_align.to_le_bytes());
        buf.extend_from_slice(&16u16.to_le_bytes());
        buf.extend_from_slice(b"data");
        buf.extend_from_slice(&data_len.to_le_bytes());
        for &s in samples {
            buf.extend_from_slice(&s.to_le_bytes());
        }
        buf
    }

    #[test]
    fn decodes_mono_and_stereo_wav_and_resamples() {
        let mono_i16: Vec<i16> = (0..1600)
            .map(|i| ((2.0 * PI * 440.0 * i as f64 / 16000.0).sin() * 16000.0) as i16)
            .collect();
        let wav = make_wav_pcm16(&mono_i16, 1, 16_000);
        let decoded = decode_audio_to_mono_16k(&wav, Some("tone.wav"), 16_000).unwrap();
        assert_eq!(decoded.len(), 1600);
        for (&got, &src) in decoded.iter().zip(mono_i16.iter()) {
            assert!((got - src as f32 / 32768.0).abs() < 1e-6);
        }

        // Stereo mixdown: left = +0.5, right = -0.25 -> mean = +0.125.
        let mut stereo = Vec::new();
        for _ in 0..800 {
            stereo.push(16_384i16);
            stereo.push(-8_192i16);
        }
        let wav_st = make_wav_pcm16(&stereo, 2, 16_000);
        let mix = decode_audio_to_mono_16k(&wav_st, Some("stereo.wav"), 16_000).unwrap();
        assert_eq!(mix.len(), 800);
        assert!((mix[10] - 0.125).abs() < 1e-6);

        // Resample 32 kHz sine -> 16 kHz.
        let hi: Vec<i16> = (0..3200)
            .map(|i| ((2.0 * PI * 440.0 * i as f64 / 32000.0).sin() * 16000.0) as i16)
            .collect();
        let wav_hi = make_wav_pcm16(&hi, 1, 32_000);
        let resampled = decode_audio_to_mono_16k(&wav_hi, None, 16_000).unwrap();
        assert_eq!(resampled.len(), 1600);
        let mut max_err = 0.0f32;
        for (i, &v) in resampled.iter().enumerate().take(1500).skip(100) {
            let expected = (2.0 * PI * 440.0 * i as f64 / 16000.0).sin() as f32 * (16000.0 / 32768.0);
            max_err = max_err.max((v - expected).abs());
        }
        assert!(max_err < 1e-2, "resample max_err={max_err}");
    }

    #[test]
    fn radix2_fft_matches_dft_reference() {
        let n = 64;
        let frame: Vec<f32> = (0..n)
            .map(|i| {
                let t = i as f64 / n as f64;
                ((2.0 * PI * 5.0 * t).sin() + 0.35 * (2.0 * PI * 13.0 * t).cos() + 0.1) as f32
            })
            .collect();
        let got = rfft_power(&frame, n);
        assert_eq!(got.len(), n / 2 + 1);
        for (k, &power) in got.iter().enumerate() {
            let mut re = 0.0f64;
            let mut im = 0.0f64;
            for (t, &x) in frame.iter().enumerate() {
                let ang = -2.0 * PI * (k as f64) * (t as f64) / (n as f64);
                re += x as f64 * ang.cos();
                im += x as f64 * ang.sin();
            }
            let expected = (re * re + im * im) as f32;
            let tol = 1e-5 * expected.max(1.0);
            assert!(
                (power - expected).abs() < tol,
                "bin {k}: got {power}, expected {expected}"
            );
        }
    }

    #[test]
    fn mel_features_and_normalization_on_sine() {
        let cfg = MelConfig::default();
        let sr = cfg.sampling_rate as f64;
        let audio: Vec<f32> = (0..16_000)
            .map(|i| (2.0 * PI * 1000.0 * i as f64 / sr).sin() as f32 * 0.5)
            .collect();
        let window = hanning_periodic(cfg.win_length);
        let fb = slaney_mel_filterbank(cfg.sampling_rate, cfg.n_fft, cfg.feature_size);
        let (feats, n_frames) = compute_mel_features(&audio, &cfg, &window, &fb);
        assert_eq!(n_frames, 100);
        assert_eq!(feats.len(), cfg.feature_size * n_frames);
        assert!(feats.iter().all(|v| v.is_finite()));

        // A 1 kHz tone should peak strongly around the middle mel bins (~30..50).
        let mean_energy: Vec<f32> = (0..cfg.feature_size)
            .map(|m| {
                let row = &feats[m * n_frames..(m + 1) * n_frames];
                row.iter().sum::<f32>() / n_frames as f32
            })
            .collect();
        let peak_bin = mean_energy
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .unwrap()
            .0;
        assert!(
            (25..=55).contains(&peak_bin),
            "unexpected 1kHz peak mel bin {peak_bin}"
        );

        let norm = normalize_features(&feats, cfg.feature_size, n_frames);
        assert_eq!(norm.len(), feats.len());
        // Peak bin row should have ~0 mean and ~1 sample std.
        let row = &norm[peak_bin * n_frames..(peak_bin + 1) * n_frames];
        let mean: f64 = row.iter().map(|&v| v as f64).sum::<f64>() / n_frames as f64;
        let var: f64 = row.iter().map(|&v| (v as f64 - mean).powi(2)).sum::<f64>()
            / (n_frames - 1) as f64;
        assert!(mean.abs() < 1e-5, "mean={mean}");
        assert!((var.sqrt() - 1.0).abs() < 1e-3, "std={}", var.sqrt());
    }

    #[test]
    fn diarization_sinusoidal_kernel_matches_formula() {
        let k = build_diarization_sinusoidal_kernel(8, 512);
        assert_eq!(k.len(), 8 * 512);
        // Speaker 0 -> [sin(0), cos(0), ...] = [0, 1, 0, 1, ...]
        assert!((k[0] - 0.0).abs() < 1e-6);
        assert!((k[1] - 1.0).abs() < 1e-6);
        assert!((k[510] - 0.0).abs() < 1e-6);
        assert!((k[511] - 1.0).abs() < 1e-6);
        // Speaker 1, first pair (freq = 1.0) -> [sin(1), cos(1)]
        assert!((k[512] - 1.0f32.sin()).abs() < 1e-6);
        assert!((k[513] - 1.0f32.cos()).abs() < 1e-6);
    }
}
