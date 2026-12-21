//! NVIDIA Nemotron-3.5-Transcribe-30B-A4B-NVFP4 native Rust + Metal 4 implementation.

pub mod audio;
pub mod config;
pub mod kernels;
pub mod model;
pub mod perception;
pub mod runner;
pub mod sortformer_aosc;
pub mod timestamps;

pub use config::{is_nemotron_transcribe_dir, NemotronTranscribeConfig};
pub use runner::{
    NemotronTranscribeRunner, TranscribeOptions, TranscribeOutput, TranscribeSegment,
    TranscribeTask, TranscribeWord,
};
