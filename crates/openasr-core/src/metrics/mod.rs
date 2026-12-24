//! Shared measurement utilities for the performance regression harness.
//!
//! These are first-class core utilities (WER/CER + peak-RSS), reusable beyond
//! the harness and kept dependency-free.

pub mod peak_rss;
// Phase 1: VRAM helpers are exercised only by the ignored longform probe
// and the family solver; keep the full surface dormant until Phase 2.
#[allow(dead_code)]
pub mod vram;
pub mod wer;

pub use peak_rss::{
    ProcessMemorySnapshot, current_rss_bytes, peak_rss_bytes, process_memory_snapshot,
};
// VramPeakSampler/hip_vram_used_bytes are exercised only by the ignored
// longform probe (test builds); allow the non-test build to re-export them.
#[allow(unused_imports)]
pub use vram::{VramPeakSampler, gtt_memory_bytes, hip_vram_used_bytes};
pub use wer::{WerCounts, cer_counts, normalize_text, wer, wer_counts, word_prefix_error_rate};
