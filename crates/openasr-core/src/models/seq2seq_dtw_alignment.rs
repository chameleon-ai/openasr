//! Shared helpers for per-token word-timestamp folding.

/// Whether a decoded token's text carries speech (as opposed to punctuation
/// or whitespace only). Used by the shared word-timestamp fold to decide
/// whether a token piece anchors a word.
pub(crate) fn token_text_carries_speech(text: &str) -> bool {
    text.chars().any(|ch| ch.is_alphanumeric())
}
