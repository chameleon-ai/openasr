//! Host-side Cohere v2 tokenizer primitives.
//!
//! The alignment head uses a sparse, id-indexed BPE vocabulary: empty slots
//! are unused CTC classes and the final `▁` class is the blank.  The decoder
//! uses a separate dense SentencePiece-BPE vocabulary.  Keeping the two tables
//! separate is essential: CTC labels are class ids, while display text is
//! produced by the decoder's Metaspace/byte-fallback decoder.
//!
//! This module implements the fixed normalizer and BPE rules used by the
//! published Cohere checkpoints.  It does not load or execute a tokenizer
//! dependency and never panics on malformed metadata or text.

use std::cmp::Ordering;
use std::collections::{BTreeMap, BTreeSet, BinaryHeap};

use crate::arch::hparams::{
    COHERE_V2_ALIGNMENT_TOKENIZER_MERGES_KEY, COHERE_V2_ALIGNMENT_TOKENIZER_TOKENS_KEY,
};
use crate::ggml_runtime::GgufMetadata;
use crate::models::oasr_metadata::{TOKENIZER_GGML_MERGES_KEY, TOKENIZER_GGML_TOKENS_KEY};
use unicode_casefold::UnicodeCaseFold;
use unicode_general_category::{GeneralCategory, get_general_category};
use unicode_normalization::UnicodeNormalization;

pub(super) const WORD_START: char = '\u{2581}';
pub(super) const WORD_START_TOKEN: &str = "▁";
const UNKNOWN_TOKEN: &str = "<unk>";
const MAX_TOKENS: usize = 1_048_576;
const MAX_MERGES: usize = 2_000_000;

#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) enum CohereV2TokenizerError {
    MissingMetadata(&'static str),
    InvalidMetadata(String),
    InvalidToken(String),
}

impl std::fmt::Display for CohereV2TokenizerError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::MissingMetadata(key) => write!(f, "missing Cohere v2 tokenizer metadata '{key}'"),
            Self::InvalidMetadata(reason) => {
                write!(f, "invalid Cohere v2 tokenizer metadata: {reason}")
            }
            Self::InvalidToken(reason) => write!(f, "Cohere v2 tokenizer error: {reason}"),
        }
    }
}

impl std::error::Error for CohereV2TokenizerError {}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) struct CohereV2Merge {
    pub left: String,
    pub right: String,
    pub output: String,
    pub rank: usize,
}

#[derive(Debug, Clone)]
struct BpeTable {
    tokens: Vec<String>,
    token_to_id: BTreeMap<String, u32>,
    merges: Vec<CohereV2Merge>,
    merge_rank: BTreeMap<(u32, u32), (usize, u32)>,
    unknown_id: Option<u32>,
    sparse: bool,
}

impl BpeTable {
    fn new(
        tokens: Vec<String>,
        merge_strings: &[String],
        sparse: bool,
    ) -> Result<Self, CohereV2TokenizerError> {
        if tokens.is_empty() || tokens.len() > MAX_TOKENS {
            return Err(CohereV2TokenizerError::InvalidMetadata(format!(
                "token count {} is outside 1..={MAX_TOKENS}",
                tokens.len()
            )));
        }
        if merge_strings.len() > MAX_MERGES {
            return Err(CohereV2TokenizerError::InvalidMetadata(format!(
                "merge count {} exceeds {MAX_MERGES}",
                merge_strings.len()
            )));
        }
        let mut token_to_id = BTreeMap::new();
        for (index, token) in tokens.iter().enumerate() {
            if sparse && token.is_empty() {
                continue;
            }
            if token.is_empty() {
                return Err(CohereV2TokenizerError::InvalidMetadata(
                    "dense tokenizer vocabulary contains an empty token".to_string(),
                ));
            }
            if token_to_id.insert(token.clone(), index as u32).is_some() {
                return Err(CohereV2TokenizerError::InvalidMetadata(format!(
                    "duplicate token {token:?} at id {index}"
                )));
            }
        }
        let unknown_id = token_to_id.get(UNKNOWN_TOKEN).copied();
        let mut merges = Vec::with_capacity(merge_strings.len());
        let mut seen = BTreeSet::new();
        for (rank, merge) in merge_strings.iter().enumerate() {
            let mut parts = merge.split(' ');
            let (Some(left), Some(right), None) = (parts.next(), parts.next(), parts.next()) else {
                return Err(CohereV2TokenizerError::InvalidMetadata(format!(
                    "merge {rank} must contain exactly two nonempty pieces"
                )));
            };
            if left.is_empty() || right.is_empty() {
                return Err(CohereV2TokenizerError::InvalidMetadata(format!(
                    "merge {rank} contains an empty piece"
                )));
            }
            let left_id = *token_to_id.get(left).ok_or_else(|| {
                CohereV2TokenizerError::InvalidMetadata(format!(
                    "merge {rank} left piece {left:?} is not in vocab"
                ))
            })?;
            let right_id = *token_to_id.get(right).ok_or_else(|| {
                CohereV2TokenizerError::InvalidMetadata(format!(
                    "merge {rank} right piece {right:?} is not in vocab"
                ))
            })?;
            let output = format!("{left}{right}");
            let _output_id = *token_to_id.get(&output).ok_or_else(|| {
                CohereV2TokenizerError::InvalidMetadata(format!(
                    "merge {rank} output {output:?} is not in vocab"
                ))
            })?;
            if !seen.insert((left_id, right_id)) {
                return Err(CohereV2TokenizerError::InvalidMetadata(format!(
                    "duplicate merge {left:?} {right:?} at rank {rank}"
                )));
            }
            merges.push(CohereV2Merge {
                left: left.to_string(),
                right: right.to_string(),
                output,
                rank,
            });
        }
        let mut merge_rank = BTreeMap::new();
        for merge in &merges {
            let left = token_to_id[merge.left.as_str()];
            let right = token_to_id[merge.right.as_str()];
            let output = token_to_id[merge.output.as_str()];
            merge_rank.insert((left, right), (merge.rank, output));
        }
        Ok(Self {
            tokens,
            token_to_id,
            merges,
            merge_rank,
            unknown_id,
            sparse,
        })
    }

    fn token(&self, id: u32) -> Option<&str> {
        usize::try_from(id)
            .ok()
            .and_then(|index| self.tokens.get(index))
            .map(String::as_str)
            .filter(|token| !token.is_empty())
    }

    fn token_id(&self, token: &str) -> Option<u32> {
        self.token_to_id.get(token).copied()
    }

    fn encode(&self, text: &str) -> Result<Vec<u32>, CohereV2TokenizerError> {
        if text.is_empty() {
            return Ok(Vec::new());
        }
        let mut symbols = Vec::<Symbol>::new();
        let mut pending_unknown: Option<(u32, usize)> = None;
        let push =
            |symbols: &mut Vec<Symbol>, pending: &mut Option<(u32, usize)>, id: u32, len: usize| {
                if let Some((unknown, unknown_len)) = pending.take() {
                    symbols.push(Symbol::new(unknown, unknown_len));
                }
                symbols.push(Symbol::new(id, len));
            };
        for ch in text.chars() {
            let mut buffer = [0u8; 4];
            let piece = ch.encode_utf8(&mut buffer);
            if let Some(&id) = self.token_to_id.get(piece) {
                push(&mut symbols, &mut pending_unknown, id, piece.len());
                continue;
            }
            let mut fallback = Vec::with_capacity(piece.len());
            let mut complete = true;
            for &byte in piece.as_bytes() {
                let spelling = format!("<0x{byte:02X}>");
                let Some(&id) = self.token_to_id.get(&spelling) else {
                    complete = false;
                    break;
                };
                fallback.push((id, 1usize));
            }
            if complete {
                if let Some((unknown, unknown_len)) = pending_unknown.take() {
                    symbols.push(Symbol::new(unknown, unknown_len));
                }
                symbols.extend(fallback.into_iter().map(|(id, len)| Symbol::new(id, len)));
                continue;
            }
            let Some(&unknown) = self.unknown_id.as_ref() else {
                return Err(CohereV2TokenizerError::InvalidToken(format!(
                    "character {ch:?} has no vocabulary entry, byte fallback, or <unk> token"
                )));
            };
            // fuse_unk=true: adjacent unknown characters become one token.
            // The length is bytes, matching the reference Word offsets.
            pending_unknown = Some(match pending_unknown {
                Some((id, len)) => (id, len + piece.len()),
                None => (unknown, piece.len()),
            });
        }
        if let Some((unknown, len)) = pending_unknown {
            symbols.push(Symbol::new(unknown, len));
        }
        merge_symbols(&self.merge_rank, symbols)
    }

    fn decode(&self, ids: &[u32]) -> Result<String, CohereV2TokenizerError> {
        let mut pieces = Vec::<String>::new();
        let mut bytes = Vec::<u8>::new();
        let flush = |pieces: &mut Vec<String>, bytes: &mut Vec<u8>| {
            if bytes.is_empty() {
                return;
            }
            match std::str::from_utf8(bytes) {
                Ok(text) => pieces.push(text.to_string()),
                Err(_) => pieces.extend(std::iter::repeat_n("\u{fffd}".to_string(), bytes.len())),
            }
            bytes.clear();
        };
        for &id in ids {
            let token = self.token(id).ok_or_else(|| {
                CohereV2TokenizerError::InvalidToken(format!("id {id} is unused or out of range"))
            })?;
            if let Some(byte) = parse_byte_fallback(token) {
                bytes.push(byte);
                continue;
            }
            flush(&mut pieces, &mut bytes);
            // The decoder sequence drops bracketed special/structural pieces.
            if token.len() >= 2 && token.starts_with('<') && token.ends_with('>') {
                continue;
            }
            pieces.push(token.replace(WORD_START, " "));
        }
        flush(&mut pieces, &mut bytes);
        let mut text = pieces.concat();
        if text.starts_with(' ') {
            text.remove(0);
        }
        Ok(text)
    }
}

#[derive(Debug, Clone, Copy)]
struct Symbol {
    id: u32,
    prev: isize,
    next: isize,
    len: usize,
}

impl Symbol {
    fn new(id: u32, len: usize) -> Self {
        Self {
            id,
            prev: -1,
            next: -1,
            len,
        }
    }
}

#[derive(Debug, Clone, Copy, Eq, PartialEq)]
struct PendingMerge {
    rank: usize,
    position: usize,
    output: u32,
}

impl Ord for PendingMerge {
    fn cmp(&self, other: &Self) -> Ordering {
        // BinaryHeap is a max heap; reverse rank and position to get the
        // reference's (lowest rank, lowest position) ordering.
        other
            .rank
            .cmp(&self.rank)
            .then_with(|| other.position.cmp(&self.position))
    }
}

impl PartialOrd for PendingMerge {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

fn merge_symbols(
    merge_rank: &BTreeMap<(u32, u32), (usize, u32)>,
    mut symbols: Vec<Symbol>,
) -> Result<Vec<u32>, CohereV2TokenizerError> {
    for index in 0..symbols.len() {
        let (prev, next) = if index == 0 {
            (-1, index as isize + 1)
        } else if index + 1 == symbols.len() {
            (index as isize - 1, -1)
        } else {
            (index as isize - 1, index as isize + 1)
        };
        symbols[index].prev = prev;
        symbols[index].next = next;
    }
    let mut queue = BinaryHeap::new();
    for (position, pair) in symbols.windows(2).enumerate() {
        if let Some(&(rank, output)) = merge_rank.get(&(pair[0].id, pair[1].id)) {
            queue.push(PendingMerge {
                rank,
                position,
                output,
            });
        }
    }
    while let Some(top) = queue.pop() {
        let Some(current) = symbols.get(top.position) else {
            continue;
        };
        if current.len == 0 || current.next < 0 {
            continue;
        }
        let next_position = current.next as usize;
        let Some(right) = symbols.get(next_position).copied() else {
            continue;
        };
        if merge_rank.get(&(current.id, right.id)) != Some(&(top.rank, top.output)) {
            continue;
        }
        let old_next = right.next;
        symbols[top.position].id = top.output;
        symbols[top.position].len += right.len;
        symbols[top.position].next = old_next;
        symbols[next_position].len = 0;
        if old_next >= 0 {
            if let Some(after) = symbols.get_mut(old_next as usize) {
                after.prev = top.position as isize;
            }
        }
        let current = symbols[top.position];
        if current.prev >= 0 {
            let previous = current.prev as usize;
            if let Some(&(rank, output)) = merge_rank.get(&(symbols[previous].id, current.id)) {
                queue.push(PendingMerge {
                    rank,
                    position: previous,
                    output,
                });
            }
        }
        if current.next >= 0 {
            let next = current.next as usize;
            if let Some(&(rank, output)) = merge_rank.get(&(current.id, symbols[next].id)) {
                queue.push(PendingMerge {
                    rank,
                    position: top.position,
                    output,
                });
            }
        }
    }
    Ok(symbols
        .into_iter()
        .filter(|symbol| symbol.len != 0)
        .map(|symbol| symbol.id)
        .collect())
}

fn parse_byte_fallback(token: &str) -> Option<u8> {
    if token.len() != 6 || !token.starts_with("<0x") || !token.ends_with('>') {
        return None;
    }
    u8::from_str_radix(&token[3..5], 16).ok()
}

/// Dense decoder tokenizer with SentencePiece-BPE and byte fallback.
#[derive(Debug, Clone)]
pub(super) struct CohereV2DecoderTokenizer {
    table: BpeTable,
}

impl CohereV2DecoderTokenizer {
    pub(super) fn from_gguf_metadata(
        metadata: &GgufMetadata,
    ) -> Result<Self, CohereV2TokenizerError> {
        let tokens = metadata
            .get_string_array(TOKENIZER_GGML_TOKENS_KEY)
            .ok_or(CohereV2TokenizerError::MissingMetadata(
                TOKENIZER_GGML_TOKENS_KEY,
            ))?
            .to_vec();
        let merges = metadata
            .get_string_array(TOKENIZER_GGML_MERGES_KEY)
            .ok_or(CohereV2TokenizerError::MissingMetadata(
                TOKENIZER_GGML_MERGES_KEY,
            ))?
            .to_vec();
        Self::from_tables(tokens, &merges)
    }

    pub(super) fn from_tables(
        tokens: Vec<String>,
        merges: &[String],
    ) -> Result<Self, CohereV2TokenizerError> {
        Ok(Self {
            table: BpeTable::new(tokens, merges, false)?,
        })
    }

    pub(super) fn token_id(&self, token: &str) -> Option<u32> {
        self.table.token_id(token)
    }

    pub(super) fn token(&self, id: u32) -> Option<&str> {
        self.table.token(id)
    }

    /// Encode normalized decoder text.  No pretokenizer is applied here: the
    /// normalizer has already inserted `▁`, and BPE is allowed to merge across
    /// word boundaries just as it does in the checkpoint model.
    pub(super) fn encode_normalized(
        &self,
        normalized: &str,
    ) -> Result<Vec<u32>, CohereV2TokenizerError> {
        self.table.encode(normalized)
    }

    /// Decode with Replace(▁→space), ByteFallback, Fuse, Strip(start=1).
    pub(super) fn decode_ids(&self, ids: &[u32]) -> Result<String, CohereV2TokenizerError> {
        self.table.decode(ids)
    }

    /// Display a single decoder token/piece.  `convert_tokens_to_string` in
    /// the processor does not drop bracketed structural tokens, so this keeps
    /// them and only applies Metaspace and byte-fallback decoding.
    pub(super) fn decode_piece(&self, piece: &str) -> String {
        decode_piece_display(piece)
    }
}

/// Sparse CTC tokenizer with exact class ids and a final blank class.
#[derive(Debug, Clone)]
pub(super) struct CohereV2AlignmentTokenizer {
    table: BpeTable,
    blank_id: u32,
}

impl CohereV2AlignmentTokenizer {
    pub(super) fn from_gguf_metadata(
        metadata: &GgufMetadata,
    ) -> Result<Self, CohereV2TokenizerError> {
        let tokens = metadata
            .get_string_array(COHERE_V2_ALIGNMENT_TOKENIZER_TOKENS_KEY)
            .ok_or(CohereV2TokenizerError::MissingMetadata(
                COHERE_V2_ALIGNMENT_TOKENIZER_TOKENS_KEY,
            ))?
            .to_vec();
        let merges = metadata
            .get_string_array(COHERE_V2_ALIGNMENT_TOKENIZER_MERGES_KEY)
            .ok_or(CohereV2TokenizerError::MissingMetadata(
                COHERE_V2_ALIGNMENT_TOKENIZER_MERGES_KEY,
            ))?
            .to_vec();
        Self::from_sparse_tables(tokens, &merges)
    }

    pub(super) fn from_sparse_tables(
        tokens: Vec<String>,
        merges: &[String],
    ) -> Result<Self, CohereV2TokenizerError> {
        if tokens.last().map(String::as_str) != Some(WORD_START_TOKEN) {
            return Err(CohereV2TokenizerError::InvalidMetadata(
                "the final alignment class must be '▁'".to_string(),
            ));
        }
        let blank_id = u32::try_from(tokens.len() - 1).map_err(|_| {
            CohereV2TokenizerError::InvalidMetadata("blank id exceeds u32".to_string())
        })?;
        Ok(Self {
            table: BpeTable::new(tokens, merges, true)?,
            blank_id,
        })
    }

    pub(super) fn blank_id(&self) -> u32 {
        self.blank_id
    }

    pub(super) fn vocab_len(&self) -> usize {
        self.table.tokens.len()
    }

    pub(super) fn token(&self, id: u32) -> Option<&str> {
        self.table.token(id)
    }

    pub(super) fn token_id(&self, token: &str) -> Option<u32> {
        self.table.token_id(token)
    }

    pub(super) fn merges(&self) -> &[CohereV2Merge] {
        &self.table.merges
    }

    pub(super) fn encode_unit(&self, unit: &str) -> Result<Vec<u32>, CohereV2TokenizerError> {
        self.table.encode(unit)
    }

    pub(super) fn encode_normalized(
        &self,
        normalized: &str,
    ) -> Result<Vec<u32>, CohereV2TokenizerError> {
        self.table.encode(normalized)
    }

    pub(super) fn labels_without_blank(&self, ids: &[u32]) -> Vec<u32> {
        ids.iter()
            .copied()
            .filter(|&id| id != self.blank_id)
            .collect()
    }

    pub(super) fn decode_ids(&self, ids: &[u32]) -> Result<String, CohereV2TokenizerError> {
        self.table.decode(ids)
    }
}

pub(super) fn decode_piece_display(piece: &str) -> String {
    let mut output = String::new();
    let mut bytes = Vec::new();
    let flush = |output: &mut String, bytes: &mut Vec<u8>| {
        if bytes.is_empty() {
            return;
        }
        match std::str::from_utf8(bytes) {
            Ok(text) => output.push_str(text),
            Err(_) => output.extend(std::iter::repeat_n('\u{fffd}', bytes.len())),
        }
        bytes.clear();
    };
    let mut rest = piece;
    while !rest.is_empty() {
        if let Some(start) = rest.find("<0x") {
            output.push_str(&rest[..start].replace(WORD_START, " "));
            let after = &rest[start..];
            if after.len() >= 6 {
                if let Ok(byte) = u8::from_str_radix(&after[3..5], 16) {
                    bytes.push(byte);
                    rest = &after[6..];
                    continue;
                }
            }
            output.push('<');
            rest = &after[1..];
        } else {
            output.push_str(&rest.replace(WORD_START, " "));
            break;
        }
    }
    flush(&mut output, &mut bytes);
    if output.starts_with(' ') {
        output.remove(0);
    }
    output
}

/// Split normalized text using Metaspace's `MergedWithNext` behavior.
pub(super) fn metaspace_units(normalized: &str) -> Vec<String> {
    let replaced = normalized.replace(' ', WORD_START_TOKEN);
    let mut units = Vec::new();
    let mut current = String::new();
    for ch in replaced.chars() {
        if ch == WORD_START && !current.is_empty() {
            units.push(std::mem::take(&mut current));
        }
        current.push(ch);
    }
    if !current.is_empty() {
        units.push(current);
    }
    units
}

/// NFKC followed by full, non-Turkic Unicode case folding.  This is used for
/// CTC targets, not for display text.
pub(super) fn nfkc_casefold(text: &str) -> String {
    text.nfkc().case_fold().collect()
}

/// The alignment tokenizer's fixed normalizer sequence.
///
/// The first three Replace operations implement whitespace collapsing, Arabic
/// decimal separators, and removal of control/punctuation/symbol characters
/// except decimal points between numbers.  Strip removes edge whitespace.
/// Precompiled is the checkpoint's SentencePiece `nmt_nfkc` map; its non-NFKC
/// exceptions are applied explicitly below.  Prepend and the final Replace
/// produce exactly one leading `▁` and markers for remaining spaces.
pub(super) fn alignment_normalize(text: &str) -> String {
    let mut whitespace = String::with_capacity(text.len());
    let mut in_whitespace = false;
    for ch in text.chars() {
        if ch.is_whitespace() || ('\u{1c}'..='\u{1f}').contains(&ch) {
            if !in_whitespace {
                whitespace.push(' ');
                in_whitespace = true;
            }
        } else {
            whitespace.push(ch);
            in_whitespace = false;
        }
    }
    let chars: Vec<char> = whitespace.chars().collect();
    let mut decimal = String::with_capacity(whitespace.len());
    for (index, &ch) in chars.iter().enumerate() {
        if ch == '\u{066b}'
            && index > 0
            && index + 1 < chars.len()
            && is_number(chars[index - 1])
            && is_number(chars[index + 1])
        {
            decimal.push('.');
        } else {
            decimal.push(ch);
        }
    }
    let chars: Vec<char> = decimal.chars().collect();
    let mut filtered = String::with_capacity(decimal.len());
    for (index, &ch) in chars.iter().enumerate() {
        let category = get_general_category(ch);
        let forbidden = is_forbidden_alignment_category(category);
        let decimal_period = ch == '.'
            && index > 0
            && index + 1 < chars.len()
            && is_number(chars[index - 1])
            && is_number(chars[index + 1]);
        if (!forbidden || decimal_period) && (ch != '.' || decimal_period) {
            filtered.push(ch);
        }
    }
    let trimmed = filtered.trim();
    if trimmed.is_empty() {
        return String::new();
    }
    let nmt = sentencepiece_nmt_nfkc(trimmed);
    // Do not collapse spaces here: removing forbidden characters above can
    // leave adjacent spaces (e.g. "c++ & rust" -> "c  rust"), and the
    // checkpoint's final Replace turns each space into its own `▁`.
    let collapsed = nmt.trim_matches(' ');
    if collapsed.is_empty() {
        return String::new();
    }
    let mut output = String::with_capacity(collapsed.len() + WORD_START_TOKEN.len());
    output.push(WORD_START);
    output.push_str(&collapsed.replace(' ', WORD_START_TOKEN));
    output
}

fn is_forbidden_alignment_category(category: GeneralCategory) -> bool {
    matches!(
        category,
        GeneralCategory::Control
            | GeneralCategory::Format
            | GeneralCategory::PrivateUse
            | GeneralCategory::Surrogate
            | GeneralCategory::Unassigned
            | GeneralCategory::ClosePunctuation
            | GeneralCategory::ConnectorPunctuation
            | GeneralCategory::CurrencySymbol
            | GeneralCategory::DashPunctuation
            | GeneralCategory::FinalPunctuation
            | GeneralCategory::InitialPunctuation
            | GeneralCategory::MathSymbol
            | GeneralCategory::ModifierSymbol
            | GeneralCategory::OpenPunctuation
            | GeneralCategory::OtherPunctuation
            | GeneralCategory::OtherSymbol
            | GeneralCategory::ParagraphSeparator
    )
}

pub(super) fn sentencepiece_nmt_nfkc_for_decoder(text: &str) -> String {
    sentencepiece_nmt_nfkc(text)
}

fn sentencepiece_nmt_nfkc(text: &str) -> String {
    let mut output = String::with_capacity(text.len());
    for ch in text.chars() {
        // The first Replace already collapsed whitespace, but the precompiled
        // map also maps U+2581 to a space.  U+A7F1 is dropped by the published
        // precompiled map (shortest-prefix match), leaving combining marks.
        match ch {
            '\t' | '\n' | '\u{000c}' | '\r' | '\u{061c}' | '\u{1680}' | '\u{200b}' | '\u{200c}'
            | '\u{200e}' | '\u{200f}' | '\u{2028}' | '\u{2029}' | WORD_START | '\u{feff}'
            | '\u{fffd}' => output.push(' '),
            '\u{0001}'..='\u{0008}'
            | '\u{000b}'
            | '\u{000e}'..='\u{001f}'
            | '\u{007f}'
            | '\u{008f}'
            | '\u{009f}'
            | '\u{a7f1}' => {}
            // FULL_WIDTH TILDE is deliberately preserved by nmt_nfkc.
            '\u{ff5e}' => output.push(ch),
            _ => output.extend(std::iter::once(ch).nfkc()),
        }
    }
    // Per-char NFKC only decomposes; the checkpoint's precompiled map is
    // ICU NFKC, which recomposes canonically (e.g. `a` + U+0301 -> U+00E1
    // once an intervening dropped character no longer separates them).
    // Recompose across the whole output so adjacent base + combining
    // sequences compose exactly as the checkpoint does.
    output.nfc().collect()
}

fn is_number(ch: char) -> bool {
    matches!(
        get_general_category(ch),
        GeneralCategory::DecimalNumber | GeneralCategory::OtherNumber
    )
}

pub(super) fn is_chinese_or_japanese_script(text: &str) -> bool {
    let mut letters = 0usize;
    let mut cjk = 0usize;
    for ch in text.chars() {
        if is_letter(ch) {
            letters += 1;
            cjk += usize::from(is_chinese_or_japanese_char(ch));
        }
    }
    letters > 0 && 2 * cjk > letters
}

pub(super) fn is_chinese_or_japanese_char(ch: char) -> bool {
    let cp = ch as u32;
    (0x4e00..=0x9fff).contains(&cp)
        || (0x3400..=0x4dbf).contains(&cp)
        || (0x20000..=0x2a6df).contains(&cp)
        || (0x2a700..=0x2b73f).contains(&cp)
        || (0x2b740..=0x2b81f).contains(&cp)
        || (0x2b820..=0x2ceaf).contains(&cp)
        || (0xf900..=0xfaff).contains(&cp)
        || (0x2f800..=0x2fa1f).contains(&cp)
        || (0x3040..=0x30ff).contains(&cp)
        || (0x31f0..=0x31ff).contains(&cp)
        || (0xff66..=0xff9f).contains(&cp)
}

fn is_letter(ch: char) -> bool {
    matches!(
        get_general_category(ch),
        GeneralCategory::LowercaseLetter
            | GeneralCategory::ModifierLetter
            | GeneralCategory::OtherLetter
            | GeneralCategory::TitlecaseLetter
            | GeneralCategory::UppercaseLetter
    )
}

/// Conservative CJK fallback when exact decoder BPE is unavailable.  Each
/// CJK character/kana is a unit; other text is split at spaces/markers.
pub(super) fn cjk_fallback_units(text: &str) -> Vec<String> {
    let replaced = text.replace(' ', WORD_START_TOKEN);
    let mut units = Vec::new();
    let mut other = String::new();
    let flush = |units: &mut Vec<String>, other: &mut String| {
        if !other.is_empty() {
            units.push(std::mem::take(other));
        }
    };
    for ch in replaced.chars() {
        if is_chinese_or_japanese_char(ch) {
            flush(&mut units, &mut other);
            units.push(ch.to_string());
        } else {
            other.push(ch);
        }
    }
    flush(&mut units, &mut other);
    units
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ggml_runtime::{GgufMetadata, GgufMetadataValue};

    fn alignment_fixture() -> CohereV2AlignmentTokenizer {
        let tokens = vec![
            "<unk>".into(),
            "<0x41>".into(),
            "<0x42>".into(),
            "a".into(),
            "b".into(),
            "ab".into(),
            "▁a".into(),
            "▁ab".into(),
            "中".into(),
            "文".into(),
            "▁".into(),
        ];
        let merges = vec!["a b".into(), "▁ a".into(), "▁a b".into(), "▁ ab".into()];
        CohereV2AlignmentTokenizer::from_sparse_tables(tokens, &merges).unwrap()
    }

    #[test]
    fn sparse_ids_and_blank_are_preserved() {
        let tokenizer = alignment_fixture();
        assert_eq!(tokenizer.vocab_len(), 11);
        assert_eq!(tokenizer.blank_id(), 10);
        assert_eq!(tokenizer.token(3), Some("a"));
        assert_eq!(tokenizer.token(99), None);
        assert_eq!(tokenizer.token_id("▁ab"), Some(7));
    }

    #[test]
    fn malformed_tables_are_rejected_without_panicking() {
        assert!(CohereV2AlignmentTokenizer::from_sparse_tables(vec![], &[]).is_err());
        assert!(
            CohereV2AlignmentTokenizer::from_sparse_tables(
                vec!["a".into(), "▁".into()],
                &["a a".into()]
            )
            .is_err()
        );
        assert!(
            CohereV2AlignmentTokenizer::from_sparse_tables(
                vec!["a".into(), "b".into(), "ab".into(), "▁".into()],
                &["a".into()]
            )
            .is_err()
        );
        assert!(
            CohereV2AlignmentTokenizer::from_sparse_tables(
                vec!["a".into(), "b".into(), "▁".into()],
                &["a b".into()]
            )
            .is_err()
        );
    }

    #[test]
    fn gguf_loader_reads_alignment_keys() {
        let values = BTreeMap::from([
            (
                COHERE_V2_ALIGNMENT_TOKENIZER_TOKENS_KEY.to_string(),
                GgufMetadataValue::StringArray(vec![
                    "a".into(),
                    "b".into(),
                    "ab".into(),
                    "▁".into(),
                ]),
            ),
            (
                COHERE_V2_ALIGNMENT_TOKENIZER_MERGES_KEY.to_string(),
                GgufMetadataValue::StringArray(vec!["a b".into()]),
            ),
        ]);
        let tokenizer = CohereV2AlignmentTokenizer::from_gguf_metadata(
            &GgufMetadata::from_values_for_test(values),
        )
        .unwrap();
        assert_eq!(tokenizer.encode_unit("ab").unwrap(), vec![2]);
    }

    #[test]
    fn bpe_rank_byte_fallback_and_blank_filtering() {
        let tokenizer = alignment_fixture();
        assert_eq!(tokenizer.encode_unit("ab").unwrap(), vec![5]);
        assert_eq!(tokenizer.encode_unit("▁ab").unwrap(), vec![7]);
        assert_eq!(tokenizer.encode_unit("A").unwrap(), vec![1]);
        assert_eq!(tokenizer.encode_unit("C").unwrap(), vec![0]);
        let ids = tokenizer.encode_normalized("▁ab").unwrap();
        assert_eq!(tokenizer.labels_without_blank(&ids), vec![7]);
    }

    #[test]
    fn metaspace_keeps_empty_marker_units() {
        assert_eq!(metaspace_units("▁hello▁world"), vec!["▁hello", "▁world"]);
        assert_eq!(metaspace_units("▁▁a▁"), vec!["▁", "▁a", "▁"]);
        assert!(metaspace_units("").is_empty());
    }

    #[test]
    fn normalization_casefold_and_alignment_filtering() {
        assert_eq!(
            nfkc_casefold("Straße İSTANBUL ﬁance １２３"),
            "strasse i\u{307}stanbul fiance 123"
        );
        assert_eq!(alignment_normalize("  Hello,  WORLD!  "), "▁Hello▁WORLD");
        assert_eq!(alignment_normalize("1.2 .5 5. ٥٫٥"), "▁1.2▁5▁5▁٥.٥");
        assert_eq!(alignment_normalize("a\u{200b}b😀"), "▁ab");
        assert_eq!(alignment_normalize(" . "), "");
        assert_eq!(alignment_normalize("a\u{a7f1}\u{301}"), "▁\u{e1}");
    }

    #[test]
    fn normalization_matches_checkpoint_golden_cases() {
        // The `a\u{a7f1}\u{301}` case expects `▁aś`, not the checkpoint's
        // `▁á`: this crate's Unicode 15.1 NFKC decomposes U+A7F1 to `S`
        // before `alignment_normalize` can drop it as category Cn, unlike
        // Python's Unicode 16 NFKC used by the reference pipeline. The
        // direct `alignment_normalize` assertion above covers the
        // checkpoint behavior when the raw character reaches the filter.
        let cases = [
            ("Hello, WORLD!", "▁hello▁world"),
            ("Straße ß ﬁ １２３", "▁strasse▁ss▁fi▁123"),
            ("1,234.50 ١.٥", "▁1234.50▁١.٥"),
            ("hello...world", "▁helloworld"),
            ("a\u{200d}b", "▁ab"),
            ("你好，世界！", "▁你好世界"),
            ("こんにちは。", "▁こんにちは"),
            ("C++ & Rust", "▁c▁▁rust"),
            ("#tag", "▁tag"),
            ("can’t stop", "▁cant▁stop"),
            ("a\t b", "▁a▁b"),
            (" . ", ""),
            ("a\u{a7f1}\u{301}", "▁a\u{15b}"),
            (
                "Straße İSTANBUL ﬁance １２３",
                "▁strasse▁i\u{307}stanbul▁fiance▁123",
            ),
            ("1.2 .5 5. ٥٫٥", "▁1.2▁5▁5▁٥.٥"),
            ("a\u{200b} b😀", "▁a▁b"),
        ];
        for (input, expected) in cases {
            assert_eq!(
                alignment_normalize(&nfkc_casefold(input)),
                expected,
                "{input:?}"
            );
        }
    }

    #[test]
    fn cjk_detection_and_display_decoding() {
        assert!(is_chinese_or_japanese_script("你好"));
        assert!(is_chinese_or_japanese_script("カタカナ"));
        assert!(!is_chinese_or_japanese_script("hello"));
        assert!(is_chinese_or_japanese_char('ｱ'));
        let tokenizer = alignment_fixture();
        assert_eq!(tokenizer.decode_ids(&[6, 8, 9]).unwrap(), "a中文");
        assert_eq!(tokenizer.decode_ids(&[1, 2]).unwrap(), "AB");
    }
}
