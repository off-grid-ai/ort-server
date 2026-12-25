//! A C ABI over the HuggingFace `tokenizers` crate, for ort-server.
//!
//! Four functions, and two properties worth stating up front:
//!
//!   * `tok_encode` returns the character offsets alongside the ids. The
//!     tokenizer computes them anyway, and the zero-shot router needs them to
//!     work out which tokens belong to which label.
//!   * Failures come back as null / `false`, never as a panic across the FFI
//!     boundary. C++ cannot catch a Rust panic, so an `unwrap()` on a corrupt
//!     tokenizer.json would abort the whole process.

use std::panic::{catch_unwind, AssertUnwindSafe};
use std::ptr;
use tokenizers::utils::truncation::{
    truncate_encodings, TruncationDirection, TruncationParams, TruncationStrategy,
};
use tokenizers::{PostProcessor, Tokenizer};

/// Opaque to C++: it only ever holds the pointer.
pub struct TokHandle {
    inner: Tokenizer,
}

/// One encoding. All three arrays have `len` elements.
///
/// Ownership passes to the caller, which must hand each one back via
/// `tok_encoding_free` exactly once -- the same contract as malloc/free.
///
/// The fields are `pub` because this struct IS the C ABI: `tok_ffi.h` declares
/// every one of them, so hiding them in Rust hides nothing from a caller. It
/// also lets `examples/dump.rs` read a result without a second accessor API.
#[repr(C)]
pub struct TokEncoding {
    pub ids: *mut u32,
    pub starts: *mut u32,
    pub ends: *mut u32,
    pub len: usize,
}

/// Load a tokenizer.json. Returns null on any failure, including a panic.
///
/// Any `truncation` block in the file is DISABLED here, deliberately, so that
/// the token budget has exactly one owner: ort-server's `max_length`, which
/// defaults to this same value and can be overridden by the manifest. Left
/// enabled, the crate cuts the sequence before ort-server ever sees it, which
/// silently caps a manifest that asks for a larger window and makes the
/// resulting error message name a budget that was never applied.
///
/// This is not a behaviour change at the default: the crate truncates before
/// post-processing and ort-server cuts after it, but this file's template adds
/// only a PREFIX special token and truncates right, so the two produce
/// identical ids and offsets. Verified on plain, router-shaped and
/// unicode-heavy inputs, and pinned by `truncation_is_left_to_the_caller`.
///
/// Any `padding` block is disabled too, matching `transformers`' default of
/// `padding=False`. ort-server serves one sequence at a time, so pad ids only
/// inflate every token count the server budgets with and reach the model under
/// an all-ones attention mask. The encoder path strips trailing pads downstream;
/// the zero-shot path does not, so a padded tokenizer.json scored wrongly there.
///
/// # Safety
/// `json` must point to `json_len` readable bytes.
#[no_mangle]
pub unsafe extern "C" fn tok_new(json: *const u8, json_len: usize) -> *mut TokHandle {
    if json.is_null() {
        return ptr::null_mut();
    }
    catch_unwind(AssertUnwindSafe(|| {
        let bytes = unsafe { std::slice::from_raw_parts(json, json_len) };
        match Tokenizer::from_bytes(bytes) {
            Ok(mut t) => {
                // Infallible when clearing: `with_truncation(None)` cannot fail.
                let _ = t.with_truncation(None);
                t.with_padding(None);
                Box::into_raw(Box::new(TokHandle { inner: t }))
            }
            Err(_) => ptr::null_mut(),
        }
    }))
    .unwrap_or(ptr::null_mut())
}

/// Tokenize `text`, filling `out`. Returns false on any failure.
///
/// The result is NEVER truncated here (see `tok_new`) -- the caller owns the
/// token budget and must apply it to all three arrays together.
///
/// # Safety
/// `handle` must come from `tok_new`, `text` must point to `text_len` readable
/// bytes, and `out` must point to writable `TokEncoding` storage.
#[no_mangle]
pub unsafe extern "C" fn tok_encode(
    handle: *const TokHandle,
    text: *const u8,
    text_len: usize,
    add_special_tokens: bool,
    out: *mut TokEncoding,
) -> bool {
    if handle.is_null() || text.is_null() || out.is_null() {
        return false;
    }
    catch_unwind(AssertUnwindSafe(|| {
        let tok = unsafe { &(*handle).inner };
        let bytes = unsafe { std::slice::from_raw_parts(text, text_len) };
        let text = match std::str::from_utf8(bytes) {
            Ok(s) => s,
            Err(_) => return false,
        };

        // `encode_char_offsets`, not `encode`: the plain form reports offsets in
        // BYTES of the input, while the Python reference this server is
        // validated against (and the label ranges ort-server computes) work in
        // CHARACTERS. For "emoji <rocket> x" the last token is (7,9) here and
        // (7,12) from `encode` -- the same tokens, incompatible units.
        //
        // Not `encode_fast` either: the fast variant skips computing offsets,
        // which is the one thing this function exists for.
        let enc = match tok.encode_char_offsets(text, add_special_tokens) {
            Ok(e) => e,
            Err(_) => return false,
        };

        let ids: Vec<u32> = enc.get_ids().to_vec();
        let offsets = enc.get_offsets();
        if offsets.len() != ids.len() {
            return false;
        }
        let starts: Vec<u32> = offsets.iter().map(|(s, _)| *s as u32).collect();
        let ends: Vec<u32> = offsets.iter().map(|(_, e)| *e as u32).collect();
        let len = ids.len();

        unsafe {
            *out = TokEncoding {
                // Release ownership; C++ returns it via tok_encoding_free.
                ids: Box::into_raw(ids.into_boxed_slice()) as *mut u32,
                starts: Box::into_raw(starts.into_boxed_slice()) as *mut u32,
                ends: Box::into_raw(ends.into_boxed_slice()) as *mut u32,
                len,
            };
        }
        true
    }))
    .unwrap_or(false)
}

/// Release one `tok_encode` result. Safe to call twice; the second is a no-op.
///
/// # Safety
/// `enc` must be null, or a `TokEncoding` filled by a successful `tok_encode`.
#[no_mangle]
pub unsafe extern "C" fn tok_encoding_free(enc: *mut TokEncoding) {
    if enc.is_null() {
        return;
    }
    unsafe {
        let e = &mut *enc;
        if !e.ids.is_null() {
            // Each array was a Box<[T]>, so capacity == len.
            drop(Vec::from_raw_parts(e.ids, e.len, e.len));
            drop(Vec::from_raw_parts(e.starts, e.len, e.len));
            drop(Vec::from_raw_parts(e.ends, e.len, e.len));
        }
        e.ids = ptr::null_mut();
        e.starts = ptr::null_mut();
        e.ends = ptr::null_mut();
        e.len = 0;
    }
}

/// One model input: ids plus the segment id of every token.
#[repr(C)]
pub struct TokInput {
    pub ids: *mut u32,
    pub type_ids: *mut u32,
    pub len: usize,
    pub truncated: bool,
}

/// Tokenize one text, or a pair when `b` is not null, into at most `max_len`
/// tokens. The crate's own truncation and post-processing run here, in
/// HuggingFace's order: cut the texts first, then add the special tokens, so a
/// cut never drops a separator and the segment ids come from the model's own
/// template.
///
/// # Safety
/// `handle` must come from `tok_new`, `a` (and `b`, unless null) must point to
/// their lengths in readable bytes, and `out` to writable `TokInput` storage.
#[no_mangle]
pub unsafe extern "C" fn tok_encode_input(
    handle: *const TokHandle,
    a: *const u8,
    a_len: usize,
    b: *const u8,
    b_len: usize,
    max_len: usize,
    out: *mut TokInput,
) -> bool {
    if handle.is_null() || a.is_null() || out.is_null() {
        return false;
    }
    catch_unwind(AssertUnwindSafe(|| {
        let tok = unsafe { &(*handle).inner };
        let Ok(a) = std::str::from_utf8(unsafe { std::slice::from_raw_parts(a, a_len) }) else {
            return false;
        };
        let b = if b.is_null() {
            None
        } else {
            match std::str::from_utf8(unsafe { std::slice::from_raw_parts(b, b_len) }) {
                Ok(s) => Some(s),
                Err(_) => return false,
            }
        };
        let Ok(first) = tok.encode_char_offsets(a, false) else {
            return false;
        };
        let second = match b.map(|s| tok.encode_char_offsets(s, false)) {
            None => None,
            Some(Ok(e)) => Some(e),
            Some(Err(_)) => return false,
        };
        let added = tok
            .get_post_processor()
            .map_or(0, |p| p.added_tokens(second.is_some()));
        if max_len <= added {
            return false;
        }
        let before = first.len() + second.as_ref().map_or(0, |e| e.len());
        let params = TruncationParams {
            direction: TruncationDirection::Right,
            max_length: max_len - added,
            strategy: TruncationStrategy::LongestFirst,
            stride: 0,
        };
        let Ok((first, second)) = truncate_encodings(first, second, &params) else {
            return false;
        };
        let truncated = first.len() + second.as_ref().map_or(0, |e| e.len()) < before;
        let Ok(enc) = tok.post_process(first, second, true) else {
            return false;
        };
        let ids: Vec<u32> = enc.get_ids().to_vec();
        let type_ids: Vec<u32> = enc.get_type_ids().to_vec();
        if type_ids.len() != ids.len() {
            return false;
        }
        let len = ids.len();
        unsafe {
            *out = TokInput {
                ids: Box::into_raw(ids.into_boxed_slice()) as *mut u32,
                type_ids: Box::into_raw(type_ids.into_boxed_slice()) as *mut u32,
                len,
                truncated,
            };
        }
        true
    }))
    .unwrap_or(false)
}

/// Release one `tok_encode_input` result. A second call is a no-op.
///
/// # Safety
/// `input` must be null, or filled by a successful `tok_encode_input`.
#[no_mangle]
pub unsafe extern "C" fn tok_input_free(input: *mut TokInput) {
    if input.is_null() {
        return;
    }
    unsafe {
        let i = &mut *input;
        if !i.ids.is_null() {
            drop(Vec::from_raw_parts(i.ids, i.len, i.len));
            drop(Vec::from_raw_parts(i.type_ids, i.len, i.len));
        }
        i.ids = ptr::null_mut();
        i.type_ids = ptr::null_mut();
        i.len = 0;
    }
}

/// Release a tokenizer from `tok_new`.
///
/// # Safety
/// `handle` must be null, or a pointer returned by `tok_new` and not yet freed.
#[no_mangle]
pub unsafe extern "C" fn tok_free(handle: *mut TokHandle) {
    if !handle.is_null() {
        unsafe {
            drop(Box::from_raw(handle));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The offsets must be character-indexed, or every label range ort-server
    /// computes lands in the wrong place on any non-ASCII input. A byte-offset
    /// build reports (7, 12) for the trailing token here.
    ///
    /// The fixture is the byte-level tokenizer from
    /// `test/fixtures/make_tiny_router.py`; regenerate it with that script.
    #[test]
    fn offsets_are_character_indexed() {
        let json = std::fs::read(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/tests/data/tokenizer.json"
        ));
        let json = json.expect("tests/data/tokenizer.json is missing");
        let h = unsafe { tok_new(json.as_ptr(), json.len()) };
        assert!(!h.is_null());

        let text = "emoji \u{1F680} x"; // 9 chars, 12 bytes
        let mut enc = TokEncoding {
            ids: ptr::null_mut(),
            starts: ptr::null_mut(),
            ends: ptr::null_mut(),
            len: 0,
        };
        assert!(unsafe { tok_encode(h, text.as_ptr(), text.len(), true, &mut enc) });
        let ends = unsafe { std::slice::from_raw_parts(enc.ends, enc.len) };
        assert_eq!(*ends.last().unwrap(), 9, "offsets are in bytes, not chars");

        unsafe {
            tok_encoding_free(&mut enc);
            tok_encoding_free(&mut enc); // double free must be a no-op
            tok_free(h);
        }
    }

    /// tok_new clears tokenizer.json's truncation (see `tok_new`). The fixture
    /// declares `max_length: 192`, so a longer result proves it is cleared.
    #[test]
    fn truncation_is_left_to_the_caller() {
        let json = std::fs::read(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/tests/data/tokenizer.json"
        ));
        let json = json.expect("tests/data/tokenizer.json is missing");
        let h = unsafe { tok_new(json.as_ptr(), json.len()) };
        assert!(!h.is_null());

        let text = "word ".repeat(1000); // far past the fixture's 192
        let mut enc = TokEncoding {
            ids: ptr::null_mut(),
            starts: ptr::null_mut(),
            ends: ptr::null_mut(),
            len: 0,
        };
        assert!(unsafe { tok_encode(h, text.as_ptr(), text.len(), true, &mut enc) });
        assert!(
            enc.len > 192,
            "tokenizer.json truncation still applied: got {} tokens",
            enc.len
        );

        unsafe {
            tok_encoding_free(&mut enc);
            tok_free(h);
        }
    }

    /// tok_new clears tokenizer.json's padding (see `tok_new`). The fixture's
    /// padding is null, so the test swaps in a `Fixed(64)` block.
    #[test]
    fn padding_is_left_to_the_caller() {
        let json = std::fs::read_to_string(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/tests/data/tokenizer.json"
        ))
        .expect("tests/data/tokenizer.json is missing");

        let padded = json.replacen(
            "\"padding\": null",
            concat!(
                "\"padding\":{\"strategy\":{\"Fixed\":64},\"direction\":\"Right\",",
                "\"pad_to_multiple_of\":null,\"pad_id\":0,\"pad_type_id\":0,",
                "\"pad_token\":\"<|startoftext|>\"}"
            ),
            1,
        );
        assert_ne!(padded, json, "the fixture no longer has \"padding\": null");

        let h = unsafe { tok_new(padded.as_ptr(), padded.len()) };
        assert!(!h.is_null(), "the padding block did not parse");

        let text = "hello";
        let mut enc = TokEncoding {
            ids: ptr::null_mut(),
            starts: ptr::null_mut(),
            ends: ptr::null_mut(),
            len: 0,
        };
        assert!(unsafe { tok_encode(h, text.as_ptr(), text.len(), true, &mut enc) });
        assert!(
            enc.len < 64,
            "tokenizer.json padding still applied: got {} tokens for {:?}",
            enc.len,
            text
        );

        unsafe {
            tok_encoding_free(&mut enc);
            tok_free(h);
        }
    }

    /// A pair that does not fit loses tokens from its longer text, and keeps the
    /// separators and segment ids of the model's own template.
    #[test]
    fn a_long_pair_is_cut_from_its_longer_text() {
        let json = br#"{"version":"1.0","truncation":null,"padding":null,"added_tokens":[],
            "normalizer":null,"pre_tokenizer":{"type":"Whitespace"},
            "post_processor":{"type":"BertProcessing","sep":["[SEP]",2],"cls":["[CLS]",1]},
            "decoder":null,"model":{"type":"WordLevel",
            "vocab":{"[UNK]":0,"[CLS]":1,"[SEP]":2,"q":3,"p":4},"unk_token":"[UNK]"}}"#;
        let h = unsafe { tok_new(json.as_ptr(), json.len()) };
        assert!(!h.is_null());
        let run = |b: &str, max: usize| {
            let mut out = std::mem::MaybeUninit::<TokInput>::uninit();
            let ok = unsafe {
                tok_encode_input(h, b"q q".as_ptr(), 3, b.as_ptr(), b.len(), max, out.as_mut_ptr())
            };
            ok.then(|| {
                let mut i = unsafe { out.assume_init() };
                let ids = unsafe { std::slice::from_raw_parts(i.ids, i.len) }.to_vec();
                let types = unsafe { std::slice::from_raw_parts(i.type_ids, i.len) }.to_vec();
                let cut = i.truncated;
                unsafe {
                    tok_input_free(&mut i);
                    tok_input_free(&mut i); // double free must be a no-op
                }
                (ids, types, cut)
            })
        };
        assert_eq!(
            run("p p", 9),
            Some((vec![1, 3, 3, 2, 4, 4, 2], vec![0, 0, 0, 0, 1, 1, 1], false))
        );
        assert_eq!(
            run("p p p p p p", 8),
            Some((vec![1, 3, 3, 2, 4, 4, 4, 2], vec![0, 0, 0, 0, 1, 1, 1, 1], true))
        );
        assert_eq!(run("p", 3), None, "no room beside the special tokens");
        unsafe { tok_free(h) };
    }

    #[test]
    fn corrupt_json_returns_null_instead_of_panicking() {
        let bad = b"";
        assert!(unsafe { tok_new(bad.as_ptr(), bad.len()) }.is_null());
        let bad = b"{\"truncated\": ";
        assert!(unsafe { tok_new(bad.as_ptr(), bad.len()) }.is_null());
    }

    #[test]
    fn null_arguments_are_rejected() {
        assert!(unsafe { tok_new(ptr::null(), 0) }.is_null());
        let mut enc = TokEncoding {
            ids: ptr::null_mut(),
            starts: ptr::null_mut(),
            ends: ptr::null_mut(),
            len: 0,
        };
        assert!(!unsafe { tok_encode(ptr::null(), b"x".as_ptr(), 1, true, &mut enc) });
        unsafe { tok_free(ptr::null_mut()) };
        unsafe { tok_encoding_free(ptr::null_mut()) };
    }
}
