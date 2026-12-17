//! Text helpers: comparing names and splitting a value into tokens.

use unicode_normalization::UnicodeNormalization;

/// Sanitize a label into a token without accents, uppercase, and non-alphanumeric symbols.
pub fn fold(text: &str) -> String {
    text.nfd()
        .filter(|c| !('\u{0300}'..='\u{036f}').contains(c))
        .flat_map(char::to_lowercase)
        .filter(char::is_ascii_alphanumeric)
        .collect()
}

/// Create multiple tokens from a value: `Dns-LHR18.example` -> `dns`, `lhr18`, `example`.
pub fn tokenize(value: &str) -> Vec<String> {
    value
        .to_lowercase()
        .split(|c: char| !c.is_ascii_alphanumeric())
        .filter(|token| !token.is_empty())
        .map(str::to_string)
        .collect()
}

/// Find string tokens with numbers as separators: `a2lhr` has `a` and `lhr`.
pub fn token_split_by_numbers(token: &str) -> Vec<&str> {
    token
        .split(|c: char| !c.is_ascii_lowercase())
        .filter(|run| !run.is_empty())
        .collect()
}

/// Split a token that is letters followed by an optional number into the two: `lhr18` is
/// (`lhr`, `18`), `ams` is (`ams`, ``). `None` for any other shape (`a2lhr`, `18`).
pub fn token_split(token: &str) -> Option<(&str, &str)> {
    let letters = token.bytes().take_while(u8::is_ascii_lowercase).count();
    let (letters, number) = token.split_at(letters);
    (!letters.is_empty() && number.bytes().all(|b| b.is_ascii_digit())).then_some((letters, number))
}
