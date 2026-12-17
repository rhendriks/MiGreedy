//! Every reading of one label (a CHAOS/NSID value, an rDNS name, ...).

use std::collections::HashSet;
use std::net::IpAddr;

use super::index::GeoLookup;
use super::reading::{Hint, Rule};
use super::text::{token_split, token_split_by_numbers, tokenize};

/// Create the possible geohint mappings of a value.
/// A value may have multiple mappings (with conflicting outcomes).
pub fn candidates(value: &str, index: &GeoLookup, addr: Option<IpAddr>) -> Vec<Hint> {
    let tokens = tokenize(value);
    let mut found = Vec::new();

    // Find internet exchanges (`decix`, `ams-ix`)
    let mut exchange_tokens = read_exchanges(index, &tokens, &mut found);
    // find operator-specific codes
    exchange_tokens.extend(read_operator_codes(index, value, addr, &tokens, &mut found));

    // Try to find geohint codes in each token
    for pos in 0..tokens.len() {
        // Read non-classified tokens as IATA airport codes
        if !exchange_tokens.contains(&pos) {
            // IATA airport codes
            read_iata(index, &tokens, pos, &mut found);
        }
        // Country and city codes, and city names
        let named = read_locode_and_city(index, &tokens[pos], &mut found);
        // IATA code followed by extra letters, only when the token is not a LOCODE or city
        if !named && !exchange_tokens.contains(&pos) {
            read_iata_suffix(index, &tokens[pos], &mut found);
        }
    }

    // Find city names written as several words (`sao_paulo`, `new-york`)
    read_city_words(index, &tokens, &mut found);

    // Find cloud regions (`ap-southeast-1`)
    read_regions(index, &tokens, &mut found);

    found
}

/// IATA codes in the token at `pos`.
///
/// # Arguments
/// * `index` - Contains all known geohint mappings.
/// * `tokens` - List of alphanumeric tokens for the label (to match for IATA codes).
/// * `pos` - Current token being assessed (adjacent tokens are used if useful).
/// * `found` - Geohints found for the current label (append).
///
/// # Example:
/// `ams18-nl`, contains tokens `ams18`, `nl`.
/// The first is an IATA code (mapping to Amsterdam), this is an `IataBare` mapping.
/// However, since the latter token provides a country code, the geohint is upgraded
/// to a more confident `IataCc` mapping.
/// A stoplisted code (`mil`) only gives a hint next to its own country (`it-mil`).
fn read_iata(index: &GeoLookup, tokens: &[String], pos: usize, found: &mut Vec<Hint>) {
    let token = &tokens[pos];
    match token_split(token) {
        // Check for three letter IATA code
        Some((letters, _number)) if letters.len() == 3 => {
            // Extract place from possible IATA code, stoplisted code (`mil`) count next to their country (`it-mil`).
            let (place, stoplisted) = match (
                index.iata_code(letters),
                index.stoplisted_iata_code(letters),
            ) {
                (Some(place), _) => (place, false),
                (None, Some(place)) => (place, true),
                (None, None) => return,
            };
            // Check for neighboring country codes (can provide stronger confidence)
            let neighbours: Vec<&String> = [pos.checked_sub(1), Some(pos + 1)]
                .into_iter()
                .flatten()
                .filter_map(|i| tokens.get(i))
                .collect();
            let next_to_own_country = neighbours
                .iter()
                .any(|n| index.iso_code(n) == place.country);
            if stoplisted && !next_to_own_country {
                return;
            }
            // Add extracted place as IataBare or IataCc (if there is a neighboring country code)
            let rule = if next_to_own_country {
                Rule::IataCc
            } else {
                Rule::IataBare
            };
            found.push(Hint {
                place: place.clone(),
                rule,
                token: token.clone(),
            });
        }
        Some(_) => {}
        None => {
            // Try to split as words separated by numbers
            for run in token_split_by_numbers(token)
                .into_iter()
                .filter(|run| run.len() == 3)
            {
                if let Some(place) = index.iata_code(run) {
                    found.push(Hint {
                        place: place.clone(),
                        rule: Rule::IataGlued,
                        token: run.to_string(),
                    });
                }
            }
        }
    }
}

/// UN/LOCODE and city name in a single token (`nlams`, `usmia201`, `amsterdam17`).
/// City names need at least 5 letters, unless listed in `short-cities.md` (`lima`)
///
/// # Arguments
/// * `index` - Contains all known geohint mappings.
/// * `token` - Alphanumeric token to assess.
/// * `found` - Geohints found for the current label (append).
///
/// Returns whether the token was read as a LOCODE or a city name.
fn read_locode_and_city(index: &GeoLookup, token: &str, found: &mut Vec<Hint>) -> bool {
    let Some((letters, _number)) = token_split(token) else {
        // Letters and numbers mixed (`nsa2amsterdam`, `nl3ams`, `fra2de`)
        let mut named = false;
        for run in token_split_by_numbers(token) {
            if let Some(place) = index.city(run) {
                found.push(Hint {
                    place: place.clone(),
                    rule: Rule::CityName,
                    token: run.to_string(),
                });
                named = true;
            }
        }
        return named;
    };
    let mut named = false;
    // LOCODE (nlams)
    if let Some(place) = index.locode(letters) {
        found.push(Hint {
            place: place.clone(),
            rule: Rule::Locode,
            token: token.to_string(),
        });
        named = true;
    }
    // City name (amsterdam), the index only has names of at least 5 letters and the listed shorter ones
    if let Some(place) = index.city(letters) {
        found.push(Hint {
            place: place.clone(),
            rule: Rule::CityName,
            token: token.to_string(),
        });
        named = true;
    }
    named
}

/// IATA code followed by extra letters and a server number (`seana1`, `bomna1`, `gruna3`).
/// The number is required and the letters at most 6, to avoid reading ordinary words.
/// At most 6 word tokens to avoid interpreting words as IATA codes
///
/// # Arguments
/// * `index` - Contains all known geohint mappings.
/// * `token` - Alphanumeric token to assess.
/// * `found` - Geohints found for the current label (append).
fn read_iata_suffix(index: &GeoLookup, token: &str, found: &mut Vec<Hint>) {
    let Some((letters, number)) = token_split(token) else {
        return;
    };
    if number.is_empty() || !(4..=6).contains(&letters.len()) {
        return;
    }
    let code = &letters[..3];
    if let Some(place) = index.iata_code(code) {
        found.push(Hint {
            place: place.clone(),
            rule: Rule::IataGlued,
            token: code.to_string(),
        });
    }
}

/// City names consisting of multiple words (sao_paulo, frankfurt_am_main)
///
/// # Arguments
/// * `index` - Contains all known geohint mappings.
/// * `tokens` - List of alphanumeric tokens for the label.
/// * `found` - Geohints found for the current label (append).
fn read_city_words(index: &GeoLookup, tokens: &[String], found: &mut Vec<Hint>) {
    for words in (2..=3).flat_map(|n| tokens.windows(n)) {
        if !words
            .iter()
            .all(|w| w.bytes().all(|b| b.is_ascii_lowercase()))
        {
            continue;
        }
        if let Some(place) = index.city(&words.concat()) {
            found.push(Hint {
                place: place.clone(),
                rule: Rule::CityName,
                token: words.join("_"),
            });
        }
    }
}

/// Cloud regions, written as three tokens (`ap-southeast-1`, `eu-central-1`).
/// The tokens are joined with `-` and looked up as a region code.
///
/// # Arguments
/// * `index` - Contains all known geohint mappings.
/// * `tokens` - List of alphanumeric tokens for the label.
/// * `found` - Geohints found for the current label (append).
fn read_regions(index: &GeoLookup, tokens: &[String], found: &mut Vec<Hint>) {
    for words in tokens.windows(3) {
        // TODO some cloud regions are not three words
        let region = words.join("-");
        let zone = region
            .strip_suffix(|c: char| c.is_ascii_lowercase())
            .filter(|r| r.ends_with(|c: char| c.is_ascii_digit()));
        if let Some(place) = index
            .region(&region)
            .or_else(|| zone.and_then(|r| index.region(r)))
        {
            found.push(Hint {
                place: place.clone(),
                rule: Rule::Region,
                token: region,
            });
        }
    }
}

/// Candidate names starting at token `pos`, with the number of tokens each spans:
/// the token itself, and the token joined with the next one (`ams` and `ix` give `amsix`).
fn names_at(tokens: &[String], pos: usize) -> Vec<(String, usize)> {
    let token = &tokens[pos];
    let mut names = vec![(token.clone(), 1)];
    if let Some(next) = tokens.get(pos + 1) {
        if token.len() >= 2
            && token_split(token).is_some_and(|(_, number)| number.is_empty())
            && token_split(next).is_some()
        {
            names.push((format!("{token}{next}"), 2));
        }
    }
    names
}

/// Parse operator-specific codes (when the address or the shape of the label matches).
///
/// # Arguments
/// * `index` - Contains all known geohint mappings.
/// * `value` - The label (matched against the label patterns of operators).
/// * `addr` - The target the label came from, if known.
/// * `tokens` - List of alphanumeric tokens for the label.
/// * `found` - Geohints found for the current label (append).
///
/// Returns the positions of the tokens a code was read from.
fn read_operator_codes(
    index: &GeoLookup,
    value: &str,
    addr: Option<IpAddr>,
    tokens: &[String],
    found: &mut Vec<Hint>,
) -> HashSet<usize> {
    let mut used = HashSet::new();
    for pos in 0..tokens.len() {
        for (name, span) in names_at(tokens, pos) {
            // Try the name as written, then without a trailing server number
            let bare = name.trim_end_matches(|c: char| c.is_ascii_digit());
            let Some(place) = [name.as_str(), bare]
                .into_iter()
                .find_map(|n| index.operator_code(addr, value, n))
            else {
                continue;
            };
            found.push(Hint {
                place: place.clone(),
                rule: Rule::OperatorCode,
                token: name.clone(),
            });
            used.extend(pos..pos + span);
        }
    }
    used
}

/// Internet exchange and colocation names (`decix`, `decix01`, `ams-ix`, `nix-sk`).
/// An exchange in one city is `Ix`.
/// IXes with presence in several cities (`decix`) is the weaker `IxGlobal`.
///
/// # Arguments
/// * `index` - Contains all known geohint mappings.
/// * `tokens` - List of alphanumeric tokens for the label.
/// * `found` - Geohints found for the current label (append).
///
/// Returns the positions of the tokens an exchange name was read from.
fn read_exchanges(index: &GeoLookup, tokens: &[String], found: &mut Vec<Hint>) -> HashSet<usize> {
    let mut exchange_tokens = HashSet::new();
    for pos in 0..tokens.len() {
        for (name, span) in names_at(tokens, pos) {
            // Try the name as written, then without a trailing server number
            let bare = name.trim_end_matches(|c: char| c.is_ascii_digit());
            let Some((place, is_global)) = [name.as_str(), bare]
                .into_iter()
                .find_map(|n| index.exchange(n))
            else {
                continue;
            };
            let rule = if is_global { Rule::IxGlobal } else { Rule::Ix };
            found.push(Hint {
                place: place.clone(),
                rule,
                token: name.clone(),
            });
            exchange_tokens.extend(pos..pos + span);
        }
    }
    exchange_tokens
}

/// Take a series of hints pointing to places, keeps the strongest hint(s) that reveal a place.
/// Will return multiple hints in case the strongest hint points at multiple places (paris2amsterdam).
///
/// # Arguments
/// * `hints` - All readings of one value, as returned by [`candidates`].
pub fn strongest(hints: &[Hint]) -> Vec<Hint> {
    let Some(best) = hints.iter().map(|hint| hint.rule.rank()).min() else {
        return Vec::new();
    };
    let mut kept: Vec<Hint> = Vec::new();
    for hint in hints.iter().filter(|hint| hint.rule.rank() == best) {
        // Several tokens can name the same place (`ams18` and `amsterdam`)
        if !kept.iter().any(|k| k.place.key == hint.place.key) {
            kept.push(hint.clone());
        }
    }
    kept
}
