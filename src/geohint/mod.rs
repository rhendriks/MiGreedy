//! Geohint extraction from operator-named labels (CHAOS/NSID values, rDNS names, ...).
//!
//! * [`rules`]: the geohint rules, parsed from the Markdown files in `rules/`.
//! * [`index`]: creating an index using the rules and embedded datasets for geohint -> location mappings.
//! * [`text`]: comparing names and splitting a value into tokens.
//! * [`reading`]: the ways a value can be read, and one reading of it.
//! * [`candidates`]: every reading of one value.

#![allow(dead_code, unused_imports)]

mod candidates;
mod index;
mod output;
mod plausibility;
mod reading;
mod rules;
mod text;

pub use candidates::{candidates, strongest};
pub use plausibility::{VpRtt, plausible, radius_km};
pub use output::records;
pub use index::{GeoLookup, MIN_POP, Place};
pub use reading::{Hint, Rule};
pub use text::{fold, token_split_by_numbers, tokenize};
