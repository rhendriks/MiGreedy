//! Loading and parsing geohint rules from the user-friendly .md files in `../rules`.
//! These files are embedded at build and parsed on first use.
#![allow(dead_code)]

use std::collections::{HashMap, HashSet};
use std::net::IpAddr;
use std::sync::LazyLock;

/// All rules, parsed from `rules/*.md` (initialized on first use)
pub static RULES: LazyLock<Rules> = LazyLock::new(Rules::load);

/// A geohint that refers to a city (e.g., cloud region or metro code)
#[derive(Debug, Clone, PartialEq)]
pub struct CityRef {
    pub city: String,
    pub country: String,
    /// Coordinates given by the rule itself, for places that are not in the cities dataset
    pub coords: Option<(f32, f32)>,
}

/// An IX, the city it is in, and whether it is a 'brand' (i.e., having IXes at multiple cities)
#[derive(Debug, Clone, PartialEq)]
pub struct Exchange {
    pub place: CityRef,
    /// Present in several cities, this record specifies the home city (e.g., Frankfurt for DECIX)
    pub is_global: bool,
}

/// An IP address or prefix (`193.0.14.129`, `2001:7fd::/48`), IPv4 or IPv6.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct IpPrefix {
    addr: IpAddr,
    len: u8,
}

impl IpPrefix {
    /// Parse an address (`193.0.14.129`), or an address with a prefix length (`194.0.12.0/24`).
    pub fn parse(text: &str) -> Option<IpPrefix> {
        let (addr, len) = match text.split_once('/') {
            Some((addr, len)) => (addr.parse::<IpAddr>().ok()?, Some(len.parse::<u8>().ok()?)),
            None => (text.parse::<IpAddr>().ok()?, None),
        };
        let max = if addr.is_ipv4() { 32 } else { 128 };
        let len = len.unwrap_or(max);
        (len <= max).then_some(IpPrefix { addr, len })
    }

    /// Whether `ip` is this address, or in this prefix. An IPv4 address never matches an IPv6 prefix.
    pub fn contains(&self, ip: IpAddr) -> bool {
        // Compare the first `len` bits of both addresses
        let (net, ip, bits) = match (self.addr, ip.to_canonical()) {
            (IpAddr::V4(net), IpAddr::V4(ip)) => {
                (u32::from(net) as u128, u32::from(ip) as u128, 32)
            }
            (IpAddr::V6(net), IpAddr::V6(ip)) => (u128::from(net), u128::from(ip), 128),
            _ => return false,
        };
        self.len == 0 || (net >> (bits - self.len as u32)) == (ip >> (bits - self.len as u32))
    }
}

/// An operator's own codes, recognized by the IP addresses of its service (the target)
/// and/or by the shape of the label itself (`*.k.ripe.net`).
#[derive(Debug, Clone, PartialEq)]
pub struct Operator {
    pub name: String,
    pub ips: Vec<IpPrefix>,
    /// Label patterns (lowercase) for labels of the operator that are seen at other addresses
    /// (anycast copies, resolvers forwarding to the operator). See [`label_matches`].
    pub labels: Vec<String>,
    /// Records to place mapping for this operator.
    pub codes: HashMap<String, CityRef>,
}

/// Whether a label (CHAOS/NSID value, rDNS name) matches the pattern of an operator.
///
/// A pattern has a `*` at the start (`*.nic.cz`, the label ends with it), a `*` at the end
/// (`gpdns-*`, the label starts with it), or none (the label is exactly that). Case and a trailing dot are ignored.
pub fn label_matches(pattern: &str, label: &str) -> bool {
    let label = label.trim_end_matches('.').to_lowercase();
    match (pattern.strip_prefix('*'), pattern.strip_suffix('*')) {
        (Some(suffix), _) => label.ends_with(suffix),
        (_, Some(prefix)) => label.starts_with(prefix),
        _ => label == pattern,
    }
}

#[derive(Debug, Default)]
pub struct Rules {
    /// Three-letter words that can be misinterpreted as IATA codes (`dns`).
    pub iata_stoplist: HashSet<String>,
    /// IATA codes used that are not official (`FFM` -> `FRA` for Frankfurt).
    pub iata_aliases: HashMap<String, String>,
    /// Words used by operators that can be misinterpreted as city codes (`master`, a city in Iran).
    pub city_stoplist: HashSet<String>,
    /// City names under five letters that are read anyway (`lima`, `oslo`).
    pub short_cities: HashSet<String>,
    /// City aliases used by operators (Londen, Londra, Londres for London).
    pub city_aliases: HashMap<String, String>,
    /// Non-ISO two-letter country tokens mapped to their official ISO (UK -> GB).
    pub country_aliases: HashMap<String, String>,
    /// IX names mapped to its city (LINX -> London).
    pub exchanges: HashMap<String, Exchange>,
    /// Cloud region code to its city (`ap-southeast`).
    pub cloud_regions: HashMap<String, CityRef>,
    /// Metro-area code to its city (`BJS` -> Beijing).
    pub metros: HashMap<String, CityRef>,
    /// Operator-specific rules, based on the IP address of the target.
    pub operators: Vec<Operator>,
}

impl Rules {
    /// Load in rules from .md files
    fn load() -> Rules {
        Rules {
            iata_stoplist: tokens(include_str!("../../rules/iata-stoplist.md"))
                .map(|t| t.to_lowercase())
                .collect(),
            iata_aliases: table(include_str!("../../rules/iata-aliases.md"), 2)
                .map(|r| (r[0].to_uppercase(), r[1].to_uppercase()))
                .collect(),
            short_cities: tokens(include_str!("../../rules/short-cities.md"))
                .map(|t| t.to_lowercase())
                .collect(),
            city_stoplist: tokens(include_str!("../../rules/city-stoplist.md"))
                .map(|t| t.to_lowercase())
                .collect(),
            city_aliases: table(include_str!("../../rules/city-aliases.md"), 2)
                .map(|r| (r[0].to_lowercase(), r[1].clone()))
                .collect(),
            country_aliases: table(include_str!("../../rules/country-aliases.md"), 2)
                .map(|r| (r[0].to_uppercase(), r[1].to_uppercase()))
                .collect(),
            exchanges: table(include_str!("../../rules/exchanges.md"), 4)
                .map(|r| {
                    let exchange = Exchange {
                        place: CityRef {
                            city: r[1].clone(),
                            country: r[2].clone(),
                            coords: None,
                        },
                        is_global: is_true(&r[3]),
                    };
                    (r[0].to_lowercase(), exchange)
                })
                .collect(),
            cloud_regions: table(include_str!("../../rules/cloud-regions.md"), 3)
                .map(|r| {
                    (
                        r[0].to_lowercase(),
                        CityRef {
                            city: r[1].clone(),
                            country: r[2].clone(),
                            coords: None,
                        },
                    )
                })
                .collect(),
            metros: table(include_str!("../../rules/metros.md"), 3)
                .map(|r| {
                    (
                        r[0].to_uppercase(),
                        CityRef {
                            city: r[1].clone(),
                            country: r[2].clone(),
                            coords: None,
                        },
                    )
                })
                .collect(),
            operators: operators(include_str!("../../rules/operators.md")),
        }
    }
}

// ---------------------------------------------------------------------------
// Markdown parsing
// ---------------------------------------------------------------------------

/// Parse "token list" files, i.e., white-space separated words.
/// Supports comments (`#`)
fn tokens(md: &str) -> impl Iterator<Item = String> + '_ {
    let mut in_block = false;
    md.lines()
        .filter_map(move |line| {
            if line.trim_start().starts_with("```") {
                in_block = !in_block;
                return None;
            }
            in_block.then(|| line.split('#').next().unwrap_or(""))
        })
        .flat_map(|content| content.split_whitespace().map(str::to_string))
}

/// Parse .md table cells
/// Skips `---|---|` separators
fn row_cells(line: &str) -> Option<Vec<String>> {
    let line = line.trim();
    if !line.starts_with('|') {
        return None;
    }
    let cells: Vec<String> = line
        .trim_matches('|')
        .split('|')
        .map(|c| c.trim().trim_matches('`').trim().to_string())
        .collect();
    // Skip table separators
    let is_separator = cells
        .iter()
        .all(|c| !c.is_empty() && c.chars().all(|ch| ch == '-' || ch == ':'));
    (!is_separator).then_some(cells)
}

/// Parse a .md table. Optional columns are skipped (based on the `columns` usize)
fn table(md: &str, columns: usize) -> impl Iterator<Item = Vec<String>> + '_ {
    md.lines()
        .filter_map(row_cells)
        .skip(1)
        .map(move |mut cells| {
            if cells.len() < columns {
                cells.resize(columns, String::new());
            }
            cells
        })
}

/// Whether a yes/no cell is `yes`
fn is_true(cell: &str) -> bool {
    match cell.trim().to_ascii_lowercase().as_str() {
        "yes" => true,
        "no" | "" => false,
        _ => false,
    }
}

/// Parse operator rules (`rules/operators.md`.
/// Each operator rule has its own table and additional sections like `IPs:` and `## Name`.
fn operators(md: &str) -> Vec<Operator> {
    let mut found: Vec<Operator> = Vec::new();
    let mut past_header = false;

    for line in md.lines() {
        // Parse the first line defining the Operator name
        if let Some(name) = line.trim().strip_prefix("## ") {
            found.push(Operator {
                name: name.trim().to_string(),
                ips: Vec::new(),
                labels: Vec::new(),
                codes: HashMap::new(),
            });
            past_header = false;
            continue;
        }

        let Some(operator) = found.last_mut() else {
            continue;
        };

        if let Some(rest) = line.trim().trim_start_matches('*').strip_prefix("Labels:") {
            // Parse Labels line (`**Labels:** *.nic.cz, gpdns-*`), the `*` of a pattern is part of it
            let patterns = rest
                .trim_start_matches('*')
                .split(|c: char| c == ',' || c.is_whitespace());
            operator
                .labels
                .extend(patterns.filter(|p| !p.is_empty()).map(str::to_lowercase));
        } else if let Some(rest) = line.trim().trim_start_matches('*').strip_prefix("IPs:") {
            // Parse IPs line (`**IPs:** 193.0.14.129, 2001:7fd::1, 194.0.12.0/24`)
            for text in rest
                .split(|c: char| c == ',' || c == '*' || c.is_whitespace())
                .filter(|s| !s.is_empty())
            {
                match IpPrefix::parse(text) {
                    Some(ip) => operator.ips.push(ip),
                    None => eprintln!(
                        "Warning: operators.md, {}: `{text}` is not an IP address or prefix",
                        operator.name
                    ),
                }
            }
        } else if let Some(cells) = row_cells(line) {
            if !std::mem::replace(&mut past_header, true) {
                // First value for the operator mapping (header)
                continue;
            }
            // Parse line containing operator specific geohint to place mapping
            if let [code, city, country, rest @ ..] = cells.as_slice() {
                // Optional `lat` and `lon` columns, for a place that is not in the cities dataset
                let coords = match rest {
                    [lat, lon, ..] if !lat.is_empty() || !lon.is_empty() => {
                        match (lat.parse(), lon.parse()) {
                            (Ok(lat), Ok(lon)) => Some((lat, lon)),
                            _ => {
                                eprintln!(
                                    "Warning: operators.md, {}: `{code}` has invalid coordinates `{lat}`, `{lon}`",
                                    operator.name
                                );
                                None
                            }
                        }
                    }
                    _ => None,
                };
                operator.codes.insert(
                    code.to_lowercase(),
                    CityRef {
                        city: city.clone(),
                        country: country.clone(),
                        coords,
                    },
                );
            }
        }
    }
    found.retain(|o| !o.ips.is_empty() || !o.labels.is_empty());
    found
}
