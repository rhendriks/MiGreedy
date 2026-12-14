//! # MiGreedy
//!
//! A fast, parallel improved version of the [iGreedy](https://github.com/fp7mplane/demo-infra/tree/master/igreedy)
//! algorithm for large-scale anycast-aware geolocation and is
//! used to produce daily anycast censuses, [publicly available](https://github.com/ut-dacs/anycast-census).
//!
//! Given latency (RTT) measurements from geographically dispersed vantage points,
//! MiGreedy detects whether a target is anycast and geolocates its sites:
//!
//! * Each measurement is turned into a disc bounding the target's possible location
//!   (Great-Circle-Distance, see [`geo`]).
//! * Discs that cannot cover the same location are collected into a maximum
//!   independent set (MIS); more than one MIS disc means the target is anycast.
//! * Each MIS cluster is geolocated to the best city (or airport) inside the
//!   intersection of its discs, scored on population and distance (see [`analyzer`]).
//!
//! Measurements must contain the following columns `addr, hostname, rtt`.
//! They also need `lat, lon` which can be additional columns
//! or extracted using a VPs file (`--vps`, see [`vps`]).
//!
//! * a .csv, .csv.gz or .parquet file (`--input`, see [`io`]).
//!
//! We also support RIPE Atlas measurements fetched over the API (`--atlas`, see [`atlas`]);
//! and scheduling new ones (`--measure`).
//!
//! Results are written as .csv.gz (default), .csv, or .parquet (see [`io`]).
mod analyzer;
mod atlas;
mod config;
mod dns;
mod geo;
mod geohint;
mod inaccurate;
mod io;
mod model;
mod probes;
mod vps;

use anyhow::{Result, bail};
use chrono::{SecondsFormat, Utc};
use clap::builder::RangedU64ValueParser;
use clap::{ArgAction, ArgGroup, ArgMatches, Command, arg, value_parser};
use indicatif::ParallelProgressIterator;
use rayon::prelude::*;
use rstar::RTree;
use std::collections::{HashMap, HashSet};
use std::fs::File;
use std::io::Cursor;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Duration;

use analyzer::AnycastAnalyzer;
use atlas::{
    AtlasClient, DnsQuery, MeasureOptions, ProbeChoice, fetch_atlas_labels, fetch_atlas_measurement, parse_atlas_id,
    run_measurement,
};
use io::{
    EMBEDDED_AIRPORTS, EMBEDDED_CITIES, PARQUET_FORMAT_VERSION, decompress_gz, load_airports,
    label_observations, load_input_data, load_label_data, progress_bar, validate_output_addresses, write_results,
};
use model::{Airport, Disc, OutputRecord};
use probes::parse_probe_list;
use vps::VpTable;

#[cfg(target_env = "musl")]
#[global_allocator]
static GLOBAL: mimalloc::MiMalloc = mimalloc::MiMalloc;

fn main() -> Result<()> {
    let start_time = Utc::now();

    // Parse the command-line arguments
    let matches = parse_cmd();

    let input = matches.get_one::<PathBuf>("input");
    let output = matches.get_one::<PathBuf>("output");
    let atlas = matches.get_one::<String>("atlas");
    let vps = matches.get_one::<PathBuf>("vps");
    let measure: Option<Vec<String>> = matches
        .get_many::<String>("measure")
        .map(|targets| targets.cloned().collect());

    let dataset = matches.get_one::<String>("dataset").unwrap();
    let min_pop = *matches.get_one::<u32>("min_pop").unwrap();
    let pop_ratio = *matches.get_one::<f32>("pop_ratio").unwrap();
    let alpha = *matches.get_one::<f32>("alpha").unwrap();
    let threshold = *matches.get_one::<u32>("threshold").unwrap();
    let is_anycast = matches.get_flag("anycast");
    let is_accuracy = matches.get_flag("accuracy");
    let is_dry_run = matches.get_flag("dry_run");
    let include_inaccurate = matches.get_flag("include_inaccurate_probes");
    let is_geohint = matches.get_flag("geohint");
    let api_key = matches.get_one::<String>("api_key");

    let is_save_key = matches.get_flag("save_api_key");
    if is_save_key {
        let path = config::save_key(api_key.map(String::as_str).unwrap_or_default())?;
        println!("Stored the RIPE Atlas API key in {}.", path.display());
    }

    let has_source = input.is_some() || atlas.is_some() || measure.is_some();
    if !has_source {
        if is_save_key {
            return Ok(());
        }
        bail!("No input source given: pass one of --input, --atlas or --measure (see --help).");
    }

    // Get optional RIPE Atlas ID
    let atlas_id = match atlas {
        Some(atlas_input) => Some(parse_atlas_id(atlas_input)?),
        None => None,
    };

    // Reject a run with nowhere to write before spending any time on it.
    if output.is_none() && atlas_id.is_none() && measure.is_none() {
        bail!("--output is required when using --input.");
    }

    // Probes with inaccurate locations are left out of RIPE Atlas runs
    let excluded = if include_inaccurate || measure.is_none() {
        HashSet::new()
    } else {
        inaccurate::load(None)
    };

    // A new RIPE Atlas measurement runs first
    let measured = match measure {
        Some(ref targets) => {
            // A dry run only reads public data, so it needs no key.
            let key = if is_dry_run {
                None
            } else {
                Some(config::resolve_key(api_key.map(String::as_str))?)
            };
            let client = AtlasClient::new(key)?;
            let options = MeasureOptions {
                targets: targets.clone(),
                probes: match matches.get_one::<String>("probes") {
                    Some(list) => ProbeChoice::Explicit(parse_probe_list(list)?),
                    None => ProbeChoice::Spread(*matches.get_one::<usize>("num_probes").unwrap()),
                },
                packets: *matches.get_one::<u8>("packets").unwrap(),
                // With --geohint the targets are asked for a label
                query: is_geohint.then(|| {
                    let name = matches.get_one::<String>("dns_query").map_or("hostname.bind", String::as_str);
                    DnsQuery::parse(name).expect("validated by clap")
                }),
                timeout: Duration::from_secs(
                    *matches.get_one::<u64>("measurement_timeout").unwrap(),
                ),
                excluded: excluded.clone(),
                dry_run: is_dry_run,
            };
            match run_measurement(&client, &options, threshold)? {
                Some(result) => Some(result),
                // --dry_run reports the probe selection and schedules nothing
                None => return Ok(()),
            }
        }
        None => None,
    };
    let (measured_ids, measured_df) = match measured {
        Some((ids, df)) => (Some(ids), Some(df)),
        None => (None, None),
    };

    // Load the vantage point coordinates, if one was given
    let vp_table = match vps {
        Some(path) => {
            println!("Loading vantage points from: {:?}", path);
            let table = VpTable::load(path)?;
            if table.len() == 0 {
                bail!("No usable vantage points in {:?}.", path);
            }
            let notes: Vec<String> = [
                (table.duplicates > 0).then(|| format!("{} duplicate", table.duplicates)),
                (table.malformed > 0).then(|| format!("{} malformed", table.malformed)),
            ]
            .into_iter()
            .flatten()
            .collect();
            if notes.is_empty() {
                println!("Loaded {} vantage points.", table.len());
            } else {
                println!(
                    "Loaded {} vantage points ({} line(s) skipped).",
                    table.len(),
                    notes.join(", ")
                );
            }
            Some(table)
        }
        None => None,
    };

    // Geolocate using labels (e.g., CHAOS id.server, hostname.bind, NSID, rDNS)
    if is_geohint {
        // Labels come from a file, an existing RIPE Atlas DNS measurement, or a new one
        let (labels, source) = if let Some(input_path) = input {
            println!("Loading labels from: {:?}", input_path);
            let labels = load_label_data(input_path, vp_table.as_ref())?;
            (labels, ("input".to_string(), input_path.display().to_string()))
        } else if let Some(id) = atlas_id {
            let labels = fetch_atlas_labels(id, !include_inaccurate)?;
            (labels, ("atlas_measurements".to_string(), format!("[{id}]")))
        } else if let (Some(df), Some(ids)) = (measured_df, &measured_ids) {
            (df, ("atlas_measurements".to_string(), serde_json::to_string(ids)?))
        } else {
            bail!("--geohint needs --input, --atlas or --measure.");
        };
        let lookup = geohint::GeoLookup::embedded()?;

        // For each target, label pair get the lowest RTT observation for each VP that sees that label
        let observations = label_observations(&labels)?;

        // For each unique label seen get the inferred location based on the hints
        let mut readings: HashMap<&str, Vec<geohint::Hint>> = HashMap::new();
        let mut results: Vec<OutputRecord> = Vec::new();
        let mut examples = Vec::new();
        let mut ruled_out = Vec::new();
        let mut named = 0;
        let mut ambiguous = 0;
        for ((addr, label), vps) in &observations {
            let all = readings.entry(label).or_insert_with(|| geohint::candidates(label, &lookup));
            let hints = geohint::strongest(&geohint::plausible(all, vps));
            let unchecked = geohint::strongest(all);
            results.extend(geohint::records(addr, label, &hints, vps, is_accuracy));
            // Report labels where the RTT changed the outcome
            if hints.len() != unchecked.len() || hints.iter().zip(&unchecked).any(|(a, b)| a.place.key != b.place.key) {
                let places = |hints: &[geohint::Hint]| hints.iter().map(|h| h.place.label.clone()).collect::<Vec<_>>().join(" | ");
                ruled_out.push(format!("  {addr} {label}: {} -> {}", places(&unchecked), places(&hints)));
            }
            if hints.len() > 1 {
                ambiguous += 1;
            }
            if hints.len() != 1 {
                continue;
            }
            named += 1;
            if examples.len() < 10 {
                let places: Vec<&str> = hints.iter().map(|h| h.place.label.as_str()).collect();
                examples.push(format!("  {addr} {label} -> {}", places.join(" | ")));
            }
        }
        // TODO spammy lines?
        println!("{named} of {} labels of targets name a single plausible place ({ambiguous} name several, left unresolved), e.g.:", observations.len());
        examples.iter().for_each(|example| println!("{example}"));
        println!("RTT changed the outcome for {} labels of targets:", ruled_out.len());
        ruled_out.iter().take(10).for_each(|line| println!("{line}"));

        // Runs that fetched a measurement name their output after it
        let fetched_id = atlas_id.or_else(|| measured_ids.as_ref().and_then(|ids| ids.first().copied()));
        let output_path = match (output, fetched_id) {
            (Some(path), _) => path.clone(),
            (None, Some(id)) => PathBuf::from(format!("atlas_{id}.csv.gz")),
            (None, None) => bail!("--output is required when using --input."),
        };
        if results.is_empty() {
            println!("No geolocated sites found, no output file written.");
            return Ok(());
        }
        println!("Saving results to {:?}...", output_path);
        save_results(results, &output_path, source, start_time, &matches)?;
        println!("Results successfully saved.");
        return Ok(());
    }

    // Load in the airports/cities (optionally filtered by minimum population)
    let airports = match dataset.as_str() {
        "airports" => {
            println!("Using embedded airports dataset.");
            load_airports(Cursor::new(decompress_gz(EMBEDDED_AIRPORTS)?), 0)?
        }
        "cities" => {
            let filters: Vec<String> = [
                (min_pop > 0).then(|| format!("min pop: {}", min_pop)),
                (pop_ratio > 0.0).then(|| format!("relative: {}×max", pop_ratio)),
            ]
            .into_iter()
            .flatten()
            .collect();

            if filters.is_empty() {
                println!("Using embedded cities dataset.");
            } else {
                println!("Using embedded cities dataset ({}).", filters.join(", "));
            }
            load_airports(Cursor::new(decompress_gz(EMBEDDED_CITIES)?), min_pop)?
        }
        custom_path => {
            println!("Loading custom dataset from: {}", custom_path);
            load_airports(File::open(custom_path)?, min_pop)?
        }
    };
    println!("Loaded {} locations.", airports.len());

    // Build spatial r-tree for the locations
    println!("Building spatial index...");
    let airport_tree: RTree<Airport> = RTree::bulk_load(airports);
    println!(
        "Spatial index ready ({} locations indexed).",
        airport_tree.size()
    );

    // Load input data (CSV/Parquet file, or RIPE Atlas measurement)
    let in_df = if let Some(input_path) = input {
        println!("Loading input data from: {:?}", input_path);
        load_input_data(input_path, threshold, vp_table.as_ref())?
    } else if let Some(df) = measured_df {
        df
    } else {
        fetch_atlas_measurement(atlas_id.unwrap(), threshold, !include_inaccurate)?
    };

    // Runs that fetched or scheduled a measurement name their output after it.
    let output_path = match output {
        Some(p) => p.clone(),
        None => {
            let id =
                atlas_id.or_else(|| measured_ids.as_ref().and_then(|ids| ids.first().copied()));
            match id {
                Some(id) => PathBuf::from(format!("atlas_{}.csv.gz", id)),
                None => bail!("--output is required when using --input."),
            }
        }
    };

    // Ensure input addresses can be mapped to packed bytes
    validate_output_addresses(&in_df, &output_path)?;

    // One chunk per column, so reading a row by index is a direct lookup
    let mut in_df = in_df;
    in_df.rechunk_mut();

    // Create a group for each target address
    let groups_df = in_df.group_by(["addr"])?.groups()?;
    // Get the indices for each group
    let group_indices = groups_df.column("groups")?.list()?;

    let num_targets = group_indices.len();
    println!(
        "Starting parallel processing for {} targets...",
        num_targets
    );

    // Get a reference to all dataframe rows
    let target_col = in_df.column("addr")?.str()?;
    let hostname_col = in_df.column("hostname")?.str()?;
    let lat_rad_col = in_df.column("lat_rad")?.f32()?;
    let lon_rad_col = in_df.column("lon_rad")?.f32()?;
    let radius_col = in_df.column("radius")?.f32()?;

    // Create progress bar
    let pb = progress_bar(num_targets as u64)?;

    // Perform geolocation
    let results: Vec<OutputRecord> = (0..num_targets)
        .map(|i| group_indices.get_as_series(i)) // Iterate over each series of indices
        .par_bridge() // Bridge to Rayon's multi-thread processing
        .progress_with(pb) // Progress bar
        .filter_map(|opt_indices_series| {
            opt_indices_series.map(|indices_series| {
                // Row indices of this target's measurements in `in_df`
                let rows = indices_series.u32().unwrap();

                // Get a reference to the first target value (all the same)
                let first_row = rows.get(0).unwrap_or(0) as usize;
                let target_arc: Arc<str> = Arc::from(target_col.get(first_row).unwrap_or(""));

                // Build a Disc per measurement
                let discs: Vec<Disc> = rows
                    .into_no_null_iter()
                    .map(|row| {
                        let row = row as usize;
                        Disc {
                            target: Arc::clone(&target_arc),
                            hostname: hostname_col.get(row).unwrap_or("").to_string(),
                            lat: lat_rad_col.get(row).unwrap_or(0.0),
                            lon: lon_rad_col.get(row).unwrap_or(0.0),
                            radius: radius_col.get(row).unwrap_or(0.0),
                        }
                    })
                    .collect();

                // Run algorithm on the discs for this target, and return output
                let analyzer = AnycastAnalyzer::new(
                    discs,
                    &airport_tree,
                    alpha,
                    pop_ratio,
                    is_anycast,
                    is_accuracy,
                );
                analyzer.analyze()
            })
        })
        .flatten()
        .collect();

    println!(
        "Analysis complete. Found {} geolocated sites (unicast + anycast).",
        results.len()
    );

    // Free memory for writing results
    drop(groups_df);
    drop(in_df);
    drop(airport_tree);

    // Write results to path
    if !results.is_empty() {
        println!("Saving results to {:?}...", output_path);
        let source = match (input, atlas_id, &measured_ids) {
            (Some(path), _, _) => ("input".to_string(), path.display().to_string()),
            (None, Some(id), _) => ("atlas_measurements".to_string(), format!("[{id}]")),
            (None, None, ids) => (
                "atlas_measurements".to_string(),
                serde_json::to_string(ids)?,
            ),
        };
        save_results(results, &output_path, source, start_time, &matches)?;
        println!("Results successfully saved.");
    } else {
        println!("No geolocated sites found, no output file written.");
    }

    Ok(())
}

/// Write the results, with the run described in the file metadata (Parquet only).
///
/// # Arguments
/// * `results` - The records to write.
/// * `output_path` - File to write (`.csv`, `.csv.gz` or `.parquet`).
/// * `source` - Metadata entry naming where the measurements came from.
/// * `start_time` - Start of the run.
/// * `matches` - The command-line arguments (the options are recorded in the metadata).
fn save_results(
    results: Vec<OutputRecord>,
    output_path: &std::path::Path,
    source: (String, String),
    start_time: chrono::DateTime<Utc>,
    matches: &ArgMatches,
) -> Result<()> {
    let vps = matches.get_one::<PathBuf>("vps");
    let dataset = matches.get_one::<String>("dataset").unwrap();
    let min_pop = *matches.get_one::<u32>("min_pop").unwrap();
    let pop_ratio = *matches.get_one::<f32>("pop_ratio").unwrap();
    let alpha = *matches.get_one::<f32>("alpha").unwrap();
    let threshold = *matches.get_one::<u32>("threshold").unwrap();
    let is_anycast = matches.get_flag("anycast");
    let is_accuracy = matches.get_flag("accuracy");

    // Parquet file metadata describing this run (ignored for CSV)
    let mut metadata = vec![
        (
            "format_version".to_string(),
            PARQUET_FORMAT_VERSION.to_string(),
        ),
        (
            "tool_version".to_string(),
            env!("CARGO_PKG_VERSION").to_string(),
        ),
        (
            "start_time".to_string(),
            start_time.to_rfc3339_opts(SecondsFormat::Secs, false),
        ),
        (
            "end_time".to_string(),
            Utc::now().to_rfc3339_opts(SecondsFormat::Secs, false),
        ),
        source,
    ];
    if let Some(path) = vps {
        metadata.push(("vps".to_string(), path.display().to_string()));
    }
    metadata.extend([
        ("dataset".to_string(), dataset.clone()),
        ("min_pop".to_string(), min_pop.to_string()),
        ("pop_ratio".to_string(), pop_ratio.to_string()),
        ("alpha".to_string(), alpha.to_string()),
        ("threshold_ms".to_string(), threshold.to_string()),
        ("anycast_only".to_string(), is_anycast.to_string()),
        ("accuracy".to_string(), is_accuracy.to_string()),
    ]);
    write_results(results, output_path, is_accuracy, &metadata)?;
    Ok(())
}

/// Parse the command-line arguments.
///
/// Exactly one input source is used: `--input`, `--atlas` or `--measure`.
/// The `measurement` group holds everything that configures a live measurement, so
/// those options are rejected without `--measure` and alongside another source.
fn parse_cmd() -> ArgMatches {
    Command::new("migreedy")
        .version(env!("CARGO_PKG_VERSION"))
        .author("Remi Hendriks <remi.hendriks@utwente.nl>")
        .about("A fast, parallel improved version of the iGreedy algorithm for large-scale anycast-aware geolocation")
        .arg(arg!(-i --input <FILE> "Input CSV (optionally .gz) or .parquet file: addr,hostname,lat,lon,rtt (or addr,hostname,rtt with --vps)")
            .value_parser(value_parser!(PathBuf)))
        .arg(arg!(--atlas <ID> "RIPE Atlas measurement ID or URL"))
        .group(ArgGroup::new("source").args(["input", "atlas"]))
        .arg(arg!(--measure <TARGET> "Schedule RIPE Atlas ping measurements to these targets and geolocate the results (needs an API key)")
            .num_args(1..)
            .conflicts_with("source"))
        .arg(arg!(-o --output <PATH> "Path to write output, as .csv, .csv.gz or .parquet")
            .value_parser(value_parser!(PathBuf)))
        .arg(arg!(--vps <FILE> "Vantage point coordinates file: whitespace-separated 'hostname lat lon', no header")
            .value_parser(value_parser!(PathBuf))
            .conflicts_with_all(["atlas", "measure"]))
        .arg(arg!(-d --dataset <NAME> "Dataset to use: 'cities' (embedded), 'airports' (embedded), or path to custom CSV")
            .default_value("cities"))
        .arg(arg!(-m --min_pop <N> "Absolute minimum population threshold (filter cities at load time)")
            .value_parser(value_parser!(u32))
            .default_value("0"))
        .arg(arg!(-p --pop_ratio <RATIO> "Relative population threshold (0.0-1.0): keep cities with pop >= max_pop * ratio within each geolocation")
            .value_parser(value_parser!(f32))
            .default_value("0.0"))
        .arg(arg!(-a --alpha <ALPHA> "Alpha (population vs distance score tuning)")
            .value_parser(value_parser!(f32))
            .default_value("1.0"))
        .arg(arg!(-t --threshold <MS> "Discard disks with RTT > threshold")
            .value_parser(value_parser!(u32))
            .default_value("0"))
        .arg(arg!(--anycast "Only output anycast geolocations (skip unicast)").action(ArgAction::SetTrue))
        .arg(arg!(--accuracy "Include accuracy metrics: candidate_diameter (km) and num_constraints").action(ArgAction::SetTrue))
        .arg(arg!(--geohint "Geolocate using location hints in operator-named labels (DNS CHAOS `id.server`/`hostname.bind`, NSID, rDNS); input rows carry a `label` column")
            // TODO use a single column or multi-column (one for each CHAOS record + NSID)
            .action(ArgAction::SetTrue))
        .arg(arg!(--api_key <KEY> "RIPE Atlas API key with measurement creation permission (default: $MIGREEDY_ATLAS_KEY, else the stored key)"))
        .arg(arg!(--save_api_key "Store --api_key for later runs; can be used on its own to configure the key")
            .action(ArgAction::SetTrue)
            .requires("api_key"))
        .arg(arg!(--probes <IDS> "Probes to measure from: comma-separated IDs, or a file listing them")
            .conflicts_with("num_probes"))
        .arg(arg!(--num_probes <N> "Number of probes to select, spread for the widest global coverage")
            .value_parser(RangedU64ValueParser::<usize>::new().range(1..))
            .default_value("100"))
        .arg(arg!(--packets <N> "Ping packets sent per probe")
            .value_parser(RangedU64ValueParser::<u8>::new().range(1..))
            .default_value("1"))
        .arg(arg!(--measurement_timeout <SECONDS> "How long to wait for measurement results before using what has arrived")
            .value_parser(value_parser!(u64))
            .default_value("300"))
        .arg(arg!(--include_inaccurate_probes "Do not filter RIPE Atlas probes with an inaccurate location (the inaccurate probes list, and probes tagged system-auto-geoip-country)")
            .action(ArgAction::SetTrue))
        .arg(arg!(--dry_run "Select and report probes without scheduling anything").action(ArgAction::SetTrue))
        .arg(arg!(--dns_query <QUERY> "With --geohint, the DNS query that asks each target for a label (default: hostname.bind)")
            .value_parser(["hostname.bind", "id.server", "nsid"])
            .requires("geohint"))
        .group(ArgGroup::new("measurement")
            .multiple(true)
            .args(["probes", "num_probes", "packets", "measurement_timeout", "dry_run", "dns_query"])
            .requires("measure")
            .conflicts_with("source"))
        .get_matches()
}
