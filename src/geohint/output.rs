//! Geohints as output records, in the same format as the latency-based geolocation.

use super::plausibility::{VpRtt, radius_km};
use super::reading::Hint;
use crate::model::OutputRecord;

/// The output record for the place a label of a target names.
///
/// Contains the VP with the lowest RTT for the given label, target pair.
///
/// Ambiguous results (more than one location for a label) are skipped.
/// A place without coordinates (a country) has limited information.
///
/// With `accuracy`, `num_constraints` is the number of VPs the place was checked against.
/// `candidate_diameter` is only set for places without coordinates.
///
/// # Arguments
/// * `addr` - Target the label was received from.
/// * `label` - The label that named the places.
/// * `hints` - The (plausible and strongest) hints of the label; one place for a record.
/// * `vps` - VPs that saw the label from the target, with their lowest RTTs.
/// * `accuracy` - Whether the accuracy columns are written.
pub fn records(addr: &str, label: &str, hints: &[Hint], vps: &[VpRtt], accuracy: bool) -> Option<OutputRecord> {
    // Only write a location for the label if it finds a single one (no ambiguity)
    // TODO will this work if there are multiple hints but the RTT plausibility clause finds only one
    let [hint] = hints else { return None };
    let tightest = vps.iter().min_by(|a, b| a.rtt.total_cmp(&b.rtt))?;
    let radius = radius_km(tightest.rtt);
    let place = &hint.place;
    let located = place.coords.is_some();
    Some(OutputRecord {
        target: std::sync::Arc::from(addr),
        vp: tightest.hostname.clone(),
        vp_lat: tightest.lat,
        vp_lon: tightest.lon,
        radius,
        pop_iata: (!place.id.is_empty()).then(|| place.id.clone()),
        pop_lat: place.coords.map(|(lat, _)| lat),
        pop_lon: place.coords.map(|(_, lon)| lon),
        pop_city: (!place.city.is_empty()).then(|| place.city.clone()),
        pop_cc: Some(place.country.clone()),
        candidate_diameter: (accuracy && !located).then_some(radius * 2.0),
        num_constraints: (accuracy && located).then_some(vps.len() as u16),
        label: Some(label.to_string()),
    })
}
