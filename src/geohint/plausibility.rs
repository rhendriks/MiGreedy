//! RTT plausibility: ruling out places a label cannot be at (in case of a speed-of-light violation).

use super::reading::Hint;
use crate::geo::{FIBER_RI, SPEED_OF_LIGHT, haversine_distance};

/// The lowest RTT a vantage point measured for replies carrying a label.
#[derive(Debug, Clone)]
pub struct VpRtt {
    /// VP hostname
    pub hostname: String,
    /// VP coordinates in degrees
    pub lat: f32,
    pub lon: f32,
    /// Lowest RTT observed in milliseconds
    pub rtt: f32,
}

/// The furthest a site can be from a vantage point (km) given the RTT (ms) of its reply.
/// TODO already defined elsewhere?
pub fn radius_km(rtt: f32) -> f32 {
    rtt * 0.001 * SPEED_OF_LIGHT / FIBER_RI / 2.0
}

/// RTT slack to account for locations that are not exactly at the reported location.
pub const RTT_SLACK_KM: f32 = 100.0;

/// Keep the hints whose place every vantage point could have reached within its RTT
/// (plus [`RTT_SLACK_KM`], as the target may not be exactly at the reported place).
///
/// Places without coordinates (a country) cannot be checked and are kept.
///
/// # Arguments
/// * `hints` - Readings of a label (see [`candidates`](super::candidates)).
/// * `observations` - For each vantage point that saw the label, its lowest RTT.
pub fn plausible(hints: &[Hint], observations: &[VpRtt]) -> Vec<Hint> {
    hints
        .iter()
        .filter(|hint| {
            let Some((lat, lon)) = hint.place.coords else { return true };
            let (lat, lon) = (lat.to_radians(), lon.to_radians());
            observations.iter().all(|vp| {
                haversine_distance(vp.lat.to_radians(), vp.lon.to_radians(), lat, lon) <= radius_km(vp.rtt) + RTT_SLACK_KM
            })
        })
        .cloned()
        .collect()
}
