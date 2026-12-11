//! RTT plausibility: ruling out places a label cannot be at (in case of a speed-of-light violation).

use super::reading::Hint;
use crate::geo::{FIBER_RI, SPEED_OF_LIGHT, haversine_distance};

/// The lowest RTT a vantage point measured for replies carrying a label.
#[derive(Debug, Clone, Copy)]
pub struct VpRtt {
    /// Vantage point coordinates in degrees.
    pub lat: f32,
    pub lon: f32,
    /// Lowest round-trip time in milliseconds.
    pub rtt: f32,
}

/// Keep the hints whose place every vantage point could have reached within its RTT.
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
                let max_km = vp.rtt * 0.001 * SPEED_OF_LIGHT / FIBER_RI / 2.0;
                haversine_distance(vp.lat.to_radians(), vp.lon.to_radians(), lat, lon) <= max_km
            })
        })
        .cloned()
        .collect()
}
