pub const PALM_INPUT_SIZE: usize = 192;
pub const NUM_PALM_ANCHORS: usize = 2016;

/// Normalized `[0, 1]` anchor center in the `192 x 192` palm detection letterbox space.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SsdAnchor {
    pub cx: f32,
    pub cy: f32,
}

/// Generates the deterministic 2016 MediaPipe SSD palm anchor grid:
/// - Feature map 0: `24 x 24`, 2 anchors per cell (`1152`)
/// - Feature map 1: `12 x 12`, 6 anchors per cell (`864`)
#[must_use]
pub fn generate_palm_anchors() -> Vec<SsdAnchor> {
    let mut anchors = Vec::with_capacity(NUM_PALM_ANCHORS);
    for &(grid_size, per_cell) in &[(24usize, 2usize), (12usize, 6usize)] {
        let g = grid_size as f32;
        for row in 0..grid_size {
            let cy = (row as f32 + 0.5) / g;
            for col in 0..grid_size {
                let cx = (col as f32 + 0.5) / g;
                for _ in 0..per_cell {
                    anchors.push(SsdAnchor { cx, cy });
                }
            }
        }
    }
    anchors
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn palm_anchors_count_is_2016_and_within_unit_bounds() {
        let anchors = generate_palm_anchors();
        assert_eq!(anchors.len(), 2016);
        for anchor in &anchors {
            assert!(anchor.cx > 0.0 && anchor.cx < 1.0);
            assert!(anchor.cy > 0.0 && anchor.cy < 1.0);
        }
        // First 2 anchors come from 24x24 cell (0, 0).
        assert!((anchors[0].cx - 0.5 / 24.0).abs() < 1e-6);
        assert!((anchors[0].cy - 0.5 / 24.0).abs() < 1e-6);
        assert_eq!(anchors[0], anchors[1]);

        // Last 6 anchors come from 12x12 cell (11, 11).
        let last = anchors[2015];
        assert!((last.cx - 11.5 / 12.0).abs() < 1e-6);
        assert!((last.cy - 11.5 / 12.0).abs() < 1e-6);
    }
}
