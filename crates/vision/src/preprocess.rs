use std::f32::consts::{FRAC_PI_2, PI};

use airbornesis_core::{Vec2, Vec3};

use crate::anchors::PALM_INPUT_SIZE;
use crate::error::VisionError;
use crate::palm::PalmDetection;

pub const HAND_INPUT_SIZE: usize = 224;
pub const PALM_TENSOR_LEN: usize = PALM_INPUT_SIZE * PALM_INPUT_SIZE * 3;
pub const HAND_TENSOR_LEN: usize = HAND_INPUT_SIZE * HAND_INPUT_SIZE * 3;

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LetterboxParams {
    pub scale: f32,
    pub pad_x: f32,
    pub pad_y: f32,
    pub src_width: u32,
    pub src_height: u32,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HandRoi {
    pub center_x: f32,
    pub center_y: f32,
    pub size: f32,
    pub angle_rad: f32,
}

impl HandRoi {
    /// Derives the Stage-2 oriented crop from a Stage-1 palm detection box and keypoints.
    #[must_use]
    pub fn from_palm_detection(det: &PalmDetection) -> Self {
        let wrist = det.keypoints[0];
        let middle_mcp = det.keypoints[2];
        let angle_rad = compute_hand_angle(wrist, middle_mcp);

        let size = 2.6 * det.width.max(det.height).max(16.0);
        let delta_y = -0.5 * det.height;
        // Shifting along rotated crop -y axis maps to (-delta_y*sin(theta), +delta_y*cos(theta)).
        let center_x = det.cx - delta_y * angle_rad.sin();
        let center_y = det.cy + delta_y * angle_rad.cos();

        Self {
            center_x,
            center_y,
            size,
            angle_rad,
        }
    }

    /// Derives the next-frame tracking ROI from previous unmirrored 21 landmarks.
    #[must_use]
    pub fn from_landmarks(points: &[Vec3; 21], img_width: u32, img_height: u32) -> Self {
        let w = img_width.max(1) as f32;
        let h = img_height.max(1) as f32;
        let wrist = Vec2::new(points[0].x * w, points[0].y * h);
        let middle_mcp = Vec2::new(points[9].x * w, points[9].y * h);
        let angle_rad = compute_hand_angle(wrist, middle_mcp);

        let cos_t = angle_rad.cos();
        let sin_t = angle_rad.sin();

        let mut u_min = f32::INFINITY;
        let mut u_max = f32::NEG_INFINITY;
        let mut v_min = f32::INFINITY;
        let mut v_max = f32::NEG_INFINITY;

        for p in points {
            let dx = p.x * w - wrist.x;
            let dy = p.y * h - wrist.y;
            let u = dx * cos_t + dy * sin_t;
            let v = -dx * sin_t + dy * cos_t;
            u_min = u_min.min(u);
            u_max = u_max.max(u);
            v_min = v_min.min(v);
            v_max = v_max.max(v);
        }

        let bw = (u_max - u_min).max(12.0);
        let bh = (v_max - v_min).max(12.0);
        let u_mid = 0.5 * (u_min + u_max);
        let v_mid = 0.5 * (v_min + v_max) - 0.1 * bh;

        let center_x = wrist.x + u_mid * cos_t - v_mid * sin_t;
        let center_y = wrist.y + u_mid * sin_t + v_mid * cos_t;
        let size = 2.0 * bw.max(bh);

        Self {
            center_x,
            center_y,
            size,
            angle_rad,
        }
    }

    /// Maps a crop pixel coordinate `(u, v) in [0, 224]^2` back to source camera pixel `(x, y)`.
    #[must_use]
    pub fn unproject_pixel(&self, u: f32, v: f32) -> Vec2 {
        let tilde_u = (u / HAND_INPUT_SIZE as f32 - 0.5) * self.size;
        let tilde_v = (v / HAND_INPUT_SIZE as f32 - 0.5) * self.size;
        let cos_t = self.angle_rad.cos();
        let sin_t = self.angle_rad.sin();
        Vec2::new(
            self.center_x + tilde_u * cos_t - tilde_v * sin_t,
            self.center_y + tilde_u * sin_t + tilde_v * cos_t,
        )
    }
}

#[must_use]
pub fn wrap_angle_pi(angle: f32) -> f32 {
    angle - 2.0 * PI * ((angle + PI) / (2.0 * PI)).floor()
}

#[must_use]
pub fn compute_hand_angle(wrist: Vec2, middle_mcp: Vec2) -> f32 {
    let dx = middle_mcp.x - wrist.x;
    let dy = middle_mcp.y - wrist.y;
    wrap_angle_pi(FRAC_PI_2 - (-dy).atan2(dx))
}

#[must_use]
pub fn unletterbox_point(u: f32, v: f32, params: &LetterboxParams) -> Vec2 {
    Vec2::new(
        (u - params.pad_x) / params.scale,
        (v - params.pad_y) / params.scale,
    )
}

pub fn letterbox_rgb24(
    rgb: &[u8],
    src_width: u32,
    src_height: u32,
    dst: &mut [f32],
) -> Result<LetterboxParams, VisionError> {
    validate_rgb24(rgb, src_width, src_height)?;
    if dst.len() != PALM_TENSOR_LEN {
        return Err(VisionError::ShapeMismatch {
            expected: format!("{PALM_TENSOR_LEN} floats (192x192x3)"),
            actual: format!("{} floats", dst.len()),
        });
    }

    let w = src_width as f32;
    let h = src_height as f32;
    let scale = (PALM_INPUT_SIZE as f32 / w).min(PALM_INPUT_SIZE as f32 / h);
    let w_prime = ((scale * w).floor() as usize).clamp(1, PALM_INPUT_SIZE);
    let h_prime = ((scale * h).floor() as usize).clamp(1, PALM_INPUT_SIZE);
    let pad_x = (PALM_INPUT_SIZE - w_prime) / 2;
    let pad_y = (PALM_INPUT_SIZE - h_prime) / 2;

    dst.fill(0.0);

    let max_x = (src_width - 1) as f32;
    let max_y = (src_height - 1) as f32;
    let inv_scale = 1.0 / scale;

    for v in 0..h_prime {
        let ys = ((v as f32 + 0.5) * inv_scale - 0.5).clamp(0.0, max_y);
        let dst_row = (pad_y + v) * PALM_INPUT_SIZE;
        for u in 0..w_prime {
            let xs = ((u as f32 + 0.5) * inv_scale - 0.5).clamp(0.0, max_x);
            let out_idx = (dst_row + pad_x + u) * 3;
            let sample = sample_bilinear_rgb(rgb, src_width as usize, src_height as usize, xs, ys);
            dst[out_idx] = sample[0];
            dst[out_idx + 1] = sample[1];
            dst[out_idx + 2] = sample[2];
        }
    }

    Ok(LetterboxParams {
        scale,
        pad_x: pad_x as f32,
        pad_y: pad_y as f32,
        src_width,
        src_height,
    })
}

pub fn warp_roi_rgb24(
    rgb: &[u8],
    src_width: u32,
    src_height: u32,
    roi: &HandRoi,
    dst: &mut [f32],
) -> Result<(), VisionError> {
    validate_rgb24(rgb, src_width, src_height)?;
    if !roi.center_x.is_finite()
        || !roi.center_y.is_finite()
        || !roi.size.is_finite()
        || !roi.angle_rad.is_finite()
    {
        return Err(VisionError::InvalidFrame("non-finite hand ROI".to_string()));
    }
    if dst.len() != HAND_TENSOR_LEN {
        return Err(VisionError::ShapeMismatch {
            expected: format!("{HAND_TENSOR_LEN} floats (224x224x3)"),
            actual: format!("{} floats", dst.len()),
        });
    }

    let cos_t = roi.angle_rad.cos();
    let sin_t = roi.angle_rad.sin();
    let inv_n = 1.0 / HAND_INPUT_SIZE as f32;
    let w_max = src_width as f32 - 0.5;
    let h_max = src_height as f32 - 0.5;
    let w_clamp = (src_width - 1) as f32;
    let h_clamp = (src_height - 1) as f32;

    for v in 0..HAND_INPUT_SIZE {
        let tilde_v = ((v as f32 + 0.5) * inv_n - 0.5) * roi.size;
        let row_x = roi.center_x - tilde_v * sin_t;
        let row_y = roi.center_y + tilde_v * cos_t;
        let row_base = v * HAND_INPUT_SIZE;

        for u in 0..HAND_INPUT_SIZE {
            let tilde_u = ((u as f32 + 0.5) * inv_n - 0.5) * roi.size;
            let xs = row_x + tilde_u * cos_t;
            let ys = row_y + tilde_u * sin_t;
            let out_idx = (row_base + u) * 3;

            if xs < -0.5 || xs > w_max || ys < -0.5 || ys > h_max {
                dst[out_idx] = 0.0;
                dst[out_idx + 1] = 0.0;
                dst[out_idx + 2] = 0.0;
            } else {
                let sample = sample_bilinear_rgb(
                    rgb,
                    src_width as usize,
                    src_height as usize,
                    xs.clamp(0.0, w_clamp),
                    ys.clamp(0.0, h_clamp),
                );
                dst[out_idx] = sample[0];
                dst[out_idx + 1] = sample[1];
                dst[out_idx + 2] = sample[2];
            }
        }
    }

    Ok(())
}

fn validate_rgb24(rgb: &[u8], width: u32, height: u32) -> Result<(), VisionError> {
    if width == 0 || height == 0 {
        return Err(VisionError::InvalidFrame(
            "frame width and height must be non-zero".to_string(),
        ));
    }
    let expected = (width as usize)
        .checked_mul(height as usize)
        .and_then(|px| px.checked_mul(3))
        .ok_or_else(|| VisionError::InvalidFrame("frame dimensions overflow".to_string()))?;
    if rgb.len() != expected {
        return Err(VisionError::InvalidFrame(format!(
            "expected {expected} RGB24 bytes for {width}x{height}, got {}",
            rgb.len()
        )));
    }
    Ok(())
}

#[inline]
fn sample_bilinear_rgb(rgb: &[u8], width: usize, height: usize, xs: f32, ys: f32) -> [f32; 3] {
    let x0 = xs.floor() as usize;
    let y0 = ys.floor() as usize;
    let x1 = (x0 + 1).min(width - 1);
    let y1 = (y0 + 1).min(height - 1);
    let fx = xs - x0 as f32;
    let fy = ys - y0 as f32;

    let w00 = (1.0 - fx) * (1.0 - fy);
    let w10 = fx * (1.0 - fy);
    let w01 = (1.0 - fx) * fy;
    let w11 = fx * fy;

    let i00 = (y0 * width + x0) * 3;
    let i10 = (y0 * width + x1) * 3;
    let i01 = (y1 * width + x0) * 3;
    let i11 = (y1 * width + x1) * 3;

    const INV_255: f32 = 1.0 / 255.0;
    [
        (rgb[i00] as f32 * w00
            + rgb[i10] as f32 * w10
            + rgb[i01] as f32 * w01
            + rgb[i11] as f32 * w11)
            * INV_255,
        (rgb[i00 + 1] as f32 * w00
            + rgb[i10 + 1] as f32 * w10
            + rgb[i01 + 1] as f32 * w01
            + rgb[i11 + 1] as f32 * w11)
            * INV_255,
        (rgb[i00 + 2] as f32 * w00
            + rgb[i10 + 2] as f32 * w10
            + rgb[i01 + 2] as f32 * w01
            + rgb[i11 + 2] as f32 * w11)
            * INV_255,
    ]
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::f32::consts::{FRAC_PI_2, PI};

    #[test]
    fn letterbox_preserves_aspect_and_unletterboxes_accurately() {
        let w = 640u32;
        let h = 480u32;
        let mut rgb = vec![0u8; (w * h * 3) as usize];
        // Bright pixel at (320, 240)
        let idx = ((240 * w + 320) * 3) as usize;
        rgb[idx] = 255;

        let mut dst = vec![0.0f32; PALM_TENSOR_LEN];
        let params = letterbox_rgb24(&rgb, w, h, &mut dst).expect("letterbox");
        assert!((params.scale - 192.0 / 640.0).abs() < 1e-6);
        assert_eq!(params.pad_x, 0.0);
        assert_eq!(params.pad_y, 24.0);

        let pt = unletterbox_point(96.0, 96.0, &params);
        assert!((pt.x - 320.0).abs() < 1e-4);
        assert!((pt.y - 240.0).abs() < 1e-4);
    }

    #[test]
    fn affine_warp_round_trip_accuracy_under_half_pixel() {
        let w = 640u32;
        let h = 480u32;

        for &angle in &[0.0_f32, FRAC_PI_2, -FRAC_PI_2, 0.7, -PI / 3.0] {
            let roi = HandRoi {
                center_x: 320.0,
                center_y: 240.0,
                size: 200.0,
                angle_rad: angle,
            };

            // Ground truth source pixel placed via unproject_pixel from crop (140.25, 72.75).
            let target_u = 140.25f32;
            let target_v = 72.75f32;
            let src_pt = roi.unproject_pixel(target_u, target_v);

            // Paint a smooth 2D Gaussian peak centered at exact float (src_pt.x, src_pt.y).
            let mut rgb = vec![0u8; (w * h * 3) as usize];
            for y in 0..h {
                for x in 0..w {
                    let dx = x as f32 - src_pt.x;
                    let dy = y as f32 - src_pt.y;
                    let val = (255.0 * (-(dx * dx + dy * dy) / 6.0).exp()).round() as u8;
                    let i = ((y * w + x) * 3) as usize;
                    rgb[i] = val;
                    rgb[i + 1] = val;
                    rgb[i + 2] = val;
                }
            }

            let mut crop = vec![0.0f32; HAND_TENSOR_LEN];
            warp_roi_rgb24(&rgb, w, h, &roi, &mut crop).expect("warp");

            // Sub-pixel centroid of peak in the 224x224 crop.
            let mut sum_w = 0.0f32;
            let mut sum_u = 0.0f32;
            let mut sum_v = 0.0f32;
            for v in 0..HAND_INPUT_SIZE {
                for u in 0..HAND_INPUT_SIZE {
                    let val = crop[(v * HAND_INPUT_SIZE + u) * 3];
                    if val > 0.3 {
                        sum_w += val;
                        sum_u += val * (u as f32 + 0.5);
                        sum_v += val * (v as f32 + 0.5);
                    }
                }
            }
            assert!(sum_w > 1.0, "peak missing in warped crop for angle {angle}");
            let est_u = sum_u / sum_w;
            let est_v = sum_v / sum_w;

            let recovered = roi.unproject_pixel(est_u, est_v);
            let err_px = recovered.distance(src_pt);
            assert!(
                err_px < 0.5,
                "affine round-trip error {err_px} px >= 0.5 px at angle {angle}"
            );
        }
    }

    #[test]
    fn palm_roi_shifts_toward_fingertips_for_rotated_hand() {
        let mut kps = [Vec2::ZERO; 7];
        kps[0] = Vec2::new(200.0, 240.0); // wrist
        kps[2] = Vec2::new(300.0, 240.0); // middle MCP pointing RIGHT (+x)
        let det = PalmDetection {
            score: 0.95,
            cx: 250.0,
            cy: 240.0,
            width: 80.0,
            height: 80.0,
            keypoints: kps,
        };
        let roi = HandRoi::from_palm_detection(&det);
        assert!((roi.angle_rad - FRAC_PI_2).abs() < 1e-4);
        // Fingertips are further RIGHT (+x), so shifted ROI center must have center_x > det.cx.
        assert!(roi.center_x > det.cx + 20.0);
    }

    #[test]
    fn landmarks_roi_encloses_all_21_points() {
        let mut pts = [Vec3::ZERO; 21];
        pts[0] = Vec3::new(0.50, 0.70, 0.0);
        pts[9] = Vec3::new(0.50, 0.50, 0.0);
        pts[8] = Vec3::new(0.45, 0.35, 0.0);
        pts[20] = Vec3::new(0.60, 0.45, 0.0);

        let roi = HandRoi::from_landmarks(&pts, 640, 480);
        assert!(roi.size >= 300.0);
        assert!(roi.angle_rad.abs() < 1e-4);
    }
}
