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
        Self::from_landmarks_with_scale(points, img_width, img_height, 2.0)
    }

    /// Derives the next-frame tracking ROI with a custom bounding-box scale multiplier.
    #[must_use]
    pub fn from_landmarks_with_scale(
        points: &[Vec3; 21],
        img_width: u32,
        img_height: u32,
        roi_scale: f32,
    ) -> Self {
        let w = img_width.max(1) as f32;
        let h = img_height.max(1) as f32;
        let wrist = Vec2::new(points[0].x * w, points[0].y * h);
        let angle_rad = compute_palm_basis_angle(points, img_width, img_height);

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
        let size = roi_scale.max(1.0) * bw.max(bh);

        Self {
            center_x,
            center_y,
            size,
            angle_rad,
        }
    }

    /// Derives the next-frame tracking ROI while damping single-frame rotation whips
    /// and lateral center jumps, without widening the `2.0x` crop scale.
    #[must_use]
    pub fn from_landmarks_stabilized(
        points: &[Vec3; 21],
        img_width: u32,
        img_height: u32,
        prev_roi: Option<Self>,
    ) -> Self {
        Self::from_landmarks_stabilized_with_scale(points, img_width, img_height, prev_roi, 2.0)
    }

    /// Stabilized tracking ROI helper with a configurable bounding-box scale multiplier.
    #[must_use]
    pub fn from_landmarks_stabilized_with_scale(
        points: &[Vec3; 21],
        img_width: u32,
        img_height: u32,
        prev_roi: Option<Self>,
        roi_scale: f32,
    ) -> Self {
        let raw = Self::from_landmarks_with_scale(points, img_width, img_height, roi_scale);
        let Some(prev) = prev_roi else {
            return raw;
        };
        if !prev.center_x.is_finite()
            || !prev.center_y.is_finite()
            || !prev.size.is_finite()
            || !prev.angle_rad.is_finite()
        {
            return raw;
        }

        const MAX_ANGLE_STEP_RAD: f32 = 14.0 * PI / 180.0;
        const UNTILT_ANGLE_STEP_RAD: f32 = 18.0 * PI / 180.0;
        let angle_delta = wrap_angle_pi(raw.angle_rad - prev.angle_rad);
        let smooth_untilt =
            raw.angle_rad.abs() < prev.angle_rad.abs() && angle_delta.abs() <= 24.0 * PI / 180.0;
        let (gain, max_step) = if smooth_untilt {
            (0.85, UNTILT_ANGLE_STEP_RAD)
        } else {
            (0.65, MAX_ANGLE_STEP_RAD)
        };
        let damped_step = (angle_delta * gain).clamp(-max_step, max_step);

        let center_dx = raw.center_x - prev.center_x;
        let center_dy = raw.center_y - prev.center_y;
        let shift_frac = center_dx.hypot(center_dy) / prev.size.max(1.0);
        let fast_t = ((shift_frac - 0.02) / (0.06 - 0.02)).clamp(0.0, 1.0);
        let smooth_t = fast_t * fast_t * (3.0 - 2.0 * fast_t);
        let center_gain = 0.72 + (0.95 - 0.72) * smooth_t;

        Self {
            center_x: prev.center_x + center_dx * center_gain,
            center_y: prev.center_y + center_dy * center_gain,
            size: (prev.size * 0.30 + raw.size * 0.70).max(raw.size),
            angle_rad: wrap_angle_pi(prev.angle_rad + damped_step),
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

    /// Maps a crop pixel coordinate `(u, v) in [0, crop_size)^2` back to source camera pixel.
    #[must_use]
    pub fn unproject_pixel_sized(&self, u: f32, v: f32, crop_size: usize) -> Vec2 {
        let inv = 1.0 / crop_size.max(1) as f32;
        let tilde_u = (u * inv - 0.5) * self.size;
        let tilde_v = (v * inv - 0.5) * self.size;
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

/// Computes hand up-axis orientation using symmetric rigid-palm MCP joints `[5, 9, 13]`
/// relative to wrist (`0`), falling back cleanly to `9` alone on sparse test fixtures.
#[must_use]
pub fn compute_palm_basis_angle(points: &[Vec3; 21], img_width: u32, img_height: u32) -> f32 {
    let w = img_width.max(1) as f32;
    let h = img_height.max(1) as f32;
    let wrist = Vec2::new(points[0].x * w, points[0].y * h);
    let mcp9 = Vec2::new(points[9].x * w, points[9].y * h);
    let s9 = wrist.distance(mcp9);
    if s9 <= 1e-3 {
        return compute_hand_angle(wrist, mcp9);
    }

    let mcp5 = Vec2::new(points[5].x * w, points[5].y * h);
    let mcp13 = Vec2::new(points[13].x * w, points[13].y * h);
    let has_5 = (points[5].x != 0.0 || points[5].y != 0.0)
        && (0.4 * s9..=1.8 * s9).contains(&wrist.distance(mcp5));
    let has_13 = (points[13].x != 0.0 || points[13].y != 0.0)
        && (0.4 * s9..=1.8 * s9).contains(&wrist.distance(mcp13));

    let basis = if has_5 && has_13 {
        mcp5 * 0.25 + mcp9 * 0.50 + mcp13 * 0.25
    } else {
        mcp9
    };
    compute_hand_angle(wrist, basis)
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
    validate_roi_and_frame(rgb, src_width, src_height, roi)?;
    if dst.len() != HAND_TENSOR_LEN {
        return Err(VisionError::ShapeMismatch {
            expected: format!("{HAND_TENSOR_LEN} floats (224x224x3)"),
            actual: format!("{} floats", dst.len()),
        });
    }

    warp_roi_into(
        rgb,
        src_width,
        src_height,
        roi,
        HAND_INPUT_SIZE,
        |out_idx, sample| {
            dst[out_idx] = sample[0];
            dst[out_idx + 1] = sample[1];
            dst[out_idx + 2] = sample[2];
        },
    );

    Ok(())
}

/// Warps an oriented `HandRoi` from an unmirrored RGB24 frame into a square
/// `dst_size × dst_size` upright RGB `u8` crop using the exact same affine math
/// and bilinear sampler as [`warp_roi_rgb24`].
#[cfg(feature = "dev-capture")]
pub fn warp_roi_rgb24_u8(
    rgb: &[u8],
    src_width: u32,
    src_height: u32,
    roi: &HandRoi,
    dst_size: usize,
    dst: &mut [u8],
) -> Result<(), VisionError> {
    validate_roi_and_frame(rgb, src_width, src_height, roi)?;
    if dst_size == 0 {
        return Err(VisionError::InvalidFrame(
            "crop destination size must be non-zero".to_string(),
        ));
    }
    let expected = dst_size
        .checked_mul(dst_size)
        .and_then(|px| px.checked_mul(3))
        .ok_or_else(|| VisionError::InvalidFrame("crop dimensions overflow".to_string()))?;
    if dst.len() != expected {
        return Err(VisionError::ShapeMismatch {
            expected: format!("{expected} bytes ({dst_size}x{dst_size}x3)"),
            actual: format!("{} bytes", dst.len()),
        });
    }

    warp_roi_into(
        rgb,
        src_width,
        src_height,
        roi,
        dst_size,
        |out_idx, sample| {
            dst[out_idx] = (sample[0] * 255.0).round().clamp(0.0, 255.0) as u8;
            dst[out_idx + 1] = (sample[1] * 255.0).round().clamp(0.0, 255.0) as u8;
            dst[out_idx + 2] = (sample[2] * 255.0).round().clamp(0.0, 255.0) as u8;
        },
    );

    Ok(())
}

/// Warps an oriented `HandRoi` from an unmirrored RGB24 frame into a square
/// `dst_size × dst_size` upright RGB `f32` tensor in `NCHW` layout (`[0.0, 1.0]`),
/// reusing the exact same affine math and bilinear sampler as [`warp_roi_rgb24`].
pub fn warp_roi_rgb24_nchw_f32(
    rgb: &[u8],
    src_width: u32,
    src_height: u32,
    roi: &HandRoi,
    dst_size: usize,
    dst: &mut [f32],
) -> Result<(), VisionError> {
    validate_roi_and_frame(rgb, src_width, src_height, roi)?;
    if dst_size == 0 {
        return Err(VisionError::InvalidFrame(
            "crop destination size must be non-zero".to_string(),
        ));
    }
    let plane = dst_size
        .checked_mul(dst_size)
        .ok_or_else(|| VisionError::InvalidFrame("crop dimensions overflow".to_string()))?;
    let expected = plane
        .checked_mul(3)
        .ok_or_else(|| VisionError::InvalidFrame("crop dimensions overflow".to_string()))?;
    if dst.len() != expected {
        return Err(VisionError::ShapeMismatch {
            expected: format!("{expected} floats (3x{dst_size}x{dst_size} NCHW)"),
            actual: format!("{} floats", dst.len()),
        });
    }

    warp_roi_into(
        rgb,
        src_width,
        src_height,
        roi,
        dst_size,
        |out_idx, sample| {
            let px = out_idx / 3;
            dst[px] = sample[0];
            dst[plane + px] = sample[1];
            dst[2 * plane + px] = sample[2];
        },
    );

    Ok(())
}

fn validate_roi_and_frame(
    rgb: &[u8],
    src_width: u32,
    src_height: u32,
    roi: &HandRoi,
) -> Result<(), VisionError> {
    validate_rgb24(rgb, src_width, src_height)?;
    if !roi.center_x.is_finite()
        || !roi.center_y.is_finite()
        || !roi.size.is_finite()
        || !roi.angle_rad.is_finite()
    {
        return Err(VisionError::InvalidFrame("non-finite hand ROI".to_string()));
    }
    Ok(())
}

fn warp_roi_into(
    rgb: &[u8],
    src_width: u32,
    src_height: u32,
    roi: &HandRoi,
    dst_size: usize,
    mut write_pixel: impl FnMut(usize, [f32; 3]),
) {
    let cos_t = roi.angle_rad.cos();
    let sin_t = roi.angle_rad.sin();
    let inv_n = 1.0 / dst_size as f32;
    let w_max = src_width as f32 - 0.5;
    let h_max = src_height as f32 - 0.5;
    let w_clamp = (src_width - 1) as f32;
    let h_clamp = (src_height - 1) as f32;

    for v in 0..dst_size {
        let tilde_v = ((v as f32 + 0.5) * inv_n - 0.5) * roi.size;
        let row_x = roi.center_x - tilde_v * sin_t;
        let row_y = roi.center_y + tilde_v * cos_t;
        let row_base = v * dst_size;

        for u in 0..dst_size {
            let tilde_u = ((u as f32 + 0.5) * inv_n - 0.5) * roi.size;
            let xs = row_x + tilde_u * cos_t;
            let ys = row_y + tilde_u * sin_t;
            let out_idx = (row_base + u) * 3;

            let sample = if xs < -0.5 || xs > w_max || ys < -0.5 || ys > h_max {
                [0.0, 0.0, 0.0]
            } else {
                sample_bilinear_rgb(
                    rgb,
                    src_width as usize,
                    src_height as usize,
                    xs.clamp(0.0, w_clamp),
                    ys.clamp(0.0, h_clamp),
                )
            };
            write_pixel(out_idx, sample);
        }
    }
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

    #[test]
    fn rigid_palm_basis_resists_single_finger_mcp_jump() {
        let mut pts = [Vec3::ZERO; 21];
        pts[0] = Vec3::new(0.50, 0.70, 0.0);
        pts[5] = Vec3::new(0.45, 0.50, 0.0);
        pts[9] = Vec3::new(0.50, 0.50, 0.0);
        pts[13] = Vec3::new(0.55, 0.50, 0.0);
        pts[17] = Vec3::new(0.60, 0.53, 0.0);

        let clean_angle = compute_palm_basis_angle(&pts, 640, 480);
        assert!(clean_angle.abs() < 1e-3);

        // Simulate MediaPipe +1 shift of landmark 9 (MIDDLE_MCP) right onto Ring knuckle.
        pts[9] = Vec3::new(0.56, 0.50, 0.0);
        let shifted_angle = compute_palm_basis_angle(&pts, 640, 480);
        let naive_angle = compute_hand_angle(
            Vec2::new(pts[0].x * 640.0, pts[0].y * 480.0),
            Vec2::new(pts[9].x * 640.0, pts[9].y * 480.0),
        );
        assert!(
            shifted_angle.abs() < 0.65 * naive_angle.abs(),
            "rigid palm basis ({shifted_angle:.3} rad) must damp single-knuckle jump vs naive ({naive_angle:.3} rad)"
        );
    }

    #[test]
    fn stabilized_roi_clamps_single_frame_whip_without_widening_scale() {
        let mut open = [Vec3::ZERO; 21];
        open[0] = Vec3::new(0.50, 0.75, 0.0);
        open[5] = Vec3::new(0.45, 0.55, 0.0);
        open[9] = Vec3::new(0.50, 0.54, 0.0);
        open[13] = Vec3::new(0.55, 0.55, 0.0);
        open[8] = Vec3::new(0.45, 0.35, 0.0);
        open[20] = Vec3::new(0.60, 0.48, 0.0);

        let prev = HandRoi::from_landmarks_stabilized(&open, 640, 480, None);

        // Sudden huge 40-degree rotation whip in a single corrupted frame.
        let mut whip = open;
        whip[5] = Vec3::new(0.58, 0.60, 0.0);
        whip[9] = Vec3::new(0.63, 0.61, 0.0);
        whip[13] = Vec3::new(0.66, 0.63, 0.0);
        let raw = HandRoi::from_landmarks(&whip, 640, 480);
        let stabilized = HandRoi::from_landmarks_stabilized(&whip, 640, 480, Some(prev));

        let delta = wrap_angle_pi(stabilized.angle_rad - prev.angle_rad).abs();
        assert!(
            delta <= 14.1_f32.to_radians(),
            "single-frame angle whip must clamp <= 14 deg (got {:.1} deg)",
            delta.to_degrees()
        );
        assert!(stabilized.size <= raw.size.max(prev.size) * 1.05);
    }

    #[test]
    fn stabilized_roi_recovers_faster_when_untilting_back_to_vertical() {
        let mut tilted = [Vec3::ZERO; 21];
        tilted[0] = Vec3::new(0.50, 0.75, 0.0);
        tilted[5] = Vec3::new(0.50, 0.56, 0.0);
        tilted[9] = Vec3::new(0.55, 0.57, 0.0);
        tilted[13] = Vec3::new(0.59, 0.59, 0.0);
        tilted[8] = Vec3::new(0.53, 0.36, 0.0);
        tilted[20] = Vec3::new(0.66, 0.51, 0.0);

        let prev = HandRoi::from_landmarks_stabilized(&tilted, 640, 480, None);

        let mut straight = [Vec3::ZERO; 21];
        straight[0] = Vec3::new(0.50, 0.75, 0.0);
        straight[5] = Vec3::new(0.45, 0.55, 0.0);
        straight[9] = Vec3::new(0.50, 0.54, 0.0);
        straight[13] = Vec3::new(0.55, 0.55, 0.0);
        straight[8] = Vec3::new(0.45, 0.35, 0.0);
        straight[20] = Vec3::new(0.60, 0.48, 0.0);

        let raw_straight = HandRoi::from_landmarks(&straight, 640, 480);
        let recovered = HandRoi::from_landmarks_stabilized(&straight, 640, 480, Some(prev));
        let remaining_frac = (wrap_angle_pi(raw_straight.angle_rad - recovered.angle_rad).abs())
            / (wrap_angle_pi(raw_straight.angle_rad - prev.angle_rad)
                .abs()
                .max(1e-4));
        assert!(
            remaining_frac < 0.25,
            "smooth return to vertical should recover >= 75% in 1 frame (remaining={remaining_frac:.2})"
        );
    }

    #[test]
    fn stabilized_roi_tracks_fast_lateral_sweep_without_falling_behind() {
        let make_hand = |dx: f32, scale: f32| -> [Vec3; 21] {
            let mut pts = [Vec3::new(0.50 + dx, 0.75, 0.0); 21];
            pts[5] = Vec3::new(0.45 + dx, 0.75 - scale, 0.0);
            pts[9] = Vec3::new(0.50 + dx, 0.75 - scale * 1.05, 0.0);
            pts[13] = Vec3::new(0.55 + dx, 0.75 - scale, 0.0);
            pts[8] = Vec3::new(0.45 + dx, 0.75 - scale * 2.0, 0.0);
            pts[20] = Vec3::new(0.60 + dx, 0.75 - scale * 1.35, 0.0);
            pts
        };

        let open = make_hand(0.0, 0.20);
        let prev = HandRoi::from_landmarks_stabilized(&open, 640, 480, None);

        // Small jittery 1 px shift must remain damped (~0.72 gain).
        let tiny_shift = make_hand(1.5 / 640.0, 0.20);
        let raw_tiny = HandRoi::from_landmarks(&tiny_shift, 640, 480);
        let stab_tiny = HandRoi::from_landmarks_stabilized(&tiny_shift, 640, 480, Some(prev));
        let tiny_frac =
            (stab_tiny.center_x - prev.center_x) / (raw_tiny.center_x - prev.center_x).max(1e-5);
        assert!(
            tiny_frac < 0.78,
            "tiny sub-pixel jitter should keep damped center gain (got {tiny_frac:.2})"
        );

        // Fast lateral sweep + hand growing closer must track closely in 1 frame without clipping.
        let fast_sweep = make_hand(0.10, 0.24);
        let raw_fast = HandRoi::from_landmarks(&fast_sweep, 640, 480);
        let stab_fast = HandRoi::from_landmarks_stabilized(&fast_sweep, 640, 480, Some(prev));
        let residual_frac = (raw_fast.center_x - stab_fast.center_x).abs()
            / (raw_fast.center_x - prev.center_x).abs();
        assert!(
            residual_frac <= 0.10,
            "fast sweep should leave <= 10% residual center lag (got {residual_frac:.2})"
        );
        assert!(
            stab_fast.size >= raw_fast.size - 1e-3,
            "expanding ROI size should grow immediately (got {}, raw={})",
            stab_fast.size,
            raw_fast.size
        );
    }

    #[cfg(feature = "dev-capture")]
    #[test]
    fn warp_roi_u8_matches_f32_path_and_zero_pads_oob() {
        let w = 64u32;
        let h = 48u32;
        let mut rgb = vec![0u8; (w * h * 3) as usize];
        for y in 0..h {
            for x in 0..w {
                let i = ((y * w + x) * 3) as usize;
                rgb[i] = (x * 4) as u8;
                rgb[i + 1] = (y * 5) as u8;
                rgb[i + 2] = ((x + y) * 2) as u8;
            }
        }
        let roi = HandRoi {
            center_x: 10.0,
            center_y: 12.0,
            size: 40.0,
            angle_rad: 0.35,
        };
        let mut f32_buf = vec![0.0f32; HAND_TENSOR_LEN];
        let mut u8_buf = vec![0u8; HAND_INPUT_SIZE * HAND_INPUT_SIZE * 3];
        warp_roi_rgb24(&rgb, w, h, &roi, &mut f32_buf).expect("warp f32");
        warp_roi_rgb24_u8(&rgb, w, h, &roi, HAND_INPUT_SIZE, &mut u8_buf).expect("warp u8");
        for (a, b) in f32_buf.iter().zip(u8_buf.iter()) {
            let expected = (a * 255.0).round().clamp(0.0, 255.0) as u8;
            assert_eq!(*b, expected);
        }
        // Corner (0, 0) is well outside frame -> must be exact zero.
        assert_eq!(&u8_buf[0..3], &[0, 0, 0]);
        // Sized 192x192 output length check.
        let mut crop192 = vec![0u8; 192 * 192 * 3];
        warp_roi_rgb24_u8(&rgb, w, h, &roi, 192, &mut crop192).expect("warp 192 u8");
        assert_eq!(&crop192[0..3], &[0, 0, 0]);
    }

    #[test]
    fn warp_roi_nchw_f32_matches_transposed_nhwc_exact() {
        let w = 64u32;
        let h = 48u32;
        let mut rgb = vec![0u8; (w * h * 3) as usize];
        for y in 0..h {
            for x in 0..w {
                let i = ((y * w + x) * 3) as usize;
                rgb[i] = (x * 4) as u8;
                rgb[i + 1] = (y * 5) as u8;
                rgb[i + 2] = ((x + y) * 2) as u8;
            }
        }
        let roi = HandRoi {
            center_x: 18.5,
            center_y: 22.25,
            size: 38.0,
            angle_rad: -0.42,
        };
        let mut nhwc = vec![0.0f32; HAND_TENSOR_LEN];
        let mut nchw = vec![0.0f32; HAND_TENSOR_LEN];
        warp_roi_rgb24(&rgb, w, h, &roi, &mut nhwc).expect("warp nhwc");
        warp_roi_rgb24_nchw_f32(&rgb, w, h, &roi, HAND_INPUT_SIZE, &mut nchw).expect("warp nchw");

        let plane = HAND_INPUT_SIZE * HAND_INPUT_SIZE;
        for px in 0..plane {
            assert_eq!(nchw[px], nhwc[px * 3]);
            assert_eq!(nchw[plane + px], nhwc[px * 3 + 1]);
            assert_eq!(nchw[2 * plane + px], nhwc[px * 3 + 2]);
        }
    }
}
