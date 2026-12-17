use std::sync::{Condvar, Mutex};
use std::time::{Duration, Instant};

use nokhwa::Camera;
use nokhwa::pixel_format::RgbFormat;
use nokhwa::utils::{
    CameraFormat, CameraIndex, FrameFormat, RequestedFormat, RequestedFormatType, Resolution,
};

use crate::error::PlatformError;

#[derive(Debug, Clone)]
pub struct RawFrame {
    pub width: u32,
    pub height: u32,
    pub rgb24: Vec<u8>,
    pub captured_at: Instant,
    pub sequence: u64,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CameraDeviceInfo {
    pub index: u32,
    pub name: String,
    pub description: String,
}

#[derive(Debug, Default)]
struct MailboxInner {
    latest: Option<RawFrame>,
    closed: bool,
    total_frames: u64,
    dropped_frames: u64,
}

/// Single-slot frame mailbox that always overwrites stale unread frames so
/// capture-to-inference latency never queues up.
#[derive(Debug, Default)]
pub struct LatestFrameMailbox {
    inner: Mutex<MailboxInner>,
    wake: Condvar,
}

impl LatestFrameMailbox {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    pub fn publish(&self, frame: RawFrame) {
        let mut guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        if guard.closed {
            return;
        }
        if guard.latest.is_some() {
            guard.dropped_frames = guard.dropped_frames.saturating_add(1);
        }
        guard.total_frames = guard.total_frames.saturating_add(1);
        guard.latest = Some(frame);
        self.wake.notify_one();
    }

    pub fn take_wait(&self, timeout: Duration) -> Option<RawFrame> {
        let mut guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(frame) = guard.latest.take() {
            return Some(frame);
        }
        if guard.closed || timeout.is_zero() {
            return None;
        }

        let deadline = Instant::now() + timeout;
        while guard.latest.is_none() && !guard.closed {
            let now = Instant::now();
            if now >= deadline {
                break;
            }
            let wait_res = self
                .wake
                .wait_timeout(guard, deadline.saturating_duration_since(now))
                .unwrap_or_else(|e| e.into_inner());
            guard = wait_res.0;
            if wait_res.1.timed_out() {
                break;
            }
        }
        guard.latest.take()
    }

    pub fn try_take(&self) -> Option<RawFrame> {
        let mut guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        guard.latest.take()
    }

    pub fn close(&self) {
        let mut guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        guard.closed = true;
        guard.latest = None;
        self.wake.notify_all();
    }

    pub fn reopen(&self) {
        let mut guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        guard.closed = false;
        guard.latest = None;
    }

    pub fn clear(&self) {
        let mut guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        guard.latest = None;
    }

    #[must_use]
    pub fn stats(&self) -> (u64, u64) {
        let guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        (guard.total_frames, guard.dropped_frames)
    }
}

pub trait CameraSource {
    fn start(
        &mut self,
        device_index: u32,
        width: u32,
        height: u32,
        fps: u32,
    ) -> Result<(), PlatformError>;
    fn next_frame(&mut self) -> Result<RawFrame, PlatformError>;
    fn stop(&mut self);
    fn is_running(&self) -> bool;
}

/// Thread-safe factory used to construct a `CameraSource` directly on the
/// dedicated capture thread (required on Windows MSMF where `nokhwa::Camera` is `!Send`).
pub trait CameraFactory: Send + Sync {
    fn create(&self) -> Box<dyn CameraSource>;
}

#[derive(Debug, Clone, Copy, Default)]
pub struct NokhwaCameraFactory;

impl CameraFactory for NokhwaCameraFactory {
    fn create(&self) -> Box<dyn CameraSource> {
        Box::new(NokhwaCamera::new())
    }
}

#[must_use]
pub fn enumerate_cameras() -> Vec<CameraDeviceInfo> {
    let Some(backend) = nokhwa::native_api_backend() else {
        return Vec::new();
    };
    let Ok(devices) = nokhwa::query(backend) else {
        return Vec::new();
    };
    devices
        .into_iter()
        .enumerate()
        .map(|(fallback_idx, info)| {
            let index = match info.index() {
                CameraIndex::Index(i) => *i,
                CameraIndex::String(_) => fallback_idx as u32,
            };
            CameraDeviceInfo {
                index,
                name: info.human_name(),
                description: info.description().to_string(),
            }
        })
        .collect()
}

pub struct NokhwaCamera {
    camera: Option<Camera>,
    sequence: u64,
}

impl Default for NokhwaCamera {
    fn default() -> Self {
        Self::new()
    }
}

impl NokhwaCamera {
    #[must_use]
    pub fn new() -> Self {
        Self {
            camera: None,
            sequence: 0,
        }
    }
}

impl Drop for NokhwaCamera {
    fn drop(&mut self) {
        self.stop();
    }
}

impl CameraSource for NokhwaCamera {
    fn start(
        &mut self,
        device_index: u32,
        width: u32,
        height: u32,
        fps: u32,
    ) -> Result<(), PlatformError> {
        self.stop();

        let index = CameraIndex::Index(device_index);
        let preferred_format = CameraFormat::new(
            Resolution::new(width.max(160), height.max(120)),
            FrameFormat::MJPEG,
            fps.max(15),
        );
        let closest_req =
            RequestedFormat::new::<RgbFormat>(RequestedFormatType::Closest(preferred_format));

        let mut camera = match Camera::new(index.clone(), closest_req) {
            Ok(cam) => cam,
            Err(_) => {
                let fallback_req = RequestedFormat::new::<RgbFormat>(
                    RequestedFormatType::AbsoluteHighestFrameRate,
                );
                Camera::new(index, fallback_req)
                    .map_err(|err| PlatformError::CameraOpen(err.to_string()))?
            }
        };

        camera
            .open_stream()
            .map_err(|err| PlatformError::CameraOpen(err.to_string()))?;

        self.sequence = 0;
        self.camera = Some(camera);
        Ok(())
    }

    fn next_frame(&mut self) -> Result<RawFrame, PlatformError> {
        let cam = self
            .camera
            .as_mut()
            .ok_or_else(|| PlatformError::CameraCapture("camera stream is not started".into()))?;

        let frame = cam
            .frame()
            .map_err(|err| PlatformError::CameraCapture(err.to_string()))?;
        let decoded = frame
            .decode_image::<RgbFormat>()
            .map_err(|err| PlatformError::CameraCapture(err.to_string()))?;

        let width = decoded.width();
        let height = decoded.height();
        let rgb24 = decoded.into_raw();
        self.sequence = self.sequence.saturating_add(1);

        Ok(RawFrame {
            width,
            height,
            rgb24,
            captured_at: Instant::now(),
            sequence: self.sequence,
        })
    }

    fn stop(&mut self) {
        if let Some(mut cam) = self.camera.take() {
            let _ = cam.stop_stream();
        }
    }

    fn is_running(&self) -> bool {
        self.camera.is_some()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn make_frame(seq: u64) -> RawFrame {
        RawFrame {
            width: 2,
            height: 2,
            rgb24: vec![seq as u8; 12],
            captured_at: Instant::now(),
            sequence: seq,
        }
    }

    #[test]
    fn mailbox_overwrites_stale_frames_and_counts_drops() {
        let mb = LatestFrameMailbox::new();
        mb.publish(make_frame(1));
        mb.publish(make_frame(2));
        mb.publish(make_frame(3));

        let taken = mb
            .take_wait(Duration::from_millis(20))
            .expect("latest frame available");
        assert_eq!(taken.sequence, 3);
        assert!(mb.try_take().is_none());
        assert_eq!(mb.stats(), (3, 2));
    }

    #[test]
    fn mailbox_close_wakes_waiters_and_reopen_resets() {
        let mb = LatestFrameMailbox::new();
        mb.close();
        assert!(mb.take_wait(Duration::from_millis(5)).is_none());

        mb.reopen();
        mb.publish(make_frame(7));
        assert_eq!(mb.try_take().map(|f| f.sequence), Some(7));
    }
}
