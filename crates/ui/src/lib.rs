#![forbid(unsafe_code)]

//! Native `eframe`/`egui` dashboard, live 21-landmark preview overlay,
//! 4-step calibration wizard, and system tray controller.

pub mod app;
pub mod calibration;
pub mod preview;
pub mod tabs;
pub mod theme;
pub mod tray;
pub mod widgets;

pub use app::{AirbornesisApp, NavTab, run_dashboard};

pub fn crate_name() -> &'static str {
    "airbornesis-ui"
}
