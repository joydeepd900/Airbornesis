use std::ops::Deref;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MouseButton {
    Left,
    Right,
    Middle,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VirtualKey {
    Meta,
    Ctrl,
    Alt,
    Shift,
    Tab,
    Escape,
    Left,
    Right,
    Up,
    Down,
    Equal,
    Minus,
    D,
    PageUp,
    PageDown,
    VolumeUp,
    VolumeDown,
    MediaNext,
    MediaPrev,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SystemShortcut {
    DesktopNext,
    DesktopPrev,
    AltTabNext,
    AltTabPrev,
    TaskOverview,
    ShowDesktop,
    WindowMaximize,
    WindowRestoreMinimize,
    MediaNext,
    MediaPrev,
    VolumeUp,
    VolumeDown,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum GestureState {
    #[default]
    NoHand,
    Tracking,
    FistClutch,
    LeftPinchPending,
    LeftDragging,
    RightPinchPending,
    MiddlePinchPending,
    ScrollActive,
    ZoomActive,
    PinkySwipeArmed,
    IndexSwipeArmed,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum ActionEvent {
    MoveRelative { dx: i32, dy: i32 },
    MoveAbsolute { nx: f32, ny: f32 },
    MouseDown(MouseButton),
    MouseUp(MouseButton),
    Scroll { dx_hi_res: i32, dy_hi_res: i32 },
    ZoomModifier(bool),
    ZoomWheel { delta_hi_res: i32 },
    KeyCombo { keys: [VirtualKey; 4], len: u8 },
    Shortcut(SystemShortcut),
    ReleaseAll,
}

impl ActionEvent {
    #[must_use]
    pub fn key_combo(keys: &[VirtualKey]) -> Self {
        let mut buf = [VirtualKey::Meta; 4];
        let count = keys.len().min(4);
        buf[..count].copy_from_slice(&keys[..count]);
        Self::KeyCombo {
            keys: buf,
            len: count as u8,
        }
    }
}

/// Fixed-capacity stack-allocated list of actions emitted in a single frame.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ActionBatch {
    items: [ActionEvent; 8],
    len: usize,
}

impl Default for ActionBatch {
    fn default() -> Self {
        Self::new()
    }
}

impl ActionBatch {
    #[must_use]
    pub const fn new() -> Self {
        Self {
            items: [ActionEvent::ReleaseAll; 8],
            len: 0,
        }
    }

    pub fn clear(&mut self) {
        self.len = 0;
    }

    pub fn push(&mut self, event: ActionEvent) {
        if self.len < self.items.len() {
            self.items[self.len] = event;
            self.len += 1;
        }
    }

    #[must_use]
    pub fn as_slice(&self) -> &[ActionEvent] {
        &self.items[..self.len]
    }

    #[must_use]
    pub const fn len(&self) -> usize {
        self.len
    }

    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.len == 0
    }
}

impl Deref for ActionBatch {
    type Target = [ActionEvent];

    fn deref(&self) -> &Self::Target {
        self.as_slice()
    }
}

impl<'a> IntoIterator for &'a ActionBatch {
    type Item = &'a ActionEvent;
    type IntoIter = std::slice::Iter<'a, ActionEvent>;

    fn into_iter(self) -> Self::IntoIter {
        self.as_slice().iter()
    }
}
