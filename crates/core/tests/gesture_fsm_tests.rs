use airbornesis_core::{
    ActionEvent, AppConfig, CorePipeline, GestureState, GestureStateMachine, HandLandmarks,
    MouseButton, PointerMode, SwipeHorizontalAction, SwipeVerticalAction, SystemShortcut, Vec2,
    Vec3,
    landmarks::{
        INDEX_DIP, INDEX_MCP, INDEX_PIP, INDEX_TIP, MIDDLE_DIP, MIDDLE_MCP, MIDDLE_PIP, MIDDLE_TIP,
        PINKY_DIP, PINKY_MCP, PINKY_PIP, PINKY_TIP, RING_DIP, RING_MCP, RING_PIP, RING_TIP,
        THUMB_CMC, THUMB_IP, THUMB_MCP, THUMB_TIP, WRIST,
    },
};

const DT_60FPS: f32 = 1.0 / 60.0;

#[derive(Clone, Copy)]
struct SyntheticHand {
    anchor_center: Vec2,
    palm_scale: f32,
    extended: [bool; 4], // [Index, Middle, Ring, Pinky]
    custom_ext_ratios: [Option<f32>; 4],
    thumb_index_ratio: Option<f32>,
    thumb_middle_ratio: Option<f32>,
    thumb_ring_ratio: Option<f32>,
    index_middle_spread_ratio: Option<f32>,
}

impl Default for SyntheticHand {
    fn default() -> Self {
        Self {
            anchor_center: Vec2::new(0.5, 0.5),
            palm_scale: 0.16,
            extended: [true, true, true, true],
            custom_ext_ratios: [None; 4],
            thumb_index_ratio: None,
            thumb_middle_ratio: None,
            thumb_ring_ratio: None,
            index_middle_spread_ratio: None,
        }
    }
}

impl SyntheticHand {
    fn build(&self) -> HandLandmarks {
        let s = self.palm_scale;
        let c = self.anchor_center;
        let mut pts = [Vec3::ZERO; 21];

        // Wrist at (c.x, c.y + 0.6*s), Middle MCP at (c.x, c.y - 0.4*s) => S_palm == s
        let wrist = Vec2::new(c.x, c.y + 0.6 * s);
        pts[WRIST] = Vec3::new(wrist.x, wrist.y, 0.0);
        pts[MIDDLE_MCP] = Vec3::new(c.x, c.y - 0.4 * s, 0.0);
        pts[INDEX_MCP] = Vec3::new(c.x - 0.25 * s, c.y - 0.35 * s, 0.0);
        pts[RING_MCP] = Vec3::new(c.x + 0.22 * s, c.y - 0.35 * s, 0.0);
        pts[PINKY_MCP] = Vec3::new(c.x + 0.42 * s, c.y - 0.25 * s, 0.0);

        let place_finger = |pts: &mut [Vec3; 21],
                            mcp: usize,
                            pip: usize,
                            dip: usize,
                            tip: usize,
                            ext: bool,
                            custom_ratio: Option<f32>| {
            let m = pts[mcp].xy();
            let dir = Vec2::new(m.x - wrist.x, m.y - wrist.y);
            let dir_len = dir.length().max(1e-4);
            let unit = dir * (1.0 / dir_len);

            if let Some(r) = custom_ratio {
                let pip_d = 1.15 * s;
                let tip_d = pip_d * r;
                let p_pip = wrist + unit * pip_d;
                let p_dip = wrist + unit * (0.5 * (pip_d + tip_d));
                let p_tip = wrist + unit * tip_d;
                pts[pip] = Vec3::new(p_pip.x, p_pip.y, 0.0);
                pts[dip] = Vec3::new(p_dip.x, p_dip.y, 0.0);
                pts[tip] = Vec3::new(p_tip.x, p_tip.y, 0.0);
            } else if ext {
                let p_pip = wrist + unit * (1.28 * s);
                let p_dip = wrist + unit * (1.58 * s);
                let p_tip = wrist + unit * (1.88 * s); // e_f = 1.88 / 1.28 = 1.468 > 1.22
                pts[pip] = Vec3::new(p_pip.x, p_pip.y, 0.0);
                pts[dip] = Vec3::new(p_dip.x, p_dip.y, 0.0);
                pts[tip] = Vec3::new(p_tip.x, p_tip.y, 0.0);
            } else {
                let p_pip = wrist + unit * (1.08 * s);
                let p_dip = wrist + unit * (0.90 * s);
                let p_tip = wrist + unit * (0.76 * s); // e_f = 0.76 / 1.08 = 0.703 < 0.98
                pts[pip] = Vec3::new(p_pip.x, p_pip.y, 0.0);
                pts[dip] = Vec3::new(p_dip.x, p_dip.y, 0.0);
                pts[tip] = Vec3::new(p_tip.x, p_tip.y, 0.0);
            }
        };

        place_finger(
            &mut pts,
            INDEX_MCP,
            INDEX_PIP,
            INDEX_DIP,
            INDEX_TIP,
            self.extended[0],
            self.custom_ext_ratios[0],
        );
        place_finger(
            &mut pts,
            MIDDLE_MCP,
            MIDDLE_PIP,
            MIDDLE_DIP,
            MIDDLE_TIP,
            self.extended[1],
            self.custom_ext_ratios[1],
        );
        place_finger(
            &mut pts,
            RING_MCP,
            RING_PIP,
            RING_DIP,
            RING_TIP,
            self.extended[2],
            self.custom_ext_ratios[2],
        );
        place_finger(
            &mut pts,
            PINKY_MCP,
            PINKY_PIP,
            PINKY_DIP,
            PINKY_TIP,
            self.extended[3],
            self.custom_ext_ratios[3],
        );

        if let Some(spread) = self.index_middle_spread_ratio {
            let mid_tip = pts[MIDDLE_TIP].xy();
            let idx_tip = Vec2::new(mid_tip.x - spread * s, mid_tip.y);
            pts[INDEX_TIP] = Vec3::new(idx_tip.x, idx_tip.y, 0.0);
        }

        // Thumb baseline: clearly extended away from all fingertips unless pinching.
        pts[THUMB_CMC] = Vec3::new(wrist.x - 0.25 * s, wrist.y - 0.25 * s, 0.0);
        pts[THUMB_MCP] = Vec3::new(wrist.x - 0.45 * s, wrist.y - 0.55 * s, 0.0);
        pts[THUMB_IP] = Vec3::new(wrist.x - 0.65 * s, wrist.y - 0.85 * s, 0.0);
        let mut thumb_tip = Vec2::new(wrist.x - 0.85 * s, wrist.y - 1.15 * s);

        if let Some(r) = self.thumb_index_ratio {
            let idx = pts[INDEX_TIP].xy();
            thumb_tip = Vec2::new(idx.x - r * s, idx.y);
        } else if let Some(r) = self.thumb_middle_ratio {
            let mid = pts[MIDDLE_TIP].xy();
            thumb_tip = Vec2::new(mid.x, mid.y + r * s);
            // Move index tip further left so d_idx stays safely non-pinching.
            pts[INDEX_TIP].x -= 0.35 * s;
        } else if let Some(r) = self.thumb_ring_ratio {
            let ring = pts[RING_TIP].xy();
            thumb_tip = Vec2::new(ring.x, ring.y + r * s);
            pts[INDEX_TIP].x -= 0.45 * s;
            pts[MIDDLE_TIP].y -= 0.35 * s;
        }
        pts[THUMB_TIP] = Vec3::new(thumb_tip.x, thumb_tip.y, 0.0);

        HandLandmarks {
            points: pts,
            confidence: 0.99,
            is_right_hand: true,
            ..HandLandmarks::default()
        }
    }
}

fn collect_relative_move(actions: &[ActionEvent]) -> (i32, i32) {
    actions.iter().fold((0, 0), |(ax, ay), ev| match ev {
        ActionEvent::MoveRelative { dx, dy } => (ax + dx, ay + dy),
        _ => (ax, ay),
    })
}

#[test]
fn test_open_palm_tracking_emits_moves_and_no_clicks() {
    let mut pipeline = CorePipeline::new(AppConfig::default());
    let mut total_dx = 0;
    let mut total_dy = 0;
    let mut any_click_or_scroll = false;

    for i in 0..30 {
        let hand = SyntheticHand {
            anchor_center: Vec2::new(0.30 + i as f32 * 0.008, 0.50),
            ..SyntheticHand::default()
        }
        .build();
        let batch = pipeline.update(Some(&hand), DT_60FPS);
        for ev in &batch {
            match ev {
                ActionEvent::MoveRelative { dx, dy } => {
                    total_dx += dx;
                    total_dy += dy;
                }
                ActionEvent::MouseDown(_)
                | ActionEvent::MouseUp(_)
                | ActionEvent::Scroll { .. }
                | ActionEvent::ZoomWheel { .. } => {
                    any_click_or_scroll = true;
                }
                _ => {}
            }
        }
    }

    assert_eq!(pipeline.state(), GestureState::Tracking);
    assert!(
        total_dx > 150,
        "expected positive cursor travel, got {total_dx}"
    );
    assert!(total_dy.abs() <= 5);
    assert!(!any_click_or_scroll);
}

#[test]
fn test_fist_clutch_freezes_cursor_and_resets_subpixel_accumulator() {
    let mut cfg = AppConfig::default();
    cfg.pointer.deadzone = 0.0;
    let mut fsm = GestureStateMachine::new(cfg);

    // Track first and leave non-zero fractional remainder in sub-pixel accumulator.
    let open = SyntheticHand::default().build();
    fsm.step(Some(&open), Vec2::new(0.40, 0.50), DT_60FPS);
    // Tiny move producing ~0.3 px (stored in remainder).
    fsm.step(Some(&open), Vec2::new(0.4002, 0.50), DT_60FPS);
    assert!(fsm.ballistics().remainder().x.abs() > 0.05);

    // Clench fist for 3 frames (~50 ms) to enter FistClutch.
    let mut entered_fist = false;
    for i in 0..4 {
        let fist = SyntheticHand {
            anchor_center: Vec2::new(0.41 + i as f32 * 0.01, 0.50),
            extended: [false, false, false, false],
            ..SyntheticHand::default()
        }
        .build();
        let batch = fsm.step(
            Some(&fist),
            Vec2::new(0.41 + i as f32 * 0.01, 0.50),
            DT_60FPS,
        );
        if fsm.state() == GestureState::FistClutch {
            entered_fist = true;
            assert_eq!(collect_relative_move(&batch), (0, 0));
            assert!(
                fsm.ballistics().remainder().length() < 1e-6,
                "fist clutch must reset subpixel accumulator"
            );
        }
    }
    assert!(entered_fist);

    // Move hand drastically while fist is clenched -> zero cursor motion.
    for i in 0..6 {
        let fist_move = SyntheticHand {
            anchor_center: Vec2::new(0.45 + i as f32 * 0.04, 0.50),
            extended: [false, false, false, false],
            ..SyntheticHand::default()
        }
        .build();
        let batch = fsm.step(
            Some(&fist_move),
            Vec2::new(0.45 + i as f32 * 0.04, 0.50),
            DT_60FPS,
        );
        assert_eq!(collect_relative_move(&batch), (0, 0));
    }

    // Open palm to un-clutch -> first Tracking frame after clutch must NOT jump!
    for i in 0..3 {
        let reopen = SyntheticHand {
            anchor_center: Vec2::new(0.75, 0.50),
            ..SyntheticHand::default()
        }
        .build();
        let batch = fsm.step(Some(&reopen), Vec2::new(0.75, 0.50), DT_60FPS);
        let (dx, dy) = collect_relative_move(&batch);
        assert_eq!((dx, dy), (0, 0), "unexpected jump on reopen frame {i}");
    }
    assert_eq!(fsm.state(), GestureState::Tracking);
}

#[test]
fn test_quick_pinch_rewinds_lookback_drift_and_clicks_once() {
    let mut cfg = AppConfig::default();
    cfg.pointer.deadzone = 0.0;
    let mut fsm = GestureStateMachine::new(cfg);

    let mut pos = Vec2::new(0.50, 0.50);
    let open = SyntheticHand {
        anchor_center: pos,
        ..SyntheticHand::default()
    }
    .build();
    fsm.step(Some(&open), pos, DT_60FPS);

    // Simulate 60 ms (4 frames) of involuntary down-left pinch drift before contact.
    let mut expected_drift = (0i32, 0i32);
    for _ in 0..4 {
        pos = Vec2::new(pos.x - 0.0025, pos.y + 0.0025);
        let h = SyntheticHand {
            anchor_center: pos,
            ..SyntheticHand::default()
        }
        .build();
        let batch = fsm.step(Some(&h), pos, DT_60FPS);
        let (dx, dy) = collect_relative_move(&batch);
        expected_drift.0 += dx;
        expected_drift.1 += dy;
    }
    assert!(expected_drift.0 < 0 && expected_drift.1 > 0);

    // Enter Left pinch for 3 frames (~50 ms < 180 ms drag threshold): cursor stays frozen.
    for _ in 0..3 {
        pos = Vec2::new(pos.x - 0.002, pos.y + 0.002);
        let pinch = SyntheticHand {
            anchor_center: pos,
            thumb_index_ratio: Some(0.20),
            ..SyntheticHand::default()
        }
        .build();
        let batch = fsm.step(Some(&pinch), pos, DT_60FPS);
        assert_eq!(fsm.state(), GestureState::LeftPinchPending);
        assert!(batch.is_empty());
    }

    // Release pinch -> must rewind drift (-dx, -dy) AND click Left once!
    let release = SyntheticHand {
        anchor_center: pos,
        thumb_index_ratio: Some(0.50),
        ..SyntheticHand::default()
    }
    .build();
    let batch = fsm.step(Some(&release), pos, DT_60FPS);

    let (rewind_x, rewind_y) = collect_relative_move(&batch);
    assert_eq!(rewind_x, -expected_drift.0.clamp(-24, 24));
    assert_eq!(rewind_y, -expected_drift.1.clamp(-24, 24));

    let events = batch.as_slice();
    let down_pos = events
        .iter()
        .position(|e| *e == ActionEvent::MouseDown(MouseButton::Left))
        .expect("MouseDown(Left) emitted");
    let up_pos = events
        .iter()
        .position(|e| *e == ActionEvent::MouseUp(MouseButton::Left))
        .expect("MouseUp(Left) emitted");
    assert!(down_pos < up_pos);
    assert_eq!(
        events
            .iter()
            .filter(|e| **e == ActionEvent::MouseDown(MouseButton::Left))
            .count(),
        1
    );
    assert_eq!(fsm.state(), GestureState::Tracking);
}

#[test]
fn test_pinch_hold_transitions_to_drag_and_releases_cleanly() {
    let mut fsm = GestureStateMachine::new(AppConfig::default());
    let pos = Vec2::new(0.40, 0.50);
    let open = SyntheticHand {
        anchor_center: pos,
        ..SyntheticHand::default()
    }
    .build();
    fsm.step(Some(&open), pos, DT_60FPS);

    // Hold pinch across 20 frames = 333 ms (> 300 ms drag_hold_ms) without releasing.
    let mut saw_mouse_down = false;
    for _ in 0..20 {
        let pinch = SyntheticHand {
            anchor_center: pos,
            thumb_index_ratio: Some(0.20),
            ..SyntheticHand::default()
        }
        .build();
        let batch = fsm.step(Some(&pinch), pos, DT_60FPS);
        if batch.contains(&ActionEvent::MouseDown(MouseButton::Left)) {
            assert!(!saw_mouse_down, "MouseDown must fire once on drag enter");
            saw_mouse_down = true;
        }
        assert!(!batch.contains(&ActionEvent::MouseUp(MouseButton::Left)));
    }
    assert!(saw_mouse_down);
    assert_eq!(fsm.state(), GestureState::LeftDragging);

    // Move while dragging -> emits MoveRelative without releasing button.
    let mut drag_dx = 0;
    for i in 1..=6 {
        let p = Vec2::new(0.40 + i as f32 * 0.015, 0.50);
        let drag = SyntheticHand {
            anchor_center: p,
            thumb_index_ratio: Some(0.22),
            ..SyntheticHand::default()
        }
        .build();
        let batch = fsm.step(Some(&drag), p, DT_60FPS);
        drag_dx += collect_relative_move(&batch).0;
        assert!(!batch.contains(&ActionEvent::MouseUp(MouseButton::Left)));
    }
    assert!(drag_dx > 50);

    // Release pinch -> emits MouseUp(Left) and returns to Tracking.
    let p_end = Vec2::new(0.49, 0.50);
    let release = SyntheticHand {
        anchor_center: p_end,
        thumb_index_ratio: Some(0.45),
        ..SyntheticHand::default()
    }
    .build();
    let batch = fsm.step(Some(&release), p_end, DT_60FPS);
    assert!(batch.contains(&ActionEvent::MouseUp(MouseButton::Left)));
    assert_eq!(fsm.state(), GestureState::Tracking);
}

#[test]
fn test_pinch_hysteresis_rejects_boundary_oscillation() {
    let mut fsm = GestureStateMachine::new(AppConfig::default());
    let pos = Vec2::new(0.50, 0.50);
    let open = SyntheticHand {
        anchor_center: pos,
        ..SyntheticHand::default()
    }
    .build();
    fsm.step(Some(&open), pos, DT_60FPS);

    // Oscillate around hysteresis band [0.28, 0.38]: 0.30 <-> 0.34 from open -> must NEVER enter pinch.
    for i in 0..20 {
        let ratio = if i % 2 == 0 { 0.30 } else { 0.34 };
        let h = SyntheticHand {
            anchor_center: pos,
            thumb_index_ratio: Some(ratio),
            ..SyntheticHand::default()
        }
        .build();
        let batch = fsm.step(Some(&h), pos, DT_60FPS);
        assert_eq!(fsm.state(), GestureState::Tracking);
        assert!(
            !batch
                .iter()
                .any(|e| matches!(e, ActionEvent::MouseDown(_) | ActionEvent::MouseUp(_)))
        );
    }

    // Now enter pinch (< 0.28), then oscillate 0.30 <-> 0.34 -> must NEVER exit pinch!
    let enter = SyntheticHand {
        anchor_center: pos,
        thumb_index_ratio: Some(0.22),
        ..SyntheticHand::default()
    }
    .build();
    fsm.step(Some(&enter), pos, DT_60FPS);
    assert_eq!(fsm.state(), GestureState::LeftPinchPending);

    for i in 0..8 {
        let ratio = if i % 2 == 0 { 0.30 } else { 0.34 };
        let h = SyntheticHand {
            anchor_center: pos,
            thumb_index_ratio: Some(ratio),
            ..SyntheticHand::default()
        }
        .build();
        let batch = fsm.step(Some(&h), pos, DT_60FPS);
        assert!(!batch.contains(&ActionEvent::MouseUp(MouseButton::Left)));
        assert!(matches!(
            fsm.state(),
            GestureState::LeftPinchPending | GestureState::LeftDragging
        ));
    }
}

#[test]
fn test_scale_invariance_at_half_and_double_palm_size() {
    for &scale in &[0.08_f32, 0.32_f32] {
        let mut fsm = GestureStateMachine::new(AppConfig::default());
        let pos = Vec2::new(0.50, 0.50);

        let open = SyntheticHand {
            anchor_center: pos,
            palm_scale: scale,
            ..SyntheticHand::default()
        }
        .build();
        fsm.step(Some(&open), pos, DT_60FPS);
        assert_eq!(fsm.state(), GestureState::Tracking);

        let pinch = SyntheticHand {
            anchor_center: pos,
            palm_scale: scale,
            thumb_index_ratio: Some(0.24),
            ..SyntheticHand::default()
        }
        .build();
        fsm.step(Some(&pinch), pos, DT_60FPS);
        assert_eq!(
            fsm.state(),
            GestureState::LeftPinchPending,
            "pinch failed at palm_scale={scale}"
        );

        let release = SyntheticHand {
            anchor_center: pos,
            palm_scale: scale,
            thumb_index_ratio: Some(0.45),
            ..SyntheticHand::default()
        }
        .build();
        let batch = fsm.step(Some(&release), pos, DT_60FPS);
        assert!(batch.contains(&ActionEvent::MouseDown(MouseButton::Left)));
        assert!(batch.contains(&ActionEvent::MouseUp(MouseButton::Left)));
    }
}

#[test]
fn test_scroll_mode_requires_debounce_and_applies_axis_lock() {
    let mut fsm = GestureStateMachine::new(AppConfig::default());
    let mut pos = Vec2::new(0.50, 0.50);
    let open = SyntheticHand {
        anchor_center: pos,
        ..SyntheticHand::default()
    }
    .build();
    fsm.step(Some(&open), pos, DT_60FPS);

    // Hold 2-finger scroll pose for only 2 frames (~33 ms < 90 ms debounce) -> must NOT scroll yet!
    for _ in 0..2 {
        let scroll_pose = SyntheticHand {
            anchor_center: pos,
            extended: [true, true, false, false],
            index_middle_spread_ratio: Some(0.22),
            ..SyntheticHand::default()
        }
        .build();
        let batch = fsm.step(Some(&scroll_pose), pos, DT_60FPS);
        assert_ne!(fsm.state(), GestureState::ScrollActive);
        assert!(
            !batch
                .iter()
                .any(|e| matches!(e, ActionEvent::Scroll { .. }))
        );
    }

    // Continue holding for 5 more frames (total ~116 ms > 90 ms) -> enters ScrollActive.
    for _ in 0..5 {
        let scroll_pose = SyntheticHand {
            anchor_center: pos,
            extended: [true, true, false, false],
            index_middle_spread_ratio: Some(0.22),
            ..SyntheticHand::default()
        }
        .build();
        fsm.step(Some(&scroll_pose), pos, DT_60FPS);
    }
    assert_eq!(fsm.state(), GestureState::ScrollActive);

    // Move predominantly vertically (dy = -0.025, dx = 0.004 => |dy| > 2.2 |dx|):
    // Axis lock must zero out dx_hi_res!
    pos.x += 0.004;
    pos.y -= 0.025;
    let scroll_move = SyntheticHand {
        anchor_center: pos,
        extended: [true, true, false, false],
        index_middle_spread_ratio: Some(0.22),
        ..SyntheticHand::default()
    }
    .build();
    let batch = fsm.step(Some(&scroll_move), pos, DT_60FPS);
    let scroll_ev = batch.iter().find_map(|e| match *e {
        ActionEvent::Scroll {
            dx_hi_res,
            dy_hi_res,
        } => Some((dx_hi_res, dy_hi_res)),
        _ => None,
    });
    let (sx, sy) = scroll_ev.expect("Scroll event emitted");
    assert_eq!(sx, 0, "axis lock must zero minor horizontal wobble");
    assert!(
        sy < 0,
        "natural scroll moving hand UP emits negative wheel delta"
    );
}

#[test]
fn test_hand_lost_during_drag_emits_mouse_up_via_release_all() {
    let mut fsm = GestureStateMachine::new(AppConfig::default());
    let pos = Vec2::new(0.50, 0.50);
    let open = SyntheticHand {
        anchor_center: pos,
        ..SyntheticHand::default()
    }
    .build();
    fsm.step(Some(&open), pos, DT_60FPS);

    // Enter LeftDragging by holding pinch > 300 ms (20 frames = 333 ms).
    for _ in 0..20 {
        let pinch = SyntheticHand {
            anchor_center: pos,
            thumb_index_ratio: Some(0.20),
            ..SyntheticHand::default()
        }
        .build();
        fsm.step(Some(&pinch), pos, DT_60FPS);
    }
    assert_eq!(fsm.state(), GestureState::LeftDragging);

    // Lose hand for 3 consecutive frames -> transitions to NoHand and emits MouseUp + ReleaseAll.
    let mut saw_mouse_up = false;
    let mut saw_release_all = false;
    for _ in 0..3 {
        let batch = fsm.step(None, pos, DT_60FPS);
        if batch.contains(&ActionEvent::MouseUp(MouseButton::Left)) {
            saw_mouse_up = true;
        }
        if batch.contains(&ActionEvent::ReleaseAll) {
            saw_release_all = true;
        }
    }
    assert_eq!(fsm.state(), GestureState::NoHand);
    assert!(saw_mouse_up, "must release held left button when hand lost");
    assert!(saw_release_all, "must emit ReleaseAll on hand lost");
}

#[test]
fn test_right_and_middle_pinch_arbitration_and_clicks() {
    let mut fsm = GestureStateMachine::new(AppConfig::default());
    let pos = Vec2::new(0.50, 0.50);
    let open = SyntheticHand {
        anchor_center: pos,
        ..SyntheticHand::default()
    }
    .build();
    fsm.step(Some(&open), pos, DT_60FPS);

    // Right pinch (Thumb + Middle).
    let right_pinch = SyntheticHand {
        anchor_center: pos,
        thumb_middle_ratio: Some(0.20),
        ..SyntheticHand::default()
    }
    .build();
    fsm.step(Some(&right_pinch), pos, DT_60FPS);
    assert_eq!(fsm.state(), GestureState::RightPinchPending);

    let batch = fsm.step(Some(&open), pos, DT_60FPS);
    assert!(batch.contains(&ActionEvent::MouseDown(MouseButton::Right)));
    assert!(batch.contains(&ActionEvent::MouseUp(MouseButton::Right)));
    assert_eq!(fsm.state(), GestureState::Tracking);

    // Middle pinch (Thumb + Ring).
    let middle_pinch = SyntheticHand {
        anchor_center: pos,
        thumb_ring_ratio: Some(0.20),
        ..SyntheticHand::default()
    }
    .build();
    fsm.step(Some(&middle_pinch), pos, DT_60FPS);
    assert_eq!(fsm.state(), GestureState::MiddlePinchPending);

    let batch = fsm.step(Some(&open), pos, DT_60FPS);
    assert!(batch.contains(&ActionEvent::MouseDown(MouseButton::Middle)));
    assert!(batch.contains(&ActionEvent::MouseUp(MouseButton::Middle)));
}

#[test]
fn test_zoom_mode_emits_zoom_wheel_after_debounce() {
    let mut fsm = GestureStateMachine::new(AppConfig::default());
    let pos = Vec2::new(0.50, 0.50);
    let open = SyntheticHand {
        anchor_center: pos,
        ..SyntheticHand::default()
    }
    .build();
    fsm.step(Some(&open), pos, DT_60FPS);

    // Hold zoom pose (Thumb+Index+Middle extended, Ring+Pinky curled, d_idx > 0.45, spread > 0.35) for 133 ms (8 frames).
    for _ in 0..8 {
        let zoom = SyntheticHand {
            anchor_center: pos,
            extended: [true, true, false, false],
            thumb_index_ratio: Some(0.55),
            index_middle_spread_ratio: Some(0.45),
            ..SyntheticHand::default()
        }
        .build();
        fsm.step(Some(&zoom), pos, DT_60FPS);
    }
    assert_eq!(fsm.state(), GestureState::ZoomActive);

    // Widen thumb-index spread from 0.55 -> 0.85 -> emits positive ZoomWheel.
    let zoom_wider = SyntheticHand {
        anchor_center: pos,
        extended: [true, true, false, false],
        thumb_index_ratio: Some(0.85),
        index_middle_spread_ratio: Some(0.45),
        ..SyntheticHand::default()
    }
    .build();
    let batch = fsm.step(Some(&zoom_wider), pos, DT_60FPS);
    let zoom_delta = batch.iter().find_map(|e| match *e {
        ActionEvent::ZoomWheel { delta_hi_res } => Some(delta_hi_res),
        _ => None,
    });
    assert!(zoom_delta.unwrap_or(0) > 0);
}

#[test]
fn test_pinky_swipe_locks_virtual_box_after_hold_and_fires_horizontal_with_cooldown() {
    let mut fsm = GestureStateMachine::new(AppConfig::default());
    let mut pos = Vec2::new(0.60, 0.50);
    let open = SyntheticHand {
        anchor_center: pos,
        ..SyntheticHand::default()
    }
    .build();
    fsm.step(Some(&open), pos, DT_60FPS);

    // Hold Pinky-Up for 4 frames (64 ms < 75 ms) -> stays Tracking, cursor frozen, not yet armed.
    for _ in 0..4 {
        let hold = SyntheticHand {
            anchor_center: pos,
            custom_ext_ratios: [Some(0.85), Some(0.85), Some(0.88), Some(1.38)],
            ..SyntheticHand::default()
        }
        .build();
        let batch = fsm.step(Some(&hold), pos, DT_60FPS);
        assert!(batch.is_empty());
        assert_eq!(fsm.state(), GestureState::Tracking);
        assert_eq!(fsm.swipe_origin(), None);
    }

    // 5th frame (80 ms >= 75 ms) locks swipe_origin around current anchor and arms PinkySwipeArmed.
    let arm_frame = SyntheticHand {
        anchor_center: pos,
        custom_ext_ratios: [Some(0.85), Some(0.85), Some(0.88), Some(1.38)],
        ..SyntheticHand::default()
    }
    .build();
    let arm_batch = fsm.step(Some(&arm_frame), pos, DT_60FPS);
    let expected_tip = arm_frame.points[PINKY_TIP].xy();
    assert!(arm_batch.is_empty());
    assert_eq!(fsm.state(), GestureState::PinkySwipeArmed);
    let armed_origin = fsm.swipe_origin().expect("armed swipe_origin");
    assert!((armed_origin - expected_tip).length() < 1e-3);

    // Move LEFT slowly (0.012 per 16.6 ms = 0.72 s^-1, below old velocity threshold) past box edge.
    let mut fired_shortcut = None;
    let mut leaked_move_or_click = false;
    for _ in 0..12 {
        pos.x -= 0.012;
        let move_hand = SyntheticHand {
            anchor_center: pos,
            custom_ext_ratios: [Some(0.85), Some(0.85), Some(0.88), Some(1.36)],
            ..SyntheticHand::default()
        }
        .build();
        let batch = fsm.step(Some(&move_hand), pos, DT_60FPS);
        for ev in &batch {
            match *ev {
                ActionEvent::Shortcut(s) => fired_shortcut = Some(s),
                ActionEvent::MoveRelative { .. }
                | ActionEvent::MouseDown(_)
                | ActionEvent::Scroll { .. } => leaked_move_or_click = true,
                _ => {}
            }
        }
    }
    assert_eq!(fired_shortcut, Some(SystemShortcut::AltTabNext));
    assert!(!leaked_move_or_click);
    assert_eq!(fsm.state(), GestureState::Tracking);
    assert_eq!(fsm.swipe_origin(), None);

    // During 550 ms cooldown while Pinky remains raised, stay quiescent (no re-arm, no cursor leak).
    for _ in 0..10 {
        pos.x += 0.008;
        let hold_cooldown = SyntheticHand {
            anchor_center: pos,
            custom_ext_ratios: [Some(0.85), Some(0.85), Some(0.88), Some(1.16)],
            ..SyntheticHand::default()
        }
        .build();
        let batch = fsm.step(Some(&hold_cooldown), pos, DT_60FPS);
        assert!(batch.is_empty());
        assert_eq!(fsm.state(), GestureState::Tracking);
        assert_eq!(fsm.swipe_origin(), None);
    }

    // Explicitly configuring VirtualDesktop restores DesktopNext / DesktopPrev on Right/Left box exits.
    let mut vdesk_cfg = AppConfig::default();
    vdesk_cfg.gestures.swipe_horizontal_action = SwipeHorizontalAction::VirtualDesktop;
    let mut vdesk_fsm = GestureStateMachine::new(vdesk_cfg);
    let mut vpos = Vec2::new(0.45, 0.50);
    let open_v = SyntheticHand {
        anchor_center: vpos,
        ..SyntheticHand::default()
    }
    .build();
    vdesk_fsm.step(Some(&open_v), vpos, DT_60FPS);
    for _ in 0..5 {
        let hold = SyntheticHand {
            anchor_center: vpos,
            custom_ext_ratios: [Some(0.85), Some(0.85), Some(0.88), Some(1.38)],
            ..SyntheticHand::default()
        }
        .build();
        vdesk_fsm.step(Some(&hold), vpos, DT_60FPS);
    }
    assert_eq!(vdesk_fsm.state(), GestureState::PinkySwipeArmed);

    let mut desktop_right_shortcut = None;
    for _ in 0..12 {
        vpos.x += 0.012;
        let sweep = SyntheticHand {
            anchor_center: vpos,
            custom_ext_ratios: [Some(0.85), Some(0.85), Some(0.88), Some(1.36)],
            ..SyntheticHand::default()
        }
        .build();
        for ev in &vdesk_fsm.step(Some(&sweep), vpos, DT_60FPS) {
            if let ActionEvent::Shortcut(s) = *ev {
                desktop_right_shortcut = Some(s);
            }
        }
    }
    assert_eq!(desktop_right_shortcut, Some(SystemShortcut::DesktopPrev));

    // Wait out 550 ms cooldown cleanly in Open Palm, then sweep Left for DesktopNext.
    for _ in 0..36 {
        let calm = SyntheticHand {
            anchor_center: vpos,
            ..SyntheticHand::default()
        }
        .build();
        vdesk_fsm.step(Some(&calm), vpos, DT_60FPS);
    }
    for _ in 0..5 {
        let hold = SyntheticHand {
            anchor_center: vpos,
            custom_ext_ratios: [Some(0.85), Some(0.85), Some(0.88), Some(1.38)],
            ..SyntheticHand::default()
        }
        .build();
        vdesk_fsm.step(Some(&hold), vpos, DT_60FPS);
    }
    assert_eq!(vdesk_fsm.state(), GestureState::PinkySwipeArmed);
    let mut desktop_left_shortcut = None;
    for _ in 0..12 {
        vpos.x -= 0.012;
        let sweep = SyntheticHand {
            anchor_center: vpos,
            custom_ext_ratios: [Some(0.85), Some(0.85), Some(0.88), Some(1.36)],
            ..SyntheticHand::default()
        }
        .build();
        for ev in &vdesk_fsm.step(Some(&sweep), vpos, DT_60FPS) {
            if let ActionEvent::Shortcut(s) = *ev {
                desktop_left_shortcut = Some(s);
            }
        }
    }
    assert_eq!(desktop_left_shortcut, Some(SystemShortcut::DesktopNext));
}

#[test]
fn test_opening_all_fingers_stops_scroll_inertia_immediately() {
    let mut fsm = GestureStateMachine::new(AppConfig::default());
    let mut pos = Vec2::new(0.50, 0.60);
    let open = SyntheticHand {
        anchor_center: pos,
        ..SyntheticHand::default()
    }
    .build();
    fsm.step(Some(&open), pos, DT_60FPS);

    for _ in 0..7 {
        let scroll_pose = SyntheticHand {
            anchor_center: pos,
            extended: [true, true, false, false],
            index_middle_spread_ratio: Some(0.22),
            ..SyntheticHand::default()
        }
        .build();
        fsm.step(Some(&scroll_pose), pos, DT_60FPS);
    }
    assert_eq!(fsm.state(), GestureState::ScrollActive);

    // Build brisk upward scroll inertia.
    for _ in 0..6 {
        pos.y -= 0.03;
        let scroll_move = SyntheticHand {
            anchor_center: pos,
            extended: [true, true, false, false],
            index_middle_spread_ratio: Some(0.22),
            ..SyntheticHand::default()
        }
        .build();
        fsm.step(Some(&scroll_move), pos, DT_60FPS);
    }

    // Opening all four fingers into Open Palm must brake scroll inertia immediately.
    for _ in 0..5 {
        let open_brake = SyntheticHand {
            anchor_center: pos,
            extended: [true, true, true, true],
            ..SyntheticHand::default()
        }
        .build();
        let batch = fsm.step(Some(&open_brake), pos, DT_60FPS);
        assert!(
            !batch
                .iter()
                .any(|e| matches!(e, ActionEvent::Scroll { .. })),
            "opening all fingers must stop scroll inertia immediately, got {batch:?}"
        );
    }
}

#[test]
fn test_smooth_drop_from_scroll_preserves_inertia_coasting() {
    let mut fsm = GestureStateMachine::new(AppConfig::default());
    let mut pos = Vec2::new(0.50, 0.60);
    let open = SyntheticHand {
        anchor_center: pos,
        ..SyntheticHand::default()
    }
    .build();
    fsm.step(Some(&open), pos, DT_60FPS);

    for _ in 0..7 {
        let scroll_pose = SyntheticHand {
            anchor_center: pos,
            extended: [true, true, false, false],
            index_middle_spread_ratio: Some(0.22),
            ..SyntheticHand::default()
        }
        .build();
        fsm.step(Some(&scroll_pose), pos, DT_60FPS);
    }
    assert_eq!(fsm.state(), GestureState::ScrollActive);

    for _ in 0..6 {
        pos.y -= 0.03;
        let scroll_move = SyntheticHand {
            anchor_center: pos,
            extended: [true, true, false, false],
            index_middle_spread_ratio: Some(0.22),
            ..SyntheticHand::default()
        }
        .build();
        fsm.step(Some(&scroll_move), pos, DT_60FPS);
    }

    // Drop fingers slightly into relaxed Neutral posture (NOT all-extended Open Palm) -> keeps coasting.
    let mut coast_count = 0;
    for _ in 0..8 {
        let neutral_drop = SyntheticHand {
            anchor_center: pos,
            custom_ext_ratios: [Some(1.04); 4],
            ..SyntheticHand::default()
        }
        .build();
        let batch = fsm.step(Some(&neutral_drop), pos, DT_60FPS);
        coast_count += batch
            .iter()
            .filter(|e| matches!(e, ActionEvent::Scroll { .. }))
            .count();
    }
    assert!(
        coast_count >= 2,
        "smooth drop out of scroll must preserve inertia coasting"
    );
}

#[test]
fn test_zoom_ignores_raw_jitter_and_emits_clean_detents() {
    let mut fsm = GestureStateMachine::new(AppConfig::default());
    let pos = Vec2::new(0.50, 0.50);
    let open = SyntheticHand {
        anchor_center: pos,
        ..SyntheticHand::default()
    }
    .build();
    fsm.step(Some(&open), pos, DT_60FPS);

    // Enter zoom mode cleanly.
    for _ in 0..8 {
        let zoom = SyntheticHand {
            anchor_center: pos,
            extended: [true, true, false, false],
            thumb_index_ratio: Some(0.55),
            index_middle_spread_ratio: Some(0.45),
            ..SyntheticHand::default()
        }
        .build();
        fsm.step(Some(&zoom), pos, DT_60FPS);
    }
    assert_eq!(fsm.state(), GestureState::ZoomActive);

    // Raw +/-0.02 fingertip jitter while holding must NOT oscillate +/- ZoomWheel ticks.
    for i in 0..12 {
        let jitter = if i % 2 == 0 { 0.54 } else { 0.56 };
        let noisy = SyntheticHand {
            anchor_center: pos,
            extended: [true, true, false, false],
            thumb_index_ratio: Some(jitter),
            index_middle_spread_ratio: Some(0.45),
            ..SyntheticHand::default()
        }
        .build();
        let batch = fsm.step(Some(&noisy), pos, DT_60FPS);
        assert!(
            !batch
                .iter()
                .any(|e| matches!(e, ActionEvent::ZoomWheel { .. })),
            "small raw fingertip jitter must not fire ZoomWheel spam, got {batch:?}"
        );
    }

    // Smooth intentional spread from 0.55 -> 0.88 over 8 frames emits clean positive detents.
    let mut deltas = Vec::new();
    for i in 1..=8 {
        let spread = 0.55 + (i as f32 / 8.0) * 0.33;
        let wider = SyntheticHand {
            anchor_center: pos,
            extended: [true, true, false, false],
            thumb_index_ratio: Some(spread),
            index_middle_spread_ratio: Some(0.45),
            ..SyntheticHand::default()
        }
        .build();
        let batch = fsm.step(Some(&wider), pos, DT_60FPS);
        for ev in &batch {
            if let ActionEvent::ZoomWheel { delta_hi_res } = *ev {
                deltas.push(delta_hi_res);
            }
        }
    }
    assert!(!deltas.is_empty(), "expected clean zoom detents");
    assert!(
        deltas.iter().all(|&d| d >= 60),
        "each zoom step must be clean >=60 detent units without negative bounce: {deltas:?}"
    );
}

#[test]
fn test_pinky_swipe_vertical_box_fires_overview_and_show_desktop_without_scrolling() {
    let mut fsm = GestureStateMachine::new(AppConfig::default());
    let mut pos = Vec2::new(0.50, 0.60);
    let open = SyntheticHand {
        anchor_center: pos,
        ..SyntheticHand::default()
    }
    .build();
    fsm.step(Some(&open), pos, DT_60FPS);

    // Arm Pinky-Up virtual box (5 frames >= 75 ms).
    let mut expected_tip = Vec2::ZERO;
    for _ in 0..5 {
        let hold = SyntheticHand {
            anchor_center: pos,
            custom_ext_ratios: [Some(0.85), Some(0.85), Some(0.88), Some(1.38)],
            ..SyntheticHand::default()
        }
        .build();
        expected_tip = hold.points[PINKY_TIP].xy();
        fsm.step(Some(&hold), pos, DT_60FPS);
    }
    assert_eq!(fsm.state(), GestureState::PinkySwipeArmed);
    let armed_origin = fsm.swipe_origin().expect("armed swipe_origin");
    assert!((armed_origin - expected_tip).length() < 1e-3);

    // Gently push past the TOP edge of the virtual box (disp.y <= -0.11) -> TaskOverview, ZERO Scroll.
    let mut fired_up = None;
    let mut any_scroll = false;
    for _ in 0..12 {
        pos.y -= 0.012;
        let sweep_up = SyntheticHand {
            anchor_center: pos,
            custom_ext_ratios: [Some(0.85), Some(0.85), Some(0.88), Some(1.34)],
            ..SyntheticHand::default()
        }
        .build();
        let batch = fsm.step(Some(&sweep_up), pos, DT_60FPS);
        for ev in &batch {
            match *ev {
                ActionEvent::Shortcut(sc) => fired_up = Some(sc),
                ActionEvent::Scroll { .. } => any_scroll = true,
                _ => {}
            }
        }
    }
    assert_eq!(fired_up, Some(SystemShortcut::TaskOverview));
    assert!(
        !any_scroll,
        "Pinky vertical swipe must not emit Scroll events"
    );

    // Wait out 550 ms cooldown, re-arm, then push past BOTTOM edge -> ShowDesktop, ZERO Scroll.
    for _ in 0..36 {
        let calm = SyntheticHand {
            anchor_center: pos,
            custom_ext_ratios: [Some(1.04); 4],
            ..SyntheticHand::default()
        }
        .build();
        fsm.step(Some(&calm), pos, DT_60FPS);
    }
    for _ in 0..5 {
        let hold = SyntheticHand {
            anchor_center: pos,
            custom_ext_ratios: [Some(0.85), Some(0.85), Some(0.88), Some(1.38)],
            ..SyntheticHand::default()
        }
        .build();
        fsm.step(Some(&hold), pos, DT_60FPS);
    }
    assert_eq!(fsm.state(), GestureState::PinkySwipeArmed);

    let mut fired_down = None;
    let mut scroll_on_down = false;
    for _ in 0..12 {
        pos.y += 0.012;
        let sweep_down = SyntheticHand {
            anchor_center: pos,
            custom_ext_ratios: [Some(0.85), Some(0.85), Some(0.88), Some(1.34)],
            ..SyntheticHand::default()
        }
        .build();
        let batch = fsm.step(Some(&sweep_down), pos, DT_60FPS);
        for ev in &batch {
            match *ev {
                ActionEvent::Shortcut(sc) => fired_down = Some(sc),
                ActionEvent::Scroll { .. } => scroll_on_down = true,
                _ => {}
            }
        }
    }
    assert_eq!(fired_down, Some(SystemShortcut::ShowDesktop));
    assert!(
        !scroll_on_down,
        "Pinky downward swipe must not emit Scroll events"
    );
}

#[test]
fn test_pinky_swipe_tolerates_ring_coupling_and_thumb_wrap_without_clicks() {
    let mut fsm = GestureStateMachine::new(AppConfig::default());
    let mut pos = Vec2::new(0.55, 0.50);
    let open = SyntheticHand {
        anchor_center: pos,
        ..SyntheticHand::default()
    }
    .build();
    fsm.step(Some(&open), pos, DT_60FPS);

    // Case A: Coupled Neutral Ring (1.12) + extended Pinky (1.38) + Thumb wrapped over curled Index/Middle.
    let make_coupled_wrapped = |anchor: Vec2, ring_ext: f32, pinky_ext: f32| {
        let mut lm = SyntheticHand {
            anchor_center: anchor,
            custom_ext_ratios: [Some(0.85), Some(0.85), Some(ring_ext), Some(pinky_ext)],
            ..SyntheticHand::default()
        }
        .build();
        lm.points[THUMB_TIP] = Vec3::new(
            (lm.points[INDEX_TIP].x + lm.points[MIDDLE_TIP].x) * 0.5,
            (lm.points[INDEX_TIP].y + lm.points[MIDDLE_TIP].y) * 0.5,
            0.0,
        );
        lm
    };

    let sample_lm = make_coupled_wrapped(pos, 1.12, 1.38);
    let p = sample_lm.pinch_ratios();
    assert!(p.index < 0.25 && p.middle < 0.25);

    let mut any_click = false;
    let mut moved_cursor = false;
    for _ in 0..5 {
        let lm = make_coupled_wrapped(pos, 1.12, 1.38);
        for ev in &fsm.step(Some(&lm), pos, DT_60FPS) {
            match *ev {
                ActionEvent::MouseDown(_) | ActionEvent::MouseUp(_) => any_click = true,
                ActionEvent::MoveRelative { .. } => moved_cursor = true,
                _ => {}
            }
        }
    }
    assert_eq!(fsm.state(), GestureState::PinkySwipeArmed);
    assert!(!any_click, "Thumb-wrapped Pinky-Up must never click");
    assert!(!moved_cursor, "Pinky-Up arming must freeze cursor");

    // Swipe past edge while thumb remains wrapped -> fires shortcut and arms pinch_rearm_mask on exit.
    let mut saw_shortcut = None;
    for _ in 0..12 {
        pos.x -= 0.012;
        let lm = make_coupled_wrapped(pos, 1.12, 1.36);
        for ev in &fsm.step(Some(&lm), pos, DT_60FPS) {
            match *ev {
                ActionEvent::Shortcut(s) => saw_shortcut = Some(s),
                ActionEvent::MouseDown(_) | ActionEvent::MouseUp(_) => any_click = true,
                _ => {}
            }
        }
    }
    assert_eq!(saw_shortcut, Some(SystemShortcut::AltTabNext));
    assert!(!any_click);

    // Lower Pinky right away while thumb stays tucked -> must NOT fire a phantom click on exit.
    let dropped_still_tucked = make_coupled_wrapped(pos, 0.88, 0.90);
    for ev in &fsm.step(Some(&dropped_still_tucked), pos, DT_60FPS) {
        if matches!(*ev, ActionEvent::MouseDown(_) | ActionEvent::MouseUp(_)) {
            any_click = true;
        }
    }
    assert!(!any_click);

    // During cooldown, wrapping thumb while keeping Pinky weakly raised (1.16) arms pinch_rearm_mask
    // so crossing cooldown expiration without lifting thumb still never emits a phantom click.
    for _ in 0..35 {
        let mut hold_weak_pinky = make_coupled_wrapped(pos, 0.90, 1.15);
        hold_weak_pinky.points[THUMB_TIP] = Vec3::new(
            (hold_weak_pinky.points[INDEX_TIP].x + hold_weak_pinky.points[MIDDLE_TIP].x) * 0.5,
            (hold_weak_pinky.points[INDEX_TIP].y + hold_weak_pinky.points[MIDDLE_TIP].y) * 0.5,
            0.0,
        );
        for ev in &fsm.step(Some(&hold_weak_pinky), pos, DT_60FPS) {
            if matches!(*ev, ActionEvent::MouseDown(_) | ActionEvent::MouseUp(_)) {
                any_click = true;
            }
        }
    }
    assert!(!any_click);

    // Wait out remaining cooldown in Open Palm, then confirm thumb pinch re-armed normally.
    for _ in 0..36 {
        let calm = SyntheticHand {
            anchor_center: pos,
            ..SyntheticHand::default()
        }
        .build();
        fsm.step(Some(&calm), pos, DT_60FPS);
    }
    let thumb_pinch = SyntheticHand {
        anchor_center: pos,
        extended: [true, true, true, false],
        thumb_index_ratio: Some(0.20),
        ..SyntheticHand::default()
    }
    .build();
    fsm.step(Some(&thumb_pinch), pos, DT_60FPS);
    assert_eq!(fsm.state(), GestureState::LeftPinchPending);

    // Case B: If LeftPinchPending or RightPinchPending starts while Pinky is still curled,
    // raising Pinky cancels cleanly without emitting any click.
    let open_reset = SyntheticHand {
        anchor_center: pos,
        ..SyntheticHand::default()
    }
    .build();

    let mut fsm_b = GestureStateMachine::new(AppConfig::default());
    fsm_b.step(Some(&open_reset), pos, DT_60FPS);
    let pinch_left_start = SyntheticHand {
        anchor_center: pos,
        extended: [true, true, true, false],
        thumb_index_ratio: Some(0.20),
        ..SyntheticHand::default()
    }
    .build();
    fsm_b.step(Some(&pinch_left_start), pos, DT_60FPS);
    assert_eq!(fsm_b.state(), GestureState::LeftPinchPending);

    let transition_to_pinky = make_coupled_wrapped(pos, 0.90, 1.38);
    let cancel_left = fsm_b.step(Some(&transition_to_pinky), pos, DT_60FPS);
    assert!(
        !cancel_left
            .iter()
            .any(|ev| matches!(*ev, ActionEvent::MouseDown(_) | ActionEvent::MouseUp(_)))
    );
    assert_eq!(fsm_b.state(), GestureState::Tracking);

    // Same for RightPinchPending:
    let mut fsm_r = GestureStateMachine::new(AppConfig::default());
    fsm_r.step(Some(&open_reset), pos, DT_60FPS);
    let pinch_right_start = SyntheticHand {
        anchor_center: pos,
        extended: [true, true, true, false],
        thumb_middle_ratio: Some(0.20),
        ..SyntheticHand::default()
    }
    .build();
    fsm_r.step(Some(&pinch_right_start), pos, DT_60FPS);
    assert_eq!(fsm_r.state(), GestureState::RightPinchPending);

    let cancel_right = fsm_r.step(Some(&transition_to_pinky), pos, DT_60FPS);
    assert!(
        !cancel_right
            .iter()
            .any(|ev| matches!(*ev, ActionEvent::MouseDown(_) | ActionEvent::MouseUp(_)))
    );
    assert_eq!(fsm_r.state(), GestureState::Tracking);
}

#[test]
fn test_pinky_swipe_entry_debounce_rejects_fist_transition_and_fist_clutch_keeps_option_a_lock() {
    let mut fsm = GestureStateMachine::new(AppConfig::default());
    let pos = Vec2::new(0.50, 0.50);
    let open = SyntheticHand {
        anchor_center: pos,
        ..SyntheticHand::default()
    }
    .build();
    fsm.step(Some(&open), pos, DT_60FPS);

    // Closing palm -> 2 frames (33 ms) with Pinky lagging up before Fist seals must NOT arm PinkySwipeArmed.
    for _ in 0..2 {
        let lagging_pinky = SyntheticHand {
            anchor_center: pos,
            custom_ext_ratios: [Some(0.85), Some(0.85), Some(0.85), Some(1.35)],
            ..SyntheticHand::default()
        }
        .build();
        fsm.step(Some(&lagging_pinky), pos, DT_60FPS);
        assert_ne!(fsm.state(), GestureState::PinkySwipeArmed);
    }

    // Enter FistClutch cleanly (4 frames >= 60 ms).
    for _ in 0..4 {
        let fist = SyntheticHand {
            anchor_center: pos,
            extended: [false, false, false, false],
            ..SyntheticHand::default()
        }
        .build();
        fsm.step(Some(&fist), pos, DT_60FPS);
    }
    assert_eq!(fsm.state(), GestureState::FistClutch);

    // Decision #1 (Option A): lifting Pinky ALONE inside FistClutch (1 finger > 1.12) stays in FistClutch!
    for _ in 0..10 {
        let loose_pinky_in_fist = SyntheticHand {
            anchor_center: pos + Vec2::new(0.05, 0.0),
            custom_ext_ratios: [Some(0.85), Some(0.85), Some(0.85), Some(1.40)],
            ..SyntheticHand::default()
        }
        .build();
        let batch = fsm.step(
            Some(&loose_pinky_in_fist),
            pos + Vec2::new(0.05, 0.0),
            DT_60FPS,
        );
        assert!(batch.is_empty());
        assert_eq!(fsm.state(), GestureState::FistClutch);
    }
}

#[test]
fn test_pinky_swipe_disabled_axes_gating() {
    // 1) Both axes Disabled: Pinky-Up never arms PinkySwipeArmed and still keeps 1-finger cursor frozen;
    //    opening >= 2 fingers resumes cursor motion cleanly.
    let mut all_off_cfg = AppConfig::default();
    all_off_cfg.gestures.swipe_horizontal_action = SwipeHorizontalAction::Disabled;
    all_off_cfg.gestures.swipe_vertical_action = SwipeVerticalAction::Disabled;
    let mut fsm_off = GestureStateMachine::new(all_off_cfg);
    let mut pos = Vec2::new(0.50, 0.50);
    let open = SyntheticHand {
        anchor_center: pos,
        ..SyntheticHand::default()
    }
    .build();
    fsm_off.step(Some(&open), pos, DT_60FPS);

    let mut moved_while_pinky_up = false;
    for _ in 0..10 {
        pos.x += 0.012;
        let pinky_hand = SyntheticHand {
            anchor_center: pos,
            custom_ext_ratios: [Some(0.85), Some(0.85), Some(0.88), Some(1.38)],
            ..SyntheticHand::default()
        }
        .build();
        for ev in &fsm_off.step(Some(&pinky_hand), pos, DT_60FPS) {
            if matches!(*ev, ActionEvent::MoveRelative { .. }) {
                moved_while_pinky_up = true;
            }
        }
        assert_eq!(fsm_off.state(), GestureState::Tracking);
        assert_eq!(fsm_off.swipe_origin(), None);
    }
    assert!(!moved_while_pinky_up);

    let mut resumed_move = false;
    for _ in 0..3 {
        pos.x += 0.015;
        let palm_hand = SyntheticHand {
            anchor_center: pos,
            ..SyntheticHand::default()
        }
        .build();
        for ev in &fsm_off.step(Some(&palm_hand), pos, DT_60FPS) {
            if matches!(*ev, ActionEvent::MoveRelative { dx, .. } if dx > 0) {
                resumed_move = true;
            }
        }
    }
    assert!(resumed_move);

    // 2) Only Horizontal Disabled + Vertical Overview: crossing X past PINKY_SWIPE_BOX_RADIUS stays armed
    //    without triggering cooldown, then crossing Y fires TaskOverview cleanly.
    let mut vert_only_cfg = AppConfig::default();
    vert_only_cfg.gestures.swipe_horizontal_action = SwipeHorizontalAction::Disabled;
    vert_only_cfg.gestures.swipe_vertical_action = SwipeVerticalAction::Overview;
    let mut fsm_vert = GestureStateMachine::new(vert_only_cfg);
    let origin = Vec2::new(0.50, 0.60);
    let open_v = SyntheticHand {
        anchor_center: origin,
        ..SyntheticHand::default()
    }
    .build();
    fsm_vert.step(Some(&open_v), origin, DT_60FPS);

    let mut expected_tip = Vec2::ZERO;
    for _ in 0..5 {
        let hold = SyntheticHand {
            anchor_center: origin,
            custom_ext_ratios: [Some(0.85), Some(0.85), Some(0.88), Some(1.38)],
            ..SyntheticHand::default()
        }
        .build();
        expected_tip = hold.points[PINKY_TIP].xy();
        fsm_vert.step(Some(&hold), origin, DT_60FPS);
    }
    assert_eq!(fsm_vert.state(), GestureState::PinkySwipeArmed);
    let vert_origin = fsm_vert.swipe_origin().expect("armed swipe_origin");
    assert!((vert_origin - expected_tip).length() < 1e-3);

    // Cross horizontal Disabled edge diagonally -> remains PinkySwipeArmed!
    let mut cur = origin;
    for _ in 0..8 {
        cur.x -= 0.018;
        cur.y -= 0.004;
        let diag_x = SyntheticHand {
            anchor_center: cur,
            custom_ext_ratios: [Some(0.85), Some(0.85), Some(0.88), Some(1.36)],
            ..SyntheticHand::default()
        }
        .build();
        let batch_x = fsm_vert.step(Some(&diag_x), cur, DT_60FPS);
        assert!(batch_x.is_empty());
        assert_eq!(fsm_vert.state(), GestureState::PinkySwipeArmed);
    }

    // Continue Up past vertical threshold (even with |disp.x| > |disp.y|) -> TaskOverview fires cleanly.
    let mut fired_overview = false;
    for _ in 0..8 {
        cur.y -= 0.018;
        let diag_y = SyntheticHand {
            anchor_center: cur,
            custom_ext_ratios: [Some(0.85), Some(0.85), Some(0.88), Some(1.36)],
            ..SyntheticHand::default()
        }
        .build();
        if fsm_vert
            .step(Some(&diag_y), cur, DT_60FPS)
            .contains(&ActionEvent::Shortcut(SystemShortcut::TaskOverview))
        {
            fired_overview = true;
            break;
        }
    }
    assert!(fired_overview);
    assert_eq!(fsm_vert.state(), GestureState::Tracking);
}

#[test]
fn test_absolute_mode_lookback_click_restores_buffered_position() {
    let mut cfg = AppConfig::default();
    cfg.pointer.mode = PointerMode::Absolute;
    let mut fsm = GestureStateMachine::new(cfg);

    // Anchor moves smoothly in tracking: at t = 0..48 ms around (0.50, 0.50), then drifts to (0.45, 0.55).
    let stable_pos = Vec2::new(0.50, 0.50);
    for _ in 0..3 {
        let h = SyntheticHand {
            anchor_center: stable_pos,
            ..SyntheticHand::default()
        }
        .build();
        fsm.step(Some(&h), stable_pos, DT_60FPS);
    }

    let drifted_pos = Vec2::new(0.45, 0.55);
    for _ in 0..2 {
        let h = SyntheticHand {
            anchor_center: drifted_pos,
            ..SyntheticHand::default()
        }
        .build();
        fsm.step(Some(&h), drifted_pos, DT_60FPS);
    }

    // Pinch then release.
    let pinch = SyntheticHand {
        anchor_center: drifted_pos,
        thumb_index_ratio: Some(0.20),
        ..SyntheticHand::default()
    }
    .build();
    fsm.step(Some(&pinch), drifted_pos, DT_60FPS);

    let release = SyntheticHand {
        anchor_center: drifted_pos,
        thumb_index_ratio: Some(0.45),
        ..SyntheticHand::default()
    }
    .build();
    let batch = fsm.step(Some(&release), drifted_pos, DT_60FPS);

    let rewind_abs = batch.iter().find_map(|e| match *e {
        ActionEvent::MoveAbsolute { nx, ny } => Some(Vec2::new(nx, ny)),
        _ => None,
    });
    let restored = rewind_abs.expect("MoveAbsolute rewind emitted");
    assert!((restored - Vec2::new(0.50, 0.50)).length() < 1e-4);
    assert!(batch.contains(&ActionEvent::MouseDown(MouseButton::Left)));
    assert!(batch.contains(&ActionEvent::MouseUp(MouseButton::Left)));
}

#[test]
fn test_two_finger_scroll_works_with_clenched_thumb_and_freezes_entry_drift() {
    let mut cfg = AppConfig::default();
    cfg.pointer.deadzone = 0.0;
    let mut fsm = GestureStateMachine::new(cfg);
    let mut pos = Vec2::new(0.50, 0.50);

    let open = SyntheticHand {
        anchor_center: pos,
        ..SyntheticHand::default()
    }
    .build();
    fsm.step(Some(&open), pos, DT_60FPS);

    // Hold Index+Middle straight (>1.22), Ring+Pinky curled (<1.05), AND Thumb clenched in
    // close to curled Ring/Palm across the 90 ms entry window: must freeze cursor and enter ScrollActive.
    for frame in 0..6 {
        pos.y -= 0.003;
        let mut clenched_scroll = SyntheticHand {
            anchor_center: pos,
            custom_ext_ratios: [Some(1.42), Some(1.45), Some(0.75), Some(0.72)],
            index_middle_spread_ratio: Some(0.22),
            ..SyntheticHand::default()
        }
        .build();
        clenched_scroll.points[THUMB_TIP] =
            clenched_scroll.points[RING_TIP] + Vec3::new(0.0, 0.16 * 0.16, 0.0);
        let batch = fsm.step(Some(&clenched_scroll), pos, DT_60FPS);
        assert!(
            !batch.iter().any(|e| matches!(
                e,
                ActionEvent::MoveRelative { .. }
                    | ActionEvent::MouseDown(_)
                    | ActionEvent::MouseUp(_)
            )),
            "scroll entry frame {frame} leaked move or click: {batch:?}"
        );
    }
    assert_eq!(fsm.state(), GestureState::ScrollActive);

    // Continue scrolling even if 2D projection brings Thumb near Index/Middle (0.24).
    pos.y -= 0.03;
    let active_clenched = SyntheticHand {
        anchor_center: pos,
        custom_ext_ratios: [Some(1.30), Some(1.32), Some(0.76), Some(0.74)],
        index_middle_spread_ratio: Some(0.22),
        thumb_index_ratio: Some(0.24),
        ..SyntheticHand::default()
    }
    .build();
    let batch = fsm.step(Some(&active_clenched), pos, DT_60FPS);
    assert_eq!(fsm.state(), GestureState::ScrollActive);
    assert!(
        batch
            .iter()
            .any(|e| matches!(e, ActionEvent::Scroll { dy_hi_res, .. } if *dy_hi_res < 0)),
        "expected upward scroll delta with clenched thumb, got {batch:?}"
    );
}

#[test]
fn test_disabled_secondary_pinches_do_not_block_left_click() {
    let mut cfg = AppConfig::default();
    cfg.gestures.enable_middle_click = false;
    cfg.gestures.enable_right_click = false;
    let mut fsm = GestureStateMachine::new(cfg);
    let pos = Vec2::new(0.50, 0.50);

    let open = SyntheticHand {
        anchor_center: pos,
        ..SyntheticHand::default()
    }
    .build();
    fsm.step(Some(&open), pos, DT_60FPS);

    // Thumb-Index is 0.22 while disabled Thumb-Ring is closer (0.16): Left Click must still fire.
    let mut pinch = SyntheticHand {
        anchor_center: pos,
        thumb_index_ratio: Some(0.22),
        ..SyntheticHand::default()
    }
    .build();
    pinch.points[RING_TIP] = pinch.points[THUMB_TIP] + Vec3::new(0.16 * 0.16, 0.0, 0.0);
    fsm.step(Some(&pinch), pos, DT_60FPS);
    assert_eq!(fsm.state(), GestureState::LeftPinchPending);

    let batch = fsm.step(Some(&open), pos, DT_60FPS);
    assert!(batch.contains(&ActionEvent::MouseDown(MouseButton::Left)));
    assert!(batch.contains(&ActionEvent::MouseUp(MouseButton::Left)));
}

#[test]
fn test_closing_fist_cancels_pending_pinches_without_click_or_drag() {
    let mut fsm = GestureStateMachine::new(AppConfig::default());
    let mut pos = Vec2::new(0.50, 0.50);
    let open = SyntheticHand {
        anchor_center: pos,
        ..SyntheticHand::default()
    }
    .build();
    fsm.step(Some(&open), pos, DT_60FPS);

    // Frame 1: 3 fingers curled, Pinky lagging by 1 frame (Neutral=1.05), Thumb brushes Index (<0.28).
    let transition = SyntheticHand {
        anchor_center: pos,
        custom_ext_ratios: [Some(0.92), Some(0.90), Some(0.88), Some(1.05)],
        thumb_index_ratio: Some(0.22),
        ..SyntheticHand::default()
    }
    .build();
    fsm.step(Some(&transition), pos, DT_60FPS);
    assert_eq!(fsm.state(), GestureState::LeftPinchPending);

    // Frame 2+: Pinky completes Fist (all 4 Curled) and user sweeps hand > 0.025 to clutch-reposition.
    for _ in 0..4 {
        pos.x += 0.02;
        let fist = SyntheticHand {
            anchor_center: pos,
            extended: [false, false, false, false],
            thumb_index_ratio: Some(0.22),
            ..SyntheticHand::default()
        }
        .build();
        let batch = fsm.step(Some(&fist), pos, DT_60FPS);
        assert!(
            !batch.iter().any(|e| matches!(
                e,
                ActionEvent::MouseDown(_)
                    | ActionEvent::MouseUp(_)
                    | ActionEvent::MoveRelative { .. }
            )),
            "fist completion must cancel pending pinch without click or drag: {batch:?}"
        );
    }
    assert_eq!(fsm.state(), GestureState::FistClutch);
}

#[test]
fn test_secondary_pinch_timeout_unfreezes_cursor_without_rearming() {
    let mut cfg = AppConfig::default();
    cfg.pointer.deadzone = 0.0;
    let mut fsm = GestureStateMachine::new(cfg);
    let mut pos = Vec2::new(0.40, 0.50);
    let open = SyntheticHand {
        anchor_center: pos,
        ..SyntheticHand::default()
    }
    .build();
    fsm.step(Some(&open), pos, DT_60FPS);

    // Hold Thumb+Middle pinch past 450 ms (30 frames = 500 ms) without releasing.
    for _ in 0..30 {
        let right_hold = SyntheticHand {
            anchor_center: pos,
            thumb_middle_ratio: Some(0.22),
            ..SyntheticHand::default()
        }
        .build();
        let batch = fsm.step(Some(&right_hold), pos, DT_60FPS);
        assert!(
            !batch
                .iter()
                .any(|e| matches!(e, ActionEvent::MouseDown(_) | ActionEvent::MouseUp(_)))
        );
    }
    assert_eq!(fsm.state(), GestureState::Tracking);

    // Moving while still pinched after timeout must emit cursor motion and NOT re-enter RightPinchPending.
    pos.x += 0.02;
    let still_pinched = SyntheticHand {
        anchor_center: pos,
        thumb_middle_ratio: Some(0.24),
        ..SyntheticHand::default()
    }
    .build();
    let batch = fsm.step(Some(&still_pinched), pos, DT_60FPS);
    assert_eq!(fsm.state(), GestureState::Tracking);
    assert!(collect_relative_move(&batch).0 > 0);
}

#[test]
fn test_zoom_out_exit_while_pinched_does_not_fire_left_click() {
    let mut fsm = GestureStateMachine::new(AppConfig::default());
    let pos = Vec2::new(0.50, 0.50);
    let open = SyntheticHand {
        anchor_center: pos,
        ..SyntheticHand::default()
    }
    .build();
    fsm.step(Some(&open), pos, DT_60FPS);

    for _ in 0..8 {
        let zoom = SyntheticHand {
            anchor_center: pos,
            extended: [true, true, false, false],
            thumb_index_ratio: Some(0.55),
            index_middle_spread_ratio: Some(0.45),
            ..SyntheticHand::default()
        }
        .build();
        fsm.step(Some(&zoom), pos, DT_60FPS);
    }
    assert_eq!(fsm.state(), GestureState::ZoomActive);

    // Zoom all the way in/out until Thumb+Index < 0.28, then drop V-spread to <= 0.22 to exit Zoom.
    let zoom_pinch = SyntheticHand {
        anchor_center: pos,
        extended: [true, true, false, false],
        thumb_index_ratio: Some(0.22),
        index_middle_spread_ratio: Some(0.40),
        ..SyntheticHand::default()
    }
    .build();
    fsm.step(Some(&zoom_pinch), pos, DT_60FPS);

    let zoom_exit_still_pinched = SyntheticHand {
        anchor_center: pos,
        extended: [true, true, true, true],
        thumb_index_ratio: Some(0.22),
        index_middle_spread_ratio: Some(0.18),
        ..SyntheticHand::default()
    }
    .build();
    fsm.step(Some(&zoom_exit_still_pinched), pos, DT_60FPS);
    assert_eq!(fsm.state(), GestureState::Tracking);

    // Staying pinched on the next frame in Tracking must NOT arm LeftPinchPending until released.
    let next_still_pinched = fsm.step(Some(&zoom_exit_still_pinched), pos, DT_60FPS);
    assert_eq!(fsm.state(), GestureState::Tracking);
    assert!(
        next_still_pinched
            .iter()
            .all(|e| !matches!(e, ActionEvent::MouseDown(_) | ActionEvent::MouseUp(_)))
    );

    // Releasing fingers after exiting zoom must NOT fire a Left Click.
    let batch = fsm.step(Some(&open), pos, DT_60FPS);
    assert!(
        !batch
            .iter()
            .any(|e| matches!(e, ActionEvent::MouseDown(_) | ActionEvent::MouseUp(_)))
    );
}

#[test]
fn test_clenching_fist_stops_scroll_inertia_immediately() {
    let mut fsm = GestureStateMachine::new(AppConfig::default());
    let mut pos = Vec2::new(0.50, 0.60);
    let open = SyntheticHand {
        anchor_center: pos,
        ..SyntheticHand::default()
    }
    .build();
    fsm.step(Some(&open), pos, DT_60FPS);

    for _ in 0..7 {
        let scroll_pose = SyntheticHand {
            anchor_center: pos,
            extended: [true, true, false, false],
            index_middle_spread_ratio: Some(0.22),
            ..SyntheticHand::default()
        }
        .build();
        fsm.step(Some(&scroll_pose), pos, DT_60FPS);
    }
    for _ in 0..6 {
        pos.y -= 0.03;
        let scroll_move = SyntheticHand {
            anchor_center: pos,
            extended: [true, true, false, false],
            index_middle_spread_ratio: Some(0.22),
            ..SyntheticHand::default()
        }
        .build();
        fsm.step(Some(&scroll_move), pos, DT_60FPS);
    }

    for _ in 0..4 {
        let fist = SyntheticHand {
            anchor_center: pos,
            extended: [false, false, false, false],
            ..SyntheticHand::default()
        }
        .build();
        let batch = fsm.step(Some(&fist), pos, DT_60FPS);
        assert!(
            !batch
                .iter()
                .any(|e| matches!(e, ActionEvent::Scroll { .. })),
            "clenching fist must stop scroll inertia immediately, got {batch:?}"
        );
    }
    assert_eq!(fsm.state(), GestureState::FistClutch);
}

#[test]
fn test_secondary_pinch_cancels_on_strict_scroll_entry_pose() {
    let mut fsm = GestureStateMachine::new(AppConfig::default());
    let pos = Vec2::new(0.50, 0.50);
    let open = SyntheticHand {
        anchor_center: pos,
        ..SyntheticHand::default()
    }
    .build();
    fsm.step(Some(&open), pos, DT_60FPS);

    // Frame 1: Index lags at 1.10 while Ring+Pinky curl and clenched Thumb sits near Middle (0.22).
    let mut lagged = SyntheticHand {
        anchor_center: pos,
        custom_ext_ratios: [Some(1.10), Some(1.42), Some(0.75), Some(0.72)],
        ..SyntheticHand::default()
    }
    .build();
    lagged.points[THUMB_TIP] = lagged.points[MIDDLE_TIP] + Vec3::new(0.0, 0.22 * 0.16, 0.0);
    fsm.step(Some(&lagged), pos, DT_60FPS);
    assert_eq!(fsm.state(), GestureState::RightPinchPending);

    // Frame 2+: Index finishes extending (>1.22) into strict scroll pose; must cancel RightPinchPending
    // with zero click and transition into ScrollActive.
    for _ in 0..7 {
        let mut scroll_pose = SyntheticHand {
            anchor_center: pos,
            custom_ext_ratios: [Some(1.42), Some(1.45), Some(0.75), Some(0.72)],
            index_middle_spread_ratio: Some(0.22),
            ..SyntheticHand::default()
        }
        .build();
        scroll_pose.points[THUMB_TIP] =
            scroll_pose.points[MIDDLE_TIP] + Vec3::new(0.0, 0.22 * 0.16, 0.0);
        let batch = fsm.step(Some(&scroll_pose), pos, DT_60FPS);
        assert!(
            !batch
                .iter()
                .any(|e| matches!(e, ActionEvent::MouseDown(_) | ActionEvent::MouseUp(_))),
            "completing scroll pose must cancel RightPinchPending without click: {batch:?}"
        );
    }
    assert_eq!(fsm.state(), GestureState::ScrollActive);
}

#[test]
fn test_masked_tight_pinch_still_shields_looser_adjacent_pinch() {
    let mut fsm = GestureStateMachine::new(AppConfig::default());
    let pos = Vec2::new(0.50, 0.50);
    let open = SyntheticHand {
        anchor_center: pos,
        ..SyntheticHand::default()
    }
    .build();
    fsm.step(Some(&open), pos, DT_60FPS);

    // Enter ZoomActive and pinch Thumb+Index to 0.20 before exiting Zoom.
    for _ in 0..8 {
        let zoom = SyntheticHand {
            anchor_center: pos,
            extended: [true, true, false, false],
            thumb_index_ratio: Some(0.55),
            index_middle_spread_ratio: Some(0.45),
            ..SyntheticHand::default()
        }
        .build();
        fsm.step(Some(&zoom), pos, DT_60FPS);
    }
    assert_eq!(fsm.state(), GestureState::ZoomActive);

    let mut zoom_exit = SyntheticHand {
        anchor_center: pos,
        extended: [true, true, true, true],
        thumb_index_ratio: Some(0.20),
        index_middle_spread_ratio: Some(0.18),
        ..SyntheticHand::default()
    }
    .build();
    fsm.step(Some(&zoom_exit), pos, DT_60FPS);
    assert_eq!(fsm.state(), GestureState::Tracking);

    // Next frame in Tracking: Thumb-Index is still tighter (0.20, masked) while Thumb-Middle
    // brushes 0.26 (<0.28). Masked tighter Left pinch must still shield looser Right Click!
    zoom_exit.points[MIDDLE_TIP] = zoom_exit.points[THUMB_TIP] + Vec3::new(0.0, 0.26 * 0.16, 0.0);
    let batch = fsm.step(Some(&zoom_exit), pos, DT_60FPS);
    assert_eq!(fsm.state(), GestureState::Tracking);
    assert!(
        !batch
            .iter()
            .any(|e| matches!(e, ActionEvent::MouseDown(_) | ActionEvent::MouseUp(_)))
    );
}

#[test]
fn test_fist_clutch_exit_while_thumb_still_tucked_does_not_fire_click() {
    let mut fsm = GestureStateMachine::new(AppConfig::default());
    let pos = Vec2::new(0.50, 0.50);
    let open = SyntheticHand {
        anchor_center: pos,
        ..SyntheticHand::default()
    }
    .build();
    fsm.step(Some(&open), pos, DT_60FPS);

    // Enter FistClutch normally from Tracking.
    for _ in 0..4 {
        let fist = SyntheticHand {
            anchor_center: pos,
            extended: [false, false, false, false],
            ..SyntheticHand::default()
        }
        .build();
        fsm.step(Some(&fist), pos, DT_60FPS);
    }
    assert_eq!(fsm.state(), GestureState::FistClutch);

    // Exit FistClutch: Index+Middle uncurl (>1.12 for 2 frames), Ring is at 1.08 (not curled <1.05),
    // and Thumb is still unwinding near Ring (0.20 < 0.26).
    for _ in 0..3 {
        let mut opening = SyntheticHand {
            anchor_center: pos,
            custom_ext_ratios: [Some(1.30), Some(1.30), Some(1.08), Some(0.95)],
            ..SyntheticHand::default()
        }
        .build();
        opening.points[THUMB_TIP] = opening.points[RING_TIP] + Vec3::new(0.0, 0.20 * 0.16, 0.0);
        let batch = fsm.step(Some(&opening), pos, DT_60FPS);
        assert!(
            !batch
                .iter()
                .any(|e| matches!(e, ActionEvent::MouseDown(_) | ActionEvent::MouseUp(_)))
        );
    }
    assert_eq!(fsm.state(), GestureState::Tracking);

    // Finish opening hand completely -> zero spurious Middle Click!
    let batch = fsm.step(Some(&open), pos, DT_60FPS);
    assert!(
        !batch
            .iter()
            .any(|e| matches!(e, ActionEvent::MouseDown(_) | ActionEvent::MouseUp(_))),
        "un-clutching fist must not trigger a spurious click on release: {batch:?}"
    );
}

#[test]
fn test_pinky_swipe_media_tracks_and_window_max_min() {
    let mut cfg = AppConfig::default();
    cfg.gestures.swipe_horizontal_action = SwipeHorizontalAction::MediaTracks;
    cfg.gestures.swipe_vertical_action = SwipeVerticalAction::WindowMaxMin;
    let mut fsm = GestureStateMachine::new(cfg);

    let mut pos = Vec2::new(0.50, 0.50);
    let open = SyntheticHand {
        anchor_center: pos,
        ..SyntheticHand::default()
    }
    .build();
    fsm.step(Some(&open), pos, DT_60FPS);

    let arm = |fsm: &mut GestureStateMachine, anchor: Vec2| {
        for _ in 0..5 {
            let h = SyntheticHand {
                anchor_center: anchor,
                custom_ext_ratios: [Some(0.85), Some(0.85), Some(0.88), Some(1.38)],
                ..SyntheticHand::default()
            }
            .build();
            fsm.step(Some(&h), anchor, DT_60FPS);
        }
        assert_eq!(fsm.state(), GestureState::PinkySwipeArmed);
    };

    let wait_cooldown = |fsm: &mut GestureStateMachine, anchor: Vec2| {
        for _ in 0..36 {
            let calm = SyntheticHand {
                anchor_center: anchor,
                ..SyntheticHand::default()
            }
            .build();
            fsm.step(Some(&calm), anchor, DT_60FPS);
        }
    };

    let sweep =
        |fsm: &mut GestureStateMachine, anchor: &mut Vec2, step: Vec2| -> Vec<ActionEvent> {
            let mut events = Vec::new();
            for _ in 0..8 {
                *anchor += step;
                let h = SyntheticHand {
                    anchor_center: *anchor,
                    custom_ext_ratios: [Some(0.85), Some(0.85), Some(0.88), Some(1.35)],
                    ..SyntheticHand::default()
                }
                .build();
                events.extend(&fsm.step(Some(&h), *anchor, DT_60FPS));
            }
            events
        };

    // Right -> MediaNext
    arm(&mut fsm, pos);
    let right_batch = sweep(&mut fsm, &mut pos, Vec2::new(0.018, 0.0));
    assert!(right_batch.contains(&ActionEvent::Shortcut(SystemShortcut::MediaNext)));
    assert_eq!(fsm.state(), GestureState::Tracking);

    // Left -> MediaPrev
    wait_cooldown(&mut fsm, pos);
    arm(&mut fsm, pos);
    let left_batch = sweep(&mut fsm, &mut pos, Vec2::new(-0.018, 0.0));
    assert!(left_batch.contains(&ActionEvent::Shortcut(SystemShortcut::MediaPrev)));
    assert_eq!(fsm.state(), GestureState::Tracking);

    // Up -> WindowMaximize
    wait_cooldown(&mut fsm, pos);
    arm(&mut fsm, pos);
    let up_batch = sweep(&mut fsm, &mut pos, Vec2::new(0.0, -0.018));
    assert!(up_batch.contains(&ActionEvent::Shortcut(SystemShortcut::WindowMaximize)));
    assert!(
        !up_batch
            .iter()
            .any(|e| matches!(e, ActionEvent::Scroll { .. }))
    );

    // Down -> WindowRestoreMinimize
    wait_cooldown(&mut fsm, pos);
    arm(&mut fsm, pos);
    let down_batch = sweep(&mut fsm, &mut pos, Vec2::new(0.0, 0.018));
    assert!(down_batch.contains(&ActionEvent::Shortcut(
        SystemShortcut::WindowRestoreMinimize
    )));
    assert!(
        !down_batch
            .iter()
            .any(|e| matches!(e, ActionEvent::Scroll { .. }))
    );
}

#[test]
fn test_pinky_volume_latches_axis_emits_continuous_notches_and_blocks_diagonal_horizontal() {
    let mut cfg = AppConfig::default();
    cfg.gestures.swipe_horizontal_action = SwipeHorizontalAction::MediaTracks;
    cfg.gestures.swipe_vertical_action = SwipeVerticalAction::Volume;
    let mut fsm = GestureStateMachine::new(cfg);

    let mut pos = Vec2::new(0.50, 0.55);
    let open = SyntheticHand {
        anchor_center: pos,
        ..SyntheticHand::default()
    }
    .build();
    fsm.step(Some(&open), pos, DT_60FPS);

    for _ in 0..5 {
        let hold = SyntheticHand {
            anchor_center: pos,
            custom_ext_ratios: [Some(0.85), Some(0.85), Some(0.88), Some(1.38)],
            ..SyntheticHand::default()
        }
        .build();
        fsm.step(Some(&hold), pos, DT_60FPS);
    }
    assert_eq!(fsm.state(), GestureState::PinkySwipeArmed);
    assert!(!fsm.is_volume_glide_active());

    // Cross -0.045 vertical engage threshold -> latches volume_glide_active + emits VolumeUp.
    let mut engage_up = 0usize;
    for _ in 0..6 {
        pos.y -= 0.015;
        let engage = SyntheticHand {
            anchor_center: pos,
            custom_ext_ratios: [Some(0.85), Some(0.85), Some(0.88), Some(1.36)],
            ..SyntheticHand::default()
        }
        .build();
        for ev in &fsm.step(Some(&engage), pos, DT_60FPS) {
            if *ev == ActionEvent::Shortcut(SystemShortcut::VolumeUp) {
                engage_up += 1;
            }
        }
        if fsm.is_volume_glide_active() {
            break;
        }
    }
    assert!(fsm.is_volume_glide_active());
    assert_eq!(fsm.state(), GestureState::PinkySwipeArmed);
    assert!(engage_up >= 1);

    // Glide up further, then glide down across origin while drifting x >= +0.14 (> 0.11!).
    let mut up_count = 0usize;
    let mut down_count = 0usize;
    let mut leaked_media_or_move = false;
    for _ in 0..3 {
        pos.y -= 0.018;
        let h = SyntheticHand {
            anchor_center: pos,
            custom_ext_ratios: [Some(0.85), Some(0.85), Some(0.88), Some(1.34)],
            ..SyntheticHand::default()
        }
        .build();
        for ev in &fsm.step(Some(&h), pos, DT_60FPS) {
            match *ev {
                ActionEvent::Shortcut(SystemShortcut::VolumeUp) => up_count += 1,
                ActionEvent::Shortcut(SystemShortcut::MediaNext | SystemShortcut::MediaPrev)
                | ActionEvent::MoveRelative { .. }
                | ActionEvent::Scroll { .. } => leaked_media_or_move = true,
                _ => {}
            }
        }
    }
    for _ in 0..8 {
        pos.y += 0.020;
        pos.x += 0.020; // total +0.16 horizontal drift past +/-0.11 edge!
        let h = SyntheticHand {
            anchor_center: pos,
            custom_ext_ratios: [Some(0.85), Some(0.85), Some(0.88), Some(1.34)],
            ..SyntheticHand::default()
        }
        .build();
        for ev in &fsm.step(Some(&h), pos, DT_60FPS) {
            match *ev {
                ActionEvent::Shortcut(SystemShortcut::VolumeDown) => down_count += 1,
                ActionEvent::Shortcut(SystemShortcut::MediaNext | SystemShortcut::MediaPrev)
                | ActionEvent::MoveRelative { .. }
                | ActionEvent::Scroll { .. } => leaked_media_or_move = true,
                _ => {}
            }
        }
    }
    assert!(up_count >= 3);
    assert!(down_count >= 6);
    assert!(!leaked_media_or_move);
    assert_eq!(fsm.state(), GestureState::PinkySwipeArmed);
    assert!(fsm.is_volume_glide_active());

    // Lower Pinky into neutral (1.04, not all-curled Fist) with wrapped thumb (> 80 ms grace)
    // -> clean Tracking exit, zero clicks, no 550 ms cooldown.
    let mut any_click = false;
    for _ in 0..6 {
        let mut lower = SyntheticHand {
            anchor_center: pos,
            custom_ext_ratios: [Some(0.85), Some(0.85), Some(0.88), Some(1.04)],
            ..SyntheticHand::default()
        }
        .build();
        lower.points[THUMB_TIP] = Vec3::new(
            (lower.points[INDEX_TIP].x + lower.points[MIDDLE_TIP].x) * 0.5,
            (lower.points[INDEX_TIP].y + lower.points[MIDDLE_TIP].y) * 0.5,
            0.0,
        );
        for ev in &fsm.step(Some(&lower), pos, DT_60FPS) {
            if matches!(*ev, ActionEvent::MouseDown(_) | ActionEvent::MouseUp(_)) {
                any_click = true;
            }
        }
    }
    assert!(!any_click);
    assert_eq!(fsm.state(), GestureState::Tracking);
    assert!(!fsm.is_volume_glide_active());

    // Immediately raise Pinky again (75 ms) without waiting 550 ms -> arms cleanly.
    for _ in 0..5 {
        let rearm = SyntheticHand {
            anchor_center: pos,
            custom_ext_ratios: [Some(0.85), Some(0.85), Some(0.88), Some(1.38)],
            ..SyntheticHand::default()
        }
        .build();
        fsm.step(Some(&rearm), pos, DT_60FPS);
    }
    assert_eq!(fsm.state(), GestureState::PinkySwipeArmed);
}

#[test]
fn test_pinky_volume_respects_horizontal_priority_before_latch_and_caps_spike_steps() {
    let mut cfg = AppConfig::default();
    cfg.gestures.swipe_horizontal_action = SwipeHorizontalAction::MediaTracks;
    cfg.gestures.swipe_vertical_action = SwipeVerticalAction::Volume;
    let mut fsm = GestureStateMachine::new(cfg.clone());

    let mut pos = Vec2::new(0.50, 0.55);
    let open = SyntheticHand {
        anchor_center: pos,
        ..SyntheticHand::default()
    }
    .build();
    fsm.step(Some(&open), pos, DT_60FPS);
    for _ in 0..5 {
        let hold = SyntheticHand {
            anchor_center: pos,
            custom_ext_ratios: [Some(0.85), Some(0.85), Some(0.88), Some(1.38)],
            ..SyntheticHand::default()
        }
        .build();
        fsm.step(Some(&hold), pos, DT_60FPS);
    }
    assert_eq!(fsm.state(), GestureState::PinkySwipeArmed);

    // Move cleanly Right (+0.144 over 8 frames) while staying below 0.045 vertical engage -> MediaNext!
    let mut horiz_events = Vec::new();
    for _ in 0..8 {
        pos.x += 0.018;
        pos.y -= 0.002;
        let horiz = SyntheticHand {
            anchor_center: pos,
            custom_ext_ratios: [Some(0.85), Some(0.85), Some(0.88), Some(1.36)],
            ..SyntheticHand::default()
        }
        .build();
        horiz_events.extend(&fsm.step(Some(&horiz), pos, DT_60FPS));
    }
    assert!(horiz_events.contains(&ActionEvent::Shortcut(SystemShortcut::MediaNext)));
    assert!(!fsm.is_volume_glide_active());
    assert_eq!(fsm.state(), GestureState::Tracking);

    // Fresh FSM: sharp vertical jump (-0.20 in 1 frame after latch) caps at 4 steps/frame and drains with 0 late coasting.
    let mut spike_fsm = GestureStateMachine::new(cfg);
    let mut spos = Vec2::new(0.50, 0.70);
    let sopen = SyntheticHand {
        anchor_center: spos,
        ..SyntheticHand::default()
    }
    .build();
    spike_fsm.step(Some(&sopen), spos, DT_60FPS);
    for _ in 0..5 {
        let hold = SyntheticHand {
            anchor_center: spos,
            custom_ext_ratios: [Some(0.85), Some(0.85), Some(0.88), Some(1.38)],
            ..SyntheticHand::default()
        }
        .build();
        spike_fsm.step(Some(&hold), spos, DT_60FPS);
    }
    for _ in 0..6 {
        spos.y -= 0.015;
        let latch_h = SyntheticHand {
            anchor_center: spos,
            custom_ext_ratios: [Some(0.85), Some(0.85), Some(0.88), Some(1.36)],
            ..SyntheticHand::default()
        }
        .build();
        spike_fsm.step(Some(&latch_h), spos, DT_60FPS);
        if spike_fsm.is_volume_glide_active() {
            break;
        }
    }
    assert!(spike_fsm.is_volume_glide_active());

    spos.y -= 0.20;
    let spike_h = SyntheticHand {
        anchor_center: spos,
        custom_ext_ratios: [Some(0.85), Some(0.85), Some(0.88), Some(1.36)],
        ..SyntheticHand::default()
    }
    .build();
    let spike_batch = spike_fsm.step(Some(&spike_h), spos, DT_60FPS);
    let emitted_up = spike_batch
        .iter()
        .filter(|e| **e == ActionEvent::Shortcut(SystemShortcut::VolumeUp))
        .count();
    assert_eq!(emitted_up, 4);

    // Filter settles over static frames (every frame still capped at <= 4) then emits zero delayed steps.
    for _ in 0..10 {
        let settle_h = SyntheticHand {
            anchor_center: spos,
            custom_ext_ratios: [Some(0.85), Some(0.85), Some(0.88), Some(1.36)],
            ..SyntheticHand::default()
        }
        .build();
        assert!(spike_fsm.step(Some(&settle_h), spos, DT_60FPS).len() <= 4);
    }
    for _ in 0..3 {
        let static_h = SyntheticHand {
            anchor_center: spos,
            custom_ext_ratios: [Some(0.85), Some(0.85), Some(0.88), Some(1.36)],
            ..SyntheticHand::default()
        }
        .build();
        assert!(spike_fsm.step(Some(&static_h), spos, DT_60FPS).is_empty());
    }
}

#[test]
fn test_pinky_volume_mid_glide_config_change_and_fist_abort() {
    let mut cfg = AppConfig::default();
    cfg.gestures.swipe_horizontal_action = SwipeHorizontalAction::Disabled;
    cfg.gestures.swipe_vertical_action = SwipeVerticalAction::Volume;
    let mut fsm = GestureStateMachine::new(cfg.clone());

    let mut pos = Vec2::new(0.50, 0.55);
    let open = SyntheticHand {
        anchor_center: pos,
        ..SyntheticHand::default()
    }
    .build();
    fsm.step(Some(&open), pos, DT_60FPS);
    for _ in 0..5 {
        let hold = SyntheticHand {
            anchor_center: pos,
            custom_ext_ratios: [Some(0.85), Some(0.85), Some(0.88), Some(1.38)],
            ..SyntheticHand::default()
        }
        .build();
        fsm.step(Some(&hold), pos, DT_60FPS);
    }
    for _ in 0..6 {
        pos.y -= 0.015;
        let latch = SyntheticHand {
            anchor_center: pos,
            custom_ext_ratios: [Some(0.85), Some(0.85), Some(0.88), Some(1.36)],
            ..SyntheticHand::default()
        }
        .build();
        fsm.step(Some(&latch), pos, DT_60FPS);
        if fsm.is_volume_glide_active() {
            break;
        }
    }
    assert!(fsm.is_volume_glide_active());

    // Switch vertical mode mid-glide to WindowMaxMin -> resets volume_glide_active cleanly.
    let mut switched = cfg.clone();
    switched.gestures.swipe_vertical_action = SwipeVerticalAction::WindowMaxMin;
    fsm.update_config(switched);
    let static_h = SyntheticHand {
        anchor_center: pos,
        custom_ext_ratios: [Some(0.85), Some(0.85), Some(0.88), Some(1.36)],
        ..SyntheticHand::default()
    }
    .build();
    let after_switch = fsm.step(Some(&static_h), pos, DT_60FPS);
    assert!(!fsm.is_volume_glide_active());
    assert!(after_switch.is_empty());
    assert_eq!(fsm.state(), GestureState::PinkySwipeArmed);

    // Re-switch to Volume, re-latch, then close Fist -> exits cleanly and FistClutch stays Option A locked.
    fsm.update_config(cfg);
    for _ in 0..4 {
        pos.y -= 0.015;
        let relatch = SyntheticHand {
            anchor_center: pos,
            custom_ext_ratios: [Some(0.85), Some(0.85), Some(0.88), Some(1.36)],
            ..SyntheticHand::default()
        }
        .build();
        fsm.step(Some(&relatch), pos, DT_60FPS);
        if fsm.is_volume_glide_active() {
            break;
        }
    }
    assert!(fsm.is_volume_glide_active());

    let fist = SyntheticHand {
        anchor_center: pos,
        extended: [false, false, false, false],
        ..SyntheticHand::default()
    }
    .build();
    fsm.step(Some(&fist), pos, DT_60FPS);
    assert!(!fsm.is_volume_glide_active());
    assert_eq!(fsm.state(), GestureState::Tracking);

    for _ in 0..4 {
        fsm.step(Some(&fist), pos, DT_60FPS);
    }
    assert_eq!(fsm.state(), GestureState::FistClutch);
    let loose_pinky = SyntheticHand {
        anchor_center: pos,
        custom_ext_ratios: [Some(0.85), Some(0.85), Some(0.85), Some(1.40)],
        ..SyntheticHand::default()
    }
    .build();
    fsm.step(Some(&loose_pinky), pos, DT_60FPS);
    assert_eq!(fsm.state(), GestureState::FistClutch);
}

#[test]
fn test_pinky_volume_downward_engage_and_open_palm_abort() {
    let mut cfg = AppConfig::default();
    cfg.gestures.swipe_horizontal_action = SwipeHorizontalAction::MediaTracks;
    cfg.gestures.swipe_vertical_action = SwipeVerticalAction::Volume;
    let mut fsm = GestureStateMachine::new(cfg);

    let mut pos = Vec2::new(0.50, 0.45);
    let open = SyntheticHand {
        anchor_center: pos,
        ..SyntheticHand::default()
    }
    .build();
    fsm.step(Some(&open), pos, DT_60FPS);

    // Arm Pinky-Up virtual box.
    for _ in 0..5 {
        let hold = SyntheticHand {
            anchor_center: pos,
            custom_ext_ratios: [Some(0.85), Some(0.85), Some(0.88), Some(1.38)],
            ..SyntheticHand::default()
        }
        .build();
        fsm.step(Some(&hold), pos, DT_60FPS);
    }
    assert_eq!(fsm.state(), GestureState::PinkySwipeArmed);
    assert!(!fsm.is_volume_glide_active());

    // Downward-first engage (+0.045+) latches Volume and emits VolumeDown (zero VolumeUp).
    let mut saw_down = false;
    let mut saw_up = false;
    for _ in 0..6 {
        pos.y += 0.015;
        let down_engage = SyntheticHand {
            anchor_center: pos,
            custom_ext_ratios: [Some(0.85), Some(0.85), Some(0.88), Some(1.36)],
            ..SyntheticHand::default()
        }
        .build();
        for ev in &fsm.step(Some(&down_engage), pos, DT_60FPS) {
            if *ev == ActionEvent::Shortcut(SystemShortcut::VolumeDown) {
                saw_down = true;
            }
            if *ev == ActionEvent::Shortcut(SystemShortcut::VolumeUp) {
                saw_up = true;
            }
        }
        if fsm.is_volume_glide_active() {
            break;
        }
    }
    assert!(fsm.is_volume_glide_active());
    assert!(saw_down);
    assert!(!saw_up);

    // Open-Palm abort during active Volume glide exits on the exact frame to Tracking with zero clicks.
    let open_abort = SyntheticHand {
        anchor_center: pos,
        extended: [true, true, true, true],
        ..SyntheticHand::default()
    }
    .build();
    let abort_batch = fsm.step(Some(&open_abort), pos, DT_60FPS);
    assert_eq!(fsm.state(), GestureState::Tracking);
    assert!(!fsm.is_volume_glide_active());
    assert!(
        !abort_batch
            .iter()
            .any(|e| matches!(e, ActionEvent::MouseDown(_) | ActionEvent::MouseUp(_)))
    );

    // Re-arm immediately (75 ms) without waiting 550 ms cooldown.
    for _ in 0..5 {
        let rearm = SyntheticHand {
            anchor_center: pos,
            custom_ext_ratios: [Some(0.85), Some(0.85), Some(0.88), Some(1.38)],
            ..SyntheticHand::default()
        }
        .build();
        fsm.step(Some(&rearm), pos, DT_60FPS);
    }
    assert_eq!(fsm.state(), GestureState::PinkySwipeArmed);
}

#[test]
fn test_single_index_finger_up_freezes_cursor_and_requires_two_open_fingers_to_move() {
    let mut cfg = AppConfig::default();
    cfg.gestures.enable_four_finger_swipe = false;
    let mut fsm = GestureStateMachine::new(cfg);
    let mut pos = Vec2::new(0.50, 0.50);
    let open = SyntheticHand {
        anchor_center: pos,
        ..SyntheticHand::default()
    }
    .build();
    fsm.step(Some(&open), pos, DT_60FPS);

    // Lower Middle+Ring+Pinky keeping ONLY Index extended (1.38) and move palm -> zero cursor move
    // (stays Tracking when 4-finger Index swipe is disabled).
    let mut moved_with_index_only = false;
    for _ in 0..8 {
        pos.x += 0.015;
        let index_only = SyntheticHand {
            anchor_center: pos,
            custom_ext_ratios: [Some(1.38), Some(0.85), Some(0.85), Some(0.85)],
            ..SyntheticHand::default()
        }
        .build();
        let batch = fsm.step(Some(&index_only), pos, DT_60FPS);
        if batch.iter().any(|e| {
            matches!(
                e,
                ActionEvent::MoveRelative { .. } | ActionEvent::MoveAbsolute { .. }
            )
        }) {
            moved_with_index_only = true;
        }
        assert_eq!(fsm.state(), GestureState::Tracking);
    }
    assert!(
        !moved_with_index_only,
        "cursor must stay frozen when only Index finger is raised"
    );

    // Uncurl a second finger past FIST_UNCURL_RATIO (relaxed 1.18, below Scroll's 1.22 Extended pose):
    // first open frame re-primes ballistics without jump, and subsequent move emits relative movement cleanly.
    pos.x += 0.015;
    let two_open_1 = SyntheticHand {
        anchor_center: pos,
        custom_ext_ratios: [Some(1.18), Some(1.18), Some(1.00), Some(0.85)],
        ..SyntheticHand::default()
    }
    .build();
    fsm.step(Some(&two_open_1), pos, DT_60FPS);
    pos.x += 0.015;
    let two_open_2 = SyntheticHand {
        anchor_center: pos,
        custom_ext_ratios: [Some(1.18), Some(1.18), Some(1.00), Some(0.85)],
        ..SyntheticHand::default()
    }
    .build();
    let move_batch = fsm.step(Some(&two_open_2), pos, DT_60FPS);
    assert!(
        move_batch
            .iter()
            .any(|e| matches!(e, ActionEvent::MoveRelative { dx, .. } if *dx > 0)),
        "cursor must resume moving once >= 2 fingers uncurl"
    );

    // Absolute mode NoHand -> Tracking with only Index up must not emit MoveAbsolute either.
    let mut abs_cfg = AppConfig::default();
    abs_cfg.pointer.mode = PointerMode::Absolute;
    let mut abs_fsm = GestureStateMachine::new(abs_cfg);
    let abs_index_only = SyntheticHand {
        anchor_center: Vec2::new(0.45, 0.45),
        custom_ext_ratios: [Some(1.38), Some(0.85), Some(0.85), Some(0.85)],
        ..SyntheticHand::default()
    }
    .build();
    let entry_batch = abs_fsm.step(Some(&abs_index_only), Vec2::new(0.45, 0.45), DT_60FPS);
    assert!(
        !entry_batch
            .iter()
            .any(|e| matches!(e, ActionEvent::MoveAbsolute { .. }))
    );
}

#[test]
fn test_pinky_swipe_origin_and_displacement_center_on_pinky_tip() {
    let mut fsm = GestureStateMachine::new(AppConfig::default());
    let palm_pos = Vec2::new(0.50, 0.60);
    let open = SyntheticHand {
        anchor_center: palm_pos,
        ..SyntheticHand::default()
    }
    .build();
    fsm.step(Some(&open), palm_pos, DT_60FPS);

    let mut expected_pinky_tip = Vec2::ZERO;
    for _ in 0..5 {
        let h = SyntheticHand {
            anchor_center: palm_pos,
            custom_ext_ratios: [Some(0.85), Some(0.85), Some(0.88), Some(1.38)],
            ..SyntheticHand::default()
        }
        .build();
        expected_pinky_tip = h.points[PINKY_TIP].xy();
        fsm.step(Some(&h), palm_pos, DT_60FPS);
    }
    assert_eq!(fsm.state(), GestureState::PinkySwipeArmed);
    let origin = fsm.swipe_origin().expect("armed swipe_origin");
    assert!(
        (origin - expected_pinky_tip).length() < 1e-3,
        "swipe_origin ({origin:?}) must center on PINKY_TIP ({expected_pinky_tip:?}), not palm_anchor ({palm_pos:?})"
    );
    assert!((origin - palm_pos).length() > 0.05);

    // Move ONLY PINKY_TIP smoothly left by -0.14 while keeping palm_anchor completely still!
    let mut fired = None;
    for step in 1..=12 {
        let mut h = SyntheticHand {
            anchor_center: palm_pos,
            custom_ext_ratios: [Some(0.85), Some(0.85), Some(0.88), Some(1.38)],
            ..SyntheticHand::default()
        }
        .build();
        h.points[PINKY_TIP].x -= 0.012 * step as f32;
        for ev in &fsm.step(Some(&h), palm_pos, DT_60FPS) {
            if let ActionEvent::Shortcut(s) = *ev {
                fired = Some(s);
            }
        }
    }
    assert_eq!(fired, Some(SystemShortcut::AltTabNext));
}

#[test]
fn test_index_swipe_locks_virtual_box_on_index_tip_and_fires_four_finger_actions() {
    let mut fsm = GestureStateMachine::new(AppConfig::default());
    let mut pos = Vec2::new(0.50, 0.55);
    let open = SyntheticHand {
        anchor_center: pos,
        ..SyntheticHand::default()
    }
    .build();
    fsm.step(Some(&open), pos, DT_60FPS);

    // 4 frames Index-Up (< 75 ms) -> Tracking, cursor frozen, swipe_origin None.
    for _ in 0..4 {
        let hold = SyntheticHand {
            anchor_center: pos,
            custom_ext_ratios: [Some(1.38), Some(0.85), Some(0.85), Some(0.88)],
            ..SyntheticHand::default()
        }
        .build();
        let b = fsm.step(Some(&hold), pos, DT_60FPS);
        assert!(b.is_empty());
        assert_eq!(fsm.state(), GestureState::Tracking);
        assert_eq!(fsm.swipe_origin(), None);
    }

    // 5th frame (80 ms >= 75 ms) locks swipe_origin centered on INDEX_TIP, not palm_anchor.
    let arm_frame = SyntheticHand {
        anchor_center: pos,
        custom_ext_ratios: [Some(1.38), Some(0.85), Some(0.85), Some(0.88)],
        ..SyntheticHand::default()
    }
    .build();
    let expected_index_tip = arm_frame.points[INDEX_TIP].xy();
    let arm_batch = fsm.step(Some(&arm_frame), pos, DT_60FPS);
    assert!(arm_batch.is_empty());
    assert_eq!(fsm.state(), GestureState::IndexSwipeArmed);
    let origin = fsm.swipe_origin().expect("armed index swipe_origin");
    assert!(
        (origin - expected_index_tip).length() < 1e-3,
        "origin ({origin:?}) must center on INDEX_TIP ({expected_index_tip:?}), not palm ({pos:?})"
    );
    assert!((origin - pos).length() > 0.05);

    // Move ONLY INDEX_TIP left smoothly while palm_anchor stays still -> DesktopNext (4F default).
    let mut left_shortcut = None;
    let mut leaked = false;
    for step in 1..=12 {
        let mut h = SyntheticHand {
            anchor_center: pos,
            custom_ext_ratios: [Some(1.38), Some(0.85), Some(0.85), Some(0.88)],
            ..SyntheticHand::default()
        }
        .build();
        h.points[INDEX_TIP].x -= 0.012 * step as f32;
        for ev in &fsm.step(Some(&h), pos, DT_60FPS) {
            match *ev {
                ActionEvent::Shortcut(s) => left_shortcut = Some(s),
                ActionEvent::MoveRelative { .. }
                | ActionEvent::MouseDown(_)
                | ActionEvent::Scroll { .. } => leaked = true,
                _ => {}
            }
        }
    }
    assert_eq!(left_shortcut, Some(SystemShortcut::DesktopNext));
    assert!(!leaked);
    assert_eq!(fsm.state(), GestureState::Tracking);
    assert_eq!(fsm.swipe_origin(), None);

    let wait_cooldown = |fsm: &mut GestureStateMachine, anchor: Vec2| {
        for _ in 0..36 {
            let calm = SyntheticHand {
                anchor_center: anchor,
                ..SyntheticHand::default()
            }
            .build();
            fsm.step(Some(&calm), anchor, DT_60FPS);
        }
    };
    let arm_index = |fsm: &mut GestureStateMachine, anchor: Vec2| {
        for _ in 0..5 {
            let hold = SyntheticHand {
                anchor_center: anchor,
                custom_ext_ratios: [Some(1.38), Some(0.85), Some(0.85), Some(0.88)],
                ..SyntheticHand::default()
            }
            .build();
            fsm.step(Some(&hold), anchor, DT_60FPS);
        }
        assert_eq!(fsm.state(), GestureState::IndexSwipeArmed);
    };
    let sweep_index =
        |fsm: &mut GestureStateMachine, anchor: &mut Vec2, step: Vec2| -> Vec<ActionEvent> {
            let mut events = Vec::new();
            for _ in 0..8 {
                *anchor += step;
                let h = SyntheticHand {
                    anchor_center: *anchor,
                    custom_ext_ratios: [Some(1.35), Some(0.85), Some(0.85), Some(0.88)],
                    ..SyntheticHand::default()
                }
                .build();
                events.extend(&fsm.step(Some(&h), *anchor, DT_60FPS));
            }
            events
        };

    // Default 4F Right -> DesktopPrev, Up -> TaskOverview, Down -> ShowDesktop.
    wait_cooldown(&mut fsm, pos);
    arm_index(&mut fsm, pos);
    let r = sweep_index(&mut fsm, &mut pos, Vec2::new(0.018, 0.0));
    assert!(r.contains(&ActionEvent::Shortcut(SystemShortcut::DesktopPrev)));

    wait_cooldown(&mut fsm, pos);
    arm_index(&mut fsm, pos);
    let u = sweep_index(&mut fsm, &mut pos, Vec2::new(0.0, -0.018));
    assert!(u.contains(&ActionEvent::Shortcut(SystemShortcut::TaskOverview)));
    assert!(!u.iter().any(|e| matches!(e, ActionEvent::Scroll { .. })));

    wait_cooldown(&mut fsm, pos);
    arm_index(&mut fsm, pos);
    let d = sweep_index(&mut fsm, &mut pos, Vec2::new(0.0, 0.018));
    assert!(d.contains(&ActionEvent::Shortcut(SystemShortcut::ShowDesktop)));
    assert!(!d.iter().any(|e| matches!(e, ActionEvent::Scroll { .. })));

    // Configure 4F MediaTracks + Volume -> continuous glide on INDEX_TIP, then switch mid-glide to WindowMaxMin.
    let mut cfg = fsm.config().clone();
    cfg.gestures.four_finger_swipe_horizontal_action = SwipeHorizontalAction::MediaTracks;
    cfg.gestures.four_finger_swipe_vertical_action = SwipeVerticalAction::Volume;
    fsm.update_config(cfg.clone());

    wait_cooldown(&mut fsm, pos);
    arm_index(&mut fsm, pos);
    let mut up_vol = 0usize;
    for _ in 0..6 {
        pos.y -= 0.015;
        let h = SyntheticHand {
            anchor_center: pos,
            custom_ext_ratios: [Some(1.36), Some(0.85), Some(0.85), Some(0.88)],
            ..SyntheticHand::default()
        }
        .build();
        for ev in &fsm.step(Some(&h), pos, DT_60FPS) {
            if *ev == ActionEvent::Shortcut(SystemShortcut::VolumeUp) {
                up_vol += 1;
            }
        }
        if fsm.is_volume_glide_active() {
            break;
        }
    }
    assert!(fsm.is_volume_glide_active());
    assert!(up_vol >= 1);

    // Sideways drift during latched Volume glide never emits MediaNext/Prev.
    let mut leaked_media = false;
    let mut down_vol = 0usize;
    for _ in 0..8 {
        pos.y += 0.020;
        pos.x += 0.020;
        let h = SyntheticHand {
            anchor_center: pos,
            custom_ext_ratios: [Some(1.34), Some(0.85), Some(0.85), Some(0.88)],
            ..SyntheticHand::default()
        }
        .build();
        for ev in &fsm.step(Some(&h), pos, DT_60FPS) {
            match *ev {
                ActionEvent::Shortcut(SystemShortcut::VolumeDown) => down_vol += 1,
                ActionEvent::Shortcut(SystemShortcut::MediaNext | SystemShortcut::MediaPrev) => {
                    leaked_media = true
                }
                _ => {}
            }
        }
    }
    assert!(down_vol >= 6);
    assert!(!leaked_media);

    // Exit Volume glide by opening palm briefly -> reset config to MediaTracks + WindowMaxMin and re-arm cleanly.
    fsm.step(
        Some(
            &SyntheticHand {
                anchor_center: pos,
                ..SyntheticHand::default()
            }
            .build(),
        ),
        pos,
        DT_60FPS,
    );
    assert_eq!(fsm.state(), GestureState::Tracking);
    assert!(!fsm.is_volume_glide_active());

    cfg.gestures.four_finger_swipe_vertical_action = SwipeVerticalAction::WindowMaxMin;
    fsm.update_config(cfg);
    arm_index(&mut fsm, pos);
    let max_events = sweep_index(&mut fsm, &mut pos, Vec2::new(0.0, -0.020));
    assert!(max_events.contains(&ActionEvent::Shortcut(SystemShortcut::WindowMaximize)));
    wait_cooldown(&mut fsm, pos);
    arm_index(&mut fsm, pos);
    let min_events = sweep_index(&mut fsm, &mut pos, Vec2::new(0.0, 0.020));
    assert!(min_events.contains(&ActionEvent::Shortcut(
        SystemShortcut::WindowRestoreMinimize
    )));
    wait_cooldown(&mut fsm, pos);
    arm_index(&mut fsm, pos);
    let next_events = sweep_index(&mut fsm, &mut pos, Vec2::new(0.020, 0.0));
    assert!(next_events.contains(&ActionEvent::Shortcut(SystemShortcut::MediaNext)));
    wait_cooldown(&mut fsm, pos);
    arm_index(&mut fsm, pos);
    let prev_events = sweep_index(&mut fsm, &mut pos, Vec2::new(-0.020, 0.0));
    assert!(prev_events.contains(&ActionEvent::Shortcut(SystemShortcut::MediaPrev)));
}

#[test]
fn test_index_swipe_protects_thumb_wrap_clicks_fist_option_a_and_pinky_bank_switch() {
    let mut cfg = AppConfig::default();
    // 1) Disabling 3-finger Pinky still allows 4-finger Index (plus disabled horizontal gating).
    cfg.gestures.enable_three_finger_swipe = false;
    cfg.gestures.enable_four_finger_swipe = true;
    cfg.gestures.four_finger_swipe_horizontal_action = SwipeHorizontalAction::Disabled;
    cfg.gestures.four_finger_swipe_vertical_action = SwipeVerticalAction::Overview;
    let mut fsm = GestureStateMachine::new(cfg);

    let mut pos = Vec2::new(0.52, 0.52);
    let open = SyntheticHand {
        anchor_center: pos,
        ..SyntheticHand::default()
    }
    .build();
    fsm.step(Some(&open), pos, DT_60FPS);

    // Pinky-Up for 8 frames -> stays Tracking (disabled) & cursor frozen.
    for _ in 0..8 {
        let pinky_only = SyntheticHand {
            anchor_center: pos,
            custom_ext_ratios: [Some(0.85), Some(0.85), Some(0.88), Some(1.38)],
            ..SyntheticHand::default()
        }
        .build();
        fsm.step(Some(&pinky_only), pos, DT_60FPS);
        assert_eq!(fsm.state(), GestureState::Tracking);
    }

    // Wrapped thumb over curled Middle/Ring with mild Middle coupling (1.08).
    let make_index_wrapped = |anchor: Vec2, index_ext: f32, middle_ext: f32| {
        let mut lm = SyntheticHand {
            anchor_center: anchor,
            custom_ext_ratios: [Some(index_ext), Some(middle_ext), Some(0.85), Some(0.88)],
            ..SyntheticHand::default()
        }
        .build();
        lm.points[THUMB_TIP] = Vec3::new(
            (lm.points[MIDDLE_TIP].x + lm.points[RING_TIP].x) * 0.5,
            (lm.points[MIDDLE_TIP].y + lm.points[RING_TIP].y) * 0.5,
            0.0,
        );
        lm
    };

    let sample = make_index_wrapped(pos, 1.38, 1.08);
    assert!(sample.pinch_ratios().middle < 0.25);

    let mut any_click_or_move = false;
    for _ in 0..5 {
        let lm = make_index_wrapped(pos, 1.38, 1.08);
        for ev in &fsm.step(Some(&lm), pos, DT_60FPS) {
            if matches!(
                *ev,
                ActionEvent::MouseDown(_)
                    | ActionEvent::MouseUp(_)
                    | ActionEvent::MoveRelative { .. }
            ) {
                any_click_or_move = true;
            }
        }
    }
    assert_eq!(fsm.state(), GestureState::IndexSwipeArmed);
    assert!(!any_click_or_move);

    // Diagonal disabled horizontal edge stays IndexSwipeArmed, then Up fires TaskOverview cleanly.
    for _ in 0..8 {
        pos.x -= 0.018;
        pos.y -= 0.004;
        let lm = make_index_wrapped(pos, 1.36, 1.08);
        let b = fsm.step(Some(&lm), pos, DT_60FPS);
        assert_eq!(fsm.state(), GestureState::IndexSwipeArmed);
        assert!(!b.iter().any(|e| matches!(e, ActionEvent::MouseDown(_))));
    }
    let mut fired_overview = false;
    for _ in 0..8 {
        pos.y -= 0.018;
        let lm = make_index_wrapped(pos, 1.36, 1.08);
        for ev in &fsm.step(Some(&lm), pos, DT_60FPS) {
            if *ev == ActionEvent::Shortcut(SystemShortcut::TaskOverview) {
                fired_overview = true;
            }
            if matches!(*ev, ActionEvent::MouseDown(_) | ActionEvent::MouseUp(_)) {
                any_click_or_move = true;
            }
        }
    }
    assert!(fired_overview);
    assert!(!any_click_or_move);

    // Lower Index right away while thumb stays tucked -> must NOT fire phantom Right/Middle click!
    let dropped_tucked = make_index_wrapped(pos, 0.90, 0.88);
    for ev in &fsm.step(Some(&dropped_tucked), pos, DT_60FPS) {
        assert!(!matches!(
            *ev,
            ActionEvent::MouseDown(_) | ActionEvent::MouseUp(_)
        ));
    }

    // 2) Direct Pinky (48 ms) -> Index (64 ms) transition mid-debounce resets timer & origin!
    let mut both_fsm = GestureStateMachine::new(AppConfig::default());
    let bpos = Vec2::new(0.50, 0.50);
    let bopen = SyntheticHand {
        anchor_center: bpos,
        ..SyntheticHand::default()
    }
    .build();
    both_fsm.step(Some(&bopen), bpos, DT_60FPS);
    for _ in 0..3 {
        let p = SyntheticHand {
            anchor_center: bpos,
            custom_ext_ratios: [Some(0.85), Some(0.85), Some(0.88), Some(1.38)],
            ..SyntheticHand::default()
        }
        .build();
        both_fsm.step(Some(&p), bpos, DT_60FPS);
        assert_eq!(both_fsm.state(), GestureState::Tracking);
    }
    let mut last_idx_tip = Vec2::ZERO;
    for _ in 0..4 {
        let idx = SyntheticHand {
            anchor_center: bpos,
            custom_ext_ratios: [Some(1.38), Some(0.85), Some(0.85), Some(0.88)],
            ..SyntheticHand::default()
        }
        .build();
        last_idx_tip = idx.points[INDEX_TIP].xy();
        both_fsm.step(Some(&idx), bpos, DT_60FPS);
        assert_eq!(
            both_fsm.state(),
            GestureState::Tracking,
            "Index-Up must serve its own full 75 ms hold after Pinky-Up"
        );
    }
    let arm_idx = SyntheticHand {
        anchor_center: bpos,
        custom_ext_ratios: [Some(1.38), Some(0.85), Some(0.85), Some(0.88)],
        ..SyntheticHand::default()
    }
    .build();
    both_fsm.step(Some(&arm_idx), bpos, DT_60FPS);
    assert_eq!(both_fsm.state(), GestureState::IndexSwipeArmed);
    assert!(
        (both_fsm.swipe_origin().expect("index origin") - last_idx_tip).length() < 1e-3,
        "origin after bank switch must center on INDEX_TIP, not stale PINKY_TIP"
    );

    // 3) Option A FistClutch lock: lifting ONLY Index inside FistClutch keeps FistClutch locked.
    let fist = SyntheticHand {
        anchor_center: bpos,
        extended: [false, false, false, false],
        ..SyntheticHand::default()
    }
    .build();
    // Open palm drops out of IndexSwipeArmed, then 3 Fist frames lock FistClutch.
    both_fsm.step(
        Some(
            &SyntheticHand {
                anchor_center: bpos,
                ..SyntheticHand::default()
            }
            .build(),
        ),
        bpos,
        DT_60FPS,
    );
    for _ in 0..3 {
        both_fsm.step(Some(&fist), bpos, DT_60FPS);
    }
    assert_eq!(both_fsm.state(), GestureState::FistClutch);
    for _ in 0..8 {
        let idx_only = SyntheticHand {
            anchor_center: bpos,
            custom_ext_ratios: [Some(1.38), Some(0.85), Some(0.85), Some(0.85)],
            ..SyntheticHand::default()
        }
        .build();
        both_fsm.step(Some(&idx_only), bpos, DT_60FPS);
        assert_eq!(both_fsm.state(), GestureState::FistClutch);
    }

    // 4) Unclutch Fist via Open Palm, enter Scroll, then drop Middle briefly (< 75 ms) before Index -> never misfires IndexSwipe.
    for _ in 0..3 {
        let open_palm = SyntheticHand {
            anchor_center: bpos,
            ..SyntheticHand::default()
        }
        .build();
        both_fsm.step(Some(&open_palm), bpos, DT_60FPS);
    }
    assert_eq!(both_fsm.state(), GestureState::Tracking);
    for _ in 0..7 {
        let scroll_pose = SyntheticHand {
            anchor_center: bpos,
            extended: [true, true, false, false],
            index_middle_spread_ratio: Some(0.22),
            ..SyntheticHand::default()
        }
        .build();
        both_fsm.step(Some(&scroll_pose), bpos, DT_60FPS);
    }
    assert_eq!(both_fsm.state(), GestureState::ScrollActive);

    // 2 frames (< 75 ms) with Middle dropped first while Index remains up, then settle to neutral -> zero swipes.
    for _ in 0..2 {
        let mid_dropped = SyntheticHand {
            anchor_center: bpos,
            custom_ext_ratios: [Some(1.36), Some(0.95), Some(0.85), Some(0.85)],
            ..SyntheticHand::default()
        }
        .build();
        let evs = both_fsm.step(Some(&mid_dropped), bpos, DT_60FPS);
        assert!(!evs.iter().any(|e| matches!(e, ActionEvent::Shortcut(_))));
        assert_ne!(both_fsm.state(), GestureState::IndexSwipeArmed);
    }
    let calm_after_scroll = SyntheticHand {
        anchor_center: bpos,
        custom_ext_ratios: [Some(1.04); 4],
        ..SyntheticHand::default()
    }
    .build();
    both_fsm.step(Some(&calm_after_scroll), bpos, DT_60FPS);
    assert_eq!(both_fsm.state(), GestureState::Tracking);
}

#[test]
fn test_swap_swipe_fingers_exchanges_three_and_four_finger_controls_and_mid_glide_volume() {
    let mut cfg = AppConfig::default();
    cfg.gestures.swap_swipe_fingers = true;
    // 3F = AltTab + Volume (now driven by Index-Up!), 4F = MediaTracks + WindowMaxMin (now driven by Pinky-Up!).
    cfg.gestures.swipe_horizontal_action = SwipeHorizontalAction::AltTab;
    cfg.gestures.swipe_vertical_action = SwipeVerticalAction::Volume;
    cfg.gestures.four_finger_swipe_horizontal_action = SwipeHorizontalAction::MediaTracks;
    cfg.gestures.four_finger_swipe_vertical_action = SwipeVerticalAction::WindowMaxMin;
    let mut fsm = GestureStateMachine::new(cfg.clone());

    let mut pos = Vec2::new(0.50, 0.55);
    let open = SyntheticHand {
        anchor_center: pos,
        ..SyntheticHand::default()
    }
    .build();
    fsm.step(Some(&open), pos, DT_60FPS);

    // 1) Pinky-Up arms PinkySwipeArmed and triggers 4F bank (MediaNext / WindowMaximize), centered on PINKY_TIP.
    let mut expected_pinky = Vec2::ZERO;
    for _ in 0..5 {
        let h = SyntheticHand {
            anchor_center: pos,
            custom_ext_ratios: [Some(0.85), Some(0.85), Some(0.88), Some(1.38)],
            ..SyntheticHand::default()
        }
        .build();
        expected_pinky = h.points[PINKY_TIP].xy();
        fsm.step(Some(&h), pos, DT_60FPS);
    }
    assert_eq!(fsm.state(), GestureState::PinkySwipeArmed);
    assert!((fsm.swipe_origin().expect("pinky origin") - expected_pinky).length() < 1e-3);

    let mut media_fired = None;
    for _ in 0..8 {
        pos.x += 0.018;
        let h = SyntheticHand {
            anchor_center: pos,
            custom_ext_ratios: [Some(0.85), Some(0.85), Some(0.88), Some(1.36)],
            ..SyntheticHand::default()
        }
        .build();
        for ev in &fsm.step(Some(&h), pos, DT_60FPS) {
            if let ActionEvent::Shortcut(s) = *ev {
                media_fired = Some(s);
            }
        }
    }
    assert_eq!(media_fired, Some(SystemShortcut::MediaNext));

    // Wait cooldown, then raise Index-Up -> IndexSwipeArmed triggers 3F bank (Volume & AltTabNext), centered on INDEX_TIP.
    for _ in 0..36 {
        let calm = SyntheticHand {
            anchor_center: pos,
            ..SyntheticHand::default()
        }
        .build();
        fsm.step(Some(&calm), pos, DT_60FPS);
    }
    let mut expected_idx = Vec2::ZERO;
    for _ in 0..5 {
        let h = SyntheticHand {
            anchor_center: pos,
            custom_ext_ratios: [Some(1.38), Some(0.85), Some(0.85), Some(0.88)],
            ..SyntheticHand::default()
        }
        .build();
        expected_idx = h.points[INDEX_TIP].xy();
        fsm.step(Some(&h), pos, DT_60FPS);
    }
    assert_eq!(fsm.state(), GestureState::IndexSwipeArmed);
    assert!((fsm.swipe_origin().expect("index origin") - expected_idx).length() < 1e-3);

    // Engage 3F Volume glide while Index-Up is held.
    for _ in 0..6 {
        pos.y -= 0.015;
        let h = SyntheticHand {
            anchor_center: pos,
            custom_ext_ratios: [Some(1.36), Some(0.85), Some(0.85), Some(0.88)],
            ..SyntheticHand::default()
        }
        .build();
        fsm.step(Some(&h), pos, DT_60FPS);
        if fsm.is_volume_glide_active() {
            break;
        }
    }
    assert!(fsm.is_volume_glide_active());

    // Toggling swap_swipe_fingers back to false mid-glide cleanly clears Volume glide (since 4F is WindowMaxMin).
    cfg.gestures.swap_swipe_fingers = false;
    fsm.update_config(cfg.clone());
    assert!(!fsm.is_volume_glide_active());

    // Re-settle, then disable ONLY 4-finger bank while swapped (Pinky = 4F Disabled, Index = 3F Enabled).
    fsm.step(
        Some(
            &SyntheticHand {
                anchor_center: pos,
                ..SyntheticHand::default()
            }
            .build(),
        ),
        pos,
        DT_60FPS,
    );
    cfg.gestures.swap_swipe_fingers = true;
    cfg.gestures.enable_four_finger_swipe = false;
    cfg.gestures.enable_three_finger_swipe = true;
    fsm.update_config(cfg);

    for _ in 0..6 {
        let pinky_disabled = SyntheticHand {
            anchor_center: pos,
            custom_ext_ratios: [Some(0.85), Some(0.85), Some(0.88), Some(1.38)],
            ..SyntheticHand::default()
        }
        .build();
        fsm.step(Some(&pinky_disabled), pos, DT_60FPS);
        assert_eq!(fsm.state(), GestureState::Tracking);
    }
    for _ in 0..5 {
        let index_enabled = SyntheticHand {
            anchor_center: pos,
            custom_ext_ratios: [Some(1.38), Some(0.85), Some(0.85), Some(0.88)],
            ..SyntheticHand::default()
        }
        .build();
        fsm.step(Some(&index_enabled), pos, DT_60FPS);
    }
    assert_eq!(fsm.state(), GestureState::IndexSwipeArmed);
}

#[test]
fn test_tilted_lateral_dip_pinch_and_3d_world_pinch_fire_left_click_safely() {
    let pos = Vec2::new(0.50, 0.50);

    // Part A: 3D world landmark assist catches foreshortened forward index curl.
    let mut cfg = AppConfig::default();
    cfg.gestures.tilt_pinch_assist = true;
    let mut fsm = GestureStateMachine::new(cfg.clone());
    let open = SyntheticHand {
        anchor_center: pos,
        ..SyntheticHand::default()
    }
    .build();
    fsm.step(Some(&open), pos, DT_60FPS);

    let mut tilted_3d = SyntheticHand {
        anchor_center: pos,
        thumb_index_ratio: Some(0.33), // > 0.28 in 2D XY due to foreshortening
        ..SyntheticHand::default()
    }
    .build();
    let mut wp = [Vec3::ZERO; 21];
    wp[WRIST] = Vec3::new(0.0, 0.05, 0.0);
    wp[MIDDLE_MCP] = Vec3::new(0.0, -0.05, 0.0);
    wp[THUMB_TIP] = Vec3::new(-0.02, -0.03, -0.02);
    wp[INDEX_TIP] = Vec3::new(-0.002, -0.03, -0.032); // 0.216 < 0.28 in 3D world space
    wp[MIDDLE_TIP] = Vec3::new(0.01, -0.11, 0.0);
    wp[RING_TIP] = Vec3::new(0.03, -0.10, 0.0);
    tilted_3d.world_points = Some(wp);

    fsm.step(Some(&tilted_3d), pos, DT_60FPS);
    assert_eq!(fsm.state(), GestureState::LeftPinchPending);
    let batch = fsm.step(Some(&open), pos, DT_60FPS);
    assert!(batch.contains(&ActionEvent::MouseDown(MouseButton::Left)));
    assert!(batch.contains(&ActionEvent::MouseUp(MouseButton::Left)));

    // Part B: With tilt_pinch_assist disabled, 0.33 2D XY does NOT enter pinch.
    cfg.gestures.tilt_pinch_assist = false;
    fsm.update_config(cfg.clone());
    fsm.step(Some(&tilted_3d), pos, DT_60FPS);
    assert_eq!(fsm.state(), GestureState::Tracking);

    // Part C: Lateral DIP pinch (Middle/Ring/Pinky extended, Index slightly curled, thumb on INDEX_DIP).
    cfg.gestures.tilt_pinch_assist = true;
    fsm.update_config(cfg);
    let mut lateral = SyntheticHand {
        anchor_center: pos,
        extended: [false, true, true, true],
        custom_ext_ratios: [Some(1.08), None, None, None],
        thumb_index_ratio: Some(0.34),
        ..SyntheticHand::default()
    }
    .build();
    let s = lateral.palm_scale();
    let dip = lateral.points[INDEX_DIP].xy();
    lateral.points[THUMB_TIP] = Vec3::new(dip.x - 0.19 * s, dip.y, 0.0);
    // Keep INDEX_TIP at 0.34 * s away from THUMB_TIP so pure tip distance wouldn't fire alone.
    let thumb = lateral.points[THUMB_TIP].xy();
    lateral.points[INDEX_TIP] = Vec3::new(thumb.x + 0.34 * s, thumb.y, 0.0);

    fsm.step(Some(&lateral), pos, DT_60FPS);
    assert_eq!(fsm.state(), GestureState::LeftPinchPending);
    let batch = fsm.step(Some(&open), pos, DT_60FPS);
    assert!(batch.contains(&ActionEvent::MouseDown(MouseButton::Left)));

    // Right click (Thumb + Middle) must still win cleanly over lateral Index DIP assist.
    let right_pinch = SyntheticHand {
        anchor_center: pos,
        thumb_middle_ratio: Some(0.20),
        ..SyntheticHand::default()
    }
    .build();
    fsm.step(Some(&right_pinch), pos, DT_60FPS);
    assert_eq!(fsm.state(), GestureState::RightPinchPending);
}

#[test]
fn test_double_click_snap_rewinds_inter_click_drift_near_target_only() {
    let mut cfg = AppConfig::default();
    cfg.pointer.deadzone = 0.0;
    cfg.pointer.double_click_snap_ms = 420;
    let mut fsm = GestureStateMachine::new(cfg);

    let mut pos = Vec2::new(0.50, 0.50);
    let open = |p: Vec2| {
        SyntheticHand {
            anchor_center: p,
            ..SyntheticHand::default()
        }
        .build()
    };
    let pinch = |p: Vec2| {
        SyntheticHand {
            anchor_center: p,
            thumb_index_ratio: Some(0.20),
            ..SyntheticHand::default()
        }
        .build()
    };

    // Stabilize, then perform Click 1 cleanly.
    fsm.step(Some(&open(pos)), pos, DT_60FPS);
    fsm.step(Some(&pinch(pos)), pos, DT_60FPS);
    let b1 = fsm.step(Some(&open(pos)), pos, DT_60FPS);
    assert!(b1.contains(&ActionEvent::MouseUp(MouseButton::Left)));

    // Drift gently (+0.008 in x/y total, emitting integer relative pixels) over ~100 ms (< 420 ms).
    let mut inter_click_move = (0i32, 0i32);
    for _ in 0..6 {
        pos.x += 0.0015;
        pos.y += 0.0010;
        let b = fsm.step(Some(&open(pos)), pos, DT_60FPS);
        let (dx, dy) = collect_relative_move(&b);
        inter_click_move.0 += dx;
        inter_click_move.1 += dy;
    }
    assert!(inter_click_move.0 > 0 && inter_click_move.1 > 0);

    // Click 2 within window & small distance -> snap must undo entire inter-click wobble.
    fsm.step(Some(&pinch(pos)), pos, DT_60FPS);
    let b2 = fsm.step(Some(&open(pos)), pos, DT_60FPS);
    assert!(b2.contains(&ActionEvent::MouseUp(MouseButton::Left)));
    let (snap_dx, snap_dy) = collect_relative_move(&b2);
    assert_eq!(snap_dx, -inter_click_move.0);
    assert_eq!(snap_dy, -inter_click_move.1);

    // Deliberate movement > 0.045 away -> Click 3 must NOT snap back to Click 1!
    let mut far_move = (0i32, 0i32);
    for _ in 0..6 {
        pos.x += 0.009;
        let b = fsm.step(Some(&open(pos)), pos, DT_60FPS);
        let (dx, _) = collect_relative_move(&b);
        far_move.0 += dx;
    }
    assert!(far_move.0 > 40);
    fsm.step(Some(&pinch(pos)), pos, DT_60FPS);
    let b3 = fsm.step(Some(&open(pos)), pos, DT_60FPS);
    let (far_snap_dx, _) = collect_relative_move(&b3);
    assert!(
        far_snap_dx.abs() < 25,
        "intentional large move must not snap back across screen (got {far_snap_dx})"
    );
}

#[test]
fn test_upright_open_hand_and_right_click_approach_never_misfire_left_click() {
    let mut cfg = AppConfig::default();
    cfg.gestures.tilt_pinch_assist = true;
    let mut fsm = GestureStateMachine::new(cfg);
    let pos = Vec2::new(0.50, 0.50);

    let open = SyntheticHand {
        anchor_center: pos,
        ..SyntheticHand::default()
    }
    .build();
    fsm.step(Some(&open), pos, DT_60FPS);

    // Thumb crossing close to Index DIP while preparing Right-Click (middle approaching 0.31)
    // must keep tracking and then fire Right-Click cleanly without hijacking Left-Click.
    let mut right_approach = SyntheticHand {
        anchor_center: pos,
        custom_ext_ratios: [Some(1.14), None, None, None],
        thumb_middle_ratio: Some(0.31),
        ..SyntheticHand::default()
    }
    .build();
    let s = right_approach.palm_scale();
    let dip = right_approach.points[INDEX_DIP].xy();
    right_approach.points[THUMB_TIP] = Vec3::new(dip.x + 0.19 * s, dip.y, 0.0);
    let t = right_approach.points[THUMB_TIP].xy();
    right_approach.points[MIDDLE_TIP] = Vec3::new(t.x, t.y - 0.31 * s, 0.0);
    right_approach.points[INDEX_TIP] = Vec3::new(dip.x - 0.32 * s, dip.y - 0.15 * s, 0.0);

    fsm.step(Some(&right_approach), pos, DT_60FPS);
    assert_ne!(fsm.state(), GestureState::LeftPinchPending);

    // Now complete Right-Click (Thumb + Middle <= 0.28) and release -> Right click fires.
    let right_pinch = SyntheticHand {
        anchor_center: pos,
        thumb_middle_ratio: Some(0.20),
        ..SyntheticHand::default()
    }
    .build();
    fsm.step(Some(&right_pinch), pos, DT_60FPS);
    assert_eq!(fsm.state(), GestureState::RightPinchPending);
    let right_batch = fsm.step(Some(&open), pos, DT_60FPS);
    assert!(right_batch.contains(&ActionEvent::MouseDown(MouseButton::Right)));
    assert!(!right_batch.contains(&ActionEvent::MouseDown(MouseButton::Left)));
}

#[test]
fn test_calibrated_profile_assists_tilted_left_click_without_breaking_right_click_or_scroll() {
    use airbornesis_core::{PersonalClickProfile, fit_personal_click_profile};

    let build_tilted_left = |jitter: f32| -> HandLandmarks {
        let mut lm = SyntheticHand {
            anchor_center: Vec2::new(0.50 + jitter * 0.01, 0.50),
            extended: [false, true, true, true],
            custom_ext_ratios: [Some(1.06), None, None, None],
            thumb_index_ratio: Some(0.36 + jitter * 0.01),
            ..SyntheticHand::default()
        }
        .build();
        let s = lm.palm_scale();
        // Keep thumb further than DIP threshold (0.32 * s) so uncalibrated geometry stays silent,
        // while forward Z + slight tilt foreshortens Index PIP->TIP cleanly for personal classifier.
        let idx_tip = lm.points[INDEX_TIP].xy();
        lm.points[THUMB_TIP] = Vec3::new(idx_tip.x - (0.36 + jitter * 0.01) * s, idx_tip.y, 0.02);
        lm.points[INDEX_DIP] = Vec3::new(idx_tip.x + 0.05 * s, idx_tip.y - 0.14 * s, 0.0);
        lm.points[INDEX_PIP] = Vec3::new(idx_tip.x + 0.04 * s, idx_tip.y - 0.02 * s, 0.0);
        lm
    };

    let open_samples: Vec<HandLandmarks> = (0..24)
        .map(|i| {
            SyntheticHand {
                anchor_center: Vec2::new(0.45 + i as f32 * 0.004, 0.50),
                ..SyntheticHand::default()
            }
            .build()
        })
        .collect();
    let left_samples: Vec<HandLandmarks> = (0..24)
        .map(|i| build_tilted_left((i % 5) as f32 * 0.25 - 0.5))
        .collect();
    let right_samples: Vec<HandLandmarks> = (0..24)
        .map(|i| {
            SyntheticHand {
                anchor_center: Vec2::new(0.50, 0.48 + (i % 4) as f32 * 0.005),
                thumb_middle_ratio: Some(0.18 + (i % 3) as f32 * 0.015),
                ..SyntheticHand::default()
            }
            .build()
        })
        .collect();

    let (profile, summary) =
        fit_personal_click_profile(&open_samples, &left_samples, &right_samples)
            .expect("fit 3-class personal click profile");
    assert!(
        summary.train_accuracy >= 0.90,
        "expected >= 90% accuracy (got {:.2})",
        summary.train_accuracy
    );
    assert!(
        summary.elapsed_ms < 80.0,
        "expected < 80 ms calibration fit (got {:.1} ms)",
        summary.elapsed_ms
    );

    // Verify TOML round-trip cleanly.
    let raw_toml = profile.to_toml_string().expect("serialize profile");
    let decoded = PersonalClickProfile::from_toml_str(&raw_toml).expect("deserialize profile");

    let mut cfg = AppConfig::default();
    cfg.gestures.smooth_landmarks = false;
    let mut fsm = GestureStateMachine::new(cfg);
    let pos = Vec2::new(0.50, 0.50);
    let open = SyntheticHand {
        anchor_center: pos,
        ..SyntheticHand::default()
    }
    .build();
    let tilted_left = build_tilted_left(0.0);

    // Uncalibrated: tilted_left stays Tracking without firing LeftPinchPending.
    fsm.step(Some(&open), pos, DT_60FPS);
    fsm.step(Some(&tilted_left), pos, DT_60FPS);
    assert_eq!(fsm.state(), GestureState::Tracking);

    // Calibrated: exact same tilted_left now enters LeftPinchPending and clicks cleanly!
    fsm.set_personal_profile(Some(decoded));
    fsm.step(Some(&tilted_left), pos, DT_60FPS);
    assert_eq!(fsm.state(), GestureState::LeftPinchPending);
    let left_batch = fsm.step(Some(&open), pos, DT_60FPS);
    assert!(left_batch.contains(&ActionEvent::MouseDown(MouseButton::Left)));
    assert!(left_batch.contains(&ActionEvent::MouseUp(MouseButton::Left)));

    // Right-Click must still enter RightPinchPending and click Right cleanly.
    let right = SyntheticHand {
        anchor_center: pos,
        thumb_middle_ratio: Some(0.19),
        ..SyntheticHand::default()
    }
    .build();
    fsm.step(Some(&right), pos, DT_60FPS);
    assert_eq!(fsm.state(), GestureState::RightPinchPending);
    let right_batch = fsm.step(Some(&open), pos, DT_60FPS);
    assert!(right_batch.contains(&ActionEvent::MouseDown(MouseButton::Right)));

    // Strict Two-Finger Scroll pose must still enter ScrollActive cleanly.
    let scroll = SyntheticHand {
        anchor_center: pos,
        extended: [true, true, false, false],
        index_middle_spread_ratio: Some(0.18),
        ..SyntheticHand::default()
    }
    .build();
    for _ in 0..7 {
        fsm.step(Some(&scroll), pos, DT_60FPS);
    }
    assert_eq!(fsm.state(), GestureState::ScrollActive);
    fsm.step(Some(&open), pos, DT_60FPS);

    // Straight upright normal pinch (xy=0.20) must still work cleanly too.
    let straight_pinch = SyntheticHand {
        anchor_center: pos,
        thumb_index_ratio: Some(0.20),
        ..SyntheticHand::default()
    }
    .build();
    fsm.step(Some(&straight_pinch), pos, DT_60FPS);
    assert_eq!(fsm.state(), GestureState::LeftPinchPending);
}

#[test]
fn test_scroll_sticky_axis_lock_and_grace_prevent_horizontal_leak_and_flicker() {
    let mut fsm = GestureStateMachine::new(AppConfig::default());
    let mut pos = Vec2::new(0.50, 0.50);
    let open = SyntheticHand {
        anchor_center: pos,
        ..SyntheticHand::default()
    }
    .build();
    fsm.step(Some(&open), pos, DT_60FPS);

    // Enter ScrollActive (>= 90 ms).
    for _ in 0..7 {
        let scroll = SyntheticHand {
            anchor_center: pos,
            extended: [true, true, false, false],
            index_middle_spread_ratio: Some(0.22),
            ..SyntheticHand::default()
        }
        .build();
        fsm.step(Some(&scroll), pos, DT_60FPS);
    }
    assert_eq!(fsm.state(), GestureState::ScrollActive);

    // Establish vertical scroll stroke so Vertical axis locks cleanly.
    for _ in 0..4 {
        pos.y += 0.010;
        let scroll = SyntheticHand {
            anchor_center: pos,
            extended: [true, true, false, false],
            index_middle_spread_ratio: Some(0.22),
            ..SyntheticHand::default()
        }
        .build();
        fsm.step(Some(&scroll), pos, DT_60FPS);
    }

    // Slow vertical continuation (0.0003/frame) paired with tiny horizontal wobble (0.0005/frame):
    // latched Vertical lock must block dx_hi_res even when |dx| > |dy|, and slow dy must still accumulate.
    let mut total_sx = 0i32;
    let mut total_sy = 0i32;
    for i in 0..16 {
        pos.y += 0.0003;
        pos.x += if i % 2 == 0 { 0.0005 } else { -0.0005 };
        let scroll = SyntheticHand {
            anchor_center: pos,
            extended: [true, true, false, false],
            index_middle_spread_ratio: Some(0.22),
            ..SyntheticHand::default()
        }
        .build();
        for ev in &fsm.step(Some(&scroll), pos, DT_60FPS) {
            if let ActionEvent::Scroll {
                dx_hi_res,
                dy_hi_res,
            } = *ev
            {
                total_sx += dx_hi_res.abs();
                total_sy += dy_hi_res;
            }
        }
    }
    assert_eq!(
        total_sx, 0,
        "latched vertical scroll must block horizontal leak"
    );
    assert!(
        total_sy >= 3,
        "slow steady scroll below 0.0004/frame must accumulate cleanly (got total_sy={total_sy})"
    );

    // Brief 2-frame (33 ms < 80 ms) Ring wiggle to 1.08 must keep ScrollActive alive without cursor leak.
    for _ in 0..2 {
        let wiggle = SyntheticHand {
            anchor_center: pos,
            custom_ext_ratios: [Some(1.38), Some(1.38), Some(1.08), Some(0.85)],
            index_middle_spread_ratio: Some(0.22),
            ..SyntheticHand::default()
        }
        .build();
        let batch = fsm.step(Some(&wiggle), pos, DT_60FPS);
        assert_eq!(fsm.state(), GestureState::ScrollActive);
        assert!(
            !batch
                .iter()
                .any(|e| matches!(e, ActionEvent::MoveRelative { .. }))
        );
    }

    // Recover scroll pose -> still ScrollActive.
    let back = SyntheticHand {
        anchor_center: pos,
        extended: [true, true, false, false],
        index_middle_spread_ratio: Some(0.22),
        ..SyntheticHand::default()
    }
    .build();
    fsm.step(Some(&back), pos, DT_60FPS);
    assert_eq!(fsm.state(), GestureState::ScrollActive);

    // Open Palm exits immediately on frame 1 (no grace lag) and halts inertia.
    let open_brake = SyntheticHand {
        anchor_center: pos,
        extended: [true, true, true, true],
        ..SyntheticHand::default()
    }
    .build();
    let brake_batch = fsm.step(Some(&open_brake), pos, DT_60FPS);
    assert_eq!(fsm.state(), GestureState::Tracking);
    assert!(
        !brake_batch
            .iter()
            .any(|e| matches!(e, ActionEvent::Scroll { .. }))
    );
}

#[test]
fn test_zoom_slow_spread_accumulates_latches_ctrl_and_releases_on_exit_or_idle() {
    let mut fsm = GestureStateMachine::new(AppConfig::default());
    let pos = Vec2::new(0.50, 0.50);
    let open = SyntheticHand {
        anchor_center: pos,
        ..SyntheticHand::default()
    }
    .build();
    fsm.step(Some(&open), pos, DT_60FPS);

    let mut spread = 0.48_f32;
    for _ in 0..8 {
        let zoom = SyntheticHand {
            anchor_center: pos,
            extended: [true, true, false, false],
            thumb_index_ratio: Some(spread),
            index_middle_spread_ratio: Some(0.45),
            ..SyntheticHand::default()
        }
        .build();
        fsm.step(Some(&zoom), pos, DT_60FPS);
    }
    assert_eq!(fsm.state(), GestureState::ZoomActive);

    // Slow deliberate spread (+0.0035/frame < old 0.006 deadband) over 30 frames must emit
    // ZoomModifier(true) before the first ZoomWheel and accumulate detents cleanly.
    let mut events = Vec::new();
    for _ in 0..30 {
        spread += 0.0035;
        let zoom = SyntheticHand {
            anchor_center: pos,
            extended: [true, true, false, false],
            thumb_index_ratio: Some(spread),
            index_middle_spread_ratio: Some(0.45),
            ..SyntheticHand::default()
        }
        .build();
        for ev in &fsm.step(Some(&zoom), pos, DT_60FPS) {
            events.push(*ev);
        }
    }
    let first_mod = events
        .iter()
        .position(|e| *e == ActionEvent::ZoomModifier(true))
        .expect("ZoomModifier(true) emitted before wheel");
    let first_wheel = events
        .iter()
        .position(|e| matches!(e, ActionEvent::ZoomWheel { delta_hi_res } if *delta_hi_res > 0))
        .expect("slow spread must emit positive ZoomWheel");
    assert!(first_mod < first_wheel);
    assert!(!events.contains(&ActionEvent::ZoomModifier(false)));

    // 2-frame Ring flicker (< 80 ms) stays in ZoomActive.
    for _ in 0..2 {
        let glitch = SyntheticHand {
            anchor_center: pos,
            custom_ext_ratios: [Some(1.40), Some(1.40), Some(1.18), Some(0.85)],
            thumb_index_ratio: Some(spread),
            index_middle_spread_ratio: Some(0.45),
            ..SyntheticHand::default()
        }
        .build();
        fsm.step(Some(&glitch), pos, DT_60FPS);
        assert_eq!(fsm.state(), GestureState::ZoomActive);
    }

    // Idle >= 300 ms while holding zoom pose releases Ctrl modifier cleanly.
    let mut idle_released = false;
    for _ in 0..22 {
        let hold = SyntheticHand {
            anchor_center: pos,
            extended: [true, true, false, false],
            thumb_index_ratio: Some(spread),
            index_middle_spread_ratio: Some(0.45),
            ..SyntheticHand::default()
        }
        .build();
        let batch = fsm.step(Some(&hold), pos, DT_60FPS);
        if batch.contains(&ActionEvent::ZoomModifier(false)) {
            idle_released = true;
        }
    }
    assert!(
        idle_released,
        "zoom idle >= 300 ms must release Ctrl modifier"
    );

    // Re-zooming inward re-latches Ctrl, and opening all fingers exits & releases Ctrl immediately.
    let mut re_latched = false;
    for _ in 0..12 {
        spread -= 0.012;
        let zoom_in = SyntheticHand {
            anchor_center: pos,
            extended: [true, true, false, false],
            thumb_index_ratio: Some(spread),
            index_middle_spread_ratio: Some(0.45),
            ..SyntheticHand::default()
        }
        .build();
        let batch = fsm.step(Some(&zoom_in), pos, DT_60FPS);
        if batch.contains(&ActionEvent::ZoomModifier(true)) {
            re_latched = true;
        }
    }
    assert!(re_latched, "resuming zoom after idle must re-latch Ctrl");

    let exit_batch = fsm.step(Some(&open), pos, DT_60FPS);
    assert_eq!(fsm.state(), GestureState::Tracking);
    assert!(
        exit_batch.contains(&ActionEvent::ZoomModifier(false)),
        "exiting ZoomActive while Ctrl held must emit ZoomModifier(false)"
    );
}

#[test]
fn test_personal_profile_still_assists_when_tilt_pinch_assist_disabled() {
    use airbornesis_core::fit_personal_click_profile;

    let build_tilted_left = |jitter: f32| -> HandLandmarks {
        let mut lm = SyntheticHand {
            anchor_center: Vec2::new(0.50 + jitter * 0.01, 0.50),
            extended: [false, true, true, true],
            custom_ext_ratios: [Some(1.06), None, None, None],
            thumb_index_ratio: Some(0.36 + jitter * 0.01),
            ..SyntheticHand::default()
        }
        .build();
        let s = lm.palm_scale();
        let idx_tip = lm.points[INDEX_TIP].xy();
        lm.points[THUMB_TIP] = Vec3::new(idx_tip.x - (0.36 + jitter * 0.01) * s, idx_tip.y, 0.02);
        lm.points[INDEX_DIP] = Vec3::new(idx_tip.x + 0.05 * s, idx_tip.y - 0.14 * s, 0.0);
        lm.points[INDEX_PIP] = Vec3::new(idx_tip.x + 0.04 * s, idx_tip.y - 0.02 * s, 0.0);
        lm
    };

    let open_samples: Vec<_> = (0..16)
        .map(|i| {
            SyntheticHand {
                anchor_center: Vec2::new(0.45 + i as f32 * 0.004, 0.50),
                ..SyntheticHand::default()
            }
            .build()
        })
        .collect();
    let left_samples: Vec<_> = (0..16)
        .map(|i| build_tilted_left((i % 5) as f32 * 0.25 - 0.5))
        .collect();
    let right_samples: Vec<_> = (0..16)
        .map(|i| {
            SyntheticHand {
                anchor_center: Vec2::new(0.50, 0.48 + (i % 4) as f32 * 0.005),
                thumb_middle_ratio: Some(0.18 + (i % 3) as f32 * 0.015),
                ..SyntheticHand::default()
            }
            .build()
        })
        .collect();
    let (profile, _) =
        fit_personal_click_profile(&open_samples, &left_samples, &right_samples).expect("fit");

    let mut cfg = AppConfig::default();
    cfg.gestures.tilt_pinch_assist = false;
    cfg.gestures.smooth_landmarks = false;
    let mut fsm = GestureStateMachine::new(cfg);
    fsm.set_personal_profile(Some(profile));

    let pos = Vec2::new(0.50, 0.50);
    let open = SyntheticHand {
        anchor_center: pos,
        ..SyntheticHand::default()
    }
    .build();
    fsm.step(Some(&open), pos, DT_60FPS);
    fsm.step(Some(&build_tilted_left(0.0)), pos, DT_60FPS);
    assert_eq!(
        fsm.state(),
        GestureState::LeftPinchPending,
        "PersonalClickProfile must work even when heuristic tilt_pinch_assist is turned off"
    );
}

#[test]
fn test_tilted_drag_uses_pinch_exit_hysteresis_without_premature_drop() {
    let mut cfg = AppConfig::default();
    cfg.gestures.smooth_landmarks = false;
    let mut fsm = GestureStateMachine::new(cfg);
    let pos = Vec2::new(0.50, 0.50);
    let open = SyntheticHand {
        anchor_center: pos,
        ..SyntheticHand::default()
    }
    .build();
    fsm.step(Some(&open), pos, DT_60FPS);

    let make_tilted_pinch = |xy_ratio: f32, wp_ratio: f32| -> HandLandmarks {
        let mut lm = SyntheticHand {
            anchor_center: pos,
            extended: [false, true, true, true],
            custom_ext_ratios: [Some(1.10), Some(1.36), Some(1.32), Some(1.28)],
            thumb_index_ratio: Some(xy_ratio),
            ..SyntheticHand::default()
        }
        .build();
        let mut wp = [Vec3::ZERO; 21];
        wp[WRIST] = Vec3::new(0.0, 0.05, 0.0);
        wp[MIDDLE_MCP] = Vec3::new(0.0, -0.05, 0.0);
        wp[THUMB_TIP] = Vec3::new(0.0, 0.0, 0.0);
        wp[INDEX_TIP] = Vec3::new(wp_ratio * 0.10, 0.0, 0.0);
        wp[MIDDLE_TIP] = Vec3::new(0.09, -0.08, 0.0);
        lm.world_points = Some(wp);
        lm
    };

    // Enter LeftDragging cleanly.
    let tight = make_tilted_pinch(0.36, 0.24);
    for _ in 0..17 {
        fsm.step(Some(&tight), pos, DT_60FPS);
    }
    assert_eq!(fsm.state(), GestureState::LeftDragging);

    // Drift slightly past entry cutoffs (xy=0.45 > 0.42, wp=0.355 > 0.34) but still within pinch_exit_ratio (0.38):
    // must keep LeftDragging without dropping MouseUp(Left)!
    let drift_hold = make_tilted_pinch(0.45, 0.355);
    let hold_ev = fsm.step(Some(&drift_hold), pos, DT_60FPS);
    assert_eq!(
        fsm.state(),
        GestureState::LeftDragging,
        "tilted drag must hold smoothly up to pinch_exit_ratio"
    );
    assert!(!hold_ev.contains(&ActionEvent::MouseUp(MouseButton::Left)));

    // Genuine release past pinch_exit_ratio (0.38) emits MouseUp(Left).
    let released = make_tilted_pinch(0.54, 0.42);
    let rel_ev = fsm.step(Some(&released), pos, DT_60FPS);
    assert_eq!(fsm.state(), GestureState::Tracking);
    assert!(rel_ev.contains(&ActionEvent::MouseUp(MouseButton::Left)));
}
