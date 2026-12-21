// SPDX-License-Identifier: Apache-2.0

//! Opt-in observation of actual widget work, separate from cached scene replay.
use std::collections::HashMap;

use crate::app::{RenderRoot, RenderRootSignal, VisualLayer, VisualLayerKind};
use crate::core::WidgetId;
use crate::imaging::{Painter, record::Scene};
use crate::kurbo::{Affine, Rect, Stroke};
use crate::peniko::Color;
use crate::util::{Duration, Instant};

const FLASH: Duration = Duration::from_millis(180);
const REPORT: Duration = Duration::from_millis(500);
const MAX_WIDGETS: usize = 4096;

#[derive(Default)]
struct Work {
    layout: u64,
    pre: u64,
    paint: u64,
    post: u64,
    layout_time: Duration,
    paint_time: Duration,
}

pub(crate) struct RepaintDebug {
    flash: bool,
    log: bool,
    since: Instant,
    work: HashMap<WidgetId, Work>,
    flashes: HashMap<WidgetId, Instant>,
    dropped: u64,
}

impl RepaintDebug {
    pub(crate) fn from_env() -> Option<Self> {
        let value = std::env::var("MASONRY_DEBUG_REPAINT").ok()?;
        let (flash, log) = match value.trim() {
            "1" | "both" => (true, true),
            "flash" => (true, false),
            "log" => (false, true),
            _ => return None,
        };
        Some(Self {
            flash,
            log,
            since: Instant::now(),
            work: HashMap::new(),
            flashes: HashMap::new(),
            dropped: 0,
        })
    }

    fn work(&mut self, id: WidgetId) -> Option<&mut Work> {
        if !self.log {
            return None;
        }
        if self.work.len() >= MAX_WIDGETS && !self.work.contains_key(&id) {
            self.dropped += 1;
            return None;
        }
        Some(self.work.entry(id).or_default())
    }

    pub(crate) fn layout(&mut self, id: WidgetId, elapsed: Duration) {
        if let Some(work) = self.work(id) {
            work.layout += 1;
            work.layout_time += elapsed;
        }
    }

    pub(crate) fn paint(&mut self, id: WidgetId, phases: [bool; 3], elapsed: Duration) {
        if let Some(work) = self.work(id) {
            work.pre += u64::from(phases[0]);
            work.paint += u64::from(phases[1]);
            work.post += u64::from(phases[2]);
            work.paint_time += elapsed;
        }
        if self.flash && (self.flashes.len() < MAX_WIDGETS || self.flashes.contains_key(&id)) {
            self.flashes.insert(id, Instant::now());
        }
    }

    pub(crate) fn finish_frame(&mut self, root: &mut RenderRoot, layers: &mut Vec<VisualLayer>) {
        let now = Instant::now();
        self.flashes
            .retain(|id, when| now.duration_since(*when) < FLASH && root.widget_arena.has(*id));
        if self.log
            && (!self.work.is_empty() || self.dropped > 0)
            && (!self.flash || now.duration_since(self.since) >= REPORT || self.flashes.is_empty())
        {
            let mut rows: Vec<_> = self.work.drain().collect();
            rows.sort_by_key(|(id, _)| id.to_raw());
            for (id, work) in rows {
                let path = widget_path(root, id);
                tracing::info!(target: "masonry_core::repaint",
                    window_root = root.root_id().to_raw(), widget = id.to_raw(), %path,
                    layout_calls = work.layout, pre_paint_calls = work.pre,
                    paint_calls = work.paint, post_paint_calls = work.post,
                    layout_inclusive_us = work.layout_time.as_micros() as u64,
                    paint_us = work.paint_time.as_micros() as u64,
                    interval_ms = now.duration_since(self.since).as_millis() as u64,
                    "UI widget work");
            }
            if self.dropped > 0 {
                tracing::info!(target: "masonry_core::repaint",
                    dropped = self.dropped, "UI widget work capacity exceeded");
                self.dropped = 0;
            }
            self.since = now;
        }
        if !self.flashes.is_empty() {
            let mut scene = Scene::new();
            let mut painter = Painter::new(&mut scene);
            // Stable ordering makes overlapping diagnostics reproducible.
            let mut flashes: Vec<_> = self.flashes.iter().collect();
            flashes.sort_by_key(|(id, _)| id.to_raw());
            for (&id, &when) in flashes {
                let Some(rect) = visible_rect(root, id) else {
                    continue;
                };
                let strength =
                    (1. - now.duration_since(when).as_secs_f32() / FLASH.as_secs_f32()).max(0.);
                painter
                    .fill(
                        rect,
                        Color::from_rgba8(40, 240, 130, (30. * strength) as u8),
                    )
                    .draw();
                painter
                    .stroke(
                        rect.inset(-1.),
                        &Stroke::new(2.),
                        Color::from_rgba8(40, 240, 130, (230. * strength) as u8),
                    )
                    .draw();
            }
            layers.push(VisualLayer {
                kind: VisualLayerKind::Scene(scene),
                transform: Affine::IDENTITY,
                widget_id: root.root_id(),
            });
            // Re-present cached scenes until the overlay expires. Never request
            // widget paint/layout/animation: diagnostics cannot invalidate them.
            root.global_state
                .emit_signal(RenderRootSignal::RequestRedraw);
        }
    }
}

fn widget_path(root: &RenderRoot, mut id: WidgetId) -> String {
    let mut path = Vec::new();
    while root.widget_arena.has(id) {
        let node = root.widget_arena.get_node(id);
        // The type name rather than WidgetState::widget_name: that field exists
        // only with debug assertions, and this diagnostic also runs in release.
        path.push(format!(
            "{}#{}",
            node.item.widget.short_type_name(),
            id.to_raw()
        ));
        let Some(parent) = root.widget_arena.parent_of(id) else {
            break;
        };
        id = parent;
    }
    path.reverse();
    path.join("/")
}

fn visible_rect(root: &RenderRoot, id: WidgetId) -> Option<Rect> {
    let mut rect = root.widget_arena.get_node(id).item.state.bounding_box;
    rect = rect.intersect(root.get_kurbo_size().to_rect());
    let mut next = Some(id);
    while let Some(id) = next {
        let node = root.widget_arena.get_node(id);
        let state = &node.item.state;
        if state.is_stashed {
            return None;
        }
        if let Some(clip) = state.clip_path {
            rect = rect.intersect(state.window_transform.transform_rect_bbox(clip));
        }
        next = root.widget_arena.parent_of(id);
    }
    (!rect.is_zero_area()).then_some(rect)
}
