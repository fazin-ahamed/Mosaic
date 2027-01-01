//! Native rendering of the study's 12 × 10 isometric field.
use super::*;
use std::time::Instant;

#[derive(Clone, Copy, PartialEq)]
pub(super) struct Tile(f32, [u32; 3]);
pub(super) const GPU: Tile = Tile(17., [0x82b1ff, 0x2c5fe0, 0x4c82f5]);
pub(super) const RAM: Tile = Tile(17., [0x5fe0e2, 0x148a9f, 0x2cb2c0]);
pub(super) const CONTEXT: Tile = Tile(27., [0xffffff, 0x9fbcff, 0xcbdaff]);
const RAM_CONTEXT: Tile = Tile(27., [0xf0ffff, 0x86d6db, 0xbaf0f1]);
pub(super) const FREE: Tile = Tile(2.5, [0x2a4fb4, 0x16358c, 0x1c3f9e]);
pub(super) const OVER: Tile = Tile(31., [0xffc063, 0xc0660f, 0xe58f2c]);

fn tiles(plan: Plan) -> [Tile; 120] {
    std::array::from_fn(|index| {
        let (bank, size, ram) = match plan.gpu {
            Some(gpu) if index < 60 => (gpu, 60, false),
            Some(_) => (plan.ram, 60, true),
            None => (plan.ram, 120, true),
        };
        let slot = index % size / 10 * 10 + 9 - index % 10;
        let count = (bank.share().min(1.) * size as f32).round() as usize;
        let pale = if bank.context == 0 {
            0
        } else {
            (bank.context as f32 / bank.budget.max(1) as f32 * size as f32)
                .round()
                .max(1.) as usize
        };
        let amber = if bank.over() {
            ((bank.share() - 1.) * size as f32).round().max(4.) as usize
        } else {
            0
        };
        if slot >= count {
            FREE
        } else if slot >= count.saturating_sub(amber) {
            OVER
        } else if slot >= count.saturating_sub(pale) {
            if ram { RAM_CONTEXT } else { CONTEXT }
        } else if ram {
            RAM
        } else {
            GPU
        }
    })
}

struct Motion {
    from: [Tile; 120],
    to: [Tile; 120],
    start: Instant,
}
impl Motion {
    fn frame(&self, now: Instant) -> [Tile; 120] {
        let t = (now - self.start).as_secs_f32();
        if t >= 0.84 {
            return self.to;
        }
        std::array::from_fn(|i| {
            let Tile(h, a) = self.from[i];
            let Tile(z, b) = self.to[i];
            if self.from[i] == self.to[i] {
                return self.to[i];
            }
            let s = (t - (i / 10 % 6 + 9 - i % 10) as f32 * 0.016).max(0.);
            // Damped spring with the same stiffness and damping as the study.
            let lift = 1. - (-10.5 * s).exp() * ((10. * s).cos() + 1.05 * (10. * s).sin());
            let blend = 1. - (-11. * s).exp();
            Tile(
                h + (z - h) * lift,
                std::array::from_fn(|k| {
                    let mut c = 0u32;
                    for shift in [0, 8, 16] {
                        let f = ((a[k] >> shift) & 255u32) as f32;
                        let g = ((b[k] >> shift) & 255u32) as f32;
                        c |= ((f + (g - f) * blend).round() as u32) << shift;
                    }
                    c
                }),
            )
        })
    }
}

struct Artist<'a> {
    w: &'a mut Window,
    origin: Point<Pixels>,
    scale: f32,
}
impl<'a> Artist<'a> {
    fn new(w: &'a mut Window, bounds: Bounds<Pixels>, width: f32, height: f32) -> Self {
        let s = (f32::from(bounds.size.width) / width).min(f32::from(bounds.size.height) / height);
        let origin = bounds.center() - point(px(width * s / 2.), px(height * s / 2.));
        Self {
            w,
            origin,
            scale: s,
        }
    }
    fn face(&mut self, x: f32, y: f32, vertices: [(f32, f32); 4], shade: Hsla) {
        let [a, b, c, d] = vertices
            .map(|(u, v)| self.origin + point(px((x + u) * self.scale), px((y + v) * self.scale)));
        let mut path = gpui::Path::new(a);
        path.line_to(b);
        path.line_to(c);
        path.line_to(d);
        self.w.paint_path(path, shade);
    }
    fn cube(&mut self, x: f32, y: f32, Tile(h, [top, left, right]): Tile) {
        let h = h.max(0.);
        // Faces overlap by a fraction of a tile to keep seams closed at fractional DPI.
        self.face(
            x,
            y,
            [(-14.8, -h), (0.3, 7.5 - h), (0.3, 7.8), (-14.8, 0.4)],
            color(left),
        );
        self.face(
            x,
            y,
            [(14.8, -h), (-0.3, 7.5 - h), (-0.3, 7.8), (14.8, 0.4)],
            color(right),
        );
        self.face(
            x,
            y - h,
            [(-15.3, 0.), (0., -7.7), (15.3, 0.), (0., 7.7)],
            color(top),
        );
        if h > 5. {
            for dx in [-13.4, 13.4] {
                self.face(
                    x,
                    y - h,
                    [(dx, -0.1), (0., 6.6), (0., 7.3), (dx, 0.6)],
                    white().opacity(0.4),
                );
            }
        }
    }
}

pub(super) fn field(
    plan: Plan,
    animate: bool,
    compact: bool,
    w: &mut Window,
    cx: &mut Context<Studio>,
) -> impl IntoElement {
    let now = Instant::now();
    let target = tiles(plan);
    let state = w.use_keyed_state("memory-tiles", cx, |_, _| Motion {
        from: [FREE; 120],
        to: target,
        start: now,
    });
    let frame = state.update(cx, |m, _| {
        if !animate {
            m.from = target;
            m.to = target;
            return target;
        }
        if m.to != target {
            m.from = m.frame(now);
            m.to = target;
            m.start = now;
        }
        if (now - m.start).as_secs_f32() < 0.84 {
            w.request_animation_frame()
        }
        m.frame(now)
    });
    canvas(
        |_, _, _| {},
        move |bounds, _, w, _| {
            let mut artist = Artist::new(w, bounds, 412., 262.);
            let at = |i: usize, j: usize| {
                let gap = if i > 5 { 14. } else { 0. };
                (
                    183. + (i as f32 - j as f32) * 16.5 + gap,
                    52. + (i + j) as f32 * 8.25 + gap / 2.,
                )
            };
            for (idx, t) in frame.iter().enumerate() {
                if t.0 > 4. {
                    let (x, y) = at(idx / 10, idx % 10);
                    let k = t.0 * 0.62;
                    artist.face(
                        x + k,
                        y + k * 0.5,
                        [(-16., 0.), (0., -8.), (16., 0.), (0., 8.)],
                        color(0x020b33).opacity(0.33),
                    );
                }
            }
            for depth in 0usize..21 {
                for i in depth.saturating_sub(9)..=depth.min(11) {
                    let j = depth - i;
                    let (x, y) = at(i, j);
                    artist.cube(x, y, frame[i * 10 + j]);
                }
            }
        },
    )
    .absolute()
    .right(px(4.))
    .top_0()
    .h_full()
    .w(relative(if compact { 0.54 } else { 0.57 }))
}

pub(super) fn stack() -> impl IntoElement {
    canvas(
        |_, _, _| {},
        |bounds, _, w, _| {
            let mut artist = Artist::new(w, bounds, 72., 60.);
            for (x, y, z, t) in [
                (36., 30., 14., GPU),
                (19.5, 38., 14., GPU),
                (52.5, 38., 14., RAM),
                (36., 46., 22., CONTEXT),
            ] {
                artist.cube(x, y, Tile(z, t.1));
            }
        },
    )
    .w(px(96.))
    .h(px(80.))
    .flex_none()
}

pub(super) fn sample(tile: Tile) -> impl IntoElement {
    canvas(
        |_, _, _| {},
        move |bounds, _, w, _| Artist::new(w, bounds, 40., 45.).cube(20., 22.5 + tile.0 / 2., tile),
    )
    .w(px(44.))
    .h(px(49.))
    .flex_none()
}

#[cfg(test)]
mod tests {
    use super::{
        Bank, CONTEXT, Duration, FREE, GPU, Instant, Motion, OVER, Plan, RAM, RAM_CONTEXT, tiles,
    };

    #[test]
    fn dedicated_banks_track_context_and_overflow_independently() {
        let plan = Plan {
            gpu: Some(Bank {
                base: 40,
                context: 10,
                budget: 60,
            }),
            ram: Bank {
                base: 59,
                context: 6,
                budget: 60,
            },
            ..Plan::default()
        };
        let field = tiles(plan);
        let count = |tile| field.iter().filter(|&&t| t == tile).count();
        assert_eq!((count(GPU), count(CONTEXT), count(FREE)), (40, 10, 10));
        // Five of the six context slots exceed the RAM budget.
        assert_eq!((count(RAM), count(RAM_CONTEXT), count(OVER)), (54, 1, 5));
        assert!(
            field[..60]
                .iter()
                .all(|&t| t == GPU || t == CONTEXT || t == FREE)
        );
    }

    #[test]
    fn cpu_uses_the_whole_field_and_motion_settles() {
        let plan = Plan {
            ram: Bank {
                base: 1,
                context: 1,
                budget: 4,
            },
            ..Plan::default()
        };
        let to = tiles(plan);
        assert_eq!(to.iter().filter(|&&t| t == RAM).count(), 30);
        assert_eq!(to.iter().filter(|&&t| t == RAM_CONTEXT).count(), 30);
        let start = Instant::now();
        let motion = Motion {
            from: [FREE; 120],
            to,
            start,
        };
        assert!(motion.frame(start) == motion.from);
        assert!(motion.frame(start + Duration::from_millis(840)) == to);
    }
}
