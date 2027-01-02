//! Setup estimates only. Engine::check and the supervisor still own admission.
use crate::model::{Device, GIB, Model};

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Goal {
    #[default]
    Balanced,
    Speed,
    Desktop,
    DFlash,
}

#[derive(Default, Clone, Copy, PartialEq, Eq)]
pub struct Bank {
    pub base: u64,
    pub context: u64,
    pub budget: u64,
}
impl Bank {
    pub fn need(self) -> u64 {
        self.base.saturating_add(self.context)
    }
    pub fn over(self) -> bool {
        self.need() > self.budget
    }
}

#[derive(Clone, Copy, Default, PartialEq, Eq)]
pub struct Plan {
    pub gpu: Option<Bank>,
    pub ram: Bank,
    pub slots: u64,
}
impl Plan {
    pub fn over(&self) -> bool {
        self.ram.over() || self.gpu.is_some_and(Bank::over)
    }
    pub fn new(m: &Model, dev: &Device, ctx: u32, gpu: bool, goal: Goal) -> Self {
        if goal == Goal::DFlash
            && let Some(slots) = crate::engine::cached_draft(m, dev, ctx)
        {
            return Self::placement(dev, crate::mosaic::Ring::new(ctx, slots));
        }
        let bundled = m.unified
            && goal == Goal::DFlash
            && crate::mosaic::draft_window(ctx)
            && crate::mosaic::draft_path().is_file();
        if m.unified && crate::native::ENABLED {
            let context = crate::mosaic::ContextBytes::for_window(ctx).payload();
            let draft = if bundled {
                crate::mosaic::draft_bytes(ctx)
            } else {
                0
            };
            return Self {
                gpu: None,
                ram: Bank {
                    base: crate::native::launch_floor(ctx) - context + draft,
                    context,
                    budget: dev.budget(false),
                },
                slots: if bundled {
                    crate::mosaic::BUNDLED
                } else {
                    crate::mosaic::BALANCED
                },
            };
        }
        if bundled {
            return Self::placement(dev, crate::mosaic::Ring::new(ctx, crate::mosaic::BUNDLED));
        }
        if m.unified {
            return Self::unified(dev, ctx, goal);
        }
        let weights = m.bytes.saturating_add(GIB * 3 / 4);
        let context = m.kv_per_token.saturating_mul(ctx as u64);
        if gpu && !(crate::native::ENABLED && dev.vram == 0) {
            // Show the full file size as a conservative host-side loading bound.
            Self {
                gpu: Some(Bank {
                    base: weights,
                    context,
                    budget: dev.budget(true),
                }),
                ram: Bank {
                    base: m.bytes,
                    context: 0,
                    budget: dev.budget(false),
                },
                slots: 0,
            }
        } else {
            Self {
                ram: Bank {
                    base: weights,
                    context,
                    budget: dev.budget(false),
                },
                ..Self::default()
            }
        }
    }
    fn unified(dev: &Device, ctx: u32, goal: Goal) -> Self {
        use crate::mosaic::Ring;
        let target = match goal {
            Goal::DFlash
                if ctx == 8192
                    && Ring::new(ctx, crate::mosaic::DFLASH).host <= Ring::host_budget(dev)
                    && Ring::new(ctx, crate::mosaic::DFLASH).min_gpu() <= dev.gpu_free =>
            {
                crate::mosaic::DFLASH
            }
            Goal::DFlash if matches!(ctx, 8192 | crate::mosaic::LONG) => crate::mosaic::PAGED,
            Goal::DFlash => crate::mosaic::BALANCED,
            Goal::Speed => crate::mosaic::SPEED,
            Goal::Balanced => crate::mosaic::BALANCED,
            Goal::Desktop => crate::mosaic::LOW_MEMORY,
        };
        Self::placement(dev, Ring::new(ctx, target))
    }
    fn placement(dev: &Device, ring: crate::mosaic::Ring) -> Self {
        use crate::mosaic::Ring;
        Self {
            gpu: Some(Bank {
                base: ring.estimated_device(dev) - ring.kv,
                context: ring.kv,
                budget: if ring.compact(dev) {
                    Ring::gpu_budget(dev).min(6 * GIB)
                } else {
                    Ring::gpu_budget(dev)
                },
            }),
            ram: Bank {
                base: ring.estimated_host(dev),
                context: 0,
                budget: Ring::host_budget(dev),
            },
            slots: ring.slots,
        }
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn unified_map_and_launcher_share_a_plan() {
        let dev = Device {
            gpu_free: 10 * GIB,
            free: 18 * GIB,
            ..Device::default()
        };
        let plans =
            [Goal::Speed, Goal::Balanced, Goal::Desktop].map(|g| Plan::unified(&dev, 8192, g));
        assert_eq!(plans.map(|p| p.slots), [83, 19, crate::mosaic::LOW_MEMORY]);
        assert_eq!(
            Plan::unified(&dev, 8192, Goal::DFlash).slots,
            crate::mosaic::DFLASH
        );
        assert_eq!(
            Plan::unified(&dev, 16384, Goal::DFlash).slots,
            crate::mosaic::BALANCED
        );
        let tight = Device {
            free: 14 * GIB,
            gpu_free: 10 * GIB,
            ..Device::default()
        };
        for window in [8192, crate::mosaic::LONG] {
            let plan = Plan::unified(&tight, window, Goal::DFlash);
            assert_eq!(plan.slots, crate::mosaic::PAGED);
            assert!(!plan.ram.over() && !plan.gpu.unwrap().over());
        }
        assert!(plans[2].ram.need() <= plans[1].ram.need());
        for goal in [Goal::Speed, Goal::Balanced] {
            let plan = Plan::unified(&dev, crate::mosaic::LONG, goal);
            assert_eq!(plan.slots, 19);
            assert!(!plan.gpu.unwrap().over() && !plan.ram.over());
        }
        for p in plans {
            assert!(!p.gpu.unwrap().over() && !p.ram.over());
            assert_eq!(p.ram.budget, 8 * GIB * 4 / 5);
        }
        let tight = Plan::unified(&Device::default(), 8192, Goal::Balanced);
        assert!(tight.gpu.unwrap().over() && tight.ram.over());
    }
}
