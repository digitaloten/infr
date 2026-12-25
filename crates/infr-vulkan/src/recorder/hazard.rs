//! The `Recorder`'s hazard tracking: which buffers the recording has read and written since its
//! last barrier, and the barrier a colliding dispatch gets.

use super::*;

#[cfg_attr(feature = "profile", infr_prof::instrument)]
impl<'a> Recorder<'a> {
    /// Disjoint-batch barrier suppression: while ON, recorded dispatches accumulate hazard state
    /// but emit NO pipeline barriers. For batches whose members are KNOWN to touch disjoint
    /// regions of the same buffers (the batched-MoE per-expert stage loop — 128 experts' gathers
    /// all write `xe`, each at its routed offset). Leave the batch's FIRST dispatch unsuppressed
    /// so the stage orders after its producers, and turn suppression OFF after the batch (the
    /// next normal dispatch then fences the whole batch with ONE barrier).
    pub fn suppress_sync(&self, on: bool) {
        self.suppress.set(on);
    }

    /// Emit a global compute/transfer barrier only if `reads`/`writes` collide with work recorded
    /// since the last barrier (RAW / WAR / WAW). Independent dispatches then overlap on the GPU.
    /// `dst_transfer` = this op consumes via a transfer (copy) rather than a compute shader.
    /// Returns once any required barrier is recorded; updates the hazard-tracking sets.
    pub(super) fn sync(&self, reads: &[vk::Buffer], writes: &[vk::Buffer], dst_transfer: bool) {
        if !self.barrier {
            return;
        }
        // Suppressed (disjoint-batch) dispatch: accumulate the hazard state but emit NO barrier —
        // the caller guarantees this dispatch touches only regions disjoint from the batch's other
        // members (per-expert MoE stage loop). The batch's first dispatch runs unsuppressed, so
        // the stage as a whole still orders after its producers; the NEXT unsuppressed dispatch
        // sees the accumulated dirty state and fences the whole batch at once.
        if self.suppress.get() {
            self.dirty_reads.borrow_mut().extend(reads.iter().copied());
            self.dirty_writes
                .borrow_mut()
                .extend(writes.iter().copied());
            return;
        }
        let dw = self.dirty_writes.borrow();
        let dr = self.dirty_reads.borrow();
        let raw = self.full_barrier || reads.iter().any(|b| dw.contains(b));
        let waw = writes.iter().any(|b| dw.contains(b));
        let war = writes.iter().any(|b| dr.contains(b));
        // Arguments no barrier since their write covers: the prologue's, or this dispatch's own.
        let args_dirty = self
            .indirect_args
            .get()
            .is_some_and(|args| dw.contains(&args));
        drop(dw);
        drop(dr);
        if raw || waw || war {
            let scope = HazardScope {
                src_transfer: self.dirty_transfer.get(),
                dst_transfer,
                // Only for arguments written since the last barrier that covered them: on Mesa ANV
                // the indirect read costs another stalling flush.
                indirect: self.args_unfenced.replace(false) || args_dirty,
            };
            #[cfg(test)]
            if scope.indirect {
                self.indirect_barriers.set(self.indirect_barriers.get() + 1);
            }
            self.hazard_barrier(scope);
            self.dirty_writes.borrow_mut().clear();
            self.dirty_reads.borrow_mut().clear();
            self.dirty_transfer.set(false);
            *self.barriers.borrow_mut() += 1;
        }
        self.dirty_reads.borrow_mut().extend(reads.iter().copied());
        self.dirty_writes
            .borrow_mut()
            .extend(writes.iter().copied());
    }

    /// Record the barrier `scope` describes.
    fn hazard_barrier(&self, scope: HazardScope) {
        let device = &self.be.shared.device;
        let sync2 = self.be.shared.sync2;
        #[cfg(test)]
        let sync2 = sync2 && !crate::TEST_NO_SYNC2.with(std::cell::Cell::get);
        if sync2 {
            let mb = [scope.storage_barrier()];
            let dep = vk::DependencyInfo::default().memory_barriers(&mb);
            // SAFETY: `self.cmd` is this recorder's open command buffer on `device`, which has
            // `synchronization2` enabled and is Vulkan 1.3 or later (`sync2`), and `dep` and the
            // barrier it points at are locals valid for this call.
            unsafe { device.cmd_pipeline_barrier2(self.cmd.get(), &dep) };
        } else {
            let (src, dst, mb) = scope.shader_barrier();
            // SAFETY: `self.cmd` is this recorder's open command buffer on `device`, and `mb` is a
            // local barrier struct valid for this call.
            unsafe {
                device.cmd_pipeline_barrier(
                    self.cmd.get(),
                    src,
                    dst,
                    vk::DependencyFlags::empty(),
                    &[mb],
                    &[],
                    &[],
                );
            }
        }
    }
}

/// What a hazard barrier orders besides compute work after compute work.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct HazardScope {
    /// A copy or a fill wrote something since the last barrier.
    src_transfer: bool,
    /// The consumer is a copy or a fill.
    dst_transfer: bool,
    /// GPU-written dispatch arguments are read after it.
    indirect: bool,
}

impl HazardScope {
    /// The barrier as `synchronization2` states it, naming storage accesses alone. Every kernel
    /// reads and writes device memory through storage buffers and device addresses only
    /// (`spirv::tests::every_built_shader_reads_memory_as_storage`), and both are storage accesses.
    /// `SHADER_READ` would name uniform and sampled reads too, and Mesa ANV then adds a second
    /// stalling flush that invalidates the constant and texture caches.
    ///
    /// Each access flag is set together with the stage that performs it: a flag no stage of its
    /// mask supports is invalid (VUID-VkMemoryBarrier2-srcAccessMask-03900 and its siblings).
    fn storage_barrier(self) -> vk::MemoryBarrier2<'static> {
        use vk::{AccessFlags2 as Access, PipelineStageFlags2 as Stage};
        let (mut src, mut wrote) = (Stage::COMPUTE_SHADER, Access::SHADER_STORAGE_WRITE);
        if self.src_transfer {
            src |= Stage::ALL_TRANSFER;
            wrote |= Access::TRANSFER_WRITE;
        }
        let mut dst = Stage::COMPUTE_SHADER;
        let mut uses = Access::SHADER_STORAGE_READ | Access::SHADER_STORAGE_WRITE;
        if self.dst_transfer {
            dst |= Stage::ALL_TRANSFER;
            uses |= Access::TRANSFER_READ | Access::TRANSFER_WRITE;
        }
        if self.indirect {
            dst |= Stage::DRAW_INDIRECT;
            uses |= Access::INDIRECT_COMMAND_READ;
        }
        vk::MemoryBarrier2::default()
            .src_stage_mask(src)
            .src_access_mask(wrote)
            .dst_stage_mask(dst)
            .dst_access_mask(uses)
    }

    /// The same barrier for a device without `synchronization2`, whose flags cannot tell a storage
    /// read from the other shader reads: the source and destination stages, and the accesses.
    fn shader_barrier(
        self,
    ) -> (
        vk::PipelineStageFlags,
        vk::PipelineStageFlags,
        vk::MemoryBarrier<'static>,
    ) {
        use vk::{AccessFlags as Access, PipelineStageFlags as Stage};
        let (mut src, mut wrote) = (Stage::COMPUTE_SHADER, Access::SHADER_WRITE);
        if self.src_transfer {
            src |= Stage::TRANSFER;
            wrote |= Access::TRANSFER_WRITE;
        }
        let mut dst = Stage::COMPUTE_SHADER;
        let mut uses = Access::SHADER_READ | Access::SHADER_WRITE;
        if self.dst_transfer {
            dst |= Stage::TRANSFER;
            uses |= Access::TRANSFER_READ | Access::TRANSFER_WRITE;
        }
        if self.indirect {
            dst |= Stage::DRAW_INDIRECT;
            uses |= Access::INDIRECT_COMMAND_READ;
        }
        let mb = vk::MemoryBarrier::default()
            .src_access_mask(wrote)
            .dst_access_mask(uses);
        (src, dst, mb)
    }
}

#[cfg(test)]
#[path = "hazard_tests.rs"]
mod tests;
