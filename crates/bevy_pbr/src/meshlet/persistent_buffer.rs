use bevy_render::{
    render_resource::{
        BindingResource, Buffer, BufferAddress, BufferDescriptor, BufferUsages, CommandEncoder,
        CommandEncoderDescriptor, COPY_BUFFER_ALIGNMENT,
    },
    renderer::{RenderDevice, RenderQueue},
};
use core::{num::NonZero, ops::Range};
use range_alloc::RangeAllocator;
use tracing::error;
use wgpu_types::WriteOnly;

/// Wrapper for a GPU buffer holding a large amount of data that persists across frames.
pub struct PersistentGpuBuffer<T: PersistentGpuBufferable> {
    /// Debug label for the buffer.
    label: &'static str,
    /// Handle to the GPU buffer.
    buffer: Buffer,
    /// Hardware single-buffer capacity ceiling (`min(max_buffer_size, max_storage_buffer_binding_size)`).
    max_buffer_size: u64,
    /// Tracks free slices of the buffer.
    allocation_planner: RangeAllocator<BufferAddress>,
    /// Queue of pending writes, and associated metadata.
    write_queue: Vec<(T, T::Metadata, Range<BufferAddress>)>,
}

impl<T: PersistentGpuBufferable> PersistentGpuBuffer<T> {
    /// Create a new persistent buffer.
    pub fn new(label: &'static str, render_device: &RenderDevice) -> Self {
        Self::new_with_max_size(label, render_device, None)
    }

    /// Create a new persistent buffer with an optional hardware capacity ceiling override.
    pub fn new_with_max_size(
        label: &'static str,
        render_device: &RenderDevice,
        max_size_cap: Option<u64>,
    ) -> Self {
        let limits = render_device.limits();
        let mut max_buffer_size = limits
            .max_buffer_size
            .min(limits.max_storage_buffer_binding_size as u64);
        if let Some(cap) = max_size_cap {
            max_buffer_size = max_buffer_size.min(cap);
        }
        max_buffer_size &= !(COPY_BUFFER_ALIGNMENT - 1);
        Self {
            label,
            buffer: render_device.create_buffer(&BufferDescriptor {
                label: Some(label),
                size: 0,
                usage: BufferUsages::STORAGE | BufferUsages::COPY_DST | BufferUsages::COPY_SRC,
                mapped_at_creation: false,
            }),
            max_buffer_size,
            allocation_planner: RangeAllocator::new(0..0),
            write_queue: Vec::new(),
        }
    }

    /// 预留容量：在空缓冲阶段一次性创建目标大小的 GPU 缓冲（无需拷贝旧数据），
    /// 避免运行期逐步扩容时「旧缓冲 + 新缓冲」同时驻留造成的显存峰值与卡顿。
    pub fn reserve(&mut self, render_device: &RenderDevice, bytes: u64) {
        let bytes = bytes.min(self.max_buffer_size) & !(COPY_BUFFER_ALIGNMENT - 1);
        let range = self.allocation_planner.initial_range();
        let current = range.end - range.start;
        if bytes <= current || self.buffer.size() > 0 {
            return;
        }
        self.allocation_planner.grow_to(bytes);
        self.buffer = render_device.create_buffer(&BufferDescriptor {
            label: Some(self.label),
            size: bytes,
            usage: BufferUsages::STORAGE | BufferUsages::COPY_DST | BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
    }

    /// 返回 (空闲字节合计, 最大连续空闲块字节数)，用于诊断碎片化。
    fn free_space_stats(&self) -> (u64, u64) {
        let range = self.allocation_planner.initial_range().clone();
        let mut allocated: Vec<Range<BufferAddress>> = self.allocation_planner.allocated_ranges().collect();
        allocated.sort_by_key(|r| r.start);
        let mut cursor = range.start;
        let mut largest = 0u64;
        for r in &allocated {
            if r.start > cursor {
                largest = largest.max(r.start - cursor);
            }
            cursor = cursor.max(r.end);
        }
        if range.end > cursor {
            largest = largest.max(range.end - cursor);
        }
        (self.allocation_planner.total_available(), largest)
    }

    /// Reserve a byte range for an upcoming upload without exceeding `max_buffer_size`.
    pub fn try_allocate(&mut self, data_size: u64) -> Option<Range<BufferAddress>> {
        debug_assert!(data_size.is_multiple_of(COPY_BUFFER_ALIGNMENT));
        if data_size == 0 {
            return Some(0..0);
        }
        if let Ok(buffer_slice) = self.allocation_planner.allocate_range(data_size) {
            return Some(buffer_slice);
        }

        let buffer_size = self.allocation_planner.initial_range();
        let current = buffer_size.end - buffer_size.start;
        let needed = current.checked_add(data_size)?;
        if needed > self.max_buffer_size {
            let (free_total, largest_free) = self.free_space_stats();
            tracing::warn!(
                "PersistentGpuBuffer '{}' 已达单缓冲上限: 容量 {:.1} MiB, 空闲合计 {:.1} MiB, 最大连续空闲 {:.1} MiB, 本次需要 {:.1} MiB (空闲合计 >= 需要 且最大连续 < 需要 说明是碎片化)",
                self.label,
                current as f64 / 1048576.0,
                free_total as f64 / 1048576.0,
                largest_free as f64 / 1048576.0,
                data_size as f64 / 1048576.0,
            );
            return None;
        }
        // 诊断：因找不到足够大的连续空闲块而被迫扩容时，记录空闲合计与最大连续块，用于判断是否由碎片化导致
        if current >= 64 * 1024 * 1024 {
            let (free_total, largest_free) = self.free_space_stats();
            tracing::info!(
                "PersistentGpuBuffer '{}' 扩容: 容量 {:.1} MiB, 已用 {:.1} MiB, 空闲合计 {:.1} MiB, 最大连续空闲 {:.1} MiB, 本次需要 {:.1} MiB{}",
                self.label,
                current as f64 / 1048576.0,
                (current - free_total) as f64 / 1048576.0,
                free_total as f64 / 1048576.0,
                largest_free as f64 / 1048576.0,
                data_size as f64 / 1048576.0,
                if free_total >= data_size { " [碎片化: 空闲合计足够但无连续块]" } else { "" },
            );
        }
        let grow_step = if current >= 256 * 1024 * 1024 {
            (current / 4).min(48 * 1024 * 1024)
        } else {
            (current / 2).min(64 * 1024 * 1024)
        }
        .max(data_size)
        .max(16 * 1024 * 1024);
        let mut new_end = current.saturating_add(grow_step);
        new_end = (new_end.saturating_add(COPY_BUFFER_ALIGNMENT - 1)) & !(COPY_BUFFER_ALIGNMENT - 1);
        if new_end > self.max_buffer_size {
            new_end = self.max_buffer_size;
        }
        self.allocation_planner.grow_to(new_end);
        self.allocation_planner.allocate_range(data_size).ok()
    }

    /// Push data targeting a previously reserved slice.
    pub fn push_allocated(&mut self, data: T, metadata: T::Metadata, buffer_slice: Range<BufferAddress>) {
        if buffer_slice.is_empty() {
            return;
        }
        self.write_queue.push((data, metadata, buffer_slice));
    }

    /// Try queueing an item to be added to the buffer, returning `None` if `max_buffer_size` would be exceeded.
    pub fn try_queue_write(&mut self, data: T, metadata: T::Metadata) -> Option<Range<BufferAddress>> {
        let data_size = data.size_in_bytes() as u64;
        let buffer_slice = self.try_allocate(data_size)?;
        self.push_allocated(data, metadata, buffer_slice.clone());
        Some(buffer_slice)
    }

    /// Queue an item of type T to be added to the buffer, returning the byte range within the buffer that it will be located at.
    pub fn queue_write(&mut self, data: T, metadata: T::Metadata) -> Range<BufferAddress> {
        self.try_queue_write(data, metadata)
            .expect("PersistentGpuBuffer capacity exceeded max_buffer_size")
    }

    /// Returns true if the planned allocation range exceeds the current GPU buffer size.
    pub fn needs_expand(&self) -> bool {
        self.allocation_planner.initial_range().end > self.buffer.size()
    }

    /// Returns the total byte capacity currently planned by the range allocator.
    pub fn capacity_bytes(&self) -> u64 {
        let r = self.allocation_planner.initial_range();
        r.end - r.start
    }

    /// Expand this buffer independently if needed so old GPU buffers are freed before expanding others.
    pub fn expand_if_needed(&mut self, render_device: &RenderDevice, render_queue: &RenderQueue) {
        if self.needs_expand() {
            self.expand_buffer(render_device, render_queue);
        }
    }

    /// Record a buffer resize and old-data copy onto `encoder` when needed.
    pub fn record_expand(&mut self, render_device: &RenderDevice, encoder: &mut CommandEncoder) {
        if !self.needs_expand() {
            return;
        }
        let size = self.allocation_planner.initial_range();
        let new_size_bytes = size.end - size.start;
        if new_size_bytes >= 128 * 1024 * 1024 {
            // GPU 侧扩容需要新旧两份缓冲同时驻留，峰值约为 旧容量 + 新容量
            tracing::info!(
                "PersistentGpuBuffer '{}' GPU 扩容 {:.1} MiB -> {:.1} MiB (复制期间峰值约 {:.1} MiB)",
                self.label,
                self.buffer.size() as f64 / 1048576.0,
                new_size_bytes as f64 / 1048576.0,
                (self.buffer.size() + new_size_bytes) as f64 / 1048576.0,
            );
        }
        let new_buffer = render_device.create_buffer(&BufferDescriptor {
            label: Some(self.label),
            size: size.end - size.start,
            usage: BufferUsages::STORAGE | BufferUsages::COPY_DST | BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        if self.buffer.size() > 0 {
            encoder.copy_buffer_to_buffer(&self.buffer, 0, &new_buffer, 0, self.buffer.size());
        }
        self.buffer = new_buffer;
    }

    /// Flush all queued CPU->GPU writes after any pending buffer expansion.
    pub fn flush_writes(&mut self, render_queue: &RenderQueue) {
        let queue_count = self.write_queue.len();

        for (data, metadata, buffer_slice) in self.write_queue.drain(..) {
            let Some(buffer_slice_size) = NonZero::<u64>::new(buffer_slice.end - buffer_slice.start)
            else {
                continue;
            };
            let Some(mut buffer_view) =
                render_queue.write_buffer_with(&self.buffer, buffer_slice.start, buffer_slice_size)
            else {
                error!(
                    "PersistentGpuBuffer '{}' write_buffer_with failed (device lost or invalid buffer)",
                    self.label
                );
                return;
            };
            data.write_bytes_le(metadata, buffer_view.slice(..), buffer_slice.start);
        }

        let queue_saturation = queue_count as f32 / self.write_queue.capacity() as f32;
        if queue_saturation < 0.3 {
            self.write_queue = Vec::new();
        }
    }

    /// Upload all pending data to the GPU buffer.
    pub fn perform_writes(&mut self, render_queue: &RenderQueue, render_device: &RenderDevice) {
        self.expand_if_needed(render_device, render_queue);
        self.flush_writes(render_queue);
    }

    /// Mark a section of the GPU buffer as no longer needed.
    pub fn mark_slice_unused(&mut self, buffer_slice: Range<BufferAddress>) {
        if buffer_slice.is_empty() {
            return;
        }
        self.allocation_planner.free_range(buffer_slice);
    }

    pub fn binding(&self) -> BindingResource<'_> {
        self.buffer.as_entire_binding()
    }

    /// Expand the buffer by creating a new buffer and copying old data over.
    fn expand_buffer(&mut self, render_device: &RenderDevice, render_queue: &RenderQueue) {
        let mut command_encoder = render_device.create_command_encoder(&CommandEncoderDescriptor {
            label: Some("persistent_gpu_buffer_expand"),
        });
        self.record_expand(render_device, &mut command_encoder);
        render_queue.submit([command_encoder.finish()]);
    }
}

/// A trait representing data that can be written to a [`PersistentGpuBuffer`].
pub trait PersistentGpuBufferable {
    /// Additional metadata associated with each item, made available during `write_bytes_le`.
    type Metadata;

    /// The size in bytes of `self`. This will determine the size of the buffer passed into
    /// `write_bytes_le`.
    ///
    /// All data written must be in a multiple of `wgpu::COPY_BUFFER_ALIGNMENT` bytes. Failure to do so will
    /// result in a panic when using [`PersistentGpuBuffer`].
    fn size_in_bytes(&self) -> usize;

    /// Convert `self` + `metadata` into bytes (little-endian), and write to the provided buffer slice.
    /// Any bytes not written to in the slice will be zeroed out when uploaded to the GPU.
    fn write_bytes_le(
        &self,
        metadata: Self::Metadata,
        buffer_slice: WriteOnly<[u8]>,
        buffer_offset: BufferAddress,
    );
}
