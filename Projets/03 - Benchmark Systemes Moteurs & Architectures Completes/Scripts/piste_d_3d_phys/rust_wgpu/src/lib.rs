use std::env;
use wgpu;

pub struct GpuCtx {
    pub adapter_name: String,
    pub device: wgpu::Device,
    pub queue: wgpu::Queue,
    pub has_timestamps: bool,
    pub timestamp_period_ns: f32,
}

impl GpuCtx {
    pub fn init() -> Self {
        let pref = env::var("LAB03_WGPU_ADAPTER").unwrap_or_default();
        Self::init_for_query(&pref).expect("Aucun adaptateur Vulkan/DX12 trouve")
    }

    pub fn init_for_query(query: &str) -> Option<Self> {
        pollster::block_on(Self::init_async(query))
    }

    async fn init_async(query: &str) -> Option<Self> {
        let backends = wgpu::Backends::VULKAN | wgpu::Backends::DX12;
        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor {
            backends,
            ..wgpu::InstanceDescriptor::new_without_display_handle()
        });

        let pref = query.to_lowercase();
        let adapters = instance.enumerate_adapters(wgpu::Backends::VULKAN).await;
        let adapter = if !pref.is_empty() {
            adapters
                .into_iter()
                .find(|a| a.get_info().name.to_lowercase().contains(&pref))?
        } else {
            match adapters
                .into_iter()
                .find(|a| a.get_info().device_type == wgpu::DeviceType::DiscreteGpu)
            {
                Some(a) => a,
                None => instance
                    .request_adapter(&wgpu::RequestAdapterOptions {
                        power_preference: wgpu::PowerPreference::HighPerformance,
                        compatible_surface: None,
                        force_fallback_adapter: false,
                        ..Default::default()
                    })
                    .await
                    .ok()?,
            }
        };

        let info = adapter.get_info();
        let adapter_name = format!("{} ({:?})", info.name, info.backend);
        let mut features = wgpu::Features::empty();
        let has_timestamps = adapter.features().contains(wgpu::Features::TIMESTAMP_QUERY);
        if has_timestamps {
            features |= wgpu::Features::TIMESTAMP_QUERY;
        }
        if adapter.features().contains(wgpu::Features::INDIRECT_FIRST_INSTANCE) {
            features |= wgpu::Features::INDIRECT_FIRST_INSTANCE;
        }

        let mut limits = wgpu::Limits::default();
        let alim = adapter.limits();
        limits.max_buffer_size = alim.max_buffer_size;
        limits.max_storage_buffer_binding_size = alim.max_storage_buffer_binding_size;
        limits.max_storage_buffers_per_shader_stage = alim.max_storage_buffers_per_shader_stage.min(16);
        limits.max_compute_workgroup_storage_size = alim.max_compute_workgroup_storage_size;
        limits.max_compute_invocations_per_workgroup = alim.max_compute_invocations_per_workgroup;
        limits.max_compute_workgroups_per_dimension = alim.max_compute_workgroups_per_dimension;

        let (device, queue) = adapter
            .request_device(&wgpu::DeviceDescriptor {
                label: Some("lab03_wgpu_device"),
                required_features: features,
                required_limits: limits,
                ..Default::default()
            })
            .await
            .ok()?;

        let timestamp_period_ns = queue.get_timestamp_period();
        Some(Self {
            adapter_name,
            device,
            queue,
            has_timestamps,
            timestamp_period_ns,
        })
    }

    pub fn read_buffer<T: bytemuck::Pod>(&self, buf: &wgpu::Buffer, count: usize) -> Vec<T> {
        let slice = buf.slice(..);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |res| {
            let _ = tx.send(res);
        });
        let _ = self.device.poll(wgpu::PollType::wait_indefinitely());
        rx.recv().unwrap().expect("map_async failed");
        let data = slice.get_mapped_range().unwrap();
        let out: Vec<T> = bytemuck::cast_slice(&data)[..count].to_vec();
        drop(data);
        buf.unmap();
        out
    }
}
