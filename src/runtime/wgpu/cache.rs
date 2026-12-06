//! Global client cache for WebGPU runtime

use super::client::WgpuClient;
use super::device::WgpuDevice;
use std::collections::HashMap;
#[cfg(feature = "wgpu-raw-interop")]
use std::collections::hash_map::Entry;
#[cfg(feature = "wgpu-raw-interop")]
use std::sync::Arc;
#[cfg(feature = "wgpu-raw-interop")]
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Mutex, OnceLock};

/// Global client cache: device index -> cached WgpuClient
///
/// This caches WgpuClient instances per device to avoid creating new
/// WebGPU devices and queues on every operation.
static CLIENT_CACHE: OnceLock<Mutex<HashMap<usize, WgpuClient>>> = OnceLock::new();

/// Return an already-cached `WgpuClient` for `device`, if initialized.
pub(super) fn get_cached_client(device: &WgpuDevice) -> Option<WgpuClient> {
    let cache = CLIENT_CACHE.get_or_init(|| Mutex::new(HashMap::new()));
    let cache_guard = cache.lock().unwrap_or_else(|e| e.into_inner());
    cache_guard.get(&device.index).cloned()
}

/// Insert `client` into the cache if vacant, returning the canonical cached client.
pub(super) fn insert_or_get_client(client: WgpuClient) -> WgpuClient {
    let cache = CLIENT_CACHE.get_or_init(|| Mutex::new(HashMap::new()));
    let mut cache_guard = cache.lock().unwrap_or_else(|e| e.into_inner());
    cache_guard
        .entry(client.device_id.index)
        .or_insert(client)
        .clone()
}

/// Get or create a cached WgpuClient for a device.
///
/// This ensures only one `wgpu::Device` exists per device index. All
/// `WgpuClient` instances for the same index share the same underlying
/// device, queue, and buffer storage. This is critical because wgpu
/// buffers belong to the device that created them and cannot be used
/// in bind groups on a different device.
pub(super) fn get_or_create_client(
    device: &WgpuDevice,
) -> Result<WgpuClient, super::device::WgpuError> {
    let cache = CLIENT_CACHE.get_or_init(|| Mutex::new(HashMap::new()));
    #[cfg(not(target_arch = "wasm32"))]
    let mut cache_guard = cache.lock().unwrap_or_else(|e| e.into_inner());
    #[cfg(target_arch = "wasm32")]
    let cache_guard = cache.lock().unwrap_or_else(|e| e.into_inner());

    if let Some(client) = cache_guard.get(&device.index) {
        return Ok(client.clone());
    }

    #[cfg(not(target_arch = "wasm32"))]
    {
        // Create new client via uncached path and cache it
        let client = WgpuClient::new_uncached(device.clone())?;
        cache_guard.insert(device.index, client.clone());
        Ok(client)
    }

    #[cfg(target_arch = "wasm32")]
    {
        Err(super::device::WgpuError::DeviceError(
            "WgpuClient must be initialized with WgpuClient::new_async(device).await on wasm32 \
             before allocating tensors or dispatching operations"
                .into(),
        ))
    }
}

/// Cache `client` under its device index, unless the index already has one.
///
/// The check and the insert happen under one lock, so a concurrent
/// `get_or_create_client` for the index cannot build a second device.
///
/// # Errors
///
/// `WgpuError::IndexInUse` when the cache already holds the index.
#[cfg(feature = "wgpu-raw-interop")]
pub(super) fn install_client(client: WgpuClient) -> Result<WgpuClient, super::device::WgpuError> {
    let cache = CLIENT_CACHE.get_or_init(|| Mutex::new(HashMap::new()));
    let mut cache_guard = cache.lock().unwrap_or_else(|e| e.into_inner());

    let index = client.device_id.index;
    match cache_guard.entry(index) {
        Entry::Occupied(_) => Err(super::device::WgpuError::IndexInUse { index }),
        Entry::Vacant(slot) => {
            slot.insert(client.clone());
            Ok(client)
        }
    }
}

/// Starting device index for external `Arc<wgpu::Device>` clients so they
/// do not collide with physical adapter indices (`0, 1, ...`) or smaller
/// indices passed to [`WgpuClient::install`].
#[cfg(feature = "wgpu-raw-interop")]
const EXTERNAL_DEVICE_INDEX_BASE: usize = 1 << 28;

#[cfg(feature = "wgpu-raw-interop")]
static NEXT_EXTERNAL_INDEX: AtomicUsize = AtomicUsize::new(EXTERNAL_DEVICE_INDEX_BASE);

/// Register or reuse a cached [`WgpuClient`] over caller-owned `Arc` handles.
///
/// Assigning a unique key in `CLIENT_CACHE` ensures `Tensor` allocations,
/// copies, and deallocations routed through [`super::WgpuRuntime`] dispatch onto
/// the caller's external device and queue.
#[cfg(feature = "wgpu-raw-interop")]
pub(super) fn register_external_client<F>(
    device: Arc<wgpu::Device>,
    queue: Arc<wgpu::Queue>,
    expected_backend: Option<wgpu::Backend>,
    build_info: F,
) -> Result<WgpuClient, super::device::WgpuError>
where
    F: FnOnce(usize) -> Result<Arc<super::device::AdapterInfo>, super::device::WgpuError>,
{
    let cache = CLIENT_CACHE.get_or_init(|| Mutex::new(HashMap::new()));
    let mut cache_guard = cache.lock().unwrap_or_else(|e| e.into_inner());

    if let Some(existing) = cache_guard.values().find(|client| {
        Arc::ptr_eq(&client.wgpu_device, &device)
            && Arc::ptr_eq(&client.queue, &queue)
            && expected_backend.is_none_or(|backend| client.device_id.backend() == Some(backend))
    }) {
        return Ok(existing.clone());
    }

    let index = loop {
        let candidate = NEXT_EXTERNAL_INDEX.fetch_add(1, Ordering::Relaxed);
        if candidate >= EXTERNAL_DEVICE_INDEX_BASE && !cache_guard.contains_key(&candidate) {
            break candidate;
        }
    };

    let info = build_info(index)?;
    let client = WgpuClient::from_arc_parts(WgpuDevice::with_info(index, info), device, queue);
    cache_guard.insert(index, client.clone());
    Ok(client)
}
