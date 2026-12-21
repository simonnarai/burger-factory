//! Generalized multi-guest co-residency manager for `bf serve`.
//!
//! Tracks discovered auxiliary ("guest") models that can share GPU/UMA memory
//! alongside the primary LLM by dynamically borrowing (`lend_expert_memory`) and
//! returning (`restore_expert_memory`) offloaded expert pool capacity on a
//! per-guest basis.

use std::collections::{HashMap, HashSet};
use std::future::Future;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, RwLock};
use std::time::{Instant, SystemTime, UNIX_EPOCH};

use anyhow::{Result, anyhow};
use bf_metal::Device;
use bf_models::nemotron::{NemotronTranscribeRunner, is_nemotron_transcribe_dir};
use bf_server::{ModelLifecycleResponse, ModelStatusEntry};

use crate::GIB;

const GIB_U64: u64 = 1024 * 1024 * 1024;
const MIN_GUEST_HEADROOM_BYTES: u64 = 2 * GIB_U64;
const MAX_GUEST_HEADROOM_BYTES: u64 = 6 * GIB_U64;
const DEFAULT_NEMOTRON_CONTEXT_LENGTH: usize = 262_144;

/// Model-agnostic interface implemented by any co-resident guest runner.
pub trait CoresidentModel: Send + Sync {
    /// Model identifier (typically checkpoint directory basename).
    fn model_id(&self) -> &str;

    /// Engine classification exposed via `/v1/models/status` (e.g. `"audio_stt"`,
    /// `"audio_tts"`, `"embedding"`, `"reranker"`, `"vlm"`).
    fn engine_type(&self) -> &'static str;

    /// Live GPU/UMA memory currently occupied by the loaded guest model in bytes.
    fn memory_bytes(&self) -> u64;

    /// Maximum supported sequence/context length.
    fn context_length(&self) -> usize;

    /// Downcast hook for Nemotron STT inference endpoints.
    fn as_nemotron_stt(&self) -> Option<&NemotronTranscribeRunner> {
        None
    }
}

impl CoresidentModel for NemotronTranscribeRunner {
    fn model_id(&self) -> &str {
        NemotronTranscribeRunner::model_id(self)
    }

    fn engine_type(&self) -> &'static str {
        "audio_stt"
    }

    fn memory_bytes(&self) -> u64 {
        NemotronTranscribeRunner::memory_bytes(self)
    }

    fn context_length(&self) -> usize {
        NemotronTranscribeRunner::max_context_length(self)
    }

    fn as_nemotron_stt(&self) -> Option<&NemotronTranscribeRunner> {
        Some(self)
    }
}

/// Supported co-resident guest checkpoint families.
///
/// Adding future guest types (Whisper, TTS, embeddings, rerankers, secondary
/// LLMs) requires adding a variant here, a probe arm in [`probe_guest_kind`],
/// and a loader arm in [`load_guest_model`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GuestModelKind {
    NemotronTranscribe,
}

impl GuestModelKind {
    pub fn engine_type(self) -> &'static str {
        match self {
            Self::NemotronTranscribe => "audio_stt",
        }
    }

    pub fn default_context_length(self) -> usize {
        match self {
            Self::NemotronTranscribe => DEFAULT_NEMOTRON_CONTEXT_LENGTH,
        }
    }
}

/// Discovery metadata and memory lending budget for one co-resident guest model.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GuestModelDescriptor {
    pub id: String,
    pub path: PathBuf,
    pub kind: GuestModelKind,
    pub engine_type: &'static str,
    pub context_length: usize,
    pub disk_weight_bytes: u64,
    pub estimated_lend_bytes: u64,
}

/// Estimate how many bytes to borrow from the primary model before loading a
/// guest whose on-disk safetensors weigh `disk_weight_bytes`.
///
/// When `lend_override_bytes` is `Some`, it is used verbatim. Otherwise the
/// budget is `disk_weight_bytes + clamp(disk_weight_bytes / 4, 2 GiB, 6 GiB)`
/// rounded up to the next whole GiB.
pub fn estimate_guest_lend_bytes(
    disk_weight_bytes: u64,
    lend_override_bytes: Option<u64>,
) -> u64 {
    if let Some(override_bytes) = lend_override_bytes {
        return override_bytes;
    }
    let headroom =
        (disk_weight_bytes / 4).clamp(MIN_GUEST_HEADROOM_BYTES, MAX_GUEST_HEADROOM_BYTES);
    let total = disk_weight_bytes.saturating_add(headroom);
    total.div_ceil(GIB_U64).saturating_mul(GIB_U64)
}

/// Sum the sizes of top-level `*.safetensors` files (following symlinks) in `dir`.
fn safetensors_dir_bytes(dir: &Path) -> u64 {
    let Ok(entries) = std::fs::read_dir(dir) else {
        return 0;
    };
    let mut total = 0u64;
    for entry in entries.flatten() {
        let path = entry.path();
        if path.extension().and_then(|ext| ext.to_str()) != Some("safetensors") {
            continue;
        }
        if let Ok(meta) = std::fs::metadata(&path) {
            if meta.is_file() {
                total = total.saturating_add(meta.len());
            }
        }
    }
    total
}

fn probe_guest_kind(dir: &Path) -> Option<GuestModelKind> {
    if is_nemotron_transcribe_dir(dir) {
        return Some(GuestModelKind::NemotronTranscribe);
    }
    // Plug future guest model probes in here (Whisper, TTS, embeddings, reranker, ...).
    None
}

fn load_guest_model(desc: GuestModelDescriptor) -> Result<Arc<dyn CoresidentModel>> {
    match desc.kind {
        GuestModelKind::NemotronTranscribe => {
            let device =
                Arc::new(Device::system_default().map_err(|e| anyhow!("bf-metal error: {e}"))?);
            let runner = NemotronTranscribeRunner::load(&desc.path, device)?;
            Ok(Arc::new(runner))
        }
    }
}

/// Scan `models_dir` for all supported co-resident guest checkpoints, sorted by id.
pub fn discover_guest_models(
    models_dir: &Path,
    lend_override_bytes: Option<u64>,
) -> Vec<GuestModelDescriptor> {
    let Ok(entries) = std::fs::read_dir(models_dir) else {
        return Vec::new();
    };
    let mut found = Vec::new();
    for entry in entries.flatten() {
        let path = entry.path();
        if !path.is_dir() {
            continue;
        }
        let Some(kind) = probe_guest_kind(&path) else {
            continue;
        };
        let Some(id) = path
            .file_name()
            .and_then(|name| name.to_str())
            .filter(|name| !name.is_empty())
        else {
            continue;
        };
        let disk_weight_bytes = safetensors_dir_bytes(&path);
        let estimated_lend_bytes =
            estimate_guest_lend_bytes(disk_weight_bytes, lend_override_bytes);
        found.push(GuestModelDescriptor {
            id: id.to_string(),
            path,
            kind,
            engine_type: kind.engine_type(),
            context_length: kind.default_context_length(),
            disk_weight_bytes,
            estimated_lend_bytes,
        });
    }
    found.sort_by(|a, b| a.id.cmp(&b.id));
    found
}

/// Live state for one loaded co-resident guest model.
pub struct ActiveGuest {
    pub model: Arc<dyn CoresidentModel>,
    /// Per-guest read/write gate so unloading Guest A never blocks Guest B.
    pub use_lock: Arc<tokio::sync::RwLock<()>>,
    /// Exact expert-memory bytes borrowed from the primary model for this guest.
    pub lent_bytes: u64,
    pub active_requests: Arc<AtomicUsize>,
}

/// Snapshot-protected co-residency table mapping `model_id -> ActiveGuest`.
#[derive(Default)]
pub struct CoresidentState {
    pub active: HashMap<String, ActiveGuest>,
    pub loading: HashSet<String>,
}

/// Coordinates discovery, additive memory lending, concurrent serving, and
/// partial/full unloading across any number of simultaneous guest models.
pub struct CoresidentManager {
    descriptors: HashMap<String, GuestModelDescriptor>,
    ids: Vec<String>,
    created: u64,
    /// Serializes load/unload lifecycle transitions across guests so lending
    /// and restore operations never interleave against the primary model.
    load_lock: tokio::sync::Mutex<()>,
    state: RwLock<CoresidentState>,
}

/// Tuple returned by [`CoresidentManager::acquire_guest`].
pub type AcquiredGuest = (
    Arc<dyn CoresidentModel>,
    Arc<tokio::sync::RwLock<()>>,
    Arc<AtomicUsize>,
);

/// RAII guard decrementing a guest's in-flight request counter on drop.
pub struct GuestActiveGuard {
    counter: Arc<AtomicUsize>,
}

impl GuestActiveGuard {
    pub fn new(counter: Arc<AtomicUsize>) -> Self {
        counter.fetch_add(1, Ordering::SeqCst);
        Self { counter }
    }
}

impl Drop for GuestActiveGuard {
    fn drop(&mut self) {
        self.counter.fetch_sub(1, Ordering::SeqCst);
    }
}

struct LoadingGuard<'a> {
    manager: &'a CoresidentManager,
    model_id: String,
}

impl Drop for LoadingGuard<'_> {
    fn drop(&mut self) {
        if let Ok(mut st) = self.manager.state.write() {
            st.loading.remove(&self.model_id);
        }
    }
}

fn now_unix_secs() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

impl CoresidentManager {
    pub fn new(descriptors: Vec<GuestModelDescriptor>) -> Self {
        let mut map = HashMap::with_capacity(descriptors.len());
        let mut ids = Vec::with_capacity(descriptors.len());
        for desc in descriptors {
            let id = desc.id.clone();
            if map.insert(id.clone(), desc).is_none() {
                ids.push(id);
            }
        }
        ids.sort();
        Self {
            descriptors: map,
            ids,
            created: now_unix_secs(),
            load_lock: tokio::sync::Mutex::new(()),
            state: RwLock::new(CoresidentState::default()),
        }
    }

    pub fn created(&self) -> u64 {
        self.created
    }

    pub fn list_descriptors(&self) -> Vec<GuestModelDescriptor> {
        self.ids
            .iter()
            .filter_map(|id| self.descriptors.get(id).cloned())
            .collect()
    }

    pub fn descriptor(&self, model_id: &str) -> Option<&GuestModelDescriptor> {
        self.descriptors.get(model_id)
    }

    pub fn contains(&self, model_id: &str) -> bool {
        self.descriptors.contains_key(model_id)
    }

    /// Return the default STT model id when an audio request omits `model`:
    /// - If exactly one `"audio_stt"` model is discovered, return it.
    /// - Otherwise, if any `"audio_stt"` model is currently loaded, return the
    ///   first one in sorted id order.
    pub fn find_default_stt_id(&self) -> Option<String> {
        let stt_ids: Vec<&String> = self
            .ids
            .iter()
            .filter(|id| {
                self.descriptors
                    .get(id.as_str())
                    .is_some_and(|d| d.engine_type == "audio_stt")
            })
            .collect();
        if stt_ids.len() == 1 {
            return Some(stt_ids[0].clone());
        }
        let st = self.state.read().ok()?;
        let mut loaded_stt: Vec<&String> = stt_ids
            .into_iter()
            .filter(|id| st.active.contains_key(id.as_str()))
            .collect();
        loaded_stt.sort();
        loaded_stt.first().map(|id| (*id).clone())
    }

    pub fn status_entries(&self) -> Vec<ModelStatusEntry> {
        let st = self.state.read().ok();
        self.ids
            .iter()
            .filter_map(|id| {
                let desc = self.descriptors.get(id)?;
                let (loaded, is_loading, memory_gb, context_length, active_requests) = st
                    .as_ref()
                    .map(|s| {
                        let is_loading = s.loading.contains(id);
                        match s.active.get(id) {
                            Some(guest) => (
                                true,
                                is_loading,
                                guest.model.memory_bytes() as f64 / GIB,
                                guest.model.context_length(),
                                guest.active_requests.load(Ordering::SeqCst),
                            ),
                            None => (false, is_loading, 0.0, desc.context_length, 0),
                        }
                    })
                    .unwrap_or((false, false, 0.0, desc.context_length, 0));
                Some(ModelStatusEntry {
                    id: id.clone(),
                    loaded,
                    model_path: Some(desc.path.display().to_string()),
                    memory_gb,
                    residency: None,
                    context_length,
                    active_requests,
                    engine_type: Some(desc.engine_type.to_string()),
                    is_loading,
                    lent_gb: None,
                })
            })
            .collect()
    }

    pub fn loaded_model_ids(&self) -> Vec<String> {
        let Ok(st) = self.state.read() else {
            return Vec::new();
        };
        let mut loaded: Vec<String> = st.active.keys().cloned().collect();
        loaded.sort();
        loaded
    }

    pub fn active_requests(&self) -> usize {
        let Ok(st) = self.state.read() else {
            return 0;
        };
        st.active
            .values()
            .map(|guest| guest.active_requests.load(Ordering::SeqCst))
            .fold(0usize, usize::saturating_add)
    }

    pub fn loading_count(&self) -> usize {
        let Ok(st) = self.state.read() else {
            return 0;
        };
        st.loading.len()
    }

    pub fn loaded_memory_bytes(&self) -> u64 {
        let Ok(st) = self.state.read() else {
            return 0;
        };
        st.active
            .values()
            .map(|guest| guest.model.memory_bytes() as u64)
            .fold(0u64, u64::saturating_add)
    }

    /// Borrow a loaded guest handle without holding `load_lock` so requests to
    /// Guest B never contend with lifecycle transitions on Guest A.
    pub fn acquire_guest(&self, model_id: &str) -> Option<AcquiredGuest> {
        let st = self.state.read().ok()?;
        let guest = st.active.get(model_id)?;
        Some((
            Arc::clone(&guest.model),
            Arc::clone(&guest.use_lock),
            Arc::clone(&guest.active_requests),
        ))
    }

    /// Acquire a loaded guest for inference, auto-loading it on demand without
    /// racing concurrent unload calls.
    pub async fn acquire_or_load_guest<F, FFut, R, RFut>(
        &self,
        model_id: &str,
        lend_fn: F,
        restore_fn: R,
    ) -> Result<(
        Arc<dyn CoresidentModel>,
        tokio::sync::OwnedRwLockReadGuard<()>,
        GuestActiveGuard,
    )>
    where
        F: FnOnce(u64) -> FFut,
        FFut: Future<Output = Result<u64>>,
        R: FnOnce(u64) -> RFut,
        RFut: Future<Output = Result<u64>>,
    {
        // Fast path: guest is already loaded; never wait on `load_lock`.
        if let Some((model, use_lock, active_requests)) = self.acquire_guest(model_id) {
            let use_guard = use_lock.clone().read_owned().await;
            let still_same = self
                .state
                .read()
                .ok()
                .and_then(|st| {
                    st.active
                        .get(model_id)
                        .map(|cur| Arc::ptr_eq(&cur.use_lock, &use_lock))
                })
                .unwrap_or(false);
            if still_same {
                let active_guard = GuestActiveGuard::new(active_requests);
                return Ok((model, use_guard, active_guard));
            }
            drop(use_guard);
        }

        // Slow path: serialize load-if-missing + read-lock acquisition.
        let _load_guard = self.load_lock.lock().await;
        if self.acquire_guest(model_id).is_none() {
            let _ = self
                .load_guest_locked(model_id, load_guest_model, lend_fn, restore_fn)
                .await?;
        }
        let (model, use_lock, active_requests) = self
            .acquire_guest(model_id)
            .ok_or_else(|| anyhow!("Model not loaded: {model_id}"))?;
        let use_guard = use_lock.read_owned().await;
        let active_guard = GuestActiveGuard::new(active_requests);
        Ok((model, use_guard, active_guard))
    }

    /// Load a discovered guest model, borrowing `desc.estimated_lend_bytes`
    /// additively from the primary model and rolling back only the freed bytes
    /// on failure.
    pub async fn load_guest<F, FFut, R, RFut>(
        &self,
        model_id: &str,
        lend_fn: F,
        restore_fn: R,
    ) -> Result<ModelLifecycleResponse>
    where
        F: FnOnce(u64) -> FFut,
        FFut: Future<Output = Result<u64>>,
        R: FnOnce(u64) -> RFut,
        RFut: Future<Output = Result<u64>>,
    {
        let _load_guard = self.load_lock.lock().await;
        self.load_guest_locked(model_id, load_guest_model, lend_fn, restore_fn)
            .await
    }

    #[cfg(test)]
    async fn load_guest_with_loader<L, F, FFut, R, RFut>(
        &self,
        model_id: &str,
        loader: L,
        lend_fn: F,
        restore_fn: R,
    ) -> Result<ModelLifecycleResponse>
    where
        L: FnOnce(GuestModelDescriptor) -> Result<Arc<dyn CoresidentModel>> + Send + 'static,
        F: FnOnce(u64) -> FFut,
        FFut: Future<Output = Result<u64>>,
        R: FnOnce(u64) -> RFut,
        RFut: Future<Output = Result<u64>>,
    {
        let _load_guard = self.load_lock.lock().await;
        self.load_guest_locked(model_id, loader, lend_fn, restore_fn)
            .await
    }

    async fn load_guest_locked<L, F, FFut, R, RFut>(
        &self,
        model_id: &str,
        loader: L,
        lend_fn: F,
        restore_fn: R,
    ) -> Result<ModelLifecycleResponse>
    where
        L: FnOnce(GuestModelDescriptor) -> Result<Arc<dyn CoresidentModel>> + Send + 'static,
        F: FnOnce(u64) -> FFut,
        FFut: Future<Output = Result<u64>>,
        R: FnOnce(u64) -> RFut,
        RFut: Future<Output = Result<u64>>,
    {
        let desc = self
            .descriptors
            .get(model_id)
            .cloned()
            .ok_or_else(|| anyhow!("model not found: {model_id}"))?;

        let already_loaded = {
            let st = self
                .state
                .read()
                .map_err(|_| anyhow!("co-residency state lock poisoned"))?;
            st.active.contains_key(model_id)
        };
        if already_loaded {
            return Ok(ModelLifecycleResponse {
                status: "loaded".to_string(),
                model_id: model_id.to_string(),
                message: format!("Already loaded: {model_id}"),
            });
        }

        {
            let mut st = self
                .state
                .write()
                .map_err(|_| anyhow!("co-residency state lock poisoned"))?;
            st.loading.insert(model_id.to_string());
        }
        let _loading_guard = LoadingGuard {
            manager: self,
            model_id: model_id.to_string(),
        };

        let freed = if desc.estimated_lend_bytes > 0 {
            let freed = lend_fn(desc.estimated_lend_bytes).await?;
            eprintln!(
                "[serve] lent {:.2} GiB from primary model for guest {model_id} (engine={}, target={:.2} GiB)",
                freed as f64 / GIB,
                desc.engine_type,
                desc.estimated_lend_bytes as f64 / GIB,
            );
            freed
        } else {
            0
        };

        let load_started = Instant::now();
        let desc_for_loader = desc.clone();
        let load_res = tokio::task::spawn_blocking(move || loader(desc_for_loader))
            .await
            .map_err(|err| anyhow!("guest model loader task panicked for {model_id}: {err}"))
            .and_then(|res| res);

        let model = match load_res {
            Ok(model) => model,
            Err(err) => {
                if freed > 0 {
                    match restore_fn(freed).await {
                        Ok(restored) => {
                            eprintln!(
                                "[serve] restored {:.2} GiB to primary model after guest {model_id} load failure",
                                restored as f64 / GIB,
                            );
                        }
                        Err(restore_err) => {
                            eprintln!(
                                "[serve] warning: failed to restore {:.2} GiB to primary model after guest {model_id} load failure: {restore_err}",
                                freed as f64 / GIB,
                            );
                        }
                    }
                }
                return Err(err);
            }
        };

        let memory_gb = model.memory_bytes() as f64 / GIB;
        eprintln!(
            "[serve] loaded guest model {model_id} (engine={}, {memory_gb:.2} GiB, lent={:.2} GiB) in {:.2} s",
            model.engine_type(),
            freed as f64 / GIB,
            load_started.elapsed().as_secs_f64(),
        );
        {
            let mut st = self
                .state
                .write()
                .map_err(|_| anyhow!("co-residency state lock poisoned"))?;
            st.loading.remove(model_id);
            st.active.insert(
                model_id.to_string(),
                ActiveGuest {
                    model,
                    use_lock: Arc::new(tokio::sync::RwLock::new(())),
                    lent_bytes: freed,
                    active_requests: Arc::new(AtomicUsize::new(0)),
                },
            );
        }

        Ok(ModelLifecycleResponse {
            status: "loaded".to_string(),
            model_id: model_id.to_string(),
            message: format!("Loaded {model_id}"),
        })
    }

    /// Unload a single guest model: drains its own in-flight requests, drops
    /// its `Arc<dyn CoresidentModel>` so GPU buffers release before restoring,
    /// then restores only that guest's lent bytes (or `u64::MAX` when no
    /// guests remain or no remaining guest holds lent memory).
    pub async fn unload_guest<R, RFut>(
        &self,
        model_id: &str,
        restore_fn: R,
    ) -> Result<ModelLifecycleResponse>
    where
        R: FnOnce(u64) -> RFut,
        RFut: Future<Output = Result<u64>>,
    {
        let _load_guard = self.load_lock.lock().await;
        let use_lock = {
            let st = self
                .state
                .read()
                .map_err(|_| anyhow!("co-residency state lock poisoned"))?;
            st.active
                .get(model_id)
                .map(|g| Arc::clone(&g.use_lock))
                .ok_or_else(|| anyhow!("Model not loaded: {model_id}"))?
        };

        // Drain only this guest's in-flight requests and drop its model handle
        // so Metal buffers purge/release before the primary model grows back.
        let (removed, remaining_guests, remaining_lent_bytes) = {
            let _use_guard = use_lock.write().await;
            let mut st = self
                .state
                .write()
                .map_err(|_| anyhow!("co-residency state lock poisoned"))?;
            let removed = st
                .active
                .remove(model_id)
                .ok_or_else(|| anyhow!("Model not loaded: {model_id}"))?;
            let remaining_guests = st.active.len();
            let remaining_lent_bytes = st
                .active
                .values()
                .map(|g| g.lent_bytes)
                .fold(0u64, u64::saturating_add);
            (removed, remaining_guests, remaining_lent_bytes)
        };
        let lent_bytes = removed.lent_bytes;
        drop(removed);

        if lent_bytes > 0 {
            let restore_target = if remaining_guests == 0 || remaining_lent_bytes == 0 {
                u64::MAX
            } else {
                lent_bytes
            };
            let restored = restore_fn(restore_target).await?;
            eprintln!(
                "[serve] unloaded guest model {model_id}; restored {:.2} GiB to primary model (remaining_guests={remaining_guests})",
                restored as f64 / GIB,
            );
        } else {
            eprintln!(
                "[serve] unloaded guest model {model_id} (remaining_guests={remaining_guests})"
            );
        }

        Ok(ModelLifecycleResponse {
            status: "ok".to_string(),
            model_id: model_id.to_string(),
            message: format!("Unloaded {model_id}"),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use anyhow::bail;
    use std::sync::Mutex;
    use std::sync::atomic::AtomicBool;

    struct MockGuest {
        id: String,
        engine_type: &'static str,
        memory_bytes: u64,
        context_length: usize,
        dropped_flag: Arc<AtomicBool>,
    }

    impl Drop for MockGuest {
        fn drop(&mut self) {
            self.dropped_flag.store(true, Ordering::SeqCst);
        }
    }

    impl CoresidentModel for MockGuest {
        fn model_id(&self) -> &str {
            &self.id
        }

        fn engine_type(&self) -> &'static str {
            self.engine_type
        }

        fn memory_bytes(&self) -> u64 {
            self.memory_bytes
        }

        fn context_length(&self) -> usize {
            self.context_length
        }
    }

    fn mock_descriptor(
        id: &str,
        engine_type: &'static str,
        estimated_lend_bytes: u64,
    ) -> GuestModelDescriptor {
        GuestModelDescriptor {
            id: id.to_string(),
            path: PathBuf::from(format!("/models/{id}")),
            kind: GuestModelKind::NemotronTranscribe,
            engine_type,
            context_length: 65_536,
            disk_weight_bytes: estimated_lend_bytes,
            estimated_lend_bytes,
        }
    }

    #[test]
    fn estimate_guest_lend_bytes_scales_with_model_size_and_respects_override() {
        // 1.7 GiB small model (e.g. Whisper): 1.7 + clamp(0.425, 2, 6) = 3.7 -> 4 GiB.
        let small = (1.7 * GIB).round() as u64;
        assert_eq!(estimate_guest_lend_bytes(small, None), 4 * GIB_U64);

        // 4.0 GiB embedding model: 4.0 + clamp(1.0, 2, 6) = 6.0 -> 6 GiB.
        assert_eq!(estimate_guest_lend_bytes(4 * GIB_U64, None), 6 * GIB_U64);

        // 20.09 GiB Nemotron: 20.09 + 5.0225 = 25.1125 -> 26 GiB.
        let nemotron = (20.09 * GIB).round() as u64;
        assert_eq!(estimate_guest_lend_bytes(nemotron, None), 26 * GIB_U64);

        // 40.0 GiB large model: headroom clamped at 6 GiB -> 46 GiB.
        assert_eq!(estimate_guest_lend_bytes(40 * GIB_U64, None), 46 * GIB_U64);

        // 0-byte model: lower headroom clamp is 2 GiB.
        assert_eq!(estimate_guest_lend_bytes(0, None), 2 * GIB_U64);

        // Explicit overrides always win verbatim (including 0).
        assert_eq!(
            estimate_guest_lend_bytes(nemotron, Some(12 * GIB_U64)),
            12 * GIB_U64
        );
        assert_eq!(estimate_guest_lend_bytes(nemotron, Some(0)), 0);
    }

    #[test]
    fn discover_guest_models_detects_nemotron_and_sizes_safetensors() {
        let root = std::env::temp_dir().join(format!(
            "bf_discover_guests_{}_{}",
            std::process::id(),
            now_unix_secs()
        ));
        let nemotron_dir = root.join("NVIDIA-Nemotron-3.5-Transcribe-30B-A4B-NVFP4");
        let llm_dir = root.join("DeepSeek-V4.1-Flash");
        std::fs::create_dir_all(&nemotron_dir).unwrap();
        std::fs::create_dir_all(&llm_dir).unwrap();
        std::fs::write(
            nemotron_dir.join("config.json"),
            r#"{"model_type":"nemotron_transcribe"}"#,
        )
        .unwrap();
        std::fs::write(nemotron_dir.join("model-00001.safetensors"), vec![0u8; 4096]).unwrap();
        std::fs::write(nemotron_dir.join("README.md"), "ignored").unwrap();
        std::fs::write(
            llm_dir.join("config.json"),
            r#"{"model_type":"deepseek_v4"}"#,
        )
        .unwrap();

        let found = discover_guest_models(&root, None);
        assert_eq!(found.len(), 1);
        assert_eq!(found[0].id, "NVIDIA-Nemotron-3.5-Transcribe-30B-A4B-NVFP4");
        assert_eq!(found[0].engine_type, "audio_stt");
        assert_eq!(found[0].disk_weight_bytes, 4096);
        assert_eq!(found[0].estimated_lend_bytes, 3 * GIB_U64);

        let overridden = discover_guest_models(&root, Some(15 * GIB_U64));
        assert_eq!(overridden[0].estimated_lend_bytes, 15 * GIB_U64);
        let _ = std::fs::remove_dir_all(&root);
    }

    #[tokio::test]
    async fn multi_guest_load_and_partial_unload_accounting() {
        let manager = CoresidentManager::new(vec![
            mock_descriptor("guest-a", "audio_stt", 10 * GIB_U64),
            mock_descriptor("guest-b", "embedding", 4 * GIB_U64),
            mock_descriptor("guest-c", "reranker", 7 * GIB_U64),
        ]);
        let lend_calls: Arc<Mutex<Vec<u64>>> = Arc::new(Mutex::new(Vec::new()));
        let restore_calls: Arc<Mutex<Vec<u64>>> = Arc::new(Mutex::new(Vec::new()));
        let drop_a = Arc::new(AtomicBool::new(false));
        let drop_b = Arc::new(AtomicBool::new(false));

        // Load Guest A (10 GiB).
        let drop_a_clone = Arc::clone(&drop_a);
        let lend_log = Arc::clone(&lend_calls);
        let restore_log = Arc::clone(&restore_calls);
        let resp_a = manager
            .load_guest_with_loader(
                "guest-a",
                move |desc| {
                    Ok(Arc::new(MockGuest {
                        id: desc.id,
                        engine_type: desc.engine_type,
                        memory_bytes: 8 * GIB_U64,
                        context_length: 131_072,
                        dropped_flag: drop_a_clone,
                    }))
                },
                |bytes| {
                    lend_log.lock().unwrap().push(bytes);
                    async move { Ok(bytes) }
                },
                |bytes| {
                    restore_log.lock().unwrap().push(bytes);
                    async move { Ok(bytes) }
                },
            )
            .await
            .unwrap();
        assert_eq!(resp_a.status, "loaded");

        // Load Guest B (4 GiB) simultaneously.
        let drop_b_clone = Arc::clone(&drop_b);
        let lend_log = Arc::clone(&lend_calls);
        let restore_log = Arc::clone(&restore_calls);
        let resp_b = manager
            .load_guest_with_loader(
                "guest-b",
                move |desc| {
                    Ok(Arc::new(MockGuest {
                        id: desc.id,
                        engine_type: desc.engine_type,
                        memory_bytes: 3 * GIB_U64,
                        context_length: 8_192,
                        dropped_flag: drop_b_clone,
                    }))
                },
                |bytes| {
                    lend_log.lock().unwrap().push(bytes);
                    async move { Ok(bytes) }
                },
                |bytes| {
                    restore_log.lock().unwrap().push(bytes);
                    async move { Ok(bytes) }
                },
            )
            .await
            .unwrap();
        assert_eq!(resp_b.status, "loaded");
        assert_eq!(manager.loaded_model_ids(), vec!["guest-a", "guest-b"]);
        assert_eq!(*lend_calls.lock().unwrap(), vec![10 * GIB_U64, 4 * GIB_U64]);

        // Status reflects both active guests independently.
        let entries = manager.status_entries();
        assert_eq!(entries.len(), 3);
        assert!(entries[0].loaded);
        assert_eq!(entries[0].engine_type.as_deref(), Some("audio_stt"));
        assert_eq!(entries[0].context_length, 131_072);
        assert!(entries[1].loaded);
        assert_eq!(entries[1].engine_type.as_deref(), Some("embedding"));
        assert_eq!(entries[1].context_length, 8_192);
        assert!(!entries[2].loaded);
        assert_eq!(entries[2].engine_type.as_deref(), Some("reranker"));

        // Failed load of Guest C while A and B are active rolls back only C's lent bytes (7 GiB).
        let lend_log = Arc::clone(&lend_calls);
        let restore_log = Arc::clone(&restore_calls);
        let err = manager
            .load_guest_with_loader(
                "guest-c",
                |_desc| bail!("simulated load error"),
                |bytes| {
                    lend_log.lock().unwrap().push(bytes);
                    async move { Ok(bytes) }
                },
                |bytes| {
                    restore_log.lock().unwrap().push(bytes);
                    async move { Ok(bytes) }
                },
            )
            .await
            .unwrap_err();
        assert!(err.to_string().contains("simulated load error"));
        assert_eq!(
            *lend_calls.lock().unwrap(),
            vec![10 * GIB_U64, 4 * GIB_U64, 7 * GIB_U64]
        );
        assert_eq!(*restore_calls.lock().unwrap(), vec![7 * GIB_U64]);
        assert_eq!(manager.loaded_model_ids(), vec!["guest-a", "guest-b"]);
        assert!(!manager.status_entries()[2].is_loading);

        // Hold an in-flight read guard on Guest B while unloading Guest A:
        // unloading Guest A must succeed without blocking on Guest B and must
        // drop Guest A's model before calling restore_fn(10 GiB).
        let (_, use_lock_b, active_b) = manager.acquire_guest("guest-b").unwrap();
        let _b_read_guard = use_lock_b.read().await;
        let _b_active_guard = GuestActiveGuard::new(active_b);
        assert_eq!(manager.active_requests(), 1);

        let restore_log = Arc::clone(&restore_calls);
        let drop_a_check = Arc::clone(&drop_a);
        let mut a_dropped_before_restore = false;
        let unload_a = manager
            .unload_guest("guest-a", |bytes| {
                a_dropped_before_restore = drop_a_check.load(Ordering::SeqCst);
                restore_log.lock().unwrap().push(bytes);
                async move { Ok(bytes) }
            })
            .await
            .unwrap();
        assert_eq!(unload_a.status, "ok");
        assert!(a_dropped_before_restore);
        assert_eq!(
            *restore_calls.lock().unwrap(),
            vec![7 * GIB_U64, 10 * GIB_U64]
        );
        assert_eq!(manager.loaded_model_ids(), vec!["guest-b"]);
        drop(_b_active_guard);
        drop(_b_read_guard);

        // Unloading the last remaining guest (Guest B) drops it first and triggers u64::MAX restore.
        let restore_log = Arc::clone(&restore_calls);
        let drop_b_check = Arc::clone(&drop_b);
        let mut b_dropped_before_restore = false;
        let unload_b = manager
            .unload_guest("guest-b", |bytes| {
                b_dropped_before_restore = drop_b_check.load(Ordering::SeqCst);
                restore_log.lock().unwrap().push(bytes);
                async move { Ok(bytes) }
            })
            .await
            .unwrap();
        assert_eq!(unload_b.status, "ok");
        assert!(b_dropped_before_restore);
        assert_eq!(
            *restore_calls.lock().unwrap(),
            vec![7 * GIB_U64, 10 * GIB_U64, u64::MAX]
        );
        assert!(manager.loaded_model_ids().is_empty());
        assert_eq!(manager.active_requests(), 0);
    }
}
