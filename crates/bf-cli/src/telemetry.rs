//! Real-time, non-blocking inference telemetry for `/health`, `/api/status`,
//! and `/admin/api/activity`.
//!
//! Updated directly from `bf-engine` lifecycle hooks on the worker thread using
//! a short-held `RwLock` (never held across Metal/GPU work), so HTTP telemetry
//! endpoints always answer in sub-millisecond time even during long prefills.

use std::collections::HashMap;
use std::sync::RwLock;
use std::time::Instant;

use bf_engine::{EngineTelemetrySink, GenerationStats, RequestId};
use bf_server::{
    ActiveModelsActivity, GeneratingRequestActivity, ModelActivity, PrefillingRequestActivity,
    ServerActivity, WaitingRequestActivity,
};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum RequestPhase {
    Waiting,
    Prefilling,
    Generating,
}

#[derive(Debug, Clone)]
struct ActiveRequestTelemetry {
    phase: RequestPhase,
    prompt_tokens: usize,
    cached_tokens: usize,
    max_tokens: usize,
    processed_tokens: usize,
    new_tokens_done: usize,
    prefill_secs: f64,
    prefill_speed: f64,
    prefill_recorded: bool,
    generated_tokens: usize,
    decode_secs: f64,
    decode_speed: f64,
    phase_started_at: Instant,
}

/// Snapshot of cumulative session telemetry surfaced on `GET /api/status`.
#[derive(Debug, Clone, Default, PartialEq)]
pub(crate) struct SessionTelemetrySummary {
    pub avg_generation_tps: Option<f64>,
    pub avg_prefill_tps: Option<f64>,
    pub last_generation_tps: Option<f64>,
    pub last_prefill_tps: Option<f64>,
    pub total_requests: u64,
    pub total_prompt_tokens: u64,
    pub total_cached_tokens: u64,
    pub total_new_prompt_tokens: u64,
    pub total_completion_tokens: u64,
    pub prefix_cache_hit_rate: Option<f64>,
    pub spec_tok_per_cycle: Option<f64>,
    pub spec_accept_rate: Option<f64>,
}

#[derive(Debug, Default)]
struct TelemetryInner {
    active: HashMap<RequestId, ActiveRequestTelemetry>,
    waiting_order: Vec<RequestId>,
    total_requests: u64,
    total_prompt_tokens: u64,
    total_cached_tokens: u64,
    total_new_prompt_tokens: u64,
    total_prefill_secs: f64,
    total_completion_tokens: u64,
    total_decode_tokens: u64,
    total_decode_secs: f64,
    last_prefill_tps: Option<f64>,
    last_generation_tps: Option<f64>,
    total_spec_steps: u64,
    total_spec_completion_tokens: u64,
    total_spec_drafted: u64,
    total_spec_accepted: u64,
}

fn round2(value: f64) -> f64 {
    (value * 100.0).round() / 100.0
}

fn round4(value: f64) -> f64 {
    (value * 10_000.0).round() / 10_000.0
}

/// Thread-safe telemetry collector implementing [`EngineTelemetrySink`].
#[derive(Debug, Default)]
pub(crate) struct LiveTelemetry {
    inner: RwLock<TelemetryInner>,
}

impl LiveTelemetry {
    pub(crate) fn new() -> Self {
        Self::default()
    }

    /// Remove all in-flight request entries (e.g. on primary model unload).
    pub(crate) fn clear_in_flight(&self) {
        if let Ok(mut st) = self.inner.write() {
            st.active.clear();
            st.waiting_order.clear();
        }
    }

    /// Snapshot cumulative since-boot telemetry counters for `GET /api/status`.
    pub(crate) fn session_summary(&self) -> SessionTelemetrySummary {
        let Ok(st) = self.inner.read() else {
            return SessionTelemetrySummary::default();
        };
        let avg_generation_tps = if st.total_decode_tokens > 0 && st.total_decode_secs > 0.0 {
            Some(round2(st.total_decode_tokens as f64 / st.total_decode_secs))
        } else {
            None
        };
        let avg_prefill_tps = if st.total_new_prompt_tokens > 0 && st.total_prefill_secs > 0.0 {
            Some(round2(
                st.total_new_prompt_tokens as f64 / st.total_prefill_secs,
            ))
        } else {
            None
        };
        let prefix_cache_hit_rate = if st.total_prompt_tokens > 0 {
            Some(round4(
                st.total_cached_tokens as f64 / st.total_prompt_tokens as f64,
            ))
        } else {
            None
        };
        let spec_tok_per_cycle = if st.total_spec_steps > 0 {
            Some(round2(
                st.total_spec_completion_tokens as f64 / st.total_spec_steps as f64,
            ))
        } else {
            None
        };
        let spec_accept_rate = if st.total_spec_drafted > 0 {
            Some(round4(
                st.total_spec_accepted as f64 / st.total_spec_drafted as f64,
            ))
        } else {
            None
        };
        SessionTelemetrySummary {
            avg_generation_tps,
            avg_prefill_tps,
            last_generation_tps: st.last_generation_tps.map(round2),
            last_prefill_tps: st.last_prefill_tps.map(round2),
            total_requests: st.total_requests,
            total_prompt_tokens: st.total_prompt_tokens,
            total_cached_tokens: st.total_cached_tokens,
            total_new_prompt_tokens: st.total_new_prompt_tokens,
            total_completion_tokens: st.total_completion_tokens,
            prefix_cache_hit_rate,
            spec_tok_per_cycle,
            spec_accept_rate,
        }
    }

    /// Snapshot live per-request activity for `GET /admin/api/activity`.
    pub(crate) fn activity_snapshot(
        &self,
        primary_model_id: &str,
        primary_loaded: bool,
        loaded_guest_ids: &[String],
    ) -> ServerActivity {
        let mut generating = Vec::new();
        let mut prefilling = Vec::new();
        let mut waiting = Vec::new();

        if let Ok(st) = self.inner.read() {
            let now = Instant::now();
            let mut entries: Vec<(RequestId, &ActiveRequestTelemetry)> =
                st.active.iter().map(|(&id, req)| (id, req)).collect();
            entries.sort_by_key(|(id, _)| *id);

            for (id, req) in entries {
                match req.phase {
                    RequestPhase::Generating => {
                        let elapsed = req
                            .decode_secs
                            .max(now.saturating_duration_since(req.phase_started_at).as_secs_f64());
                        generating.push(GeneratingRequestActivity {
                            request_id: id.to_string(),
                            generated_tokens: req.generated_tokens,
                            prompt_tokens: req.prompt_tokens,
                            cached_tokens: req.cached_tokens,
                            max_tokens: req.max_tokens,
                            elapsed_secs: round2(elapsed),
                            speed: round2(req.decode_speed),
                        });
                    }
                    RequestPhase::Prefilling => {
                        let elapsed = req
                            .prefill_secs
                            .max(now.saturating_duration_since(req.phase_started_at).as_secs_f64());
                        prefilling.push(PrefillingRequestActivity {
                            request_id: id.to_string(),
                            prompt_tokens: req.prompt_tokens,
                            cached_tokens: req.cached_tokens,
                            processed_tokens: req.processed_tokens,
                            total_tokens: req.prompt_tokens,
                            elapsed_secs: round2(elapsed),
                            speed: round2(req.prefill_speed),
                        });
                    }
                    RequestPhase::Waiting => {}
                }
            }

            for (idx, id) in st.waiting_order.iter().enumerate() {
                waiting.push(WaitingRequestActivity {
                    request_id: id.to_string(),
                    queue_position: idx + 1,
                });
            }
        }

        let mut models = Vec::new();
        if primary_loaded || !generating.is_empty() || !prefilling.is_empty() || !waiting.is_empty()
        {
            models.push(ModelActivity {
                model_id: primary_model_id.to_string(),
                generating,
                prefilling,
                waiting,
            });
        }
        for guest_id in loaded_guest_ids {
            if guest_id != primary_model_id {
                models.push(ModelActivity {
                    model_id: guest_id.clone(),
                    generating: Vec::new(),
                    prefilling: Vec::new(),
                    waiting: Vec::new(),
                });
            }
        }
        ServerActivity {
            active_models: ActiveModelsActivity { models },
        }
    }
}

impl EngineTelemetrySink for LiveTelemetry {
    fn on_request_queued(&self, id: RequestId, prompt_tokens: usize, max_tokens: usize) {
        let Ok(mut st) = self.inner.write() else {
            return;
        };
        st.active.insert(
            id,
            ActiveRequestTelemetry {
                phase: RequestPhase::Waiting,
                prompt_tokens,
                cached_tokens: 0,
                max_tokens,
                processed_tokens: 0,
                new_tokens_done: 0,
                prefill_secs: 0.0,
                prefill_speed: 0.0,
                prefill_recorded: false,
                generated_tokens: 0,
                decode_secs: 0.0,
                decode_speed: 0.0,
                phase_started_at: Instant::now(),
            },
        );
    }

    fn on_waiting_order(&self, waiting_ids: &[RequestId]) {
        let Ok(mut st) = self.inner.write() else {
            return;
        };
        st.waiting_order.clear();
        st.waiting_order.extend_from_slice(waiting_ids);
    }

    fn on_prefill_started(
        &self,
        id: RequestId,
        prompt_tokens: usize,
        cached_tokens: usize,
        max_tokens: usize,
    ) {
        let Ok(mut st) = self.inner.write() else {
            return;
        };
        let entry = st.active.entry(id).or_insert_with(|| ActiveRequestTelemetry {
            phase: RequestPhase::Prefilling,
            prompt_tokens,
            cached_tokens,
            max_tokens,
            processed_tokens: cached_tokens,
            new_tokens_done: 0,
            prefill_secs: 0.0,
            prefill_speed: 0.0,
            prefill_recorded: false,
            generated_tokens: 0,
            decode_secs: 0.0,
            decode_speed: 0.0,
            phase_started_at: Instant::now(),
        });
        entry.prompt_tokens = prompt_tokens;
        entry.cached_tokens = cached_tokens.min(prompt_tokens);
        entry.max_tokens = max_tokens;
        if entry.phase != RequestPhase::Prefilling {
            entry.phase = RequestPhase::Prefilling;
            entry.processed_tokens = entry.cached_tokens;
            entry.phase_started_at = Instant::now();
        } else if entry.processed_tokens < entry.cached_tokens {
            entry.processed_tokens = entry.cached_tokens;
        }
    }

    fn on_prefill_progress(
        &self,
        id: RequestId,
        processed_tokens: usize,
        new_tokens_done: usize,
        elapsed_secs: f64,
    ) {
        let Ok(mut st) = self.inner.write() else {
            return;
        };
        let Some(entry) = st.active.get_mut(&id) else {
            return;
        };
        if entry.phase != RequestPhase::Prefilling {
            return;
        }
        entry.processed_tokens = processed_tokens.min(entry.prompt_tokens);
        entry.new_tokens_done = new_tokens_done;
        entry.prefill_secs = elapsed_secs.max(0.0);
        if new_tokens_done > 0 && entry.prefill_secs > 1e-4 {
            entry.prefill_speed = new_tokens_done as f64 / entry.prefill_secs;
        }
    }

    fn on_prefill_finished(
        &self,
        id: RequestId,
        prompt_tokens: usize,
        cached_tokens: usize,
        prefill_secs: f64,
    ) {
        let Ok(mut st) = self.inner.write() else {
            return;
        };
        let cached = cached_tokens.min(prompt_tokens);
        let new_tokens = prompt_tokens.saturating_sub(cached);
        let should_record = st
            .active
            .get(&id)
            .map(|entry| !entry.prefill_recorded)
            .unwrap_or(true);
        if let Some(entry) = st.active.get_mut(&id) {
            entry.prompt_tokens = prompt_tokens;
            entry.cached_tokens = cached;
            entry.processed_tokens = prompt_tokens;
            entry.new_tokens_done = new_tokens;
            entry.prefill_secs = prefill_secs.max(0.0);
            if new_tokens > 0 && prefill_secs > 1e-6 {
                entry.prefill_speed = new_tokens as f64 / prefill_secs;
            }
            entry.prefill_recorded = true;
            entry.phase = RequestPhase::Generating;
            entry.phase_started_at = Instant::now();
        }
        if should_record {
            st.total_prompt_tokens = st
                .total_prompt_tokens
                .saturating_add(prompt_tokens as u64);
            st.total_cached_tokens = st.total_cached_tokens.saturating_add(cached as u64);
            if new_tokens > 0 && prefill_secs > 1e-6 {
                let tps = new_tokens as f64 / prefill_secs;
                st.total_new_prompt_tokens =
                    st.total_new_prompt_tokens.saturating_add(new_tokens as u64);
                st.total_prefill_secs += prefill_secs;
                st.last_prefill_tps = Some(tps);
            }
        }
    }

    fn on_decode_progress(&self, id: RequestId, generated_tokens: usize, elapsed_secs: f64) {
        let Ok(mut st) = self.inner.write() else {
            return;
        };
        let Some(entry) = st.active.get_mut(&id) else {
            return;
        };
        entry.phase = RequestPhase::Generating;
        entry.generated_tokens = generated_tokens;
        entry.decode_secs = elapsed_secs.max(0.0);
        if generated_tokens > 1 && entry.decode_secs > 1e-6 {
            entry.decode_speed = (generated_tokens - 1) as f64 / entry.decode_secs;
        }
    }

    fn on_request_finished(&self, id: RequestId, stats: &GenerationStats, _aborted: bool) {
        let Ok(mut st) = self.inner.write() else {
            return;
        };
        let removed = st.active.remove(&id);
        st.waiting_order.retain(|&w| w != id);

        let prefill_already_recorded = removed.as_ref().is_some_and(|r| r.prefill_recorded);
        let cached = stats.cached_tokens.min(stats.prompt_tokens);
        let new_tokens = stats.prompt_tokens.saturating_sub(cached);

        if stats.prompt_tokens > 0 || stats.completion_tokens > 0 {
            st.total_requests = st.total_requests.saturating_add(1);
            if !prefill_already_recorded {
                st.total_prompt_tokens = st
                    .total_prompt_tokens
                    .saturating_add(stats.prompt_tokens as u64);
                st.total_cached_tokens = st.total_cached_tokens.saturating_add(cached as u64);
            }
            st.total_completion_tokens = st
                .total_completion_tokens
                .saturating_add(stats.completion_tokens as u64);
        }

        if !prefill_already_recorded && new_tokens > 0 && stats.prefill_secs > 1e-6 {
            st.total_new_prompt_tokens = st
                .total_new_prompt_tokens
                .saturating_add(new_tokens as u64);
            st.total_prefill_secs += stats.prefill_secs;
            st.last_prefill_tps = Some(new_tokens as f64 / stats.prefill_secs);
        }

        if stats.completion_tokens > 1 && stats.decode_secs > 1e-6 {
            let decode_toks = (stats.completion_tokens - 1) as u64;
            st.total_decode_tokens = st.total_decode_tokens.saturating_add(decode_toks);
            st.total_decode_secs += stats.decode_secs;
            let tps = if stats.generation_tps > 0.0 {
                stats.generation_tps
            } else {
                decode_toks as f64 / stats.decode_secs
            };
            st.last_generation_tps = Some(tps);
        }

        let spec = &stats.spec_telemetry;
        if spec.spec_steps > 0 {
            st.total_spec_steps = st.total_spec_steps.saturating_add(spec.spec_steps);
            st.total_spec_completion_tokens = st
                .total_spec_completion_tokens
                .saturating_add(stats.completion_tokens as u64);
            st.total_spec_drafted = st.total_spec_drafted.saturating_add(spec.drafted);
            st.total_spec_accepted = st.total_spec_accepted.saturating_add(spec.accepted);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use bf_engine::runner::RequestSpecTelemetry;

    #[test]
    fn live_activity_tracks_waiting_prefilling_and_generating() {
        let tel = LiveTelemetry::new();
        let r1 = RequestId(1);
        let r2 = RequestId(2);

        tel.on_request_queued(r1, 8192, 512);
        tel.on_request_queued(r2, 4096, 256);
        tel.on_waiting_order(&[r1, r2]);

        let act = tel.activity_snapshot("ds", true, &[]);
        assert_eq!(act.active_models.models.len(), 1);
        assert_eq!(act.active_models.models[0].waiting.len(), 2);
        assert_eq!(act.active_models.models[0].waiting[0].request_id, "1");
        assert_eq!(act.active_models.models[0].waiting[0].queue_position, 1);
        assert_eq!(act.active_models.models[0].waiting[1].queue_position, 2);

        // Admit r1 to prefill with 2048 cached prefix tokens.
        tel.on_waiting_order(&[r2]);
        tel.on_prefill_started(r1, 8192, 2048, 512);
        tel.on_prefill_progress(r1, 6144, 4096, 2.0);
        let act = tel.activity_snapshot("ds", true, &[]);
        let m = &act.active_models.models[0];
        assert_eq!(m.waiting.len(), 1);
        assert_eq!(m.waiting[0].request_id, "2");
        assert_eq!(m.waiting[0].queue_position, 1);
        assert_eq!(m.prefilling.len(), 1);
        assert_eq!(m.prefilling[0].processed_tokens, 6144);
        assert_eq!(m.prefilling[0].cached_tokens, 2048);
        assert!((m.prefilling[0].speed - 2048.0).abs() < 1e-2);

        // Finish prefill -> enters generating.
        tel.on_prefill_finished(r1, 8192, 2048, 3.0);
        tel.on_decode_progress(r1, 1, 0.0);
        tel.on_decode_progress(r1, 65, 1.0);
        let act = tel.activity_snapshot("ds", true, &[]);
        let m = &act.active_models.models[0];
        assert!(m.prefilling.is_empty());
        assert_eq!(m.generating.len(), 1);
        assert_eq!(m.generating[0].request_id, "1");
        assert_eq!(m.generating[0].generated_tokens, 65);
        assert!((m.generating[0].speed - 64.0).abs() < 1e-2);
    }

    #[test]
    fn session_summary_weights_new_prompt_tokens_and_decode_honestly() {
        let tel = LiveTelemetry::new();
        let r1 = RequestId(10);
        tel.on_request_queued(r1, 10_000, 1024);
        tel.on_prefill_started(r1, 10_000, 9_000, 1024);
        tel.on_prefill_finished(r1, 10_000, 9_000, 0.5); // 1000 new tok / 0.5s = 2000 tok/s
        tel.on_request_finished(
            r1,
            &GenerationStats {
                prompt_tokens: 10_000,
                cached_tokens: 9_000,
                completion_tokens: 101,
                prefill_secs: 0.5,
                decode_secs: 1.0,
                prompt_tps: 20_000.0,
                generation_tps: 100.0,
                spec_telemetry: RequestSpecTelemetry {
                    spec_steps: 20,
                    drafted: 80,
                    accepted: 60,
                    ..RequestSpecTelemetry::default()
                },
                ..GenerationStats::default()
            },
            false,
        );

        let r2 = RequestId(11);
        tel.on_request_queued(r2, 4_000, 1024);
        tel.on_prefill_started(r2, 4_000, 0, 1024);
        tel.on_prefill_finished(r2, 4_000, 0, 1.5); // 4000 new tok / 1.5s = 2666.67 tok/s
        tel.on_request_finished(
            r2,
            &GenerationStats {
                prompt_tokens: 4_000,
                cached_tokens: 0,
                completion_tokens: 51,
                prefill_secs: 1.5,
                decode_secs: 1.0,
                prompt_tps: 2666.67,
                generation_tps: 50.0,
                spec_telemetry: RequestSpecTelemetry {
                    spec_steps: 10,
                    drafted: 40,
                    accepted: 20,
                    ..RequestSpecTelemetry::default()
                },
                ..GenerationStats::default()
            },
            false,
        );

        let s = tel.session_summary();
        assert_eq!(s.total_requests, 2);
        assert_eq!(s.total_prompt_tokens, 14_000);
        assert_eq!(s.total_cached_tokens, 9_000);
        assert_eq!(s.total_new_prompt_tokens, 5_000);
        assert_eq!(s.total_completion_tokens, 152);
        // Weighted prefill TPS: (1000 + 4000) / (0.5 + 1.5) = 2500.0 (NOT polluted by 9000 cached tokens!)
        assert_eq!(s.avg_prefill_tps, Some(2500.0));
        assert_eq!(s.last_prefill_tps, Some(2666.67));
        // Weighted decode TPS: (100 + 50) / (1.0 + 1.0) = 75.0
        assert_eq!(s.avg_generation_tps, Some(75.0));
        assert_eq!(s.last_generation_tps, Some(50.0));
        // Prefix cache hit rate: 9000 / 14000 = 0.6429
        assert_eq!(s.prefix_cache_hit_rate, Some(0.6429));
        // Speculative efficiency: 152 / 30 = 5.07 tok/cycle, accept = 80 / 120 = 0.6667
        assert_eq!(s.spec_tok_per_cycle, Some(5.07));
        assert_eq!(s.spec_accept_rate, Some(0.6667));
    }

    #[test]
    fn activity_includes_loaded_guest_models() {
        let tel = LiveTelemetry::new();
        let act = tel.activity_snapshot(
            "DeepSeek",
            true,
            &["NVIDIA-Nemotron-3.5-Transcribe-30B-A4B-NVFP4".to_string()],
        );
        assert_eq!(act.active_models.models.len(), 2);
        assert_eq!(act.active_models.models[0].model_id, "DeepSeek");
        assert_eq!(
            act.active_models.models[1].model_id,
            "NVIDIA-Nemotron-3.5-Transcribe-30B-A4B-NVFP4"
        );
    }
}
