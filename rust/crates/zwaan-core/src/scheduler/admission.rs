//! Resource-aware admission control (Z3.4).
//!
//! Strictly separates reserved slab bytes, live block occupancy, logical token bytes,
//! compute workspace, temporary graph buffers, alignment padding, and migration staging.
//! Never silently truncates context or downgrades KV quantization.

use serde::{Deserialize, Serialize};

use super::types::AdmissionError;

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct ResourceBudget {
    pub model_weight_gpu_bytes: u64,
    pub model_weight_host_bytes: u64,
    pub gpu_memory_budget_bytes: u64,
    pub host_memory_budget_bytes: u64,
    pub kv_reserved_gpu_bytes: u64,
    pub kv_reserved_host_bytes: u64,
    pub kv_alignment_padding_bytes: u64,
    pub compute_workspace_gpu_bytes: u64,
    pub compute_workspace_cpu_bytes: u64,
    pub temp_graph_buffer_bytes: u64,
    pub migration_staging_bytes: u64,
    pub kv_row_bytes_all_layers: u64,
    pub n_ctx: usize,
    pub n_seq_max: usize,
    pub kv_token_capacity: usize,
    pub paged_kv: bool,
    pub paged_block_size: u32,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct AdmissionSnapshot {
    pub active_seqs: usize,
    pub max_active_seqs: usize,
    pub kv_tokens_committed: usize,
    pub kv_tokens_reserved: usize,
    pub kv_tokens_capacity: usize,
    pub kv_reserved_bytes: u64,
    pub kv_live_bytes_est: u64,
    pub kv_reclaimable_bytes_est: u64,
    pub total_committed_gpu_bytes: u64,
    pub total_committed_host_bytes: u64,
}

pub struct AdmissionController {
    budget: ResourceBudget,
    max_active_seqs: usize,
    conservative_output_reservation: bool,
    active_seqs: usize,
    kv_tokens_reserved: usize,
    kv_tokens_committed: usize,
}

impl AdmissionController {
    pub fn new(
        budget: ResourceBudget,
        max_active_seqs: usize,
        conservative_output_reservation: bool,
    ) -> Self {
        let effective_max_seqs = max_active_seqs.min(budget.n_seq_max.max(1)).max(1);
        Self {
            budget,
            max_active_seqs: effective_max_seqs,
            conservative_output_reservation,
            active_seqs: 0,
            kv_tokens_reserved: 0,
            kv_tokens_committed: 0,
        }
    }

    pub fn budget(&self) -> &ResourceBudget {
        &self.budget
    }

    pub fn max_active_seqs(&self) -> usize {
        self.max_active_seqs
    }

    pub fn tokens_needed(&self, prompt_tokens: usize, max_tokens: u32) -> usize {
        let out_reserve = if self.conservative_output_reservation {
            max_tokens as usize
        } else {
            (max_tokens as usize).min(1)
        };
        let raw = prompt_tokens.saturating_add(out_reserve);
        if self.budget.paged_kv && self.budget.paged_block_size > 1 {
            let bs = self.budget.paged_block_size as usize;
            raw.div_ceil(bs).saturating_mul(bs)
        } else {
            raw
        }
    }

    /// Reject permanently impossible requests immediately at `submit()` time so they can
    /// never enter or head-of-line block the queue forever.
    pub fn validate_request_permanently_admissible(
        &self,
        prompt_tokens: usize,
        max_tokens: u32,
        sampling_temp: f32,
        top_p: f32,
        min_p: f32,
        repeat_penalty: f32,
    ) -> Result<(), AdmissionError> {
        if prompt_tokens == 0 {
            return Err(AdmissionError::InvalidRequest(
                "prompt_tokens must be non-empty".to_string(),
            ));
        }
        if !sampling_temp.is_finite() || sampling_temp < 0.0 {
            return Err(AdmissionError::InvalidRequest(format!(
                "invalid temperature: {sampling_temp}"
            )));
        }
        if !top_p.is_finite() || !(0.0 < top_p && top_p <= 1.0) {
            return Err(AdmissionError::InvalidRequest(format!(
                "invalid top_p: {top_p}"
            )));
        }
        if !min_p.is_finite() || !(0.0..=1.0).contains(&min_p) {
            return Err(AdmissionError::InvalidRequest(format!(
                "invalid min_p: {min_p}"
            )));
        }
        if !repeat_penalty.is_finite() || repeat_penalty < 0.0 {
            return Err(AdmissionError::InvalidRequest(format!(
                "invalid repeat_penalty: {repeat_penalty}"
            )));
        }
        let total = prompt_tokens.saturating_add(max_tokens as usize);
        if total > self.budget.n_ctx {
            return Err(AdmissionError::ContextExceeded {
                prompt_tokens,
                max_tokens,
                n_ctx: self.budget.n_ctx,
            });
        }
        let needed = self.tokens_needed(prompt_tokens, max_tokens);
        if needed > self.budget.kv_token_capacity {
            let required_bytes =
                (needed as u64).saturating_mul(self.budget.kv_row_bytes_all_layers);
            let budget_bytes = (self.budget.kv_token_capacity as u64)
                .saturating_mul(self.budget.kv_row_bytes_all_layers);
            return Err(AdmissionError::MemoryBudgetExceeded {
                required_bytes,
                budget_bytes,
                tier: if self.budget.kv_reserved_gpu_bytes > 0 {
                    "gpu_kv_pool".to_string()
                } else {
                    "host_kv_pool".to_string()
                },
            });
        }
        // Check explicit external budget ceilings if caller configured them.
        if self.budget.gpu_memory_budget_bytes > 0 {
            let gpu_floor = self
                .budget
                .model_weight_gpu_bytes
                .saturating_add(self.budget.kv_reserved_gpu_bytes)
                .saturating_add(self.budget.compute_workspace_gpu_bytes)
                .saturating_add(self.budget.temp_graph_buffer_bytes);
            if gpu_floor > self.budget.gpu_memory_budget_bytes {
                return Err(AdmissionError::MemoryBudgetExceeded {
                    required_bytes: gpu_floor,
                    budget_bytes: self.budget.gpu_memory_budget_bytes,
                    tier: "gpu_budget".to_string(),
                });
            }
        }
        if self.budget.host_memory_budget_bytes > 0 {
            let host_floor = self
                .budget
                .kv_reserved_host_bytes
                .saturating_add(self.budget.compute_workspace_cpu_bytes)
                .saturating_add(self.budget.migration_staging_bytes);
            if host_floor > self.budget.host_memory_budget_bytes {
                return Err(AdmissionError::MemoryBudgetExceeded {
                    required_bytes: host_floor,
                    budget_bytes: self.budget.host_memory_budget_bytes,
                    tier: "host_budget".to_string(),
                });
            }
        }
        Ok(())
    }

    /// Check whether a valid queued request fits RIGHT NOW without evicting in-flight state.
    pub fn can_admit_now(&self, prompt_tokens: usize, max_tokens: u32) -> bool {
        if self.active_seqs >= self.max_active_seqs {
            return false;
        }
        let needed = self.tokens_needed(prompt_tokens, max_tokens);
        self.kv_tokens_reserved.saturating_add(needed) <= self.budget.kv_token_capacity
    }

    pub fn reserve(
        &mut self,
        prompt_tokens: usize,
        max_tokens: u32,
    ) -> Result<usize, AdmissionError> {
        if !self.can_admit_now(prompt_tokens, max_tokens) {
            return Err(AdmissionError::MemoryBudgetExceeded {
                required_bytes: (self.tokens_needed(prompt_tokens, max_tokens) as u64)
                    .saturating_mul(self.budget.kv_row_bytes_all_layers),
                budget_bytes: (self
                    .budget
                    .kv_token_capacity
                    .saturating_sub(self.kv_tokens_reserved) as u64)
                    .saturating_mul(self.budget.kv_row_bytes_all_layers),
                tier: "active_kv_reservation".to_string(),
            });
        }
        let needed = self.tokens_needed(prompt_tokens, max_tokens);
        self.active_seqs += 1;
        self.kv_tokens_reserved = self.kv_tokens_reserved.saturating_add(needed);
        Ok(needed)
    }

    /// Non-conservative mode checks each decode token before expanding KV usage.
    pub fn try_grow_committed(&mut self, delta: usize, reserved_for_req: &mut usize) -> bool {
        if self.kv_tokens_committed.saturating_add(delta) > self.budget.kv_token_capacity {
            return false;
        }
        if !self.conservative_output_reservation {
            if self.kv_tokens_reserved.saturating_add(delta) > self.budget.kv_token_capacity {
                return false;
            }
            self.kv_tokens_reserved = self.kv_tokens_reserved.saturating_add(delta);
            *reserved_for_req = reserved_for_req.saturating_add(delta);
        }
        self.kv_tokens_committed = self.kv_tokens_committed.saturating_add(delta);
        true
    }

    pub fn grow_reservation_only(&mut self, delta: usize, reserved_for_req: &mut usize) {
        self.kv_tokens_reserved = self.kv_tokens_reserved.saturating_add(delta);
        *reserved_for_req = reserved_for_req.saturating_add(delta);
    }

    pub fn record_committed(&mut self, delta: usize) {
        self.kv_tokens_committed = self.kv_tokens_committed.saturating_add(delta);
    }

    pub fn release(&mut self, reserved_tokens: usize, committed_tokens: usize) {
        self.active_seqs = self.active_seqs.saturating_sub(1);
        self.kv_tokens_reserved = self.kv_tokens_reserved.saturating_sub(reserved_tokens);
        self.kv_tokens_committed = self.kv_tokens_committed.saturating_sub(committed_tokens);
    }

    pub fn reset_all(&mut self) {
        self.active_seqs = 0;
        self.kv_tokens_reserved = 0;
        self.kv_tokens_committed = 0;
    }

    pub fn snapshot(&self) -> AdmissionSnapshot {
        let kv_reserved_bytes = self
            .budget
            .kv_reserved_gpu_bytes
            .saturating_add(self.budget.kv_reserved_host_bytes);
        let kv_live_bytes_est =
            (self.kv_tokens_committed as u64).saturating_mul(self.budget.kv_row_bytes_all_layers);
        let kv_reclaimable_bytes_est = kv_reserved_bytes.saturating_sub(kv_live_bytes_est);
        AdmissionSnapshot {
            active_seqs: self.active_seqs,
            max_active_seqs: self.max_active_seqs,
            kv_tokens_committed: self.kv_tokens_committed,
            kv_tokens_reserved: self.kv_tokens_reserved,
            kv_tokens_capacity: self.budget.kv_token_capacity,
            kv_reserved_bytes,
            kv_live_bytes_est,
            kv_reclaimable_bytes_est,
            total_committed_gpu_bytes: self
                .budget
                .model_weight_gpu_bytes
                .saturating_add(self.budget.kv_reserved_gpu_bytes)
                .saturating_add(self.budget.compute_workspace_gpu_bytes)
                .saturating_add(self.budget.temp_graph_buffer_bytes),
            total_committed_host_bytes: self
                .budget
                .model_weight_host_bytes
                .saturating_add(self.budget.kv_reserved_host_bytes)
                .saturating_add(self.budget.compute_workspace_cpu_bytes)
                .saturating_add(self.budget.migration_staging_bytes),
        }
    }
}
