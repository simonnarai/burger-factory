//! DeepSeek-V4.1-Flash (`oQ4e`) model kernels and host-side helpers.

pub mod dspark;
pub mod config;
pub mod kernels;
pub mod layer;
pub mod mla_dsa;
pub mod model;
pub mod shard;
pub mod vision;

pub use config::{
    DEFAULT_IMAGE_TOKEN_ID, DeepSeekV41VisionConfig, load_image_token_id,
    load_vision_config, load_vision_preprocess_config, parse_top_level_vision_fields,
};
pub use dspark::{
    DSparkCache, DSparkDrafter, DSparkSamplingConfig, DSparkWeights, MarkovConfidence,
    ProposalHidden, SingleStreamDraftResult, StochasticDraftResult,
};
pub use kernels::{
    DeepSeekKernels, OPS_METAL_SRC, QUANT_LINEAR_METAL_SRC, compute_yarn_rope_freqs,
    compute_yarn_rope_table, e8m0_to_f32, fp4_e2m1_to_f32, fp8_e4m3fn_to_f32,
};
pub use layer::{
    AttentionWeights, CaptureOut, CompressorWeights, DEFAULT_ENGRAM_CACHE_ROWS, DeepSeekLayer,
    DeepSeekLayerWeights, EngramTableSource, EngramWeights, ExpertLoad, GateWeights, HcWeights,
    IndexerWeights, LayerExpertStorage, LayerForwardArgs, LayerKvCache, LayerKvLayout,
    LayerScratch, OffloadCtx, SharedExpertWeights, SharedLayerState, bos_sink_experts_1214,
    dspark_prefix, fused_decode_norm_enabled, layer_prefix, layer_tensor_name, module_tensor_name,
    should_enable_bos_sink_guard, splitk_verify_enabled,
};
pub use mla_dsa::{MLA_DSA_METAL_SRC, MlaDsaKernels};
pub use model::{
    AsResidencyPlan, DeepSeekV41Model, ForwardOutput, SparseTargetRows, StochasticTargetFilter,
    can_use_ced, compute_engram_rows_for_chunk, dist_fast_sync_enabled, map_engram_tokens,
    parallel_dspark_enabled,
};
pub use shard::{DistributedContext, ShardConfig};
pub use vision::{
    VISION_METAL_SRC, VisionEncoder, VisionImageInput, VisionKernels,
    get_vision_cos_sin,
};
