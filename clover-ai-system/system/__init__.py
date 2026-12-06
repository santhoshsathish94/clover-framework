"""Clover AI System — Piece 1 Foundation Spine (`clover-ai-system/system/`)."""
from .act_components import (
    bbp_pi_hex_digits,
    bigint_to_str_safe,
    build_act_tool_specs,
    conformal_forecast_0b,
    eval_math_expr_0b,
    exact_bigint_math_0b,
    inspect_code_ast_0b,
    solve_exact_rational_linear_system_0b,
    solve_finite_csp_0b,
    str_to_bigint_safe,
)
from .agent_workspace import (
    AgentSandboxRunner,
    ScopedCustomToolManager,
    WorkspaceVerificationGuard,
    build_workspace_tool_specs,
    web_fetch_live,
    web_search_live,
)
from .body_awareness import (
    GPUBodyAwarenessOrgan,
    detect_further_changes_needed_0b,
    evaluate_body_requirements_0b,
    parse_nvidia_smi_csv_0b,
    render_compact_pulse_from_state_0b,
)
from .canary_ratchet import CanaryCheck, SealedCanaryRatchet, SystemMetricsLedger, TaskRunMetric
from .companion_memory import (
    CompanionMemoryStore,
    PersonFact,
    build_social_curiosity_guidance_0b,
    is_focused_task_turn_0b,
    mint_or_validate_companion_id,
    scrub_sensitive_secrets_0b,
)
from .constitution import build_clover_system_constitution
from .context_compactor import ConversationCheckpointStore, estimate_tokens
from .coordinator_brain import (
    HG_BRAIN_PROFILES,
    HG_CU_SUPPORTED_OPERATORS,
    BrainStepRequest,
    BrainStepResponse,
    BrainToolCall,
    CloverCoordinatorBrain,
    HGBrainModelSpec,
    classify_tool_failure_0b,
    classify_turn_intent_0b,
    derive_feature_slug_0b,
    make_http_hg_brain_callable,
    select_hg_brain_profile_0b,
)
from .defeasible_rules import DefeasibleRule, DefeasibleRuleBook, evaluate_boundary_gate
from .fail_closed_loader import (
    ALLOWED_COMMERCIAL_LICENSES,
    ConverterManifest,
    UntrainedConverterError,
    compute_file_sha256,
    validate_converter_gate,
    verify_non_degenerate_weights,
)
from .foveated_jepa_ncm import (
    ALLOWED_DPO_REJECT_KINDS,
    CloverSeedDistiller,
    DualChannelToolNCM,
    FoveatedJEPAFilter,
    PatchChunk,
    TrajectoryAttempt,
    benchmark_ncm_vs_bm25_0b,
)
from .host_provisioner import (
    DiscoveredHardware,
    GPUDeviceInfo,
    SSHHostManager,
    SSHTarget,
    TopologyPlan,
    get_minimum_and_scaling_requirements_0b,
    list_local_ssh_keys,
    parse_ssh_target_0b,
    plan_optimal_topology_0b,
    select_trusted_endpoints_0b,
)
from .multi_agent_constellation import (
    MultiAgentConstellation,
    SubagentTodoPlanItem,
    TodoMetaSidecar,
    decide_constellation_topology_0b,
)
from .live_converters import (
    load_live_kokoro_voice_converter,
    load_live_model2vec_embedder,
    load_live_paddleocr_vl_converter,
    load_live_rapidocr_vision_converter,
    load_live_sherpa_ear_converter,
)
from .openui_engine import (
    COMPONENT_SCHEMAS,
    OpenUISurface,
    auto_emit_openui_surfaces_0b,
    build_spoken_summary_0b,
    extract_and_validate_model_openui_0b,
    parse_openui_lang_0b,
)
from .proprioception import (
    LiveProprioceptionState,
    check_embodied_self_consistency_0b,
    normalize_eyes_source,
)
from .sense_hear_speak import (
    BargeInTurnController,
    EarConverterAdapter,
    SpeechSpan,
    VoiceConverterAdapter,
    build_hear_speak_tool_specs,
    compute_log_mel_spectrogram_0b,
    extract_neutral_prosody_telemetry_0b,
    normalize_tts_text_0b,
    read_wav_pcm_0b,
    segment_vad_speech_0b,
    write_wav_pcm16_0b,
)
from .sense_see import (
    PageTextQuality,
    VisionConverterAdapter,
    build_see_tool_specs,
    detect_visual_regions_0b,
    extract_pdf_with_mojibake_gate_0b,
    inspect_text_layer_quality_0b,
    list_windows_desktop_rects_0b,
    parse_html_interactive_tree_0b,
)
from .symbol_tape import (
    HANDLE_RE,
    ExactSymbolTape,
    TapeEntry,
    escape_untrusted_handles,
    verify_verbatim_quotes_and_numbers,
)
from .tool_router import ToolSpec, TopKToolRouter, validate_json_schema_0b
from .web_studio_server import CloverStudioRuntime, create_web_studio_server

__all__ = [
    "ALLOWED_COMMERCIAL_LICENSES",
    "CanaryCheck",
    "CompanionMemoryStore",
    "ConversationCheckpointStore",
    "ConverterManifest",
    "DefeasibleRule",
    "DefeasibleRuleBook",
    "ExactSymbolTape",
    "LiveProprioceptionState",
    "SealedCanaryRatchet",
    "SystemMetricsLedger",
    "TapeEntry",
    "TaskRunMetric",
    "ToolSpec",
    "TopKToolRouter",
    "UntrainedConverterError",
    "build_clover_system_constitution",
    "check_embodied_self_consistency_0b",
    "compute_file_sha256",
    "evaluate_boundary_gate",
    "normalize_eyes_source",
    "validate_converter_gate",
    "validate_json_schema_0b",
    "verify_non_degenerate_weights",
    "verify_verbatim_quotes_and_numbers",
]
