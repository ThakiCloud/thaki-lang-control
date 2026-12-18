"""ThakiLangControl - decoding-time language-mixing control with locale token masks.

Core (standard library only): masks, rules, dynamic, ops.apply_mask_list.
Optional (torch / transformers / vllm): ops.apply_mask_tensor, hf.LangControlLogitsProcessor,
vllm_adapter.ThakiLangControlVllm (experimental).
"""
from .dynamic import (
    DynamicConfig,
    ProtectRules,
    Schedule,
    effective_strength,
    foreign_ratio,
    protected_at_end,
    script_ratio,
    selective_active,
    strength_at,
)
from .masks import (
    BUNDLED_LOCALES,
    KNOWN_MASK_SHA256,
    KNOWN_MASK_SIZES,
    LocaleMask,
    MaskFormatError,
    bundled_mask_dir,
    load_bundled_mask,
    load_mask_npy,
    load_masks_dir,
    mask_name,
    read_npy_int_1d,
    to_allowed,
    validate_banned,
)
from .ops import apply_mask_list
from .rules import decode_bytelevel_vocab, ja_banned_token, ja_mask

__all__ = [
    "DynamicConfig", "ProtectRules", "Schedule", "effective_strength", "foreign_ratio",
    "protected_at_end", "script_ratio", "selective_active", "strength_at",
    "BUNDLED_LOCALES", "KNOWN_MASK_SHA256", "KNOWN_MASK_SIZES", "LocaleMask", "MaskFormatError",
    "bundled_mask_dir", "load_bundled_mask", "load_mask_npy", "load_masks_dir", "mask_name",
    "read_npy_int_1d", "to_allowed", "validate_banned", "apply_mask_list",
    "decode_bytelevel_vocab", "ja_banned_token", "ja_mask",
]
__version__ = "0.1.0"
