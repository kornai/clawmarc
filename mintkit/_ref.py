"""Single import boundary for the reference implementation.

``libangel_card`` comes from the flat ``reference/`` directory; the producer
modules come from mintkit's modified copies (``mintkit.libangel_catalog`` and
``mintkit.libangel_mint``), so ``reference/`` keeps the original producer.
"""

from ._refpath import REFERENCE_DIR

from libangel_card import (  # noqa: E402
    ARENA_BYTES,
    CARD_BYTES,
    FLAG_EMBEDDING_PRESENT,
    HEADER_BYTES,
    LAYOUT_MAJOR,
    LAYOUT_MINOR,
    sha256_bytes,
    TextSegments,
    unpack_basic,
)
from .libangel_catalog import (  # noqa: E402
    ExtractionError, Prepared, add_run_options, pack_and_sign, prepare_card, resolve_content_policy, signing_context,
)
from .libangel_mint import (  # noqa: E402
    EMBEDDING_PROFILES, DEFAULT_EMBEDDING_MODEL, PREIMAGE_RECIPE_V2,
    Chunk, ChunkPlan, body_tokens_for, clean_embedding_text, embedding_policy_meta, plan_chunks,
    reduce_mean_tokw, vector_to_f16le,
    document_embedding_f16le,
    embedding_source_text,
    load_embedding_model,
    lookup_embedding_profile,
)
