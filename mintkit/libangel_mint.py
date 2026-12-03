#!/usr/bin/env python3
"""Mint a CXCC catalog card for a signed ClawXiv bundle.

mintkit's modified copy of ``reference/libangel_mint.py`` (from commit 1ad98cd,
"mintkit v0"). The reference file is kept at its original version; this
copy carries the mintkit changes (reusable steps, preimage recipes, chunk
plans). Run it as ``python -m mintkit.libangel_mint``.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import re
import subprocess
import struct
import sys
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from mintkit._refpath import REFERENCE_DIR  # noqa: F401  (puts reference/ on sys.path)

from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

from content_policy import bool_override, clamp_text_prefix, load_content_policy
from libangel_card import (
    CardInput,
    CLASS_TEXT,
    SIZE_MB,
    TextSegments,
    canonical_json_bytes,
    card_content_id,
    card_id,
    deterministic_private_key,
    pack_unsigned_card,
    public_key_pem,
    sha256_bytes,
    sha256_hex,
    sign_card,
    verify_card,
    PROFILE_BGE_SMALL_EN_V1_5_F16_384,
    PROFILE_MBERT_CASED_F16_768,
    PROFILE_MPNET_MULTILINGUAL_F16_768,
)


DEFAULT_ISSUER_SEED = "LibAngel reference issuer v1: GPT-5 Codex independent DropOfWater card"
DEFAULT_ISSUED_UNIX = 1782071790  # 2026-06-21T19:56:30Z, later AI signature timestamp
DEFAULT_EMBEDDING_MODEL = "bert-base-multilingual-cased"

# model name -> (profile id, dimensions, mode string); f16le vector = 2*dim bytes
EMBEDDING_PROFILES = {
    "BAAI/bge-small-en-v1.5": (PROFILE_BGE_SMALL_EN_V1_5_F16_384, 384, "bge-small-en-v1.5-f16le"),
    "bert-base-multilingual-cased": (PROFILE_MBERT_CASED_F16_768, 768, "mbert-cased-f16le"),
    "sentence-transformers/paraphrase-multilingual-mpnet-base-v2": (
        PROFILE_MPNET_MULTILINGUAL_F16_768, 768, "paraphrase-multilingual-mpnet-base-v2-f16le"),
}


def lookup_embedding_profile(model_name: str) -> tuple[int, int, str] | None:
    if model_name in EMBEDDING_PROFILES:
        return EMBEDDING_PROFILES[model_name]
    # a local directory is identified by its final path component
    base = os.path.basename(os.path.normpath(model_name))
    by_base = {k.split("/")[-1]: v for k, v in EMBEDDING_PROFILES.items()}
    return by_base.get(base)
DEFAULT_TEXT_PROFILE = "cxcc-text-v1"
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
LAST_TEXT_EXTRACTOR = "none"


def parse_simple_yaml(text: str) -> dict[str, Any]:
    data: dict[str, Any] = {}
    current_key = None
    for raw in text.splitlines():
        line = raw.rstrip()
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        if stripped.startswith("-") and current_key:
            data.setdefault(current_key, []).append(stripped[1:].strip().strip("'\""))
            continue
        m = re.match(r"^([A-Za-z0-9_]+):\s*(.*)$", line)
        if not m:
            continue
        key, value = m.group(1), m.group(2).strip()
        current_key = key
        if value in (">", "|"):
            data[key] = ""
        elif value == "":
            data[key] = []
        else:
            value = value.split("#", 1)[0].strip()
            data[key] = value.strip("'\"")
    return data


def read_zip_member(zf: zipfile.ZipFile, name: str) -> bytes:
    try:
        return zf.read(name)
    except KeyError as exc:
        raise SystemExit(f"missing bundle member: {name}") from exc


def iso_to_unix(value: str) -> int:
    return int(dt.datetime.fromisoformat(value.replace("Z", "+00:00")).timestamp())


def extract_hex_reference(value: str) -> bytes:
    value = value.strip()
    if re.fullmatch(r"[0-9a-fA-F]{64}", value):
        return bytes.fromhex(value)
    return b""


def first_url(text: str) -> str:
    m = re.search(r"https?://[^\s,)]+", text)
    return m.group(0) if m else ""


def tex_to_search_text(tex: str) -> str:
    global LAST_TEXT_EXTRACTOR
    for cmd in (["opendetex"], ["/Library/TeX/texbin/detex"], ["detex"]):
        try:
            proc = subprocess.run(
                cmd,
                input=tex,
                text=True,
                check=True,
                capture_output=True,
            )
            cleaned = re.sub(r"\s+", " ", proc.stdout).strip()
            if cleaned:
                LAST_TEXT_EXTRACTOR = " ".join(cmd)
                return cleaned
        except (FileNotFoundError, subprocess.CalledProcessError):
            pass

    LAST_TEXT_EXTRACTOR = "libangel-regex-fallback"
    tex = re.sub(r"%.*", "", tex)
    tex = re.sub(r"\\cite\{[^}]*\}", "", tex)
    tex = re.sub(r"\\[a-zA-Z]+\*?(?:\[[^\]]*\])?(?:\{([^{}]*)\})?", r"\1", tex)
    tex = tex.replace("---", " ")
    tex = tex.replace("--", " ")
    tex = re.sub(r"[{}$]", " ", tex)
    tex = re.sub(r"\s+", " ", tex)
    return tex.strip()


PREIMAGE_RECIPE_V2 = "title+body/v2"


def positive_issued_time(value: str | int) -> int:
    issued = int(value)
    if not 0 < issued < 2**64:
        raise ValueError("card issuance time must be a positive uint64 timestamp")
    return issued


def embedding_source_text(
    segments: TextSegments, extracted_body: str = "", *,
    recipe: str = PREIMAGE_RECIPE_V2, include_title: bool = True,
) -> str:
    body = clean_embedding_text(extracted_body or segments.body)
    if body:
        if recipe == "body/v1" or not include_title:
            return body
        return clean_embedding_text(f"{segments.title}\n\n{body}")
    title = segments.title if recipe == "body/v1" or include_title else ""
    return clean_embedding_text(f"{title}\n\n{segments.abstract}\n\n{segments.keywords}")


def clean_embedding_text(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


@dataclass(frozen=True)
class Chunk:
    text: str
    token_start: int
    token_end: int
    kind: str = "body"
    section_path: tuple[str, ...] = ()
    char_span: tuple[int, int] | None = None


@dataclass(frozen=True)
class ChunkPlan:
    chunks: list[Chunk]
    max_body_tokens: int
    version: int = 1

    @property
    def texts(self) -> list[str]:
        return [chunk.text for chunk in self.chunks]

    @property
    def token_counts(self) -> list[int]:
        return [chunk.token_end - chunk.token_start for chunk in self.chunks]

    @property
    def spec(self) -> str:
        return f"fixed:{self.max_body_tokens}"


def load_embedding_model(model_name: str, device: str | None = None):
    try:
        from sentence_transformers import SentenceTransformer
    except ImportError as exc:
        raise ValueError("Embedding requires sentence-transformers; use --no-embed for text-only cards") from exc
    return SentenceTransformer(model_name) if device is None else SentenceTransformer(model_name, device=device)


def body_tokens_for(model) -> int:
    body_tokens = min(480, (model.max_seq_length or 512) - 2)
    if body_tokens < 1:
        raise ValueError("Embedding model must have room for at least one body token")
    return body_tokens


def plan_chunks(prepared, tokenizer, spec: str) -> ChunkPlan:
    """Resolve the fixed-window chunker for a prepared card or an existing preimage."""
    kind, _, limit = spec.partition(":")
    if kind != "fixed" or not limit.isdecimal() or int(limit) < 1:
        raise ValueError(f"Unsupported chunker {spec!r}")
    max_body_tokens = int(limit)
    text = prepared if isinstance(prepared, str) else prepared.preimage
    if tokenizer is None:
        raise ValueError("Embedding model did not expose a tokenizer")
    original_model_max_length = getattr(tokenizer, "model_max_length", 512)
    tokenizer.model_max_length = max(original_model_max_length, 1_000_000)
    offsets = None
    try:
        if not isinstance(prepared, str) and getattr(tokenizer, "is_fast", False):
            encoded = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True, truncation=False)
            token_ids, offsets = encoded["input_ids"], encoded["offset_mapping"]
        else:
            token_ids = tokenizer.encode(text, add_special_tokens=False)
    finally:
        tokenizer.model_max_length = original_model_max_length

    body_start = 0
    body_positions: list[int] = []
    if offsets is not None:
        body = clean_embedding_text(prepared.extracted_text)
        if body and text.endswith(body):
            body_start = len(text) - len(body)
            for word in re.finditer(r"\S+", prepared.extracted_text):
                if body_positions:
                    body_positions.append(word.start() - 1)
                body_positions.extend(range(word.start(), word.end()))
    chunks = []
    for start in range(0, len(token_ids) or 1, max_body_tokens):
        end = min(start + max_body_tokens, len(token_ids))
        decoded = tokenizer.decode(token_ids[start:end], skip_special_tokens=True, clean_up_tokenization_spaces=False)
        chunk_kind, span = "body", None
        if offsets and body_positions:
            left, right = offsets[start][0], offsets[end - 1][1]
            if right <= body_start:
                chunk_kind = "title"
            else:
                first, last = max(0, left - body_start), right - body_start - 1
                if 0 <= first <= last < len(body_positions):
                    span = (body_positions[first], body_positions[last] + 1)
        chunks.append(Chunk(decoded, start, end, chunk_kind, char_span=span))
    return ChunkPlan(chunks, max_body_tokens)


def reduce_mean_tokw(chunk_vectors, token_counts):
    import numpy as np

    weights = np.array([max(1, count) for count in token_counts], dtype=np.float32)
    vector = np.average(chunk_vectors, axis=0, weights=weights)
    norm = float(np.linalg.norm(vector))
    if not np.isfinite(norm) or norm == 0.0:
        raise ValueError("Embedding vector must have finite, nonzero norm")
    return vector / norm


def vector_to_f16le(vector) -> bytes:
    return b"".join(struct.pack("<e", float(value)) for value in vector)


def embedding_policy_meta(model_name, plan, vector, embedding, text, *, recipe="body/v1") -> dict[str, Any]:
    profile = lookup_embedding_profile(model_name)
    if profile is None:
        raise ValueError(f"No embedding profile registered for {model_name}; known: {', '.join(EMBEDDING_PROFILES)}")
    profile_id, expected_dim, mode = profile
    if len(vector) != expected_dim:
        raise ValueError(f"{model_name} returned {len(vector)} dimensions, expected {expected_dim}")
    return {
        "embedding_mode": mode,
        "embedding_status": "provisional-long-body-reduction",
        "reduction_policy": "producer-choice until the TACL pooling study pins a reduction",
        "embedding_profile_id": profile_id,
        "model": model_name,
        "dim": len(vector),
        "pooling": (
            f"Producer-choice provisional reduction: token chunks of {plan.max_body_tokens} body tokens; "
            "encode each chunk with normalize_embeddings=True; token-count weighted mean; final L2 normalize"
        ),
        "normalization": "Chunk vectors and final pooled vector are L2-normalized",
        "chunking": {
            "tokenizer": "model tokenizer",
            "add_special_tokens": False,
            "max_body_tokens_per_chunk": plan.max_body_tokens,
            "stride": 0,
            "chunk_count": len(plan.texts),
            "token_count": sum(plan.token_counts),
            **({"spec": plan.spec, "version": plan.version} if recipe != "body/v1" else {}),
            "chunk_token_counts": plan.token_counts,
        },
        **({"preimage_recipe": recipe} if recipe != "body/v1" else {}),
        "encoding": "IEEE-754 binary16 little-endian",
        "bytes": len(embedding),
        "source_text_sha256": sha256_hex(text.encode("utf-8")),
        "embedding_sha256": sha256_hex(embedding),
    }


def document_embedding_f16le(text: str, model_name: str, model=None, *, recipe="body/v1", legacy_window=False) -> tuple[bytes, dict[str, Any]]:
    if lookup_embedding_profile(model_name) is None:
        raise ValueError(f"No embedding profile registered for {model_name}; known: {', '.join(EMBEDDING_PROFILES)}")
    if model is None:
        model = load_embedding_model(model_name)
    window = 480 if legacy_window else body_tokens_for(model)
    plan = plan_chunks(text, getattr(model, "tokenizer", None), f"fixed:{window}")
    chunk_vectors = model.encode(plan.texts, normalize_embeddings=True, convert_to_numpy=True)
    vector = reduce_mean_tokw(chunk_vectors, plan.token_counts)
    embedding = vector_to_f16le(vector)
    return embedding, embedding_policy_meta(model_name, plan, vector, embedding, text, recipe=recipe)


def first_body_paragraph(clean_text_value: str) -> str:
    for para in re.split(r"\n\s*\n", clean_text_value):
        para = re.sub(r"\s+", " ", para).strip()
        if len(para) >= 80 and not para.lower().startswith("two drops of water"):
            return para
    return re.sub(r"\s+", " ", clean_text_value).strip()[:600]


def build_segments(project: dict[str, Any], tex: str, args: argparse.Namespace) -> TextSegments:
    title = project.get("title") or "Two Drops of Water"
    clean_body = tex_to_search_text(tex)
    abstract = args.abstract or project.get("abstract") or project.get("description") or first_body_paragraph(clean_body)
    keywords = args.keywords or project.get("keywords") or ""
    if isinstance(keywords, list):
        keywords = ", ".join(keywords)
    classification = args.classification or project.get("classification") or "cs.CY; cs.AI"
    return TextSegments(title=title, abstract=abstract, keywords=keywords, classification=classification, body=clean_body)


def load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def make_card(args: argparse.Namespace) -> tuple[bytes, dict[str, Any]]:
    bundle = Path(args.bundle)
    bundle_bytes = bundle.read_bytes()
    bundle_sha = sha256_bytes(bundle_bytes)
    content_policy = load_content_policy(
        args.content_policy,
        name=args.policy_name,
        allow_doc_vector=bool_override(args.allow_doc_vector, args.no_doc_vector or args.no_embedding),
        allow_text_prefix=bool_override(args.allow_text_prefix, args.no_text_prefix),
        allow_ocr=bool_override(args.allow_ocr, args.no_ocr),
        max_text_prefix_chars=args.max_text_prefix_chars,
    )

    with zipfile.ZipFile(bundle, "r") as zf:
        project_bytes = read_zip_member(zf, "project.yaml")
        tex_bytes = read_zip_member(zf, "src/two_drops_of_water.tex")
        pdf_bytes = read_zip_member(zf, "src/two_drops_of_water.pdf")
        try:
            manifest_bytes = zf.read("manifest.json")
        except KeyError:
            manifest_bytes = b""

    project_text = project_bytes.decode("utf-8")
    tex_text = tex_bytes.decode("utf-8")
    project = parse_simple_yaml(project_text)

    codex_prov = load_json(Path(args.codex_provenance)) if args.codex_provenance else None
    claude_prov = load_json(Path(args.claude_provenance)) if args.claude_provenance else None
    provenances = [p for p in (claude_prov, codex_prov) if p]
    for prov in provenances:
        got = prov["signed_artifact"]["sha256"]
        if got != bundle_sha.hex():
            raise SystemExit(f"provenance {prov['signer']['name']} signs {got}, not bundle {bundle_sha.hex()}")

    schema_sha = sha256_bytes(Path(args.schema).read_bytes()) if args.schema else b"\0" * 32
    issued = None if args.card_issued_unix is None else positive_issued_time(args.card_issued_unix)
    if issued is None and provenances:
        issued = max(iso_to_unix(p["entropy_sources"]["timestamp_utc"]) for p in provenances)
    if issued is None:
        issued = DEFAULT_ISSUED_UNIX

    work_created = args.work_created_unix if args.work_created_unix is not None else issued
    work_revised = args.work_revised_unix if args.work_revised_unix is not None else issued

    authors = project.get("authors") or []
    signer_records = []
    for prov in provenances:
        key_hex = prov["key"]["public_key_hex"]
        signer_records.append({
            "name": prov["signer"]["name"],
            "provider": prov["signer"].get("provider", ""),
            "fingerprint_prefix": prov["key"]["fingerprint_prefix"],
            "public_key_sha256": sha256_hex(bytes.fromhex(key_hex)),
        })
    author_list_sha = sha256_bytes(canonical_json_bytes({
        "authors": authors,
        "signers": signer_records,
    }))

    if claude_prov:
        primary_key_hex = claude_prov["key"]["public_key_hex"]
    elif provenances:
        primary_key_hex = provenances[0]["key"]["public_key_hex"]
    else:
        primary_key_hex = ""
    primary_author_fpr = sha256_bytes(bytes.fromhex(primary_key_hex)) if primary_key_hex else b"\0" * 32

    swarm_ref = extract_hex_reference(args.swarm_reference or project.get("swarm_v2_reference", ""))
    ipfs_cid = args.ipfs_cid or project.get("ipfs_cid", "")
    ipns_name = args.ipns_name or ""
    http_candidates = [u.strip() for u in args.http_hint.split(",") if u.strip()]
    if not http_candidates:
        http_candidates = re.findall(r"https?://[^\s,)]+", project_text)
    http_hint = sorted(http_candidates)[0] if http_candidates else first_url(project_text)
    locators = {
        "swarm_reference": swarm_ref.hex() if swarm_ref else "",
        "ipfs_cid": ipfs_cid,
        "ipns_name": ipns_name,
        "http_hint": http_hint,
        "http_mirrors": sorted(http_candidates),
    }
    locator_set_sha = sha256_bytes(canonical_json_bytes(locators))

    if args.issuer_key_file:
        loaded = serialization.load_pem_private_key(Path(args.issuer_key_file).read_bytes(), password=None)
        if not isinstance(loaded, Ed25519PrivateKey):
            raise SystemExit(f"{args.issuer_key_file}: not an Ed25519 private key")
        issuer_private, issuer_key_kind = loaded, "release-key-file"
    else:
        # The seed label is public (it is written to the sidecar), so this key
        # is reproducible by anyone: a test signature, not an issuer identity.
        issuer_private, issuer_key_kind = deterministic_private_key(args.issuer_seed), "deterministic-test-seed"
        print("warning: signing with the deterministic test seed; the signature is forgeable by design "
              "(pass --issuer-key-file for release signing)", file=sys.stderr)
    segments = build_segments(project, tex_text, args)
    full_body = segments.body
    segments = TextSegments(
        title=segments.title,
        abstract=segments.abstract,
        keywords=segments.keywords,
        classification=segments.classification,
        body=clamp_text_prefix(segments.body, content_policy),
    )
    # The document vector is computed over the full extracted text; the
    # content-policy clamp applies only to the human-readable card prefix.
    recipe = PREIMAGE_RECIPE_V2 if content_policy.get("allow_doc_vector") else "body/v1"
    embed_text = embedding_source_text(segments, full_body, recipe=recipe)
    if not content_policy.get("allow_doc_vector"):
        embedding = b""
        embedding_profile_id = 0
        embedding_policy = {
            "embedding_mode": "none",
            "reason": "Content policy disabled document-vector extraction.",
            "deterministic": True,
        }
    else:
        embedding, embedding_policy = document_embedding_f16le(embed_text, args.embedding_model, recipe=recipe)
        embedding_profile_id = embedding_policy["embedding_profile_id"]

    inp = CardInput(
        card_issued_unix=issued,
        work_created_unix=work_created,
        work_revised_unix=work_revised,
        sequence=args.sequence,
        arena_class=CLASS_TEXT,
        size_class=SIZE_MB,
        schema_sha256=schema_sha,
        object_sha256=bundle_sha,
        source_or_manifest_sha256=sha256_bytes(manifest_bytes) if manifest_bytes else b"\0" * 32,
        issuer_private_key=issuer_private,
        responsible_orcid=project.get("orcid", ""),
        author_count=len(authors) if isinstance(authors, list) else 0,
        classification_count=4,
        url_count=sum(1 for v in locators.values() if v),
        primary_author_fpr=primary_author_fpr,
        author_list_sha256=author_list_sha,
        license_id=args.license_id,
        swarm_reference=swarm_ref,
        ipfs_cid=ipfs_cid,
        ipns_name=ipns_name,
        http_hint=http_hint,
        locator_set_sha256=locator_set_sha,
        text=segments,
        embedding=embedding,
        embedding_profile_id=embedding_profile_id,
    )
    unsigned, pack_meta = pack_unsigned_card(inp)
    signed = sign_card(unsigned, issuer_private)
    verify_meta = verify_card(signed)
    meta = {
        "schema": "libangel-cxcc-mint-v1",
        "artifact": {
            "path": str(bundle),
            "sha256": bundle_sha.hex(),
            "project_yaml_sha256": sha256_hex(project_bytes),
            "manifest_json_sha256": sha256_hex(manifest_bytes) if manifest_bytes else "",
            "tex_sha256": sha256_hex(tex_bytes),
            "pdf_sha256": sha256_hex(pdf_bytes),
        },
        "cxcc": {
            "card_bytes": len(signed),
            "card_id": card_id(signed).hex(),
            "card_content_id": card_content_id(signed).hex(),
            **pack_meta,
            **verify_meta,
        },
        "issuer": {
            "seed_label": args.issuer_seed if issuer_key_kind == "deterministic-test-seed" else "",
            "key_kind": issuer_key_kind,
            "key_note": ("Private key derived from the public seed label; forgeable by design. "
                         "The signature attests reproducibility, not issuer identity."
                         if issuer_key_kind == "deterministic-test-seed" else
                         "Release key loaded from file; verify the public key through an authenticated channel."),
            "public_key_pem": public_key_pem(issuer_private).strip(),
        },
        "locators": locators,
        "authors": authors,
        "signer_records": signer_records,
        "text_segments": {
            "text_profile": DEFAULT_TEXT_PROFILE,
            "text_extractor": LAST_TEXT_EXTRACTOR,
            "title": segments.title,
            "abstract": segments.abstract,
            "keywords": segments.keywords,
            "classification": segments.classification,
            "embedding_preimage": embed_text,
            "embedding_preimage_sha256": sha256_hex(embed_text.encode("utf-8")),
        },
        "policy": {
            **embedding_policy,
            "deterministic": True,
        },
        "content_policy": content_policy,
    }
    return signed, meta


def main() -> None:
    parser = argparse.ArgumentParser(description="Mint a 4096-byte CXCC catalog card")
    parser.add_argument("--bundle", required=True)
    parser.add_argument("--codex-provenance")
    parser.add_argument("--claude-provenance")
    parser.add_argument("--schema")
    parser.add_argument("--out-card", required=True)
    parser.add_argument("--out-meta", required=True)
    parser.add_argument("--issuer-seed", default=DEFAULT_ISSUER_SEED)
    parser.add_argument("--issuer-key-file",
                        help="PEM-encoded Ed25519 private key for release signing; without it the "
                             "deterministic test seed is used and the signature is forgeable by design")
    parser.add_argument("--sequence", type=int, default=1)
    parser.add_argument("--card-issued-unix", type=positive_issued_time)
    parser.add_argument("--work-created-unix", type=int)
    parser.add_argument("--work-revised-unix", type=int)
    parser.add_argument("--swarm-reference", default="")
    parser.add_argument("--ipfs-cid", default="")
    parser.add_argument("--ipns-name", default="")
    parser.add_argument("--http-hint", default="")
    parser.add_argument("--license-id", default="CC0-1.0")
    parser.add_argument("--abstract", default="")
    parser.add_argument("--keywords", default="")
    parser.add_argument("--classification", default="")
    parser.add_argument("--embedding-model", default=DEFAULT_EMBEDDING_MODEL)
    parser.add_argument("--content-policy", help="JSON content extraction policy")
    parser.add_argument("--policy-name")
    parser.add_argument("--max-text-prefix-chars", type=int)
    parser.add_argument("--allow-text-prefix", action="store_true")
    parser.add_argument("--no-text-prefix", action="store_true")
    parser.add_argument("--allow-doc-vector", action="store_true")
    parser.add_argument("--no-doc-vector", action="store_true")
    parser.add_argument("--allow-ocr", action="store_true")
    parser.add_argument("--no-ocr", action="store_true")
    parser.add_argument("--no-embedding", action="store_true")
    args = parser.parse_args()

    try:
        card, meta = make_card(args)
    except ValueError as exc:
        parser.error(str(exc))
    out_card = Path(args.out_card)
    out_meta = Path(args.out_meta)
    out_card.parent.mkdir(parents=True, exist_ok=True)
    out_meta.parent.mkdir(parents=True, exist_ok=True)
    out_card.write_bytes(card)
    out_meta.write_text(json.dumps(meta, indent=2, ensure_ascii=False, sort_keys=True) + "\n", encoding="utf-8")
    print(f"wrote {out_card}")
    print(f"wrote {out_meta}")
    print(f"card_id={meta['cxcc']['card_id']}")
    print(f"card_content_id={meta['cxcc']['card_content_id']}")
    print(f"issuer_fingerprint={meta['cxcc']['issuer_fingerprint_prefix']}")


if __name__ == "__main__":
    main()
