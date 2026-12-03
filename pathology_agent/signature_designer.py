from __future__ import annotations

import copy
import hashlib
import json
import logging
import re
from pathlib import Path
from typing import Any

from pathology_agent.io_utils import ensure_dir, save_json


_SIGNATURE_DESIGNER_VERSION = 6

_BUILTIN_GENE_ALIASES: dict[str, str] = {
    "AR-V7": "AR",
    "B7-H1": "CD274",
    "B7H1": "CD274",
    "BCL-2": "BCL2",
    "BCL-6": "BCL6",
    "CAIX": "CA9",
    "C-ERBB-2": "ERBB2",
    "C-ERBB2": "ERBB2",
    "CD45": "PTPRC",
    "CDX-2": "CDX2",
    "CK5": "KRT5",
    "CK6": "KRT6",
    "E-CADHERIN": "CDH1",
    "ER": "ESR1",
    "ER-ALPHA": "ESR1",
    "ERALPHA": "ESR1",
    "GATA-3": "GATA3",
    "HER-2": "ERBB2",
    "HER2": "ERBB2",
    "KI-67": "MKI67",
    "KI67": "MKI67",
    "LCA": "PTPRC",
    "MUC-1": "MUC1",
    "NEU": "ERBB2",
    "NKX2.1": "NKX2-1",
    "P40": "TP63",
    "P53": "TP53",
    "P63": "TP63",
    "PD-1": "PDCD1",
    "PD-L1": "CD274",
    "PD-L2": "PDCD1LG2",
    "PD1": "PDCD1",
    "PDL1": "CD274",
    "PDL2": "PDCD1LG2",
    "PGR": "PGR",
    "PR": "PGR",
    "SOX-10": "SOX10",
    "TROP-2": "TACSTD2",
    "TROP2": "TACSTD2",
    "TTF-1": "NKX2-1",
    "TTF1": "NKX2-1",
}


class SignatureDesigner:
    """LLM-generated task-specific STPath signature designer."""

    def __init__(self, llm: Any, config: dict[str, Any]):
        self.llm = llm
        self.config = config
        self.designer_config = config.get("signature_designer", {})
        raw_frozen = self.designer_config.get("frozen_signatures", {})
        self.frozen_signatures = raw_frozen if isinstance(raw_frozen, dict) else {}
        self.enabled = bool(self.designer_config.get("enabled", False))
        self.replace_configured = bool(self.designer_config.get("replace_configured_signatures", True))
        self.fallback_to_configured = bool(self.designer_config.get("fallback_to_configured", True))
        self.max_signatures = int(self.designer_config.get("max_signatures", 8))
        self.max_genes_per_signature = int(self.designer_config.get("max_genes_per_signature", 8))
        self.min_genes_per_signature = int(self.designer_config.get("min_genes_per_signature", 1))
        self.cache_enabled = bool(self.designer_config.get("cache", True))
        self.canonicalize_gene_aliases = bool(self.designer_config.get("canonicalize_gene_aliases", True))
        self.repair_enabled = bool(self.designer_config.get("repair_enabled", True))
        self.repair_missing_fraction_threshold = float(
            self.designer_config.get("repair_missing_fraction_threshold", 0.4)
        )
        self.repair_min_missing_genes = int(self.designer_config.get("repair_min_missing_genes", 1))
        self.logger = logging.getLogger("pathology_agent.signature_designer")
        self._memory_cache: dict[str, dict[str, Any]] = {}
        self._available_symbols: dict[str, str] | None = None

    def resolve_signatures(
        self,
        task: str,
        output_dir: str | Path,
        configured_signatures: dict[str, Any],
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        if self.frozen_signatures:
            frozen = self._normalize_frozen_signatures(self.frozen_signatures)
            result = {
                "enabled": self.enabled,
                "source": self.designer_config.get("frozen_signature_source", "learned_frozen_signatures"),
                "frozen": True,
                "active_signature_count": len(frozen),
                "active_signatures": copy.deepcopy(frozen),
            }
            if self.designer_config.get("frozen_signature_provenance"):
                result["provenance"] = copy.deepcopy(self.designer_config["frozen_signature_provenance"])
            return frozen, result
        if not self.enabled:
            return copy.deepcopy(configured_signatures), {
                "enabled": False,
                "source": "configured_signatures",
                "active_signature_count": len(configured_signatures),
            }

        output_path = Path(output_dir)
        cache_key = self._cache_key(task)
        try:
            result = self._load_or_design(task=task, cache_key=cache_key, output_dir=output_path)
            active_signatures = self._active_signatures(result, configured_signatures)
            if not active_signatures:
                raise RuntimeError("LLM signature designer produced no usable STPath signatures")
            result["active_signature_count"] = len(active_signatures)
            result["active_signatures"] = active_signatures
            return active_signatures, result
        except Exception as exc:
            self.logger.error("LLM signature designer failed: %s", exc, exc_info=True)
            if not self.fallback_to_configured:
                raise
            fallback = copy.deepcopy(configured_signatures)
            return fallback, {
                "enabled": True,
                "source": "configured_signatures_fallback",
                "error": str(exc),
                "active_signature_count": len(fallback),
                "active_signatures": fallback,
            }

    def _normalize_frozen_signatures(self, signatures: dict[str, Any]) -> dict[str, Any]:
        normalized = {}
        for raw_name, raw_specification in signatures.items():
            name = _safe_signature_name(raw_name)
            if not name or not isinstance(raw_specification, dict):
                continue
            genes = raw_specification.get("genes", [])
            if not isinstance(genes, list):
                continue
            clean_genes = _unique_values(
                gene
                for gene in (_safe_gene_symbol(value) for value in genes)
                if gene
            )
            if not clean_genes:
                continue
            specification = copy.deepcopy(raw_specification)
            specification["genes"] = clean_genes
            specification["aggregation"] = str(specification.get("aggregation") or "mean")
            specification["source"] = self.designer_config.get(
                "frozen_signature_source", "learned_frozen_signature_catalog")
            normalized[name] = specification
        if not normalized:
            raise ValueError("signature_designer.frozen_signatures contains no usable signatures")
        return normalized

    def save_result(self, output_dir: str | Path, result: dict[str, Any], active_signatures: dict[str, Any]) -> None:
        stpath_dir = Path(output_dir) / "stpath"
        ensure_dir(stpath_dir)
        save_json(result, stpath_dir / "signature_designer_result.json")
        save_json(active_signatures, stpath_dir / "active_signatures.json")

    def _load_or_design(self, task: str, cache_key: str, output_dir: Path) -> dict[str, Any]:
        if cache_key in self._memory_cache:
            cached = copy.deepcopy(self._memory_cache[cache_key])
            cached["cache_hit"] = "memory"
            return self._refresh_task_metadata(cached, task)

        cache_path = self._cache_path(cache_key, output_dir)
        if self.cache_enabled and cache_path.exists():
            with cache_path.open("r", encoding="utf-8") as handle:
                cached = json.load(handle)
            if (
                isinstance(cached, dict)
                and cached.get("cache_key") == cache_key
                and cached.get("cache_identity") == self._cache_identity(task)
            ):
                cached = self._cache_payload(cached, task)
                self._memory_cache[cache_key] = copy.deepcopy(cached)
                cached["cache_hit"] = "disk"
                return self._refresh_task_metadata(cached, task)
            self.logger.warning("Ignoring signature cache with mismatched identity: %s", cache_path)

        llm_result = self.llm.design_signatures(
            task=task,
            max_signatures=self.max_signatures,
            max_genes_per_signature=self.max_genes_per_signature,
        )
        result = self._normalize_result(llm_result, task=task, stage="initial")
        result = self._repair_if_needed(result, task=task)
        result["cache_key"] = cache_key
        result["cache_hit"] = False
        result = self._refresh_task_metadata(result, task)

        cache_payload = self._cache_payload(result, task)
        if self.cache_enabled:
            ensure_dir(cache_path.parent)
            save_json(cache_payload, cache_path)
        self._memory_cache[cache_key] = copy.deepcopy(cache_payload)
        return result

    def _refresh_task_metadata(self, result: dict[str, Any], task: str) -> dict[str, Any]:
        cache_hit = result.get("cache_hit")
        if cache_hit:
            _strip_key_recursive(result, "expected_direction_key_mappings")
        result["task"] = task
        result["task_options_by_label"] = _parse_task_options(task)
        result["cache_task_key"] = _task_key_from_text(task)
        result["cache_option_texts"] = sorted(_parse_task_options(task).values())
        result["cache_identity"] = self._cache_identity(task)
        result["cache_metadata_refreshed"] = bool(cache_hit)
        result["option_direction_key_policy"] = (
            "expected_direction_by_class keys are option text/class content, not option labels; "
            "current task_options_by_label is refreshed per case after cache lookup"
        )
        return result

    def _cache_payload(self, result: dict[str, Any], task: str) -> dict[str, Any]:
        payload = copy.deepcopy(result)
        payload.pop("task", None)
        payload.pop("task_options_by_label", None)
        payload.pop("cache_hit", None)
        payload["cache_payload_version"] = 2
        payload["cache_identity"] = self._cache_identity(task)
        payload["cache_task_key"] = _task_key_from_text(task)
        payload["cache_option_texts"] = sorted(_parse_task_options(task).values())
        payload["cache_metadata_policy"] = (
            "Cache stores reusable signature design only. Per-case task text and option-letter mapping "
            "are injected after cache lookup."
        )
        _strip_key_recursive(payload, "expected_direction_key_mappings")
        return payload

    def _active_signatures(
        self,
        designer_result: dict[str, Any],
        configured_signatures: dict[str, Any],
    ) -> dict[str, Any]:
        designed = {
            str(item["name"]): {
                "genes": list(item["available_genes"]),
                "aggregation": item.get("aggregation", "mean"),
                "rationale": item.get("rationale", ""),
                "source": "llm_signature_designer",
            }
            for item in designer_result.get("filtered_signatures", [])
            if item.get("available_genes")
        }
        if self.replace_configured:
            return designed
        merged = copy.deepcopy(configured_signatures)
        merged.update(designed)
        return merged

    def _normalize_result(self, llm_result: dict[str, Any], task: str, stage: str) -> dict[str, Any]:
        raw_signatures = llm_result.get("signatures", [])
        if not isinstance(raw_signatures, list):
            raw_signatures = []
        available_symbols = self._load_available_symbols()
        option_text_by_label = _parse_task_options(task)
        filtered = []
        rejected = []
        seen_names: set[str] = set()

        for index, raw_signature in enumerate(raw_signatures[: self.max_signatures], start=1):
            if not isinstance(raw_signature, dict):
                rejected.append({"index": index, "reason": "signature is not an object"})
                continue

            name = _safe_signature_name(raw_signature.get("name") or f"llm_signature_{index}")
            if not name:
                name = f"llm_signature_{index}"
            base_name = name
            suffix = 2
            while name in seen_names:
                name = f"{base_name}_{suffix}"
                suffix += 1
            seen_names.add(name)

            genes = raw_signature.get("genes", [])
            if not isinstance(genes, list):
                genes = []
            requested_genes = [_safe_gene_symbol(gene) for gene in genes[: self.max_genes_per_signature]]
            requested_genes = [gene for gene in requested_genes if gene]
            gene_resolution = self._resolve_genes(requested_genes, available_symbols)
            available_genes = _unique_values(
                item["resolved_gene"] for item in gene_resolution if item.get("status") == "available"
            )
            missing_genes = [item["requested_gene"] for item in gene_resolution if item.get("status") == "missing"]
            alias_mappings = [
                {
                    "requested_gene": item["requested_gene"],
                    "resolved_gene": item["resolved_gene"],
                    "match_type": item["match_type"],
                }
                for item in gene_resolution
                if item.get("status") == "available" and item.get("requested_gene") != item.get("resolved_gene")
            ]
            missing_fraction = _missing_fraction(requested_genes, missing_genes)
            original_name = _safe_signature_name(raw_signature.get("original_name"))
            expected_direction, expected_direction_key_mappings = _normalize_expected_direction_by_option_text(
                raw_signature.get("expected_direction_by_class", {}),
                option_text_by_label,
            )
            if len(available_genes) < self.min_genes_per_signature:
                rejected.append(
                    {
                        "name": name,
                        "original_name": original_name,
                        "requested_genes": requested_genes,
                        "available_genes": available_genes,
                        "missing_genes": missing_genes,
                        "alias_mappings": alias_mappings,
                        "gene_resolution": gene_resolution,
                        "missing_fraction": missing_fraction,
                        "expected_direction_by_class": expected_direction,
                        "expected_direction_key_mappings": expected_direction_key_mappings,
                        "reason": "no usable STPath genes after vocabulary filtering",
                    }
                )
                continue

            aggregation = str(raw_signature.get("aggregation", "mean")).lower().strip()
            if aggregation not in {"mean", "sum", "max"}:
                aggregation = "mean"
            filtered.append(
                {
                    "name": name,
                    "original_name": original_name,
                    "requested_genes": requested_genes,
                    "available_genes": available_genes,
                    "missing_genes": missing_genes,
                    "alias_mappings": alias_mappings,
                    "gene_resolution": gene_resolution,
                    "missing_fraction": missing_fraction,
                    "aggregation": aggregation,
                    "rationale": _short_text(raw_signature.get("rationale")),
                    "expected_direction_by_class": expected_direction,
                    "expected_direction_key_mappings": expected_direction_key_mappings,
                }
            )

        return {
            "enabled": True,
            "source": "llm_signature_designer",
            "designer_version": _SIGNATURE_DESIGNER_VERSION,
            "stage": stage,
            "task": task,
            "task_options_by_label": option_text_by_label,
            "option_direction_key_policy": "expected_direction_by_class keys are normalized to option text/class content, not option labels",
            "raw_signature_count": len(raw_signatures),
            "filtered_signature_count": len(filtered),
            "filtered_signatures": filtered,
            "rejected_signatures": rejected,
        }

    def _repair_if_needed(self, result: dict[str, Any], task: str) -> dict[str, Any]:
        if not self.repair_enabled:
            result["repair"] = {"enabled": False, "attempted": False}
            return result

        targets = self._repair_targets(result)
        if not targets:
            result["repair"] = {
                "enabled": True,
                "attempted": False,
                "reason": "no signature exceeded missing-gene repair thresholds",
            }
            return result

        try:
            repair_llm_result = self.llm.repair_signatures(
                task=task,
                signature_repair_requests=targets,
                max_genes_per_signature=self.max_genes_per_signature,
            )
            repair_result = self._normalize_result(repair_llm_result, task=task, stage="repair")
            return self._merge_repair_result(result, repair_result, targets)
        except Exception as exc:
            self.logger.warning("LLM signature repair failed; keeping initial filtered signatures: %s", exc)
            result["repair"] = {
                "enabled": True,
                "attempted": True,
                "target_count": len(targets),
                "targets": targets,
                "error": str(exc),
            }
            return result

    def _repair_targets(self, result: dict[str, Any]) -> list[dict[str, Any]]:
        targets: list[dict[str, Any]] = []
        candidates = list(result.get("filtered_signatures", [])) + list(result.get("rejected_signatures", []))
        for item in candidates:
            if not isinstance(item, dict):
                continue
            requested_genes = [str(gene) for gene in item.get("requested_genes", []) if str(gene).strip()]
            missing_genes = [str(gene) for gene in item.get("missing_genes", []) if str(gene).strip()]
            available_genes = [str(gene) for gene in item.get("available_genes", []) if str(gene).strip()]
            missing_fraction = float(item.get("missing_fraction", _missing_fraction(requested_genes, missing_genes)))
            no_usable_genes = len(available_genes) < self.min_genes_per_signature
            too_many_missing = (
                len(missing_genes) >= self.repair_min_missing_genes
                and missing_fraction >= self.repair_missing_fraction_threshold
            )
            if not requested_genes or not (no_usable_genes or too_many_missing):
                continue
            targets.append(
                {
                    "name": item.get("name"),
                    "requested_genes": requested_genes,
                    "available_genes": available_genes,
                    "missing_genes": missing_genes,
                    "alias_mappings": item.get("alias_mappings", []),
                    "missing_fraction": missing_fraction,
                    "rationale": item.get("rationale", ""),
                    "expected_direction_by_class": item.get("expected_direction_by_class", {}),
                }
            )
        return targets[: self.max_signatures]

    def _merge_repair_result(
        self,
        initial_result: dict[str, Any],
        repair_result: dict[str, Any],
        targets: list[dict[str, Any]],
    ) -> dict[str, Any]:
        target_names = {str(target.get("name")) for target in targets if target.get("name")}
        repair_by_target: dict[str, dict[str, Any]] = {}
        repair_additions: list[dict[str, Any]] = []
        for item in repair_result.get("filtered_signatures", []):
            if not isinstance(item, dict):
                continue
            key = str(item.get("original_name") or item.get("name") or "")
            if key in target_names:
                repair_by_target[key] = item
            else:
                repair_additions.append(item)

        final_filtered: list[dict[str, Any]] = []
        replaced: list[str] = []
        kept_initial: list[str] = []
        unresolved: list[str] = []
        initial_filtered_by_name = {
            str(item.get("name")): item
            for item in initial_result.get("filtered_signatures", [])
            if isinstance(item, dict) and item.get("name")
        }

        for item in initial_result.get("filtered_signatures", []):
            if not isinstance(item, dict) or str(item.get("name")) in target_names:
                continue
            final_filtered.append(copy.deepcopy(item))

        for target in targets:
            name = str(target.get("name"))
            repaired = repair_by_target.get(name)
            initial_filtered = initial_filtered_by_name.get(name)
            if repaired:
                repaired = copy.deepcopy(repaired)
                repaired["repair_status"] = "repaired"
                repaired["initial_available_genes"] = target.get("available_genes", [])
                repaired["initial_missing_genes"] = target.get("missing_genes", [])
                final_filtered.append(repaired)
                replaced.append(name)
            elif initial_filtered:
                kept = copy.deepcopy(initial_filtered)
                kept["repair_status"] = "kept_initial_no_usable_repair"
                final_filtered.append(kept)
                kept_initial.append(name)
            else:
                unresolved.append(name)

        for item in repair_additions:
            if len(final_filtered) >= self.max_signatures:
                break
            added = copy.deepcopy(item)
            added["repair_status"] = "added_repair_signature"
            final_filtered.append(added)

        final_filtered = _dedupe_signature_entries(final_filtered)[: self.max_signatures]
        final_names = {str(item.get("name")) for item in final_filtered}
        final_rejected = [
            copy.deepcopy(item)
            for item in initial_result.get("rejected_signatures", [])
            if isinstance(item, dict)
            and str(item.get("name")) not in final_names
            and str(item.get("name")) not in replaced
        ]
        final_rejected.extend(copy.deepcopy(item) for item in repair_result.get("rejected_signatures", []))

        merged = copy.deepcopy(initial_result)
        merged["initial_filtered_signatures"] = initial_result.get("filtered_signatures", [])
        merged["initial_rejected_signatures"] = initial_result.get("rejected_signatures", [])
        merged["filtered_signatures"] = final_filtered
        merged["filtered_signature_count"] = len(final_filtered)
        merged["rejected_signatures"] = final_rejected
        merged["repair"] = {
            "enabled": True,
            "attempted": True,
            "target_count": len(targets),
            "targets": targets,
            "repair_filtered_signature_count": repair_result.get("filtered_signature_count", 0),
            "repair_rejected_signature_count": len(repair_result.get("rejected_signatures", [])),
            "replaced_signature_names": replaced,
            "kept_initial_signature_names": kept_initial,
            "unresolved_signature_names": unresolved,
        }
        return merged

    def _resolve_genes(
        self,
        genes: list[str],
        available_symbols: dict[str, str],
    ) -> list[dict[str, Any]]:
        resolved = []
        for gene in genes:
            canonical, match_type = self._resolve_gene(gene, available_symbols)
            if canonical:
                resolved.append(
                    {
                        "requested_gene": gene,
                        "resolved_gene": canonical,
                        "status": "available",
                        "match_type": match_type,
                    }
                )
            else:
                resolved.append(
                    {
                        "requested_gene": gene,
                        "resolved_gene": None,
                        "status": "missing",
                        "match_type": "missing",
                    }
                )
        return resolved

    def _resolve_gene(self, gene: str, available_symbols: dict[str, str]) -> tuple[str | None, str]:
        for key in _gene_lookup_keys(gene):
            canonical = available_symbols.get(key)
            if canonical:
                return canonical, "symbol" if canonical == gene else "canonicalized"
        return None, "missing"

    def _load_available_symbols(self) -> dict[str, str]:
        if self._available_symbols is not None:
            return self._available_symbols

        gene_voc_path = self.config.get("stpath", {}).get("gene_voc_path")
        if not gene_voc_path or not Path(str(gene_voc_path)).exists():
            self._available_symbols = {}
            return self._available_symbols

        with open(gene_voc_path, "r", encoding="utf-8") as handle:
            raw_mapping = json.load(handle)
        if not isinstance(raw_mapping, dict):
            self._available_symbols = {}
            return self._available_symbols

        symbols: dict[str, str] = {}

        def add_lookup_key(value: Any, canonical_symbol: str) -> None:
            for key in _gene_lookup_keys(value):
                symbols.setdefault(key, canonical_symbol)

        allowed = self.designer_config.get("available_gene_symbols")
        allowed = set(allowed) if allowed is not None else None
        for symbol, gene_id in raw_mapping.items():
            if allowed is not None and symbol not in allowed:
                continue
            text = str(symbol).strip()
            if text:
                add_lookup_key(text, text)
                if gene_id:
                    gene_id_text = str(gene_id).strip()
                    add_lookup_key(gene_id_text, text)
                    add_lookup_key(gene_id_text.split(".", maxsplit=1)[0], text)

        if self.canonicalize_gene_aliases:
            for alias, canonical_symbol in self._gene_aliases().items():
                canonical = self._resolve_canonical_symbol(canonical_symbol, symbols)
                if canonical:
                    add_lookup_key(alias, canonical)
        self._available_symbols = symbols
        return self._available_symbols

    def _resolve_canonical_symbol(self, value: Any, available_symbols: dict[str, str]) -> str | None:
        if isinstance(value, list):
            for item in value:
                canonical = self._resolve_canonical_symbol(item, available_symbols)
                if canonical:
                    return canonical
            return None
        for key in _gene_lookup_keys(value):
            canonical = available_symbols.get(key)
            if canonical:
                return canonical
        return None

    def _gene_aliases(self) -> dict[str, Any]:
        aliases: dict[str, Any] = {}
        if bool(self.designer_config.get("use_builtin_gene_aliases", True)):
            aliases.update(_BUILTIN_GENE_ALIASES)
        configured = self.designer_config.get("gene_aliases", {})
        if isinstance(configured, dict):
            for alias, canonical in configured.items():
                aliases[str(alias)] = canonical
        return aliases

    def _cache_identity(self, task: str) -> dict[str, Any]:
        identity = {
            "designer_version": _SIGNATURE_DESIGNER_VERSION,
            "task_key": _task_key_from_text(task),
            "task_context": _task_context_without_options(task),
            "option_texts": sorted(_parse_task_options(task).values()),
            "diagnosis_context": getattr(self.llm, "diagnosis_context", ""),
            "max_signatures": self.max_signatures,
            "max_genes_per_signature": self.max_genes_per_signature,
            "min_genes_per_signature": self.min_genes_per_signature,
            "canonicalize_gene_aliases": self.canonicalize_gene_aliases,
            "repair_enabled": self.repair_enabled,
            "repair_missing_fraction_threshold": self.repair_missing_fraction_threshold,
            "repair_min_missing_genes": self.repair_min_missing_genes,
            "gene_aliases": self._gene_aliases() if self.canonicalize_gene_aliases else {},
            "model": getattr(self.llm, "model", ""),
        }
        if "available_gene_symbols" in self.designer_config:
            identity["available_gene_symbols"] = sorted(self.designer_config["available_gene_symbols"])
        return identity

    def _cache_key(self, task: str) -> str:
        payload = self._cache_identity(task)
        return hashlib.sha1(json.dumps(payload, sort_keys=True, ensure_ascii=True).encode("utf-8")).hexdigest()[:16]

    def _cache_path(self, cache_key: str, output_dir: Path) -> Path:
        configured_dir = self.designer_config.get("cache_dir")
        if configured_dir:
            return Path(str(configured_dir)).expanduser() / f"{cache_key}.json"
        cache_root = output_dir.parent / "_signature_designer_cache"
        return cache_root / f"{cache_key}.json"


def compact_signature_catalog(signatures: dict[str, Any]) -> dict[str, Any]:
    compact = {}
    for name, signature in sorted(signatures.items()):
        if not isinstance(signature, dict):
            continue
        compact[str(name)] = {
            "genes": [str(gene) for gene in signature.get("genes", [])],
            "aggregation": signature.get("aggregation", "mean"),
            "source": signature.get("source", "configured"),
            "rationale": signature.get("rationale", ""),
        }
    return compact


def _safe_signature_name(value: Any) -> str:
    text = re.sub(r"[^A-Za-z0-9_]+", "_", str(value or "").strip().lower())
    text = re.sub(r"_+", "_", text).strip("_")
    return text[:80]


def _safe_gene_symbol(value: Any) -> str:
    text = str(value or "").strip()
    if not text:
        return ""
    if not re.match(r"^[A-Za-z0-9][A-Za-z0-9_.-]*$", text):
        return ""
    return text


def _gene_lookup_keys(value: Any) -> list[str]:
    text = str(value or "").strip()
    if not text:
        return []
    keys = [text, text.upper()]
    normalized = re.sub(r"[^A-Za-z0-9]+", "", text).upper()
    if normalized:
        keys.append(normalized)
    return _unique_values(keys)


def _unique_values(values: Any) -> list[str]:
    unique = []
    seen: set[str] = set()
    for value in values:
        text = str(value).strip()
        if text and text not in seen:
            unique.append(text)
            seen.add(text)
    return unique


def _missing_fraction(requested_genes: list[str], missing_genes: list[str]) -> float:
    if not requested_genes:
        return 1.0
    return len(missing_genes) / len(requested_genes)


def _dedupe_signature_entries(entries: list[dict[str, Any]]) -> list[dict[str, Any]]:
    deduped = []
    seen: set[str] = set()
    for item in entries:
        name = str(item.get("name") or "llm_signature").strip()
        if not name:
            name = "llm_signature"
        base_name = name
        suffix = 2
        while name in seen:
            name = f"{base_name}_{suffix}"
            suffix += 1
        copied = copy.deepcopy(item)
        copied["name"] = name
        seen.add(name)
        deduped.append(copied)
    return deduped


def _parse_task_options(task_text: str) -> dict[str, str]:
    options: dict[str, str] = {}
    in_options = False
    for line in str(task_text or "").splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        if stripped.lower().rstrip(":") == "options":
            in_options = True
            continue
        match = re.match(r"^([A-Za-z])[\.\)]\s*(.+?)\s*$", stripped)
        if match:
            options[match.group(1).upper()] = match.group(2).strip()
            continue
        if in_options and re.match(r"^[A-Z][A-Za-z ]+:", stripped):
            break
    return options


def _normalize_expected_direction_by_option_text(
    value: Any,
    option_text_by_label: dict[str, str],
) -> tuple[dict[str, Any], list[dict[str, str]]]:
    if not isinstance(value, dict):
        return {}, []

    option_text_lookup = {_normalize_option_text(text): text for text in option_text_by_label.values()}
    normalized: dict[str, Any] = {}
    mappings: list[dict[str, str]] = []
    for raw_key, raw_value in value.items():
        key = str(raw_key).strip()
        if not key:
            continue

        normalized_key = key
        match_type = "unchanged"
        label = _option_label_key(key)
        if label and label in option_text_by_label:
            normalized_key = option_text_by_label[label]
            match_type = "option_label_to_text"
        else:
            stripped_text, stripped_label = _strip_option_label_prefix(key)
            if stripped_text:
                normalized_key = option_text_lookup.get(_normalize_option_text(stripped_text), stripped_text)
                match_type = "option_label_prefix_to_text" if stripped_label else "option_text"
            else:
                normalized_key = option_text_lookup.get(_normalize_option_text(key), key)
                if normalized_key != key:
                    match_type = "canonical_option_text"

        if normalized_key in normalized and normalized[normalized_key] != raw_value:
            normalized[normalized_key] = _merge_expected_direction_values(normalized[normalized_key], raw_value)
        else:
            normalized[normalized_key] = raw_value
        if match_type != "unchanged" or normalized_key != key:
            mappings.append({"from": key, "to": normalized_key, "match_type": match_type})
    return normalized, mappings


def _option_label_key(value: str) -> str | None:
    match = re.match(r"^(?:option|choice|class)?\s*[\(\[]?\s*([A-Za-z])\s*[\)\].:]?\s*$", value.strip(), flags=re.IGNORECASE)
    return match.group(1).upper() if match else None


def _strip_option_label_prefix(value: str) -> tuple[str | None, str | None]:
    match = re.match(r"^(?:option|choice|class)?\s*[\(\[]?\s*([A-Za-z])\s*[\)\].:\-]\s*(.+?)\s*$", value.strip(), flags=re.IGNORECASE)
    if not match:
        return None, None
    return match.group(2).strip(), match.group(1).upper()


def _normalize_option_text(value: str) -> str:
    return re.sub(r"\s+", " ", str(value or "").strip()).casefold()


def _merge_expected_direction_values(existing: Any, new_value: Any) -> Any:
    if existing == new_value:
        return existing
    existing_text = _short_text(existing)
    new_text = _short_text(new_value)
    if not existing_text:
        return new_value
    if not new_text:
        return existing
    if new_text in existing_text:
        return existing_text
    if existing_text in new_text:
        return new_text
    return f"{existing_text}; {new_text}"


def _strip_key_recursive(value: Any, key_to_strip: str) -> None:
    if isinstance(value, dict):
        value.pop(key_to_strip, None)
        for child in value.values():
            _strip_key_recursive(child, key_to_strip)
    elif isinstance(value, list):
        for child in value:
            _strip_key_recursive(child, key_to_strip)


def _task_key_from_text(task_text: str) -> str:
    text = str(task_text or "")
    match = re.search(r"^(?:Task type|Atomic task):\s*(.+?)\s*$", text, flags=re.IGNORECASE | re.MULTILINE)
    value = match.group(1) if match else (text.splitlines()[0] if text.splitlines() else text)
    value = re.sub(r"[^a-z0-9]+", "_", value.strip().lower())
    return value.strip("_")


def _task_context_without_options(task_text: str) -> str:
    # Preserve the full question and organ context; option contents are keyed separately.
    options = _parse_task_options(task_text)
    lines = []
    for line in str(task_text or "").splitlines():
        stripped = line.strip()
        if stripped.lower().rstrip(":") == "options":
            continue
        match = re.match(r"^([A-Za-z])[.)]\s*(.+?)\s*$", stripped)
        if match and options.get(match.group(1).upper()) == match.group(2).strip():
            continue
        if stripped:
            lines.append(" ".join(stripped.split()))
    return "\n".join(lines)


def _short_text(value: Any, max_chars: int = 360) -> str:
    text = " ".join(str(value or "").split())
    if len(text) <= max_chars:
        return text
    return text[: max_chars - 3] + "..."
