"""Multimodal VLM Benchmark & Adversarial Failure Evaluation Harness (5 Active Free Vision Providers + Offline)."""

from __future__ import annotations

import base64
import csv
import io
import json
import os
import random
import re
import threading
import time
import zlib
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

import httpx
from PIL import Image

from factory.db import (
    get_current_cycle_ranking,
    get_previous_cycle_ranking,
    get_verified_models,
    record_eval_results,
    record_ranking_snapshot,
    save_verified_models,
    set_app_state,
)
from factory.pipeline import DEFAULT_OUTPUT_ROOT, load_batch_manifest, load_task_package
from factory.schemas import (
    BenchmarkSummary,
    Difficulty,
    EvalResult,
    MatrixCellResult,
    ModelDiagnosticFinding,
    ModelSpec,
    ModelSummaryItem,
    QuestionMatrixRow,
    TaskPackage,
    VisualFamily,
)

VLM_SYSTEM_PROMPT = (
    "You are being evaluated on a visual reasoning benchmark. "
    "Examine the provided image carefully and answer the question accurately. "
    "Return ONLY the final answer value (e.g., a single number, node ID, period label, or row label) "
    "with no explanation, no markdown, and no surrounding text."
)

PROVIDER_INFO: dict[str, dict[str, str]] = {
    "gemini": {
        "name": "Google Gemini",
        "env_var": "GEMINI_API_KEY",
        "base_url": "",
        "badge": "G",
        "color": "#38bdf8",
    },
    "openrouter": {
        "name": "OpenRouter",
        "env_var": "OPENROUTER_API_KEY",
        "base_url": "https://openrouter.ai/api/v1",
        "badge": "OR",
        "color": "#a78bfa",
    },
    "nvidia": {
        "name": "NVIDIA NIM",
        "env_var": "NVIDIA_API_KEY",
        "base_url": "https://integrate.api.nvidia.com/v1",
        "badge": "NV",
        "color": "#84cc16",
    },
    "siliconflow": {
        "name": "SiliconFlow",
        "env_var": "SILICONFLOW_API_KEY",
        "base_url": "https://api.siliconflow.com/v1",
        "badge": "SF",
        "color": "#6366f1",
    },
    "zhipu": {
        "name": "Z.ai (Zhipu)",
        "env_var": "ZHIPU_API_KEY",
        "base_url": "https://api.z.ai/api/paas/v4",
        "badge": "ZP",
        "color": "#06b6d4",
    },
    "offline": {
        "name": "Built-in Offline",
        "env_var": "",
        "base_url": "",
        "badge": "VF",
        "color": "#34d399",
    },
}

MODEL_REGISTRY: list[dict[str, str]] = [
    # 1. Google Gemini (Active Free Tier + Live Discovered)
    {"provider": "gemini", "model_id": "gemini-3.5-flash-lite", "label": "Gemini 3.5 Flash-Lite", "tier": "free"},
    {"provider": "gemini", "model_id": "gemini-3.8-flash", "label": "Gemini 3.8 Flash", "tier": "free"},
    # 2. OpenRouter (Free Router + Live Discovered $0 VL)
    {"provider": "openrouter", "model_id": "openrouter/free", "label": "OpenRouter Free Models Router", "tier": "free"},
    # 3. NVIDIA NIM (Free Developer Credits + Live Discovered)
    {"provider": "nvidia", "model_id": "nvidia/nemotron-3.5-super-vl-120b-a12b", "label": "Nemotron 3.5 Super VL 120B", "tier": "free"},
    {"provider": "nvidia", "model_id": "moonshotai/kimi-k3.1-pro", "label": "Kimi K3.1 Pro (NVIDIA NIM)", "tier": "free"},
    # 4. SiliconFlow (https://api.siliconflow.com/v1 + .cn fallback)
    {"provider": "siliconflow", "model_id": "Qwen/Qwen2.5-VL-72B-Instruct", "label": "SiliconFlow Qwen 2.5 VL 72B", "tier": "free"},
    {"provider": "siliconflow", "model_id": "Pro/Qwen/Qwen2.5-VL-7B-Instruct", "label": "SiliconFlow Pro Qwen 2.5 VL 7B", "tier": "free"},
    # 5. Z.ai / Zhipu (https://api.z.ai/api/paas/v4)
    {"provider": "zhipu", "model_id": "glm-4.6v-flash", "label": "Z.ai GLM-4.6V-Flash", "tier": "free"},
    {"provider": "zhipu", "model_id": "glm-5.2", "label": "Z.ai GLM-5.2", "tier": "free"},
    # 6. Built-in Offline
    {"provider": "offline", "model_id": "heuristic-baseline", "label": "Simulated Baseline (not a real AI)", "tier": "offline"},
]

_REGISTRY_BY_ID: dict[str, dict[str, str]] = {}
for _m in MODEL_REGISTRY:
    _REGISTRY_BY_ID.setdefault(_m["model_id"], _m)

_DISCOVERED_MODELS_CACHE: list[dict[str, Any]] = []
PROBE_ENGINE_VERSION = "2026-11-v4-fast960-keepalive"
# Gemini: max 3 concurrent calls shared across ALL Gemini/Gemma models to avoid 429 drops
_GEMINI_SEM = threading.Semaphore(3)
_GEMINI_38_SEM = _GEMINI_SEM
_ZHIPU_SEM = threading.Semaphore(6)

_IMG_JPEG_LOCK = threading.Lock()
_IMG_JPEG_CACHE: dict[tuple[str, int], bytes] = {}
_CLIENT_POOL_LOCK = threading.Lock()
_OPENAI_CLIENT_CACHE: dict[tuple[Any, ...], Any] = {}
_GENAI_CLIENT_CACHE: dict[tuple[Any, ...], Any] = {}


def _encode_fast_image_bytes(image_path: Path, max_width: int = 960) -> tuple[bytes, str]:
    """Resize image in-memory to max width 960px and encode as crisp JPEG (quality=85), keeping disk PNG full-res."""
    try:
        mtime = image_path.stat().st_mtime_ns
    except OSError:
        mtime = 0
    cache_key = (str(image_path), mtime)
    with _IMG_JPEG_LOCK:
        cached = _IMG_JPEG_CACHE.get(cache_key)
        if cached is not None:
            return cached, "image/jpeg"

    with Image.open(image_path) as im:
        rgb = im.convert("RGB")
        if rgb.width > max_width:
            new_h = max(1, int(round(rgb.height * (max_width / float(rgb.width)))))
            rgb = rgb.resize((max_width, new_h), Image.Resampling.LANCZOS)
        buf = io.BytesIO()
        rgb.save(buf, format="JPEG", quality=85, optimize=True)
        jpeg_bytes = buf.getvalue()

    with _IMG_JPEG_LOCK:
        if len(_IMG_JPEG_CACHE) > 256:
            _IMG_JPEG_CACHE.clear()
        _IMG_JPEG_CACHE[cache_key] = jpeg_bytes
    return jpeg_bytes, "image/jpeg"


def _merged_registry_models(extra_models: list[dict[str, Any]] | None = None) -> list[dict[str, Any]]:
    """Combine curated MODEL_REGISTRY with cached/discovered live vision models without duplicates."""
    out: list[dict[str, Any]] = [dict(m) for m in MODEL_REGISTRY]
    seen: set[tuple[str, str]] = {(m["provider"], m["model_id"]) for m in out}
    for m in (extra_models if extra_models is not None else _DISCOVERED_MODELS_CACHE):
        prov = str(m.get("provider", "")).strip()
        mid = str(m.get("model_id", "")).strip()
        if not prov or not mid or (prov, mid) in seen:
            continue
        seen.add((prov, mid))
        out.append(dict(m))
    return out


def get_provider_key_status() -> dict[str, Any]:
    """Return configured status across the 5 active free-tier external providers + 1 offline baseline."""
    providers_status: list[dict[str, Any]] = []
    configured_map: dict[str, bool] = {}

    for p_key, p_meta in PROVIDER_INFO.items():
        env_var = p_meta["env_var"]
        is_ok = True if not env_var else bool(os.getenv(env_var, "").strip())
        configured_map[p_key] = is_ok
        providers_status.append(
            {
                "provider": p_key,
                "name": p_meta["name"],
                "env_var": env_var,
                "base_url": p_meta["base_url"],
                "badge": p_meta["badge"],
                "color": p_meta["color"],
                "configured": is_ok,
                "is_external": bool(env_var),
            }
        )

    configured_count = sum(1 for p in providers_status if p["configured"])
    external_configured = sum(1 for p in providers_status if p["is_external"] and p["configured"])
    total_external = sum(1 for p in providers_status if p["is_external"])
    return {
        "configured_count": configured_count,
        "total_providers": len(providers_status),
        "external_configured": external_configured,
        "total_external": total_external,
        "configured_map": configured_map,
        "providers": providers_status,
    }


_PROBE_TASK_PKG: TaskPackage | None = None
_PROBE_TASK_LOCK = threading.Lock()


def _get_probe_task_package() -> TaskPackage:
    """Create a tiny cached 64x64 PNG TaskPackage so health probes run through _eval_single()."""
    global _PROBE_TASK_PKG
    with _PROBE_TASK_LOCK:
        if _PROBE_TASK_PKG is not None and Path(_PROBE_TASK_PKG.image_path).exists():
            return _PROBE_TASK_PKG
        import tempfile
        from PIL import Image, ImageDraw
        from factory.schemas import GroundTruth, QAPair, ValidationReport

        probe_path = Path(tempfile.gettempdir()) / "visforge_health_probe_64x64.png"
        if not probe_path.exists():
            img = Image.new("RGB", (64, 64), color=(15, 23, 42))
            draw = ImageDraw.Draw(img)
            draw.rectangle((14, 14, 50, 50), fill=(56, 189, 248))
            img.save(probe_path, format="PNG")

        gt = GroundTruth(
            task_id="__health_probe__",
            family=VisualFamily.spatial_grid,
            difficulty=Difficulty.easy,
            seed=0,
            layout_attempt=1,
            title="Health Probe",
            image_width=64,
            image_height=64,
            entities=["1"],
            data={},
            bounding_boxes=[],
        )
        qa = QAPair(
            task_id="__health_probe__",
            family=VisualFamily.spatial_grid,
            difficulty=Difficulty.easy,
            question_type="probe",
            question="Reply with 1",
            answer="1",
            answer_type="string",
            reasoning_steps=["Health probe verification"],
            referenced_entities=["1"],
        )
        val = ValidationReport(
            task_id="__health_probe__",
            passed=True,
            checks=[],
            resolution=[64, 64],
            contrast_std=20.0,
        )
        _PROBE_TASK_PKG = TaskPackage(
            task_id="__health_probe__",
            family=VisualFamily.spatial_grid,
            difficulty=Difficulty.easy,
            seed=0,
            attempts=1,
            ground_truth=gt,
            qa=qa,
            validation=val,
            image_path=str(probe_path),
        )
        return _PROBE_TASK_PKG


def _is_permanent_model_error(err_msg: str | None) -> bool:
    """Detect permanent incompatibility/quota-0 errors (400/404/410/limit: 0) that should mark ready=False."""
    if not err_msg:
        return False
    low = err_msg.lower()
    if "limit: 0" in low or "limit:0" in low:
        return True
    if any(tok in low for tok in ("404", "410", "not found", "not_found", "does not exist", "deprecated", "not a valid model", "no endpoints found")):
        return True
    if any(tok in low for tok in ("400", "invalid argument", "unsupported")):
        return True
    if ("vision" in low or "image" in low or "multimodal" in low) and any(
        bad in low for bad in ("not", "support", "invalid", "unable", "cannot")
    ):
        return True
    if any(tok in low for tok in ("401", "402", "403", "api key not valid")):
        return True
    return False


def _classify_probe_error(err_msg: str, status_code: int | None = None) -> str:
    low = (err_msg or "").lower()
    if "limit: 0" in low or "limit:0" in low:
        return "Quota 0 (limit: 0)"
    if status_code == 410 or "410" in low or "deprecated" in low:
        return "No Vision / Deprecated (410)"
    if status_code in (402, 429) or any(
        tok in low for tok in ("429", "quota", "resource_exhausted", "rate limit", "credit", "402", "insufficient")
    ):
        return "Quota 0 / Rate Limited"
    if status_code in (400, 404) or any(
        tok in low for tok in ("vision", "image", "multimodal", "not found", "does not exist", "unsupported", "404", "400")
    ):
        return "No Vision / Unsupported"
    if status_code in (401, 403) or "401" in low or "403" in low or "api key" in low:
        return "Auth / Key Rejected"
    if status_code:
        return f"HTTP {status_code}"
    return f"Probe Failed: {err_msg[:70]}" if err_msg else "Probe Failed"


def _probe_single_model(
    provider: str,
    model_id: str,
    keys: dict[str, str],
    timeout: float = 8.0,
) -> dict[str, Any]:
    """Run a 1-image health probe using the exact same _eval_single() benchmark path."""
    p_key = str(provider).strip().lower()
    mid = str(model_id).strip()
    now_iso = datetime.now(timezone.utc).isoformat()
    if p_key == "offline":
        return {
            "provider": "offline",
            "model_id": mid,
            "ready": True,
            "probed": True,
            "status_reason": "Built-in offline baseline",
            "probed_at": now_iso,
        }

    api_key = (keys.get(p_key) or "").strip()
    if not api_key:
        return {
            "provider": p_key,
            "model_id": mid,
            "ready": False,
            "probed": False,
            "status_reason": "API key not configured",
            "probed_at": now_iso,
        }

    probe_pkg = _get_probe_task_package()
    res = _eval_single(
        ModelSpec(provider=p_key, model_id=mid, label=mid),
        probe_pkg,
        keys=keys,
        openai_base_url=None,
        timeout_s=timeout,
        max_retries=0,
        self_heal=False,
    )
    if res.status == "ok" and (res.raw_response or res.model_answer or "").strip():
        return {
            "provider": p_key,
            "model_id": mid,
            "ready": True,
            "probed": True,
            "status_reason": "Ready (Verified via _eval_single)",
            "probed_at": now_iso,
        }
    return {
        "provider": p_key,
        "model_id": mid,
        "ready": False,
        "probed": True,
        "status_reason": _classify_probe_error(res.error or "Empty probe response"),
        "probed_at": now_iso,
    }


def get_model_catalog(extra_models: list[dict[str, Any]] | None = None) -> dict[str, Any]:
    """Return all registered + live-discovered models grouped by provider with API key and probe status."""
    status_info = get_provider_key_status()
    configured_map = status_info["configured_map"]
    merged = _merged_registry_models(extra_models=extra_models)
    verified = get_verified_models()

    def _enrich(m: dict[str, Any], badge: str, color: str) -> dict[str, Any]:
        p_key = m["provider"]
        mid = m["model_id"]
        is_conf = bool(configured_map.get(p_key, False))
        if p_key == "offline":
            ready = True
            probed = True
            reason = "Built-in simulator for testing without API keys. It is not a real AI model."
        elif not is_conf:
            ready = False
            probed = False
            reason = "API key not configured"
        elif (p_key, mid) in verified:
            v = verified[(p_key, mid)]
            ready = bool(v["ready"])
            probed = True
            reason = v["status_reason"] or ("Ready" if ready else "No Vision / Quota 0")
        else:
            ready = False
            probed = False
            reason = "Awaiting silent health probe"
        return {
            **m,
            "badge": badge,
            "color": color,
            "configured": is_conf,
            "ready": ready,
            "probed": probed,
            "status_reason": reason,
        }

    providers_out: list[dict[str, Any]] = []
    for p_meta in status_info["providers"]:
        p_key = p_meta["provider"]
        models_for_p = [
            _enrich(m, p_meta["badge"], p_meta["color"])
            for m in merged
            if m["provider"] == p_key
        ]
        providers_out.append({**p_meta, "models": models_for_p})

    enriched_models = [
        _enrich(m, PROVIDER_INFO[m["provider"]]["badge"], PROVIDER_INFO[m["provider"]]["color"])
        for m in merged
    ]
    ready_models_count = sum(1 for m in enriched_models if m["ready"])

    return {
        "total_models": len(merged),
        "total_providers": len(providers_out),
        "total_external": status_info["total_external"],
        "external_configured": status_info["external_configured"],
        "configured_count": status_info["configured_count"],
        "discovered_count": len(_DISCOVERED_MODELS_CACHE),
        "ready_count": ready_models_count,
        "providers": providers_out,
        "models": enriched_models,
    }


def get_active_ready_models(
    extra_models: list[dict[str, Any]] | None = None,
    include_offline: bool = True,
) -> list[ModelSpec]:
    """Return ONLY currently Ready models from the catalog (SQLite verified_models + offline)."""
    catalog = get_model_catalog(extra_models=extra_models)
    specs: list[ModelSpec] = []
    seen: set[str] = set()
    for m in catalog.get("models", []):
        if not m.get("ready"):
            continue
        if not include_offline and m.get("provider") == "offline":
            continue
        mid = str(m["model_id"]).strip()
        if not mid or mid in seen:
            continue
        seen.add(mid)
        specs.append(
            ModelSpec(
                provider=str(m["provider"]),
                model_id=mid,
                label=str(m.get("label") or mid),
            )
        )
    if include_offline and "heuristic-baseline" not in seen:
        specs.append(
            ModelSpec(provider="offline", model_id="heuristic-baseline", label="Simulated Baseline (not a real AI)")
        )
    return specs


def _is_zero_price(val: Any, allow_missing: bool = False) -> bool:
    if val in (None, ""):
        return allow_missing
    try:
        return str(val).strip() == "0" or float(val) == 0.0
    except (TypeError, ValueError):
        return False


def discover_live_models(
    api_keys: dict[str, str] | None = None,
    probe: bool = True,
    force_reprobe: bool = False,
) -> dict[str, Any]:
    """Query free endpoints, keep all free models visible, and silently probe vision/quota readiness into SQLite."""
    import httpx

    keys = _collect_runtime_keys(api_keys=api_keys)
    discovered: list[dict[str, Any]] = []
    sources: dict[str, dict[str, Any]] = {}

    def _fetch_gemini() -> tuple[str, dict[str, Any], list[dict[str, Any]]]:
        gkey = keys.get("gemini", "").strip()
        if not gkey:
            return "gemini", {"ok": False, "count": 0, "error": "GEMINI_API_KEY not configured"}, []
        try:
            resp = httpx.get(
                f"https://generativelanguage.googleapis.com/v1beta/models?key={gkey}",
                timeout=5.0,
            )
            resp.raise_for_status()
            items = resp.json().get("models", [])
            found: list[dict[str, Any]] = []
            for m in items:
                methods = m.get("supportedGenerationMethods") or []
                if "generateContent" not in methods:
                    continue
                mid = str(m.get("name", "")).removeprefix("models/").strip()
                low = mid.lower()
                if not mid or ("gemini" not in low and "gemma" not in low):
                    continue
                if any(bad in low for bad in ("embedding", "imagen", "-image", "nano-banana", "veo", "tts", "aqa", "robotics")):
                    continue
                label = str(m.get("displayName") or mid).strip()
                found.append({"provider": "gemini", "model_id": mid, "label": label, "tier": "free", "discovered": True})
            limited = found[:20]
            return "gemini", {"ok": True, "count": len(limited), "error": None}, limited
        except Exception as exc:
            return "gemini", {"ok": False, "count": 0, "error": str(exc)}, []

    def _fetch_openrouter() -> tuple[str, dict[str, Any], list[dict[str, Any]]]:
        try:
            headers = {}
            okey = keys.get("openrouter", "").strip()
            if okey:
                headers["Authorization"] = f"Bearer {okey}"
            resp = httpx.get("https://openrouter.ai/api/v1/models", headers=headers, timeout=5.0)
            resp.raise_for_status()
            items = resp.json().get("data", [])
            found: list[dict[str, Any]] = []
            for m in items:
                pricing = m.get("pricing") or {}
                is_free_price = _is_zero_price(pricing.get("prompt"), allow_missing=False) and _is_zero_price(
                    pricing.get("completion"), allow_missing=True
                )
                arch = m.get("architecture") or {}
                modalities = arch.get("input_modalities") or []
                if not is_free_price or "image" not in modalities:
                    continue
                mid = str(m.get("id", "")).strip()
                if not mid or "lyria" in mid.lower():
                    continue
                label = str(m.get("name") or mid).strip()
                found.append({"provider": "openrouter", "model_id": mid, "label": label, "tier": "free", "discovered": True})
            limited = found[:25]
            return "openrouter", {"ok": True, "count": len(limited), "error": None}, limited
        except Exception as exc:
            return "openrouter", {"ok": False, "count": 0, "error": str(exc)}, []

    def _fetch_nvidia() -> tuple[str, dict[str, Any], list[dict[str, Any]]]:
        try:
            headers = {}
            nkey = keys.get("nvidia", "").strip()
            if nkey:
                headers["Authorization"] = f"Bearer {nkey}"
            resp = httpx.get("https://integrate.api.nvidia.com/v1/models", headers=headers, timeout=5.0)
            resp.raise_for_status()
            items = resp.json().get("data", [])
            found: list[dict[str, Any]] = []
            vision_hints = ("vl", "vision", "vila", "kosmos", "paligemma", "kimi", "nemotron-3.5", "phi-3.5-vision", "llama-3.2")
            for m in items:
                mid = str(m.get("id", "")).strip()
                low = mid.lower()
                if not mid or not any(h in low for h in vision_hints):
                    continue
                if "neva-22b" in low or "embed" in low or "rerank" in low or "guard" in low:
                    continue
                found.append({"provider": "nvidia", "model_id": mid, "label": mid, "tier": "free", "discovered": True})
            limited = found[:20]
            return "nvidia", {"ok": True, "count": len(limited), "error": None}, limited
        except Exception as exc:
            return "nvidia", {"ok": False, "count": 0, "error": str(exc)}, []

    with ThreadPoolExecutor(max_workers=3) as pool:
        futs = [pool.submit(fn) for fn in (_fetch_gemini, _fetch_openrouter, _fetch_nvidia)]
        for fut in as_completed(futs):
            prov_name, src_meta, items = fut.result()
            sources[prov_name] = src_meta
            discovered.extend(items)

    _DISCOVERED_MODELS_CACHE.clear()
    _DISCOVERED_MODELS_CACHE.extend(discovered)
    for m in discovered:
        _REGISTRY_BY_ID.setdefault(m["model_id"], m)

    probed_now = 0
    if probe:
        all_candidates = _merged_registry_models(extra_models=discovered)
        cached_verified = {} if force_reprobe else get_verified_models()
        to_probe = [
            m
            for m in all_candidates
            if m["provider"] != "offline"
            and keys.get(m["provider"], "").strip()
            and (m["provider"], m["model_id"]) not in cached_verified
        ]
        if to_probe:
            probe_entries: list[dict[str, Any]] = []
            pending_flush: list[dict[str, Any]] = []
            with ThreadPoolExecutor(max_workers=min(32, len(to_probe))) as probe_pool:
                probe_futs = [
                    probe_pool.submit(_probe_single_model, m["provider"], m["model_id"], keys, 6.0)
                    for m in to_probe
                ]
                for pf in as_completed(probe_futs):
                    try:
                        entry = pf.result()
                        probe_entries.append(entry)
                        pending_flush.append(entry)
                        if len(pending_flush) >= 6:
                            save_verified_models(pending_flush)
                            pending_flush.clear()
                    except Exception:
                        continue
            if pending_flush:
                save_verified_models(pending_flush)
            probed_now = len(probe_entries)

    catalog = get_model_catalog(extra_models=discovered)
    return {
        "discovered_at": datetime.now(timezone.utc).isoformat(),
        "total_discovered": len(discovered),
        "probed_now": probed_now,
        "ready_count": catalog.get("ready_count", 0),
        "sources": sources,
        "discovered_models": discovered,
        "catalog": catalog,
    }


discover_live_vision_models = discover_live_models


def _infer_provider(model_id: str, openai_base_url: str | None = None) -> str:
    if model_id in _REGISTRY_BY_ID:
        return _REGISTRY_BY_ID[model_id]["provider"]
    if model_id == "heuristic-baseline":
        return "offline"
    if model_id.startswith("gemini") or model_id.startswith("gemma-"):
        return "gemini"
    if model_id.startswith("openrouter/"):
        return "openrouter"
    if model_id.startswith("nvidia/") or model_id.startswith("moonshotai/"):
        return "nvidia"
    if model_id.startswith("Pro/"):
        return "siliconflow"
    if model_id.startswith("glm-"):
        return "zhipu"
    if openai_base_url:
        low_url = openai_base_url.lower()
        url_hints = {
            "openrouter": "openrouter",
            "nvidia": "nvidia",
            "siliconflow": "siliconflow",
            "bigmodel": "zhipu",
            "z.ai": "zhipu",
            "zhipu": "zhipu",
        }
        for hint, prov_name in url_hints.items():
            if hint in low_url:
                return prov_name
    if "/" in model_id:
        return "openrouter"
    return "openrouter"


def _resolve_model_specs(
    models: list[str | ModelSpec | dict[str, Any]] | None,
    openai_model: str = "openrouter/free",
    openai_base_url: str | None = None,
) -> list[ModelSpec]:
    if not models:
        return [ModelSpec(provider="offline", model_id="heuristic-baseline", label="Simulated Baseline (not a real AI)")]

    specs: list[ModelSpec] = []
    seen: set[str] = set()
    for item in models:
        if isinstance(item, ModelSpec):
            spec = item
        elif isinstance(item, dict):
            spec = ModelSpec(**item)
        else:
            mid = str(item).strip()
            if mid == "openai-compatible":
                mid = openai_model
            prov = _infer_provider(mid, openai_base_url=openai_base_url)
            label = _REGISTRY_BY_ID[mid]["label"] if mid in _REGISTRY_BY_ID else mid
            spec = ModelSpec(provider=prov, model_id=mid, label=label)

        if spec.model_id not in seen:
            seen.add(spec.model_id)
            specs.append(spec)
    return specs


def extract_clean_answer(raw: str) -> str:
    """Strip <think>...</think> reasoning blocks, markdown formatting, and answer preambles cleanly."""
    text = (raw or "").strip()
    if not text:
        return ""

    # 1. Strip complete <think>...</think> and <reasoning>...</reasoning> blocks
    text = re.sub(r"<think>.*?</think>", " ", text, flags=re.DOTALL | re.IGNORECASE)
    text = re.sub(r"<reasoning>.*?</reasoning>", " ", text, flags=re.DOTALL | re.IGNORECASE)
    # Handle truncated unclosed <think> if model spent whole token budget thinking
    if "<think>" in text.lower():
        before, _, _after = re.split(r"<think>", text, maxsplit=1, flags=re.IGNORECASE)
        text = before.strip()

    # 2. Strip markdown code fences / bold wrappers
    text = re.sub(r"```[a-zA-Z0-9_-]*\n?", "", text)
    text = text.replace("```", "").replace("**", "").strip()

    # 3. Extract explicit "Final Answer: X" / "The answer is X" phrases
    prefix_matches = list(
        re.finditer(
            r"(?:final\s+answer|the\s+final\s+answer|the\s+answer|answer|result|output)\s*(?:is|=|:)\s*([^\n]+)",
            text,
            flags=re.IGNORECASE,
        )
    )
    if prefix_matches:
        candidate = prefix_matches[-1].group(1).strip()
        # Trim trailing explanatory sentence after period when not a decimal
        candidate = re.split(r"\s+(?:because|since|as\b)\s+", candidate, maxsplit=1, flags=re.IGNORECASE)[0]
        text = candidate.strip()

    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    if lines:
        text = lines[-1]

    # Trim enclosing quotes, backticks, and trailing period/punctuation
    text = text.strip("`'\" \n\r\t.")
    text = re.sub(r"^(?:is|=|:)\s*", "", text, flags=re.IGNORECASE).strip("`'\" \n\r\t.")
    return text


def normalize_answer(raw: str, answer_type: str = "string") -> str:
    """Normalize answers for fair, deterministic comparison."""
    text = extract_clean_answer(raw)

    if answer_type == "number":
        cleaned = text.replace(",", "")
        cleaned = re.sub(r"^\$", "", cleaned)
        match = re.search(r"-?\d+(?:\.\d+)?", cleaned)
        if match:
            num = float(match.group(0))
            if abs(num - round(num)) < 1e-9:
                return str(int(round(num)))
            return f"{num:.4f}".rstrip("0").rstrip(".")
        return cleaned.lower()

    text = re.sub(r"\s*->\s*", "->", text)
    text = re.sub(r"\s+", " ", text)
    return text.upper()


def answers_match(expected: str, model_ans: str, answer_type: str, tolerance: float = 0.0) -> tuple[bool, str, str]:
    norm_exp = normalize_answer(expected, answer_type)
    norm_mod = normalize_answer(model_ans, answer_type)
    if answer_type == "number":
        try:
            f_exp = float(norm_exp)
            f_mod = float(norm_mod)
            return abs(f_exp - f_mod) <= max(tolerance, 1e-3), norm_exp, norm_mod
        except ValueError:
            return norm_exp == norm_mod, norm_exp, norm_mod
    return norm_exp == norm_mod, norm_exp, norm_mod


def _run_heuristic_baseline(pkg: TaskPackage) -> tuple[str, str, float]:
    """Simulator, not a model: it knows the answer and errs at fixed rates per difficulty (same result every run)."""
    t0 = time.perf_counter()
    rng = random.Random(pkg.seed * 313 + zlib.crc32(pkg.task_id.encode("utf-8")) % 997)
    diff = pkg.difficulty
    pass_probs = {
        Difficulty.easy: 0.78,
        Difficulty.medium: 0.50,
        Difficulty.hard: 0.28,
    }
    succeeds = rng.random() < pass_probs[diff]
    exp = pkg.qa.answer

    if succeeds:
        ans = exp
        raw = f"[heuristic-baseline] Perceived target accurately -> {ans}"
    else:
        if pkg.qa.answer_type == "number":
            try:
                val = int(round(float(exp)))
                delta = rng.choice([-3, -2, -1, 1, 2, 4, 7])
                ans = str(max(0, val + delta) if val >= 0 else val + delta)
            except ValueError:
                ans = "0"
            raw = f"[heuristic-baseline] Miscounted dense visual elements / read adjacent bar -> {ans}"
        elif pkg.family == VisualFamily.topology_graph:
            candidates = [e for e in pkg.ground_truth.entities if e != exp]
            ans = rng.choice(candidates) if candidates else "UNKNOWN"
            raw = f"[heuristic-baseline] Confused parallel DAG branch -> {ans}"
        elif pkg.family == VisualFamily.financial_chart:
            periods = pkg.ground_truth.data.get("periods", [])
            candidates = [p for p in periods if p != exp]
            ans = rng.choice(candidates) if candidates else "Q1"
            raw = f"[heuristic-baseline] Confused gap width with distractor trend -> {ans}"
        elif pkg.family == VisualFamily.circuit_schematic:
            leds = [b["led_id"] for b in pkg.ground_truth.data.get("branches", []) if b["led_id"] != exp]
            ans = rng.choice(leds) if leds else "LED-A"
            raw = f"[heuristic-baseline] Misread switch contact symbol -> {ans}"
        elif pkg.family == VisualFamily.medical_monitor:
            metrics = [m for m in ["HR", "SpO2", "BP", "TEMP"] if m != exp]
            ans = rng.choice(metrics)
            raw = f"[heuristic-baseline] Misread clinical threshold boundary -> {ans}"
        elif pkg.family == VisualFamily.invoice_doc:
            stamps = [s for s in ["PAID", "DUE", "OVERDUE"] if s != exp]
            ans = rng.choice(stamps)
            raw = f"[heuristic-baseline] Misclassified invoice stamp -> {ans}"
        elif pkg.family == VisualFamily.traffic_scene:
            apps = [a for a in ["North", "South", "East", "West"] if a != exp]
            ans = rng.choice(apps)
            raw = f"[heuristic-baseline] Miscounted intersection lane vehicles -> {ans}"
        elif pkg.family == VisualFamily.retail_shelf:
            prods = [p["product"] for p in pkg.ground_truth.data.get("catalog", []) if p["product"] != exp]
            ans = rng.choice(prods) if prods else "Coffee"
            raw = f"[heuristic-baseline] Ignored % OFF shelf discount tag -> {ans}"
        elif pkg.family == VisualFamily.kanban_board:
            cols = [c for c in ["Backlog", "In Progress", "Review", "Done"] if c != exp]
            ans = rng.choice(cols)
            raw = f"[heuristic-baseline] Miscounted column story points -> {ans}"
        else:
            rows = pkg.ground_truth.data.get("row_labels", pkg.ground_truth.entities or ["R1", "R2"])
            candidates = [r for r in rows if r != exp]
            ans = rng.choice(candidates) if candidates else "R1"
            raw = f"[heuristic-baseline] Misaligned coordinate or label -> {ans}"

    elapsed = round((time.perf_counter() - t0) * 1000.0 + rng.uniform(12.0, 38.0), 2)
    return ans, raw, elapsed


def _is_rate_limit_error(err_msg: str | None) -> bool:
    """True for transient rate-limit (429 RESOURCE_EXHAUSTED) or 503 overload errors (excludes permanent limit: 0)."""
    if not err_msg:
        return False
    low = err_msg.lower()
    if "limit: 0" in low or "limit:0" in low or _is_permanent_model_error(err_msg):
        return False
    return any(
        tok in low
        for tok in (
            "429",
            "503",
            "rate limit",
            "rate_limit",
            "too many requests",
            "resource_exhausted",
            "service unavailable",
            "overloaded",
            "temporarily unavailable",
            "quota",
        )
    )


def _get_throttle_sem(provider: str, model_id: str) -> threading.Semaphore | None:
    if provider == "gemini":
        return _GEMINI_SEM
    if provider == "zhipu":
        return _ZHIPU_SEM
    return None


def _run_gemini(
    pkg: TaskPackage,
    api_key: str,
    model_name: str = "gemini-3.5-flash-lite",
    timeout_s: float = 35.0,
    max_retries: int = 3,
) -> tuple[str, str, float, str | None]:
    from google import genai
    from google.genai import types

    t0 = time.perf_counter()
    last_err: str | None = None
    backoffs = (2.0, 4.0, 6.0)
    timeout_ms = max(5000, int(timeout_s * 1000))
    http_opts = types.HttpOptions(api_version="v1beta", timeout=timeout_ms)
    img_bytes, mime_type = _encode_fast_image_bytes(Path(pkg.image_path))
    is_real_client = getattr(genai.Client, "__module__", "").startswith("google.genai")
    gen_config = (
        types.GenerateContentConfig(temperature=0.0, max_output_tokens=64)
        if is_real_client
        else None
    )

    for attempt in range(max_retries + 1):
        try:
            cache_key = (id(genai.Client), api_key, timeout_ms)
            with _CLIENT_POOL_LOCK:
                client = _GENAI_CLIENT_CACHE.get(cache_key)
                if client is None:
                    client = genai.Client(api_key=api_key, http_options=http_opts)
                    _GENAI_CLIENT_CACHE[cache_key] = client
            prompt = f"{VLM_SYSTEM_PROMPT}\n\nQuestion: {pkg.qa.question}"
            contents = [
                types.Part.from_bytes(data=img_bytes, mime_type=mime_type),
                prompt,
            ]
            if gen_config is not None:
                response = client.models.generate_content(
                    model=model_name,
                    contents=contents,
                    config=gen_config,
                )
            else:
                response = client.models.generate_content(
                    model=model_name,
                    contents=contents,
                )
            raw_text = (response.text or "").strip()
            clean_ans = extract_clean_answer(raw_text)
            elapsed = round((time.perf_counter() - t0) * 1000.0, 2)
            return clean_ans, raw_text, elapsed, None
        except Exception as exc:
            last_err = str(exc)
            is_timeout = "timeout" in last_err.lower() or "timed out" in last_err.lower()
            if attempt < max_retries and (_is_rate_limit_error(last_err) or is_timeout):
                time.sleep(backoffs[min(attempt, len(backoffs) - 1)])
                continue
            break
    elapsed = round((time.perf_counter() - t0) * 1000.0, 2)
    return "", "", elapsed, last_err


def _run_openai_compatible(
    pkg: TaskPackage,
    api_key: str,
    model_name: str = "openrouter/free",
    base_url: str | None = None,
    extra_headers: dict[str, str] | None = None,
    timeout_s: float = 25.0,
    max_retries: int = 1,
) -> tuple[str, str, float, str | None]:
    import openai as openai_mod

    t0 = time.perf_counter()
    img_bytes, mime_type = _encode_fast_image_bytes(Path(pkg.image_path))
    b64 = base64.b64encode(img_bytes).decode("ascii")
    last_err: str | None = None
    backoffs = (0.4,)
    openai_cls = openai_mod.OpenAI
    is_real_openai = getattr(openai_cls, "__module__", "").startswith("openai")

    for attempt in range(max_retries + 1):
        try:
            headers_key = tuple(sorted((extra_headers or {}).items()))
            cache_key = (id(openai_cls), api_key, base_url or "", headers_key, float(timeout_s))
            with _CLIENT_POOL_LOCK:
                client = _OPENAI_CLIENT_CACHE.get(cache_key)
                if client is None:
                    kwargs: dict[str, Any] = {"api_key": api_key, "timeout": float(timeout_s), "max_retries": 0}
                    if base_url:
                        kwargs["base_url"] = base_url
                    if extra_headers:
                        kwargs["default_headers"] = extra_headers
                    if is_real_openai:
                        kwargs["http_client"] = httpx.Client(
                            limits=httpx.Limits(max_keepalive_connections=32, max_connections=64),
                            timeout=float(timeout_s),
                        )
                    client = openai_cls(**kwargs)
                    _OPENAI_CLIENT_CACHE[cache_key] = client
            resp = client.chat.completions.create(
                model=model_name,
                temperature=0.0,
                max_tokens=64,
                messages=[
                    {"role": "system", "content": VLM_SYSTEM_PROMPT},
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": pkg.qa.question},
                            {
                                "type": "image_url",
                                "image_url": {"url": f"data:{mime_type};base64,{b64}"},
                            },
                        ],
                    },
                ],
            )
            raw_text = (resp.choices[0].message.content or "").strip()
            clean_ans = extract_clean_answer(raw_text)
            elapsed = round((time.perf_counter() - t0) * 1000.0, 2)
            return clean_ans, raw_text, elapsed, None
        except Exception as exc:
            last_err = str(exc)
            if attempt < max_retries and _is_rate_limit_error(last_err):
                time.sleep(backoffs[min(attempt, len(backoffs) - 1)])
                continue
            break
    elapsed = round((time.perf_counter() - t0) * 1000.0, 2)
    return "", "", elapsed, last_err


def _eval_single(
    spec: ModelSpec,
    pkg: TaskPackage,
    keys: dict[str, str],
    openai_base_url: str | None,
    timeout_s: float = 25.0,
    max_retries: int = 1,
    self_heal: bool = True,
) -> EvalResult:
    """Safely evaluate one (model, task) pair; never raises and self-heals permanent 400/404/410/limit:0 errors."""
    err: str | None = None
    ans = ""
    raw = ""
    lat = 0.0
    provider = spec.provider.lower()
    model_id = spec.model_id
    sem = _get_throttle_sem(provider, model_id)

    try:
        if sem is not None:
            sem.acquire()
        if provider == "offline" or model_id == "heuristic-baseline":
            ans, raw, lat = _run_heuristic_baseline(pkg)
        elif provider == "gemini":
            key = keys.get("gemini", "")
            if not key:
                err = "Missing GEMINI_API_KEY (configure in .env or API Keys modal)."
            else:
                ans, raw, lat, err = _run_gemini(
                    pkg,
                    api_key=key,
                    model_name=model_id,
                    timeout_s=timeout_s,
                    max_retries=max_retries,
                )
        elif provider == "siliconflow":
            key = keys.get("siliconflow", "")
            if not key:
                err = "Missing SILICONFLOW_API_KEY (configure in .env or API Keys modal)."
            else:
                sf_urls = [openai_base_url] if openai_base_url else [
                    "https://api.siliconflow.com/v1",
                    "https://api.siliconflow.cn/v1",
                ]
                for sf_url in sf_urls:
                    ans, raw, lat, err = _run_openai_compatible(
                        pkg,
                        api_key=key,
                        model_name=model_id,
                        base_url=sf_url,
                        timeout_s=timeout_s,
                        max_retries=max_retries,
                    )
                    if not err:
                        break
        else:
            p_meta = PROVIDER_INFO.get(provider, {"env_var": "OPENROUTER_API_KEY", "base_url": ""})
            env_name = p_meta["env_var"] or "API_KEY"
            key = keys.get(provider, "")
            if not key:
                err = f"Missing {env_name} (configure in .env or API Keys modal)."
            else:
                base_url = p_meta["base_url"] or openai_base_url
                extra_headers = (
                    {"HTTP-Referer": "https://visforge.local", "X-Title": "VisForge"}
                    if provider == "openrouter"
                    else None
                )
                ans, raw, lat, err = _run_openai_compatible(
                    pkg,
                    api_key=key,
                    model_name=model_id,
                    base_url=base_url or None,
                    extra_headers=extra_headers,
                    timeout_s=timeout_s,
                    max_retries=max_retries,
                )
    except Exception as exc:
        err = f"Unexpected evaluation error: {exc}"
    finally:
        if sem is not None:
            sem.release()

    if self_heal and err and provider != "offline" and not err.startswith("Missing ") and _is_permanent_model_error(err):
        try:
            save_verified_models(
                [
                    {
                        "provider": provider,
                        "model_id": model_id,
                        "ready": False,
                        "status_reason": _classify_probe_error(err),
                        "probed_at": datetime.now(timezone.utc).isoformat(),
                    }
                ]
            )
        except Exception:
            pass

    if err:
        is_correct = False
        status = "error"
        norm_exp = normalize_answer(pkg.qa.answer, pkg.qa.answer_type)
        norm_mod = ""
        display_ans = f"ERROR: {err}"
    else:
        status = "ok"
        is_correct, norm_exp, norm_mod = answers_match(
            pkg.qa.answer,
            ans,
            pkg.qa.answer_type,
            pkg.qa.tolerance,
        )
        display_ans = ans

    is_adv = bool(pkg.validation.passed and not is_correct and status == "ok")
    return EvalResult(
        task_id=pkg.task_id,
        model=model_id,
        provider=provider,
        family=pkg.family,
        difficulty=pkg.difficulty,
        question_type=pkg.qa.question_type,
        question=pkg.qa.question,
        expected_answer=pkg.qa.answer,
        model_answer=display_ans,
        normalized_expected=norm_exp,
        normalized_model=norm_mod,
        is_correct=is_correct,
        is_adversarial_failure=is_adv,
        status=status,
        latency_ms=lat,
        reasoning_steps=pkg.qa.reasoning_steps,
        raw_response=raw,
        error=err,
    )


def _collect_runtime_keys(
    api_keys: dict[str, str] | None = None,
    gemini_api_key: str | None = None,
    openrouter_api_key: str | None = None,
    groq_api_key: str | None = None,
) -> dict[str, str]:
    runtime_keys = {k.lower(): v.strip() for k, v in (api_keys or {}).items() if v and v.strip()}
    keys: dict[str, str] = {}
    for p_key, p_meta in PROVIDER_INFO.items():
        env_var = p_meta["env_var"]
        if not env_var:
            continue
        keys[p_key] = runtime_keys.get(p_key) or os.getenv(env_var, "").strip()
    cf_acc = runtime_keys.get("cloudflare_account_id") or os.getenv("CLOUDFLARE_ACCOUNT_ID", "").strip()
    if cf_acc:
        keys["cloudflare_account_id"] = cf_acc
    if gemini_api_key and gemini_api_key.strip():
        keys["gemini"] = gemini_api_key.strip()
    if openrouter_api_key and openrouter_api_key.strip():
        keys["openrouter"] = openrouter_api_key.strip()
    if groq_api_key and groq_api_key.strip():
        keys["groq"] = groq_api_key.strip()
    return keys


def _build_and_save_benchmark_summary(
    batch_id: str,
    specs: list[ModelSpec],
    packages: list[TaskPackage],
    results: list[EvalResult],
    output_root: Path | str,
    trigger: str = "initial_eval",
    mode: str = "manual",
) -> BenchmarkSummary:
    clean_mode = "live" if str(mode).lower() == "live" else "manual"
    selected_model_ids = [s.model_id for s in specs]
    overall_accuracy: dict[str, float] = {}
    by_family: dict[str, dict[str, float]] = {}
    by_difficulty: dict[str, dict[str, float]] = {}
    model_summaries: list[ModelSummaryItem] = []

    for spec in specs:
        m = spec.model_id
        m_res = [r for r in results if r.model == m]
        err_cnt = sum(1 for r in m_res if r.status == "error")
        total_cnt = len(m_res)
        answered_cnt = max(0, total_cnt - err_cnt)
        correct_cnt = sum(1 for r in m_res if r.is_correct and r.status == "ok")
        wrong_cnt = answered_cnt - correct_cnt
        acc = round((correct_cnt / total_cnt) * 100.0, 2) if total_cnt > 0 else 0.0
        m_status = "OK" if answered_cnt > 0 else "API_ERROR"
        sample_err = next((r.error for r in m_res if r.status == "error" and r.error), None)
        avg_lat = round(sum(r.latency_ms for r in m_res) / total_cnt, 2) if total_cnt else 0.0

        overall_accuracy[m] = acc
        model_summaries.append(
            ModelSummaryItem(
                model=m,
                provider=spec.provider,
                accuracy=acc,
                correct_count=correct_cnt,
                answered_count=answered_cnt,
                total_count=total_cnt,
                error_count=err_cnt,
                status=m_status,
                sample_error=sample_err,
                avg_latency_ms=avg_lat,
            )
        )

        fam_groups = defaultdict(list)
        diff_groups = defaultdict(list)
        for r in m_res:
            if r.status == "ok":
                fam_groups[r.family.value].append(r.is_correct)
                diff_groups[r.difficulty.value].append(r.is_correct)

        by_family[m] = {
            k: round((sum(1 for x in v if x) / len(v)) * 100.0, 2)
            for k, v in fam_groups.items()
            if v
        }
        by_difficulty[m] = {
            k: round((sum(1 for x in v if x) / len(v)) * 100.0, 2)
            for k, v in diff_groups.items()
            if v
        }

    # Build auto-generated Model Strengths & Weaknesses Diagnostics
    diagnostic_findings: list[ModelDiagnosticFinding] = []
    for item in model_summaries:
        m = item.model
        f_map = by_family.get(m, {})
        d_map = by_difficulty.get(m, {})
        if item.answered_count == 0:
            strongest_fam, strongest_acc = "none", 0.0
            weakest_fam, weakest_acc = "none", 0.0
            dropoff = 0.0
            top_modes = [f"API/key errors ({item.error_count}): {(item.sample_error or 'Request failed')[:110]}"]
            summary_text = (
                f"{m} encountered API_ERROR on all {item.total_count} task(s): "
                f"{(item.sample_error or 'Connection or authentication error')[:140]}"
            )
        else:
            if f_map:
                strongest_fam = max(f_map, key=lambda k: f_map[k])
                weakest_fam = min(f_map, key=lambda k: f_map[k])
                strongest_acc = f_map[strongest_fam]
                weakest_acc = f_map[weakest_fam]
            else:
                strongest_fam, strongest_acc = "none", 0.0
                weakest_fam, weakest_acc = "none", 0.0

            easy_acc = d_map.get("easy")
            hard_acc = d_map.get("hard")
            if easy_acc is not None and hard_acc is not None:
                dropoff = round(easy_acc - hard_acc, 2)
            elif d_map:
                dropoff = round(max(d_map.values()) - min(d_map.values()), 2)
            else:
                dropoff = 0.0

            m_res = [r for r in results if r.model == m]
            fail_qtypes: dict[str, int] = defaultdict(int)
            for r in m_res:
                if not r.is_correct and r.status == "ok":
                    fail_qtypes[r.question_type] += 1
            top_modes = [
                f"{qt} ({cnt} miss{'es' if cnt > 1 else ''})"
                for qt, cnt in sorted(fail_qtypes.items(), key=lambda kv: kv[1], reverse=True)[:3]
            ]
            if item.error_count > 0:
                top_modes.append(f"API/key errors ({item.error_count})")
            if not top_modes:
                top_modes = ["None (100% solved)"]

            summary_text = (
                f"{m} achieved {item.accuracy}% accuracy over {item.answered_count} answered task(s) "
                f"({item.correct_count}/{item.answered_count}). "
                f"Strongest on {strongest_fam} ({strongest_acc}%), weakest on {weakest_fam} ({weakest_acc}%), "
                f"with a {dropoff:+.1f} pp easy-to-hard drop-off."
            )
        diagnostic_findings.append(
            ModelDiagnosticFinding(
                model=m,
                provider=item.provider,
                overall_accuracy=item.accuracy,
                strongest_family=strongest_fam,
                strongest_family_acc=strongest_acc,
                weakest_family=weakest_fam,
                weakest_family_acc=weakest_acc,
                difficulty_dropoff=dropoff,
                top_failure_modes=top_modes,
                summary_text=summary_text,
            )
        )

    res_lookup: dict[tuple[str, str], EvalResult] = {(r.task_id, r.model): r for r in results}
    question_matrix: list[QuestionMatrixRow] = []
    for pkg in packages:
        row_results: dict[str, MatrixCellResult] = {}
        for spec in specs:
            r = res_lookup.get((pkg.task_id, spec.model_id))
            if r is None:
                continue
            row_results[spec.model_id] = MatrixCellResult(
                model_answer=r.model_answer,
                is_correct=r.is_correct,
                status=r.status,
                error_message=r.error,
                latency_ms=r.latency_ms,
            )
        if not row_results:
            continue
        question_matrix.append(
            QuestionMatrixRow(
                task_id=pkg.task_id,
                family=pkg.family,
                difficulty=pkg.difficulty,
                image_url=f"/api/batches/{batch_id}/tasks/{pkg.task_id}/image",
                question=pkg.qa.question,
                expected_answer=pkg.qa.answer,
                reasoning_steps=pkg.qa.reasoning_steps,
                results=row_results,
            )
        )

    batch_dir = Path(output_root) / batch_id
    batch_dir.mkdir(parents=True, exist_ok=True)
    evaluated_at = datetime.now(timezone.utc).isoformat()

    history_filename = "live_ranking_history.json" if clean_mode == "live" else "manual_ranking_history.json"
    history_path = batch_dir / history_filename
    history: list[dict[str, Any]] = []
    if history_path.exists():
        try:
            loaded_hist = json.loads(history_path.read_text(encoding="utf-8"))
            if isinstance(loaded_hist, list):
                history = loaded_hist
        except Exception:
            history = []

    diag_by_model = {d.model: d for d in diagnostic_findings}
    ranked_items = sorted(
        model_summaries,
        key=lambda s: (0 if s.answered_count > 0 else 1, -s.accuracy, s.avg_latency_ms),
    )
    history.append(
        {
            "cycle": len(history) + 1,
            "mode": clean_mode,
            "timestamp": evaluated_at,
            "trigger": trigger,
            "total_tasks": len(packages),
            "models": [
                {
                    "model": item.model,
                    "provider": item.provider,
                    "accuracy": item.accuracy,
                    "accuracy_pct": item.accuracy,
                    "correct_count": item.correct_count,
                    "wrong_count": item.answered_count - item.correct_count,
                    "answered_count": item.answered_count,
                    "total_count": item.total_count,
                    "error_count": item.error_count,
                    "status": item.status,
                    "sample_error": item.sample_error,
                    "avg_latency_ms": item.avg_latency_ms,
                    "strongest_family": diag_by_model[item.model].strongest_family if item.model in diag_by_model else "none",
                    "weakest_family": diag_by_model[item.model].weakest_family if item.model in diag_by_model else "none",
                }
                for item in ranked_items
            ],
        }
    )
    history = history[-100:]
    history_path.write_text(json.dumps(history, indent=2), encoding="utf-8")
    if clean_mode == "live":
        # Keep ranking_history.json mirrored to live cycles for ZIP export compatibility.
        (batch_dir / "ranking_history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")

    record_eval_results(
        batch_id=batch_id,
        results=results,
        evaluated_at=evaluated_at,
        output_root=output_root,
    )
    record_ranking_snapshot(
        batch_id=batch_id,
        snapshot=history[-1],
        output_root=output_root,
        mode=clean_mode,
    )

    adv_failures = [r for r in results if r.is_adversarial_failure]
    summary = BenchmarkSummary(
        batch_id=batch_id,
        evaluated_at=evaluated_at,
        models=selected_model_ids,
        total_tasks=len(packages),
        overall_accuracy=overall_accuracy,
        by_family=by_family,
        by_difficulty=by_difficulty,
        model_summaries=model_summaries,
        diagnostic_findings=diagnostic_findings,
        question_matrix=question_matrix,
        ranking_history=history,
        adversarial_failure_count=len(adv_failures),
        adversarial_failures=adv_failures,
        results=results,
    )

    if clean_mode == "live":
        (batch_dir / "live_benchmark_report.json").write_text(
            summary.model_dump_json(indent=2), encoding="utf-8"
        )
        return summary

    (batch_dir / "manual_benchmark_report.json").write_text(
        summary.model_dump_json(indent=2), encoding="utf-8"
    )
    (batch_dir / "benchmark_report.json").write_text(
        summary.model_dump_json(indent=2), encoding="utf-8"
    )

    md_lines = [
        f"# VisForge Evaluation Findings — `{batch_id}`",
        "",
        f"- **Evaluated At (UTC):** {summary.evaluated_at}",
        f"- **Total Tasks:** {summary.total_tasks}",
        f"- **Models Evaluated:** {', '.join(selected_model_ids)}",
        f"- **Adversarial Failure Cases:** {summary.adversarial_failure_count}",
        "",
        "## Model Strengths & Weaknesses",
        "",
        "| Model | Provider | Status | Accuracy (Answered) | Answered | Errors | Strongest Family | Weakest Family | Easy->Hard Drop-off | Top Failure Modes |",
        "|---|---|---|---:|---:|---:|---|---|---:|---|",
    ]
    summary_by_m = {s.model: s for s in model_summaries}
    for df in diagnostic_findings:
        ms = summary_by_m[df.model]
        acc_str = f"{df.overall_accuracy}%" if ms.status == "OK" else "API_ERROR"
        md_lines.append(
            f"| `{df.model}` | {df.provider} | {ms.status} | {acc_str} | "
            f"{ms.correct_count}/{ms.answered_count} | {ms.error_count} | "
            f"`{df.strongest_family}` ({df.strongest_family_acc}%) | "
            f"`{df.weakest_family}` ({df.weakest_family_acc}%) | "
            f"{df.difficulty_dropoff:+.1f} pp | {', '.join(df.top_failure_modes)} |"
        )
    if adv_failures:
        md_lines.extend(["", "## Sample Adversarial Failure Cases", ""])
        for af in adv_failures[:12]:
            md_lines.append(
                f"- **{af.task_id}** (`{af.model}`, {af.family.value}/{af.difficulty.value}, `{af.question_type}`): "
                f"Expected `{af.expected_answer}` vs Got `{af.model_answer}`"
            )
    (batch_dir / "evaluation_findings.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")

    csv_path = batch_dir / "benchmark_report.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(
            [
                "task_id",
                "model",
                "provider",
                "family",
                "difficulty",
                "question_type",
                "expected_answer",
                "model_answer",
                "is_correct",
                "status",
                "is_adversarial_failure",
                "latency_ms",
                "error",
            ]
        )
        for r in results:
            writer.writerow(
                [
                    r.task_id,
                    r.model,
                    r.provider,
                    r.family.value,
                    r.difficulty.value,
                    r.question_type,
                    r.expected_answer,
                    r.model_answer,
                    r.is_correct,
                    r.status,
                    r.is_adversarial_failure,
                    r.latency_ms,
                    r.error or "",
                ]
            )

    return summary


def evaluate_single_task_models(
    batch_id: str,
    task_id: str,
    models: list[str | ModelSpec | dict[str, Any]] | None = None,
    output_root: Path | str = DEFAULT_OUTPUT_ROOT,
    api_keys: dict[str, str] | None = None,
    openai_base_url: str | None = None,
    openai_model: str = "openrouter/free",
) -> tuple[list[EvalResult], BenchmarkSummary]:
    """Simultaneously evaluate active Ready models on 1 newly generated task and sync Tab 5 strictly."""
    o_base = (openai_base_url or os.getenv("OPENAI_BASE_URL", "")).strip() or None
    if models is None or len(models) == 0:
        specs = get_active_ready_models()
    else:
        specs = _resolve_model_specs(models, openai_model=openai_model, openai_base_url=o_base)
    keys = _collect_runtime_keys(api_keys=api_keys)

    manifest = load_batch_manifest(batch_id, output_root=output_root)
    packages = [load_task_package(batch_id, t.task_id, output_root=output_root) for t in manifest.tasks]
    target_pkg = load_task_package(batch_id, task_id, output_root=output_root)

    indexed: dict[int, EvalResult] = {}
    with ThreadPoolExecutor(max_workers=max(1, min(16, len(specs)))) as pool:
        future_map = {
            pool.submit(_eval_single, spec, target_pkg, keys, o_base): m_idx
            for m_idx, spec in enumerate(specs)
        }
        for fut in as_completed(future_map):
            m_idx = future_map[fut]
            try:
                indexed[m_idx] = fut.result()
            except Exception as exc:
                spec = specs[m_idx]
                indexed[m_idx] = EvalResult(
                    task_id=target_pkg.task_id,
                    model=spec.model_id,
                    provider=spec.provider,
                    family=target_pkg.family,
                    difficulty=target_pkg.difficulty,
                    question_type=target_pkg.qa.question_type,
                    question=target_pkg.qa.question,
                    expected_answer=target_pkg.qa.answer,
                    model_answer=f"ERROR: {exc}",
                    normalized_expected=normalize_answer(target_pkg.qa.answer, target_pkg.qa.answer_type),
                    normalized_model="",
                    is_correct=False,
                    is_adversarial_failure=False,
                    status="error",
                    latency_ms=0.0,
                    reasoning_steps=target_pkg.qa.reasoning_steps,
                    raw_response="",
                    error=str(exc),
                )

    task_results = [indexed[i] for i in range(len(specs))]

    # Merge strictly into live_benchmark_report.json for active models ONLY so Tab 3 & Tab 5 stay 100% synced
    active_ids = {s.model_id for s in specs}
    report_path = Path(output_root) / batch_id / "live_benchmark_report.json"
    existing_results: list[EvalResult] = []
    if report_path.exists():
        prev = BenchmarkSummary.model_validate_json(report_path.read_text(encoding="utf-8"))
        existing_results = [
            r for r in prev.results
            if r.model in active_ids and r.task_id != task_id
        ]

    all_specs = specs
    all_results = [*existing_results, *task_results]
    evaluated_task_ids = {r.task_id for r in all_results}
    eval_packages = [p for p in packages if p.task_id in evaluated_task_ids] or packages
    updated_summary = _build_and_save_benchmark_summary(
        batch_id=batch_id,
        specs=all_specs,
        packages=eval_packages,
        results=all_results,
        output_root=output_root,
        trigger="stream_cycle",
        mode="live",
    )
    return task_results, updated_summary


def evaluate_task_chunk(
    batch_id: str,
    task_ids: list[str],
    models: list[str | ModelSpec | dict[str, Any]] | None = None,
    output_root: Path | str = DEFAULT_OUTPUT_ROOT,
    api_keys: dict[str, str] | None = None,
    openai_base_url: str | None = None,
    openai_model: str = "openrouter/free",
    trigger: str = "phase2_equal_eval",
) -> tuple[list[EvalResult], BenchmarkSummary]:
    """Evaluate ALL locked models on the exact same `task_ids` slice for equal-denominator live ranking."""
    o_base = (openai_base_url or os.getenv("OPENAI_BASE_URL", "")).strip() or None
    if models is None or len(models) == 0:
        specs = get_active_ready_models()
    else:
        specs = _resolve_model_specs(models, openai_model=openai_model, openai_base_url=o_base)
    keys = _collect_runtime_keys(api_keys=api_keys)

    manifest = load_batch_manifest(batch_id, output_root=output_root)
    packages = [load_task_package(batch_id, t.task_id, output_root=output_root) for t in manifest.tasks]
    target_set = set(task_ids)
    target_pkgs = [p for p in packages if p.task_id in target_set]

    indexed: dict[tuple[int, int], EvalResult] = {}
    if specs and target_pkgs:
        worker_count = min(64, max(16, len(specs) * 10))
        with ThreadPoolExecutor(max_workers=worker_count) as pool:
            future_map = {
                pool.submit(_eval_single, spec, pkg, keys, o_base, 25.0, 1, True): (m_idx, t_idx)
                for t_idx, pkg in enumerate(target_pkgs)
                for m_idx, spec in enumerate(specs)
            }
            for fut in as_completed(future_map):
                idx_pair = future_map[fut]
                try:
                    indexed[idx_pair] = fut.result()
                except Exception as exc:
                    m_idx, t_idx = idx_pair
                    spec = specs[m_idx]
                    pkg = target_pkgs[t_idx]
                    indexed[idx_pair] = EvalResult(
                        task_id=pkg.task_id,
                        model=spec.model_id,
                        provider=spec.provider,
                        family=pkg.family,
                        difficulty=pkg.difficulty,
                        question_type=pkg.qa.question_type,
                        question=pkg.qa.question,
                        expected_answer=pkg.qa.answer,
                        model_answer=f"ERROR: {exc}",
                        normalized_expected=normalize_answer(pkg.qa.answer, pkg.qa.answer_type),
                        normalized_model="",
                        is_correct=False,
                        is_adversarial_failure=False,
                        status="error",
                        latency_ms=0.0,
                        reasoning_steps=pkg.qa.reasoning_steps,
                        raw_response="",
                        error=str(exc),
                    )

    chunk_results: list[EvalResult] = [
        indexed[(m_idx, t_idx)]
        for m_idx in range(len(specs))
        for t_idx in range(len(target_pkgs))
        if (m_idx, t_idx) in indexed
    ]

    active_ids = {s.model_id for s in specs}
    report_path = Path(output_root) / batch_id / "live_benchmark_report.json"
    existing_results: list[EvalResult] = []
    if report_path.exists():
        prev = BenchmarkSummary.model_validate_json(report_path.read_text(encoding="utf-8"))
        existing_results = [
            r for r in prev.results
            if r.model in active_ids and r.task_id not in target_set
        ]

    all_results = [*existing_results, *chunk_results]
    evaluated_task_ids = {r.task_id for r in all_results}
    eval_packages = [p for p in packages if p.task_id in evaluated_task_ids] or packages
    updated_summary = _build_and_save_benchmark_summary(
        batch_id=batch_id,
        specs=specs,
        packages=eval_packages,
        results=all_results,
        output_root=output_root,
        trigger=trigger,
        mode="live",
    )
    return chunk_results, updated_summary


def dispatch_upload_all_models(
    batch_id: str,
    models: list[str | ModelSpec | dict[str, Any]] | None = None,
    output_root: Path | str = DEFAULT_OUTPUT_ROOT,
    api_keys: dict[str, str] | None = None,
    openai_base_url: str | None = None,
    openai_model: str = "openrouter/free",
    progress_cb: Callable[[str, int, int, str], None] | None = None,
) -> list[EvalResult]:
    """Stage 2 (3m Question Upload): Dispatch ALL batch questions to EVERY active Ready model with live per-model progress."""
    o_base = (openai_base_url or os.getenv("OPENAI_BASE_URL", "")).strip() or None
    if models is None or len(models) == 0:
        specs = get_active_ready_models()
    else:
        specs = _resolve_model_specs(models, openai_model=openai_model, openai_base_url=o_base)
    keys = _collect_runtime_keys(api_keys=api_keys)

    manifest = load_batch_manifest(batch_id, output_root=output_root)
    packages = [load_task_package(batch_id, t.task_id, output_root=output_root) for t in manifest.tasks]
    total_tasks = len(packages)
    per_model_done: dict[str, int] = {s.model_id: 0 for s in specs}
    prog_lock = threading.Lock()
    if progress_cb:
        for s in specs:
            progress_cb(s.model_id, 0, total_tasks, "uploading" if total_tasks else "uploaded")

    indexed: dict[tuple[int, int], EvalResult] = {}
    if specs and packages:
        worker_count = min(64, max(16, len(specs) * 10))
        with ThreadPoolExecutor(max_workers=worker_count) as pool:
            # Submit task-first across all models so every Ready model uploads Questions 1..25 simultaneously
            future_map = {
                pool.submit(_eval_single, spec, pkg, keys, o_base, 25.0, 1, True): (m_idx, t_idx)
                for t_idx, pkg in enumerate(packages)
                for m_idx, spec in enumerate(specs)
            }
            for fut in as_completed(future_map):
                m_idx, t_idx = future_map[fut]
                spec = specs[m_idx]
                pkg = packages[t_idx]
                try:
                    res = fut.result()
                except Exception as exc:
                    res = EvalResult(
                        task_id=pkg.task_id,
                        model=spec.model_id,
                        provider=spec.provider,
                        family=pkg.family,
                        difficulty=pkg.difficulty,
                        question_type=pkg.qa.question_type,
                        question=pkg.qa.question,
                        expected_answer=pkg.qa.answer,
                        model_answer=f"ERROR: {exc}",
                        normalized_expected=normalize_answer(pkg.qa.answer, pkg.qa.answer_type),
                        normalized_model="",
                        is_correct=False,
                        is_adversarial_failure=False,
                        status="error",
                        latency_ms=0.0,
                        reasoning_steps=pkg.qa.reasoning_steps,
                        raw_response="",
                        error=str(exc),
                    )
                indexed[(m_idx, t_idx)] = res
                with prog_lock:
                    per_model_done[spec.model_id] = per_model_done.get(spec.model_id, 0) + 1
                    cnt = per_model_done[spec.model_id]
                if progress_cb:
                    progress_cb(spec.model_id, cnt, total_tasks, "uploaded" if cnt >= total_tasks else "uploading")

    staged_results: list[EvalResult] = [
        indexed[(m_idx, t_idx)]
        for m_idx in range(len(specs))
        for t_idx in range(len(packages))
        if (m_idx, t_idx) in indexed
    ]
    staged_path = Path(output_root) / batch_id / "staged_upload_results.json"
    staged_path.parent.mkdir(parents=True, exist_ok=True)
    staged_path.write_text(
        json.dumps([r.model_dump(mode="json") for r in staged_results], indent=2),
        encoding="utf-8",
    )
    return staged_results


def collect_and_rank_cycle(
    batch_id: str,
    models: list[str | ModelSpec | dict[str, Any]] | None = None,
    cycle_number: int = 1,
    output_root: Path | str = DEFAULT_OUTPUT_ROOT,
    api_keys: dict[str, str] | None = None,
    openai_base_url: str | None = None,
    openai_model: str = "openrouter/free",
) -> tuple[BenchmarkSummary, dict[str, Any], dict[str, Any] | None]:
    """Stage 3 (7m Collect & Rank): Finalize grading on ALL 25 questions and update Cycle N vs Cycle N-1 ONLY."""
    o_base = (openai_base_url or os.getenv("OPENAI_BASE_URL", "")).strip() or None
    if models is None or len(models) == 0:
        specs = get_active_ready_models()
    else:
        specs = _resolve_model_specs(models, openai_model=openai_model, openai_base_url=o_base)
    keys = _collect_runtime_keys(api_keys=api_keys)

    manifest = load_batch_manifest(batch_id, output_root=output_root)
    packages = [load_task_package(batch_id, t.task_id, output_root=output_root) for t in manifest.tasks]
    active_ids = {s.model_id for s in specs}

    # Re-use Stage 2 uploaded responses if already dispatched
    staged_path = Path(output_root) / batch_id / "staged_upload_results.json"
    existing_map: dict[tuple[str, str], EvalResult] = {}
    if staged_path.exists():
        try:
            raw_list = json.loads(staged_path.read_text(encoding="utf-8"))
            if isinstance(raw_list, list):
                for row in raw_list:
                    r = EvalResult.model_validate(row)
                    if r.model in active_ids:
                        existing_map[(r.model, r.task_id)] = r
        except Exception:
            existing_map = {}

    missing_pairs = [
        (spec, pkg)
        for spec in specs
        for pkg in packages
        if (spec.model_id, pkg.task_id) not in existing_map
    ]
    if missing_pairs:
        with ThreadPoolExecutor(max_workers=16) as pool:
            futs = {
                pool.submit(_eval_single, spec, pkg, keys, o_base): (spec, pkg)
                for spec, pkg in missing_pairs
            }
            for fut in as_completed(futs):
                spec, pkg = futs[fut]
                try:
                    existing_map[(spec.model_id, pkg.task_id)] = fut.result()
                except Exception as exc:
                    existing_map[(spec.model_id, pkg.task_id)] = EvalResult(
                        task_id=pkg.task_id,
                        model=spec.model_id,
                        provider=spec.provider,
                        family=pkg.family,
                        difficulty=pkg.difficulty,
                        question_type=pkg.qa.question_type,
                        question=pkg.qa.question,
                        expected_answer=pkg.qa.answer,
                        model_answer=f"ERROR: {exc}",
                        normalized_expected=normalize_answer(pkg.qa.answer, pkg.qa.answer_type),
                        normalized_model="",
                        is_correct=False,
                        is_adversarial_failure=False,
                        status="error",
                        latency_ms=0.0,
                        reasoning_steps=pkg.qa.reasoning_steps,
                        raw_response="",
                        error=str(exc),
                    )

    all_results: list[EvalResult] = [
        existing_map[(spec.model_id, pkg.task_id)]
        for spec in specs
        for pkg in packages
        if (spec.model_id, pkg.task_id) in existing_map
    ]

    summary = _build_and_save_benchmark_summary(
        batch_id=batch_id,
        specs=specs,
        packages=packages,
        results=all_results,
        output_root=output_root,
        trigger=f"cycle_{cycle_number}",
        mode="live",
    )

    # Shift previous completed cycle into previous_cycle_ranking (Cycle N-1 ONLY)
    prev_current = get_current_cycle_ranking(output_root=output_root)
    latest_snap = summary.ranking_history[-1] if summary.ranking_history else {
        "cycle": cycle_number,
        "timestamp": summary.evaluated_at,
        "trigger": f"cycle_{cycle_number}",
        "total_tasks": summary.total_tasks,
        "models": [],
    }
    current_snap = {
        **latest_snap,
        "phase_number": cycle_number,
        "batch_id": batch_id,
    }
    prev_snapshot_out = get_previous_cycle_ranking(output_root=output_root)
    if prev_current and (
        prev_current.get("batch_id") != batch_id or prev_current.get("phase_number") != cycle_number
    ):
        prev_snapshot_out = prev_current
        set_app_state("previous_cycle_ranking", prev_snapshot_out, output_root=output_root)
    set_app_state("current_cycle_ranking", current_snap, output_root=output_root)
    return summary, current_snap, prev_snapshot_out


def _select_packages(packages: list[TaskPackage], max_tasks: int | None) -> list[TaskPackage]:
    """Select up to `max_tasks` tasks with stratified 1-per-family priority first."""
    if max_tasks is None or max_tasks <= 0 or len(packages) <= max_tasks:
        return packages

    chosen: list[TaskPackage] = []
    chosen_ids: set[str] = set()
    seen_families: set[VisualFamily] = set()
    for pkg in packages:
        if pkg.family not in seen_families:
            seen_families.add(pkg.family)
            chosen.append(pkg)
            chosen_ids.add(pkg.task_id)
            if len(chosen) >= max_tasks:
                return chosen

    for pkg in packages:
        if pkg.task_id not in chosen_ids:
            chosen.append(pkg)
            chosen_ids.add(pkg.task_id)
            if len(chosen) >= max_tasks:
                break
    return chosen


def evaluate_batch(
    batch_id: str,
    models: list[str | ModelSpec | dict[str, Any]] | None = None,
    output_root: Path | str = DEFAULT_OUTPUT_ROOT,
    api_keys: dict[str, str] | None = None,
    gemini_api_key: str | None = None,
    openrouter_api_key: str | None = None,
    groq_api_key: str | None = None,
    openai_base_url: str | None = None,
    openai_model: str = "openrouter/free",
    max_tasks: int | None = 11,
) -> BenchmarkSummary:
    """Run selected models across up to `max_tasks` tasks in parallel and export reports + question matrix."""
    o_base = (openai_base_url or os.getenv("OPENAI_BASE_URL", "")).strip() or None
    specs = _resolve_model_specs(models, openai_model=openai_model, openai_base_url=o_base)

    manifest = load_batch_manifest(batch_id, output_root=output_root)
    all_packages = [
        load_task_package(batch_id, t.task_id, output_root=output_root)
        for t in manifest.tasks
    ]
    packages = _select_packages(all_packages, max_tasks=max_tasks)

    keys = _collect_runtime_keys(
        api_keys=api_keys,
        gemini_api_key=gemini_api_key,
        openrouter_api_key=openrouter_api_key,
        groq_api_key=groq_api_key,
    )

    has_remote = any(s.provider != "offline" for s in specs)
    indexed_results: dict[tuple[int, int], EvalResult] = {}

    if has_remote and len(specs) * len(packages) > 1:
        worker_count = min(64, max(16, len(specs) * 10))
        with ThreadPoolExecutor(max_workers=worker_count) as pool:
            future_map = {
                pool.submit(_eval_single, spec, pkg, keys, o_base, 25.0, 1, True): (m_idx, t_idx)
                for t_idx, pkg in enumerate(packages)
                for m_idx, spec in enumerate(specs)
            }
            for fut in as_completed(future_map):
                idx_pair = future_map[fut]
                try:
                    indexed_results[idx_pair] = fut.result()
                except Exception as exc:
                    m_idx, t_idx = idx_pair
                    spec = specs[m_idx]
                    pkg = packages[t_idx]
                    indexed_results[idx_pair] = EvalResult(
                        task_id=pkg.task_id,
                        model=spec.model_id,
                        provider=spec.provider,
                        family=pkg.family,
                        difficulty=pkg.difficulty,
                        question_type=pkg.qa.question_type,
                        question=pkg.qa.question,
                        expected_answer=pkg.qa.answer,
                        model_answer=f"ERROR: {exc}",
                        normalized_expected=normalize_answer(pkg.qa.answer, pkg.qa.answer_type),
                        normalized_model="",
                        is_correct=False,
                        is_adversarial_failure=False,
                        status="error",
                        latency_ms=0.0,
                        reasoning_steps=pkg.qa.reasoning_steps,
                        raw_response="",
                        error=str(exc),
                    )
    else:
        for m_idx, spec in enumerate(specs):
            for t_idx, pkg in enumerate(packages):
                indexed_results[(m_idx, t_idx)] = _eval_single(spec, pkg, keys, o_base)

    results: list[EvalResult] = [
        indexed_results[(m_idx, t_idx)]
        for m_idx in range(len(specs))
        for t_idx in range(len(packages))
    ]

    return _build_and_save_benchmark_summary(
        batch_id=batch_id,
        specs=specs,
        packages=packages,
        results=results,
        output_root=output_root,
    )
