#!/usr/bin/env python3
"""Discovery of the official Ollama catalogue, without third-party dependencies.

The Ollama registry is the source of the tags that `ollama pull` can really install. The families of
the official library are read first, then their /tags pages, to get the variants, sizes and context
lengths. Models that do not write text (embeddings, decisions, audio only) and cloud models are left out
of the generative benchmark.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timedelta, timezone
from html.parser import HTMLParser
from pathlib import Path
import json
import re
import time
from urllib.error import HTTPError, URLError
from urllib.parse import unquote, urlsplit
from urllib.request import Request, urlopen

OLLAMA_BASE = "https://ollama.com"
INDEX_URL = OLLAMA_BASE + "/library?sort=newest"
# No size limit since 1.6.0: every local variant is listed and the RAM slider of the Models tab
# filters the display. What the memory of this computer allows is worked out at display time
# (llb_machine.py), never written in the catalogue.
UNSPECIFIED = "Not specified"
UNKNOWN_PUBLISHER = "Not specified"
RAM_FACTOR = 1.15
RAM_RUNTIME_GB = 0.5
HTTP_TIMEOUT = 18
MAX_WORKERS = 8
# A page that does not answer takes up to a minute (three attempts). Beyond this number, the site is slow or
# refuses the requests: the pages left wait for the next scan, instead of half an hour of vain attempts.
MAX_FAILED_PAGES = 10

SKIP_FAMILY_HINTS = (
    "embed", "rerank", "whisper", "text-to-speech", "speech-to-text",
    "-tts", "-audio", "audio-", "parler-tts",
)
SKIP_TAG_HINTS = (
    "mlx", "nvfp4", "mxfp8", "mxint", "cloud", "adapter", "mmproj",
    "projector", "bf16", "fp16", "fp32",
)
# Weights in MLX format (1.24.0): only Ollama on a Mac with an Apple chip can load them; elsewhere the
# download fails ("this model requires MLX support, but the MLX runtime is not available"). The name of
# the tag does not always say so: on ollama.com, d1-omni:2b and d3.1-nano:2b have the same digest as
# d1-omni:2b-mlx-bf16 and d3.1-nano:2b-nvfp4, marked "MLX" in the list of tags.
MLX_TAG_HINTS = ("mlx", "nvfp4", "mxfp8", "mxint")
# “int4” and “int8” are quantizations of the MLX weights only (GGUF weights say q4_K_M, q8_0…), and
# ollama.com does not mark them: qwen3.5:27b-int4 was offered until 2.2.1.
MLX_QUANTIZATION = re.compile(r"(?:^|-)int[48](?=$|-)")
# Labels of ollama.com for the models that do not write text (2.2.1). A “decision” model (kev, d1, tev1…)
# only returns choices, probabilities and scores: Ollama never gives it the “completion” capability and
# refuses every conversation ("does not support chat"), so none of the questions can be asked.
NO_CHAT_LABELS = frozenset({"decision"})
FAMILY_LABELS = {
    "qwen": "Qwen", "gemma": "Gemma", "granite": "Granite",
    "llama": "Llama", "ministral": "Ministral", "mistral": "Mistral",
    "deepseek": "DeepSeek", "nemotron": "Nemotron", "phi": "Phi",
    "lfm": "LFM", "smollm": "SmolLM", "aya-expanse": "Aya Expanse", "aya": "Aya",
    "gpt-oss": "GPT-OSS", "devstral": "Devstral", "command": "Command",
    "olmo": "OLMo", "rnj": "RNJ", "exaone": "EXAONE",
}
PUBLISHERS = {
    "qwen": "Alibaba Cloud · Qwen", "gemma": "Google",
    "granite": "IBM", "llama": "Meta", "ministral": "Mistral AI",
    "mistral": "Mistral AI", "deepseek": "DeepSeek",
    "nemotron": "NVIDIA", "phi": "Microsoft", "lfm": "Liquid AI",
    "smollm": "Hugging Face", "aya": "Cohere For AI",
    "gpt-oss": "OpenAI", "devstral": "Mistral AI",
    "command": "Cohere", "olmo": "Allen Institute for AI",
    "rnj": "Essential AI", "exaone": "LG AI Research",
}


class _AnchorParser(HTMLParser):
    """Collects the visible text of each HTML anchor: whole, and piece by piece (one per HTML element)."""

    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.current_href = None
        self.current_text = []
        self.links = []

    def handle_starttag(self, tag, attrs):
        if tag.lower() == "a":
            attrs = dict(attrs)
            self.current_href = attrs.get("href")
            self.current_text = []

    def handle_data(self, data):
        if self.current_href:
            self.current_text.append(data)

    def handle_endtag(self, tag):
        if tag.lower() == "a" and self.current_href:
            pieces = [" ".join(piece.split()) for piece in self.current_text]
            self.links.append((self.current_href, " ".join(piece for piece in pieces if piece), pieces))
            self.current_href = None
            self.current_text = []


def _fetch_html(url: str) -> str:
    request = Request(url, headers={
        "User-Agent": "Local-LLM-Benchmark/2.0 (+https://github.com/Helioth/local-llm-bench)",
        "Accept": "text/html,application/xhtml+xml",
    })
    last_error = None
    for attempt in range(3):
        try:
            with urlopen(request, timeout=HTTP_TIMEOUT) as response:
                charset = response.headers.get_content_charset() or "utf-8"
                return response.read().decode(charset, errors="replace")
        except HTTPError as exc:
            last_error = exc
            if exc.code not in (408, 425, 429, 500, 502, 503, 504) or attempt == 2:
                break
        except (URLError, TimeoutError, OSError) as exc:
            last_error = exc
            if attempt == 2:
                break
        time.sleep(0.5 * (attempt + 1))
    raise RuntimeError(f"Ollama source unreachable ({url}): {last_error}")


def parse_library_index(html: str) -> list[dict]:
    """Extracts the families of the library (not the links to their tags)."""
    parser = _AnchorParser()
    parser.feed(html)
    found = {}
    for href, text, pieces in parser.links:
        path = unquote(urlsplit(href).path).strip("/")
        parts = path.split("/")
        if len(parts) != 2 or parts[0] != "library" or ":" in parts[1]:
            continue
        slug = parts[1].strip()
        if not slug or slug in ("tags", "search"):
            continue
        found.setdefault(slug, {
            "slug": slug,
            "card_text": text,
            "url": OLLAMA_BASE + "/library/" + slug,
            # A label stands alone in its element: the same word inside a description does not count.
            "can_chat": not NO_CHAT_LABELS.intersection(piece.casefold() for piece in pieces),
        })
    return list(found.values())


def parse_tag_page(html: str, slug: str) -> list[dict]:
    """Extracts the Ollama tags, their sizes, context lengths, digests and dates."""
    parser = _AnchorParser()
    parser.feed(html)
    result = []
    for href, text, _pieces in parser.links:
        path = unquote(urlsplit(href).path).strip("/")
        parts = path.split("/")
        if len(parts) != 2 or parts[0] != "library" or ":" not in parts[1]:
            continue
        family, tag = parts[1].split(":", 1)
        if family != slug or not tag:
            continue
        clean = " ".join(text.split())
        size_values = []
        for number, unit in re.findall(r"(\d+(?:\.\d+)?)\s*(GB|MB)\b", clean, re.I):
            value = float(number)
            size_values.append(value if unit.upper() == "GB" else value / 1000.0)
        context_match = re.search(
            r"(\d+(?:\.\d+)?)\s*([KMG])\s+context\s+window", clean, re.I
        )
        context = (context_match.group(1) + context_match.group(2).upper()) if context_match else ""
        # Short form ("2d") only as an isolated word: without these limits, the search caught
        # "986M" in "986MB" or "9016d" in a digest.
        age_match = re.search(
            r"(?<![\w.])(yesterday|today|\d+\s+(?:minutes?|hours?|days?|weeks?|months?|years?)\s+ago"
            r"|\d+\s*(?:mo|[mhdwy]))(?![\w.])",
            clean, re.I
        )
        digest_match = re.search(r"\b([a-f0-9]{12,64})\b", clean, re.I)
        result.append({
            "name": f"{slug}:{tag}",
            "tag": tag,
            "disk_gb": max(size_values) if size_values else None,
            "context": context,
            "release": age_match.group(1) if age_match else UNSPECIFIED,
            "digest": digest_match.group(1) if digest_match else "",
            "tag_text": clean,
        })
    return result


def _parameter_class(tag: str) -> str:
    match = re.search(r"(?:^|[-_])((?:e[24]|\d+(?:\.\d+)?))b(?=$|[-_])", tag.lower())
    if not match:
        return ""
    raw = match.group(1)
    return raw.upper() + "B" if raw.startswith("e") else raw + "B"


def _tag_rank(tag: str) -> int:
    lower = tag.lower()
    if not re.search(r"q[234568](?:_|$|[-])", lower):
        return 0
    if "q4_k_m" in lower or "q4_0" in lower:
        return 1
    if re.search(r"q5(?:_|$|[-])", lower):
        return 2
    if re.search(r"q6(?:_|$|[-])", lower):
        return 3
    if re.search(r"q8(?:_|$|[-])", lower):
        return 4
    if re.search(r"q3(?:_|$|[-])", lower):
        return 5
    return 6


def _family_for(slug: str) -> str:
    lower = slug.lower()
    for prefix, label in FAMILY_LABELS.items():
        if lower.startswith(prefix):
            return label
    return re.sub(r"[-_.]+", " ", slug).title()


def _publisher_for(slug: str) -> str:
    lower = slug.lower()
    for prefix, publisher in PUBLISHERS.items():
        if lower.startswith(prefix):
            return publisher
    return UNKNOWN_PUBLISHER


def _description(card_text: str, slug: str) -> str:
    """Presentation of a family, read on ollama.com by this computer; the facts are added at display time."""
    text = card_text.strip()
    if text.lower().startswith(slug.lower()):
        text = text[len(slug):].strip(" ·:-")
    text = re.sub(r"\s+(?:vision|tools|thinking|embedding|decision|audio|cloud)\s+.*$", "", text, flags=re.I)
    return re.sub(r"\s+\d+(?:\.\d+)?[bBmM](?:\s+.*)?$", "", text).strip()[:420]


def model_facts(model: dict) -> str:
    """What the catalogue knows for certain about a model, in one sentence."""
    facts = [f"Official Ollama tag {model.get('name')}"]
    if model.get("disk_gb"):
        facts.append(f"download {float(model['disk_gb']):.2f} GB")
    if model.get("context") not in (None, "", UNSPECIFIED):
        facts.append(f"stated context {model['context']}")
    return "; ".join(facts) + "."


def is_mlx_tag(tag: dict) -> bool:
    """True if the tag holds MLX weights, from its name or its "MLX" mark on ollama.com."""
    name = str(tag.get("tag", "")).casefold()
    return (any(hint in name for hint in MLX_TAG_HINTS) or MLX_QUANTIZATION.search(name) is not None
            or re.search(r"\bMLX\b", str(tag.get("tag_text", ""))) is not None)


def mlx_aliases(tags: list[dict]) -> list[str]:
    """Tags with an ordinary name that are in fact MLX weights (same digest as an MLX tag)."""
    digests = {tag.get("digest") for tag in tags if tag.get("digest") and is_mlx_tag(tag)}
    return sorted({str(tag["name"]) for tag in tags
                   if tag.get("digest") in digests and not is_mlx_tag(tag)})


def select_installable_tags(slug: str, tags: list[dict], card_text: str = "") -> list[dict]:
    """One representative variant per size, with a preference for the usual Ollama tags."""
    family_text = (slug + " " + card_text).casefold()
    if any(hint in family_text for hint in SKIP_FAMILY_HINTS) or "cloud" in slug.casefold():
        return []

    mlx_digests = {tag.get("digest") for tag in tags if tag.get("digest") and is_mlx_tag(tag)}
    candidates = []
    for tag in tags:
        name = str(tag.get("tag", ""))
        lower = name.casefold()
        if any(hint in lower for hint in SKIP_TAG_HINTS) or is_mlx_tag(tag):
            continue
        if tag.get("digest") and tag["digest"] in mlx_digests:
            continue    # alias of an MLX variant, useless outside a Mac with an Apple chip
        if not tag.get("disk_gb") or float(tag["disk_gb"]) <= 0:
            continue
        ram_gb = round(float(tag["disk_gb"]) * RAM_FACTOR + RAM_RUNTIME_GB, 1)
        if "text" not in str(tag.get("tag_text", "")).casefold():
            continue
        param = _parameter_class(name)
        if not param and lower != "latest":
            continue
        candidates.append((param or "latest", _tag_rank(name), tag, ram_gb))

    # The "latest" tag is only useful when there is no variant with an explicit size.
    sized = [item for item in candidates if item[0] != "latest"]
    pool = sized or [item for item in candidates if item[0] == "latest"]
    best = {}
    for param, rank, tag, ram_gb in pool:
        previous = best.get(param)
        key = (rank, float(tag["disk_gb"]), tag["name"])
        if previous is None or key < previous[0]:
            best[param] = (key, tag, ram_gb)

    selected = []
    seen_digests = set()
    for param in sorted(best, key=lambda value: (value == "latest", value)):
        _, tag, ram_gb = best[param]
        digest = tag.get("digest")
        if digest and digest in seen_digests:
            continue
        if digest:
            seen_digests.add(digest)
        selected.append({
            "name": tag["name"],
            "family": _family_for(slug),
            "parameters": param if param != "latest" else UNSPECIFIED,
            "disk_gb": round(float(tag["disk_gb"]), 3),
            "ram_gb": ram_gb,
            "publisher": _publisher_for(slug),
            "release": tag.get("release") or UNSPECIFIED,
            "description": _description(card_text, slug),
            "context": tag.get("context") or UNSPECIFIED,
            "url": OLLAMA_BASE + "/library/" + slug,
            "source": "ollama-library",
            "digest": digest or "",
        })
    return selected


def discover_catalog(existing_models: list[dict] | None = None) -> tuple[list[dict], dict]:
    """Discovers all the local generative variants (without a size limit)."""
    index_html = _fetch_html(INDEX_URL)
    families = parse_library_index(index_html)
    if len(families) < 30:
        raise RuntimeError(f"The Ollama page returned only {len(families)} families; catalogue unchanged.")

    # Leaves out at once the families that are not generative (embeddings, decisions, reranking, audio only).
    candidates = [
        family for family in families
        if family["can_chat"]
        and not any(hint in family["slug"].casefold() for hint in SKIP_FAMILY_HINTS)
        and "embed" not in family["card_text"].casefold()
    ]
    discovered = []
    mlx_only = set()
    errors = 0
    failed = []

    def scan(family):
        slug = family["slug"]
        if len(failed) >= MAX_FAILED_PAGES:
            raise RuntimeError(f"page of {slug} not read: ollama.com no longer answers")
        try:
            html = _fetch_html(f"{OLLAMA_BASE}/library/{slug}/tags")
        except Exception:
            failed.append(slug)
            raise
        tags = parse_tag_page(html, slug)
        return select_installable_tags(slug, tags, family["card_text"]), mlx_aliases(tags)

    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
        futures = {executor.submit(scan, family): family["slug"] for family in candidates}
        for future in as_completed(futures):
            try:
                selected, aliases = future.result()
                discovered.extend(selected)
                mlx_only.update(aliases)
            except Exception:
                errors += 1

    # Existing entries enrich publisher/family labels for model names already curated.
    existing = {str(item.get("name")): item for item in (existing_models or [])}
    for item in discovered:
        known = existing.get(item["name"])
        if known:
            item["family"] = known.get("family") or item["family"]
            item["publisher"] = known.get("publisher") or item["publisher"]
    discovered.sort(key=lambda item: (item["family"].casefold(), item["name"].casefold()))
    if not discovered:
        raise RuntimeError("No installable variant could be extracted from the Ollama pages.")
    return discovered, {
        "source_url": INDEX_URL,
        "families_seen": len(families),
        "families_scanned": len(candidates),
        "tag_models": len(discovered),
        "tag_pages_failed": errors,
        # Removed from the catalogue when merging, even if an earlier scan had added them.
        "mlx_only": sorted(mlx_only),
        # Families that do not write text: their entries, added by an earlier scan, are no longer offered.
        "no_chat": sorted(family["slug"] for family in families if not family["can_chat"]),
    }


def merge_catalog(payload: dict, discovered: list[dict], stats: dict | None = None) -> tuple[dict, dict]:
    """Adds the new models without overwriting the curated descriptions of the catalogue."""
    result = dict(payload)
    mlx_only = set((stats or {}).get("mlx_only") or [])
    merged = [dict(item) for item in payload.get("models", []) if str(item.get("name")) not in mlx_only]
    removed_mlx = len(payload.get("models", [])) - len(merged)
    by_name = {str(item.get("name")): index for index, item in enumerate(merged)}
    added = 0
    updated = 0
    for item in discovered:
        name = item["name"]
        if name not in by_name:
            by_name[name] = len(merged)
            merged.append(dict(item))
            added += 1
            continue
        index = by_name[name]
        old = merged[index]
        # Update the metadata checked by Ollama, but keep the curated descriptions and the
        # family/publisher names already set.
        replacement = dict(item)
        replacement["description"] = old.get("description") or item.get("description", "")
        replacement["family"] = old.get("family") or item.get("family", "")
        replacement["publisher"] = old.get("publisher") or item.get("publisher", "")
        replacement["ram_gb"] = max(
            float(old.get("ram_gb", 0) or 0),
            float(item.get("ram_gb", 0) or 0),
        )
        replacement["source"] = "ollama-library"
        merged[index] = replacement
        updated += 1
    result["models"] = merged
    now = datetime.now(timezone.utc).isoformat(timespec="seconds")
    result["updated"] = datetime.now().astimezone().date().isoformat()
    result["discovery"] = {
        "checked_at": now,
        "source": "Ollama Library",
        **(stats or {}),
        "added": added,
        "updated": updated,
        "total_catalog_models": len(merged),
        "size_limit": "none",
        "mlx_only": sorted(mlx_only),
        "no_chat": sorted((stats or {}).get("no_chat") or []),
        "removed_mlx": removed_mlx,
    }
    return result, {"added": added, "updated": updated, "total": len(merged)}


def refresh_due(payload: dict, interval_hours: int = 24) -> bool:
    """True if the automatic discovery is missing, out of date or partly failed."""
    discovery = payload.get("discovery", {})
    # A scan older than 1.6.0 left out the variants estimated above 24 GB: it is done again to list
    # every available model.
    if "max_estimated_ram_gb" in discovery or "max_tag_disk_gb" in discovery:
        return True
    # A scan older than 1.24.0 may have added aliases of MLX variants, and one older than 2.2.1 models
    # that do not write text: it is done again.
    if discovery and not {"mlx_only", "no_chat"} <= set(discovery):
        return True
    # A partial scan is retried sooner rather than treating missing pages as current.
    try:
        if int(discovery.get("tag_pages_failed", 0) or 0) > 0:
            interval_hours = min(int(interval_hours), 1)
    except (TypeError, ValueError):
        interval_hours = min(int(interval_hours), 1)
    value = discovery.get("checked_at")
    if not value:
        return True
    try:
        checked = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
        if checked.tzinfo is None:
            checked = checked.replace(tzinfo=timezone.utc)
        return datetime.now(timezone.utc) - checked.astimezone(timezone.utc) >= timedelta(hours=interval_hours)
    except (TypeError, ValueError):
        return True


def clean_release(release, digest: str = "") -> str:
    """Discards the "dates" extracted by mistake before version 1.5.1 of the parser.

    A short form found in the digest ("3d" of 3ddd2d3fc8d2) or ending with a capital "M" (size in MB)
    is not a date.
    """
    text = str(release or "").strip()
    if not text:
        return UNSPECIFIED
    if re.fullmatch(r"\d+\s*(?:mo|[mhdwy])", text, re.I):
        if text.endswith("M") or text.lower() in str(digest or "").lower():
            return UNSPECIFIED
    return text


def sanitize_catalog(payload: dict, mlx_only=None, no_chat=None) -> dict:
    """Corrects, when reading a catalogue, the values known to be wrong.

    mlx_only: names to leave out in addition to those recorded by the discovery of the catalogue.
    no_chat: families that do not write text, for a catalogue whose discovery does not know them yet. Their
    models are kept with the mark “no_chat”: one that is installed must stay visible, to be removed.
    """
    result = dict(payload)
    discovery = payload.get("discovery") or {}
    mlx_only = set(mlx_only or []) | set(discovery.get("mlx_only") or [])
    no_chat = set(discovery.get("no_chat", no_chat) or [])
    models = []
    for item in payload.get("models", []) or []:
        family, _, tag = str(item.get("name")).partition(":")
        if item.get("name") in mlx_only or is_mlx_tag({"tag": tag}):
            continue    # MLX weights: do not run outside a Mac with an Apple chip
        item = dict(item)
        item.pop("no_chat", None)
        if family in no_chat:
            item["no_chat"] = True
        if "release" in item:
            item["release"] = clean_release(item.get("release"), item.get("digest", ""))
        if not item.get("publisher"):
            item["publisher"] = UNKNOWN_PUBLISHER
        models.append(item)
    result["models"] = models
    return result


def combine_catalogs(bundled: dict, discovered_payload: dict | None) -> dict:
    """Puts the discovered catalogue (user profile) on top of the bundled catalogue.

    The bundled catalogue stays the editorial reference: an update of LLB can add models to it or
    correct descriptions. The discovered file brings the tags found in the Ollama library and the
    state of the latest scan.
    """
    if not isinstance(discovered_payload, dict) or not discovered_payload.get("models"):
        return sanitize_catalog(bundled)
    result = dict(discovered_payload)
    merged = [dict(item) for item in discovered_payload.get("models", [])]
    by_name = {str(item.get("name")): index for index, item in enumerate(merged)}
    for item in bundled.get("models", []):
        name = str(item.get("name"))
        if name not in by_name:
            by_name[name] = len(merged)
            merged.append(dict(item))
            continue
        current = merged[by_name[name]]
        for key in ("description", "family", "publisher"):
            if item.get(key):
                current[key] = item[key]
    result["models"] = merged
    dates = [str(value) for value in (bundled.get("updated"), discovered_payload.get("updated")) if value]
    if dates:
        result["updated"] = max(dates)
    # The MLX aliases and the families without text known by the bundled catalogue also apply to an older
    # local catalogue, without touching its discovery: refresh_due must still see a scan to do again there.
    known = bundled.get("discovery") or {}
    return sanitize_catalog(result, known.get("mlx_only"), known.get("no_chat"))


def offered_models(models: list[dict], installed) -> list[dict]:
    """The models to list: not those that Ollama refuses to talk with, unless one is installed (to remove it).

    Only a technical incompatibility hides a model. One that is too big for the memory of the machine is
    listed: the interface gives its advice, and asks for a confirmation before the download.
    """
    return [item for item in models if not item.get("no_chat") or item.get("name") in installed]


def write_catalog(path: Path, payload: dict) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)
