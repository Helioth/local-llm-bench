import unittest
from datetime import datetime, timedelta, timezone
from unittest import mock

import llb_catalog
from llb_catalog import (
    combine_catalogs,
    merge_catalog,
    mlx_aliases,
    offered_models,
    parse_library_index,
    parse_tag_page,
    refresh_due,
    select_installable_tags,
)

class CatalogDiscoveryTests(unittest.TestCase):
    INDEX = """
    <html><body>
      <a href="/library/qwen3.8"><span>qwen3.8</span> New Qwen language model tools thinking 27b</a>
      <a href="/library/nomic-embed-text">nomic-embed-text embedding model</a>
      <a href="/library/qwen3.8:27b">tag link, not a family</a>
      <a href="/library/qwen3.8/tags">tags link, not a family</a>
    </body></html>
    """

    TAGS = """
    <html><body>
      <a href="/library/qwen3.8:latest">
        qwen3.8:latest abcdef123456 · 18GB - 19GB · 256K context window · Text, Image input · 2 days ago
      </a>
      <a href="/library/qwen3.8:27b-q4_K_M">
        qwen3.8:27b-q4_K_M abcdef123456 · 18GB · 256K context window · Text, Image input · 2 days ago
      </a>
      <a href="/library/qwen3.8:27b-mlx">
        qwen3.8:27b-mlx MLX 18GB · 256K context window · Text, Image input · 2 days ago
      </a>
      <a href="/library/qwen3.8:122b">
        qwen3.8:122b 81GB · 256K context window · Text, Image input · 2 days ago
      </a>
      <a href="/library/qwen3.8:8b-cloud">
        qwen3.8:8b-cloud cloud · 8GB · 64K context window · Text input
      </a>
    </body></html>
    """

    def test_library_index_finds_families_not_tags_or_embeddings(self):
        families = parse_library_index(self.INDEX)
        self.assertEqual([item["slug"] for item in families], ["qwen3.8", "nomic-embed-text"])

    def test_tag_parser_extracts_exact_tag_size_context_digest_and_age(self):
        tags = parse_tag_page(self.TAGS, "qwen3.8")
        by_name = {item["name"]: item for item in tags}
        self.assertEqual(by_name["qwen3.8:27b-q4_K_M"]["disk_gb"], 18.0)
        self.assertEqual(by_name["qwen3.8:latest"]["disk_gb"], 19.0)
        self.assertEqual(by_name["qwen3.8:27b-q4_K_M"]["context"], "256K")
        self.assertEqual(by_name["qwen3.8:27b-q4_K_M"]["digest"], "abcdef123456")
        self.assertEqual(by_name["qwen3.8:27b-q4_K_M"]["release"], "2 days ago")
        abbreviated = parse_tag_page(
            '<a href="/library/qwen3.8:4b">qwen3.8:4b abcdef123456 · 3GB · 64K context window · Text input · 2d</a>',
            "qwen3.8"
        )
        self.assertEqual(abbreviated[0]["release"], "2d")

    def test_digest_and_size_are_never_taken_for_a_release_date(self):
        # Regression: “9016d” (digest df5fd9016d22), “3d” (3ddd2d3fc8d2) and “986M” (986MB)
        # were shown as publication dates.
        for text in ('qwen3.8:4b df5fd9016d22 · 986MB · 32K context window · Text input',
                     'qwen3.8:4b 3ddd2d3fc8d2 · 776MB · 16K context window · Text'):
            tag = parse_tag_page(f'<a href="/library/qwen3.8:4b">{text}</a>', "qwen3.8")[0]
            self.assertEqual(tag["release"], "Not specified", text)

    def test_stored_bogus_release_and_publisher_are_cleaned_on_read(self):
        from llb_catalog import clean_release, combine_catalogs
        self.assertEqual(clean_release("3d", "3ddd2d3fc8d2"), "Not specified")
        self.assertEqual(clean_release("986M", "d7372fd82851"), "Not specified")
        self.assertEqual(clean_release("2 months ago", "abc"), "2 months ago")
        self.assertEqual(clean_release("2d", "abcdef123456"), "2d")
        bundled = {"models": [{"name": "x:1b", "release": "9016d", "digest": "df5fd9016d22",
                               "publisher": ""}]}
        model = combine_catalogs(bundled, None)["models"][0]
        self.assertEqual(model["release"], "Not specified")
        self.assertEqual(model["publisher"], "Not specified")

    def test_select_keeps_one_local_tag_per_size_without_size_limit(self):
        tags = parse_tag_page(self.TAGS, "qwen3.8")
        models = select_installable_tags(
            "qwen3.8", tags,
            "qwen3.8 Qwen language model tools thinking 27b"
        )
        # MLX, cloud and “latest” stay out; the 122b variant (81 GB) is listed: the catalogue
        # has no size limit, and its descriptions say nothing about the memory of a machine.
        by_name = {item["name"]: item for item in models}
        self.assertEqual(sorted(by_name), ["qwen3.8:122b", "qwen3.8:27b-q4_K_M"])
        medium, heavy = by_name["qwen3.8:27b-q4_K_M"], by_name["qwen3.8:122b"]
        self.assertEqual(medium["parameters"], "27B")
        self.assertTrue(15.0 < medium["ram_gb"] <= 24.0)
        self.assertTrue(medium["description"])
        self.assertGreater(heavy["ram_gb"], 90.0)
        self.assertNotRegex(medium["description"] + heavy["description"], r"(?i)\bRAM\b|cannot run")
        self.assertEqual(medium["source"], "ollama-library")

    def test_catalog_scanned_with_the_former_size_limit_is_rescanned(self):
        recent = datetime.now(timezone.utc).isoformat()
        self.assertTrue(refresh_due({"discovery": {"checked_at": recent, "max_estimated_ram_gb": 24.0}}))
        self.assertFalse(refresh_due({"discovery": {"checked_at": recent, "size_limit": "none", "mlx_only": [],
                                                      "no_chat": []}}))

    def test_catalog_scanned_before_the_mlx_filter_is_rescanned(self):
        recent = datetime.now(timezone.utc).isoformat()
        self.assertTrue(refresh_due({"discovery": {"checked_at": recent, "size_limit": "none", "no_chat": []}}))

    def test_catalog_scanned_before_the_decision_filter_is_rescanned(self):
        recent = datetime.now(timezone.utc).isoformat()
        self.assertTrue(refresh_due({"discovery": {"checked_at": recent, "size_limit": "none", "mlx_only": []}}))

    # Real tag page of d1-omni, shortened: “2b” has the digest of “2b-mlx-bf16”.
    MLX_TAGS = """
    <a href="/library/d1-omni:latest">d1-omni:latest 1ba59f63e836 • 850MB • 125K context window • Text, Image input • 2 months ago</a>
    <a href="/library/d1-omni:2b">d1-omni:2b 5f8373a90ed1 • 4.4GB • 125K context window • Text, Image input • 1 month ago</a>
    <a href="/library/d1-omni:600m-q8_0">d1-omni:600m-q8_0 1ba59f63e836 • 850MB • 125K context window • Text, Image input • 2 months ago</a>
    <a href="/library/d1-omni:2b-mlx-bf16">d1-omni:2b-mlx-bf16 MLX 5f8373a90ed1 • 4.4GB • 125K context window • Text, Image input • 1 month ago</a>
    <a href="/library/d1-omni:2b-nvfp4">d1-omni:2b-nvfp4 MLX c8f8b36e4c26 • 2.2GB • 125K context window • Text, Image input • 1 month ago</a>
    """
    # molmoweb2:4b joins a GGUF and an MLX under its own digest: Ollama takes the GGUF on Linux.
    MULTI_TAGS = """
    <a href="/library/molmoweb2:4b">molmoweb2:4b latest 518725b1b8b0 • 3.4GB - 4.4GB • 256K context window • Text, Image input • 5 days ago</a>
    <a href="/library/molmoweb2:4b-nvfp4">molmoweb2:4b-nvfp4 MLX c5a9c7c446ad • 4.4GB • 256K context window • Text, Image input • 6 days ago</a>
    <a href="/library/molmoweb2:4b-q4_K_M">molmoweb2:4b-q4_K_M 3931c5c53781 • 3.4GB • 256K context window • Text, Image input • 6 days ago</a>
    """

    def test_tags_that_are_mlx_weights_under_an_ordinary_name_are_not_proposed(self):
        tags = parse_tag_page(self.MLX_TAGS, "d1-omni")
        self.assertEqual(mlx_aliases(tags), ["d1-omni:2b"])
        selected = [item["name"] for item in select_installable_tags("d1-omni", tags, "d1-omni multimodal")]
        self.assertEqual(selected, ["d1-omni:latest"])
        multi = parse_tag_page(self.MULTI_TAGS, "molmoweb2")
        self.assertEqual(mlx_aliases(multi), [])
        self.assertEqual([item["name"] for item in select_installable_tags("molmoweb2", multi, "")],
                         ["molmoweb2:4b"])

    def test_mlx_quantizations_without_a_mark_are_not_proposed(self):
        # Real tags of qwen3.5, shortened: “int4” is MLX, but only nvfp4 is marked. 27b joins a GGUF and an MLX.
        tags = parse_tag_page("""
        <a href="/library/qwen3.5:27b">qwen3.5:27b 1476e7035481 • 17GB - 20GB • 256K context window • Text, Image input • 2 months ago</a>
        <a href="/library/qwen3.5:27b-int4">qwen3.5:27b-int4 06964f7d5387 • 16GB • 256K context window • Text, Image input • 9 months ago</a>
        <a href="/library/qwen3.5:27b-nvfp4">qwen3.5:27b-nvfp4 MLX 41eb9db48b39 • 20GB • 256K context window • Text, Image input • 9 months ago</a>
        """, "qwen3.5")
        self.assertEqual([item["name"] for item in select_installable_tags("qwen3.5", tags, "")], ["qwen3.5:27b"])
        # Those already listed by an earlier scan disappear at once; a name that only contains the letters stays.
        listed = combine_catalogs({"models": []}, {"models": [
            {"name": "qwen3.5:27b-int4"}, {"name": "x:4b-int8"}, {"name": "point4:4b"}, {"name": "int4:latest"}]})
        self.assertEqual([item["name"] for item in listed["models"]], ["point4:4b", "int4:latest"])

    def test_mlx_aliases_already_listed_are_removed(self):
        previous = {"models": [{"name": "d1-omni:2b", "description": "added by an earlier scan"},
                               {"name": "gemma3:4b", "description": "kept"}]}
        merged, counts = merge_catalog(previous, [], {"mlx_only": ["d1-omni:2b"]})
        self.assertEqual([item["name"] for item in merged["models"]], ["gemma3:4b"])
        self.assertEqual(merged["discovery"]["removed_mlx"], 1)
        self.assertEqual(merged["discovery"]["mlx_only"], ["d1-omni:2b"])
        self.assertFalse(refresh_due(merged))
        # The bundled catalogue knows the aliases: they also leave an older local catalogue,
        # which still has to be scanned again.
        bundled = {"models": [], "discovery": {"mlx_only": ["d3.1-nano:2b"]}}
        user = {"discovery": {"checked_at": datetime.now(timezone.utc).isoformat()},
                "models": [{"name": "d3.1-nano:2b"}, {"name": "gemma3:4b"}]}
        combined = combine_catalogs(bundled, user)
        self.assertEqual([item["name"] for item in combined["models"]], ["gemma3:4b"])
        self.assertTrue(refresh_due(combined))

    # Real cards of ollama.com, shortened. The word “decision” only counts as a label, alone in its element.
    LABELLED_INDEX = """
    <a href="/library/kev"><h2><span>kev</span></h2><p>Kev scores answers to structured questions.</p>
      <span class="badge">decision</span><p><span>97.3K</span><span>&nbsp;Pulls</span></p></a>
    <a href="/library/tev1"><h2><span>tev1</span></h2><p>A 4B decision model from Together AI.</p>
      <span class="badge">tools</span> <span class="badge"> decision </span> <span class="badge">4b</span></a>
    <a href="/library/judge"><h2><span>judge</span></h2><p>Explains every decision.</p>
      <span class="badge">tools</span> <span class="badge">4b</span></a>
    """

    def test_decision_families_are_neither_scanned_nor_added(self):
        families = {item["slug"]: item["can_chat"] for item in parse_library_index(self.LABELLED_INDEX)}
        self.assertEqual(families, {"kev": False, "tev1": False, "judge": True})
        filler = "".join(f'<a href="/library/other{i}">other{i} model</a>' for i in range(30))
        read = []

        def fetch(url):
            read.append(url)
            slug = url.split("/")[-2]
            return (self.LABELLED_INDEX + filler if url == llb_catalog.INDEX_URL else
                    f'<a href="/library/{slug}:4b">{slug}:4b abcdef123456 · 3GB · 64K context window · Text input</a>')

        with mock.patch.object(llb_catalog, "_fetch_html", fetch):
            found, stats = llb_catalog.discover_catalog([])
        self.assertEqual(stats["no_chat"], ["kev", "tev1"])
        self.assertEqual([item["name"] for item in found if not item["name"].startswith("other")], ["judge:4b"])
        self.assertFalse([url for url in read if "/kev/" in url or "/tev1/" in url])

    def test_a_site_that_no_longer_answers_does_not_hold_the_scan(self):
        index = "".join(f'<a href="/library/family{i:03}">family{i:03} model</a>' for i in range(200))
        read = []

        def fetch(url):
            if url == llb_catalog.INDEX_URL:
                return index
            read.append(url)
            slug = url.split("/")[-2]
            if slug >= "family020":
                raise RuntimeError("Ollama source unreachable")
            return f'<a href="/library/{slug}:4b">{slug}:4b abcdef123456 · 3GB · 64K context window · Text input</a>'

        with mock.patch.object(llb_catalog, "_fetch_html", fetch):
            found, stats = llb_catalog.discover_catalog([])
        self.assertLess(len(read), 20 + llb_catalog.MAX_FAILED_PAGES + llb_catalog.MAX_WORKERS)
        # What was read is kept, and the scan is known to be incomplete: it is done again an hour later.
        self.assertEqual((len(found), stats["tag_pages_failed"]), (20, 180))

    def test_models_that_ollama_refuses_to_talk_with_are_not_offered(self):
        # The size of a model never hides it: only a technical incompatibility does.
        chat, huge = {"name": "gemma3:4b", "ram_gb": 4.3}, {"name": "llama4:128x17b", "ram_gb": 282.3}
        decides = {"name": "kev:4b-q4_K_M", "ram_gb": 3.6}
        known = {"mlx_only": [], "no_chat": ["kev"]}
        scanned = combine_catalogs({"models": []}, {"models": [chat, decides, huge], "discovery": known})
        # The bundled catalogue knows the families for a local catalogue scanned by an older version…
        older = combine_catalogs({"models": [], "discovery": known}, {
            "models": [chat, decides, huge], "discovery": {"mlx_only": []}})
        for catalogue in (scanned, older):
            self.assertEqual([item["name"] for item in offered_models(catalogue["models"], {})],
                             ["gemma3:4b", "llama4:128x17b"])
        # … but the last scan of this computer decides.
        updated = combine_catalogs({"models": [], "discovery": known}, {
            "models": [decides], "discovery": {"mlx_only": [], "no_chat": []}})
        self.assertNotIn("no_chat", updated["models"][0])
        # An installed model stays listed, to be removed.
        self.assertEqual(len(offered_models(scanned["models"], {"kev:4b-q4_K_M": {}})), 3)

    def test_cloud_and_embedding_families_are_not_added(self):
        tags = parse_tag_page(self.TAGS, "qwen3.8")
        self.assertEqual(select_installable_tags("nomic-embed-text", tags, "embedding model"), [])
        self.assertEqual(select_installable_tags("cloud-model", tags, "cloud model"), [])
        # A family page tagged as cloud may still have a genuine local tag.
        local = [{
            "name": "mixed-family:4b", "tag": "4b", "disk_gb": 3.0, "context": "64K",
            "release": "today", "digest": "local123456789",
            "tag_text": "model:4b 3GB 64K context window Text input"
        }]
        selected = select_installable_tags(
            "mixed-family", local, "mixed-family offers hosted cloud and local weights"
        )
        self.assertEqual([item["name"] for item in selected], ["mixed-family:4b"])

    def test_merge_preserves_curated_entries_and_appends_new_discoveries(self):
        curated = {
            "schema_version": 1,
            "models": [{
                "name": "qwen3.8:27b-q4_K_M", "family": "Qwen",
                "publisher": "Alibaba Cloud · Qwen", "description": "Curated description kept",
                "disk_gb": 17.0, "ram_gb": 19.0, "parameters": "27B",
                "release": "2026-12", "context": "128K", "url": "https://ollama.com/library/qwen3.8"
            }],
        }
        discovered = [{
            "name": "qwen3.8:27b-q4_K_M", "family": "Qwen", "publisher": "Other",
            "description": "Discovered description", "disk_gb": 18.0, "ram_gb": 21.2,
            "parameters": "27B", "release": "2 days ago", "context": "256K",
            "url": "https://ollama.com/library/qwen3.8", "source": "ollama-library"
        }, {
            "name": "new-family:4b", "family": "New Family", "publisher": "New publisher",
            "description": "New family", "disk_gb": 3.0, "ram_gb": 4.0,
            "parameters": "4B", "release": "today", "context": "64K",
            "url": "https://ollama.com/library/new-family", "source": "ollama-library"
        }]
        merged, counts = merge_catalog(curated, discovered, {"families_seen": 120})
        self.assertEqual(counts, {"added": 1, "updated": 1, "total": 2})
        self.assertEqual(merged["models"][0]["description"], "Curated description kept")
        self.assertEqual(merged["models"][0]["disk_gb"], 18.0)
        self.assertEqual(merged["models"][0]["ram_gb"], 21.2)
        self.assertEqual(merged["models"][0]["context"], "256K")
        self.assertEqual(merged["models"][0]["family"], "Qwen")
        self.assertEqual(merged["models"][0]["publisher"], "Alibaba Cloud · Qwen")
        self.assertEqual(merged["models"][0]["source"], "ollama-library")
        self.assertEqual(merged["models"][1]["name"], "new-family:4b")
        self.assertEqual(merged["discovery"]["source"], "Ollama Library")

    def test_user_discoveries_overlay_the_bundled_catalogue(self):
        from llb_catalog import combine_catalogs
        bundled = {"updated": "2026-12-18", "models": [
            {"name": "gemma3:4b", "description": "Bundled description", "family": "Gemma",
             "publisher": "Google", "ram_gb": 4.2},
            {"name": "new-curated:2b", "description": "Added by an update", "publisher": "Google",
             "ram_gb": 2.0},
        ]}
        user = {"updated": "2026-12-19", "discovery": {"checked_at": "2026-12-19T08:00:00+00:00"},
                "models": [
                    {"name": "gemma3:4b", "description": "Old description", "family": "Gemma",
                     "publisher": "Google", "ram_gb": 4.5, "digest": "abc"},
                    {"name": "found:7b", "description": "Discovered", "ram_gb": 8.0},
                ]}
        combined = combine_catalogs(bundled, user)
        by_name = {item["name"]: item for item in combined["models"]}
        self.assertEqual(set(by_name), {"gemma3:4b", "found:7b", "new-curated:2b"})
        self.assertEqual(by_name["gemma3:4b"]["description"], "Bundled description")
        self.assertEqual(by_name["gemma3:4b"]["digest"], "abc")
        self.assertEqual(by_name["gemma3:4b"]["ram_gb"], 4.5)
        self.assertEqual(combined["discovery"]["checked_at"], "2026-12-19T08:00:00+00:00")
        self.assertEqual(combined["updated"], "2026-12-19")
        self.assertEqual(combine_catalogs(bundled, None)["models"], bundled["models"])
        self.assertEqual(combine_catalogs(bundled, {"models": []})["models"], bundled["models"])

    def test_refresh_due_uses_last_successful_discovery(self):
        self.assertTrue(refresh_due({}))
        fresh = {
            "discovery": {
                "checked_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                "tag_pages_failed": 0,
                "mlx_only": [],
                "no_chat": []
            }
        }
        fresh_partial = {
            "discovery": {
                "checked_at": (datetime.now(timezone.utc) - timedelta(hours=2)).isoformat(),
                "tag_pages_failed": 2
            }
        }
        stale = {
            "discovery": {
                "checked_at": (datetime.now(timezone.utc) - timedelta(days=3)).isoformat()
            }
        }
        self.assertFalse(refresh_due(fresh))
        self.assertTrue(refresh_due(fresh_partial))
        self.assertTrue(refresh_due(stale))


if __name__ == "__main__":
    unittest.main()
