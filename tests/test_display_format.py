import locale
import unittest
from types import SimpleNamespace

from llb_app import (MainWindow, family_marker_shape, format_context, format_decimal, format_gb,
                     format_integer, format_parameters, format_release, install_capacity_warnings,
                     format_age_short, numeric_sort_key, ram_filter_stops, ram_in_range,
                     ram_stop_index, release_age_days, release_filter_stops, score_sort_key)


def setUpModule():
    """The application follows the regional settings of the user; the figures expected here have a decimal point."""
    unittest.addModuleCleanup(locale.setlocale, locale.LC_NUMERIC, locale.setlocale(locale.LC_NUMERIC))
    locale.setlocale(locale.LC_NUMERIC, "C")


class AuditDisplayFixesTests(unittest.TestCase):
    def test_release_dates_are_shown_as_durations_without_ago(self):
        self.assertEqual(format_release("2 months ago"), "2 months")
        self.assertEqual(format_release("1 year ago"), "1 year")
        self.assertEqual(format_release("3 years ago"), "3 years")
        self.assertEqual(format_release("13 hours ago"), "13 hours")
        self.assertEqual(format_release("1 week ago"), "1 week")
        self.assertEqual(format_release("yesterday"), "1 day")
        self.assertEqual(format_release("today"), "today")
        self.assertEqual(format_release("2d"), "2 days")
        self.assertEqual(format_release("1y"), "1 year")
        self.assertEqual(format_release("5mo"), "5 months")
        self.assertEqual(format_release("Not specified"), "Not specified")
        for value in ("2 months ago", "yesterday", "2d", "13 hours ago", "1y"):
            self.assertNotIn("ago", format_release(value).casefold())

    def test_value_sort_keys_order_numbers_sizes_and_ages(self):
        sizes = ["13.0 GB", "2.90 GB", "—", "0.78 GB"]
        self.assertEqual(sorted(sizes, key=lambda v: (numeric_sort_key(v) is None, numeric_sort_key(v) or 0)),
                         ["0.78 GB", "2.90 GB", "13.0 GB", "—"])
        self.assertEqual(numeric_sort_key("100.0%"), 100.0)
        self.assertEqual(numeric_sort_key("128k"), 128000.0)
        self.assertEqual(numeric_sort_key("10’426"), 10426.0)
        ages = [format_release(v) for v in ("1 year ago", "2 months ago", "yesterday", "13 hours ago",
                                            "3 weeks ago", "today")]
        self.assertEqual(sorted(ages, key=release_age_days),
                         ["today", "13 hours", "1 day", "3 weeks", "2 months", "1 year"])
        self.assertIsNone(release_age_days("Not specified"))

    def test_each_chart_family_has_a_unique_colour_and_shape(self):
        pairs = {(index % 8, family_marker_shape(index)) for index in range(64)}
        self.assertEqual(len(pairs), 64)
        self.assertEqual([family_marker_shape(i) for i in range(8)], list(range(8)))


class CatalogRamFilterTests(unittest.TestCase):
    """RAM slider of the LLM tab, with two handles (min–max range; an end of the slider means no limit)."""

    def _visible(self, low, high):
        rows = (("small:1b", "0.80 GB"), ("medium:4b", "4.00 GB"), ("big:12b", "9.60 GB"),
                ("heavy:27b", "23.50 GB"), ("giant:671b", "465.10 GB"))

        class Model:
            def get_value(self, row, column):
                return row[1] if column == 5 else ""

        slider = SimpleNamespace(bounds=lambda: (low, high))
        dummy = SimpleNamespace(catalog_ram_range=slider)
        return [row[0] for row in rows if MainWindow._catalog_visible(dummy, Model(), row)]

    def test_range_keeps_models_between_min_and_max_inclusive(self):
        self.assertEqual(self._visible(None, 4), ["small:1b", "medium:4b"])
        self.assertEqual(self._visible(4, 24), ["medium:4b", "big:12b", "heavy:27b"])
        self.assertEqual(self._visible(24, None), ["giant:671b"])
        self.assertEqual(len(self._visible(None, None)), 5)

    def test_stops_are_fine_for_small_models_and_reach_the_largest_estimate(self):
        stops = ram_filter_stops(465.1)
        self.assertEqual(stops[:17], list(range(17)))
        self.assertEqual(stops[-1], 512)
        self.assertEqual(stops, sorted(set(stops)))
        self.assertEqual(ram_filter_stops(23.5)[-1], 24)
        self.assertEqual(ram_filter_stops(1500)[-2:], [1024, 2048])
        self.assertEqual(ram_filter_stops(0), [0, 1])
        self.assertEqual(ram_filter_stops("?"), [0, 1])

    def test_saved_values_map_to_stops_and_missing_values_to_the_ends(self):
        stops = ram_filter_stops(465.1)
        self.assertEqual(stops[ram_stop_index(stops, 8, True)], 8)
        self.assertEqual(stops[ram_stop_index(stops, 17, True)], 18)    # value between two stops: next stop up
        self.assertEqual(stops[ram_stop_index(stops, 17, False)], 16)
        self.assertEqual(ram_stop_index(stops, None, True), len(stops) - 1)
        self.assertEqual(ram_stop_index(stops, None, False), 0)
        self.assertEqual(ram_stop_index(stops, True, True), len(stops) - 1)
        self.assertEqual(ram_stop_index(stops, 9999, True), len(stops) - 1)

    def test_ram_in_range(self):
        self.assertTrue(ram_in_range(4.0, 4, 4))
        self.assertFalse(ram_in_range(4.01, None, 4))
        self.assertFalse(ram_in_range(None, 1, None))
        self.assertTrue(ram_in_range(None))

    def test_saved_range_is_reapplied_to_the_catalog_stops(self):
        configured = {}
        slider = SimpleNamespace(configure=lambda stops, low, high: configured.update(stops=stops, low=low, high=high))
        dummy = SimpleNamespace(catalog=[{"ram_gb": 465.1}, {"ram_gb": "?"}], catalog_ram_range=slider,
                                preferences={"catalog_ram_min": 2, "catalog_ram_max": 16},
                                _update_catalog_ram_label=lambda: None)
        dummy._catalog_ram_stops = lambda: MainWindow._catalog_ram_stops(dummy)
        MainWindow._sync_catalog_ram_range(dummy)
        self.assertEqual((configured["low"], configured["high"], configured["stops"][-1]), (2, 16, 512))

    def test_committed_range_is_saved_and_ends_remove_the_bound(self):
        saved = []
        dummy = SimpleNamespace(preferences={"catalog_ram_max": 24}, _persist_preferences=lambda: saved.append(1))
        dummy._save_range_preferences = lambda slider, low, high: MainWindow._save_range_preferences(
            dummy, slider, low, high)
        MainWindow._catalog_ram_committed(dummy, SimpleNamespace(bounds=lambda: (2, 16)))
        self.assertEqual(dummy.preferences, {"catalog_ram_min": 2, "catalog_ram_max": 16})
        MainWindow._catalog_ram_committed(dummy, SimpleNamespace(bounds=lambda: (None, None)))
        self.assertEqual(dummy.preferences, {})
        MainWindow._catalog_ram_committed(dummy, SimpleNamespace(bounds=lambda: (None, None)))
        self.assertEqual(len(saved), 2)

    def test_install_warns_beyond_the_memory_or_the_free_disk(self):
        models = [{"name": "small:4b", "ram_gb": 5.6, "disk_gb": 3.3},
                  {"name": "giant:671b", "ram_gb": 465.1, "disk_gb": 404.0},
                  {"name": "medium:27b", "ram_gb": 19.0, "disk_gb": 17.0}]
        warnings = dict(install_capacity_warnings(models, memory_gb=24.7, free_disk_gb=30.0))
        self.assertEqual(sorted(warnings), ["giant:671b", "medium:27b"])
        self.assertIn("estimated memory", warnings["giant:671b"])
        self.assertIn("free", warnings["giant:671b"])
        self.assertNotIn("memory", warnings["medium:27b"])     # fits in memory, but no disk space is left
        self.assertEqual(install_capacity_warnings(models[:1], None, None), [])


class CatalogReleaseFilterTests(unittest.TestCase):
    """Release slider with two handles: range of ages of the publication."""

    ROWS = (("new:1b", "13 hours"), ("recent:2b", "2 days"), ("months:3b", "2 months"),
            ("year:4b", "1 year"), ("old:7b", "3 years"), ("unknown:8b", "Not specified"))

    def _visible(self, low, high):
        class Model:
            def get_value(self, row, column):
                return {5: "1.00 GB", 9: row[1]}.get(column, "")

        dummy = SimpleNamespace(catalog_release_range=SimpleNamespace(bounds=lambda: (low, high)))
        return [row[0] for row in self.ROWS if MainWindow._catalog_visible(dummy, Model(), row)]

    def test_age_range_filters_publications_and_hides_unknown_dates_once_bounded(self):
        self.assertEqual(len(self._visible(None, None)), 6)
        self.assertEqual(self._visible(None, 7), ["new:1b", "recent:2b"])
        self.assertEqual(self._visible(30, 365), ["months:3b", "year:4b"])
        self.assertEqual(self._visible(730, None), ["old:7b"])

    def test_stops_and_labels(self):
        stops = release_filter_stops(1095)
        self.assertEqual((stops[0], stops[-1]), (0, 1095))
        self.assertEqual([format_age_short(d) for d in (0, 3, 14, 60, 270, 365, 545, 1095)],
                         ["0 d", "3 d", "2 wk", "2 mo", "9 mo", "1 y", "18 mo", "3 y"])
        self.assertEqual(release_filter_stops(5000)[-1], 5110)
        self.assertEqual(release_filter_stops(None), [0, 1])
        self.assertEqual(release_filter_stops(0.5), [0, 1])

    def test_release_range_is_saved_and_reapplied(self):
        saved = []
        dummy = SimpleNamespace(preferences={}, _persist_preferences=lambda: saved.append(1))
        MainWindow._save_range_preferences(dummy, SimpleNamespace(bounds=lambda: (None, 180)),
                                           "catalog_release_min", "catalog_release_max")
        self.assertEqual(dummy.preferences, {"catalog_release_max": 180})
        configured = {}
        dummy = SimpleNamespace(
            catalog=[{"release": "3 years ago"}, {"release": "2d"}, {"release": "Not specified"}],
            preferences={"catalog_release_max": 180},
            catalog_release_range=SimpleNamespace(
                configure=lambda stops, low, high: configured.update(stops=stops, low=low, high=high)),
            _update_catalog_release_label=lambda: None)
        dummy._catalog_release_stops = lambda: MainWindow._catalog_release_stops(dummy)
        MainWindow._sync_catalog_ram_range(dummy)
        self.assertEqual((configured["low"], configured["high"], configured["stops"][-1]), (None, 180, 1095))


class SummaryColumnsTests(unittest.TestCase):
    def test_saved_widths_follow_their_columns_after_the_three_new_columns(self):
        # Former widths: 0 Model, 1 Family, 2 Publisher, 3 Date, … 8 Code score, 9 Generation.
        dummy = SimpleNamespace(preferences={"column_widths": {"summary": {
            "0": 175, "1": 115, "2": 153, "3": 140, "8": 724, "9": 152}, "run": {"3": 99}}})
        MainWindow._migrate_summary_column_widths(dummy)
        self.assertEqual(dummy.preferences["column_widths"]["summary"],
                         {"0": 175, "1": 115, "2": 153, "6": 140, "11": 724, "12": 152})
        self.assertEqual(dummy.preferences["column_widths"]["run"], {"3": 99})
        MainWindow._migrate_summary_column_widths(dummy)     # only once
        self.assertEqual(dummy.preferences["column_widths"]["summary"]["6"], 140)
        fresh = SimpleNamespace(preferences={})
        MainWindow._migrate_summary_column_widths(fresh)
        self.assertEqual(fresh.preferences, {"column_layouts": {"summary": 2}})

    def test_stretched_widths_of_former_last_columns_are_forgotten_once(self):
        # Context (Run, 8), Release (LLM, 9) and Code score (Overview, 11) used to be the last
        # columns and were stretched to fill the window. Restored as a fixed width, that width
        # pushed the columns added later (Tested, Context and Generation tok/s) out of the
        # screen.
        dummy = SimpleNamespace(
            STALE_FILLER_WIDTHS=MainWindow.STALE_FILLER_WIDTHS,
            preferences={"column_layouts": {"summary": 2}, "column_widths": {
                "run": {"2": 190, "7": 97, "8": 960, "9": 79},
                "catalog": {"2": 180, "9": 756, "10": 97},
                "summary": {"0": 175, "5": 80, "8": 194, "9": 78, "10": 88, "11": 724, "12": 152},
                "details": {"1": 180, "10": 573}}})
        MainWindow._migrate_filler_column_widths(dummy)
        widths = dummy.preferences["column_widths"]
        self.assertEqual(widths["run"], {"2": 190, "7": 97, "9": 79})
        self.assertEqual(widths["catalog"], {"2": 180, "10": 97})
        # Overview: positions 9 to 14 hold the final score and the five scores;
        # 6 to 8 (Date, Tool version, Test engine) get their useful width back.
        self.assertEqual(widths["summary"], {"0": 175, "5": 80})
        self.assertEqual(widths["details"], {"1": 180, "10": 573})
        self.assertEqual(dummy.preferences["column_layouts"], {"summary": 5, "run": 2, "catalog": 2})
        widths["run"]["8"] = 120                      # new choice of the user: kept
        MainWindow._migrate_filler_column_widths(dummy)
        self.assertEqual(widths["run"]["8"], 120)

    def test_saved_widths_of_the_llm_tab_follow_tested_after_context(self):
        # Before 2.1.0: 7 Installed, 8 Tested, 9 Release, 10 Context (last one, never saved).
        dummy = SimpleNamespace(preferences={"column_layouts": {"catalog": 2}, "column_widths": {
            "catalog": {"0": 79, "7": 94, "8": 85, "9": 120}, "run": {"8": 97, "9": 79}}})
        MainWindow._migrate_catalog_column_widths(dummy)
        self.assertEqual(dummy.preferences["column_widths"],
                         {"catalog": {"0": 79, "7": 94, "10": 85, "8": 120}, "run": {"8": 97, "9": 79}})
        MainWindow._migrate_catalog_column_widths(dummy)     # only once
        self.assertEqual(dummy.preferences["column_widths"]["catalog"]["8"], 120)
        fresh = SimpleNamespace(preferences={})
        MainWindow._migrate_catalog_column_widths(fresh)
        self.assertEqual(fresh.preferences, {"column_layouts": {"catalog": 3}})

    def test_models_without_a_score_are_sorted_below_every_score(self):
        self.assertEqual(sorted(["71.5%", "", "8.0%", "—", "100.0%"], key=score_sort_key, reverse=True)[:3],
                         ["100.0%", "71.5%", "8.0%"])

    def test_last_column_width_is_neither_saved_nor_restored(self):
        class Column:
            def __init__(self, width):
                self.width, self.fixed = width, None

            def get_width(self):
                return self.width

            def set_sizing(self, _sizing):
                pass

            def set_fixed_width(self, width):
                self.fixed = width

            def set_resizable(self, _value):
                pass

        columns = [Column(76), Column(190), Column(960)]
        tree = SimpleNamespace(get_columns=lambda: columns, _llb_widths_ready=True,
                               _llb_restoring_widths=False)
        saved = []
        dummy = SimpleNamespace(preferences={}, _persist_preferences=lambda: saved.append(True))
        MainWindow._store_tree_column_widths(dummy, tree, "run")
        self.assertEqual(dummy.preferences["column_widths"]["run"], {"0": 76, "1": 190})
        dummy.preferences["column_widths"]["run"]["2"] = 960     # former preference
        tree._llb_widths_ready = False
        dummy._store_tree_column_widths = lambda _tree, _key: False
        MainWindow._restore_tree_column_widths(dummy, tree, "run")
        self.assertEqual([column.fixed for column in columns], [76, 190, None])

    def test_metadata_gives_parameters_disk_and_ram_for_the_summary(self):
        dummy = SimpleNamespace(catalog=[{"name": "gemma3:4b", "family": "Gemma", "publisher": "Google",
                                          "parameters": "4B", "disk_gb": 3.3, "ram_gb": 5.6}],
                                _format_release=format_release)
        meta = MainWindow._model_metadata(dummy, "gemma3:4b")
        self.assertEqual((meta["parameters"], meta["disk"], meta["ram"]), ("4 B", "3.30 GB", "5.60 GB"))
        unknown = MainWindow._model_metadata(dummy, "unknown:1b")
        self.assertEqual((unknown["parameters"], unknown["disk"], unknown["ram"]), ("—", "—", "—"))


class DisplayFormatTests(unittest.TestCase):
    def test_context_uses_compact_lowercase_suffixes(self):
        self.assertEqual(format_context("256000"), "256k")
        self.assertEqual(format_context("256K"), "256k")
        self.assertEqual(format_context("128K"), "128k")
        self.assertEqual(format_context("32K"), "32k")

    def test_parameter_count_is_shown_in_billions(self):
        self.assertEqual(format_parameters("1,73 B"), "1.73 B")
        self.assertEqual(format_parameters("3,7 B (3B class)"), "3.7 B")
        self.assertEqual(format_parameters("0,8 B"), "0.8 B")

    def test_storage_and_memory_sizes_are_compact(self):
        self.assertEqual(format_gb(2.2), "2.20 GB")
        self.assertEqual(format_gb(5.8), "5.80 GB")

    def test_numbers_follow_the_regional_settings(self):
        self.addCleanup(locale.setlocale, locale.LC_NUMERIC, "C")
        self.assertEqual((format_decimal(4.45, 2), format_integer(10453)), ("4.45", "10453"))
        tried = 0
        for name, decimal, integer in (("en_US.UTF-8", "4.45", "10,453"), ("de_CH.UTF-8", "4.45", "10'453"),
                                       ("de_DE.UTF-8", "4,45", "10.453"), ("fr_BE.UTF-8", "4,45", None)):
            try:
                locale.setlocale(locale.LC_NUMERIC, name)
            except locale.Error:
                continue  # not installed on this system
            tried += 1
            self.assertEqual(format_decimal(4.45, 2), decimal, name)
            self.assertIn(format_integer(10453), (integer,) if integer else ("10 453", "10.453", "10\u202f453"), name)
            self.assertEqual(numeric_sort_key(format_decimal(4.45, 2) + " GB"), 4.45, name)
        if not tried:
            self.skipTest("none of these regional settings is installed")

    def test_release_approx_marker_is_removed(self):
        self.assertEqual(MainWindow._format_release("2026-10 (approx.)"), "2026-10")
        self.assertEqual(MainWindow._format_release("2025-03"), "2025-03")

    def test_family_is_generic_and_publisher_is_separate_from_tag(self):
        dummy = SimpleNamespace(catalog=[])
        meta = MainWindow._model_metadata(dummy, "llama3.2:3b")
        self.assertEqual(meta["name"], "llama3.2:3b")
        self.assertEqual(meta["family"], "Llama")
        self.assertEqual(meta["publisher"], "Meta")
        self.assertNotEqual(meta["family"], meta["name"])


if __name__ == "__main__":
    unittest.main()
