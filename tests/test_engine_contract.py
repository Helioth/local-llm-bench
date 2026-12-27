import ast
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


class EngineContractTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.engine = (ROOT / "bench_localllm.py").read_text(encoding="utf-8")
        cls.app = (ROOT / "llb_app.py").read_text(encoding="utf-8")
        cls.progress = (ROOT / "llb_progress.py").read_text(encoding="utf-8")
        cls.database = (ROOT / "llb_database.py").read_text(encoding="utf-8")

    def test_global_progress_tracks_actual_phase_work_and_updates_by_second(self):
        for token in (
            "ProgressEstimator", "build_progress_units", "tracked_call(",
            "tracker.start(key)", "tracker.finish(key, result",
            "speed/cold", "ctx/", "quality/",
            "analysis|final", "@@LLB_PROGRESS ",
        ):
            self.assertIn(token, self.engine)
        self.assertIn("gen_tps", self.progress)
        self.assertIn("prompt_tps", self.progress)
        self.assertIn("time.monotonic()", self.progress)
        self.assertIn("eta_seconds", self.progress)
        self.assertIn("total_estimate = elapsed + eta_seconds", self.app)
        self.assertIn("GLib.timeout_add(1000, self._pulse_progress)", self.app)
        pulse = self.app[self.app.index("def _pulse_progress"):self.app.index("def _load_activity_log")]
        self.assertIn("self._refresh_progress_text()", pulse)

    def test_preflight_and_all_phases_share_failure_cleanup_contract(self):
        module = ast.parse(self.engine)
        main = next(node for node in module.body
                    if isinstance(node, ast.FunctionDef) and node.name == "run_model")
        try_blocks = [
            node for node in ast.walk(main) if isinstance(node, ast.Try)
            and any(isinstance(part, ast.Call) and isinstance(part.func, ast.Name)
                    and part.func.id == "preflight" for statement in node.body for part in ast.walk(statement))
        ]
        self.assertTrue(try_blocks, "preflight must be protected by the run_model try/except/finally")
        outer = min(try_blocks, key=lambda node: len(list(ast.walk(node))))
        handlers = {ast.unparse(handler.type) for handler in outer.handlers if handler.type}
        self.assertIn("KeyboardInterrupt", handlers)
        self.assertIn("Exception", handlers)
        cleanup = ast.unparse(outer.finalbody)
        self.assertIn("tracked_unload('cleanup|unload', api)", cleanup)
        self.assertIn("def tracked_unload", self.engine)
        self.assertIn("def unload_all(self, timeout=30.0)", self.engine)
        self.assertIn("api.unload_all()", self.engine)
        main_text = ast.get_source_segment(self.engine, main)
        self.assertIn("elif failure is None:", main_text)
        self.assertIn("if interrupted:", main_text)
        self.assertIn("write_run_state(run_state_path, run_state)", main_text)
        writer = self.engine[self.engine.index("def write_run_state"):self.engine.index("REANALYSED_FILES")]
        self.assertIn("os.replace(temporary, path)", writer)
        self.assertIn('run_state["status"] = final_status', main_text)

    def test_activity_log_is_newest_first_and_deletions_are_auditable(self):
        activity = self.app[self.app.index("def _load_activity_log"):self.app.index("def message")]
        self.assertIn("reversed(lines[-500:])", activity)
        self.assertIn("self.technical_buffer.insert(start, entry)", activity)
        # Removing an unfinished campaign is now removing a test from the queue.
        removal = self.app[self.app.index("def remove_from_queue"):self.app.index("def _restore_unfinished_tests")]
        self.assertIn("Removed from the queue", removal)
        self.assertIn("unfinished measurements erased", removal)
        self.assertIn("Unfinished measurements not erased", removal)
        delete_report = self.app[
            self.app.index("def delete_selected_run_report"):self.app.index("def _open_selected_report")
        ]
        self.assertIn("Deletion of the campaign requested from the Overview", delete_report)
        self.assertIn("Deletion of the result requested from the Overview", delete_report)
        done = self.app[self.app.index("def _delete_run_report_done"):self.app.index("def _open_selected_report")]
        self.assertIn("Deleted from the database", done)
        self.assertIn("Deletion from the database failed", done)

    def test_history_delete_lock_is_independent_of_model_downloads(self):
        self.assertIn("self.history_delete_busy = False", self.app)
        delete = self.app[
            self.app.index("def delete_selected_run_report"):self.app.index("def _open_selected_report")
        ]
        done = self.app[
            self.app.index("def _delete_run_report_done"):self.app.index("def _open_selected_report")
        ]
        selection = self.app[
            self.app.index("def _result_selection_changed"):self.app.index("def delete_selected_run_report")
        ]
        self.assertIn("if self.history_delete_busy:", delete)
        self.assertIn("self.history_delete_busy = True", delete)
        self.assertNotIn("if self.operation_busy:", delete)
        self.assertIn("self.history_delete_busy = False", done)
        self.assertNotIn("self.operation_busy = False", done)
        self.assertIn("not self.history_delete_busy", selection)

    def test_deleted_campaign_tombstone_blocks_automatic_legacy_reimport(self):
        self.assertIn("CREATE TABLE IF NOT EXISTS benchmark_deleted_runs", self.database)
        self.assertIn("SELECT 1 FROM benchmark_deleted_runs WHERE run_id=?", self.database)
        delete = self.database[self.database.index("def delete_run"):self.database.index("def delete_incomplete_run")]
        self.assertIn("INSERT INTO benchmark_deleted_runs", delete)
        self.assertIn("DELETE FROM benchmark_runs", delete)

    def test_deleted_result_tombstone_blocks_reimport(self):
        self.assertIn("CREATE TABLE IF NOT EXISTS benchmark_deleted_results", self.database)
        record = self.database[self.database.index("def record_folder"):self.database.index("def _backfill_code_scores")]
        self.assertIn("self._purge_deleted_results(db, run_id)", record)

    def test_summary_deletes_the_selected_line_or_the_whole_campaign_on_request(self):
        # A row of the Overview = one model in one campaign; deleting the whole campaign stays
        # possible, but only with an explicit button.
        self.assertIn('Gtk.Button(label="Delete the selected result…")', self.app)
        self.assertIn("self.delete_report_button.connect", self.app)
        self.assertIn("self.db.delete_result(run_id, model_name)", self.app)
        self.assertIn("self.db.delete_run(run_id)", self.app)
        self.assertIn("Delete the whole campaign", self.app)
        self.assertIn("dialog.set_default_response(Gtk.ResponseType.CANCEL)", self.app)
        self.assertIn("The files on the disk", self.app)


if __name__ == "__main__":
    unittest.main()
