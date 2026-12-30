"""Queue: order, changes, saving to disk and old campaigns."""
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import bench_localllm as engine
import llb_queue
from llb_queue import DONE, FAILED, WAITING, BenchQueue
from llb_versions import ENGINE_VERSION


def make_run(root, name, models, status="interrupted", measures=(2, 1), engine_version=ENGINE_VERSION):
    folder = Path(root) / name
    folder.mkdir(parents=True)
    llb_queue.write_json(folder / "run_state.json", {
        "models": models, "status": status, "engine_version": engine_version,
        "configuration": {"ctx": 8192}, "phases": ["ctx", "quality", "speed"], "thinking_models": models[-1:]})
    lines = [json.dumps({"key": f"q|{model}|t{index}", "model": model, "phase": "quality"})
             for model, count in zip(models, measures) for index in range(count)]
    (folder / "raw.jsonl").write_text("".join(line + "\n" for line in lines), encoding="utf-8")
    return folder


class QueueCase(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.path = self.root / "state" / "queue.json"
        self.queue = BenchQueue(self.path)

    def order(self, queue=None):
        return [(item["model"], item["state"]) for item in (queue or self.queue).items]

    def models(self):
        return [item["model"] for item in self.queue.items]

    def ids(self, *models):
        return [item["id"] for item in self.queue.items if item["model"] in models]


class EditingTests(QueueCase):
    def test_an_old_failure_never_replaces_the_running_test_of_the_same_model(self):
        # A failure left in the queue, then an unfinished test of the same model found on the disk.
        self.queue.add(["a"])
        self.queue.start(self.ids("a")[0], self.root / "old")
        self.queue.fail(self.ids("a")[0], "not enough memory")
        self.queue.restore([("a", self.root / "found")])
        self.assertEqual(self.order(), [("a", FAILED), ("a", WAITING)])
        self.assertEqual(self.queue.add(["a"]), ([], ["a"]), "the waiting test keeps its place and its folder")
        running = self.queue.next_item()["id"]
        self.queue.start(running, self.root / "found")
        failed = next(item["id"] for item in self.queue.items if item["state"] == FAILED)
        self.assertEqual(self.queue.retry([failed]), [])
        self.assertIsNotNone(self.queue.get(running), "the running test has left the queue")
        self.assertEqual(self.queue.finish(running)["state"], DONE)

    def test_add_keeps_order_and_never_queues_a_model_twice(self):
        self.assertEqual(self.queue.add(["a", "b", "a"]), (["a", "b"], []))
        self.assertEqual(self.queue.add(["b", "c"]), (["c"], ["b"]))
        self.assertEqual(self.models(), ["a", "b", "c"])

    def test_test_next_goes_right_after_the_running_model(self):
        self.queue.add(["a", "b", "c"])
        self.queue.start(self.queue.next_item()["id"], self.root / "a")
        self.assertEqual(self.queue.add(["d", "c"], first=True), (["d", "c"], []))
        self.assertEqual(self.models(), ["a", "d", "c", "b"])
        self.assertEqual(self.queue.add(["a"], first=True), ([], ["a"]), "the running model does not move")

    def test_move_stays_among_waiting_models(self):
        self.queue.add(["a", "b", "c", "d"])
        self.queue.start(self.queue.next_item()["id"], self.root / "a")
        self.assertFalse(self.queue.can_move(self.ids("a"), 1), "the running model is locked")
        self.assertFalse(self.queue.can_move(self.ids("b"), -1), "nothing goes before the running model")
        self.assertFalse(self.queue.move(self.ids("b"), -1))
        self.assertTrue(self.queue.move(self.ids("c", "d"), -1))
        self.assertEqual(self.models(), ["a", "c", "d", "b"])
        self.assertFalse(self.queue.can_move(self.ids("c", "d"), -1))
        self.assertTrue(self.queue.can_move(self.ids("c", "d"), 1))
        self.queue.move(self.ids("c"), 1)
        self.assertEqual(self.models(), ["a", "d", "c", "b"])

    def test_remove_spares_the_running_model(self):
        self.queue.add(["a", "b", "c"])
        self.queue.start(self.queue.next_item()["id"], self.root / "a")
        self.assertEqual([item["model"] for item in self.queue.remove(self.ids("a", "c"))], ["c"])
        self.assertEqual(self.models(), ["a", "b"])

    def test_retry_keeps_the_folder_and_its_measures(self):
        folder = make_run(self.root, "run-a", ["a"], measures=(5,))
        self.queue.add(["a", "b"])
        first = self.queue.next_item()["id"]
        self.queue.start(first, folder)
        self.queue.fail(first, "reason")
        self.assertEqual(self.order(), [("a", FAILED), ("b", WAITING)])
        self.assertEqual(self.queue.retry(self.ids("a", "b")), ["a"])
        self.assertEqual(self.order(), [("b", WAITING), ("a", WAITING)])
        item = self.queue.items[1]
        self.assertEqual((item["folder"], item["measured"], item["note"]), (str(folder), 5, ""))

    def test_a_finished_model_can_be_tested_again_from_scratch(self):
        self.queue.add(["a"])
        first = self.queue.next_item()["id"]
        self.queue.start(first, self.root / "a")
        self.queue.finish(first, "Score 50%")
        self.queue.add(["a"])
        self.assertEqual(self.order(), [("a", WAITING)])
        self.assertEqual((self.queue.items[0]["folder"], self.queue.items[0]["measured"]), ("", 0))


class BusyMachineTests(QueueCase):
    """A model that only misses its speed leaves its place to the others while the machine is busy."""

    def queue_with(self, *models):
        queue = llb_queue.BenchQueue(self.path)
        queue.add(models)
        return queue

    def postpone_next(self, queue, machine_busy):
        item = queue.next_item(machine_busy)
        queue.start(item["id"], item["folder"] or self.root / item["model"].replace(":", "-"))
        self.assertEqual([row["state"] for row in queue.items].index("running"), 0, "the running test comes first")
        queue.postpone(item["id"], "busy")
        return item["model"]

    def test_postponed_models_keep_their_order_and_come_back_first_on_a_quiet_machine(self):
        queue = self.queue_with("a:1b", "b:2b", "c:3b", "d:4b")
        self.assertEqual([self.postpone_next(queue, busy) for busy in (False, True, True)], ["a:1b", "b:2b", "c:3b"])
        self.assertEqual([item["model"] for item in queue.items], ["a:1b", "b:2b", "c:3b", "d:4b"])
        self.assertEqual(queue.next_item(True)["model"], "d:4b")
        self.assertEqual(queue.next_item()["model"], "a:1b")
        self.assertEqual(self.postpone_next(queue, False), "a:1b")
        self.assertEqual([item["model"] for item in queue.items], ["a:1b", "b:2b", "c:3b", "d:4b"],
                         "postponed once more, a model keeps its place")
        again = llb_queue.BenchQueue(self.path)
        self.assertEqual([item["speed_only"] for item in again.items], [True, True, True, False])
        again.remove([again.items[3]["id"]])
        self.assertEqual(again.next_item(True)["model"], "a:1b", "only speeds are left: the first one waits")

    def test_the_engine_knows_whether_other_models_have_questions(self):
        self.assertFalse(llb_queue.questions_waiting(None))
        self.assertFalse(llb_queue.questions_waiting(self.root / "missing.json"))
        queue = self.queue_with("a:1b", "b:2b")
        first, second = queue.items
        queue.start(first["id"], self.root / "a")
        self.assertTrue(llb_queue.questions_waiting(self.path))
        queue.set_stop_after(True)
        self.assertFalse(llb_queue.questions_waiting(self.path), "no other model runs after this one")
        queue.set_stop_after(False)
        queue.postpone(second["id"], "busy")
        self.assertFalse(llb_queue.questions_waiting(self.path), "the other model only misses its speed too")
        for damaged in ("", "{", "[]", '{"items": 3}', '{"items": [3]}'):
            self.path.write_text(damaged, encoding="utf-8")
            self.assertFalse(llb_queue.questions_waiting(self.path), damaged)

    def test_a_test_started_again_from_scratch_no_longer_misses_only_its_speed(self):
        queue = self.queue_with("a:1b")
        self.postpone_next(queue, False)
        item = queue.items[0]
        self.assertTrue(queue.start(item["id"], item["folder"])["speed_only"])
        queue.release(item["id"])
        self.assertTrue(item["speed_only"], "stopped while it was waiting: the questions are still done")
        self.assertFalse(queue.start(item["id"], self.root / "other")["speed_only"])


class PersistenceTests(QueueCase):
    def test_every_change_survives_a_restart(self):
        self.queue.add(["a", "b", "c"])
        self.queue.move(self.ids("c"), -1)
        first = self.queue.next_item()["id"]
        self.queue.start(first, self.root / "a")
        self.queue.finish(first, "Score 50%")
        again = BenchQueue(self.path)
        self.assertEqual(self.order(again), [("a", DONE), ("c", WAITING), ("b", WAITING)])
        self.assertEqual(again.items[0]["note"], "Score 50%")
        self.assertFalse(self.path.with_name("queue.json.tmp").exists())

    def test_a_power_cut_leaves_the_model_ready_to_resume_first(self):
        folder = make_run(self.root, "run-b", ["b"], status="running", measures=(7,))
        self.queue.add(["a", "b", "c"])
        for name, target in (("a", self.root / "a"), ("b", folder)):
            self.queue.start(self.ids(name)[0], target)
            if name == "a":
                self.queue.finish(self.ids("a")[0])
        with (folder / "raw.jsonl").open("a", encoding="utf-8") as handle:
            handle.write('{"key": "q|b|coup')
        again = BenchQueue(self.path)
        self.assertEqual(self.order(again), [("a", DONE), ("b", WAITING), ("c", WAITING)])
        self.assertEqual(again.next_item()["measured"], 7)

    def test_a_stopped_model_stays_first_with_its_progress(self):
        folder = make_run(self.root, "run-a", ["a"], measures=(4,))
        self.queue.add(["a", "b"])
        first = self.queue.next_item()["id"]
        self.queue.start(first, folder)
        self.queue.progress(first, 4, 110, 0.03, 5000)
        self.queue.release(first)
        item = BenchQueue(self.path).next_item()
        self.assertEqual((item["model"], item["measured"], item["remaining_s"], item["state"]), ("a", 4, 5000.0, WAITING))

    def test_a_damaged_file_is_set_aside_and_never_blocks_the_start(self):
        for text in ("{cut", '{"items": 3}', '{"items": [{"model": "a", "state": "waiting", "measured": "x"}]}'):
            with self.subTest(text=text):
                self.path.parent.mkdir(exist_ok=True)
                self.path.write_text(text, encoding="utf-8")
                queue = BenchQueue(self.path)
                self.assertEqual(queue.items, [])
                self.assertIn("unreadable", queue.problem)
                self.assertEqual(self.path.with_name("queue.json.unreadable").read_text(encoding="utf-8"), text)


    def test_a_full_disk_is_reported_and_the_queue_goes_on_in_memory(self):
        original = llb_queue.write_json

        def full(_path, _payload):
            raise OSError(28, "No space left on device")
        llb_queue.write_json = full
        try:
            self.assertEqual(self.queue.add(["a"]), (["a"], []))
        finally:
            llb_queue.write_json = original
        self.assertEqual(self.models(), ["a"])
        self.assertIn("not saved", self.queue.problem)


class UnfinishedRunsTests(QueueCase):
    def test_old_campaign_becomes_one_resumable_folder_per_model(self):
        runs = self.root / "runs"
        campaign = make_run(runs, "20261220_182105", ["lfm3:1.7b", "qwen3.5:0.8b"])
        found = llb_queue.unfinished_runs(runs, ENGINE_VERSION)
        self.assertEqual([(model, folder.name) for model, folder in found],
                         [("lfm3:1.7b", "20261220_182105_lfm3-1.7b"), ("qwen3.5:0.8b", "20261220_182105_qwen3.5-0.8b")])
        for (model, folder), count in zip(found, (2, 1)):
            state = llb_queue.read_state(folder)
            self.assertEqual((state["models"], state["status"], state["split_from"]),
                             ([model], "interrupted", campaign.name))
            self.assertEqual(state["configuration"], {"ctx": 8192})
            self.assertEqual([record["model"] for record in llb_queue.read_records(folder)], [model] * count)
        self.assertEqual(llb_queue.read_state(found[0][1])["thinking_models"], [])
        self.assertEqual(llb_queue.read_state(found[1][1])["thinking_models"], ["qwen3.5:0.8b"])
        # The original keeps its measurements and is not split a second time.
        self.assertEqual(llb_queue.count_measures(campaign), 3)
        self.assertEqual(llb_queue.read_state(campaign)["status"], "split")
        self.queue.restore(found)
        self.assertEqual(llb_queue.unfinished_runs(runs, ENGINE_VERSION, self.queue.folders()), [])
        self.assertEqual(self.models(), ["lfm3:1.7b", "qwen3.5:0.8b"], "the most advanced one first")

    def test_a_split_cut_by_a_power_failure_is_finished_without_duplicates(self):
        folder = make_run(self.root, "20261220_182105", ["a:1b", "b:2b"])
        real, written = llb_queue.write_json, []

        def cut(path, payload):
            if len(written) == 1:
                raise KeyboardInterrupt  # failure after the first model
            written.append(path)
            real(path, payload)

        with mock.patch.object(llb_queue, "write_json", cut), self.assertRaises(KeyboardInterrupt):
            llb_queue.split_campaign(folder)
        found = llb_queue.unfinished_runs(self.root, ENGINE_VERSION)
        self.assertEqual(sorted(model for model, _folder in found), ["a:1b", "b:2b"], found)
        self.assertEqual({model: llb_queue.count_measures(path) for model, path in found}, {"a:1b": 2, "b:2b": 1})
        self.assertEqual(llb_queue.read_state(folder)["status"], "split")

    def test_a_folder_name_that_is_not_a_date_can_be_split(self):
        folder = make_run(self.root, "99999999_999999_trial", ["a:1b", "b:2b"])
        self.assertEqual([model for model, _folder in llb_queue.split_campaign(folder)], ["a:1b", "b:2b"])

    def test_finished_foreign_or_busy_runs_are_left_alone(self):
        runs = self.root / "runs"
        make_run(runs, "finished", ["a"], status="completed")
        make_run(runs, "old-engine", ["a"], engine_version="1.2.0")
        make_run(runs, "without-measurement", ["a"], measures=(0,))
        busy = make_run(runs, "running", ["a", "b"], status="running")
        proc = self.root / "proc" / "42"
        proc.mkdir(parents=True)
        (proc / "cmdline").write_bytes(b"python3\0/x/bench_localllm.py\0--resume\0" + str(busy).encode() + b"\0-y\0")
        original = llb_queue.folder_in_use
        llb_queue.folder_in_use = lambda folder: original(folder, self.root / "proc")
        try:
            self.assertEqual(llb_queue.unfinished_runs(runs, ENGINE_VERSION), [])
        finally:
            llb_queue.folder_in_use = original
        self.assertEqual(llb_queue.read_state(busy)["status"], "running")

    def test_folder_names_are_unique_and_readable(self):
        import datetime
        now = datetime.datetime(2026, 12, 21, 9, 5, 7)
        first = llb_queue.new_run_folder(self.root, "hf.co/x/y:Q4_K_M", now)
        self.assertEqual(first.name, "20261221_090507_hf.co-x-y-Q4-K-M")
        first.mkdir()
        self.assertEqual(llb_queue.new_run_folder(self.root, "hf.co/x/y:Q4_K_M", now).name, first.name + "_2")


class DurationTests(unittest.TestCase):
    HISTORY = {
        "small": {"seconds": 1800, "size_gb": 0.5, "tokens": 220}, "medium": {"seconds": 4800, "size_gb": 2.0, "tokens": 230},
        "big": {"seconds": 9600, "size_gb": 5.0, "tokens": 210}, "thinker": {"seconds": 9000, "size_gb": 1.0, "tokens": 1100},
    }

    def test_a_known_model_takes_its_last_duration(self):
        self.assertEqual(llb_queue.estimate_duration("medium", 9.9, None, self.HISTORY), (4800.0, True))

    def test_an_unknown_model_is_scaled_from_models_of_the_same_kind(self):
        self.assertEqual(llb_queue.estimate_duration("new", 3.0, False, self.HISTORY), (7200.0, False))
        self.assertEqual(llb_queue.estimate_duration("new", 3.0, True, self.HISTORY), (27000.0, False))
        seconds, known = llb_queue.estimate_duration("new", 1.0, None, self.HISTORY)
        self.assertFalse(known)
        self.assertEqual(seconds, 3000.0)

    def test_nothing_is_invented_without_a_comparison(self):
        self.assertEqual(llb_queue.estimate_duration("new", 3.0, None, {}), (None, False))
        self.assertEqual(llb_queue.estimate_duration("new", 0, None, self.HISTORY), (None, False))

    def test_remaining_time_of_a_partial_test(self):
        item = BenchQueue._item({"model": "a", "measured": 55})
        self.assertAlmostEqual(llb_queue.remaining_time(item, 1000), 500)
        item["remaining_s"] = 321.0
        self.assertEqual(llb_queue.remaining_time(item, 1000), 321.0, "the estimate of the engine is more precise")
        self.assertIsNone(llb_queue.remaining_time(BenchQueue._item({"model": "a"}), None))

    def test_full_test_size_matches_the_engine(self):
        from types import SimpleNamespace
        args = SimpleNamespace(speed_passes=2, speed_runs=3, ctx=8192, quick=False)
        tasks = engine.build_tasks(False)
        count = sum(len(engine.step_keys(step, "a", tasks, args))
                    for step in engine.model_steps(args, {"speed", "ctx", "quality"}))
        self.assertEqual(count, llb_queue.FULL_TEST)


if __name__ == "__main__":
    unittest.main()
