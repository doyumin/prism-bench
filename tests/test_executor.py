from __future__ import annotations

import asyncio
import json
import os
import signal
import sys
from collections.abc import Mapping
from pathlib import Path
from typing import Never

import httpx
import pytest

from prism.config import MockProvider
from prism.providers.mock import MockChatProvider
from prism.providers.openai_compatible import OpenAICompatibleProvider
from prism.runner.executor import execute, mock_answer_lookup
from prism.storage import ExecutionLocked, Storage
from prism.types import (
    AttemptOutcome,
    ChatRequest,
    JsonDict,
    ProviderResult,
    RunStatus,
    TrialState,
    canonical_json,
)
from runner_helpers import RUN_ID, SCORER, fake_grade, make_run


async def test_independent_requests_and_paired_seeds(tmp_path: Path) -> None:
    with Storage(tmp_path / "run.db") as storage:
        config = make_run(storage)
        assert isinstance(config.provider, MockProvider)
        provider = MockChatProvider(config.provider, mock_answer_lookup(storage, RUN_ID))
        assert await execute(storage, RUN_ID, provider, grader=fake_grade) is RunStatus.COMPLETED
        trials = storage.get_trials(RUN_ID)
        assert len(trials) == len(provider.received_payloads) == 12
        assert len({trial["request_json"] for trial in trials}) == 12
        assert [trial["request_json"] for trial in trials] == [
            canonical_json(p) for p in provider.received_payloads
        ]
        for trial in trials:
            item, lang = trial["item_id"], trial["language"]
            assert trial["request"]["messages"] == [
                {"role": "system", "content": f"Answer in {lang}"},
                {"role": "user", "content": f"{item}-{lang}"},
            ]
            assert trial["grade"]["correctness"] == "correct"
            assert "38" not in trial["request"]["messages"][1]["content"]
            assert "99" not in trial["request"]["messages"][1]["content"]
        for item in ("triangle", "square"):
            by_repeat = [
                {
                    trial["seed"]
                    for trial in trials
                    if trial["item_id"] == item and trial["repeat"] == r
                }
                for r in range(2)
            ]
            assert [len(group) for group in by_repeat] == [1, 1]
            assert by_repeat[0] != by_repeat[1]
        with pytest.raises(ValueError, match="already completed"):
            await execute(storage, RUN_ID, provider, grader=fake_grade)


@pytest.mark.parametrize("scenario", ["wrong", "malformed", "truncated", "empty", "no_usage"])
async def test_finished_responses_are_final(tmp_path: Path, scenario: str) -> None:
    with Storage(tmp_path / "run.db") as storage:
        config = make_run(storage, scenario=scenario, repeats=1)
        assert isinstance(config.provider, MockProvider)
        assert (
            await execute(
                storage,
                RUN_ID,
                MockChatProvider(config.provider, mock_answer_lookup(storage, RUN_ID)),
                grader=fake_grade,
            )
            is RunStatus.COMPLETED
        )
        attempts = storage.get_attempts(RUN_ID)
        assert len(attempts) == 6
        assert {a["outcome"] for a in attempts} == {AttemptOutcome.COMPLETED}
        if scenario == "no_usage":
            for attempt in attempts:
                assert all(
                    attempt[field] is None
                    for field in (
                        "input_tokens",
                        "output_tokens",
                        "total_tokens",
                        "reasoning_tokens",
                    )
                )


async def test_retries_no_new_trials_and_backoff_is_capped(tmp_path: Path) -> None:
    delays: list[float] = []

    async def fake_sleep(delay: float) -> None:
        delays.append(delay)

    with Storage(tmp_path / "run.db") as storage:
        config = make_run(
            storage,
            scenario="transport_error",
            repeats=1,
            execution={
                "max_consecutive_failures": 1,
                "max_retries": 3,
                "backoff_initial_s": 2,
                "backoff_max_s": 3,
            },
        )
        assert isinstance(config.provider, MockProvider)
        assert (
            await execute(
                storage,
                RUN_ID,
                MockChatProvider(config.provider, mock_answer_lookup(storage, RUN_ID)),
                grader=fake_grade,
                sleep=fake_sleep,
            )
            is RunStatus.HALTED
        )
        assert delays == [2, 3, 3]
        attempts = storage.get_attempts(RUN_ID)
        assert len(attempts) == 4 and {a["outcome"] for a in attempts} == {
            AttemptOutcome.TRANSPORT_ERROR
        }
        assert len({a["trial_id"] for a in attempts}) == 1
        assert len(storage.list_trials(RUN_ID)) == 6
        assert (
            await execute(
                storage,
                RUN_ID,
                MockChatProvider(MockProvider(kind="mock"), mock_answer_lookup(storage, RUN_ID)),
                grader=fake_grade,
                requeue_failures=True,
                scorer_version=SCORER,
                accept_changed_environment=True,
            )
            is RunStatus.COMPLETED
        )
        assert len(storage.get_attempts(RUN_ID)) == 10
        assert any(event["kind"] == "requeue_failures" for event in storage.get_events(RUN_ID))


async def test_transient_recovery_and_warmup(tmp_path: Path) -> None:
    with Storage(tmp_path / "run.db") as storage:
        config = make_run(
            storage,
            scenario="transient_then_ok",
            repeats=1,
            execution={"backoff_initial_s": 0, "warmup_requests": 1},
        )
        assert isinstance(config.provider, MockProvider)
        provider = MockChatProvider(config.provider, mock_answer_lookup(storage, RUN_ID))
        assert await execute(storage, RUN_ID, provider, grader=fake_grade) is RunStatus.COMPLETED
        assert len(provider.received_payloads) == 13
        assert (
            provider.received_payloads[0]["messages"][1]["content"] == "Reply with the word Ready."
        )
        assert len(storage.get_attempts(RUN_ID)) == 12
        assert len(storage.get_trials(RUN_ID)) == 6
        warmups = [event for event in storage.get_events(RUN_ID) if event["kind"] == "warmup"]
        assert [event["detail"]["outcome"] for event in warmups] == ["completed"]


class BlockingMock(MockChatProvider):
    def __init__(
        self, config: MockProvider, answers: Mapping[str, str], *, block_on: int = 1
    ) -> None:
        super().__init__(config, answers)
        self.started = asyncio.Event()
        self.release = asyncio.Event()
        self.calls = 0
        self.block_on = block_on

    async def complete(self, request: ChatRequest) -> ProviderResult:
        self.calls += 1
        if self.calls == self.block_on:
            self.started.set()
            await self.release.wait()
        return await super().complete(request)


async def test_cross_connection_pause_and_second_executor(tmp_path: Path) -> None:
    db = tmp_path / "run.db"
    with Storage(db) as storage, Storage(db) as control:
        config = make_run(storage, repeats=1)
        assert isinstance(config.provider, MockProvider)
        provider = BlockingMock(config.provider, mock_answer_lookup(storage, RUN_ID))
        progress: list[tuple[int, TrialState]] = []
        task = asyncio.create_task(
            execute(
                storage,
                RUN_ID,
                provider,
                grader=fake_grade,
                trial_done=lambda trial, state: progress.append((trial, state)),
            )
        )
        await asyncio.wait_for(provider.started.wait(), 3)
        with pytest.raises(ExecutionLocked):
            await execute(control, RUN_ID, provider, grader=fake_grade)
        control.set_control(RUN_ID, "pause")
        provider.release.set()
        assert await asyncio.wait_for(task, 3) is RunStatus.PAUSED
        assert len(progress) == provider.calls == 1
        assert (
            await execute(storage, RUN_ID, provider, grader=fake_grade, scorer_version=SCORER)
            is RunStatus.COMPLETED
        )
        assert len(storage.get_attempts(RUN_ID)) == 6


async def test_cancelled_task_resume_does_not_repeat_completed(tmp_path: Path) -> None:
    with Storage(tmp_path / "run.db") as storage:
        config = make_run(storage, repeats=1)
        assert isinstance(config.provider, MockProvider)
        provider = BlockingMock(config.provider, mock_answer_lookup(storage, RUN_ID), block_on=2)
        task = asyncio.create_task(execute(storage, RUN_ID, provider, grader=fake_grade))
        await asyncio.wait_for(provider.started.wait(), 3)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        attempts = storage.get_attempts(RUN_ID)
        assert [a["outcome"] for a in attempts] == [
            AttemptOutcome.COMPLETED,
            AttemptOutcome.INTERRUPTED,
        ]
        assert (
            await execute(storage, RUN_ID, provider, grader=fake_grade, scorer_version=SCORER)
            is RunStatus.COMPLETED
        )
        assert len(storage.get_attempts(RUN_ID)) == 7
        assert len(storage.get_attempts(RUN_ID, trial_id=attempts[0]["trial_id"])) == 1


async def test_grader_crash_preserves_response_and_resume_grades_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def broken_grade(item: JsonDict, language: str, content: str, finish: str | None) -> Never:
        raise RuntimeError("grader bug")

    with Storage(tmp_path / "run.db") as storage:
        config = make_run(storage, repeats=1)
        assert isinstance(config.provider, MockProvider)
        provider = MockChatProvider(config.provider, mock_answer_lookup(storage, RUN_ID))
        with pytest.raises(RuntimeError, match="grader bug"):
            await execute(storage, RUN_ID, provider, grader=broken_grade)
        assert storage.ungraded_results(RUN_ID)[0]["content"].startswith("FINAL: ")
        assert len(storage.get_attempts(RUN_ID)) == 1
        warnings: list[str] = []
        monkeypatch.setattr("prism.runner.executor.source_tree_hash", lambda: "changed")
        assert (
            await execute(
                storage,
                RUN_ID,
                provider,
                grader=fake_grade,
                scorer_version="changed",
                warnings=warnings,
            )
            is RunStatus.COMPLETED
        )
        assert not storage.ungraded_results(RUN_ID)
        assert len(storage.get_attempts(RUN_ID)) == 6
        assert any("scorer_version" in warning for warning in warnings)
        assert any("source_tree_sha256" in warning for warning in warnings)


async def test_sigkill_resume_recovers_only_open_attempt(tmp_path: Path) -> None:
    db = tmp_path / "run.db"
    with Storage(db) as storage:
        config = make_run(storage, repeats=1)
        assert isinstance(config.provider, MockProvider)
        script = """
import asyncio
import sys
from prism.config import MockProvider
from prism.providers.mock import MockChatProvider
from prism.runner.executor import execute, mock_answer_lookup
from prism.storage import Storage
from runner_helpers import RUN_ID, fake_grade

class ChildMock(MockChatProvider):
    calls = 0

    async def complete(self, request):
        self.calls += 1
        if self.calls == 2:
            print("request-started", flush=True)
            await asyncio.Future()
        return await super().complete(request)

with Storage(sys.argv[1]) as storage:
    provider = ChildMock(MockProvider(kind="mock"), mock_answer_lookup(storage, RUN_ID))
    asyncio.run(execute(storage, RUN_ID, provider, grader=fake_grade))
"""
        env = {**os.environ, "PYTHONPATH": str(Path(__file__).parent)}
        process = await asyncio.create_subprocess_exec(
            sys.executable,
            "-c",
            script,
            str(db),
            env=env,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        try:
            assert process.stdout is not None
            line = await asyncio.wait_for(process.stdout.readline(), 5)
            if not line:
                assert process.stderr is not None
                pytest.fail((await process.stderr.read()).decode())
            assert line.strip() == b"request-started"
            assert storage.get_run(RUN_ID)["status"] == RunStatus.RUNNING
            process.send_signal(signal.SIGKILL)
            assert await asyncio.wait_for(process.wait(), 5) == -signal.SIGKILL
        finally:
            if process.returncode is None:
                process.kill()
                await process.wait()
        before = storage.get_attempts(RUN_ID)
        assert [attempt["outcome"] for attempt in before] == [AttemptOutcome.COMPLETED, None]
        assert (
            await execute(
                storage,
                RUN_ID,
                MockChatProvider(config.provider, mock_answer_lookup(storage, RUN_ID)),
                grader=fake_grade,
                scorer_version=SCORER,
            )
            is RunStatus.COMPLETED
        )
        attempts = storage.get_attempts(RUN_ID)
        assert len(attempts) == 7
        assert attempts[1]["outcome"] == AttemptOutcome.INTERRUPTED
        assert sum(attempt["outcome"] == AttemptOutcome.COMPLETED for attempt in attempts) == 6


async def test_unloaded_lmstudio_halts_before_inference(tmp_path: Path) -> None:
    seen = []

    def handle(request: httpx.Request) -> httpx.Response:
        seen.append((request.method, request.url.path))
        return httpx.Response(
            200, json={"models": [{"type": "llm", "key": "test-model", "loaded_instances": []}]}
        )

    with Storage(tmp_path / "run.db") as storage:
        config = make_run(
            storage, provider={"kind": "openai_compatible", "base_url": "http://localhost:40123"}
        )
        assert config.provider.kind == "openai_compatible"
        provider = OpenAICompatibleProvider(config.provider, transport=httpx.MockTransport(handle))
        try:
            assert await execute(storage, RUN_ID, provider, grader=fake_grade) is RunStatus.HALTED
        finally:
            await provider.aclose()
        assert seen == [("GET", "/api/v1/models")]
        assert not storage.get_attempts(RUN_ID)
        assert "Load the model" in storage.get_events(RUN_ID)[1]["detail"]["message"]


@pytest.mark.parametrize(
    ("scenario", "state", "attempts_per_trial"),
    [("timeout", TrialState.TIMEOUT, 2), ("context_error", TrialState.CONTEXT_ERROR, 1)],
)
async def test_timeout_policy_and_context_error(
    tmp_path: Path,
    scenario: str,
    state: TrialState,
    attempts_per_trial: int,
) -> None:
    with Storage(tmp_path / "run.db") as storage:
        make_run(
            storage,
            scenario=scenario,
            repeats=1,
            execution={
                "retry_timeouts": True,
                "max_retries": 1,
                "backoff_initial_s": 0,
                "max_consecutive_failures": 10,
            },
        )
        assert await execute(storage, RUN_ID, grader=fake_grade) is RunStatus.COMPLETED
        assert storage.status_counts(RUN_ID)[state] == 6
        assert len(storage.get_attempts(RUN_ID)) == 6 * attempts_per_trial


async def test_expected_environment_requires_explicit_acceptance(tmp_path: Path) -> None:
    with Storage(tmp_path / "run.db") as storage:
        make_run(storage, repeats=1, expected_environment={"engine": "real-engine"})
        assert await execute(storage, RUN_ID, grader=fake_grade) is RunStatus.HALTED
        assert storage.get_attempts(RUN_ID) == []
        assert (
            await execute(
                storage,
                RUN_ID,
                grader=fake_grade,
                accept_changed_environment=True,
                scorer_version=SCORER,
            )
            is RunStatus.COMPLETED
        )
        events = storage.get_events(RUN_ID)
        mismatches = [event for event in events if event["kind"] == "environment_mismatch"]
        assert mismatches[0]["detail"]["expected_differences"] == {
            "engine": {"expected": "real-engine", "observed": "mock"}
        }
        assert any(event["kind"] == "environment_change_accepted" for event in events)
        assert len(storage.get_environments(RUN_ID, model="test-model")) == 2


async def test_pause_preserves_failure_streak(tmp_path: Path) -> None:
    with Storage(tmp_path / "run.db") as storage:
        make_run(
            storage,
            scenario="transport_error",
            repeats=1,
            execution={"max_consecutive_failures": 2, "max_retries": 0},
        )

        def pause_after_failure(trial: int, state: TrialState) -> None:
            assert state is TrialState.TECHNICAL_FAILURE
            storage.set_control(RUN_ID, "pause")

        assert (
            await execute(
                storage,
                RUN_ID,
                grader=fake_grade,
                trial_done=pause_after_failure,
            )
            is RunStatus.PAUSED
        )
        assert len(storage.get_attempts(RUN_ID)) == 1
        assert (
            await execute(
                storage,
                RUN_ID,
                grader=fake_grade,
                scorer_version=SCORER,
            )
            is RunStatus.HALTED
        )
        assert len(storage.get_attempts(RUN_ID)) == 2


async def test_cancelled_run_is_terminal(tmp_path: Path) -> None:
    with Storage(tmp_path / "run.db") as storage:
        make_run(storage, repeats=1)
        storage.set_control(RUN_ID, "cancel")
        assert await execute(storage, RUN_ID, grader=fake_grade) is RunStatus.CANCELLED
        assert storage.get_attempts(RUN_ID) == []
        with pytest.raises(ValueError, match="already cancelled"):
            await execute(storage, RUN_ID, grader=fake_grade)


async def test_hung_server_halts_instead_of_timing_out_every_trial(tmp_path: Path) -> None:
    with Storage(tmp_path / "run.db") as storage:
        make_run(storage, scenario="timeout", execution={"max_consecutive_failures": 2})
        assert await execute(storage, RUN_ID, grader=fake_grade) is RunStatus.HALTED
        counts = storage.status_counts(RUN_ID)
        assert (counts[TrialState.TIMEOUT], counts[TrialState.PENDING]) == (2, 10)


async def test_raw_response_round_trips_through_compression(tmp_path: Path) -> None:
    with Storage(tmp_path / "run.db") as storage:
        make_run(storage, repeats=1)
        assert await execute(storage, RUN_ID, grader=fake_grade) is RunStatus.COMPLETED
        for attempt in storage.get_attempts(RUN_ID):
            assert json.loads(attempt["raw_response"])["content"] == attempt["content"]
            assert "raw_response_zlib" not in attempt
        assert "raw_response_zlib" not in storage.get_trials(RUN_ID)[0]["result"]
