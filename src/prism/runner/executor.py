"""Run snapshotted requests and retain each attempt independently of grading."""

from __future__ import annotations

import asyncio
import signal
import threading
from collections.abc import Awaitable, Callable
from contextlib import AsyncExitStack
from time import perf_counter
from types import FrameType

from prism.config import RunConfig
from prism.providers.base import (
    ContextOverflow,
    FatalError,
    Provider,
    ProviderError,
    RequestTimeout,
    TransientError,
)
from prism.providers.factory import build_provider
from prism.providers.mock import WARMUP_MESSAGES
from prism.runner.manifest import source_tree_hash
from prism.storage import Storage
from prism.types import (
    AttemptOutcome,
    ChatRequest,
    EnvironmentInfo,
    Grade,
    JsonDict,
    RunStatus,
    TrialState,
)

Grader = Callable[[JsonDict, str, str, str | None], Grade]
TrialDone = Callable[[int, TrialState], None]
Sleep = Callable[[float], Awaitable[None]]
Clock = Callable[[], float]


def _default_grader(item: JsonDict, language: str, content: str, finish: str | None) -> Grade:
    from prism.dataset import Item
    from prism.scoring.graders import grade_response

    return grade_response(Item.model_validate(item), language, content, finish)


async def execute(
    storage: Storage,
    run_id: str,
    provider: Provider | None = None,
    *,
    grader: Grader | None = None,
    trial_done: TrialDone | None = None,
    sleep: Sleep = asyncio.sleep,
    clock: Clock = perf_counter,
    accept_changed_environment: bool = False,
    requeue_failures: bool = False,
    warnings: list[str] | None = None,
    scorer_version: str | None = None,
) -> RunStatus:
    """Execute or resume; append warnings to the supplied list and run events.

    The executor closes providers it constructs. The caller closes a supplied provider.
    An injected grader receives the item's JSON snapshot. Its scorer_version override
    identifies the injected implementation.
    """
    async with AsyncExitStack() as lifetime:
        lifetime.enter_context(storage.execution_lock())
        run = storage.get_run(run_id)
        manifest = run["manifest"]
        config = RunConfig.model_validate(manifest["config"])
        if provider is None:
            answers = (
                mock_answer_lookup(storage, run_id) if config.provider.kind == "mock" else None
            )
            provider = build_provider(config.provider, mock_answers=answers)
            lifetime.push_async_callback(provider.aclose)
        execution = _Execution(
            storage,
            run_id,
            config,
            provider,
            grader or _default_grader,
            trial_done,
            sleep,
            clock,
            accept_changed_environment,
            warnings,
        )
        previous = storage.begin_execution(run_id)
        body: asyncio.Task[RunStatus] | None = None
        handlers: dict[signal.Signals, Callable[[int, FrameType | None], object] | int | None] = {}
        signal_count = 0

        def interrupt() -> None:
            nonlocal signal_count
            signal_count += 1
            execution.stop(RunStatus.PAUSED, signal=True)
            if signal_count > 1 and body is not None:
                body.cancel()

        try:
            loop = asyncio.get_running_loop()
            if threading.current_thread() is threading.main_thread():
                for signum in (signal.SIGINT, signal.SIGTERM):
                    original = signal.getsignal(signum)
                    loop.add_signal_handler(signum, interrupt)
                    handlers[signum] = original

            storage.recover_interrupted(run_id)
            if previous is not RunStatus.CREATED:
                if scorer_version is None:
                    from prism.scoring.graders import SCORER_VERSION

                    scorer_version = SCORER_VERSION
                for field, current in (
                    ("source_tree_sha256", source_tree_hash()),
                    ("scorer_version", scorer_version),
                ):
                    if current != manifest[field]:
                        execution.warn(
                            f"Resume detected a changed {field}.",
                            field=field,
                            recorded=manifest[field],
                            observed=current,
                        )
            if requeue_failures and storage.get_control(run_id) != "cancel":
                storage.requeue_failures(run_id)

            body = asyncio.create_task(execution.run())
            status = await body
        except asyncio.CancelledError:
            storage.finish_execution(run_id, RunStatus.PAUSED, interrupted=True)
            task = asyncio.current_task()
            if signal_count < 2 or (task is not None and task.cancelling()):
                raise
            return RunStatus(storage.get_run(run_id)["status"])
        except Exception as error:
            storage.finish_execution(run_id, RunStatus.HALTED, error_type=type(error).__name__)
            raise
        finally:
            for signum, original in handlers.items():
                loop.remove_signal_handler(signum)
                signal.signal(signum, original)
        return storage.finish_execution(run_id, status)


def mock_answer_lookup(storage: Storage, run_id: str) -> dict[str, str]:
    """Build a synthetic answer lookup without adding answer keys to any request."""
    items = storage.get_items(run_id)
    answers: dict[str, str] = {}
    for trial in storage.list_trials(run_id):
        answer = items[trial["item_id"]]["answer"]
        if answer["type"] == "short_text":
            value = str(answer["accepted"][trial["language"]][0])
        else:
            value = str(answer["value"])
        user = trial["request"]["messages"][1]["content"]
        if user in answers and answers[user] != value:
            raise ValueError("Two synthetic answers match the same user message")
        answers[user] = value
    return answers


class _Execution:
    def __init__(
        self,
        storage: Storage,
        run_id: str,
        config: RunConfig,
        provider: Provider,
        grader: Grader,
        trial_done: TrialDone | None,
        sleep: Sleep,
        clock: Clock,
        accept_changed_environment: bool,
        warnings: list[str] | None,
    ) -> None:
        self.storage = storage
        self.run_id = run_id
        self.config = config
        self.policy = config.execution
        self.provider = provider
        self.grader = grader
        self.trial_done = trial_done
        self.sleep = sleep
        self.clock = clock
        self.accept_changed_environment = accept_changed_environment
        self.warnings = warnings
        self.status: RunStatus | None = None
        self.stopped = asyncio.Event()
        self.items = storage.get_items(run_id)
        self.retries: dict[int, int] = {}
        self.in_flight = 0
        self.consecutive_failures = 0

    def warn(self, message: str, **detail: object) -> None:
        self.storage.add_event(self.run_id, "warning", message=message, **detail)
        if self.warnings is not None:
            self.warnings.append(message)

    def stop(self, status: RunStatus, **detail: object) -> None:
        if self.status is None or status is RunStatus.CANCELLED:
            self.status = status
            self.stopped.set()
            if detail:
                self.storage.add_event(self.run_id, "stop_requested", status=status, **detail)

    def can_dispatch(self) -> bool:
        control = self.storage.get_control(self.run_id)
        if control == "cancel":
            self.stop(RunStatus.CANCELLED)
        elif control == "pause":
            self.stop(RunStatus.PAUSED)
        return self.status is None

    async def _monitor_control(self) -> None:
        while self.can_dispatch():  # noqa: ASYNC110
            # Control is written by another process through SQLite.
            await asyncio.sleep(0.1)

    async def run(self) -> RunStatus:
        if not self.can_dispatch():
            assert self.status is not None
            return self.status
        for result in self.storage.ungraded_results(self.run_id):
            self._grade(
                result["trial_id"],
                result["attempt_id"],
                result["item_id"],
                result["language"],
                result["content"],
                result["finish_reason"],
            )
        self.retries = self.storage.retry_history(self.run_id)
        self.consecutive_failures = self.storage.recent_failure_streak(
            self.run_id, limit=self.policy.max_consecutive_failures
        )
        if self.consecutive_failures >= self.policy.max_consecutive_failures:
            self.stop(RunStatus.HALTED, consecutive_failures=self.consecutive_failures)
            return RunStatus.HALTED
        monitor = asyncio.create_task(self._monitor_control())
        try:
            for model in self.config.models:
                if not self.can_dispatch():
                    break
                trials = self.storage.list_trials(
                    self.run_id, state=TrialState.PENDING, model=model.id
                )
                if not trials:
                    continue
                environment_id = await self._preflight(model.id, model.expected_environment)
                if environment_id is None or not await self._warmup(model.id, trials[0]["request"]):
                    break
                await self._run_model(trials, environment_id)
        finally:
            monitor.cancel()
            await asyncio.gather(monitor, return_exceptions=True)
        return self.status or RunStatus.COMPLETED

    async def _preflight(self, model: str, expected: JsonDict) -> int | None:
        try:
            info = await self.provider.preflight(model)
        except ProviderError as error:
            self.storage.add_event(
                self.run_id,
                "preflight_failed",
                model=model,
                outcome=error.outcome,
                message=str(error),
                http_status=error.http_status,
            )
            self.stop(RunStatus.HALTED)
            return None
        observations = self.storage.get_environments(self.run_id, model=model)
        environment_id = self.storage.record_environment(self.run_id, model, info)
        self._warn_environment(model, info)
        baseline = observations[0]["fingerprint"] if observations else info.fingerprint
        differences = {
            key: {"expected": value, "observed": info.fingerprint_fields.get(key)}
            for key, value in expected.items()
            if key not in info.fingerprint_fields or info.fingerprint_fields[key] != value
        }
        if differences or baseline != info.fingerprint:
            kind = (
                "environment_change_accepted"
                if self.accept_changed_environment
                else "environment_mismatch"
            )
            self.storage.add_event(
                self.run_id,
                kind,
                model=model,
                baseline=baseline,
                observed=info.fingerprint,
                expected_differences=differences,
                environment_id=environment_id,
            )
            if not self.accept_changed_environment:
                self.stop(RunStatus.HALTED)
                return None
        return environment_id

    def _warn_environment(self, model: str, info: EnvironmentInfo) -> None:
        for warning in info.warnings:
            self.warn(warning, model=model)
        parallel = info.fingerprint_fields.get("parallel")
        if type(parallel) is int and self.policy.concurrency > parallel:
            self.warn(
                f"Configured concurrency ({self.policy.concurrency}) exceeds "
                f"model parallelism ({parallel}).",
                model=model,
            )

    async def _warmup(self, model: str, payload: JsonDict) -> bool:
        request = ChatRequest(
            {
                **payload,
                "messages": WARMUP_MESSAGES,
                "seed": 0,
            },
            self.policy.request_timeout_s,
        )
        for _ in range(self.policy.warmup_requests):
            if not self.can_dispatch():
                return False
            try:
                result = await self.provider.complete(request)
            except asyncio.CancelledError:
                self.storage.add_event(
                    self.run_id, "warmup", model=model, outcome=AttemptOutcome.INTERRUPTED
                )
                raise
            except ProviderError as error:
                self.storage.add_event(
                    self.run_id,
                    "warmup",
                    model=model,
                    outcome=error.outcome,
                    message=str(error),
                    http_status=error.http_status,
                    latency_s=error.latency_s,
                )
                if isinstance(error, FatalError):
                    self.stop(RunStatus.HALTED)
                    return False
            else:
                self.storage.add_event(
                    self.run_id,
                    "warmup",
                    model=model,
                    outcome=AttemptOutcome.COMPLETED,
                    latency_s=result.latency_s,
                    finish_reason=result.finish_reason,
                )
        return self.can_dispatch()

    async def _run_model(self, trials: list[JsonDict], environment_id: int) -> None:
        pending = iter(trials)

        async def worker() -> None:
            try:
                while self.can_dispatch() and (trial := next(pending, None)) is not None:
                    await self._run_trial(trial, environment_id)
            except Exception:
                self.stop(RunStatus.HALTED)
                raise

        workers = [
            asyncio.create_task(worker()) for _ in range(min(self.policy.concurrency, len(trials)))
        ]
        try:
            await asyncio.gather(*workers)
        finally:
            for task in workers:
                if not task.done():
                    task.cancel()
            await asyncio.gather(*workers, return_exceptions=True)

    async def _backoff(self, retry_count: int) -> None:
        delay = min(
            self.policy.backoff_initial_s * 2 ** (retry_count - 1), self.policy.backoff_max_s
        )
        if delay <= 0:
            return

        async def wait_delay() -> None:
            await self.sleep(delay)

        delay_task = asyncio.create_task(wait_delay())
        stop_task = asyncio.create_task(self.stopped.wait())
        try:
            await asyncio.wait((delay_task, stop_task), return_when=asyncio.FIRST_COMPLETED)
            if delay_task.done():
                delay_task.result()
        finally:
            for task in (delay_task, stop_task):
                if not task.done():
                    task.cancel()
            await asyncio.gather(delay_task, stop_task, return_exceptions=True)

    async def _run_trial(self, trial: JsonDict, environment_id: int) -> None:
        trial_id: int = trial["id"]
        retries = self.retries.get(trial_id, 0)
        request = ChatRequest(trial["request"], self.policy.request_timeout_s)
        while self.can_dispatch():
            if retries:
                await self._backoff(retries)
            if not self.can_dispatch():
                return
            attempt_id = self.storage.start_attempt(trial_id, environment_id, self.in_flight + 1)
            if attempt_id is None:
                return
            started = self.clock()
            self.in_flight += 1
            try:
                result = await self.provider.complete(request)
            except asyncio.CancelledError:
                self.storage.finish_attempt(
                    trial_id,
                    attempt_id,
                    AttemptOutcome.INTERRUPTED,
                    latency_s=self.clock() - started,
                )
                raise
            except ProviderError as error:
                state = self._failure_state(error, retries)
                fatal = not isinstance(error, (ContextOverflow, RequestTimeout, TransientError))
                outcome = AttemptOutcome.FATAL_ERROR if fatal else error.outcome
                self.storage.finish_attempt(
                    trial_id,
                    attempt_id,
                    outcome,
                    state=state,
                    error=error,
                    latency_s=self.clock() - started,
                )
                if fatal:
                    self.stop(
                        RunStatus.HALTED, trial_id=trial_id, outcome=outcome, message=str(error)
                    )
                    return
                if state is TrialState.PENDING:
                    retries += 1
                    continue
                self._done(trial_id, state)
                return
            else:
                self.storage.finish_attempt(
                    trial_id,
                    attempt_id,
                    AttemptOutcome.COMPLETED,
                    state=TrialState.COMPLETED,
                    result=result,
                )
                self._grade(
                    trial_id,
                    attempt_id,
                    trial["item_id"],
                    trial["language"],
                    result.content,
                    result.finish_reason,
                )
                self._done(trial_id, TrialState.COMPLETED)
                return
            finally:
                self.in_flight -= 1

    def _failure_state(self, error: ProviderError, retries: int) -> TrialState:
        if isinstance(error, ContextOverflow):
            return TrialState.CONTEXT_ERROR
        if isinstance(error, RequestTimeout):
            if self.policy.retry_timeouts and retries < self.policy.max_retries:
                return TrialState.PENDING
            return TrialState.TIMEOUT
        if isinstance(error, TransientError) and retries >= self.policy.max_retries:
            return TrialState.TECHNICAL_FAILURE
        return TrialState.PENDING

    def _grade(
        self, trial: int, attempt: int, item: str, language: str, content: str, finish: str | None
    ) -> None:
        grade = self.grader(self.items[item], language, content, finish)
        self.storage.append_grade(trial, attempt, grade)

    def _done(self, trial: int, state: TrialState) -> None:
        # Timeouts count too: a hung server must not turn every remaining trial into one.
        if state in (TrialState.TECHNICAL_FAILURE, TrialState.TIMEOUT):
            self.consecutive_failures += 1
            if self.consecutive_failures >= self.policy.max_consecutive_failures:
                self.stop(
                    RunStatus.HALTED, trial_id=trial, consecutive_failures=self.consecutive_failures
                )
        else:
            self.consecutive_failures = 0
        if self.trial_done is not None:
            self.trial_done(trial, state)
