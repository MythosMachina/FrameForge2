from typing import Optional

from pipeline.reporting import ProgressReporter
from pipeline.train_state import write_train_state
from pipeline.train_store import fetch_train_control, insert_train_metrics, upsert_train_control, upsert_train_progress
from pipeline.train_types import TrainConfig

class PauseTraining(Exception):
    pass


class StopTraining(Exception):
    pass


class TrainSession:
    def __init__(self, config: TrainConfig, reporter: ProgressReporter) -> None:
        self.config = config
        self.reporter = reporter
        self.last_epoch: Optional[int] = None
        self.last_step: Optional[int] = None

    def _check_control(self) -> None:
        ctrl = fetch_train_control(self.config.run_id)
        if not ctrl:
            return
        if ctrl.stop_requested:
            raise StopTraining()
        if ctrl.pause_requested:
            raise PauseTraining()

    def report_step(
        self,
        *,
        step: int,
        total: Optional[int] = None,
        epoch: Optional[int] = None,
        loss: Optional[float] = None,
        lr: Optional[float] = None,
        samples_per_sec: Optional[float] = None,
        batch_time_ms: Optional[float] = None,
        eta_sec: Optional[float] = None,
        phase: str = "train",
        extra_raw: Optional[dict] = None,
    ) -> None:
        self.last_step = step
        self.last_epoch = epoch
        raw = {
            "loss": loss,
            "lr": lr,
            "samples_per_sec": samples_per_sec,
            "batch_time_ms": batch_time_ms,
            "eta_sec": eta_sec,
        }
        if extra_raw:
            raw.update(extra_raw)
        insert_train_metrics(
            self.config.run_id,
            epoch=epoch,
            step=step,
            loss=loss,
            lr=lr,
            samples_per_sec=samples_per_sec,
            batch_time_ms=batch_time_ms,
            eta_sec=eta_sec,
            phase=phase,
            raw=raw,
        )
        upsert_train_progress(
            self.config.run_id,
            epoch=epoch,
            epoch_total=self.config.total_epochs,
            step=step,
            step_total=total,
            raw=raw,
        )
        self.reporter.event(
            "train",
            current=step,
            total=total,
            message=f"step {step}",
        )
        self._check_control()

    def report_epoch(self, *, epoch: int, total: Optional[int] = None, loss: Optional[float] = None) -> None:
        self.last_epoch = epoch
        insert_train_metrics(
            self.config.run_id,
            epoch=epoch,
            step=self.last_step,
            loss=loss,
            phase="epoch",
            raw={"epoch_loss": loss},
        )
        upsert_train_progress(
            self.config.run_id,
            epoch=epoch,
            epoch_total=total,
            step=self.last_step,
            step_total=self.config.total_steps,
            raw={"epoch_loss": loss},
        )
        self.reporter.event(
            "train",
            current=epoch,
            total=total,
            message=f"epoch {epoch}",
        )
        self._check_control()

    def report_validation(self, *, epoch: int, loss: float) -> None:
        insert_train_metrics(
            self.config.run_id,
            epoch=epoch,
            step=self.last_step,
            loss=loss,
            phase="val",
            raw={"val_loss": loss},
        )
        upsert_train_progress(
            self.config.run_id,
            epoch=epoch,
            epoch_total=self.config.total_epochs,
            step=self.last_step,
            step_total=self.config.total_steps,
            raw={"val_loss": loss},
        )
        self.reporter.event(
            "train",
            message=f"val epoch {epoch}",
        )
        self._check_control()


class TrainingAdapter:
    """Interface for training backends."""

    def run(self, session: TrainSession) -> None:
        raise NotImplementedError


class TrainEngine:
    """Coordinates training, reporting, and control checks."""

    def __init__(self, adapter: TrainingAdapter) -> None:
        self.adapter = adapter

    def run(self, config: TrainConfig) -> None:
        reporter = ProgressReporter(run_id=config.run_id, component="training")
        upsert_train_control(config.run_id, state="train_init", stop_requested=False, pause_requested=False)
        reporter.event("train", message="start")
        session = TrainSession(config, reporter)
        upsert_train_control(config.run_id, state="train_running")
        try:
            self.adapter.run(session)
        except PauseTraining:
            reporter.event("train", message="paused")
            upsert_train_control(config.run_id, state="train_paused")
            write_train_state(config, epoch=session.last_epoch, step=session.last_step)
            return
        except StopTraining:
            reporter.event("train", message="stopped")
            upsert_train_control(config.run_id, state="train_stopped")
            write_train_state(config, epoch=session.last_epoch, step=session.last_step)
            return
        reporter.event("train", message="done")
        upsert_train_control(config.run_id, state="train_done")
