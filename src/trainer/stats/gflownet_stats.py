import logging
import os
import threading
import time

import psutil
import pynvml
import torch
import csv

import src.config as config
import src.trainer.stats.base as base
from src.trainer.stats.utils import RunningTimer

logger = logging.getLogger(__name__)

trainer_stats_name = "gflownet"


def construct_trainer_stats(conf: config.Config, **kwargs) -> base.TrainerStats:
    gf_conf = conf.trainer_stats_configs.gflownet
    mode = gf_conf.mode
    if mode == "timing":
        return _GFlowNetTimingStats(gf_conf)
    elif mode == "energy":
        return _GFlowNetEnergyStats(gf_conf)
    elif mode == "finegrained":
        device = kwargs.get("device", torch.get_default_device())
        return _GFlowNetFineGrainedStats(gf_conf, device, phase=gf_conf.phase)
    else:
        raise ValueError(f"Unknown gflownet trainer_stats mode: {mode!r}. Choose timing | energy | finegrained")


# ---------------------------------------------------------------------------
# Base no-op class
# ---------------------------------------------------------------------------

class _BaseGFlowNetStats(base.TrainerStats):
    """No-op base; subclasses override only the methods they need."""

    def start_train(self) -> None: pass
    def stop_train(self) -> None: pass
    def start_step(self) -> None: pass
    def stop_step(self) -> None: pass
    def start_forward(self) -> None: pass
    def stop_forward(self) -> None: pass
    def start_backward(self) -> None: pass
    def stop_backward(self) -> None: pass
    def start_optimizer_step(self) -> None: pass
    def stop_optimizer_step(self) -> None: pass
    def start_save_checkpoint(self) -> None: pass
    def stop_save_checkpoint(self) -> None: pass
    def log_step(self) -> None: pass
    def log_loss(self, loss: torch.Tensor) -> None: pass
    def log_reward(self, reward: float) -> None: pass
    def log_stats(self) -> None: pass


# ---------------------------------------------------------------------------
# Timing mode
# ---------------------------------------------------------------------------

class _GFlowNetTimingStats(_BaseGFlowNetStats):

    def __init__(self, conf) -> None:
        self._conf = conf
        self._start = 0.0
        self._end = 0.0

    def start_train(self) -> None:
        self._start = time.perf_counter()

    def stop_train(self) -> None:
        self._end = time.perf_counter()

    def log_stats(self) -> None:
        os.makedirs(self._conf.output_dir, exist_ok=True)
        path = os.path.join(self._conf.output_dir, f"run_{self._conf.run_num}_timing.csv")
        with open(path, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["elapsed_s"])
            writer.writerow([self._end - self._start])
        logger.info(f"GFlowNet timing stats saved to {path}")


# ---------------------------------------------------------------------------
# Energy mode (CodeCarbon end-to-end)
# ---------------------------------------------------------------------------

class _GFlowNetEnergyStats(_BaseGFlowNetStats):

    def __init__(self, conf) -> None:
        self._conf = conf
        os.makedirs(conf.output_dir, exist_ok=True)

        from codecarbon import OfflineEmissionsTracker
        from src.trainer.stats.codecarbon import SimpleFileOutput

        output_file = f"run_{conf.run_num}_energy_cc.csv"
        self._tracker = OfflineEmissionsTracker(
            project_name=conf.project_name,
            country_iso_code="CAN",
            region="quebec",
            save_to_file=False,
            output_handlers=[SimpleFileOutput(output_file_name=output_file, output_dir=conf.output_dir)],
            allow_multiple_runs=True,
            log_level="warning",
            measure_power_secs=1.0,
        )

    def start_train(self) -> None:
        self._tracker.start()

    def stop_train(self) -> None:
        self._tracker.stop()

    def log_stats(self) -> None:
        logger.info(
            f"GFlowNet energy stats (run {self._conf.run_num}) written by CodeCarbon "
            f"to {self._conf.output_dir}/run_{self._conf.run_num}_energy_cc.csv"
        )


# ---------------------------------------------------------------------------
# Fine-grained mode
# ---------------------------------------------------------------------------

class _MonitorThread(threading.Thread):
    """Daemon thread that polls GPU/CPU metrics at a fixed interval."""

    def __init__(self, handle, poll_interval_s: float) -> None:
        super().__init__(daemon=True)
        self._handle = handle
        self._poll_interval_s = poll_interval_s
        self._stop_event = threading.Event()
        self.samples: list = []  # list of (ts, gpu_util_pct, gpu_mem_used_mb, cpu_util_pct, cumulative_energy_mj)

        # warm-up call so the first real call returns a meaningful value
        psutil.cpu_percent(interval=None)

    def run(self) -> None:
        while not self._stop_event.is_set():
            ts = time.perf_counter()
            try:
                util = pynvml.nvmlDeviceGetUtilizationRates(self._handle)
                mem = pynvml.nvmlDeviceGetMemoryInfo(self._handle)
                energy_mj = pynvml.nvmlDeviceGetTotalEnergyConsumption(self._handle)
                gpu_util_pct = util.gpu
                gpu_mem_used_mb = mem.used / (1024 * 1024)
            except pynvml.NVMLError:
                gpu_util_pct = float("nan")
                gpu_mem_used_mb = float("nan")
                energy_mj = float("nan")

            cpu_util_pct = psutil.cpu_percent(interval=None)
            self.samples.append((ts, gpu_util_pct, gpu_mem_used_mb, cpu_util_pct, energy_mj))
            self._stop_event.wait(timeout=self._poll_interval_s)

    def stop(self) -> None:
        self._stop_event.set()
        self.join()


class _GFlowNetFineGrainedStats(base.TrainerStats):

    def __init__(self, conf, device: torch.device, phase: str = "all") -> None:
        self._conf = conf
        self._device = device
        self._phase = phase
        poll_s = conf.poll_interval_ms / 1000.0

        pynvml.nvmlInit()
        gpu_index = device.index if device.index is not None else 0
        self._handle = pynvml.nvmlDeviceGetHandleByIndex(gpu_index)
        self._monitor = _MonitorThread(self._handle, poll_s)

        self._timers = {
            "forward": RunningTimer(),
            "backward": RunningTimer(),
            "optimizer": RunningTimer(),
        }
        self._step_ts: list = []       # list of (start, end) perf_counter tuples
        self._current_step_start = 0.0
        self._sampling_ts: list = []   # list of (start, end) perf_counter tuples for sampling phase
        self._sample_phase_start: float = 0.0
        self._losses: list = []
        self._rewards: list = []
        self._train_start_ts = 0.0

    # -- lifecycle --

    def start_train(self) -> None:
        self._train_start_ts = time.perf_counter()
        self._monitor.start()

    def stop_train(self) -> None:
        self._monitor.stop()
        pynvml.nvmlShutdown()

    # -- step boundaries (active only in all-phases mode) --

    def start_step(self) -> None:
        if self._sample_phase_start > 0:
            self._sampling_ts.append((self._sample_phase_start, time.perf_counter()))
        if self._phase == "all":
            torch.cuda.synchronize(self._device)
        self._current_step_start = time.perf_counter()

    def stop_step(self) -> None:
        if self._phase == "all":
            torch.cuda.synchronize(self._device)
        self._step_ts.append((self._current_step_start, time.perf_counter()))
        self._sample_phase_start = time.perf_counter()

    # -- phase timers (each phase's sync points active only when targeted) --

    def start_forward(self) -> None:
        if self._phase in ("all", "forward"):
            torch.cuda.synchronize(self._device)
            self._timers["forward"].start()

    def stop_forward(self) -> None:
        if self._phase in ("all", "forward"):
            torch.cuda.synchronize(self._device)
            self._timers["forward"].stop()

    def start_backward(self) -> None:
        if self._phase in ("all", "backward"):
            torch.cuda.synchronize(self._device)
            self._timers["backward"].start()

    def stop_backward(self) -> None:
        if self._phase in ("all", "backward"):
            torch.cuda.synchronize(self._device)
            self._timers["backward"].stop()

    def start_optimizer_step(self) -> None:
        if self._phase in ("all", "optimizer"):
            torch.cuda.synchronize(self._device)
            self._timers["optimizer"].start()

    def stop_optimizer_step(self) -> None:
        if self._phase in ("all", "optimizer"):
            torch.cuda.synchronize(self._device)
            self._timers["optimizer"].stop()

    # -- per-step metrics --

    def log_loss(self, loss: torch.Tensor) -> None:
        self._losses.append(loss.item())

    def log_reward(self, reward: float) -> None:
        self._rewards.append(float(reward))

    # -- no-ops --

    def start_save_checkpoint(self) -> None: pass
    def stop_save_checkpoint(self) -> None: pass
    def log_step(self) -> None: pass

    # -- output --

    def log_stats(self) -> None:
        os.makedirs(self._conf.output_dir, exist_ok=True)
        run = self._conf.run_num
        out = self._conf.output_dir

        self._write_timeline(out, run)
        self._write_phase_timing(out, run)
        self._write_step_energy(out, run)
        if self._sampling_ts:
            self._write_sampling_csv(out, run)
        self._write_losses(out, run)
        if self._rewards:
            self._write_rewards(out, run)

    def _write_timeline(self, out: str, run: int) -> None:
        path = os.path.join(out, f"run_{run}_timeline.csv")
        samples = self._monitor.samples
        baseline_energy = samples[0][4] if samples else 0.0
        with open(path, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["elapsed_s", "gpu_util_pct", "gpu_mem_used_mb", "cpu_util_pct", "energy_mj"])
            for ts, gpu_util, gpu_mem, cpu_util, energy_mj in samples:
                writer.writerow([ts - self._train_start_ts, gpu_util, gpu_mem, cpu_util,
                                 energy_mj - baseline_energy])
        logger.info(f"GFlowNet timeline saved to {path}")

    def _write_phase_timing(self, out: str, run: int) -> None:
        path = os.path.join(out, f"run_{run}_phase_timing.csv")
        with open(path, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["phase", "mean_ms", "std_ms", "n"])
            for phase, timer in self._timers.items():
                history = timer.stat.history
                n = len(history)
                if n == 0:
                    writer.writerow([phase, float("nan"), float("nan"), 0])
                    continue
                t = torch.tensor(history, dtype=torch.float64)
                mean_ms = t.mean().item() / 1e6
                std_ms = t.std().item() / 1e6 if n > 1 else float("nan")
                writer.writerow([phase, mean_ms, std_ms, n])
        logger.info(f"GFlowNet phase timing saved to {path}")

    def _write_step_energy(self, out: str, run: int) -> None:
        path = os.path.join(out, f"run_{run}_step_energy.csv")
        samples = self._monitor.samples
        if not samples or not self._step_ts:
            logger.warning("No monitor samples or step timestamps; skipping step_energy.csv")
            return

        ts_arr = [s[0] for s in samples]
        energy_arr = [s[4] for s in samples]

        def interp(t: float) -> float:
            if t <= ts_arr[0]:
                return energy_arr[0]
            if t >= ts_arr[-1]:
                return energy_arr[-1]
            for i in range(len(ts_arr) - 1):
                if ts_arr[i] <= t <= ts_arr[i + 1]:
                    frac = (t - ts_arr[i]) / (ts_arr[i + 1] - ts_arr[i])
                    return energy_arr[i] + frac * (energy_arr[i + 1] - energy_arr[i])
            return energy_arr[-1]

        with open(path, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["step", "start_ts", "end_ts", "duration_s", "inferred_energy_mj"])
            for step, (start, end) in enumerate(self._step_ts):
                e_start = interp(start)
                e_end = interp(end)
                writer.writerow([step, start, end, end - start, e_end - e_start])
        logger.info(f"GFlowNet step energy saved to {path}")

    def _write_sampling_csv(self, out: str, run: int) -> None:
        path = os.path.join(out, f"run_{run}_sampling.csv")
        samples = self._monitor.samples
        ts_arr = [s[0] for s in samples]
        energy_arr = [s[4] for s in samples]

        def interp(t: float) -> float:
            if t <= ts_arr[0]: return energy_arr[0]
            if t >= ts_arr[-1]: return energy_arr[-1]
            for i in range(len(ts_arr) - 1):
                if ts_arr[i] <= t <= ts_arr[i + 1]:
                    frac = (t - ts_arr[i]) / (ts_arr[i + 1] - ts_arr[i])
                    return energy_arr[i] + frac * (energy_arr[i + 1] - energy_arr[i])
            return energy_arr[-1]

        with open(path, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["step", "start_ts", "end_ts", "duration_s", "inferred_energy_mj"])
            for step, (start, end) in enumerate(self._sampling_ts):
                e_start = interp(start) if samples else float("nan")
                e_end = interp(end) if samples else float("nan")
                writer.writerow([step, start, end, end - start,
                                 e_end - e_start if samples else float("nan")])
        logger.info(f"GFlowNet sampling phase saved to {path}")

    def _write_losses(self, out: str, run: int) -> None:
        path = os.path.join(out, f"run_{run}_losses.csv")
        with open(path, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["step", "loss"])
            for step, loss in enumerate(self._losses):
                writer.writerow([step, loss])
        logger.info(f"GFlowNet losses saved to {path}")

    def _write_rewards(self, out: str, run: int) -> None:
        path = os.path.join(out, f"run_{run}_rewards.csv")
        with open(path, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["step", "reward"])
            for step, reward in enumerate(self._rewards):
                writer.writerow([step, reward])
        logger.info(f"GFlowNet rewards saved to {path}")
