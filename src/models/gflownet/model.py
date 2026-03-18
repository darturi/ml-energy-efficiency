import os
import sys
import logging
import datetime
import random
import time
import multiprocessing as _mp

import numpy as np
import torch
import torch.utils.data as data

import src.trainer.base as trainer_module
import src.trainer.stats as trainer_stats_module

logger = logging.getLogger(__name__)


class _TimeLimitReached(Exception):
    pass

GFLOWNET_LIB_PATH = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..", "gflownet_lib", "src")
)


def _ensure_gflownet_path():
    if GFLOWNET_LIB_PATH not in sys.path:
        sys.path.insert(0, GFLOWNET_LIB_PATH)


def _identity(x):
    """Module-level identity function used as a picklable wrap_model placeholder.

    SEHTask stores wrap_model as self._wrap_model.  If we pass self._wrap_for_mp
    (a bound method of the locally-defined InstrumentedSEHFragTrainer), pickle
    fails when the DataLoader forks worker processes.  Instead we pass _identity
    here and apply the real MP wrapping to the SEH model afterwards via
    setup_task(), keeping task._wrap_model picklable.
    """
    return x


class GFlowNetTrainer(trainer_module.Trainer):
    """COMP597 Trainer wrapper for GFlowNet.

    Adapts InstrumentedSEHFragTrainer to the COMP597 Trainer interface.
    The actual training loop is delegated to gfn_trainer.run(), with all
    stats hooks called by InstrumentedSEHFragTrainer.
    """

    def __init__(self, gfn_trainer, model, device, stats, num_steps):
        # A dummy loader is required by the Trainer base class constructor, but
        # is never used — GFlowNet's data pipeline is internal to gfn_trainer.
        dummy_loader = data.DataLoader(
            data.TensorDataset(torch.zeros(1)), batch_size=1
        )
        super().__init__(model=model, loader=dummy_loader, device=device, stats=stats)
        self.gfn_trainer = gfn_trainer
        self.num_steps = num_steps

    def forward(self, i, batch, model_kwargs):
        raise NotImplementedError("GFlowNet uses its own training loop via gfn_trainer.run()")

    def backward(self, i, loss):
        raise NotImplementedError("GFlowNet uses its own training loop via gfn_trainer.run()")

    def optimizer_step(self, i):
        raise NotImplementedError("GFlowNet uses its own training loop via gfn_trainer.run()")

    def train(self, model_kwargs=None):
        logger.info(f"Starting GFlowNet training for {self.num_steps} steps")
        self.stats.start_train()
        try:
            self.gfn_trainer.run()
        except (_TimeLimitReached, KeyboardInterrupt):
            logger.info("Training stopped (time limit or interrupt)")
        except Exception as e:
            logger.error(f"Training error: {e}")
            raise
        finally:
            self.gfn_trainer.terminate()
            self.stats.stop_train()
            self.stats.log_stats()
        logger.info("GFlowNet training complete")


def gflownet_init(conf, dataset):
    _ensure_gflownet_path()

    from gflownet.config import Config, init_empty
    from gflownet.tasks.seh_frag import SEHFragTrainer
    from gflownet.online_trainer import model_grad_norm

    logger.info("Initializing GFlowNet workload...")

    mc = conf.model_configs.gflownet

    seed = mc.seed
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    gfn_config = init_empty(Config())
    gfn_config.print_every = 1
    gfn_config.log_dir = f"./logs/gflownet_{datetime.datetime.now().strftime('%Y-%m-%d_%H-%M-%S')}"
    gfn_config.device = "cuda" if torch.cuda.is_available() else "cpu"
    gfn_config.overwrite_existing_exp = True
    gfn_config.seed = seed

    num_steps = mc.num_training_steps
    gfn_config.num_training_steps = num_steps
    gfn_config.checkpoint_every = mc.checkpoint_every
    gfn_config.validate_every = 0
    gfn_config.num_final_gen_steps = 0
    gfn_config.opt.lr_decay = mc.lr_decay
    gfn_config.opt.clip_grad_type = "total_norm"
    gfn_config.algo.sampling_tau = 0.9
    gfn_config.cond.temperature.sample_dist = "constant"
    gfn_config.cond.temperature.dist_params = [64.0]
    gfn_config.replay.use = bool(mc.use_replay)
    gfn_config.num_workers = mc.num_workers
    gfn_config.pickle_mp_messages = (mc.num_workers > 0)
    gfn_config.model.num_emb = 128
    gfn_config.model.num_layers = 4

    batch_size = mc.batch_size
    gfn_config.algo.num_from_policy = batch_size
    # mp_buffer_size enables shared CUDA-pinned buffers (Mode A) for the MP proxy.
    # Mode A's decode is incompatible with plain pickle.loads in this version;
    # set to 0 to use pure pickle serialisation (Mode B) when workers are active.
    gfn_config.mp_buffer_size = 0

    device = torch.device(gfn_config.device)

    # Build the stats object from conf — respects the --trainer_stats CLI flag.
    stats = trainer_stats_module.init_from_conf(conf, device=device)

    # InstrumentedSEHFragTrainer is defined here (inside gflownet_init) because
    # SEHFragTrainer is only importable after _ensure_gflownet_path() has run.
    class InstrumentedSEHFragTrainer(SEHFragTrainer):
        """SEHFragTrainer subclass that hooks COMP597 TrainerStats into the loop.

        Overrides train_batch() and step() to call the stats hooks at the
        correct granularity — per-step, forward, backward, and optimizer —
        matching the contract defined by src.trainer.stats.base.TrainerStats.
        """

        def __init__(self, config, stats, max_duration_s: float = 0.0, print_config=True):
            self._stats = stats
            self._max_duration_s = max_duration_s
            super().__init__(config, print_config=print_config)

        def run(self):
            import threading
            import signal as _signal

            timer = None
            if self._max_duration_s > 0:
                def _send_sigint():
                    logger.info("Time limit of %.0fs reached — stopping training", self._max_duration_s)
                    os.kill(os.getpid(), _signal.SIGINT)
                timer = threading.Timer(self._max_duration_s, _send_sigint)
                timer.daemon = True
                timer.start()
            try:
                super().run()
            finally:
                if timer is not None:
                    timer.cancel()

        def setup_task(self):
            """Override to use a picklable wrap_model instead of self._wrap_for_mp.

            The base SEHFragTrainer passes self._wrap_for_mp as wrap_model, which
            stores a bound method of this (locally-defined) class inside SEHTask.
            That makes DataSource unpicklable when DataLoader forks workers.
            We pass _identity here so task._wrap_model is picklable, and apply the
            real MP wrapping in build_training_data_loader() — after setup() has
            finished calling training_data.setup(), which calls compute_flat_rewards()
            on the raw model and would deadlock if the proxy were already active.
            """
            from gflownet.tasks.seh_frag import SEHTask
            self.task = SEHTask(
                dataset=self.training_data,
                cfg=self.cfg,
                rng=self.rng,
                wrap_model=_identity,
            )

        def build_training_data_loader(self):
            """Wrap the SEH reward model with the MP proxy immediately before
            building the DataSource so workers can call it via IPC, without
            interfering with the direct model calls made during setup()."""
            self.task.models["seh"] = self._wrap_for_mp(self.task.models["seh"])
            return super().build_training_data_loader()

        def _make_data_loader(self, src):
            """Override to force fork workers.

            DataSource stores closures in self.iterators; these are not picklable
            by forkserver or spawn (Python 3.14+ default on Linux). Passing
            multiprocessing_context='fork' to this specific DataLoader makes
            workers inherit parent memory, bypassing the pickle requirement.
            """
            return torch.utils.data.DataLoader(
                src,
                batch_size=None,
                num_workers=self.cfg.num_workers,
                persistent_workers=self.cfg.num_workers > 0,
                prefetch_factor=1 if self.cfg.num_workers else None,
                multiprocessing_context='fork' if self.cfg.num_workers > 0 else None,
            )

        def train_batch(self, batch, epoch_idx, batch_idx, train_it):
            """Replaces GFNTrainer.train_batch with step and forward hooks added."""
            tick = time.time()
            self.model.train()
            self._stats.start_step()
            try:
                self._stats.start_forward()
                try:
                    with torch.autocast(device_type=self.device.type, dtype=torch.bfloat16,
                                        enabled=(self.device.type == 'cuda')):
                        loss, info = self.algo.compute_batch_losses(self.model, batch)
                finally:
                    self._stats.stop_forward()

                if not torch.isfinite(loss):
                    raise ValueError("loss is not finite")
                step_info = self.step(loss)  # backward + optimizer, hooked inside step()
                self.algo.step()
                if self._validate_parameters and not all(
                    torch.isfinite(i).all() for i in self.model.parameters()
                ):
                    raise ValueError("parameters are not finite")
            except ValueError as e:
                os.makedirs(self.cfg.log_dir, exist_ok=True)
                torch.save(
                    [self.model.state_dict(), batch, loss, info],
                    open(self.cfg.log_dir + "/dump.pkl", "wb"),
                )
                raise e
            finally:
                self._stats.stop_step()

            if step_info is not None:
                info.update(step_info)
            if hasattr(batch, "extra_info"):
                info.update(batch.extra_info)
            info["train_time"] = time.time() - tick

            self._stats.log_loss(loss.detach())
            self._stats.log_reward(info.get("reward", 0.0))
            self._stats.log_step()

            return {k: v.item() if hasattr(v, "item") else v for k, v in info.items()}

        def step(self, loss):
            """Replaces StandardOnlineTrainer.step with backward and optimizer hooks added."""
            self._stats.start_backward()
            try:
                loss.backward()
            finally:
                self._stats.stop_backward()

            with torch.no_grad():
                if self.cfg.report_grad_norm:
                    g0 = model_grad_norm(self.model)
                self.clip_grad_callback(self.model.parameters())
                if self.cfg.report_grad_norm:
                    g1 = model_grad_norm(self.model)

            self._stats.start_optimizer_step()
            try:
                self.opt.step()
                self.opt.zero_grad()
                self.opt_Z.step()
                self.opt_Z.zero_grad()
                self.lr_sched.step()
                self.lr_sched_Z.step()
            finally:
                self._stats.stop_optimizer_step()

            if self.sampling_tau > 0:
                for a, b in zip(self.model.parameters(), self.sampling_model.parameters()):
                    b.data.mul_(self.sampling_tau).add_(a.data * (1 - self.sampling_tau))
            if self.cfg.report_grad_norm:
                return {"grad_norm": g0, "grad_norm_clip": g1}
            return {}

    gfn_trainer = InstrumentedSEHFragTrainer(gfn_config, stats, mc.max_duration_s, print_config=False)

    logger.info(
        f"GFlowNet configured: {num_steps} steps, batch_size={batch_size}, "
        f"lr_decay={gfn_config.opt.lr_decay}, replay={gfn_config.replay.use}, "
        f"device={device}, workers={gfn_config.num_workers}"
    )

    trainer = GFlowNetTrainer(
        gfn_trainer=gfn_trainer,
        model=gfn_trainer.model,  # the real GraphTransformerGFN, not a dummy
        device=device,
        stats=stats,
        num_steps=num_steps,
    )
    return trainer, None
