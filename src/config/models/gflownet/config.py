from src.config.util.base_config import _Arg, _BaseConfig


class ModelConfig(_BaseConfig):

    def __init__(self) -> None:
        super().__init__()
        self._arg_num_training_steps = _Arg(
            type=int,
            help="Number of GFlowNet training steps.",
            default=5000,
        )
        self._arg_lr_decay = _Arg(
            type=int,
            help="LR decay schedule length in steps. Should be larger than num_training_steps to keep the learning rate relatively stable throughout training.",
            default=20000,
        )
        self._arg_num_workers = _Arg(
            type=int,
            help="Worker processes for parallel trajectory sampling. Set to 2-3 for GPU overlap (uses pickle serialisation). Max 4 per QOS.",
            default=0,
        )
        self._arg_batch_size = _Arg(
            type=int,
            help="Number of trajectories sampled per training step.",
            default=64,
        )
        self._arg_use_replay = _Arg(
            type=int,
            help="Use experience replay buffer (0 = off, 1 = on).",
            default=0,
        )
        self._arg_checkpoint_every = _Arg(
            type=int,
            help="Save a checkpoint every N steps.",
            default=1000,
        )
        self._arg_seed = _Arg(
            type=int,
            help="Random seed for reproducibility (torch, numpy, random, and gflownet internal RNG).",
            default=0,
        )
        self._arg_max_duration_s = _Arg(
            type=float,
            default=0.0,
            help="Stop training after this many seconds (0 = unlimited, use num_training_steps).",
        )
