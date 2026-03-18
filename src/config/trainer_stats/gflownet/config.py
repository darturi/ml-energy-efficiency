from src.config.util.base_config import _Arg, _BaseConfig

config_name = "gflownet"

class TrainerStatsConfig(_BaseConfig):

    def __init__(self) -> None:
        super().__init__()
        self._arg_mode             = _Arg(type=str,   default="timing",           help="timing | energy | finegrained")
        self._arg_output_dir       = _Arg(type=str,   default="./gflownet_stats", help="CSV output directory")
        self._arg_run_num          = _Arg(type=int,   default=0,                  help="Run index for output filenames")
        self._arg_project_name     = _Arg(type=str,   default="comp597-gflownet", help="CodeCarbon project name (energy mode)")
        self._arg_poll_interval_ms = _Arg(type=float, default=500.0,              help="Background monitor poll interval ms (finegrained mode)")
        self._arg_phase            = _Arg(
            type=str,
            default="all",
            help="Which phase to time: all | forward | backward | optimizer. "
                 "Use 'all' only for development. For final measurements run one "
                 "experiment per phase so only that phase's sync points are active.",
        )
