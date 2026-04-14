import sys
import src.models.gflownet.model as gfn_module

_orig = gfn_module.gflownet_init
def _patched(conf, dataset):
    result = _orig(conf, dataset)
    trainer = result[0]
    n = sum(p.numel() for p in trainer.model.parameters())
    print("Parameters:", n)
    import os; os._exit(0)
gfn_module.gflownet_init = _patched

import runpy
sys.argv = ["launch.py", "--model", "gflownet", "--data", "gflownet", "--trainer_stats", "noop"]
runpy.run_path("launch.py", run_name="__main__")
