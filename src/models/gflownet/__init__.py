from src.models.gflownet.model import gflownet_init
import src.config as config
import src.trainer as trainer
from typing import Any, Dict, Optional, Tuple
import torch.utils.data as data
model_name = "gflownet"
def init_model(conf: config.Config, dataset: data.Dataset) -> Tuple[trainer.Trainer, Optional[Dict[str, Any]]]:
    return gflownet_init(conf, dataset)
