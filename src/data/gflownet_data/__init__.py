import torch.utils.data as data
import torch
data_load_name = "gflownet"
def load_data(conf):
    return data.TensorDataset(torch.zeros(1))
