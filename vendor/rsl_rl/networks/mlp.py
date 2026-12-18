import torch.nn as nn

from rsl_rl.utils import resolve_nn_activation


class MLP(nn.Module):
    def __init__(self,
                 mlp_input_dim: int,
                 mlp_output_dim: int,
                 hidden_dims: list[int],
                 activation: str = "elu",
                 ):
        super().__init__()
        activation = resolve_nn_activation(activation)
        layers = [nn.Linear(mlp_input_dim, hidden_dims[0]), activation]
        for layer_index in range(len(hidden_dims)):
            if layer_index == len(hidden_dims) - 1:
                layers.append(nn.Linear(hidden_dims[layer_index], mlp_output_dim))
            else:
                layers.append(nn.Linear(hidden_dims[layer_index], hidden_dims[layer_index + 1]))
                layers.append(activation)
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)
