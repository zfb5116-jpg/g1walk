import torch
import torch.nn as nn

from rsl_rl.utils import resolve_nn_activation


class AutoEncoder(nn.Module):
    def __init__(
            self,
            num_obs,
            num_latent=32,
            hidden_dims=(256, 128),
            activation="elu",
    ):
        super().__init__()
        mlp_input_dim = num_obs
        mlp_output_dim = num_latent
        activation = resolve_nn_activation(activation)

        layers = [nn.Linear(mlp_input_dim, hidden_dims[0]), activation]
        for layer_index in range(len(hidden_dims)):
            if layer_index == len(hidden_dims) - 1:
                layers.append(nn.Linear(hidden_dims[layer_index], mlp_output_dim))
            else:
                layers.append(nn.Linear(hidden_dims[layer_index], hidden_dims[layer_index + 1]))
                layers.append(activation)

        self.encoder = nn.Sequential(*layers)

    def forward(self, obs: torch.Tensor) -> tuple[None, torch.Tensor, None]:
        return None, self.encoder(obs), None
