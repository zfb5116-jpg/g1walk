import torch
import torch.nn as nn

from rsl_rl.utils import resolve_nn_activation


class VAEEncoder(nn.Module):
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
            if layer_index < len(hidden_dims) - 1:
                layers.append(nn.Linear(hidden_dims[layer_index], hidden_dims[layer_index + 1]))
                layers.append(activation)

        self.encoder = nn.Sequential(*layers)

        self.encoder_mu = nn.Linear(hidden_dims[-1], mlp_output_dim)
        self.encoder_log_var = nn.Linear(hidden_dims[-1], mlp_output_dim)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        encoded = self.encoder(x)
        mean = self.encoder_mu(encoded)
        log_var = torch.clip(self.encoder_log_var(encoded), min=-10, max=10)
        std = torch.exp(0.5 * log_var)
        eps = torch.randn_like(log_var)
        z = mean + std * eps
        return z, mean, log_var
