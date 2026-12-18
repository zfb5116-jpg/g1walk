import torch
import torch.nn as nn

from rsl_rl.utils import resolve_nn_activation
from rsl_rl.networks import VAEEncoder, VAEDecoder


class VAECritic(nn.Module):
    def __init__(
            self,
            num_critic_obs,
            num_latent=32,
            critic_hidden_dims=(256, 256, 256),
            vae_encoder_hidden_dims=(256, 128),
            vae_decoder_hidden_dims=(128, 256),
            activation="elu",
    ):
        super().__init__()
        activation_name = activation
        mlp_input_dim = num_critic_obs
        activation = resolve_nn_activation(activation)

        critic_layers = [nn.Linear(mlp_input_dim, critic_hidden_dims[0]), activation]
        for layer_index in range(len(critic_hidden_dims)):
            if layer_index == len(critic_hidden_dims) - 1:
                critic_layers.append(nn.Linear(critic_hidden_dims[layer_index], 1))
            else:
                critic_layers.append(
                    nn.Linear(critic_hidden_dims[layer_index], critic_hidden_dims[layer_index + 1]))
                critic_layers.append(activation)

        self.critic = nn.Sequential(*critic_layers)
        self.critic_encoder = VAEEncoder(57, num_latent, vae_encoder_hidden_dims, activation_name)
        self.critic_decoder = VAEDecoder(57, num_latent, vae_decoder_hidden_dims, activation_name)

    def forward(self, x):
        return self.critic(x)
