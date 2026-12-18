import torch
import torch.nn as nn

from rsl_rl.networks import MLP
from .encoder_actor import get_cur_obs


class DreamWaqActor(nn.Module):
    def __init__(
            self,
            num_actor_obs: int,
            num_actions: int,
            context_aided_estimator_hidden_dims: list[int],
            low_level_net_hidden_dims: list[int],
            activation: str = "elu",
            num_latent: int = 16,
            num_v: int = 3,
    ):
        super().__init__()

        mlp_input_dim_history = num_actor_obs - 3  # remove cmd_vel

        self.context_aided_estimator: MLP = MLP(
            mlp_input_dim_history,
            num_v + num_latent,
            context_aided_estimator_hidden_dims,
            activation
        )

        self.low_level_net: MLP = MLP(
            45 + num_v + num_latent,
            num_actions,
            low_level_net_hidden_dims,
            activation
        )

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        # v and latent_z
        tmp_latent = self.context_aided_estimator(obs[:, 3:])
        x = torch.cat([
            get_cur_obs(obs),
            tmp_latent.detach(),
        ], dim=-1)
        return self.low_level_net(x)
