import torch
from torch import nn
from torch.distributions import Normal

from rsl_rl.modules.actor_critic import ActorCritic
from rsl_rl.networks import MLP
from .dreamwaq_actor import DreamWaqActor


class ActorCriticDreamWaq(ActorCritic):
    is_recurrent = False

    def __init__(
            self,
            num_actor_obs,
            num_critic_obs,
            num_actions,
            actor_hidden_dims: list[int] = (256, 256, 256),
            critic_hidden_dims: list[int] = (256, 256, 256),
            activation="elu",
            init_noise_std=1.0,
            noise_std_type: str = "scalar",
            num_latent=16,
            **kwargs,
    ):
        if kwargs:
            print(
                "ActorCritic.__init__ got unexpected arguments, which will be ignored: "
                + str([key for key in kwargs.keys()])
            )
        super().__init__(
            num_actor_obs,
            num_critic_obs,
            num_actions,
            actor_hidden_dims,
            critic_hidden_dims,
            activation,
            init_noise_std,
            noise_std_type
        )
        activation_name = activation

        # policy
        self.actor: DreamWaqActor = DreamWaqActor(
            num_actor_obs,
            num_actions,
            [128, 64],
            actor_hidden_dims,
            activation=activation_name,
            num_latent=num_latent
        )
        # value function
        self.critic: MLP = MLP(
            num_critic_obs,
            1,
            critic_hidden_dims,
            activation=activation_name,
        )
        self.predict_decoder: MLP = MLP(
            num_latent + 3,
            45 + 3,
            [64, 128]
        )

        print(f"Actor MLP: {self.actor}")
        print(f"Critic MLP: {self.critic}")
        print(f"Predict Decoder: {self.predict_decoder}")

        # Action noise
        self.noise_std_type = noise_std_type
        if self.noise_std_type == "scalar":
            self.std = nn.Parameter(init_noise_std * torch.ones(num_actions))
        elif self.noise_std_type == "log":
            self.log_std = nn.Parameter(torch.log(init_noise_std * torch.ones(num_actions)))
        else:
            raise ValueError(f"Unknown standard deviation type: {self.noise_std_type}. Should be 'scalar' or 'log'")

        # Action distribution (populated in update_distribution)
        self.distribution = None
        # disable args validation for speedup
        Normal.set_default_validate_args(False)
