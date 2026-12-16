from typing import (
    Dict,
    Iterable,
    Optional,
    Union,
    List,
    Tuple
)
import copy
import torch
import numpy as np
from gym import spaces
from torch import nn as nn
from torch.nn import functional as F
from habitat import logger
from habitat.config import Config
from habitat_baselines.rl.models.rnn_state_encoder import (
    build_rnn_state_encoder,
)
from habitat_baselines.rl.ppo.policy import NetPolicy, Net, Policy
from habitat_baselines.rl.ddppo.policy.running_mean_and_var import (
    RunningMeanAndVar,
)
from habitat_baselines.utils.common import get_num_actions
from habitat_baselines.common.baseline_registry import baseline_registry

from habitat.tasks.nav.instance_image_nav_task import (
    InstanceImageGoalSensor,
)
from src.sensor import (
    GibsonImageGoalFeatureSensor,
    ImageGoalSensorV2,
    QueriedImageSensor,
)
from src.transforms import (
    ResizeCenterCropper,
    ResizeRandomCropper,
)
from src.models import L2VNavEncoder


class Flatten(nn.Module):
    def forward(self, x):
        return torch.flatten(x, start_dim=1)


@baseline_registry.register_policy
class L2VNavPolicy(NetPolicy):
    def __init__(
        self,
        observation_space,
        action_space,
        hidden_size=512,
        num_recurrent_layers=2,
        rnn_type="GRU",
        resnet_baseplanes=32,
        backbone="resnet18",
        goal_backbone="clip",
        normalize_visual_inputs=False,
        obs_transform=ResizeCenterCropper(size=(256, 256)),  # noqa : B008
        force_blind_policy=False,
        visual_encoder_embedding_size=512,
        visual_obs_inputs=['*'],
        visual_encoder_init=None,
        pretrained_module_dir="*",
        load_pretrained_module_weights=True,
        candidate_similarity_threshold=None,
        stochastic_verification_probability=0.5,
        **kwargs
    ):
        super().__init__(
            L2VNavNet(
                observation_space=observation_space,
                action_space=action_space,
                hidden_size=hidden_size,
                num_recurrent_layers=num_recurrent_layers,
                rnn_type=rnn_type,
                backbone=backbone,
                goal_backbone=goal_backbone,
                resnet_baseplanes=resnet_baseplanes,
                normalize_visual_inputs=normalize_visual_inputs,
                obs_transform=obs_transform,
                force_blind_policy=force_blind_policy,
                visual_encoder_embedding_size=visual_encoder_embedding_size,
                visual_obs_inputs=visual_obs_inputs,
                visual_encoder_init=visual_encoder_init,
                pretrained_module_dir=pretrained_module_dir,
                load_pretrained_module_weights=load_pretrained_module_weights,
                candidate_similarity_threshold=candidate_similarity_threshold,
                stochastic_verification_probability=stochastic_verification_probability,
                **kwargs
            ),
            action_space,
        )

    def act(
        self,
        observations,
        rnn_hidden_states,
        prev_actions,
        masks,
        deterministic=False,
    ):

        features, rnn_hidden_states, _ = self.net(
            observations, rnn_hidden_states, prev_actions, masks
        )
        distribution = self.action_distribution(features)
        value = self.critic(features)

        if deterministic:
            action = distribution.mode()
        else:
            action = distribution.sample()

        action_log_probs = distribution.log_probs(action)

        return value, action, action_log_probs, rnn_hidden_states

    def reset_geometry_state(self):
        """Reset temporal geometry state at an episode/branch boundary."""
        self.net.reset_geometry_state()

    def set_geometry_mode(self, mode):
        self.net.set_geometry_mode(mode)

    def clear_geometry_route_cache(self):
        self.net.clear_geometry_route_cache()

    @property
    def geometry_info(self):
        return self.net.geometry_info

    @classmethod
    def from_config(
        cls,
        config: Config,
        observation_space: spaces.Dict,
        action_space,
        **kwargs,
    ):
        ppo_config = config.habitat_baselines.rl.ppo
        if ppo_config.random_crop:
            obs_transform = ResizeRandomCropper(
                size=(ppo_config.input_size, ppo_config.input_size))
        else:
            obs_transform = ResizeCenterCropper(
                size=(ppo_config.input_size, ppo_config.input_size))

        return cls(
            observation_space=observation_space,
            action_space=action_space,
            hidden_size=ppo_config.hidden_size,
            rnn_type=ppo_config.rnn_type,
            num_recurrent_layers=ppo_config.num_recurrent_layers,
            backbone=ppo_config.backbone,
            goal_backbone=ppo_config.goal_backbone,
            resnet_baseplanes=32,
            normalize_visual_inputs="rgb" in observation_space.spaces,
            obs_transform=obs_transform,
            force_blind_policy=False,
            visual_encoder_embedding_size=ppo_config.visual_encoder_embedding_size,
            visual_obs_inputs=ppo_config.visual_obs_inputs,
            visual_encoder_init=None,
            rgb_color_jitter=ppo_config.rgb_color_jitter,
            tie_inputs_and_goal_param=ppo_config.tie_inputs_and_goal_param,
            goal_embedding_size=ppo_config.goal_embedding_size,
            task_type_embed=ppo_config.task_type_embed,
            task_type_embed_size=ppo_config.task_type_embed_size,
            cam_visual=config.habitat_baselines.eval.cam_visual,
            film_reduction=ppo_config.film_reduction,
            film_layers=ppo_config.film_layers,
            pretrained_module_dir=ppo_config.pretrained_module_dir,
            load_pretrained_module_weights=ppo_config.load_pretrained_module_weights,
            candidate_similarity_threshold=getattr(
                ppo_config, "candidate_similarity_threshold", None
            ),
            stochastic_verification_probability=getattr(
                ppo_config, "stochastic_verification_probability", 0.5
            ),
        )


class L2VNavNet(Net):
    """Network which passes the input image through CNN and concatenates
    goal vector with CNN's output and passes that through RNN.
    """

    def __init__(
        self,
        observation_space,
        action_space,
        hidden_size,
        num_recurrent_layers,
        rnn_type,
        backbone,
        goal_backbone,
        resnet_baseplanes,
        normalize_visual_inputs,
        obs_transform=ResizeCenterCropper(size=(256, 256)),  # noqa: B008
        force_blind_policy=False,
        visual_encoder_embedding_size=512,
        visual_obs_inputs=['*'],
        visual_encoder_init=None,
        pretrained_module_dir="*",
        load_pretrained_module_weights=True,
        rgb_color_jitter=0.,
        candidate_similarity_threshold=None,
        stochastic_verification_probability=0.5,
        tie_inputs_and_goal_param=False,
        goal_embedding_size=128,
        cam_visual=False,
        film_reduction="none",
        film_layers=[0,1,2,3],
        **kwargs
    ):
        super().__init__()

        self.prev_action_embedding = nn.Embedding(action_space.n + 1, 32)
        self._n_prev_action = 32
        rnn_input_size = self._n_prev_action
        ObsEncoder = L2VNavEncoder

        logger.info('Type of observation encoder: {}'.format(ObsEncoder))
        tied_param = {}

        logger.info(f'Create goal encoder : {goal_backbone}')
        if GibsonImageGoalFeatureSensor.cls_uuid in observation_space.spaces:
            self._goal_sensor_uuid = GibsonImageGoalFeatureSensor.cls_uuid
        elif ImageGoalSensorV2.cls_uuid in observation_space.spaces:
            self._goal_sensor_uuid = ImageGoalSensorV2.cls_uuid
        elif QueriedImageSensor.cls_uuid in observation_space.spaces:
            self._goal_sensor_uuid = QueriedImageSensor.cls_uuid
        elif InstanceImageGoalSensor.cls_uuid in observation_space.spaces:
            self._goal_sensor_uuid = InstanceImageGoalSensor.cls_uuid
        else :
            raise ValueError(f"Wrong goal sensor")

        goal_observation_space = spaces.Dict(
            {"rgb": observation_space.spaces[self._goal_sensor_uuid]} if "feature" not in self._goal_sensor_uuid else {"feature": observation_space.spaces[self._goal_sensor_uuid]}
        )

        if goal_backbone != "none":
            self.goal_visual_encoder = ObsEncoder(
                goal_observation_space,
                baseplanes=resnet_baseplanes,
                ngroups=resnet_baseplanes // 2,
                backbone=backbone if goal_backbone == "tied" else goal_backbone,
                normalize_visual_inputs=normalize_visual_inputs,
                obs_transform=obs_transform,
                visual_encoder_embedding_size=visual_encoder_embedding_size,
                visual_obs_inputs=["rgb"] if "feature" not in self._goal_sensor_uuid else ['feature'],
                visual_encoder_init=visual_encoder_init,
                rgb_color_jitter=rgb_color_jitter,
            )

            if goal_backbone == "tied":
                logger.warning("Tied the goal encoder's parameters with visual encoder!")
                tied_param = {self.goal_visual_encoder.encoder, self.goal_visual_encoder.v_output_shape}
            else:
                tied_param = {}

            self.goal_visual_fc = nn.Sequential(
                Flatten(),
                nn.Linear(
                    np.prod(self.goal_visual_encoder.output_shape),
                    goal_embedding_size
                ),
                nn.ReLU(True),
            )

            rnn_input_size += goal_embedding_size
        else:
            self.goal_visual_encoder = None

        self._hidden_size = hidden_size

        logger.info('Create visual inputs encoder')
        visual_observation_space = copy.deepcopy(observation_space)
        if goal_backbone != "none":
            visual_observation_space.spaces.pop(self._goal_sensor_uuid)
        self.visual_encoder = ObsEncoder(
            visual_observation_space if not force_blind_policy else spaces.Dict({}),
            baseplanes=resnet_baseplanes,
            ngroups=resnet_baseplanes // 2,
            backbone=backbone,
            normalize_visual_inputs=normalize_visual_inputs,
            obs_transform=obs_transform,
            visual_encoder_embedding_size=visual_encoder_embedding_size,
            visual_obs_inputs=visual_obs_inputs,
            visual_encoder_init=visual_encoder_init,
            pretrained_module_dir=pretrained_module_dir,
            load_pretrained_module_weights=load_pretrained_module_weights,
            rgb_color_jitter=rgb_color_jitter,
            candidate_similarity_threshold=candidate_similarity_threshold,
            stochastic_verification_probability=stochastic_verification_probability,
            tied_params=tied_param if tie_inputs_and_goal_param else None,
            cam_visual=cam_visual,
            film_reduction=film_reduction,
            film_layers=film_layers,
        )

        if not self.visual_encoder.is_blind:
            self.visual_fc = nn.Sequential(
                Flatten(),
                nn.Linear(
                    np.prod(self.visual_encoder.output_shape), hidden_size
                ),
                nn.ReLU(True),
            )

            self.gray_fc = nn.Sequential(
                Flatten(),
                nn.Linear(
                    np.prod(self.visual_encoder.output_shape), hidden_size
                ),
                nn.ReLU(True),
            )

        self.state_encoder = build_rnn_state_encoder(
            (0 if self.is_blind else self._hidden_size) + 2 + 1 + rnn_input_size,
            self._hidden_size,
            rnn_type=rnn_type,
            num_layers=num_recurrent_layers,
        )

        self.train()

    @property
    def output_size(self):
        return self._hidden_size

    @property
    def is_blind(self):
        return self.visual_encoder.is_blind

    @property
    def perception_embedding_size(self):
        self._hidden_size

    @property
    def num_recurrent_layers(self):
        return self.state_encoder.num_recurrent_layers

    def reset_geometry_state(self):
        self.visual_encoder.reset_geometry_state()

    def set_geometry_mode(self, mode):
        self.visual_encoder.set_geometry_mode(mode)

    def clear_geometry_route_cache(self):
        self.visual_encoder.clear_geometry_route_cache()

    @property
    def geometry_info(self):
        return getattr(self.visual_encoder, "last_geometry_info", {})

    def _format_pose(self, pose):
        """
        Args:
            pose: (N, 4) Tensor containing x, y, heading, time
        """

        x, y, theta, time = torch.unbind(pose, dim=1)
        cos_theta, sin_theta = torch.cos(theta), torch.sin(theta)
        e_time = torch.exp(-time)
        formatted_pose = torch.stack([x, y, cos_theta, sin_theta, e_time], 1)

        return formatted_pose

    def forward(self, observations, rnn_hidden_states, prev_actions, masks, rnn_build_seq_info=None):
        x = []
        aux_loss_state = {}
        batch_size = prev_actions.shape[0]
        scalar_dtype = next(self.state_encoder.parameters()).dtype
        score_style = torch.zeros(
            (batch_size, 1), device=prev_actions.device, dtype=scalar_dtype
        )
        score_layout = torch.zeros_like(score_style)
        score_verification = torch.zeros_like(score_style)

        if not self.is_blind:
            if "visual_features" in observations:
                visual_feats = observations["visual_features"]
            else:
                (
                    visual_feats,
                    cam_visual,
                    score_style,
                    score_layout,
                    score_verification,
                ) = self.visual_encoder(observations, episode_masks=masks)
                if not isinstance(cam_visual, type(None)):
                    observations['cam_visual'] = cam_visual
                
            visual_feats = self.visual_fc(visual_feats)

            x.append(visual_feats)
        
        if self.goal_visual_encoder != None:
            goal_image = observations[self._goal_sensor_uuid]
            goal_output, _ = self.goal_visual_encoder({"rgb": goal_image})
            x.append(self.goal_visual_fc(goal_output))

        prev_actions = self.prev_action_embedding(
            ((prev_actions.float() + 1) * masks).long().squeeze(dim=-1)
        )
        x.append(prev_actions)

        x.append(score_style)
        x.append(score_layout)
        x.append(score_verification)

        x = torch.cat(x, dim=1)
        out, rnn_hidden_states = self.state_encoder(x, rnn_hidden_states, masks, rnn_build_seq_info) 
        aux_loss_state["rnn_output"] = out

        return out, rnn_hidden_states, aux_loss_state


