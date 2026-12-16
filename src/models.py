import torch
from torch import nn as nn
import torch.nn.functional as F
from torchvision.transforms import ColorJitter

from habitat import logger

from habitat_baselines.rl.ddppo.policy import resnet
from habitat_baselines.rl.ddppo.policy.running_mean_and_var import (
    RunningMeanAndVar,
)

from habitat_sim.utils.common import d3_40_colors_rgb

from habitat_baselines.rl.models.simple_cnn import SimpleCNN
from src import resnet as fast_resnet
from src.transforms import ResizeCenterCropper
from src.style_layout_comparator import StyleLayoutComparator
import clip
from torchvision import transforms
import PIL
from einops import rearrange
import numpy as np
import cv2

from pytorch_grad_cam import EigenCAM

from gluestick.models.two_view_pipeline import TwoViewPipeline
from gluestick import GLUESTICK_ROOT
from gluestick import batch_to_np, numpy_image_to_torch

VISUAL_SENSORS_UUID = [
    'rgb', 'depth', 'semantic', 'feature', 'imagegoal_sensor_v2', 'panoramic_rgb_sensor', 'queried_image_sensor', 'instance_imagegoal'
]

MOD_SEP = '/'

def make_resnet_encoder(make_backbone, n_input_channels, baseplanes, ngroups,
                        spatial_size=128, normalize_inputs=False,
                        after_compression_flat_size=2048, film_reduction=None, film_layers=None):
    modules = []
    if normalize_inputs:
        modules.append(RunningMeanAndVar(n_input_channels))

    if film_reduction != None:
        backbone = make_backbone(n_input_channels, baseplanes, ngroups, film_reduction, film_layers)
    else:
        backbone = make_backbone(n_input_channels, baseplanes, ngroups)
    modules.append(backbone)
    final_spatial = int(spatial_size * backbone.final_spatial_compress)
    num_compression_channels = int(
        round(after_compression_flat_size / (final_spatial ** 2))
    )
    compression = nn.Sequential(
        nn.Conv2d(
            backbone.final_channels,
            num_compression_channels,
            kernel_size=3,
            padding=1,
            bias=False,
        ),
        nn.GroupNorm(1, num_compression_channels),
        nn.ReLU(True),
    )
    modules.append(compression)
    output_shape = (
        num_compression_channels,
        final_spatial,
        final_spatial,
    )
    return nn.Sequential(*modules), output_shape


def make_simplecnn_encoder(n_input_channels, spatial_size=128,
                           normalize_inputs=False, output_size=2048):
    input_shape = (spatial_size, spatial_size, n_input_channels)
    output_shape = (output_size, 1, 1)
    modules = []
    if normalize_inputs:
        modules.append(RunningMeanAndVar(n_input_channels))

    backbone = SimpleCNN(input_shape, output_size, output_shape)
    modules.append(backbone)
    return nn.Sequential(*modules), output_shape


class VerificationScheduler(nn.Module):
    def __init__(self, input_dim=10):
        super().__init__()
        self.net = nn.Sequential(
            nn.Flatten(),
            nn.Linear(input_dim, 128),
            nn.ReLU(),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Linear(32, 1)
        )
    def forward(self, x): 
        return self.net(x)


class L2VNavEncoder(nn.Module):
    def __init__(
        self,
        observation_space,
        baseplanes=32,
        ngroups=32,
        spatial_size=128,
        backbone=None,
        normalize_visual_inputs=False,
        obs_transform=ResizeCenterCropper(size=(256, 256)),  # noqa: B008
        visual_encoder_embedding_size=512,
        visual_obs_inputs=['*'],
        visual_encoder_init=None,
        pretrained_module_dir='*',
        load_pretrained_module_weights=True,
        rgb_color_jitter=0.,
        tied_params=None,
        cam_visual=False,
        film_reduction='none',
        film_layers=[0,1,2,3],
        candidate_similarity_threshold=None,
        stochastic_verification_probability=0.5,
    ):
        super().__init__()

        self._geometry_mode = "auto"
        self.scheduler_threshold = 0.6
        self.candidate_similarity_threshold = (
            None
            if candidate_similarity_threshold is None
            else float(candidate_similarity_threshold)
        )
        self.stochastic_verification_probability = float(
            stochastic_verification_probability
        )
        if not 0.0 <= self.stochastic_verification_probability <= 1.0:
            raise ValueError(
                "stochastic_verification_probability must be in [0, 1]"
            )
        if candidate_similarity_threshold is not None and not (
            -1.0 <= float(candidate_similarity_threshold) <= 1.0
        ):
            raise ValueError(
                "candidate_similarity_threshold must be in [-1, 1]"
            )
        self._stochastic_route_cache = {}
        self.last_geometry_info = {}

        self.obs_transform = obs_transform
        self.cam_visual = cam_visual
        if self.obs_transform is not None and not backbone == "clip_feat":
            logger.info(f'use obs_transform: {type(self.obs_transform)}')
            observation_space = self.obs_transform.transform_observation_space(
                observation_space, trans_keys=VISUAL_SENSORS_UUID
            )
        self._n_input = {k: 0 for k in VISUAL_SENSORS_UUID}
        logger.info('observation_space kyes: {}'
                    .format(observation_space.spaces.keys()))
        logger.info('visual_obs_inputs: {}'.format(visual_obs_inputs))
        visual_uuid = VISUAL_SENSORS_UUID
        if ((visual_obs_inputs is not None) and (len(visual_obs_inputs) > 0) and (visual_obs_inputs[0] != '*')):
            if isinstance(visual_obs_inputs, list):
                visual_uuid = visual_obs_inputs
            else:
                visual_uuid = visual_obs_inputs.split(MOD_SEP)

        self._id2rgb = {k: False for k in VISUAL_SENSORS_UUID}
        self._colormap = torch.from_numpy(d3_40_colors_rgb)
        self._rgb_aug = None
        if "rgb" in visual_uuid or "imagegoal_sensor_v2" in visual_uuid and not backbone == "clip_feat":
            if rgb_color_jitter > 0:
                logger.info(f'use RGB color jitter= {rgb_color_jitter}')
                self._rgb_aug = ColorJitter(
                    brightness=rgb_color_jitter, contrast=rgb_color_jitter,
                    saturation=rgb_color_jitter, hue=rgb_color_jitter)

        num_input_channels = 0
        for v_uuid in visual_uuid:
            if v_uuid in observation_space.spaces:
                logger.info("{} observation_space: {}"
                            .format(v_uuid, observation_space.spaces[v_uuid]))
                
                if v_uuid == "semantic":
                    self._n_input[v_uuid] = 1
                elif v_uuid == "feature":
                    self._n_input[v_uuid] = observation_space.spaces[v_uuid].shape[0]

                if v_uuid == "rgb":
                    spatial_size = observation_space.spaces[v_uuid].shape[0]
                
                if v_uuid in [
                    "rgb", "imagegoal_sensor_v2", \
                        "queried_image_sensor", \
                        "instance_imagegoal",
                        "panoramic_rgb_sensor"]:
                    self._n_input[v_uuid] = \
                            observation_space.spaces[v_uuid].shape[2]

                self._n_ouput_concat = 1
                if v_uuid == "panoramic_rgb_sensor":
                    self._n_ouput_concat = observation_space.spaces[v_uuid].shape[-1]

                num_input_channels += self._n_input[v_uuid]

        
        self._backbone = backbone
        if backbone == "clip":
            device = "cuda" if torch.cuda.is_available() else "cpu"
            self.clip_model_encoder, _ = clip.load("RN50", device=device)
            self.clip_preprocessor = transforms.Compose([
                transforms.Resize(224, interpolation=PIL.Image.BICUBIC),
                transforms.Normalize((0.48145466, 0.4578275, 0.40821073), (0.26862954, 0.26130258, 0.27577711)),
            ])
            self.clip_model_encoder.eval()
            self.output_shape = 1024
        elif backbone == "clip_feat":
            self.output_shape = 1024
        else:    
            if not self.is_blind:
                if tied_params is not None:
                    logger.info('encoder is tied to goal params')
                    self.encoder = tied_params[0]
                    v_output_shape = tied_params[1]
                else:
                    if 'simple_cnn' in backbone:
                        self.encoder, v_output_shape = \
                            make_simplecnn_encoder(
                                num_input_channels,
                                spatial_size,
                                normalize_visual_inputs,
                                visual_encoder_embedding_size
                            )
                    else:
                        _film_reduction = None
                        _film_layers = None
                        if 'fast_resnet' in backbone:
                            restnet_type = backbone[len('fast_'):]
                            backbone_enc = getattr(fast_resnet, restnet_type)
                        elif 'resnet' in backbone:
                            backbone_enc = getattr(resnet, backbone)
                        else:
                            raise ValueError('unknown type of backbone {}'
                                            .format(backbone))

                        self.encoder, v_output_shape = \
                            make_resnet_encoder(
                                backbone_enc,
                                num_input_channels,
                                baseplanes,
                                ngroups,
                                spatial_size,
                                normalize_visual_inputs,
                                visual_encoder_embedding_size,
                                _film_reduction,
                                _film_layers,
                            )

                num_compression_channels = v_output_shape[0]
                final_spatial = v_output_shape[1]
                logger.info('early fuse encoder(type: {}, in: {}, out: {})'.format(
                    backbone,
                    (num_input_channels, spatial_size, spatial_size),
                    v_output_shape)
                )

                self.output_shape = (
                    num_compression_channels * self._n_ouput_concat,
                    final_spatial,
                    final_spatial,
                )
                self.v_output_shape = v_output_shape
                self.style_layout_comparator = StyleLayoutComparator(feature_dim=256)
                if torch.distributed.is_available() and torch.distributed.is_initialized():
                    current_device = torch.device('cuda', torch.distributed.get_rank())
                elif torch.cuda.is_available():
                    current_device = torch.device('cuda', torch.cuda.current_device())
                else:
                    current_device = torch.device('cpu')

                if load_pretrained_module_weights:
                    state_dict = torch.load(
                        pretrained_module_dir + 'style_layout_comparator.pth',
                        map_location=current_device,
                    )
                    self.style_layout_comparator.load_state_dict(state_dict)
                self.style_layout_comparator.to(current_device).eval()

                self.geometric_verifier_config = {
                    'name': 'two_view_pipeline',
                    'use_lines': True,
                    'extractor': {
                        'name': 'wireframe',
                        'sp_params': {'force_num_keypoints': False, 'max_num_keypoints': 400},
                        'wireframe_params': {'merge_points': True, 'merge_line_endpoints': True},
                        'max_n_lines': 100,
                    },
                    'matcher': {
                        'name': 'gluestick',
                        'weights': str(GLUESTICK_ROOT / 'resources' / 'weights' / 'checkpoint_GlueStick_MD.tar'),
                        'trainable': False,
                    }
                }
                
                self.geometric_verifier = TwoViewPipeline(self.geometric_verifier_config).to(current_device).eval()

                self.verification_scheduler = VerificationScheduler(input_dim=10)
                if load_pretrained_module_weights:
                    scheduler_ckpt_path = pretrained_module_dir + 'verification_scheduler.pth'
                    scheduler_state = torch.load(scheduler_ckpt_path, map_location=current_device)
                    scheduler_state_dict = { (k if k.startswith('net.') else f'net.{k}'): v for k, v in scheduler_state.items() }
                    self.verification_scheduler.load_state_dict(scheduler_state_dict)
                self.verification_scheduler.to(current_device).eval()


                self._scheduler_state_initialized = False              


    @property
    def is_blind(self):
        n_inputs = 0
        for v in self._n_input.values():
            n_inputs += v
        return n_inputs == 0

    def set_geometry_mode(self, mode):
        if mode not in {"auto", "stochastic"}:
            raise ValueError(
                f"unknown geometry mode {mode!r}; "
                "expected one of: auto, stochastic"
            )
        if mode == "stochastic" and self.candidate_similarity_threshold is None:
            raise ValueError(
                "candidate_similarity_threshold (η) must be set before "
                "using stochastic geometry routing"
            )
        self._geometry_mode = mode
        self.clear_geometry_route_cache()

    def clear_geometry_route_cache(self):
        self._stochastic_route_cache.clear()

    @staticmethod
    def _geometry_route_keys(x_o, x_g):
        paired_images = torch.cat([x_o, x_g], dim=1).detach()
        thumbnails = F.adaptive_avg_pool2d(paired_images, output_size=(16, 16))
        thumbnails = (
            thumbnails.clamp(0.0, 1.0)
            .mul(255.0)
            .round()
            .to(torch.uint8)
            .cpu()
        )
        return [item.numpy().tobytes() for item in thumbnails]

    def reset_geometry_state(self):
        """Reset temporal geometry state at an episode/branch boundary."""
        for name in (
            "scheduler_window",
            "scheduler_window_fill_counts",
        ):
            if hasattr(self, name):
                delattr(self, name)
        self.last_geometry_info = {}
        self.clear_geometry_route_cache()

    def layer_init(self):
        for layer in self.modules():
            if isinstance(layer, (nn.Conv2d, nn.Linear)):
                nn.init.kaiming_normal_(
                    layer.weight, nn.init.calculate_gain("relu")
                )
                if layer.bias is not None:
                    nn.init.constant_(layer.bias, val=0)

    def _rgb_augment(self, rgb_obs, seeds=None):
        rgb_3 = None
        if rgb_obs.size(1) == 3:
            rgb_3 = rgb_obs
        elif rgb_obs.size(1) == 4:
            rgb_3 = self._rgb_aug(rgb_obs[:, :3, :, :])
        else:
            raise NotImplementedError(
                f"{rgb_obs.size(1)} channles are detected, "
                f"only 3 or 4 is currently supported for rgb_aug")

        if seeds is None:
            rgb_3 = self._rgb_aug(rgb_3)
        else:
            assert rgb_3.shape[0] == seeds.shape[0]
            outputs = []
            for i in range(seeds.shape[0]):
                torch.manual_seed(seeds[i])
                outputs.append(self._rgb_aug(rgb_3[i]).unsqueeze(0))

            rgb_3 = torch.cat(outputs, dim=0)

        rgb_obs[:, :3, :, :] = rgb_3
        return rgb_obs

    def restore_128(self, t):
        """
        输入 5 维 [B, T, H, W, C]
        输出 5 维 [B, T, 128, 128, C]  （C 保持不变）
        """
        if t.dim() != 5:
            raise ValueError(f'expect 5-D input, got {t.dim()}-D')

        B, T, H, W, C = t.shape
        t = t[:, :, :126, :126, :]

        t = t.permute(0, 1, 4, 2, 3).flatten(0, 1)
        t = F.interpolate(t, size=(128, 128), mode='bilinear', align_corners=False)
        t = t.view(T, C, 128, 128)
        return t


    def forward(self, observations, episode_masks=None):
        if self.is_blind:
            return None
        
        elif getattr(self, "_backbone") == "clip":
            image_goal = observations['rgb'].permute(0, 3, 1, 2) / 255.0
            input = self.clip_preprocessor(image_goal)
            with torch.no_grad():
                target_encoding = self.clip_model_encoder.encode_image(input)
            x = target_encoding.type(torch.float32)
        
        elif getattr(self, "_backbone") == "clip_feat":
            x = observations['rgb'] 
            
        else:    
            seeds = None
            cnn_input = []
            for v_uuid in self._n_input.keys():
                if self._n_input[v_uuid] > 0:
                    v_observations = observations[v_uuid].float()

                    if v_uuid == "panoramic_rgb_sensor":
                        n_panoramic = v_observations.shape[-1]
                        v_observations = rearrange(v_observations, "b h w c n -> b h w (n c)")

                    if v_uuid in ["rgb", "imagegoal_sensor_v2", "panoramic_rgb_sensor", "instance_imagegoal"]:
                        v_observations = v_observations / 255.0

                    v_observations = v_observations.permute(0, 3, 1, 2)

                    if self.obs_transform:
                        v_observations = self.obs_transform(v_observations, seeds)

                    if v_uuid in ["rgb", "imagegoal_sensor_v2", "panoramic_rgb_sensor", "instance_imagegoal"] and self._rgb_aug is not None:
                        if v_uuid == "panoramic_rgb_sensor":
                            v_observations = rearrange(v_observations, "b (n c) h w -> b c h (n w)", n=n_panoramic)
                            v_observations = self._rgb_augment(v_observations, seeds)
                            v_observations = rearrange(v_observations, "b c h (n w) -> b c h w n", n=n_panoramic)
                        else:
                            v_observations = self._rgb_augment(v_observations, seeds)

                    cnn_input.append(v_observations)

            cnn_input = torch.cat(cnn_input, dim=1)
            
            def visualize_cam(input, layer, image):
                visual = []
                cam = EigenCAM(model=self.encoder, target_layers=[layer])
                for i,v in enumerate(cam(input)):
                    v = cv2.applyColorMap((v * 255).astype(np.uint8), cv2.COLORMAP_JET)
                    v = cv2.resize(v, image[i].shape[:2])
                    v = cv2.addWeighted(v, 0.5, image[i].cpu().numpy(), 0.5, 0)
                    visual.append(cv2.cvtColor(v, cv2.COLOR_BGR2RGB))
                    
                return np.stack(visual, axis=0)
            
            if self.cam_visual:
                l = self.encoder[1].stem[3]
                cam_visual_o = visualize_cam(cnn_input, l, observations['rgb'])
                l = self.encoder[1].stem[3]
                cam_visual_g = visualize_cam(cnn_input, l, observations['imagegoal_sensor_v2'])
                cam_visual = np.concatenate((cam_visual_g, cam_visual_o), axis=1)
                
            else:
                cam_visual = None

            x = self.encoder(cnn_input)
            x_o = cnn_input[:,:3,...]
            x_g = cnn_input[:,3:,...]

            with torch.no_grad():
                z_style_o, z_layout_o = self.style_layout_comparator(x_o)
                z_style_g, z_layout_g = self.style_layout_comparator(x_g)

                sim_style = F.cosine_similarity(z_style_o, z_style_g, dim=1)
                sim_layout = F.cosine_similarity(z_layout_o, z_layout_g, dim=1)

                score_style = sim_style.unsqueeze(1)
                score_layout = sim_layout.unsqueeze(1)


            batch_size = x_o.shape[0]
            device = x_o.device
            mode = self._geometry_mode
            route_keys = (
                self._geometry_route_keys(x_o, x_g)
                if mode == "stochastic"
                else None
            )
            scheduler_probs = [None] * batch_size
            scheduler_selected = [False] * batch_size
            verification_triggered = [False] * batch_size
            candidate_mask = torch.zeros(
                batch_size, dtype=torch.bool, device=device
            )
            activation_mask = torch.zeros(
                (batch_size, 1), dtype=x_o.dtype, device=device
            )
            fused_score = torch.zeros(
                (batch_size, 1), dtype=x_o.dtype, device=device
            )

            replaying_ppo_routes = mode == "stochastic" and self.training
            if replaying_ppo_routes:
                missing_routes = [
                    key for key in route_keys
                    if key not in self._stochastic_route_cache
                ]
                if missing_routes:
                    raise RuntimeError(
                        "Missing cached stochastic geometry routes during PPO "
                        "optimization. Keep the rollout and update observation "
                        "transforms deterministic."
                    )
                selected = torch.tensor(
                    [self._stochastic_route_cache[key] for key in route_keys],
                    dtype=torch.bool,
                    device=device,
                )
                candidate_mask = (
                    torch.maximum(score_style, score_layout).squeeze(1)
                    >= self.candidate_similarity_threshold
                )
                verification_triggered = [
                    bool(value) for value in selected.detach().cpu().tolist()
                ]
            else:
                if (
                    not hasattr(self, "scheduler_window")
                    or self.scheduler_window.shape[0] != batch_size
                    or self.scheduler_window.device != device
                ):
                    self.scheduler_window = torch.zeros(
                        batch_size, 5, 2, device=device
                    )
                    self.scheduler_window_fill_counts = torch.zeros(
                        batch_size, dtype=torch.long, device=device
                    )

                if episode_masks is not None:
                    episode_masks = episode_masks.reshape(-1).to(device=device)
                    if episode_masks.numel() != batch_size:
                        raise ValueError(
                            "episode_masks batch size does not match observations"
                        )
                    reset_rows = episode_masks <= 0
                    self.scheduler_window[reset_rows] = 0
                    self.scheduler_window_fill_counts[reset_rows] = 0

                curr_pair = torch.cat(
                    [score_style, score_layout], dim=1
                ).unsqueeze(1)
                self.scheduler_window = torch.cat(
                    [self.scheduler_window[:, 1:, :], curr_pair], dim=1
                ).detach()
                self.scheduler_window_fill_counts = torch.clamp(
                    self.scheduler_window_fill_counts + 1, max=5
                )

                ready = self.scheduler_window_fill_counts >= 5
                probs = torch.zeros(batch_size, dtype=x_o.dtype, device=device)
                if mode == "stochastic":
                    candidate_mask = (
                        torch.maximum(score_style, score_layout).squeeze(1)
                        >= self.candidate_similarity_threshold
                    )
                    random_draws = (
                        torch.rand_like(probs)
                        < self.stochastic_verification_probability
                    )
                    sampled_routes = ready & candidate_mask & random_draws

                    # Reuse a route for repeated observations in the same PPO
                    # rollout so action collection and policy updates agree.
                    selected_values = []
                    sampled_route_values = sampled_routes.detach().cpu().tolist()
                    for key, sampled in zip(route_keys, sampled_route_values):
                        if key not in self._stochastic_route_cache:
                            self._stochastic_route_cache[key] = bool(sampled)
                        selected_values.append(self._stochastic_route_cache[key])
                    selected = torch.tensor(
                        selected_values, dtype=torch.bool, device=device
                    )
                    verification_triggered = selected_values
                else:
                    if ready.any():
                        with torch.no_grad():
                            routing_probabilities = torch.sigmoid(
                                self.verification_scheduler(
                                    self.scheduler_window[ready]
                                )
                            ).reshape(-1)

                        probs[ready] = routing_probabilities
                    selected = ready & (probs > self.scheduler_threshold)
                    scheduler_probs = [
                        float(prob) for prob in probs.detach().cpu().tolist()
                    ]
                    scheduler_selected = [
                        bool(value) for value in selected.detach().cpu().tolist()
                    ]
                    verification_triggered = list(scheduler_selected)

            activation_mask = selected.to(dtype=x_o.dtype).unsqueeze(1)

            for i in torch.nonzero(
                selected, as_tuple=False
            ).flatten().tolist():
                with torch.no_grad():
                    fused_score[i : i + 1] = self.get_geometric_verification_score(
                        x_o[i : i + 1], x_g[i : i + 1]
                    )

            self.last_geometry_info = {
                "mode": mode,
                "scheduler_probability": scheduler_probs,
                "scheduler_selected": scheduler_selected,
                "verification_triggered": verification_triggered,
                "activation_mask": activation_mask.detach().flatten().cpu().tolist(),
                "candidate_mask": candidate_mask.detach().cpu().tolist(),
                "score_style": score_style.detach().flatten().cpu().tolist(),
                "score_layout": score_layout.detach().flatten().cpu().tolist(),
                "score_verification": fused_score.detach().flatten().cpu().tolist(),
            }
            
            return (
                x,
                cam_visual,
                score_style,
                score_layout,
                fused_score,
            )

    def get_geometric_verification_score(self, x_o, x_g):
        """
        升级版：基于基础矩阵 (F-Matrix) 几何校验的 GlueStick 评分
        x_o, x_g: [1, 3, 128, 128] Tensor
        """
        

        gray_o = (0.299 * x_o[0, 0] + 0.587 * x_o[0, 1] + 0.114 * x_o[0, 2]).cpu().numpy()
        gray_g = (0.299 * x_g[0, 0] + 0.587 * x_g[0, 1] + 0.114 * x_g[0, 2]).cpu().numpy()
        
        img0 = (gray_g * 255).astype(np.uint8)
        img1 = (gray_o * 255).astype(np.uint8)

        data = {
            'image0': numpy_image_to_torch(img0).to(x_o.device)[None],
            'image1': numpy_image_to_torch(img1).to(x_o.device)[None]
        }
        
        with torch.no_grad():
            pred = self.geometric_verifier(data)
            pred = batch_to_np(pred)

        m0 = pred["matches0"]
        valid_idx = m0 != -1
        kp0_raw = pred["keypoints0"][valid_idx]
        kp1_raw = pred["keypoints1"][m0[valid_idx]]
        
        num_inliers_p = 0
        F = None
        
        if len(kp0_raw) >= 8:
            F, p_mask = cv2.findFundamentalMat(kp1_raw, kp0_raw, cv2.FM_RANSAC, 1.0, 0.99)
            if p_mask is not None:
                num_inliers_p = np.sum(p_mask)

        num_inliers_l = 0
        l_m0 = pred["line_matches0"]
        ls0_raw = pred["lines0"][l_m0 != -1]
        ls1_raw = pred["lines1"][l_m0[l_m0 != -1]]

        if F is not None and len(ls0_raw) > 0:
            pts1_a = ls1_raw[:, 0, :].reshape(-1, 1, 2)
            pts1_b = ls1_raw[:, 1, :].reshape(-1, 1, 2)
            
            lines_a = cv2.computeCorrespondEpilines(pts1_a, 1, F).reshape(-1, 3)
            lines_b = cv2.computeCorrespondEpilines(pts1_b, 1, F).reshape(-1, 3)
            
            pts0_a = ls0_raw[:, 0, :]
            pts0_b = ls0_raw[:, 1, :]

            dist_a = np.abs(lines_a[:,0]*pts0_a[:,0] + lines_a[:,1]*pts0_a[:,1] + lines_a[:,2]) / \
                     np.sqrt(lines_a[:,0]**2 + lines_a[:,1]**2)
            dist_b = np.abs(lines_b[:,0]*pts0_b[:,0] + lines_b[:,1]*pts0_b[:,1] + lines_b[:,2]) / \
                     np.sqrt(lines_b[:,0]**2 + lines_b[:,1]**2)

            l_mask = (dist_a < 2.0) & (dist_b < 2.0)
            num_inliers_l = np.sum(l_mask)
        else:
            num_inliers_l = 0

        def sigmoid_np(x, mid, steep):
            return 1 / (1 + np.exp(-steep * (x - mid)))

        s_p = sigmoid_np(num_inliers_p, 150, 0.03)
        s_l = sigmoid_np(num_inliers_l, 45, 0.08)

        final_score = 0.5 * s_p + 0.5 * s_l
        
        return torch.tensor([[final_score]], device=x_o.device, dtype=torch.float32)
    

