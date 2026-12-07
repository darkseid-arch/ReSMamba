"""Hierarchical STMamba encoder, RFM and multiscale SASA/DCPM decoder."""
from dataclasses import dataclass
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint
from .stmamba import STMamba, LayerNorm2d
from .refinement import RelationalRefinement
from .assembly import SemanticAssembly
from .connectivity import DirectionalConnectivity


@dataclass
class ModelConfig:
    in_channels: int = 3
    num_classes: int = 6
    widths: tuple = (64, 128, 256, 512)
    depths: tuple = (2, 2, 4, 2)
    decoder_dim: int = 64
    state_dim: int = 16
    window_size: int = 8
    patch_size: int = 4
    max_patches: int = 128
    kmeans_steps: int = 3
    backend: str = 'torch'
    checkpoint_blocks: bool = True
    mean: tuple = (0.485, 0.456, 0.406)
    std: tuple = (0.229, 0.224, 0.225)

    def __post_init__(self):
        if len(self.widths) != 4 or len(self.depths) != 4:
            raise ValueError('Four encoder widths/depths are required')
        if not 2 <= self.num_classes <= 16:
            raise ValueError('Semantic prototype assignment supports 2..16 classes')
        if min(*self.widths, *self.depths, self.decoder_dim, self.state_dim,
               self.window_size, self.patch_size, self.max_patches, self.kmeans_steps) < 1:
            raise ValueError('Model sizes and iteration counts must be positive')
        if self.backend not in ('torch', 'cuda'):
            raise ValueError('backend must be torch or cuda')
        if len(self.mean) != self.in_channels or len(self.std) != self.in_channels or min(self.std) <= 0:
            raise ValueError('mean/std must match in_channels; std must be positive')


class ReSMamba(nn.Module):
    def __init__(self, config=None):
        super().__init__()
        self.config = config if isinstance(config, ModelConfig) else ModelConfig(**(config or {}))
        cfg = self.config
        self.register_buffer('input_mean', torch.tensor(cfg.mean).view(1, -1, 1, 1))
        self.register_buffer('input_std', torch.tensor(cfg.std).view(1, -1, 1, 1))
        self.downsample, self.stages, self.remap = nn.ModuleList(), nn.ModuleList(), nn.ModuleList()
        previous = cfg.in_channels
        for index, (width, depth) in enumerate(zip(cfg.widths, cfg.depths)):
            stride = 4 if index == 0 else 2
            self.downsample.append(nn.Sequential(nn.Conv2d(previous, width, stride, stride), LayerNorm2d(width)))
            self.stages.append(nn.Sequential(*[STMamba(width, cfg.state_dim, cfg.window_size, cfg.backend) for _ in range(depth)]))
            self.remap.append(nn.Sequential(nn.Conv2d(width, cfg.decoder_dim, 1), nn.GELU(),
                                            nn.Conv2d(cfg.decoder_dim, cfg.decoder_dim, 1)))
            previous = width
        self.rfm = RelationalRefinement(cfg.patch_size)
        self.assembly = nn.ModuleList([SemanticAssembly(cfg.decoder_dim, cfg.num_classes, cfg.patch_size,
                                                        cfg.max_patches, cfg.kmeans_steps) for _ in range(4)])
        self.connectivity = nn.ModuleList([DirectionalConnectivity(cfg.decoder_dim, cfg.num_classes) for _ in range(4)])
        self.fuse = nn.ModuleList([nn.Conv2d(cfg.decoder_dim*2, cfg.decoder_dim, 1) for _ in range(3)])
        self.head = nn.Sequential(nn.Conv2d(cfg.num_classes*4, cfg.decoder_dim, 3, padding=1), nn.GELU(),
                                  nn.Conv2d(cfg.decoder_dim, cfg.num_classes, 1))
        self.apply(self._initialize)
        # Preserve stable selective timescale initialization after Xavier initialization.
        from .scan import SelectiveSSM
        for module in self.modules():
            if isinstance(module, SelectiveSSM):
                nn.init.constant_(module.delta_proj.bias, -3.)

    @staticmethod
    def _initialize(module):
        if isinstance(module, (nn.Conv1d, nn.Conv2d, nn.Linear)):
            nn.init.xavier_uniform_(module.weight)
            if module.bias is not None:
                nn.init.zeros_(module.bias)

    def forward(self, image):
        height, width = image.shape[-2:]
        image = (image - self.input_mean) / self.input_std
        image = F.pad(image, (0, (-width) % 32, 0, (-height) % 32))
        x, features = image, []
        for down, stage, remap in zip(self.downsample, self.stages, self.remap):
            x = down(x)
            for block in stage:
                x = checkpoint(block, x, use_reentrant=False) if self.training and self.config.checkpoint_blocks else block(x)
            features.append(remap(x))
        masked, _ = self.rfm(features)
        predictions, connections, decoded = [], [], None
        for index in range(3, -1, -1):
            current = features[index] + masked[index]
            if decoded is not None:
                previous = F.interpolate(decoded, size=current.shape[-2:], mode='bilinear', align_corners=False)
                current = self.fuse[index](torch.cat((current, previous), 1))
            decoded, semantic, _ = self.assembly[index](current)
            prediction, edge = self.connectivity[index](decoded, semantic)
            predictions.append(prediction)
            connections.append(edge)
        fine_size = features[0].shape[-2:]
        stack = torch.cat([F.interpolate(p, size=fine_size, mode='bilinear', align_corners=False) for p in predictions], 1)
        logits = F.interpolate(self.head(stack), size=image.shape[-2:], mode='bilinear', align_corners=False)
        return {'logits': logits[..., :height, :width], 'connectivity': connections,
                'stage_logits': predictions, 'padded_size': image.shape[-2:]}
