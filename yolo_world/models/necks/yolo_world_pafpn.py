# Copyright (c) Tencent Inc. All rights reserved.
import copy
from typing import List, Union

import torch
import torch.nn as nn
from torch import Tensor
from mmdet.utils import ConfigType, OptMultiConfig

from mmyolo.registry import MODELS
from mmyolo.models.utils import make_divisible, make_round
from mmyolo.models.necks.yolov8_pafpn import YOLOv8PAFPN
from .CSPLayerWithTwoConvText import DTIPABlock, CSPLayerWithTwoConvText
import torch.nn.functional as F


# @MODELS.register_module()
# class YOLOv9WorldPAFPN(YOLOv9GELANPAFPN):
# @MODELS.register_module()
# class YOLOWorldPAFPN(YOLOv8PAFPN):
#     """YOLOv9 PAFPN with text-image fusion for YOLO-World"""

#     def __init__(self,
#                  in_channels: List[int],
#                  out_channels: Union[List[int], int],
#                  guide_channels: int,
#                  embed_channels: List[int],
#                  num_heads: List[int],
#                  deepen_factor: float = 1,
#                  widen_factor: float = 1,
#                  num_csp_blocks: int = 3,  # Changed from num_csp_blocks
#                  freeze_all: bool = False,
#                  block_cfg: ConfigType = dict(type='TextGELANFusionBlock'),
#                  norm_cfg: ConfigType = dict(type='BN', momentum=0.1, eps=1e-5),
#                  act_cfg: ConfigType = dict(type='LeakyReLU', negative_slope=0.1),
#                  init_cfg: OptMultiConfig = None) -> None:
        
#         self.guide_channels = guide_channels
#         self.embed_channels = embed_channels
#         self.num_heads = num_heads
#         self.block_cfg = block_cfg
        
#         # Pass parameters to parent without num_csp_blocks
#         super().__init__(
#             in_channels=in_channels,
#             out_channels=out_channels,
#             deepen_factor=deepen_factor,
#             widen_factor=widen_factor,
#             num_csp_blocks=num_csp_blocks,  # New parameter name
#             norm_cfg=norm_cfg,
#             act_cfg=act_cfg,
#             init_cfg=init_cfg)

#     def build_top_down_layer(self, idx: int) -> nn.Module:
#         """Build text-fused top-down layer"""
#         block_cfg = copy.deepcopy(self.block_cfg)
#         block_cfg.update(
#             dict(
#                 in_channels=make_divisible(
#                     self.in_channels[idx-1] + self.in_channels[idx],
#                     self.widen_factor
#                 ),
#                 out_channels=make_divisible(self.out_channels[idx-1], self.widen_factor),
#                 guide_channels=self.guide_channels,
#                 embed_channels=make_divisible(self.embed_channels[idx-1], self.widen_factor),
#                 num_heads=self.num_heads[idx-1],
#                 expand_ratio=0.5,
#                 num_blocks=make_round(self.num_csp_blocks, self.deepen_factor),
#                 norm_cfg=self.norm_cfg,
#                 act_cfg=self.act_cfg
#             )
#         )
#         return MODELS.build(block_cfg)

#     def build_bottom_up_layer(self, idx: int) -> nn.Module:
#         """Build text-fused bottom-up layer"""
#         block_cfg = copy.deepcopy(self.block_cfg)
#         block_cfg.update(
#             dict(
#                 in_channels=make_divisible(
#                     self.out_channels[idx] + self.out_channels[idx+1],
#                     self.widen_factor
#                 ),
#                 out_channels=make_divisible(self.out_channels[idx+1], self.widen_factor),
#                 guide_channels=self.guide_channels,
#                 embed_channels=make_divisible(self.embed_channels[idx+1], self.widen_factor),
#                 num_heads=self.num_heads[idx+1],
#                 expand_ratio=0.5,
#                 num_blocks=make_round(self.num_csp_blocks, self.deepen_factor),
#                 norm_cfg=self.norm_cfg,
#                 act_cfg=self.act_cfg
#             )
#         )
#         return MODELS.build(block_cfg)

#     def forward(self, img_feats: List[Tensor], txt_feats: Tensor = None) -> tuple:
#         """Forward with text feature fusion"""
#         # Existing YOLOv9GELANPAFPN logic with text fusion
#         reduce_outs = [layer(feat) for layer, feat in zip(self.reduce_layers, img_feats)]
        
#         # Top-down path with text fusion
#         inner_outs = [reduce_outs[-1]]
#         for idx in reversed(range(len(self.top_down_layers))):
#             fused_feat = self.top_down_layers[idx](
#                 torch.cat([self.upsample_layers[idx](inner_outs[0]), reduce_outs[idx]], 1),
#                 txt_feats
#             )
#             inner_outs.insert(0, fused_feat)
        
#         # Bottom-up path with text fusion
#         outs = [inner_outs[0]]
#         for idx in range(len(self.bottom_up)):
#             fused_feat = self.bottom_up[idx](
#                 torch.cat([self.downsample_layers[idx](outs[-1]), inner_outs[idx+1]], 1),
#                 txt_feats
#             )
#             outs.append(fused_feat)
        
#         return tuple([self.out_layers[idx](feat) for idx, feat in enumerate(outs)])

# @MODELS.register_module()
# class YOLOWorldPAFPN(YOLOv8PAFPN):
#     print("+++++++++++ TESTING NEW YOLOWorldPAFPN ")
#     """Path Aggregation Network for YOLO-World, including text→image fusion.

#     This version modifies the default YOLOv8 PAFPN to:
#       1) Use a text-aware CSP block (e.g. CSPLayerWithTwoConvText).
#       2) Pass additional config (guide_channels, embed_channels, num_heads, etc.).
#       3) Optionally enable multi-stage cross-attn (num_fusion_stages) or FiLM gating (use_film).

#     Args:
#         in_channels (List[int]): Channels of backbone features (C3, C4, C5).
#         out_channels (List[int] or int): Channels after each PAN stage.
#         guide_channels (int): Dimension for image/text projections in cross-attn.
#         embed_channels (List[int]): Dimension of text embeddings per scale.
#         num_heads (List[int]): Number of attention heads per scale.
#         num_fusion_stages (int): How many times to run cross-attn in each CSP block.
#         use_film (bool): Whether to apply FiLM gating in each CSP block.
#         deepen_factor (float): YOLOv8 param for controlling depth.
#         widen_factor (float): YOLOv8 param for controlling width.
#         num_csp_blocks (int): Number of DarknetBottleneck blocks in each CSP layer.
#         freeze_all (bool): If True, freeze all parameters in this neck.
#         block_cfg (dict): Base config for the CSP block. We override 'type' and text params.
#         norm_cfg (dict): Normalization config (BN by default).
#         act_cfg (dict): Activation config (SiLU by default).
#         init_cfg: Initialization config.
#     """

#     def __init__(self,
#                  in_channels: List[int],
#                  out_channels: Union[List[int], int],
#                  guide_channels: int,
#                  embed_channels: List[int],
#                  num_heads: List[int],
#                  num_fusion_stages: int = 1,
#                  use_film: bool = True,
#                  deepen_factor: float = 1.0,
#                  widen_factor: float = 1.0,
#                  num_csp_blocks: int = 3,
#                  freeze_all: bool = False,
#                  block_cfg: dict = dict(type='CSPLayerWithTwoConvText'),
#                  norm_cfg: dict = dict(type='BN', momentum=0.03, eps=0.001),
#                  act_cfg: dict = dict(type='SiLU', inplace=True),
#                  init_cfg=None) -> None:

#         self.guide_channels = guide_channels
#         self.embed_channels = embed_channels
#         self.num_heads = num_heads
#         self.num_fusion_stages = num_fusion_stages
#         self.use_film = use_film
#         self.block_cfg = block_cfg

#         super().__init__(in_channels=in_channels,
#                          out_channels=out_channels,
#                          deepen_factor=deepen_factor,
#                          widen_factor=widen_factor,
#                          num_csp_blocks=num_csp_blocks,
#                          freeze_all=freeze_all,
#                          norm_cfg=norm_cfg,
#                          act_cfg=act_cfg,
#                          init_cfg=init_cfg)

#     def build_top_down_layer(self, idx: int) -> nn.Module:
#         """Build a top-down layer for the FPN path.

#         Args:
#             idx (int): Which layer index we’re building.

#         Returns:
#             nn.Module: The top-down CSP block with text fusion.
#         """
#         block_cfg = copy.deepcopy(self.block_cfg)
#         # Ensure we use the text-aware CSP class
#         block_cfg.update(dict(
#             type='CSPLayerWithTwoConvText',  # or whatever your text-based CSP is named
#             in_channels=make_divisible(self.in_channels[idx - 1] + self.in_channels[idx],
#                                        self.widen_factor),
#             out_channels=make_divisible(self.out_channels[idx - 1],
#                                         self.widen_factor),

#             guide_channels=self.guide_channels,
#             embed_channels=512,
#             num_heads=make_round(self.num_heads[idx - 1],
#                                       self.widen_factor),


#             num_blocks=make_round(self.num_csp_blocks,
#                                   self.deepen_factor),
#             num_fusion_stages=self.num_fusion_stages,
#             use_film=self.use_film,
#             add_identity=False,
#             norm_cfg=self.norm_cfg,
#             act_cfg=self.act_cfg
#         ))
#         return MODELS.build(block_cfg)

#     def build_bottom_up_layer(self, idx: int) -> nn.Module:
#         """Build a bottom-up layer for the PAN path.

#         Args:
#             idx (int): Which layer index we’re building.

#         Returns:
#             nn.Module: The bottom-up CSP block with text fusion.
#         """
#         block_cfg = copy.deepcopy(self.block_cfg)
#         # Same approach for bottom-up
#         block_cfg.update(dict(
#             type='CSPLayerWithTwoConvText',
#             in_channels=make_divisible(self.out_channels[idx] + self.out_channels[idx + 1],
#                                        self.widen_factor),
#             out_channels=make_divisible(self.out_channels[idx + 1],
#                                         self.widen_factor),
#             embed_channels=512,
#             guide_channels=self.guide_channels,

#             num_heads=make_round(self.num_heads[idx + 1],
#                                       self.widen_factor),

#             num_blocks=make_round(self.num_csp_blocks,
#                                   self.deepen_factor),
#             num_fusion_stages=self.num_fusion_stages,
#             use_film=self.use_film,
#             add_identity=False,
#             norm_cfg=self.norm_cfg,
#             act_cfg=self.act_cfg
#         ))
#         return MODELS.build(block_cfg)

#     def forward(self, img_feats: List[torch.Tensor], txt_feats: torch.Tensor = None) -> tuple:
#         """Forward pass with text embeddings.

#         Args:
#             img_feats (List[Tensor]): List of feature maps from backbone (C3, C4, C5).
#             txt_feats (Tensor, optional): Text embeddings, shape [B, L, D] or [B, D].
#                                           Defaults to None.

#         Returns:
#             tuple: multi-scale output feature maps from the final PAN layers.
#         """
#         assert len(img_feats) == len(self.in_channels)
#         # 1. Reduce layers
#         reduce_outs = []
#         for idx in range(len(self.in_channels)):
#             reduce_outs.append(self.reduce_layers[idx](img_feats[idx]))

#         # 2. Top-Down path
#         inner_outs = [reduce_outs[-1]]
#         for idx in range(len(self.in_channels) - 1, 0, -1):
#             feat_high = inner_outs[0]
#             feat_low = reduce_outs[idx - 1]
#             upsample_feat = self.upsample_layers[len(self.in_channels) - 1 - idx](feat_high)

#             if self.upsample_feats_cat_first:
#                 top_down_layer_inputs = torch.cat([upsample_feat, feat_low], dim=1)
#             else:
#                 top_down_layer_inputs = torch.cat([feat_low, upsample_feat], dim=1)

#             # pass text feats to the CSP block
#             inner_out = self.top_down_layers[len(self.in_channels) - 1 - idx](
#                 top_down_layer_inputs, txt_feats
#             )
#             inner_outs.insert(0, inner_out)

#         # 3. Bottom-Up path
#         outs = [inner_outs[0]]
#         for idx in range(len(self.in_channels) - 1):
#             feat_low = outs[-1]
#             feat_high = inner_outs[idx + 1]
#             downsample_feat = self.downsample_layers[idx](feat_low)

#             out = self.bottom_up_layers[idx](
#                 torch.cat([downsample_feat, feat_high], dim=1),
#                 txt_feats
#             )
#             outs.append(out)

#         # 4. Out Layers
#         results = []
#         for idx in range(len(self.in_channels)):
#             results.append(self.out_layers[idx](outs[idx]))

#         return tuple(results)

# @MODELS.register_module()
# class YOLOWorldPAFPN(YOLOv8PAFPN):
#     """Original structure with DTIPA blocks"""
#     def __init__(self,
#                  in_channels: List[int],
#                  out_channels: Union[List[int], int],
#                  guide_channels: int,
#                  embed_channels: List[int],
#                  num_heads: List[int],
#                  deepen_factor: float = 1.0,
#                  widen_factor: float = 1.0,
#                  num_csp_blocks: int = 3,
#                  freeze_all: bool = False,
#                  block_cfg: ConfigType = dict(type='DTIPABlock'),  # Changed default
#                  norm_cfg: ConfigType = dict(type='BN',
#                                              momentum=0.03,
#                                              eps=0.001),
#                  act_cfg: ConfigType = dict(type='SiLU', inplace=True),
#                  init_cfg: OptMultiConfig = None) -> None:

#         # Original initialization
#         self.num_csp_blocks = num_csp_blocks
#         self.guide_channels = guide_channels
#         self.embed_channels = embed_channels
#         self.num_heads = num_heads
#         self.block_cfg = block_cfg
#         super().__init__(in_channels=in_channels,
#                          out_channels=out_channels,
#                          deepen_factor=deepen_factor,
#                          widen_factor=widen_factor,
#                          num_csp_blocks=num_csp_blocks,
#                          freeze_all=freeze_all,
#                          norm_cfg=norm_cfg,
#                          act_cfg=act_cfg,
#                          init_cfg=init_cfg)

#     def build_top_down_layer(self, idx: int) -> nn.Module:
#         """Modified to use DTIPABlock with original parameters"""
#         block_cfg = copy.deepcopy(self.block_cfg)
#         block_cfg.update(
#             dict(in_channels=make_divisible(
#                 (self.in_channels[idx - 1] + self.in_channels[idx]),
#                 self.widen_factor),
#                  out_channels=make_divisible(self.out_channels[idx - 1],
#                                              self.widen_factor),
#                  guide_channels=self.guide_channels,
#                  embed_channels=make_round(self.embed_channels[idx - 1],
#                                            self.widen_factor),
#                  num_heads=make_round(self.num_heads[idx - 1],
#                                       self.widen_factor),
#                  num_blocks=make_round(self.num_csp_blocks,
#                                        self.deepen_factor),
#                  add_identity=False,
#                  norm_cfg=self.norm_cfg,
#                  act_cfg=self.act_cfg))
#         return MODELS.build(block_cfg)

#     def build_bottom_up_layer(self, idx: int) -> nn.Module:
#         """Modified to use DTIPABlock with original parameters"""
#         block_cfg = copy.deepcopy(self.block_cfg)
#         block_cfg.update(
#             dict(in_channels=make_divisible(
#                 (self.out_channels[idx] + self.out_channels[idx + 1]),
#                 self.widen_factor),
#                  out_channels=make_divisible(self.out_channels[idx + 1],
#                                              self.widen_factor),
#                  guide_channels=self.guide_channels,
#                  embed_channels=make_round(self.embed_channels[idx + 1],
#                                            self.widen_factor),
#                  num_heads=make_round(self.num_heads[idx + 1],
#                                       self.widen_factor),
#                  num_blocks=make_round(self.num_csp_blocks,
#                                        self.deepen_factor),
#                  add_identity=False,
#                  norm_cfg=self.norm_cfg,
#                  act_cfg=self.act_cfg))
#         return MODELS.build(block_cfg)

#     # Original forward() unchanged
#     def forward(self, img_feats: List[Tensor], txt_feats: Tensor = None) -> tuple:
#         assert len(img_feats) == len(self.in_channels)
#         reduce_outs = [layer(feat) for layer, feat in zip(self.reduce_layers, img_feats)]

#         inner_outs = [reduce_outs[-1]]
#         for idx in range(len(self.in_channels) - 1, 0, -1):
#             feat_high = inner_outs[0]
#             feat_low = reduce_outs[idx - 1]
#             upsample_feat = self.upsample_layers[len(self.in_channels) - 1 - idx](feat_high)
            
#             if self.upsample_feats_cat_first:
#                 top_down_input = torch.cat([upsample_feat, feat_low], 1)
#             else:
#                 top_down_input = torch.cat([feat_low, upsample_feat], 1)
                
#             inner_out = self.top_down_layers[len(self.in_channels) - 1 - idx](top_down_input, txt_feats)
#             inner_outs.insert(0, inner_out)

#         outs = [inner_outs[0]]
#         for idx in range(len(self.in_channels) - 1):
#             feat_low = outs[-1]
#             feat_high = inner_outs[idx + 1]
#             downsample_feat = self.downsample_layers[idx](feat_low)
#             out = self.bottom_up_layers[idx](torch.cat([downsample_feat, feat_high], 1), txt_feats)
#             outs.append(out)

#         return tuple([layer(feat) for layer, feat in zip(self.out_layers, outs)])



# # This is the original
@MODELS.register_module()
class YOLOWorldPAFPN(YOLOv8PAFPN):
    """Path Aggregation Network used in YOLO World
    Following YOLOv8 PAFPN, including text to image fusion
    """
    def __init__(self,
                 in_channels: List[int],
                 out_channels: Union[List[int], int],
                 guide_channels: int,
                 embed_channels: List[int],
                 num_heads: List[int],
                 deepen_factor: float = 1.0,
                 widen_factor: float = 1.0,
                 num_csp_blocks: int = 3,
                 freeze_all: bool = False,
                 block_cfg: ConfigType = dict(type='CSPLayerWithTwoConv'),
                 norm_cfg: ConfigType = dict(type='BN',
                                             momentum=0.03,
                                             eps=0.001),
                 act_cfg: ConfigType = dict(type='SiLU', inplace=True),
                 init_cfg: OptMultiConfig = None) -> None:

        self.num_csp_blocks = num_csp_blocks  # Add this line
        self.guide_channels = guide_channels
        self.embed_channels = embed_channels
        self.num_heads = num_heads
        self.block_cfg = block_cfg
        super().__init__(in_channels=in_channels,
                         out_channels=out_channels,
                         deepen_factor=deepen_factor,
                         widen_factor=widen_factor,
                         num_csp_blocks=num_csp_blocks,
                         freeze_all=freeze_all,
                         norm_cfg=norm_cfg,
                         act_cfg=act_cfg,
                         init_cfg=init_cfg)
        
    

    def build_top_down_layer(self, idx: int) -> nn.Module:
        """build top down layer.

        Args:
            idx (int): layer idx.

        Returns:
            nn.Module: The top down layer.
        """
        block_cfg = copy.deepcopy(self.block_cfg)
        block_cfg.update(
            dict(in_channels=make_divisible(
                (self.in_channels[idx - 1] + self.in_channels[idx]),
                self.widen_factor),
                 out_channels=make_divisible(self.out_channels[idx - 1],
                                             self.widen_factor),
                 guide_channels=self.guide_channels,
                 embed_channels=make_round(self.embed_channels[idx - 1],
                                           self.widen_factor),
                 num_heads=make_round(self.num_heads[idx - 1],
                                      self.widen_factor),
                 num_blocks=make_round(self.num_csp_blocks,
                                       self.deepen_factor),
                 add_identity=False,
                 norm_cfg=self.norm_cfg,
                 act_cfg=self.act_cfg))
        return MODELS.build(block_cfg)

    def build_bottom_up_layer(self, idx: int) -> nn.Module:
        """build bottom up layer.

        Args:
            idx (int): layer idx.

        Returns:
            nn.Module: The bottom up layer.
        """
        block_cfg = copy.deepcopy(self.block_cfg)
        block_cfg.update(
            dict(in_channels=make_divisible(
                (self.out_channels[idx] + self.out_channels[idx + 1]),
                self.widen_factor),
                 out_channels=make_divisible(self.out_channels[idx + 1],
                                             self.widen_factor),
                 guide_channels=self.guide_channels,
                 embed_channels=make_round(self.embed_channels[idx + 1],
                                           self.widen_factor),
                 num_heads=make_round(self.num_heads[idx + 1],
                                      self.widen_factor),
                 num_blocks=make_round(self.num_csp_blocks,
                                       self.deepen_factor),
                 add_identity=False,
                 norm_cfg=self.norm_cfg,
                 act_cfg=self.act_cfg))
        return MODELS.build(block_cfg)

    def forward(self, img_feats: List[Tensor], txt_feats: Tensor = None) -> tuple:
        """Forward function.
        including multi-level image features, text features: BxLxD
        """
        assert len(img_feats) == len(self.in_channels)
        # reduce layers
        reduce_outs = []
        for idx in range(len(self.in_channels)):
            reduce_outs.append(self.reduce_layers[idx](img_feats[idx]))


        inner_outs = [reduce_outs[-1]]
        for idx in range(len(self.in_channels) - 1, 0, -1):
            feat_high = inner_outs[0]
            feat_low = reduce_outs[idx - 1]
            upsample_feat = self.upsample_layers[len(self.in_channels) - 1 -
                                                 idx](feat_high)


            if self.upsample_feats_cat_first:
                top_down_layer_inputs = torch.cat([upsample_feat, feat_low], 1)
            else:
                top_down_layer_inputs = torch.cat([feat_low, upsample_feat], 1)
            inner_out = self.top_down_layers[len(self.in_channels) - 1 - idx](
                top_down_layer_inputs, txt_feats)
            inner_outs.insert(0, inner_out)

        # bottom-up path
        outs = [inner_outs[0]]
        for idx in range(len(self.in_channels) - 1):
            feat_low = outs[-1]
            feat_high = inner_outs[idx + 1]
            downsample_feat = self.downsample_layers[idx](feat_low)
            out = self.bottom_up_layers[idx](torch.cat(
                [downsample_feat, feat_high], 1), txt_feats)
            outs.append(out)

        # out_layers
        results = []
        for idx in range(len(self.in_channels)):
            results.append(self.out_layers[idx](outs[idx]))

        return tuple(results)


@MODELS.register_module()
class YOLOWorldDualPAFPN(YOLOWorldPAFPN):
    """Path Aggregation Network used in YOLO World v8."""
    def __init__(self,
                 in_channels: List[int],
                 out_channels: Union[List[int], int],
                 guide_channels: int,
                 embed_channels: List[int],
                 num_heads: List[int],
                 deepen_factor: float = 1.0,
                 widen_factor: float = 1.0,
                 num_csp_blocks: int = 3,
                 freeze_all: bool = False,
                 text_enhancder: ConfigType = dict(
                     type='ImagePoolingAttentionModule',
                     embed_channels=256,
                     num_heads=8,
                     pool_size=3),
                 block_cfg: ConfigType = dict(type='CSPLayerWithTwoConv'),
                 norm_cfg: ConfigType = dict(type='BN',
                                             momentum=0.03,
                                             eps=0.001),
                 act_cfg: ConfigType = dict(type='SiLU', inplace=True),
                 init_cfg: OptMultiConfig = None) -> None:
        super().__init__(in_channels=in_channels,
                         out_channels=out_channels,
                         guide_channels=guide_channels,
                         embed_channels=embed_channels,
                         num_heads=num_heads,
                         deepen_factor=deepen_factor,
                         widen_factor=widen_factor,
                         num_csp_blocks=num_csp_blocks,
                         freeze_all=freeze_all,
                         block_cfg=block_cfg,
                         norm_cfg=norm_cfg,
                         act_cfg=act_cfg,
                         init_cfg=init_cfg)

        text_enhancder.update(
            dict(
                image_channels=[int(x * widen_factor) for x in out_channels],
                text_channels=guide_channels,
                num_feats=len(out_channels),
            ))
        print(text_enhancder)
        self.text_enhancer = MODELS.build(text_enhancder)

    def forward(self, img_feats: List[Tensor], txt_feats: Tensor) -> tuple:
        """Forward function."""
        assert len(img_feats) == len(self.in_channels)
        # reduce layers
        reduce_outs = []
        for idx in range(len(self.in_channels)):
            reduce_outs.append(self.reduce_layers[idx](img_feats[idx]))

        # top-down path
        inner_outs = [reduce_outs[-1]]
        for idx in range(len(self.in_channels) - 1, 0, -1):
            feat_high = inner_outs[0]
            feat_low = reduce_outs[idx - 1]
            upsample_feat = self.upsample_layers[len(self.in_channels) - 1 -
                                                 idx](feat_high)
            if self.upsample_feats_cat_first:
                top_down_layer_inputs = torch.cat([upsample_feat, feat_low], 1)
            else:
                top_down_layer_inputs = torch.cat([feat_low, upsample_feat], 1)
            inner_out = self.top_down_layers[len(self.in_channels) - 1 - idx](
                top_down_layer_inputs, txt_feats)
            inner_outs.insert(0, inner_out)

        txt_feats = self.text_enhancer(txt_feats, inner_outs)
        # bottom-up path
        outs = [inner_outs[0]]
        for idx in range(len(self.in_channels) - 1):
            feat_low = outs[-1]
            feat_high = inner_outs[idx + 1]
            downsample_feat = self.downsample_layers[idx](feat_low)
            out = self.bottom_up_layers[idx](torch.cat(
                [downsample_feat, feat_high], 1), txt_feats)
            outs.append(out)

        # out_layers
        results = []
        for idx in range(len(self.in_channels)):
            results.append(self.out_layers[idx](outs[idx]))

        return tuple(results)
