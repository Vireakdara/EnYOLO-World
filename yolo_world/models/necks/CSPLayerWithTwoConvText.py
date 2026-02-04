_base_ = ('/home/wrf/Dara/YOLO-World/third_party/mmyolo/configs/yolov8/yolov8_l_syncbn_fast_8xb16-500e_coco.py')
custom_imports = dict(imports=['yolo_world'], allow_failed_imports=False)

import torch 
from torch import Tensor
import torch.nn as nn
from typing import Optional, Sequence
from mmengine.model import BaseModule
from mmyolo.registry import MODELS
from mmcv.cnn import ConvModule, DepthwiseSeparableConvModule
from mmyolo.models.layers import (RepNCSPELAN4, SPPELAN, ADown, 
                     CBLinear, CBFuse, Concat, Conv, DFL)
from mmdet.utils import ConfigType, OptConfigType, OptMultiConfig
from mmdet.models.layers.csp_layer import \
    DarknetBottleneck as MMDET_DarknetBottleneck


# neck_embed_channels = [128, 256, 1024 // 2]
# text_channels = 512


@MODELS.register_module()
class DTIPABlock(nn.Module):
    def __init__(self,
                 in_channels: int,
                 out_channels: int,
                 guide_channels: int,
                 embed_channels: int,
                 num_heads: int,
                 num_blocks: int,
                 add_identity: bool = False,
                 norm_cfg: dict = None,
                 act_cfg: dict = None):
        super().__init__()
        norm_cfg = norm_cfg or dict(type='BN', momentum=0.03, eps=0.001)
        act_cfg = act_cfg or dict(type='SiLU', inplace=True)

        # text proj to embed_channels
        self._pool    = nn.AdaptiveAvgPool2d(1)
        self._flatten = nn.Flatten(1)
        self._linear  = nn.Linear(guide_channels, embed_channels)

        # visual conv
        self.visual_proj = ConvModule(
            in_channels, out_channels, 3, padding=1,
            norm_cfg=norm_cfg, act_cfg=act_cfg
        )

        # fusion prototypes
        D = embed_channels + out_channels
        self.prototype = nn.Parameter(torch.randn(64, D))

        # fusion MLP
        self.fusion = nn.Sequential(
            nn.Linear(D, 4 * D),
            nn.GELU(),
            nn.Linear(4 * D, 64),
            nn.Softmax(dim=-1)
        )

        # **fixed**: accept D channels, not 64
        self.out_conv = ConvModule(
            D, out_channels, 1,
            norm_cfg=norm_cfg, act_cfg=act_cfg
        )

    def forward(self, x: torch.Tensor, txt_feats: torch.Tensor) -> torch.Tensor:
        B, Cvis, H, W = x.shape

        # Text → (B, guide_channels)
        if txt_feats.ndim == 4:
            t = self._flatten(self._pool(txt_feats))
        elif txt_feats.ndim == 3:
            t = txt_feats.mean(1)
        elif txt_feats.ndim == 2:
            t = txt_feats
        else:
            raise ValueError(f"Unsupported txt_feats.dim()={txt_feats.ndim}")

        text = self._linear(t)  # (B, embed_channels)

        # Visual → (B, out_channels, H, W)
        visual = self.visual_proj(x)
        vf     = visual.flatten(2).permute(0, 2, 1)      # (B, N, out_c)
        tf     = text.unsqueeze(1).expand(-1, H*W, -1)   # (B, N, embed_c)

        cat       = torch.cat([tf, vf], dim=-1)         # (B, N, D)
        weights   = self.fusion(cat)                    # (B, N, 64)
        attended  = torch.einsum('bnp,pd->bnd', weights, self.prototype)  # (B, N, D)

        D = self.prototype.shape[1]
        attn_map = attended.permute(0, 2, 1).view(B, D, H, W)             # (B, D, H, W)
        out      = self.out_conv(attn_map) + visual                      # (B, out_c, H, W)
        return out



@MODELS.register_module()
class LearnableAlignBlock(nn.Module):
    """Cross-Attention fusion block for one PAN scale.

    Args:
        in_channels (int): Number of channels in the image feature map.
        out_channels (int): Desired number of output channels.
        guide_channels (int): Dimension of the projected query/key/value space.
        embed_channels (int): Dimensionality of the input text embeddings.
        num_heads (int): Number of attention heads.
    """
    def __init__(self,
                 in_channels: int,
                 out_channels: int,
                 guide_channels: int,
                 embed_channels: int,
                 num_heads: int,
                 **kwargs):
        super().__init__()
        # 1×1 conv to project image features into query space
        self.q_proj = ConvModule(
            in_channels,
            guide_channels,
            kernel_size=1,
            stride=1,
            padding=0,
            norm_cfg=dict(type='BN', momentum=0.03, eps=0.001),
            act_cfg=dict(type='SiLU', inplace=True),
        )

        # Linear layers to project text embeddings into key and value
        self.k = nn.Linear(embed_channels, guide_channels, bias=False)
        self.v = nn.Linear(embed_channels, guide_channels, bias=False)

        # Multi-head attention: queries from image, keys/values from text
        self.attn = nn.MultiheadAttention(
            embed_dim=guide_channels,
            num_heads=num_heads,
            batch_first=True
        )

        # 1×1 conv to project attention output back to image channels
        self.proj = ConvModule(
            guide_channels,
            out_channels,
            kernel_size=1,
            stride=1,
            padding=0,
            norm_cfg=dict(type='BN', momentum=0.03, eps=0.001),
            act_cfg=dict(type='SiLU', inplace=True),
        )

    def forward(self, img_feat: torch.Tensor, txt_feats: torch.Tensor) -> torch.Tensor:
        """
        Args:
            img_feat: Tensor of shape (B, C_in, H, W)
            txt_feats: Tensor of shape (B, L, D_txt)
        Returns:
            Tensor of shape (B, C_out, H, W)
        """
        B, C, H, W = img_feat.shape
        N = H * W

        # 1. Prepare queries from image
        #   q: (B, guide_channels, H, W)
        q = self.q_proj(img_feat)
        #   q: (B, N, guide_channels)
        q = q.flatten(2).transpose(1, 2)

        # 2. Prepare keys/values from text
        #   k, v: (B, L, guide_channels)
        k = self.k(txt_feats)
        v = self.v(txt_feats)

        # 3. Cross-attention
        #   attn_out: (B, N, guide_channels)
        attn_out, _ = self.attn(q, k, v)

        # 4. Project back to image space
        #   reshape to (B, guide_channels, H, W)
        attn_map = attn_out.transpose(1, 2).view(B, -1, H, W)
        #   final: (B, out_channels, H, W)
        proj_out = self.proj(attn_map)

        # 5. Residual merge
        return img_feat + proj_out


class GELANBlock(nn.Module):
    """Core GELAN block used in both backbone and neck"""
    
    def __init__(self,
                 in_channels: int,
                 out_channels: int,
                 expand_ratio: float = 0.5,
                 groups: int = 1,
                 num_blocks: int = 1,
                 norm_cfg: ConfigType = dict(type='BN', momentum=0.1, eps=1e-5),
                 act_cfg: ConfigType = dict(type='LeakyReLU', negative_slope=0.1)):
        super().__init__()
        
        mid_channels = int(out_channels * expand_ratio)
        self.blocks = nn.ModuleList()
        
        for _ in range(num_blocks):
            self.blocks.append(nn.Sequential(
                ConvModule(
                    in_channels,
                    mid_channels,
                    3,
                    padding=1,
                    groups=groups,
                    norm_cfg=norm_cfg,
                    act_cfg=act_cfg),
                ConvModule(
                    mid_channels,
                    out_channels,
                    3,
                    padding=1,
                    groups=groups,
                    norm_cfg=norm_cfg,
                    act_cfg=act_cfg)
            ))
            in_channels = out_channels  # For subsequent blocks

        self.shortcut = ConvModule(
            in_channels,
            out_channels,
            1,
            norm_cfg=norm_cfg,
            act_cfg=act_cfg) if in_channels != out_channels else nn.Identity()

    def forward(self, x: Tensor) -> Tensor:
        residual = self.shortcut(x)
        for block in self.blocks:
            x = block(x)
        return x + residual

class MultiHeadCrossAttention(nn.Module):
    """Text-Image Cross Attention"""
    
    def __init__(self, embed_dim, num_heads, guide_dim):
        super().__init__()
        self.attn = nn.MultiheadAttention(embed_dim, num_heads)
        self.query_proj = nn.Linear(guide_dim, embed_dim)
        
    def forward(self, img_feats, txt_feats):
        # img_feats: [B, C, H, W]
        # txt_feats: [B, L, D]
        b, c, h, w = img_feats.size()
        img_tokens = img_feats.view(b, c, -1).permute(2, 0, 1)  # [HW, B, C]
        txt_proj = self.query_proj(txt_feats).permute(1, 0, 2)  # [L, B, C]
        
        attn_out, _ = self.attn(txt_proj, img_tokens, img_tokens)

        return attn_out.permute(1, 2, 0).view(b, -1, h, w)



@MODELS.register_module()
class TextGELANFusionBlock(GELANBlock):
    """GELAN block with text feature fusion"""
    
    def __init__(self,
                 in_channels: int,
                 out_channels: int,
                 guide_channels: int,
                 embed_channels: int,
                 num_heads: int,
                 expand_ratio: float = 0.5,
                 num_blocks: int = 1,
                 groups: int = 1,
                 norm_cfg: ConfigType = dict(type='BN', momentum=0.1, eps=1e-5),
                 act_cfg: ConfigType = dict(type='LeakyReLU', negative_slope=0.1)):

        self.guide_channels = guide_channels
        self.embed_channels = embed_channels
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.norm_cfg = norm_cfg
        self.act_cfg = act_cfg
        self.num_heads = num_heads

        super().__init__(
            in_channels=in_channels,
            out_channels=out_channels,
            )
        
        # Text-image cross attention
        self.txt_attn = MultiHeadCrossAttention(
            embed_dim=embed_channels,
            num_heads=num_heads,
            guide_dim=guide_channels
        )
        
        # Channel alignment
        self.channel_align = ConvModule(
            self.out_channels * 2,
            self.out_channels,
            1,
            norm_cfg=self.norm_cfg,
            act_cfg=self.act_cfg
        )

        # Text feature alignment
        self.txt_align = nn.Sequential(
            nn.LayerNorm(guide_channels),
            nn.Linear(guide_channels, out_channels),  # Ensure output matches
            nn.GELU()
        )


    def forward(self, x: Tensor, txt_feats: Tensor) -> Tensor:
        # Process image features
        img_feats = super().forward(x)
        
        # Cross-modal attention
        attn_feats = self.txt_attn(img_feats, txt_feats)
        
        # Text feature projection
        txt_proj = self.txt_align(txt_feats.mean(dim=1))  # [B, out_channels]
        
        # Channel alignment
        return self.channel_align(
            torch.cat([
                attn_feats, 
                txt_proj.unsqueeze(-1).unsqueeze(-1).expand_as(attn_feats)
            ], dim=1)
        )

class RepNCSPELAN4WithCrossAttn(RepNCSPELAN4):
    """Enhanced RepNCSPELAN4 with cross-attention for text guidance"""
    
    def __init__(self, c1, c2, guide_channels, embed_channels, num_heads, **kwargs):
        super().__init__(c1, c2, **kwargs)
        self.cross_attn = nn.MultiheadAttention(
            embed_dim=embed_channels,
            num_heads=num_heads,
            kdim=guide_channels,
            vdim=guide_channels
        )
        self.text_proj = nn.Linear(guide_channels, embed_channels)
        self.img_proj = nn.Conv2d(c2, embed_channels, 1)
        self.norm = nn.LayerNorm(embed_channels)

    def forward_with_text(self, x, txt_feats):
        # Original forward
        x = super().forward(x)
        
        # Text-guided attention
        B, C, H, W = x.shape
        img_tokens = self.img_proj(x).view(B, -1, H*W).permute(2, 0, 1)  # [HW, B, D]
        txt_proj = self.text_proj(txt_feats).permute(1, 0, 2)  # [L, B, D]
        
        attn_out, _ = self.cross_attn(
            query=img_tokens,
            key=txt_proj,
            value=txt_proj
        )
        attn_out = self.norm(attn_out)
        
        # Residual connection
        return x + attn_out.permute(1, 2, 0).view(B, -1, H, W)

# Optional: A simple FiLM gating layer
class FiLMLayer(nn.Module):
    """Produce gamma, beta from text embeddings to modulate image features."""
    def __init__(self, txt_dim, num_channels):
        super().__init__()
        # Linear to produce (gamma, beta) for each channel
        self.film_gen = nn.Linear(txt_dim, 2 * num_channels, bias=True)

    def forward(self, feats: torch.Tensor, txt_emb: torch.Tensor) -> torch.Tensor:
        """
        feats: B x C x H x W
        txt_emb: B x txt_dim (pooled text embedding)
        """
        B, C, H, W = feats.shape
        film_params = self.film_gen(txt_emb)  # (B x 2*C)
        gamma, beta = film_params[:, :C], film_params[:, C:]
        gamma = gamma.view(B, C, 1, 1)
        beta = beta.view(B, C, 1, 1)
        return feats * (1 + gamma) + beta
    
class DarknetBottleneck(MMDET_DarknetBottleneck):
    """The basic bottleneck block used in Darknet.

    Each ResBlock consists of two ConvModules and the input is added to the
    final output. Each ConvModule is composed of Conv, BN, and LeakyReLU.
    The first convLayer has filter size of k1Xk1 and the second one has the
    filter size of k2Xk2.

    Note:
    This DarknetBottleneck is little different from MMDet's, we can
    change the kernel size and padding for each conv.

    Args:
        in_channels (int): The input channels of this Module.
        out_channels (int): The output channels of this Module.
        expansion (float): The kernel size for hidden channel.
            Defaults to 0.5.
        kernel_size (Sequence[int]): The kernel size of the convolution.
            Defaults to (1, 3).
        padding (Sequence[int]): The padding size of the convolution.
            Defaults to (0, 1).
        add_identity (bool): Whether to add identity to the out.
            Defaults to True
        use_depthwise (bool): Whether to use depthwise separable convolution.
            Defaults to False
        conv_cfg (dict): Config dict for convolution layer. Default: None,
            which means using conv2d.
        norm_cfg (dict): Config dict for normalization layer.
            Defaults to dict(type='BN').
        act_cfg (dict): Config dict for activation layer.
            Defaults to dict(type='Swish').
    """

    def __init__(self,
                 in_channels: int,
                 out_channels: int,
                 expansion: float = 0.5,
                 kernel_size: Sequence[int] = (1, 3),
                 padding: Sequence[int] = (0, 1),
                 add_identity: bool = True,
                 use_depthwise: bool = False,
                 conv_cfg: OptConfigType = None,
                 norm_cfg: ConfigType = dict(
                     type='BN', momentum=0.03, eps=0.001),
                 act_cfg: ConfigType = dict(type='SiLU', inplace=True),
                 init_cfg: OptMultiConfig = None) -> None:
        super().__init__(in_channels, out_channels, init_cfg=init_cfg)
        hidden_channels = int(out_channels * expansion)
        conv = DepthwiseSeparableConvModule if use_depthwise else ConvModule
        assert isinstance(kernel_size, Sequence) and len(kernel_size) == 2

        self.conv1 = ConvModule(
            in_channels,
            hidden_channels,
            kernel_size[0],
            padding=padding[0],
            conv_cfg=conv_cfg,
            norm_cfg=norm_cfg,
            act_cfg=act_cfg)
        self.conv2 = conv(
            hidden_channels,
            out_channels,
            kernel_size[1],
            stride=1,
            padding=padding[1],
            conv_cfg=conv_cfg,
            norm_cfg=norm_cfg,
            act_cfg=act_cfg)
        self.add_identity = \
            add_identity and in_channels == out_channels

@MODELS.register_module()
class CSPLayerWithTwoConvText(BaseModule):
    """CSP Layer with 2 convs + cross-attention + FiLM gating."""
    
    def __init__(self, in_channels: int, out_channels: int, expand_ratio: float = 0.5, 
                 mid_channels: int = 256,  # Explicit mid_channels control
                 num_blocks: int = 1, add_identity: bool = True, guide_channels: int = 256,
                 embed_channels: int = 512, num_heads: int = 8,  # 256//32=8 heads
                 num_fusion_stages: int = 1, use_film: bool = False, 
                 conv_cfg: Optional[dict] = None, 
                 norm_cfg: dict = dict(type='BN'), 
                 act_cfg: dict = dict(type='SiLU', inplace=True),
                 init_cfg: Optional[dict] = None):
        super().__init__(init_cfg=init_cfg)

        self.mid_channels = mid_channels
        self.guide_channels = guide_channels
        self.num_fusion_stages = num_fusion_stages
        self.use_film = use_film

        # Main 1x1 conv splits features
        self.main_conv = ConvModule(in_channels, 2 * self.mid_channels, 1,
                                   conv_cfg=conv_cfg, norm_cfg=norm_cfg, act_cfg=act_cfg)

        # Darknet bottlenecks
        self.blocks = nn.ModuleList([
            DarknetBottleneck(self.mid_channels, self.mid_channels, expansion=1,
                              kernel_size=(3, 3), padding=(1, 1), add_identity=add_identity)
            for _ in range(num_blocks)
        ])

        # Final conv after concatenation
        self.final_conv = ConvModule((2 + num_blocks) * self.mid_channels, out_channels, 1,
                                    conv_cfg=conv_cfg, norm_cfg=norm_cfg, act_cfg=act_cfg)

        # Text fusion modules
        self.img_proj = nn.Conv2d(self.mid_channels, self.guide_channels, kernel_size=1)
        self.txt_proj = nn.Linear(embed_channels, self.guide_channels)
        self.cross_attn = nn.MultiheadAttention(self.guide_channels, num_heads, batch_first=True)
        self.attn_proj = nn.Conv2d(self.guide_channels, self.mid_channels, kernel_size=1)
        
        if use_film:
            self.film = FiLMLayer(embed_channels, self.mid_channels)

    def forward(self, x: torch.Tensor, txt_feats: Optional[torch.Tensor] = None) -> torch.Tensor:
        x_main = self.main_conv(x)
        x_main = list(x_main.split((self.mid_channels, self.mid_channels), dim=1))

        if txt_feats is not None:
            # Reduce text features
            if txt_feats.dim() == 3:
                txt_emb = txt_feats.mean(dim=1)  # [B, 512]
            else:
                txt_emb = txt_feats  # [B, 512]
            
            # Project text embeddings
            # print("txt_emb shape :", txt_emb.shape)
            txt_proj = self.txt_proj(txt_emb)  # [B, 256]
            
            if self.use_film:
                x_main[1] = self.film(x_main[1], txt_emb)

            # Cross-attention fusion
            B, C, H, W = x_main[1].shape
            img_tokens = self.img_proj(x_main[1])  # [B, 256->512, H, W]
            img_tokens = img_tokens.flatten(2).transpose(1, 2)  # [B, H*W, 512]
            
            txt_proj = txt_proj.unsqueeze(1)  # [B, 1, 512]
            attn_out, _ = self.cross_attn(img_tokens, txt_proj, txt_proj)
            attn_out = attn_out.transpose(1, 2).view(B, self.guide_channels, H, W)
            attn_out = self.attn_proj(attn_out)  # [B, 256, H, W]
            
            x_main[1] = x_main[1] + attn_out  # Both 256 channels

        # Process through blocks
        for block in self.blocks:
            x_main.append(block(x_main[-1]))

        out = torch.cat(x_main, dim=1)
        return self.final_conv(out)
