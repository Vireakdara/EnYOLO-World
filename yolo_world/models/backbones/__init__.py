# Copyright (c) Tencent Inc. All rights reserved.
# YOLO Multi-Modal Backbone (Vision Language)
# Vision: YOLOv8 CSPDarknet
# Language: CLIP Text Encoder (12-layer transformer)
from .mm_backbone import (
    MultiModalYOLOBackbone,
    HuggingVisionBackbone,
    HuggingCLIPLanguageBackbone,
    HuggingALIGNLanguageBackboneWithPrompts,
    HuggingCLIPCocoOpLanguageBackbone,
    HuggingSBERTLanguageBackbone,
    HuggingALIGNLanguageBackbone,
    EnhancedTextCLIPBackbone,
    EnhancedTextCLIPBackboneV2,
    HuggingBLIP2LanguageBackbone,
    HuggingBEiT3LanguageBackbone,
    HuggingBeitImageBackbone,
    PseudoLanguageBackbone)

__all__ = [
    'MultiModalYOLOBackbone',
    'HuggingVisionBackbone',
    'HuggingCLIPLanguageBackbone',
    'HuggingBLIP2LanguageBackbone',
    'HuggingCLIPCocoOpLanguageBackbone',
    'HuggingALIGNLanguageBackboneWithPrompts',
    'EnhancedTextCLIPBackbone',
    'EnhancedTextCLIPBackboneV2',
    'HuggingSBERTLanguageBackbone',
    'HuggingALIGNLanguageBackbone',
    'HuggingBEiT3LanguageBackbone',
    'HuggingBeitImageBackbone',
    'PseudoLanguageBackbone'
]
