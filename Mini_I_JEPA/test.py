import torch

from pacth_embed import PatchEmbed
from mask_generator import MaskGenerator


patch_embed = PatchEmbed()
mask_generator = MaskGenerator()

x = torch.randn(4, 3, 96, 96)

tokens = patch_embed(x)

context_idx, target_idx = mask_generator()

context_tokens = tokens[:, context_idx, :]
target_tokens = tokens[:, target_idx, :]

print("All tokens     :", tokens.shape)
print("Context tokens :", context_tokens.shape)
print("Target tokens  :", target_tokens.shape)