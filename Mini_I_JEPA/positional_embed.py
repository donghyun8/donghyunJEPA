import torch
import torch.nn as nn

class PositionalEmbedding(nn.Module):
    def __init__(
            self,
            num_patches=144,
            embed_dim=256,
    ):

        super().__init__()

        self.pos_embed = nn.Parameter(
            torch.zeros(1, num_patches, embed_dim)
        )

        nn.init.trunc_normal_(
            self.pos_embed,
            std=0.02
        )

    def forward(self, x):
        return x + self.pos_embed


if __name__ == "__main__":
    pos_embed = PositionalEmbedding()

    x = torch.randn(4, 144, 256)
    y = pos_embed(x)

    print("Input :", x.shape)
    print("Output:", y.shape)
    print("Position:", pos_embed.pos_embed.shape)