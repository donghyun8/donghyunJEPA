import torch
import torch.nn as nn


class PatchEmbed(nn.Module):
    def __init__(
        self,
        image_size=96,
        patch_size=8,
        in_channels=3,
        embed_dim=256,
    ):
        super().__init__()

        assert image_size % patch_size == 0

        self.image_size = image_size
        self.patch_size = patch_size

        self.grid_size = image_size // patch_size
        self.num_patches = self.grid_size * self.grid_size

        self.proj = nn.Conv2d(
            in_channels=in_channels,
            out_channels=embed_dim,
            kernel_size=patch_size,
            stride=patch_size,
        )

    def forward(self, x):
        x = self.proj(x)

        x = x.flatten(2)

        x = x.transpose(1, 2)

        return x


# if __name__ == "__main__":
#     model = PatchEmbed()

#     x = torch.randn(4, 3, 96, 96)
#     y = model(x)

#     print("Input :", x.shape)
#     print("Output :", y.shape)
#     print("Num patches:", model.num_patches)  