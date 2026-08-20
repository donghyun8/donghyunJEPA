import torch

def get_1d_sincos(embed_dim, pos):
    assert embed_dim % 2 == 0

    omega = torch.arange(embed_dim // 2, dtype=torch.float32)
    omega = omega / (embed_dim / 2)
    omega = 1.0 / (10000 ** omega)

    out = pos[:, None].float() * omega[None, :]

    sin = torch.sin(out)
    cos = torch.cos(out)

    emb = torch.cat([sin, cos], dim=1)

    return emb


def get_2d_sincos(embed_dim, grid_h_size, grid_w_size):
    assert embed_dim % 4 == 0

    grid_h = torch.arange(grid_h_size, dtype=torch.float32)
    grid_w = torch.arange(grid_w_size, dtype=torch.float32)

    grid_h, grid_w = torch.meshgrid(
        grid_h,
        grid_w,
        indexing="ij"
    )

    grid_h = grid_h.flatten()
    grid_w = grid_w.flatten()

    row_embed = get_1d_sincos(
        embed_dim // 2,
        grid_h
    )

    col_embed = get_1d_sincos(
        embed_dim // 2,
        grid_w
    )

    pos_embed = torch.cat(
        [row_embed, col_embed],
        dim=1
    )

    return pos_embed


pos_embed = get_2d_sincos(
    embed_dim=256,
    grid_h_size=14,
    grid_w_size=14
)

print(pos_embed.shape)
