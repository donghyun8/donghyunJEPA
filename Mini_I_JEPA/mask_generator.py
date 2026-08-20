import random
import torch


class MaskGenerator:
    def __init__(
        self,
        grid_size=12,
        target_height=4,
        target_width=4,
    ):
        self.grid_size = grid_size
        self.target_height = target_height
        self.target_width = target_width

    def __call__(self):
        max_row = self.grid_size - self.target_height
        max_col = self.grid_size - self.target_width

        start_row = random.randint(0, max_row)
        start_col = random.randint(0, max_col)

        target_indices = []

        for r in range(
            start_row,
            start_row + self.target_height
        ):
            for c in range(
                start_col,
                start_col + self.target_width
            ):
                idx = r * self.grid_size + c
                target_indices.append(idx)

        all_indices = set(
            range(self.grid_size * self.grid_size)
        )

        context_indices = sorted(
            all_indices - set(target_indices)
        )

        return (
            torch.tensor(context_indices),
            torch.tensor(target_indices),
        )


if __name__ == "__main__":
    generator = MaskGenerator()

    context, target = generator()

    print("Context:", context)
    print("Target:", target)

    print("Context count:", len(context))
    print("Target count:", len(target))