import os
from pathlib import Path
import torch
from matplotlib import pyplot as plt
from torchvision.utils import make_grid

from DiT.fm.probability_path import GaussianConditionalProbabilityPath, LinearAlpha, LinearBeta
from utils.sampler import MNISTSampler

# Change these!
num_rows = 3
num_cols = 3
num_timesteps = 5

current_dir = Path(__file__).resolve().parent
save_dir = current_dir / "examples"
save_dir.mkdir(parents=True, exist_ok=True)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Initialize our sampler
sampler = MNISTSampler().to(device)

# Initialize probability path
path = GaussianConditionalProbabilityPath(
    p_data = MNISTSampler(),
    p_simple_shape = [1, 32, 32],
    alpha = LinearAlpha(),
    beta = LinearBeta()
).to(device)

# Sample
num_samples = num_rows * num_cols
z, _ = path.p_data.sample(num_samples)
z = z.view(-1, 1, 32, 32)

# Setup plot
fig, axes = plt.subplots(1, num_timesteps, figsize=(6 * num_cols * num_timesteps, 6 * num_rows))

# Sample from conditional probability paths and graph
ts = torch.linspace(0, 1, num_timesteps).to(device)
for tidx, t in enumerate(ts):
    tt = t.expand(num_samples) # b
    xt = path.sample_conditional_path(z, tt) # b 1 32 32
    grid = make_grid(xt, nrow=num_cols, normalize=True, value_range=(-1,1))
    axes[tidx].imshow(grid.permute(1, 2, 0).cpu(), cmap="gray")
    axes[tidx].axis("off")

plt.tight_layout()
plt.savefig(save_dir / "mnist_path.png")
print("saved!")