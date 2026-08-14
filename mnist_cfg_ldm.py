import torch
import matplotlib.pyplot as plt

from pathlib import Path
from models.vae import VAE
from models.dit import DiffusionTransformerFlowModel
from fm.probability_path import GaussianConditionalProbabilityPath, LinearAlpha, LinearBeta
from utils.sampler import MNISTSampler
from utils.trainer import LatentCFGTrainer

current_dir = Path(__file__).resolve().parent
save_dir = current_dir / "examples"
save_dir.mkdir(parents=True, exist_ok=True)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Pretrained VAE
vae = VAE(data_channels = 1, hidden_channels = [16, 32, 64, 128], beta = 1.0).to(device)
vae_ckpr_dir = current_dir / "checkpoints" / "frozen_vae_ckpt.pt"
checkpoint = torch.load(vae_ckpr_dir, map_location=device)
vae.load_state_dict(checkpoint)
vae.eval()

for param in vae.parameters():
    param.requires_grad_(False)

# Initialize latent probability path
c = 128
img_size = 4

path = GaussianConditionalProbabilityPath(
    p_data = None,
    p_simple_shape = [c, img_size, img_size],
    alpha = LinearAlpha(),
    beta = LinearBeta()
).to(device)

# Initialize model
dit = DiffusionTransformerFlowModel(
    img_size = img_size,
    patch_size = 1,
    num_layers = 8,
    c = c,
    dim = 256,
    heads = 8,
    final_dim = 10,
    n_classes = 11,
).to(device)

# Dataset
mnist = MNISTSampler().to(device)

# Initialize trainer
trainer = LatentCFGTrainer(
    mnist = mnist,
    vae = vae,
    path = path,
    eta=0.35,
    null_label=10
)

# Train! You should have reasonable results in ~15 A100 minutes
losses, steps = trainer.train(model=dit, num_steps = 10000, lr=0.4e-3, batch_size=256, ckpt_every=500)
### OOM나서 batch size 256 -> 128로 낮춤

plt.plot(steps, losses)
plt.xlabel("Step")
plt.ylabel("Loss")
plt.title("Loss vs. Step")

plt.tight_layout()
plt.savefig(save_dir / "mnist_cfg_ldm_loss.png")
print("saved!")