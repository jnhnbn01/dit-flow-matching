import torch

from utils.sampler import MNISTSampler
from utils.trainer import MNISTVAETrainer
from models.vae import VAE
import matplotlib.pyplot as plt
from pathlib import Path

current_dir = Path(__file__).resolve().parent
save_dir = current_dir / "examples"
save_dir.mkdir(parents=True, exist_ok=True)

# Create dataset + VAE
device = torch.device('cuda')
mnist = MNISTSampler().to(device)
vae = VAE(
   data_channels = 1,
   hidden_channels = [16, 32, 64, 128],
   beta = 10.0,
).to(device)

# Create Trainer + train
trainer = MNISTVAETrainer(
    mnist_sampleable = mnist,
    batch_size = 64,
)
losses, steps = trainer.train(
   model = vae,
   num_steps = 5000,
   lr = 1e-3,
   warmup_steps = 500,
   ckpt_every = 250,
)
plt.plot(steps, losses)
plt.xlabel("Step")
plt.ylabel("Loss")

plt.tight_layout()
plt.savefig(save_dir / "mnist_vae_loss.png")
print("saved!")