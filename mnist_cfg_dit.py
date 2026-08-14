import torch
import matplotlib.pyplot as plt
from pathlib import Path

from fm.probability_path import GaussianConditionalProbabilityPath, LinearAlpha, LinearBeta
from utils.sampler import MNISTSampler
from utils.trainer import MNISTCFGTrainer
from models.dit import DiffusionTransformerFlowModel

current_dir = Path(__file__).resolve().parent
save_dir = current_dir / "examples"
save_dir.mkdir(parents=True, exist_ok=True)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

#######################################################################
# Train DiT-based Conditional Vector Field to target MNIST Dataset #
#######################################################################

# Training code #
# Initialize probability path
path = GaussianConditionalProbabilityPath(
    p_data = MNISTSampler(),
    p_simple_shape = [1, 32, 32],
    alpha = LinearAlpha(),
    beta = LinearBeta()
).to(device)

# Initialize model
dit = DiffusionTransformerFlowModel(
    img_size = 32,
    patch_size = 4,
    num_layers = 8,
    c = 1,
    dim = 256,
    heads = 8,
    final_dim = 10,
    n_classes = 11,
).to(device)

# Initialize trainer
trainer = MNISTCFGTrainer(path = path, eta=0.35, null_label=10)

# Train! You should have reasonable results in ~15 A100 minutes
losses, steps = trainer.train(model=dit, num_steps = 20000, lr=0.4e-3, batch_size=256, ckpt_every=1000)

plt.plot(steps, losses)
plt.xlabel("Step")
plt.ylabel("Loss")
plt.title("Loss vs. Step")

plt.savefig(save_dir / "mnist_cfg_dit_loss.png")
print("saved!")