# DiT Flow Matching on MNIST

A PyTorch learning project that implements Flow Matching for tasks ranging from a simple two-dimensional Gaussian Mixture Model (GMM) to conditional MNIST image generation. It trains conditional vector fields with either an MLP or a Diffusion Transformer (DiT), then applies Classifier-Free Guidance (CFG) to generate samples in pixel space or in a VAE latent space.

> [!IMPORTANT]
> This project is based on code from the **Lab 3: Diffusion Transformer and VAEs** [skeleton Jupyter notebook (`lab_three.ipynb`)](https://github.com/eje24/iap-diffusion-labs/blob/2026/labs/lab_three.ipynb), provided through the [2026 MIT 6.S184/6.S975 course website](https://diffusion.csail.mit.edu/2026/index.html) for **Generative AI with Stochastic Differential Equations**. The original course and lab materials were created by the MIT course staff, including Peter Holderrieth, Ezra Erives, and Ron Shprints. See [Attribution and license](#attribution-and-license) for details.

## Highlights

- Linear Gaussian conditional probability path and conditional Flow Matching objective
- Neural ODE sampling with the Euler method
- Label-dropout training and Classifier-Free Guidance
- MLP vector field for a two-dimensional, three-mode GMM
- DiT vector field for pixel-space MNIST generation
- VAE built from convolutional, residual, and attention blocks
- Latent DiT operating on the VAE's `128 × 4 × 4` latent space
- Automatic checkpoint, loss-curve, reconstruction, and sample visualization output

## Example results

### 2D GMM with CFG

![GMM CFG results](examples/gmm_cfg.png)

From left to right: samples from the target GMM, class-conditioned CFG samples, and unconditional samples produced with the null label.

### MNIST probability path

![MNIST probability path](examples/mnist_path.png)

Samples from the conditional probability path as standard Gaussian noise evolves toward MNIST data.

| Pixel-space DiT | Latent-space DiT |
| --- | --- |
| ![Pixel-space DiT samples](<examples/dit_examples/step_ 19000_output.png>) | ![Latent-space DiT samples](<examples/ldm_examples/step_  9500_output.png>) |

Each panel compares samples produced at different guidance scales. The checkpoint visualizations contain rows for digits `0` through `9` as well as the null label `10`.

## How it works

### 1. Conditional probability path

Let $z \sim p_{data}$ be a data sample and $\epsilon \sim \mathcal{N}(0,I)$ be Gaussian noise. The project uses the linear path

$$
x_t = \alpha_t z + \beta_t \epsilon
    = t z + (1-t)\epsilon, \qquad 0 \le t \le 1.
$$

At $t=0$, the sample follows the standard Gaussian distribution. At $t=1$, it follows the data distribution. The corresponding conditional vector field is

$$
u_t(x_t \mid z) = \frac{z-x_t}{1-t}.
$$

`GaussianConditionalProbabilityPath` in `fm/probability_path.py` implements path sampling, the conditional vector field, and conditional score evaluation. Training and sampling stop near `0.999` to avoid the singularity at $t=1$.

### 2. Flow Matching training

The model $u_t^\theta(x_t \mid y)$ minimizes the regression objective

$$
\mathcal{L}_{FM}
= \mathbb{E}_{t,z,x_t}\left[
  \left\|u_t^\theta(x_t \mid y)-u_t(x_t \mid z)\right\|^2
\right].
$$

Each training step follows this procedure:

1. Sample data and its label $(z,y)$.
2. Replace the label with the null label with probability `eta`.
3. Sample $t \sim U(0,0.999)$ and then sample $x_t$ from the conditional path.
4. Minimize the mean-squared error between the predicted and analytical conditional vector fields.

### 3. Classifier-Free Guidance

The model learns conditional and unconditional vector fields jointly. During sampling, they are combined as

$$
u_{CFG} = (1-w)u_\theta(x_t,t,\varnothing)
        + w u_\theta(x_t,t,y).
$$

In this implementation, `w=1` gives ordinary conditional generation, while `w>1` strengthens the class condition. The default visualizations compare `w = 1, 3, 5`.

### 4. Euler ODE sampling

Sampling starts from $x_0 \sim \mathcal{N}(0,I)$ and integrates the learned vector field with the Euler method:

$$
x_{t+\Delta t} = x_t + u_{CFG}(x_t,t,y)\Delta t.
$$

The default MNIST visualizations use 100 time points between `0` and `0.999`.

## Model architecture

### MLP conditional vector field

`gmm_cfg_mlp.py` concatenates the two-dimensional position, time, and class embedding, then predicts a two-dimensional vector field with an MLP. Each of the three Gaussian modes corresponds to one class; label `3` is reserved as the null label.

### Diffusion Transformer

The DiT in `models/dit.py` performs the following operations:

1. Convert the spatial input into a token sequence with a convolutional patchifier.
2. Add a learned positional embedding.
3. Add a Fourier time embedding to a class embedding to form the conditioning vector.
4. Process the tokens with eight Transformer layers whose scales, shifts, and residual gates are predicted from the conditioning vector.
5. Reassemble the tokens spatially and predict the vector field through a final convolution.

| Setting | Pixel-space DiT | Latent-space DiT |
| --- | ---: | ---: |
| Input shape | `1 × 32 × 32` | `128 × 4 × 4` |
| Patch size | `4` | `1` |
| Number of tokens | `64` | `16` |
| Hidden dimension | `256` | `256` |
| Transformer layers | `8` | `8` |
| Attention heads | `8` | `8` |
| Labels | 10 digits + null | 10 digits + null |

### VAE

The VAE in `models/vae.py` compresses a `1 × 32 × 32` MNIST image into a `128 × 4 × 4` latent representation. Its encoder and decoder use residual blocks, single-head self-attention, and downsampling or upsampling blocks. Training minimizes a reconstruction term together with a KL-divergence term.

For latent DiT training, `checkpoints/frozen_vae_ckpt.pt` is loaded and all VAE parameters are frozen. Flow Matching is then performed only in the encoded latent space.

## Project structure

```text
DiT_flow_matching/
├── fm/
│   ├── probability_path.py   # Gaussian path, conditional vector field, and score
│   └── solvers.py            # Euler/Euler-Maruyama simulators and CFG ODE
├── models/
│   ├── dit.py                # DiT and attention layers
│   ├── encoders.py           # Fourier encoder, patchifier, and depatchifier
│   ├── mlp.py                # Shared MLP and GMM vector field
│   └── vae.py                # MNIST VAE
├── utils/
│   ├── sampler.py            # Gaussian, GMM, and MNIST samplers
│   ├── trainer.py            # Flow Matching/VAE trainers and callbacks
│   └── visualizer.py         # Pixel-space and latent-space visualization
├── checkpoints/
│   └── frozen_vae_ckpt.pt    # Pretrained VAE for latent DiT
├── examples/                 # Loss curves and training samples
├── gmm_cfg_mlp.py            # 2D GMM + MLP + CFG
├── mnist_path_test.py        # MNIST conditional-path visualization
├── mnist_vae.py              # VAE training
├── mnist_cfg_dit.py          # Pixel-space DiT training
└── mnist_cfg_ldm.py          # Latent-space DiT training
```

## Installation

Using a Python virtual environment is recommended.

```bash
cd DiT_flow_matching
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install torch torchvision einops matplotlib tqdm
```

The project does not currently include a `requirements.txt` or pinned package versions. Because the implementation uses `torch.nn.Buffer`, a recent PyTorch 2.x release that provides this API is recommended.

MNIST is downloaded automatically to `./data` on first use. The dataset path and local imports depend on the current working directory, so run all commands from the project root.

## Usage

### 1. Run the 2D GMM experiment

```bash
python gmm_cfg_mlp.py
```

- Three-mode GMM
- 3,000 steps, batch size 250, learning rate `1e-3`
- Label-dropout probability `eta=0.25`
- Outputs: `examples/gmm_cfg_loss.png` and `examples/gmm_cfg.png`

This is the lightest experiment and can be used as a basic CPU smoke test.

### 2. Visualize the MNIST probability path

The first local import in `mnist_path_test.py` still uses the original notebook/package path, `DiT.fm`. Change it as follows before running the script with the current directory structure:

```python
# Before
from DiT.fm.probability_path import GaussianConditionalProbabilityPath, LinearAlpha, LinearBeta

# After
from fm.probability_path import GaussianConditionalProbabilityPath, LinearAlpha, LinearBeta
```

Then run:

```bash
python mnist_path_test.py
```

The result is saved to `examples/mnist_path.png`.

### 3. Train the VAE

```bash
python mnist_vae.py
```

- 5,000 steps, batch size 64, learning rate `1e-3`
- 500-step linear learning-rate warmup
- KL weight `beta=10.0`
- Model, optimizer, and reconstruction image saved every 250 steps

`mnist_vae.py` hard-codes the device as `cuda`, so it requires an NVIDIA CUDA environment in its current form. To use a newly trained VAE for latent DiT training, place the desired model state dictionary at `checkpoints/frozen_vae_ckpt.pt`. This checkpoint is already included, so retraining the VAE is optional.

### 4. Train the pixel-space DiT

```bash
python mnist_cfg_dit.py
```

- 20,000 steps, batch size 256, learning rate `4e-4`
- Label-dropout probability `eta=0.35`, null label `10`
- Checkpoint and CFG samples saved every 1,000 steps
- Loss curve: `examples/mnist_cfg_dit_loss.png`

### 5. Train the latent-space DiT

```bash
python mnist_cfg_ldm.py
```

- 10,000 steps, batch size 256, learning rate `4e-4`
- Frozen VAE maps MNIST images to `128 × 4 × 4` latent tensors
- Checkpoint and decoded CFG samples saved every 500 steps
- Loss curve: `examples/mnist_cfg_ldm_loss.png`

A code comment notes that the batch size was reduced from `256` to `128` after an out-of-memory error, but the current training call still uses `256`. If training runs out of memory, lower `batch_size` in `mnist_cfg_ldm.py` first.

## Default experiment settings

| Script | Model / space | Steps | Batch size | Learning rate | Checkpoint interval |
| --- | --- | ---: | ---: | ---: | ---: |
| `gmm_cfg_mlp.py` | MLP / 2D | 3,000 | 250 | `1e-3` | None |
| `mnist_vae.py` | VAE / pixel to latent | 5,000 | 64 | `1e-3` | 250 |
| `mnist_cfg_dit.py` | DiT / pixel | 20,000 | 256 | `4e-4` | 1,000 |
| `mnist_cfg_ldm.py` | DiT / latent | 10,000 | 256 | `4e-4` | 500 |

Comments in the DiT scripts suggest that reasonable results can be obtained in approximately 15 minutes on an A100. Actual runtime and memory usage depend on the GPU, PyTorch version, and batch size. CPU execution may be possible for some scripts but will be very slow for DiT training.

## Outputs and checkpoints

The trainers write files to the following shared directories:

```text
checkpoints/
├── step_<step>_model.pt      # model.state_dict()
└── step_<step>_opt.pt        # optimizer.state_dict()

examples/
├── step_<step>_output.png    # Generated samples or reconstructions
└── *_loss.png                # Loss curve written after training
```

Keep the following behavior in mind:

- All MNIST experiments share `checkpoints/` and `examples/` and use step-based filenames. Move outputs into experiment-specific subdirectories or change the save paths if you need to preserve multiple runs.
- Fixed-width step formatting introduces spaces into some checkpoint and image filenames.
- A callback runs only on loop indices divisible by the checkpoint interval, so a checkpoint named after the requested total number of steps is not necessarily created.
- No random seed is fixed, so losses and generated samples vary between runs.

## Known limitations

- The `DiT.fm...` import in `mnist_path_test.py` does not match the current project structure and must be changed as shown above.
- `mnist_vae.py` hard-codes CUDA. Other entry points fall back to CPU when CUDA is unavailable, but they do not automatically select Apple MPS.
- There is no inference-only CLI or checkpoint-resume workflow. Sample generation is performed by checkpoint callbacks during training.
- This is an educational implementation without pinned dependencies, automated tests, or external configuration files.
- The project does not currently include its own license file.

## Attribution and license

This implementation originated from the following MIT course and lab skeleton:

- Course: [Introduction to Flow Matching and Diffusion Models 2026 — MIT 6.S184/6.S975](https://diffusion.csail.mit.edu/2026/index.html)
- Skeleton notebook: [2026 Lab 3 — `lab_three.ipynb`](https://github.com/eje24/iap-diffusion-labs/blob/2026/labs/lab_three.ipynb)
- Complete lab repository: [eje24/iap-diffusion-labs, 2026 branch](https://github.com/eje24/iap-diffusion-labs/tree/2026)
- Original lab code license: [MIT License](https://github.com/eje24/iap-diffusion-labs/blob/2026/LICENSE), Copyright © 2025 Ezra Erives and Peter Holderrieth

The course website provides the following citation for the accompanying lecture notes:

```bibtex
@misc{flowsanddiffusions2026,
  author        = {Peter Holderrieth and Ezra Erives},
  title         = {Introduction to Flow Matching and Diffusion Models},
  year          = {2026},
  url           = {https://diffusion.csail.mit.edu/},
  eprint        = {2506.02070},
  archivePrefix = {arXiv}
}
```

Redistributions of code derived from the original lab skeleton must retain the original MIT License copyright and permission notice. Because this project does not currently contain a separate `LICENSE` file, the licensing terms for newly written or modified portions have not been explicitly declared.
