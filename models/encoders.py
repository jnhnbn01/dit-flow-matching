import torch
from torch import nn
from einops import rearrange
from .mlp import MLP

class FourierEncoder(nn.Module):
    """
    Based on https://github.com/lucidrains/denoising-diffusion-pytorch/blob/main/denoising_diffusion_pytorch/karras_unet.py#L183
    """
    def __init__(self, dim: int):
        super().__init__()
        assert dim % 2 == 0
        self.half_dim = dim // 2
        self.weights = nn.Parameter(torch.randn(1, self.half_dim))

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        """
        Args:
        - t: b
        Returns:
        - embeddings: b d
        """

        # Step 1: compute frequencies f_i = 2 * pi * w_i * t
        t = t.reshape(t.shape[0])
        f_i = 2 * torch.pi * self.weights * t.unsqueeze(-1)

        # Step 2: compute sin(f_i) and cos(f_i)
        sin_f_i, cos_f_i = torch.sin(f_i), torch.cos(f_i)

        # Step 3: Concatenate and return
        t_emb = torch.cat([cos_f_i, sin_f_i], dim = -1)
        return t_emb

class Patchifier(nn.Module):
  def __init__(self, img_size: int, patch_size: int, c_in: int, dim: int):
    super().__init__()
    assert img_size % patch_size == 0, "Image size must be divisible by patch size"
    self.patchfier = nn.Conv2d(c_in, dim, patch_size, patch_size)

  def forward(self, x: torch.Tensor) -> torch.Tensor:
    """
    Args:
    - x: (bs, 1, img_size, img_size)
    Returns:
    - x: (bs, 1, img_size, img_size)
    """
    patches = self.patchfier(x)
    tokens = rearrange(patches, "b d h w -> b (h w) d")
    return tokens

class Depatchifier(nn.Module):
  def __init__(self, img_size: int, patch_size: int, dim: int, final_dim: int, c_out: int):
    super().__init__()
    self.patch_size = patch_size
    assert img_size % patch_size == 0, "Image size must be divisible by patch size"

    self.img_size = img_size
    self.final_dim = final_dim
    self.patch_size = patch_size
    self.norm = nn.LayerNorm(dim)
    self.MLP = MLP([dim, 4 * dim, final_dim * patch_size**2])
    self.conv = nn.Conv2d(final_dim, c_out, 1)

  def forward(self, x: torch.Tensor) -> torch.Tensor:
    """
    Args:
    - x: b n d
    Returns:
    - x: b 1 32 32
    """
    x = self.norm(x)
    h = self.MLP(x)

    num_patch = self.img_size // self.patch_size
    h = rearrange(
      h, "b (nh nw) (f ph pw) -> b f (nh ph) (nw pw)",
      nh=num_patch, nw=num_patch,
      ph=self.patch_size, pw=self.patch_size,
      f=self.final_dim,
    )
    out = self.conv(h)
    return out
