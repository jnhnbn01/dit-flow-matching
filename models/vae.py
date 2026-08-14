import torch
import torch.nn as nn
import math

from typing import Optional
from einops.layers.torch import Rearrange
from einops import rearrange
from .dit import MHA
from .mlp import MLP



class ResidualBlock(nn.Module):
  """ Two applications of LN + convolution + non-linearity + residual connection """
  def __init__(self, channels: int, act: nn.Module = nn.SiLU):
    super().__init__()

    # Init norm, convolutions, and activations
    self.norm = nn.GroupNorm(1, channels)
    self.conv1 = nn.Conv2d(channels, channels, 3, 1, 1)
    self.conv2 = nn.Conv2d(channels, channels, 1)
    self.act = act()
    
    # Initialize the second convolution to zero - stabilizes training early on!
    nn.init.zeros_(self.conv2.weight)
    nn.init.zeros_(self.conv2.bias)

  def forward(self, x: torch.Tensor):
    x_skip = x # Res init
    x = self.norm(x) # Norm
    x = self.conv1(x) # First convolution
    x = self.act(x) # Activation
    x = self.conv2(x) # Second convolution

    return x_skip + x # Return residual connection

class AttnBlock(nn.Module):
  def __init__(self, channels: int):
    super().__init__()

    # Reshape
    self.reshape1 = Rearrange('b c h w -> b (h w) c')

    # Norm + attention
    self.attn = nn.Sequential(
        nn.LayerNorm(channels), # gamma, beta scaling이 중복되어 있으므로, False
        MHA(channels, heads=1)
    )

    # Norm + ff
    self.ff = nn.Sequential(
        nn.LayerNorm(channels),
        MLP([channels, 2*channels, channels], final_init=True)
    )
    
  def forward(self, x: torch.Tensor):
    b, c, h, w = x.shape
    x = self.reshape1(x)

    # Attention + residual connection
    x_attn = self.attn(x)
    x = x + x_attn
    
    # Feedforward + residual connection
    x_ff = self.ff(x)
    x = x + x_ff

    return rearrange(x, 'b (h w) c -> b c h w', h=h, w=w)

class EncoderBlock(nn.Module):
  def __init__(self, in_channels: int, downsample_channels: Optional[int] = None):
    super().__init__()
    self.resblock1 = ResidualBlock(in_channels)
    self.resblock2 = ResidualBlock(in_channels)
    self.attnblock = AttnBlock(in_channels)

    if downsample_channels is not None:
        self.downsample = nn.Conv2d(in_channels, downsample_channels, 3, 2, 1)
    else:
        self.downsample = None

  def forward(self, x: torch.Tensor):
    x = self.resblock1(x)
    x = self.resblock2(x)
    x = self.attnblock(x)

    if self.downsample is not None:
      x = self.downsample(x)

    return x

class Encoder(nn.Module):
  def __init__(self, in_channels: int, hidden_channels: list[int]):
    super().__init__()

    # Initial conv2d
    self.init_conv = nn.Conv2d(in_channels = in_channels, out_channels = hidden_channels[0], kernel_size=3, padding=1, stride=1)

    # Initialize channels
    ch_in = hidden_channels
    ch_out = hidden_channels[1:] + [None]
    blocks = []
    for in_c, out_c in zip(ch_in, ch_out):
      blocks.append(EncoderBlock(in_c, out_c))
    self.blocks = nn.ModuleList(blocks)

    # Predict z_mean
    z_dim = hidden_channels[-1]
    self.z_mean = nn.Sequential(
      nn.GroupNorm(1, z_dim),
      nn.Conv2d(in_channels = z_dim, out_channels = z_dim, kernel_size=1, stride=1, padding=0),
    )

    # Scalar log-variance
    self.logvar = nn.Parameter(torch.zeros(()))

  def forward(self, x: torch.Tensor):
    x = self.init_conv(x)
    for block in self.blocks:
        x = block(x)
    mean = self.z_mean(x)
    return mean, self.logvar

class DecoderBlock(nn.Module):
  def __init__(self, in_channels: int, upsample_channels: Optional[int] = None):
    super().__init__()
    self.res1 = ResidualBlock(in_channels)
    self.res2 = ResidualBlock(in_channels)
    self.attn = AttnBlock(in_channels)
    if upsample_channels is not None:
      self.upsample = nn.Sequential(
        nn.Upsample(scale_factor=2, mode='nearest'),
        nn.Conv2d(in_channels=in_channels, out_channels=upsample_channels, kernel_size=3, padding=1, stride=1),
      )
    else:
      self.upsample = None

  def forward(self, x: torch.Tensor):
    x = self.res1(x)
    x = self.res2(x)
    x = self.attn(x)

    if self.upsample is not None:
      x = self.upsample(x)

    return x

class Decoder(nn.Module):
  def __init__(self, out_channels: int, hidden_channels: list[int]):
    super().__init__()

    # Initialize channels
    ch_in = hidden_channels
    ch_out = hidden_channels[1:] + [None]
    blocks = []
    for in_c, out_c in zip(ch_in, ch_out):
      blocks.append(DecoderBlock(in_c, out_c))
    self.blocks = nn.ModuleList(blocks)

    # Predict mean
    x_dim = hidden_channels[-1]
    self.x_mean = nn.Sequential(
      nn.GroupNorm(1, x_dim),
      nn.Conv2d(in_channels = x_dim, out_channels = out_channels, kernel_size=1, stride=1, padding=0),
    )

    # Scalar log-variance
    self.logvar = nn.Parameter(torch.zeros(()))

  def forward(self, x: torch.Tensor):
    for block in self.blocks:
        x = block(x)
    mean = self.x_mean(x)
    return mean, self.logvar

class VAE(nn.Module):
  def __init__(self, data_channels: int, hidden_channels: list[int], beta: float = 0.1):
    super().__init__()
    self.beta = beta

    # Encoder
    self._encoder = Encoder(data_channels, hidden_channels)

    # Decoder
    self._decoder = Decoder(data_channels, list(reversed(hidden_channels)))

  def encode(self, x: torch.Tensor):
    return self._encoder(x)

  def decode(self, z: torch.Tensor):
    return self._decoder(z)

  def forward(self, x: torch.Tensor):
    z_mean, z_logvar = self.encode(x)
    z = z_mean + torch.exp(0.5 * z_logvar) * torch.randn_like(z_mean)
    x_mean, x_logvar = self.decode(z)
    return z_mean, z_logvar, x_mean, x_logvar

  def compute_loss(self, z_mean: torch.Tensor, z_logvar: torch.Tensor, x_mean: torch.Tensor, x_logvar: torch.Tensor, x_true: torch.Tensor):
    """ See display 85 from the text """
    # KL loss
    kl = 0.5 * (z_mean.pow(2) + torch.exp(z_logvar) - 1 - z_logvar)
    kl_loss = kl.sum(dim=[1, 2, 3]).mean() * self.beta

    # Reconstruction loss
    recon = 0.5 * (x_logvar + (x_true - x_mean).pow(2) / torch.exp(x_logvar))

    recon_loss = recon.flatten(1).sum(dim=1).mean()

    return kl_loss + recon_loss