import torch, math
from torch import nn
from einops import rearrange

from fm.solvers import ConditionalVectorField
from models.encoders import Patchifier, Depatchifier, FourierEncoder
from .mlp import MLP

class MHA(nn.Module):
  """
  Multi-headed self-attention
  """
  def __init__(self, dim: int, heads: int):
    super().__init__()
    assert dim % heads == 0

    self.d = dim
    self.h = heads
    self.d_k = self.d // self.h
    self.emb = nn.Linear(self.d, 3 * self.d)
    self.ff = nn.Linear(self.d, self.d)


  def forward(self, x: torch.Tensor) -> torch.Tensor:
    """
    Args:
    - x: b n d
    Returns:
    - x: b n d
    """

    # Compute queries, keys, and values
    x_emb = self.emb(x)
    x_emb = rearrange(x_emb, "b n (c d) -> c b n d", c=3, d=self.d)
    q, k, v = x_emb[0], x_emb[1], x_emb[2]

    # Fold head into batch dimension
    q = rearrange(q, "b n (h w) -> (h b) n w", h=self.h, w=self.d_k)
    k = rearrange(k, "b n (h w) -> (h b) n w", h=self.h, w=self.d_k)
    v = rearrange(v, "b n (h w) -> (h b) n w", h=self.h, w=self.d_k)

    # Compute attention
    attention = torch.softmax(torch.bmm(q, k.transpose(1, 2)) / math.sqrt(self.d_k), dim=-1)

    # Combine with values
    att_v = torch.bmm(attention, v)

    # Unfold heads
    att_v = rearrange(att_v, "(h b) n d -> b n (h d)", h=self.h)

    # Pass throuh FF and return
    out = self.ff(att_v)
    return out


class DiffusionTransformerLayer(nn.Module):
  def __init__(
      self,
      dim: int,
      heads: int,
  ):
    """
    Args:
    - n_tokens: sequence length (for sake of positional embeddings)
    - dim: dimension of hidden layers
    - heads: number of attention heads
    """
    super().__init__()
    self.dim = dim

    # Init normalization
    self.LN1 = nn.LayerNorm(dim, elementwise_affine=False) # gamma, beta scaling이 중복되어 있으므로, False
    self.LN2 = nn.LayerNorm(dim, elementwise_affine=False)

    # Initialize conditioning to zero - stabilizes residual connection!
    self.MLP = MLP([dim, 6*dim], final_init=True)

    # Init attention
    self.MHA = MHA(dim, heads)

    # Init feedforward
    self.FF = MLP([dim, 4*dim, dim])

  def forward(self, x: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
    """
    Args:
    - x: b n d
    - c: b d
    Returns:
    - x: b n d
    """
    # Compute conditioning gating, scaling, and bias
    alpha1, gamma1, beta1, alpha2, gamma2, beta2 = self.MLP(c).chunk(6, dim = -1)

    h1 = self.LN1(x) * (1 + gamma1[:, None, :]) + beta1[:, None, :]

    # Attention + residual connection
    x = x + self.MHA(h1) * alpha1[:, None, :]

    # Feedforward + residual connection
    h2 = self.LN2(x) * (1 + gamma2[:, None, :]) + beta2[:, None, :]
    out = x + self.FF(h2) * alpha2[:, None, :]

    return out

class DiffusionTransformer(nn.Module):
  def __init__(
      self,
      depth: int,
      n_tokens: int,
      dim: int,
      heads,
      **layer_kwargs,
  ):
    """
    Args:
    - n_tokens: sequence length (for sake of positional embeddings)
    - dim: dimension of hidden layers
    - heads: number of attention heads
    - depth: number of layers
    """
    super().__init__()

    self.pos_emb = nn.Parameter(torch.randn(n_tokens, dim))
    self.DiTLayers = nn.ModuleList([DiffusionTransformerLayer(dim, heads, **layer_kwargs) for _ in range(depth)])

  def forward(self, x: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
    """
    Args:
    - x: b n d
    - c: b d
    Returns:
    - x: b n d
    """
    out = x + self.pos_emb[None, :, :]
    for layer in self.DiTLayers:
      out = layer(out, c)
    return out

class DiffusionTransformerFlowModel(ConditionalVectorField):
  def __init__(
      self,
      img_size: int = 32,
      patch_size: int = 8,
      num_layers: int = 12,
      c: int = 1,
      dim: int = 256,
      heads: int = 4,
      final_dim: int = 10,
      n_classes: int = 11,
    ):
      super().__init__()
      # 0. Construct time_embedder and y_embedder
      self.time_embedder = FourierEncoder(dim)
      self.y_embedder = nn.Embedding(n_classes, dim)

      # 1. Construct patchifier
      self.patchifier = Patchifier(img_size, patch_size, c, dim) # Todo!

      # 2. Construct DiT
      n_tokens = (img_size // patch_size) ** 2
      self.dit = DiffusionTransformer(num_layers, n_tokens, dim, heads) # Todo!

      # 3. Construct de-patchifier
      self.depatchifier = Depatchifier(img_size, patch_size, dim, final_dim, c) # Todo!

  def forward(self, x: torch.Tensor, t: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """
    Args:
    - x: b 1 32 32
    - t: b 1 1 1
    - c: b 1 1 1
    Returns:
    - u_t^theta(x|y): b 1 32 32
    """
    # 1. Embed time and y
    t_emb = self.time_embedder(t)
    y_emb = self.y_embedder(y)
    c = t_emb + y_emb


    # 2. Patchify
    patchfied_x = self.patchifier(x)

    # 3. Pass through DiT
    dit_out = self.dit(patchfied_x, c)

    # 4. Depatchify
    x = self.depatchifier(dit_out)

    return x