"""Implementación mínima de MHA de UniRig sobre PyTorch SDPA.

UniRig importa ``flash_attn.modules.mha.MHA`` para su predictor de pesos. La T4
(Turing, SM 7.5) no ejecuta FlashAttention-2. Esta clase conserva los nombres de
capas y la forma de los parámetros de ``flash-attn`` para cargar los checkpoints
oficiales, pero calcula la atención con ``torch.nn.functional.scaled_dot_product_attention``.

No se usa como sustituto general de FlashAttention ni implementa sus APIs CUDA.
"""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F


class MHA(nn.Module):
    """Subconjunto compatible con las llamadas MHA que hace el código UniRig.

    La ruta usada por UniRig crea ``MHA(embed_dim=..., num_heads=..., cross_attn=True)``
    sin ``fused_bias_fc`` ni ``use_flash_attn``. En esa ruta, los nombres de
    parámetros coinciden con los de la clase upstream: ``Wq``, ``Wkv`` y
    ``out_proj``; el camino self-attention usa ``Wqkv`` y ``out_proj``.
    """

    def __init__(
        self,
        embed_dim: int,
        num_heads: int,
        num_heads_kv: int | None = None,
        cross_attn: bool = False,
        qkv_proj_bias: bool = True,
        out_proj_bias: bool = True,
        dropout: float = 0.0,
        softmax_scale: float | None = None,
        causal: bool = False,
        **kwargs,
    ) -> None:
        super().__init__()
        if kwargs.get("fused_bias_fc", False):
            raise NotImplementedError("El fallback SDPA no admite fused_bias_fc.")
        if kwargs.get("use_flash_attn", False):
            raise NotImplementedError("El fallback SDPA no ejecuta kernels FlashAttention.")
        if kwargs.get("use_alibi", False) or kwargs.get("window_size", (-1, -1)) != (-1, -1):
            raise NotImplementedError("El fallback SDPA no implementa ALiBi ni ventana local.")
        if kwargs.get("rotary_emb_dim", 0) or kwargs.get("dwconv", False):
            raise NotImplementedError("El fallback SDPA no implementa rotary embeddings ni dwconv.")
        if kwargs.get("return_residual", False) or kwargs.get("checkpointing", False):
            raise NotImplementedError("El fallback SDPA no implementa return_residual ni checkpointing.")
        unknown = set(kwargs) - {"device", "dtype", "layer_idx", "fused_bias_fc", "use_flash_attn", "use_alibi", "window_size", "rotary_emb_dim", "dwconv", "return_residual", "checkpointing"}
        if unknown:
            raise TypeError(f"Argumentos no admitidos por el fallback SDPA: {sorted(unknown)}")
        factory_kwargs = {key: kwargs[key] for key in ("device", "dtype") if kwargs.get(key) is not None}

        self.embed_dim = int(embed_dim)
        self.num_heads = int(num_heads)
        self.num_heads_kv = int(num_heads_kv or num_heads)
        self.cross_attn = bool(cross_attn)
        self.dropout = float(dropout)
        self.causal = bool(causal)
        self.softmax_scale = softmax_scale
        if self.embed_dim % self.num_heads:
            raise ValueError("embed_dim debe ser divisible por num_heads")
        if self.num_heads % self.num_heads_kv:
            raise ValueError("num_heads debe ser divisible por num_heads_kv")
        if self.num_heads != self.num_heads_kv:
            raise NotImplementedError("El fallback SDPA usado por UniRig solo cubre num_heads_kv == num_heads.")
        self.head_dim = self.embed_dim // self.num_heads

        if self.cross_attn:
            self.Wq = nn.Linear(self.embed_dim, self.embed_dim, bias=qkv_proj_bias, **factory_kwargs)
            self.Wkv = nn.Linear(
                self.embed_dim,
                2 * self.num_heads_kv * self.head_dim,
                bias=qkv_proj_bias,
                **factory_kwargs,
            )
        else:
            qkv_dim = (self.num_heads + 2 * self.num_heads_kv) * self.head_dim
            self.Wqkv = nn.Linear(self.embed_dim, qkv_dim, bias=qkv_proj_bias, **factory_kwargs)
        self.out_proj = nn.Linear(self.embed_dim, self.embed_dim, bias=out_proj_bias, **factory_kwargs)

    def forward(self, x, x_kv=None, key_padding_mask=None, **kwargs):
        if key_padding_mask is not None:
            # No lo necesita el checkpoint de UniRig; no aceptar una máscara de forma
            # silenciosa evita producir pesos incorrectos si la API se usa fuera de él.
            raise NotImplementedError("El fallback SDPA no implementa key_padding_mask.")
        causal = kwargs.pop("causal", self.causal)
        if kwargs:
            raise TypeError(f"Argumentos forward no admitidos por el fallback SDPA: {sorted(kwargs)}")
        if self.cross_attn:
            if x.ndim != 3:
                raise ValueError("La entrada de atención cruzada debe tener forma [B, S, C].")
            context = x if x_kv is None else x_kv
            q = self.Wq(x).reshape(x.shape[0], x.shape[1], self.num_heads, self.head_dim)
            kv = self.Wkv(context).reshape(
                context.shape[0], context.shape[1], 2, self.num_heads_kv, self.head_dim
            )
            k, v = kv.unbind(dim=2)
        else:
            if x_kv is not None:
                raise ValueError("x_kv solo se admite en el modo cross_attn.")
            qkv = self.Wqkv(x).reshape(
                x.shape[0], x.shape[1], self.num_heads + 2 * self.num_heads_kv, self.head_dim
            )
            q = qkv[:, :, : self.num_heads]
            k = qkv[:, :, self.num_heads : self.num_heads + self.num_heads_kv]
            v = qkv[:, :, self.num_heads + self.num_heads_kv :]

        # SDPA espera [B, H, S, D]. T4 utiliza el backend math cuando no dispone
        # de un kernel fused compatible; el resultado sigue siendo una atención exacta.
        q = q.transpose(1, 2)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)
        attended = F.scaled_dot_product_attention(
            q,
            k,
            v,
            dropout_p=self.dropout if self.training else 0.0,
            is_causal=causal,
            scale=self.softmax_scale,
        )
        attended = attended.transpose(1, 2).contiguous().reshape(x.shape[0], x.shape[1], self.embed_dim)
        return self.out_proj(attended)
