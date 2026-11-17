"""
Copyright (c) 2022 Syed Waqas Zamir and contributors
Licensed under the MIT License
See LICENSE.md in this directory for full license text.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange
import numbers
import numpy as np


##########################################################################
## Layer Norm

def to_3d(x):
    return rearrange(x, 'b c h w -> b (h w) c')

def to_4d(x,h,w):
    return rearrange(x, 'b (h w) c -> b c h w',h=h,w=w)

class BiasFree_LayerNorm(nn.Module):
    def __init__(self, normalized_shape):
        super(BiasFree_LayerNorm, self).__init__()
        if isinstance(normalized_shape, numbers.Integral):
            normalized_shape = (normalized_shape,)
        normalized_shape = torch.Size(normalized_shape)

        assert len(normalized_shape) == 1

        self.weight = nn.Parameter(torch.ones(normalized_shape))
        self.normalized_shape = normalized_shape

    def forward(self, x):
        sigma = x.var(-1, keepdim=True, unbiased=False)
        return x / torch.sqrt(sigma+1e-5) * self.weight

class WithBias_LayerNorm(nn.Module):
    def __init__(self, normalized_shape):
        super(WithBias_LayerNorm, self).__init__()
        if isinstance(normalized_shape, numbers.Integral):
            normalized_shape = (normalized_shape,)
        normalized_shape = torch.Size(normalized_shape)

        assert len(normalized_shape) == 1

        self.weight = nn.Parameter(torch.ones(normalized_shape))
        self.bias = nn.Parameter(torch.zeros(normalized_shape))
        self.normalized_shape = normalized_shape

    def forward(self, x):
        mu = x.mean(-1, keepdim=True)
        sigma = x.var(-1, keepdim=True, unbiased=False)
        return (x - mu) / torch.sqrt(sigma+1e-5) * self.weight + self.bias


class LayerNorm(nn.Module):
    def __init__(self, dim, LayerNorm_type):
        super(LayerNorm, self).__init__()
        if LayerNorm_type =='BiasFree':
            self.body = BiasFree_LayerNorm(dim)
        else:
            self.body = WithBias_LayerNorm(dim)

    def forward(self, x):
        h, w = x.shape[-2:]
        return to_4d(self.body(to_3d(x)), h, w)



##########################################################################
## Gated-Dconv Feed-Forward Network (GDFN)
class GatedDconvFeedForward(nn.Module):
    def __init__(self, dim, ffn_expansion_factor, bias, LayerNorm_type):
        super(GatedDconvFeedForward, self).__init__()
        self.norm = LayerNorm(dim, LayerNorm_type)
        hidden_features = int(dim*ffn_expansion_factor)

        self.project_in = nn.Conv2d(dim, hidden_features*2, kernel_size=1, bias=bias)

        self.dwconv = nn.Conv2d(hidden_features*2, hidden_features*2, kernel_size=3, stride=1, padding=1, groups=hidden_features*2, bias=bias)

        self.project_out = nn.Conv2d(hidden_features, dim, kernel_size=1, bias=bias)

    def forward(self, x):
        _x = self.norm(x)
        _x = self.project_in(_x)
        _x1, _x2 = self.dwconv(_x).chunk(2, dim=1)
        _x = F.gelu(_x1) * _x2
        out = self.project_out(_x) + x
        return out



##########################################################################
## Multi-DConv Head Transposed Self-Attention (MDTA)
class Multi_DConv_Trans_Attention(nn.Module):
    def __init__(self, dim, num_heads, bias, LayerNorm_type):
        super().__init__()
        self.init_common(dim, num_heads, bias, LayerNorm_type)
        self.qkv = nn.Conv2d(dim, dim*3, kernel_size=1, bias=bias)
        self.qkv_dwconv = nn.Conv2d(dim*3, dim*3, kernel_size=3, stride=1, padding=1, groups=dim*3, bias=bias)
        
    def init_common(self, dim, num_heads, bias, LayerNorm_type):
        self.norm = LayerNorm(dim, LayerNorm_type)
        self.num_heads = num_heads
        self.temperature = nn.Parameter(torch.ones(num_heads, 1, 1))
        self.project_out = nn.Conv2d(dim, dim, kernel_size=1, bias=bias)

    def forward(self, x):
        norm_x = self.norm(x)
        
        q, k, v = self.get_qkv(norm_x)
        attn = self.get_attn_map(q, k)
        out = self.project(attn, v, x)

        return out

    def get_qkv(self, norm_x):
        qkv = self.qkv_dwconv(self.qkv(norm_x))
        q,k,v = qkv.chunk(3, dim=1)   
        
        q = self._rearrange(q)
        k = self._rearrange(k)
        v = self._rearrange(v)
        return q, k, v

    def _rearrange(self, x):
        x = rearrange(x, 'b (head c) h w -> b head c (h w)', head=self.num_heads)
        return x

    def get_attn_map(self, q, k):
        q = torch.nn.functional.normalize(q, dim=-1)
        k = torch.nn.functional.normalize(k, dim=-1)

        attn = (q @ k.transpose(-2, -1)) * self.temperature
        attn = attn.softmax(dim=-1)
        return attn
    
    def project(self, attn, v, x):
        b, c, h, w = x.shape
        out = (attn @ v)
        out = rearrange(out, 'b head c (h w) -> b (head c) h w', head=self.num_heads, h=h, w=w)
        out = x + self.project_out(out)
        return out


class Multi_DConv_Trans_CrossAttention(Multi_DConv_Trans_Attention):
    def __init__(self, dim, num_heads, bias, LayerNorm_type):
        super().__init__(dim, num_heads, bias, LayerNorm_type)
        del self.qkv, self.qkv_dwconv
        self.norm_q = LayerNorm(dim, LayerNorm_type)
        self.get_q = nn.Sequential(nn.Conv2d(dim, dim, kernel_size=1, bias=bias),
                                   nn.Conv2d(dim, dim, kernel_size=3, stride=1, padding=1, groups=dim, bias=bias)
                                   )
        self.kv = nn.Conv2d(dim, dim*2, kernel_size=1, bias=bias)
        self.kv_dwconv = nn.Conv2d(dim*2, dim*2, kernel_size=3, stride=1, padding=1, groups=dim*2, bias=bias)

    def forward(self, x1, x2):
        norm_x1, norm_x2 = self.norm(x1), self.norm_q(x2)
        
        q, k, v = self.get_qkv(norm_x1, norm_x2)
        attn = self.get_attn_map(q, k)
        out = self.project(attn, v, x1)

        return out
    
    def get_qkv(self, norm_x1, norm_x2):
        k, v = self.kv_dwconv(self.kv(norm_x1)).chunk(2, dim=1) 
        q = self.get_q(norm_x2)

        q = self._rearrange(q)
        k = self._rearrange(k)
        v = self._rearrange(v)
        return q, k, v


##########################################################################
class TransformerBlock(nn.Module):
    def __init__(self, dim, num_heads, ffn_expansion_factor, bias, LayerNorm_type, 
                 refine=False):
        super(TransformerBlock, self).__init__()
        self.refine = refine
        self.self_attn_trg = Multi_DConv_Trans_Attention(dim, num_heads, bias, LayerNorm_type)
        self.self_attn_ref = Multi_DConv_Trans_Attention(dim, num_heads, bias, LayerNorm_type)
        if not refine:
            self.cross_attn_ref = Multi_DConv_Trans_CrossAttention(dim, num_heads, bias, LayerNorm_type)
        self.cross_attn_trg = Multi_DConv_Trans_CrossAttention(dim, num_heads, bias, LayerNorm_type)
        if not refine:
            self.gdffn_ref = GatedDconvFeedForward(dim, ffn_expansion_factor, bias, LayerNorm_type)
        self.gdffn_trg = GatedDconvFeedForward(dim, ffn_expansion_factor, bias, LayerNorm_type)

    def forward(self, f_target, f_ref):
        
        future_trg = torch.jit.fork(self.self_attn_trg, f_target)
        f_ref = self.self_attn_ref(f_ref)
        f_target = torch.jit.wait(future_trg)

        if self.refine:
            f_target = self.cross_attn_trg(f_target, f_ref)
            f_target = self.gdffn_trg(f_target)
        else:
            future_ref = torch.jit.fork(self.cross_attn_ref, f_ref, f_target)
            f_target = self.cross_attn_trg(f_target, f_ref)
            f_ref = torch.jit.wait(future_ref)

            future_ref_2 = torch.jit.fork(self.gdffn_ref, f_ref)
            f_target = self.gdffn_trg(f_target)
            f_ref = torch.jit.wait(future_ref_2)

        return f_target, f_ref
    
class RestormerTransformerBlock(nn.Module):
    def __init__(self, dim, num_heads, ffn_expansion_factor, bias, LayerNorm_type):
        super(RestormerTransformerBlock, self).__init__()
        self.self_attn_trg = Multi_DConv_Trans_Attention(dim, num_heads, bias, LayerNorm_type)  # Self-attention
        self.gdffn_trg = GatedDconvFeedForward(dim, ffn_expansion_factor, bias, LayerNorm_type)  # GDFN

    def forward(self, f_target):
        # Compute self-attention
        f_target = self.self_attn_trg(f_target)

        # Compute GDFN
        f_target = self.gdffn_trg(f_target)

        return f_target


class Upsample(nn.Module):
    def __init__(self, n_feat):
        super(Upsample, self).__init__()
        self.body = nn.Sequential(nn.Conv2d(n_feat, n_feat*2, kernel_size=3, stride=1, padding=1, bias=False),
                                  nn.PixelShuffle(2))

    def forward(self, x):
        return self.body(x.float())