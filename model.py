# https://github.com/wozeparrot/comma_controls_challenge_tinygrad/blob/main/sim_model.py
from torch import Tensor, nn
import torch
import numpy as np
import onnx
from pathlib import Path
from typing import Union, Dict, Optional
from onnx import numpy_helper
import onnxruntime as ort
from tensordict import TensorDict

from tinyphysics import VOCAB_SIZE

N_EMBED = 128


def layer_init(layer, std=np.sqrt(2), bias_const=0.0):
  torch.nn.init.orthogonal_(layer.weight, std)
  torch.nn.init.constant_(layer.bias, bias_const)
  return layer


class PlanModel(nn.Module): # same as sim model but attention is non causal. also 2x params
  def __init__(self, plan_steps: int, dim: int, vocab_size: int, state_size: int = 3):
    super().__init__()
    self.vocab_size, self.dim, self.plan_steps = vocab_size, dim, plan_steps

    self.wt_embedding = nn.Linear(state_size, self.dim // 2)
    self.wt2_embedding = nn.Embedding(self.vocab_size, self.dim // 2)
    self.wp_embedding = nn.Embedding(self.plan_steps, self.dim)
    self.h = nn.Sequential(*[TransformerBlock(self.dim, 4, self.plan_steps, causal=False) for _ in range(4)])
    self.layer_norm_f = nn.LayerNorm(self.dim)

  def forward(self, plan_states:Tensor, plan_tokens:Tensor) -> Tensor:
    allpos = torch.arange(0, self.plan_steps, device=plan_states.device).reshape(1, -1)
    tok_emb = self.wt_embedding(plan_states)
    tok2_emb = self.wt2_embedding(plan_tokens)
    tok_emb = torch.cat([tok_emb, tok2_emb], dim=-1)
    pos_emb = self.wp_embedding(allpos)

    h = tok_emb + pos_emb
    h = self.h(h)
    h = self.layer_norm_f(h)
    return torch.mean(h, dim=-2) # (b, self.dim) # TODO does taking the mean make sense?


class Actor(nn.Module):
  def __init__(self, context_length: int):
    super().__init__()
    self.plan_model = PlanModel(context_length, N_EMBED, VOCAB_SIZE, 3)
    self.context_model = PlanModel(context_length, N_EMBED, VOCAB_SIZE, 4) # context model also has access to actions
    self.action_head = nn.Sequential(
      FeedForward(N_EMBED*2, N_EMBED*2),
      layer_init(nn.Linear(N_EMBED*2, 1)) # start with small actions # TODO is this needed
    )

  def forward(self, context_tokens, context_states, plan_tokens, plan_states) -> Dict[str,Tensor]:
    h_context = self.context_model(context_states, context_tokens)
    h_plan = self.plan_model(plan_states, plan_tokens)
    h = torch.cat([h_context, h_plan], dim=-1)
    return self.action_head(h)


class SimModel(nn.Module):
  def __init__(self):
    super().__init__()
    self.vocab_size, self.dim, self.seq_len = VOCAB_SIZE, N_EMBED, 20
    self.wt_embedding = nn.Linear(4, self.dim // 2)
    self.wt2_embedding = nn.Embedding(self.vocab_size, self.dim // 2)
    self.wp_embedding = nn.Embedding(self.seq_len, self.dim)
    self.h = nn.Sequential(*[TransformerBlock(self.dim, 4, self.seq_len) for _ in range(4)])
    self.layer_norm_f = nn.LayerNorm(self.dim)
    self.lm_head = nn.Linear(self.dim, self.vocab_size, bias=False)

    for param in self.parameters():
      param.requires_grad = False

  def __call__(self, states:Tensor, tokens:Tensor) -> Dict[str,Tensor]:
    allpos = torch.arange(0, self.seq_len, device=states.device).reshape(1, -1)
    tok_emb = self.wt_embedding(states)
    tok2_emb = self.wt2_embedding(tokens)
    tok_emb = torch.cat([tok_emb, tok2_emb], dim=-1)
    pos_emb = self.wp_embedding(allpos)

    h = tok_emb + pos_emb
    h = self.h(h)
    h = self.layer_norm_f(h)

    return {
      "logits": self.lm_head(h),
      "h": h
    }

  def load_from_onnx(self, onnx_model: Union[str, Path]):
    model = onnx.load(str(onnx_model))
    onnx_weights = {init.name: numpy_helper.to_array(init) for init in model.graph.initializer}

    state_dict = {}

    for k, v in onnx_weights.items():
        # remove transformer. from k
        k = k.lstrip("transformer.")

        # filtering
        if "attn.bias" in k: continue

        # transpose matmul weights
        if "x::MatMul" in k: v = v.transpose()

        # conversions
        if k == "x::MatMul_540": k = "wt_embedding.weight"
        for i, s in enumerate([542, 549, 556, 563]):
          if k == f"x::MatMul_{s+0}": k = f"h.{i}.attn.c_attn.weight"
          if k == f"x::MatMul_{s+4}": k = f"h.{i}.attn.c_proj.weight"
          if k == f"x::MatMul_{s+5}": k = f"h.{i}.mlp.c_fc.weight"
          if k == f"x::MatMul_{s+6}": k = f"h.{i}.mlp.c_proj.weight"
        if k == "x::MatMul_570": k = "lm_head.weight"

        state_dict[k] = torch.tensor(v)

    self.load_state_dict(state_dict, strict=False)

    # check against og model
    states = torch.randn((1, 20, 4), dtype=torch.float32)
    tokens = torch.randint(0, 1024, size=(1, 20), dtype=torch.int64)
    out_torch = self(states=states, tokens=tokens)["logits"]

    # compare output
    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    options.inter_op_num_threads = 1
    options.log_severity_level = 3
    with open(onnx_model, "rb") as f:
      ort_sess= ort.InferenceSession(f.read(), options, ['CPUExecutionProvider'])

    input_data = {
      "states": states.numpy(),
      "tokens": tokens.numpy()
    }
    outputs_ort = ort_sess.run(None, input_data)[0]

    print('max diff: ', torch.max(torch.abs(torch.tensor(outputs_ort - out_torch.detach().numpy()))))
    print('mean diff:', torch.mean(torch.abs(torch.tensor(outputs_ort - out_torch.detach().numpy()))))
    print('all close atol 1e-7: ', np.allclose(outputs_ort, out_torch.detach().numpy(), atol=1.0e-7))


class Attention(nn.Module):
  def __init__(self, dim, n_heads, seq_len, causal:bool=True):
    super().__init__()
    self.layer_norm = nn.LayerNorm(dim)
    self.c_attn = nn.Linear(dim, 3*dim, bias=False)
    self.c_proj = nn.Linear(dim, dim, bias=False)
    self.n_heads = n_heads
    self.dim = dim
    self.head_dim = dim // n_heads
    self.seq_len = seq_len
    self.causal = causal

  def __call__(self, x:Tensor):
    b, t = x.shape[0], x.shape[1]
    x = self.layer_norm(x)
    xqkv = self.c_attn(x)
    xq, xk, xv = xqkv.chunk(3, dim=2)
    xq, xk, xv = xq.reshape(b, t, self.n_heads, self.head_dim), xk.reshape(b, t, self.n_heads, self.head_dim), xv.reshape(b, t, self.n_heads, self.head_dim)

    xq, xk, xv = xq.transpose(1, 2), xk.transpose(1, 2), xv.transpose(1, 2)
    # mask = torch.tril(torch.ones((self.seq_len, self.seq_len))).to(x.device)
    attn = nn.functional.scaled_dot_product_attention(xq, xk, xv, is_causal=self.causal).transpose(1, 2).reshape(x.shape)
    return self.c_proj(attn)


class FeedForward(nn.Module):
  def __init__(self, dim, hidden_dim):
    super().__init__()
    self.layer_norm = nn.LayerNorm(dim)
    self.c_fc = nn.Linear(dim, hidden_dim, bias=False)
    self.c_proj = nn.Linear(hidden_dim, dim, bias=False)

  def __call__(self, x:Tensor):
    return self.c_proj(nn.functional.gelu(self.c_fc(self.layer_norm(x))))


class TransformerBlock(nn.Module):
  def __init__(self, dim, n_heads, seq_len, causal:bool=True):
    super().__init__()
    self.attn = Attention(dim, n_heads, seq_len, causal)
    self.mlp = FeedForward(dim, 4*dim)

  def __call__(self, x:Tensor):
    h = x + self.attn(x)
    return h + self.mlp(h)


if __name__ == "__main__":
  sim_model = SimModel()
  sim_model.load_from_onnx("models/tinyphysics.onnx")

  B, T = 4, 20
  dummy_inputs = TensorDict({
    'plan_states': torch.randn(B,T,3),
    'plan_tokens': torch.randint(VOCAB_SIZE, (B,T)),
    'h': torch.randn(B, N_EMBED)
  })
  critic = Actor(20)
  critic(dummy_inputs)
