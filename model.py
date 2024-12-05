# https://github.com/wozeparrot/comma_controls_challenge_tinygrad/blob/main/sim_model.py
from torch import Tensor, nn
import torch
import numpy as np
import onnx
from pathlib import Path
from typing import Union, Dict, Optional
from onnx import numpy_helper
import onnxruntime as ort


class PlanModel(nn.Module):
  def __init__(self, plan_steps: int, dim: int, vocab_size: int):
    super().__init__()
    self.vocab_size, self.dim, self.plan_steps = vocab_size, dim, plan_steps

    self.wt_embedding = nn.Linear(3, self.dim // 2)
    self.wt2_embedding = nn.Embedding(self.vocab_size, self.dim // 2)
    self.wp_embedding = nn.Embedding(self.plan_steps, self.dim)
    self.h = nn.Sequential(*[TransformerBlock(self.dim, 4, self.plan_steps, causal=False) for _ in range(4)])
    self.layer_norm_f = nn.LayerNorm(self.dim)

  def forward(self, plan_states:Tensor, plan_tokens:Tensor) -> Tensor:
    B, T, _, _ = plan_states.shape
    allpos = torch.arange(0, self.plan_steps, device=plan_states.device).reshape(1, -1)
    tok_emb = self.wt_embedding(plan_states)
    tok2_emb = self.wt2_embedding(plan_tokens)
    tok_emb = torch.cat([tok_emb, tok2_emb], dim=-1)
    pos_emb = self.wp_embedding(allpos)

    h = tok_emb + pos_emb
    h = self.h(h.view(B*T, self.plan_steps, -1)).view(B, T, self.plan_steps, -1)
    h = self.layer_norm_f(h)
    return torch.mean(h, dim=-2) # (B, T, self.dim)


class SimModelWithCritic(nn.Module):
  def __init__(self, plan_steps: int, onnx_model: Optional[Union[str, Path]]=None):
    super().__init__()
    self.sim_model = SimModel()
    if onnx_model is not None:
      self.sim_model.load_from_onnx(onnx_model)

    self.plan_model = PlanModel(plan_steps, self.sim_model.dim, self.sim_model.vocab_size)
    self.critic_head = nn.Sequential(
      FeedForward(self.sim_model.dim*2, self.sim_model.dim*2),
      nn.Linear(self.sim_model.dim*2, 1)
    )

  def forward(self, states:Tensor, tokens:Tensor, plan_states:Tensor, plan_tokens:Tensor) -> Dict[str,Tensor]:
    sim_out = self.sim_model(states, tokens)
    h_plan = self.plan_model(plan_states, plan_tokens)

    h = torch.cat([sim_out["h"], h_plan], dim=-1)
    out = self.critic_head(h)

    return {
      "logits": sim_out["logits"],
      "out": out,
    }


class SimModel(nn.Module):
  def __init__(self):
    super().__init__()
    self.vocab_size, self.dim, self.seq_len = 1024, 128, 20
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
