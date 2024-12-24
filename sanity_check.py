from env import load_segment
from model import SimModel
import torch
from tinyphysics import VOCAB_SIZE, CONTEXT_LENGTH, LataccelTokenizer, MAX_ACC_DELTA
from tqdm import trange
import matplotlib.pyplot as plt
import numpy as np

# can we even optimize the actions?
if __name__ == "__main__":
  N_it = 100
  LR = 1e-1
  seg = load_segment('./data/00000.csv')

  tokenizer = LataccelTokenizer()
  sim_model = SimModel()
  sim_model.load_from_onnx('./models/tinyphysics.onnx')
  sim_model = sim_model.cuda()

  states = torch.from_numpy(seg['states']).cuda().unsqueeze(0)
  print(f'states shape: {states.shape}')
  target_lataccels = torch.from_numpy(seg['target_lataccel']).cuda().unsqueeze(0)
  b,t = states.shape[0:2]
  # t = 100 # shorten for testing

  actions = torch.randn(b,t-CONTEXT_LENGTH,1).cuda()
  gt_actions = torch.from_numpy(seg['steer_command'])[0:CONTEXT_LENGTH].cuda().unsqueeze(0)
  actions.requires_grad_() # this makes it a leaf tensor properly
  opt = torch.optim.Adam([actions])

  lataccel_history = torch.from_numpy(seg['target_lataccel']).unsqueeze(0)

  for step_idx in trange(CONTEXT_LENGTH+1, t):
    opt.param_groups[0]["lr"] = LR

    context_lataccels = lataccel_history[:, step_idx-CONTEXT_LENGTH:step_idx]
    current_states = states[:, step_idx-CONTEXT_LENGTH:step_idx]
    for it in range(N_it):
      frac = 1.0 - (it - 1.0) / N_it
      lrnow = frac * LR
      opt.param_groups[0]["lr"] = lrnow

      current_actions = torch.cat((gt_actions, actions), dim=1)
      current_actions = current_actions[:, step_idx-CONTEXT_LENGTH:step_idx]

      context_states = torch.cat((current_actions, current_states), axis=-1)
      logits = sim_model(context_states, context_lataccels.cuda())['logits'] / 0.8

      current_target_lataccels = target_lataccels[:,step_idx-CONTEXT_LENGTH:step_idx]
      token_loss = torch.nn.functional.cross_entropy(logits.view(b*CONTEXT_LENGTH, -1), current_target_lataccels.view(b*CONTEXT_LENGTH))

      continuity_cost = torch.mean((current_actions[:, 1:] - current_actions[:, :-1])**2)
      loss = token_loss + continuity_cost * 1e1

      opt.zero_grad()
      loss.backward()
      opt.step()

      # decode the new tokens # TODO off by one
      new_tokens = torch.distributions.Categorical(logits=logits).sample()
      # new_tokens = torch.distributions.Categorical(logits=logits).mode
      pred = tokenizer.decode(new_tokens.cpu().numpy())
      current_lataccel = tokenizer.decode(lataccel_history[:, step_idx-CONTEXT_LENGTH:step_idx].cpu().numpy())
      pred = np.clip(pred, current_lataccel - MAX_ACC_DELTA, current_lataccel + MAX_ACC_DELTA)
      context_lataccels = torch.from_numpy(tokenizer.encode(pred))

    lataccel_history[:, step_idx-CONTEXT_LENGTH:step_idx] = context_lataccels

  # plot the rollout
  print(f"lataccel_history shape: {lataccel_history.shape}")
  print(f"target_lataccels shape: {target_lataccels.shape}")
  print(f"actions shape: {actions.shape}")
  print(f"gt_actions shape: {gt_actions.shape}")
  print(f"states shape: {states.shape}")
  print(f"context_states shape: {context_states.shape}")
  print(f"context_lataccels shape: {context_lataccels.shape}")
  print(f"logits shape: {logits.shape}")
  lataccels_to_plot = tokenizer.decode(lataccel_history.numpy())[0]
  target_lataccels_to_plot = tokenizer.decode(target_lataccels.cpu().numpy())[0]
  actions_to_plot = torch.cat((gt_actions, actions), dim=1)
  actions_to_plot = actions_to_plot.detach().cpu().numpy()[0]
  plt.figure(figsize=(10,7))
  plt.subplot(2,1,1)
  plt.plot(lataccels_to_plot, label='predicted')
  plt.plot(target_lataccels_to_plot, label='target')
  plt.legend()
  plt.title('Lateral Acceleration')
  plt.grid(True)

  plt.subplot(2,1,2)
  plt.plot(actions_to_plot)
  plt.title('Actions')
  plt.grid(True)

  plt.tight_layout()
  plt.savefig('plot.png')
