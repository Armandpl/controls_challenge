from env import load_segment
from model import SimModel, Actor
import torch
from tinyphysics import VOCAB_SIZE, CONTEXT_LENGTH, LataccelTokenizer, MAX_ACC_DELTA, DEL_T, LAT_ACCEL_COST_MULTIPLIER, STEER_RANGE
from tqdm import trange
import matplotlib.pyplot as plt
import numpy as np
from tensordict import TensorDict

from tqdm import trange
from pathlib import Path

FUTURE_LENGTH = CONTEXT_LENGTH
N_TRAJ = 64 # parallel imagined episodes
LR = 1e-3 / N_TRAJ
MAX_DIFF = 0.8
MAX_RETRIES = 20 # how may restarts of the episode


def learn_step(
  sim_model: SimModel,
  actor: Actor,
  opt,
  context_tokens, # (20, 3)
  context_actions, # (20, 1)
  states, # (20*2, 3) # contains actions, include context and future states
  plan_tokens, # (20*2,20,3)
  plan_states, # (20*2,20,3) # doesn't contain actions
):
  # core learning loop:
  # 1. get policy action A
  A = actor(
    context_tokens=context_tokens, # offset by one in the future wrt states bc we don't have the current action, we're predicting it
    context_states=torch.cat((context_actions[:CONTEXT_LENGTH], states[:CONTEXT_LENGTH]), dim=-1),
    plan_tokens=plan_tokens[CONTEXT_LENGTH-1], # TODO this the right index?
    plan_states=plan_states[CONTEXT_LENGTH-1])

  # 2. expand to N_TRAJ and rollout with the same policy
  b_tokens = torch.cat(( # include context tokens + tokens we'll decode
    context_tokens.clone().expand(N_TRAJ, -1),
    torch.zeros(N_TRAJ, CONTEXT_LENGTH, dtype=torch.long, device=context_tokens.device)), dim=1)
  b_states = states.clone().expand(N_TRAJ, -1, -1) # (T, 3) -> (B, T, 3)
  b_actions = torch.cat((context_actions.detach(), A), dim=0).expand(N_TRAJ, -1, -1) # don't clone this one we need the gradients to flow

  # also expand plans
  b_plan_tokens = plan_tokens.expand(N_TRAJ, -1, -1)
  b_plan_states = plan_states.expand(N_TRAJ, -1, -1, -1)

  loss = 0.
  for step_idx in range(CONTEXT_LENGTH, CONTEXT_LENGTH*2):
    # decode next tokens
    b_states_with_actions = torch.cat((b_actions[:, -CONTEXT_LENGTH:], b_states[:,step_idx-CONTEXT_LENGTH:step_idx]), dim=-1)
    logits = sim_model(
      states=b_states_with_actions,
      tokens=b_tokens[:, step_idx-CONTEXT_LENGTH:step_idx])['logits'][:, -1]

    # compute loss
    loss += torch.nn.functional.cross_entropy(
      logits,
      b_plan_tokens[:, step_idx, 0]
    ) / CONTEXT_LENGTH

    b_tokens[:, step_idx] = decode_next_token(logits, b_tokens[:,step_idx-1])

    # choose next actions
    next_actions = actor(
      context_tokens=b_tokens[:, step_idx-CONTEXT_LENGTH+1:step_idx+1],
      # context_states=b_states[:, step_idx-CONTEXT_LENGTH+1:step_idx+1],
      context_states=b_states_with_actions, # TODO double check
      plan_tokens=b_plan_tokens[:, step_idx],
      plan_states=b_plan_states[:, step_idx]).unsqueeze(-1).detach()
    b_actions = torch.cat((b_actions, next_actions), dim=1)

  # update policy
  opt.zero_grad()
  loss.backward()
  grad_norm = torch.nn.utils.clip_grad_norm_(actor.parameters(), float('inf'))
  print(f'grad norm: {grad_norm}')
  print(f'loss: {loss}')
  opt.step()

  # re-choose action with updated policy?
  A = actor(
    context_tokens=context_tokens, # offset by one in the future wrt states bc we don't have the current action, we're predicting it
    context_states=torch.cat((context_actions[:CONTEXT_LENGTH], states[:CONTEXT_LENGTH]), dim=-1),
    plan_tokens=plan_tokens[CONTEXT_LENGTH-1], # TODO this the right index?
    plan_states=plan_states[CONTEXT_LENGTH-1])

  return A, b_tokens[:, CONTEXT_LENGTH:] # also return b_tokens for plotting imagined trajectories


def main():
  # setup models and opt
  device = torch.device('cuda')
  sim_model = SimModel()
  sim_model.load_from_onnx('./models/tinyphysics.onnx')
  sim_model = sim_model.to(device)
  actor = Actor(CONTEXT_LENGTH).to(device)
  tokenizer = LataccelTokenizer()

  plot_output_dir = Path("vid")
  plot_count = 0

  opt = torch.optim.AdamW(actor.parameters(), lr=LR)

  # setup data, for now single segment # TODO batch it
  seg = load_segment('./data/00000.csv')
  # segment = {
  #   "states": states.astype(np.float32), # (T, 3)
  #   "target_lataccel": target_tokens, # (T)
  #   "steer_command": np.expand_dims(data['steer_command'][:-PLAN_STEPS].astype(np.float32), -1), # (T, 1)
  #   "plan_states": plan_states.astype(np.float32), # (T, 20, 3)
  #   "plan_tokens": plan_tokens, # (T, 20)
  # }

  states = torch.Tensor(seg['states']).unsqueeze(0).to(device)
  plan_states = torch.Tensor(seg['plan_states']).unsqueeze(0).to(device)
  plan_tokens = torch.Tensor(seg['plan_tokens']).unsqueeze(0).to(torch.long).to(device)
  target_lataccels = torch.Tensor(seg['target_lataccel']).unsqueeze(0).to(torch.long).to(device)
  b,t = states.shape[0:2]

  actions = torch.Tensor(seg['steer_command']).unsqueeze(0).to(device)
  lataccel_history = torch.Tensor(seg['target_lataccel']).unsqueeze(0).to(torch.long).to(device) # will get overwritten

  # main loop
  for step_idx in range(MAX_RETRIES):
    for step_idx in trange(CONTEXT_LENGTH, t-FUTURE_LENGTH):
      next_action, imagined_trajectories = learn_step(
        sim_model,
        actor,
        opt,
        # TODO 0 index, no batching for now, single seg
        # TODO we index all those tensor the same way. make them a tensor dict and index once?
        context_tokens=lataccel_history[0, step_idx-CONTEXT_LENGTH:step_idx],
        context_actions=actions[0, step_idx-CONTEXT_LENGTH:step_idx],
        states=states[0, step_idx-CONTEXT_LENGTH:step_idx+CONTEXT_LENGTH],
        plan_tokens=plan_tokens[0, step_idx-CONTEXT_LENGTH:step_idx+CONTEXT_LENGTH],
        plan_states=plan_states[0, step_idx-CONTEXT_LENGTH:step_idx+CONTEXT_LENGTH],
      )
      # add action to history
      actions[:, step_idx] = next_action.detach()
      # decode token, add to history
      logits = sim_model(
        states=torch.cat((actions[0, step_idx-CONTEXT_LENGTH:step_idx], states[0, step_idx-CONTEXT_LENGTH:step_idx]), dim=-1),
        tokens=lataccel_history[0, step_idx-CONTEXT_LENGTH:step_idx])['logits'][:, -1]
      next_token = decode_next_token(logits, lataccel_history[0, step_idx-1])
      lataccel_history[0, step_idx] = next_token.to(device)

      plot_count = plot_step(step_idx, lataccel_history, target_lataccels, actions, imagined_trajectories, output_dir=plot_output_dir, plot_count=plot_count)

      # TODO if decoded token is too far off from target: terminate early
      diff = tokenizer.decode(next_token.cpu().numpy()) - tokenizer.decode(target_lataccels[0, step_idx].cpu().numpy())
      print(f'diff: {diff}')
      if abs(diff) > MAX_DIFF:
        break


def decode_next_token(logits, current_lataccel_tokens):
  # TODO check the clipping works
  # logits shape: (b, VOCAB_SIZE)
  # current_lataccel_tokens shape: (b,)
  tokenizer = LataccelTokenizer()
  new_tokens = torch.distributions.Categorical(logits=logits).sample() # (b, 1)
  preds = tokenizer.decode(new_tokens.cpu().numpy()) # (b ,1)
  current_lataccel = tokenizer.decode(current_lataccel_tokens.cpu().numpy())
  preds = np.clip(preds, current_lataccel - MAX_ACC_DELTA, current_lataccel + MAX_ACC_DELTA)
  return torch.from_numpy(tokenizer.encode(preds)) # (b,)


def plot_step(step_idx, lataccel_history, target_lataccels, actions, rollout_lataccels, output_dir:Path, plot_count):
  tokenizer = LataccelTokenizer()
  lataccels_to_plot = tokenizer.decode(lataccel_history[0].cpu().numpy())
  target_lataccels_to_plot = tokenizer.decode(target_lataccels[0].cpu().numpy())
  actions_to_plot = actions[0].cpu().numpy()

  rollout_lataccels = tokenizer.decode(rollout_lataccels.cpu().numpy())

  plt.figure(figsize=(10,7))
  plt.subplot(2,1,1)
  plt.plot(lataccels_to_plot, label='predicted')
  plt.plot(target_lataccels_to_plot, label='target')
  for rollout_lataccel in rollout_lataccels:
    plt.plot(np.arange(step_idx+1, step_idx+CONTEXT_LENGTH+1), rollout_lataccel, alpha=0.2, color='gray')
  plt.legend()
  plt.title('Lateral Acceleration')
  plt.grid(True)

  plt.subplot(2,1,2)
  plt.plot(actions_to_plot)
  plt.title('Actions')
  plt.grid(True)
  plt.ylim(STEER_RANGE[0], STEER_RANGE[1])

  plt.tight_layout()
  plt.savefig(output_dir / f'{str(plot_count).zfill(4)}.png')
  plt.close()
  return plot_count+1


if __name__ == "__main__":
  main()
