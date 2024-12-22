from pathlib import Path
from tinyphysics import CONTEXT_LENGTH, get_data, DATASET_PATH, COST_END_IDX, LataccelTokenizer, MAX_ACC_DELTA, CONTROL_START_IDX
from tqdm import trange
from model import SimModel
import torch
import numpy as np
import random
from tensordict import TensorDict


PLAN_STEPS = 20 # same as context
MIN_LEN = COST_END_IDX+PLAN_STEPS # discard episodes if they have less steps for simplicity


def load_segment(file):
  data = get_data(file)
  len_data = len(data['roll_lataccel'])
  if len_data < MIN_LEN:
    print(f'Skipping {file}, too short: {len_data}<{MIN_LEN}')
    return None
  else: # truncate to min len
    data = {k:np.array(v[:MIN_LEN]) for k,v in data.items()}

  tokenizer = LataccelTokenizer()

  # tokenize target lataccels
  target_tokens = tokenizer.encode(data['target_lataccel'])

  # get the states (action, roll, v_ego, a_ego)
  states = np.stack([
      data['roll_lataccel'],
      data['v_ego'],
      data['a_ego'],
  ], axis=1) # (T, 3)

  # get the plan for each step
  T = states.shape[0]
  plan_states = np.array([states[i+1:i+1+PLAN_STEPS] for i in range(T-PLAN_STEPS)])
  plan_tokens = np.array([target_tokens[i+1:i+1+PLAN_STEPS] for i in range(T-PLAN_STEPS)])

  states = states[:-PLAN_STEPS]
  target_tokens = target_tokens[:-PLAN_STEPS]

  segment = {
    "states": states.astype(np.float32), # (T, 3)
    "target_lataccel": target_tokens, # (T)
    "steer_command": np.expand_dims(data['steer_command'][:-PLAN_STEPS].astype(np.float32), -1), # (T, 1)
    "plan_states": plan_states.astype(np.float32), # (T, 20, 3)
    "plan_tokens": plan_tokens, # (T, 20)
  }
  return segment


class Env:
  def __init__(self, N_envs: int, root_dir: Path = DATASET_PATH, val: bool = False, max_steps=COST_END_IDX):
    self.N_envs = N_envs
    self.max_steps = max_steps

    files = sorted(list(root_dir.iterdir()))
    val_len = 5000 # 5k first segments is the test set
    self.files = files[:val_len] if val else files[val_len:]

    # setup the sim model
    self.sim_model = SimModel()
    self.sim_model.load_from_onnx("./models/tinyphysics.onnx")
    self.sim_model = self.sim_model.cuda()

    self.tokenizer = LataccelTokenizer()

  def step(self, actions: torch.Tensor):
    logits = self._run_model(actions)['logits'][:, -1] / 0.8
    new_tokens = torch.distributions.Categorical(logits=logits).sample()
    # clip accel delta
    pred = self.tokenizer.decode(new_tokens.cpu().numpy())
    current_lataccel = self.tokenizer.decode(self.lataccel_history[:, -1].cpu().numpy())
    pred = np.clip(pred, current_lataccel - MAX_ACC_DELTA, current_lataccel + MAX_ACC_DELTA)
    new_tokens = torch.from_numpy(self.tokenizer.encode(pred))
    self.lataccel_history = torch.cat((self.lataccel_history, new_tokens.unsqueeze(-1).cpu()), dim=1)

    self.step_idx += 1

    # compute reward
    target_lataccel = self.tokenizer.decode(self.data['target_lataccel'][:, self.step_idx].numpy())
    current_lataccel = self.tokenizer.decode(self.lataccel_history[:, -1].numpy())
    tracking_error = (target_lataccel - current_lataccel)**2
    rewards = torch.from_numpy(np.exp((-tracking_error / 0.08))).reshape(-1, 1) # (N_envs, 1)

    obs = self._get_obs()
    done = torch.Tensor([(self.step_idx == self.start+self.max_steps-1 or self.step_idx == COST_END_IDX-1)] * self.N_envs).view(-1, 1) # (N_envs, 1)

    return obs, rewards, done

  def _run_model(self, actions):
    context_states = self.data['states'][:, self.step_idx-CONTEXT_LENGTH:self.step_idx]

    # to avoid inplace operation which breaks the graph
    context_actions = self.action_history[:, self.step_idx-CONTEXT_LENGTH+1:self.step_idx].cuda().detach()
    context_actions = torch.cat((context_actions, actions.unsqueeze(1)), dim=1)

    # inplace action to keep history
    self.action_history = torch.cat((self.action_history.cuda().detach(), actions.unsqueeze(1).detach()), dim=1)

    context_state = torch.cat((context_actions, context_states.cuda().detach()), dim=2)
    context_tokens = self.lataccel_history[:, self.step_idx-CONTEXT_LENGTH:self.step_idx]
    # TODO do we need to del to unload from gpu?
    return self.sim_model(context_state, context_tokens.cuda())

  def _get_obs(self):
    # rerun sim model with decoded lataccel and action to embed current state for actor/critic
    h = self._run_model(self.action_history[:, -1])['h']

    obs =  TensorDict({
      "plan_tokens": self.data['plan_tokens'][:, self.step_idx].cuda(), # (N_envs, 20)
      "plan_states": self.data['plan_states'][:, self.step_idx].cuda(), # (N_envs, 20, 3)
      "h": h[:, -1, :] # (N_envs, n_embed)
    }, batch_size=[self.N_envs])
    return obs

  def reset(self):
    self.start = np.random.randint(CONTEXT_LENGTH, CONTROL_START_IDX) # start with a full context
    self.step_idx = self.start

    # load data for N parallels episodes
    # TODO cleanup
    segments = []
    while len(segments) < self.N_envs:
      s = load_segment(random.sample(self.files, 1)[0])
      if s is not None:
        segments.append(s)

    keys = segments[0].keys()
    data = {k: np.stack([s[k] for s in segments], axis=0) for k in keys}

    # convert to torch
    self.data = {k: torch.from_numpy(data[k]) for k in keys}
    self.lataccel_history = self.data['target_lataccel'][:, :self.step_idx].clone()
    self.action_history = self.data['steer_command'][:, :self.step_idx].clone().cuda()

    return self._get_obs()

if __name__ == "__main__":
  env = Env(4)
  obs = env.reset()
  print(f'obs.shape: {obs.shape}')
  for k,v in obs.items():
    print(f'{k}: {v.shape}')
  env.step(torch.randn(4, 1).cuda())
