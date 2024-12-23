# modified from pqn: https://docs.cleanrl.dev/rl-algorithms/pqn/#pqnpy
import os
import random
import time
from dataclasses import dataclass

import numpy as np
import tyro
from tqdm import trange
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import wandb

from env import Env, PLAN_STEPS
from model import Critic
from tinyphysics import STEER_RANGE

@dataclass
class Args:
  track: bool = True
  # algorithm specific arguments
  total_timesteps: int = 3_500_000
  learning_rate: float = 1e-3
  num_steps: int = 20 # TODO can't be anything else?
  num_envs: int = 256 # number of parallel rollouts
  anneal_lr: bool = True
  max_grad_norm: float = 10.0 # gradient clipping TODO ablate?


def linear_schedule(start_e: float, end_e: float, duration: int, t: int):
  slope = (end_e - start_e) / duration
  return max(slope * t + start_e, end_e)


class Writer:
  def __init__(self, args):
    self.track = args.track
    if args.track:
      wandb.init(
        project="controls_challenge_rl",
        config=vars(args),
        monitor_gym=True,
      )
  def log(self, to_log: dict, global_step: int):
    if self.track:
      wandb.log({**to_log, 'global_step': global_step})
    else:
      print(to_log)


if __name__ == "__main__":
  args = tyro.cli(Args)
  args.batch_size = int(args.num_envs * args.num_steps)
  args.num_iterations = args.total_timesteps // args.batch_size

  device = torch.device("cuda")
  writer = Writer(args)

  # env setup
  env = Env(N_envs=args.num_envs, max_steps=args.num_steps)

  # agent setup
  actor = Critic(PLAN_STEPS, bounds=STEER_RANGE[1]).to(device)
  actor_optimizer = optim.RAdam(actor.parameters(), lr=args.learning_rate)

  # training
  global_step = 0

  for iteration in trange(1, args.num_iterations + 1):
    if args.anneal_lr:
      frac = 1.0 - (iteration - 1.0) / args.num_iterations
      lrnow = frac * args.learning_rate
      actor_optimizer.param_groups[0]["lr"] = lrnow
      writer.log({'lr': lrnow}, global_step=global_step)

    next_obs = env.reset()
    next_obs = next_obs.to(device)

    # storage setup
    actions = torch.zeros((args.num_steps, args.num_envs, 1), dtype=torch.float32).to(device) # attached actions
    states = torch.zeros((args.num_steps, args.num_envs, 3), dtype=torch.float32).to(device)
    lataccels = torch.zeros((args.num_steps, args.num_envs),dtype=torch.long).to(device)
    desired_lataccels = torch.zeros((args.num_steps, args.num_envs), dtype=torch.long)

    for step in range(0, args.num_steps):
      global_step += args.num_envs

      # TODO: exploration noise?
      action = actor(next_obs)

      desired_latacel = next_obs['plan_tokens'][:, 0] # TODO is this off by one?
      lataccel = env.lataccel_history[:, -1]
      state = env.data['states'][:, env.step_idx]

      actions[step] = action # (B, T, 1)
      states[step] = state
      desired_lataccels[step] = desired_latacel.to(torch.long)

      next_obs, reward, _ = env.step(action)

    # TODO minibatch?
    actor_optimizer.zero_grad()

    # run actions through the sim model
    context_state = torch.cat((actions, states.cuda().detach()), dim=2) # TODO replace cuda w/ device, check what actually needs to be detached
    logits = env.sim_model(context_state.transpose(1,0), lataccels.transpose(1,0).cuda())['logits'] / 0.8

    # compute cross entropy with desired lataccel
    actor_loss = torch.nn.functional.cross_entropy(logits.view(args.batch_size, -1), desired_lataccels.transpose(1,0).reshape(args.batch_size).cuda())

    actor_loss.backward()
    nn.utils.clip_grad_norm_(actor.parameters(), args.max_grad_norm)
    actor_optimizer.step()
    writer.log({'actor_loss': actor_loss.cpu().item()}, global_step=global_step)

  torch.save(actor.state_dict(), 'models/actor.pt')
