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
torch.autograd.set_detect_anomaly(True)

@dataclass
class Args:
  track: bool = True
  # algorithm specific arguments
  total_timesteps: int = 500000
  learning_rate: float = 2.5e-4
  num_envs: int = 4 # number of parallel rollouts
  num_steps: int = 128 # the number of steps to run for each environment per update
  num_minibatches: int = 4
  update_epochs: int = 128 # the K epochs to update the policy
  anneal_lr: bool = True
  gamma: float = 0.99
  max_grad_norm: float = 10.0 # gradient clipping
  q_lambda: float = 0.65


# def layer_init(layer, std=np.sqrt(2), bias_const=0.0):
#   torch.nn.init.orthogonal_(layer.weight, std)
#   torch.nn.init.constant_(layer.bias, bias_const)
#   return layer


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
  args.minibatch_size = int(args.batch_size // args.num_minibatches)
  args.num_iterations = args.total_timesteps // args.batch_size

  device = torch.device("cuda")
  writer = Writer(args)

  # env setup
  env = Env(args.num_envs)

  # agent setup
  q_network = Critic(PLAN_STEPS).to(device)
  actor = Critic(PLAN_STEPS).to(device)
  q_optimizer = optim.RAdam(q_network.parameters(), lr=args.learning_rate)
  actor_optimizer = optim.RAdam(actor.parameters(), lr=args.learning_rate)

  # start the game
  global_step = 0
  start_time = time.time()
  next_obs = env.reset()
  next_obs = next_obs.to(device)
  next_done = torch.zeros(args.num_envs).to(device)

  # storage setup
  obs = torch.stack([torch.zeros_like(next_obs) for _ in range(args.num_steps)])
  rewards = torch.zeros((args.num_steps, args.num_envs)).to(device)
  dones = torch.zeros((args.num_steps, args.num_envs)).to(device)
  values = torch.zeros((args.num_steps, args.num_envs)).to(device)

  for iteration in trange(1, args.num_iterations + 1):
    # Annealing the rate if instructed to do so.
    if args.anneal_lr:
      frac = 1.0 - (iteration - 1.0) / args.num_iterations
      lrnow = frac * args.learning_rate
      q_optimizer.param_groups[0]["lr"] = lrnow
      actor_optimizer.param_groups[0]["lr"] = lrnow

    for step in trange(0, args.num_steps):
      global_step += args.num_envs
      obs[step] = next_obs
      dones[step] = next_done

      with torch.no_grad():
        values[step] = q_network(next_obs).squeeze(-1)

      if torch.any(next_done):
        rewards[step] = torch.zeros(args.num_envs).to(device)
        next_obs = env.reset().to(device)
        next_done = next_done = torch.zeros(args.num_envs).to(device)
        continue
      else:
        # TODO: exploration?
        action = actor(next_obs)

      # execute the game and log data
      next_obs, reward, next_done = env.step(action)
      rewards[step] = reward.squeeze(-1).to(device).detach()
      next_done = next_done.squeeze(-1).to(device).detach()

    # Compute Q(lambda) targets
    with torch.no_grad():
      returns = torch.zeros_like(rewards).to(device)
      for t in reversed(range(args.num_steps)):
        if t == args.num_steps - 1:
          next_value = q_network(next_obs).squeeze(-1)
          nextnonterminal = 1.0 - next_done
          returns[t] = rewards[t] + args.gamma * next_value * nextnonterminal
        else:
          nextnonterminal = 1.0 - dones[t + 1]
          next_value = values[t + 1]
          returns[t] = rewards[t] + args.gamma * (
            args.q_lambda * returns[t + 1] + (1 - args.q_lambda) * next_value * nextnonterminal
          )

    # flatten the batch
    writer.log({'lambda_returns': returns.mean().cpu().item()}, global_step=global_step)
    b_obs = torch.cat([obs[i] for i in range(obs.shape[0])], dim=0)
    b_returns = returns.reshape(-1)

    # Optimizing the Q-network
    b_inds = np.arange(args.batch_size)
    for epoch in trange(args.update_epochs):
      np.random.shuffle(b_inds)
      for start in range(0, args.batch_size, args.minibatch_size):
        end = start + args.minibatch_size
        mb_inds = b_inds[start:end]

        old_val = q_network(b_obs[mb_inds].detach()).squeeze(-1)
        loss = F.mse_loss(b_returns[mb_inds], old_val)

        # optimize the model
        q_optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(q_network.parameters(), args.max_grad_norm)
        q_optimizer.step()
        writer.log({'q_network_loss': loss.cpu().item()}, global_step=global_step)

    # TODO warmup?
    actor_optimizer.zero_grad()
    actor_loss = -q_network(b_obs).mean() # max value
    actor_loss.backward()
    nn.utils.clip_grad_norm_(actor.parameters(), args.max_grad_norm)
    actor_optimizer.step()
    writer.log({'actor_loss': actor_loss.cpu().item()}, global_step=global_step)

    # writer.add_scalar("losses/td_loss", loss, global_step)
    # writer.add_scalar("losses/q_values", old_val.mean().item(), global_step)
    # print("SPS:", int(global_step / (time.time() - start_time)))
    # writer.add_scalar("charts/SPS", int(global_step / (time.time() - start_time)), global_step)
