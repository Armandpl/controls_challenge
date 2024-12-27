from env import load_segment
from model import SimModel
import torch
from tinyphysics import VOCAB_SIZE, CONTEXT_LENGTH, LataccelTokenizer, MAX_ACC_DELTA, DEL_T, LAT_ACCEL_COST_MULTIPLIER, STEER_RANGE
from tqdm import trange
import matplotlib.pyplot as plt
import numpy as np


def decode_next_token(logits, current_lataccel_tokens):
  # logits shape: (b, VOCAB_SIZE)
  # current_lataccel_tokens shape: (b,)
  tokenizer = LataccelTokenizer()
  new_tokens = torch.distributions.Categorical(logits=logits).sample() # (b, 1)
  preds = tokenizer.decode(new_tokens.cpu().numpy()) # (b ,1)
  current_lataccel = tokenizer.decode(current_lataccel_tokens.cpu().numpy())
  preds = np.clip(preds, current_lataccel - MAX_ACC_DELTA, current_lataccel + MAX_ACC_DELTA)
  return torch.from_numpy(tokenizer.encode(preds)) # (b,)


# can we even optimize the actions?
if __name__ == "__main__":
  N_it = 100
  N_TRAJ = 8
  LR = 1e-1/N_TRAJ # TODO double check where to divide. loss or grads
  seg = load_segment('./data/00000.csv')

  sim_model = SimModel()
  sim_model.load_from_onnx('./models/tinyphysics.onnx')
  sim_model = sim_model.cuda()

  states = torch.from_numpy(seg['states']).cuda().unsqueeze(0)
  print(f'states shape: {states.shape}')
  target_lataccels = torch.Tensor(seg['target_lataccel']).cuda().unsqueeze(0).to(torch.long)
  b,t = states.shape[0:2]
  t = 150 # shorten for testing

  actions = torch.randn(b,t,1).cuda()
  optimized_actions = torch.randn(b,t,1).cuda()
  optimized_actions[:, :CONTEXT_LENGTH] = torch.from_numpy(seg['steer_command']).unsqueeze(0)[:, :CONTEXT_LENGTH].cuda()
  actions.requires_grad_() # this makes it a leaf tensor properly
  opt = torch.optim.Adam([actions])

  lataccel_history = torch.Tensor(seg['target_lataccel']).unsqueeze(0).to(torch.long)

  for step_idx in trange(CONTEXT_LENGTH-1, t-CONTEXT_LENGTH):
    # rollout N_traj parallel trajectories and optimize the action to be good for all of them
    # = good for all sampled noise
    batched_lataccel_history = lataccel_history[:, step_idx-CONTEXT_LENGTH+1:step_idx+CONTEXT_LENGTH+1].expand((N_TRAJ, CONTEXT_LENGTH*2)).clone()
    # shifted by 1
    batched_targets = target_lataccels[:, step_idx-CONTEXT_LENGTH+2:step_idx+CONTEXT_LENGTH+2].expand((N_TRAJ, CONTEXT_LENGTH*2))

    # we're optimizing the action at {step_idx}
    all_actions = torch.cat((optimized_actions[:, :step_idx], actions[:, step_idx:]), dim=1)

    # allow rollouts to diverge after action at {step_idx}
    rollout_actions = torch.randn((N_TRAJ, CONTEXT_LENGTH-1, 1)).cuda()
    rollout_actions.requires_grad_()
    rollout_opt = torch.optim.Adam([rollout_actions])

    for rollout_step in range(CONTEXT_LENGTH):
      current_states = states[:, step_idx-CONTEXT_LENGTH+rollout_step+1:step_idx+rollout_step+1]
      context_lataccels = batched_lataccel_history[:,rollout_step:rollout_step+CONTEXT_LENGTH]
      context_targets = batched_targets[:,rollout_step:rollout_step+CONTEXT_LENGTH]

      opt.param_groups[0]["lr"] = LR
      rollout_opt.param_groups[0]["lr"] = LR

      for it in range(N_it):
        # frac = 1.0 - (it - 1.0) / N_it
        # lrnow = frac * LR
        frac = it / N_it
        lrnow = (np.cos(frac*np.pi) + 1) * LR / 2
        opt.param_groups[0]["lr"] = lrnow
        rollout_opt.param_groups[0]["lr"] = lrnow

        # frozen past actions + current action
        current_actions = all_actions[:, step_idx-CONTEXT_LENGTH+1:step_idx+1]

        # repeat actions while retaining gradients
        current_actions = current_actions.expand((N_TRAJ, current_actions.shape[1], 1))
        current_actions = torch.cat((current_actions, rollout_actions), dim=1)
        current_actions = current_actions[:, rollout_step:rollout_step+CONTEXT_LENGTH]

        _,t,n = current_states.shape
        context_states = torch.cat((current_actions, current_states.expand((N_TRAJ, t, n))), axis=-1)

        # get logits for current context
        logits = sim_model(context_states, context_lataccels.cuda())['logits'] / 0.8

        token_loss = torch.nn.functional.cross_entropy(logits.view(N_TRAJ*CONTEXT_LENGTH, -1), context_targets.reshape(N_TRAJ*CONTEXT_LENGTH))
        # backwards of expand/broadcast is sum
        token_loss = token_loss # / N_TRAJ

        continuity_cost = torch.mean((actions[:, step_idx] - optimized_actions[:, step_idx-1])**2)

        loss = token_loss + continuity_cost * 5

        opt.zero_grad()
        rollout_opt.zero_grad()
        loss.backward()
        # if it==0:
        #   print(f'action grad norm at rollout_step {rollout_step}: {actions.grad[:, step_idx]}')
        opt.step()
        rollout_opt.step()

      if rollout_step != CONTEXT_LENGTH-1:
        batched_lataccel_history[:, rollout_step+CONTEXT_LENGTH] = decode_next_token(logits[:, -1], batched_lataccel_history[:, rollout_step+CONTEXT_LENGTH-1])

    # save the optimized action
    optimized_actions[:, step_idx] = np.clip(float(actions[:, step_idx].detach()), STEER_RANGE[0], STEER_RANGE[1])
    # optimized_actions[:, step_idx] = float(actions[:, step_idx].detach())
    print(f'action at t={step_idx}: {actions[:, step_idx]}')
    # decode a single next token
    current_states = states[:, step_idx-CONTEXT_LENGTH+1:step_idx+1]
    current_actions = all_actions[:, step_idx-CONTEXT_LENGTH+1:step_idx+1]
    context_lataccels = lataccel_history[:,step_idx-CONTEXT_LENGTH+1:step_idx+1]
    context_states = torch.cat((current_actions, current_states), axis=-1)
    logits = sim_model(context_states, context_lataccels.cuda())['logits'] / 0.8
    lataccel_history[:, step_idx+1] = decode_next_token(logits[:, -1], context_lataccels[:, -1])

    # plot the rollout
    tokenizer = LataccelTokenizer()
    lataccels_to_plot = tokenizer.decode(lataccel_history.numpy())[0]
    target_lataccels_to_plot = tokenizer.decode(target_lataccels.cpu().numpy())[0]
    actions_to_plot = optimized_actions.detach().cpu().numpy()[0]

    rollout_actions_to_plot = rollout_actions.detach().cpu().numpy() # (N_TRAJ, 19)
    rollout_lataccels = tokenizer.decode(batched_lataccel_history.detach().cpu().numpy())[:, CONTEXT_LENGTH:] # (N_TRAJ, CONTEXT_LENGTH)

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
    for rollout_actions in rollout_actions_to_plot:
      plt.plot(np.arange(step_idx+1, step_idx+CONTEXT_LENGTH), rollout_actions, alpha=0.2, color='gray')
    plt.title('Actions')
    plt.grid(True)
    plt.ylim(STEER_RANGE[0], STEER_RANGE[1])

    plt.tight_layout()
    plt.savefig(f'vid/{str(step_idx).zfill(4)}.png')
    # plt.savefig('plot.png')
    plt.close()

  # compute score
  lat_accel_cost = np.mean((target_lataccels_to_plot - lataccels_to_plot)**2) * 100
  jerk_cost = np.mean((np.diff(lataccels_to_plot) / DEL_T)**2) * 100
  total_cost = (lat_accel_cost * LAT_ACCEL_COST_MULTIPLIER) + jerk_cost
  print({'lataccel_cost': lat_accel_cost, 'jerk_cost': jerk_cost, 'total_cost': total_cost})
  print(f'min action: {np.min(actions_to_plot)}, max action: {np.max(actions_to_plot)}, mean action: {np.mean(actions_to_plot)}')
