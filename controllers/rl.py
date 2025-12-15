from . import BaseController
from controllers.pid import Controller as PIDController
from model import SimModel, Critic
from tinyphysics import CONTEXT_LENGTH, LataccelTokenizer, STEER_RANGE
import torch
import numpy as np
from tensordict import TensorDict


class Controller(BaseController):
  def __init__(self,):
    self.pid_controller = PIDController()
    self.step_idx = 0

    self.tokenizer = LataccelTokenizer()

    self.sim_model = SimModel()
    self.sim_model.load_from_onnx("./models/tinyphysics.onnx")

    self.actor = Critic(CONTEXT_LENGTH, bounds=STEER_RANGE[1])
    self.actor.load_state_dict(torch.load('models/actor.pt'))

    self.lataccel_history = None
    self.state_history = None

  def update(self, target_lataccel, current_lataccel, state, future_plan):
      if self.step_idx <= CONTEXT_LENGTH:
        # pid warmup to fill context
        action = self.pid_controller.update(target_lataccel, current_lataccel, state, future_plan)
      else:
        # prepare inputs for model
        future_states = torch.stack((
          torch.Tensor(future_plan.roll_lataccel[:CONTEXT_LENGTH]),
          torch.Tensor(future_plan.v_ego[:CONTEXT_LENGTH]),
          torch.Tensor(future_plan.a_ego[:CONTEXT_LENGTH]),), dim=1)
        future_lataccel = torch.Tensor(self.tokenizer.encode(future_plan.lataccel[:CONTEXT_LENGTH])).to(torch.long)

        # at the end of the episode we have less and less of the future
        pad_len = 20 - future_states.shape[0]
        future_states = torch.nn.functional.pad(future_states, (0, 0, 0, pad_len))
        future_lataccel = torch.nn.functional.pad(future_lataccel, (0, pad_len))

        # run sim model, get embedded context/history
        h = self.sim_model(self.state_history.unsqueeze(0), self.lataccel_history.squeeze(-1).unsqueeze(0))['h'][:, -1]
        # run actor network, get action
        obs = TensorDict({
          'h': h,
          'plan_states': future_states.unsqueeze(0),
          'plan_tokens': future_lataccel.squeeze(-1).unsqueeze(0)
        })
        action = float(self.actor(obs)[0].cpu())

      # track history (up to context len)
      state = torch.cat((torch.Tensor([action]), torch.Tensor(state))).unsqueeze(0)
      lataccel = torch.Tensor([self.tokenizer.encode(current_lataccel)]).unsqueeze(0).to(torch.long)

      if self.lataccel_history is None:
        self.lataccel_history = lataccel
        self.state_history = state
      else:
        self.lataccel_history = torch.cat((self.lataccel_history[-CONTEXT_LENGTH+1:], lataccel))
        self.state_history = torch.cat((self.state_history[-CONTEXT_LENGTH+1:], state))

      self.step_idx +=1
      return action
