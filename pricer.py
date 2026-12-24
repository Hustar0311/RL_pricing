import numpy as np
import torch
import copy
import json
from pathlib import Path
from torch.optim import Adam
from model import ActorMLP, ProbActorMLP, CriticMLP, TwinCriticMLP, ActorCNN, ProbActorCNN, CriticCNN, TwinCriticCNN, SACCriticMLP, SACCriticCNN
from torch.distributions import MultivariateNormal

criterion = torch.nn.MSELoss()
MAX_GRAD_NORM_ACTOR = 0.01
MAX_GRAD_NORM_CRITIC = 0.1
GAMMA = 0.99 # discounted infinite horizon

class KappaParam(torch.nn.Module):
    """State-independent learnable driver share of policy class P1 (in share units)."""
    def __init__(self, init, lo, hi):
        super().__init__()
        self.value = torch.nn.Parameter(torch.tensor(float(init)))
        self.lo, self.hi = float(lo), float(hi)

    def normalized(self):
        return 2.0 * (self.value - self.lo) / (self.hi - self.lo) - 1.0

    @torch.no_grad()
    def project(self):
        self.value.clamp_(self.lo, self.hi)


def configure_share_mode(pricer, num_zone, max_duration, action_mode, spec, share_period, kappa_init, kappa_lr):
    """Sets the dimensions / kappa bookkeeping shared by the MLP and CNN TD3 pricers.

    Returns (n_actor_out, n_critic_action, extra_state_dim)."""
    pricer.share = action_mode == "share"
    pricer.joint = action_mode in ("joint", "share")
    pricer.share_period = max(int(share_period), 1)
    pricer.num_price = num_zone
    pricer.kappa = None
    if not pricer.share:
        n = num_zone * (2 if pricer.joint else 1)
        return n, n, (num_zone * max_duration if pricer.joint else 0)
    pricer.share_actor_dim = spec.share_actor_dim
    if spec.share_policy == "P1":
        pricer.kappa = KappaParam(kappa_init, spec.share_min, spec.share_max)
        pricer.kappa_optim = Adam(pricer.kappa.parameters(), lr=kappa_lr)  # independent, never clipped
    # state extras: share history / s_max (N x duration) + standardised R + update phase
    return spec.actor_dimension, spec.dimension, num_zone * max_duration + 2


# Actor Critic Pricer
class Pricer:
    def __init__(self):
        self.actor = None
        self.actor_target = None
        self.critic = None
        self.critic_target = None
        self.update_time = 0

    def update_value(self):
        pass

    def update_policy(self):
        pass

    def eval(self):
        self.actor.eval()
        self.actor_target.eval()
        self.critic.eval()
        self.critic_target.eval()

    def cuda(self):
        self.actor.cuda()
        self.actor_target.cuda()
        self.critic.cuda()
        self.critic_target.cuda()
        if getattr(self, "kappa", None) is not None:
            self.kappa.cuda()

    def initialize(self, rng):
        self.actor.initialize(rng)
        self.critic.initialize(rng)
        self.actor_target.load_state_dict(self.actor.state_dict())
        self.critic_target.load_state_dict(self.critic.state_dict())

    def soft_update(self, local_model, target_model, tau = 1e-3):
        """Soft update model parameters.
        θ_target = τ*θ_local + (1 - τ)*θ_target
        Params
        ======
            local_model (PyTorch model): weights will be copied from
            target_model (PyTorch model): weights will be copied to
            tau (float): interpolation parameter
        """
        for target_param, local_param in zip(target_model.parameters(), local_model.parameters()):
            target_param.data.copy_(tau*local_param.data + (1.0-tau)*target_param.data)

    def random_action(self):
        action = torch.rand((1, getattr(self, "n_actor", self.n_action)))
        if getattr(self, "joint", False):
            action = action * 2 - 1
        return action

    def load_weights(self, output, epoch):

        if output is None: return
        spec = getattr(self, "action_spec", None)
        metadata_path = Path(output) / ("action_spec_{}.json".format(epoch))
        if metadata_path.exists() and spec is not None:
            saved = json.loads(metadata_path.read_text(encoding="utf-8"))
            if saved.get("action_space") != spec.metadata():
                raise ValueError("checkpoint action mode, dimensions or compensation bounds do not match")
        elif spec is not None and spec.mode == "joint":
            raise ValueError("joint mode requires a versioned joint checkpoint")

        device = next(self.actor.parameters()).device
        names = ["actor", "critic", "actor_target", "critic_target", "actor_optim", "critic_optim"]
        names += ["kappa", "kappa_optim"] if getattr(self, "kappa", None) is not None else []
        for name in names:
            value = torch.load('{}{}_{}.pkl'.format(output, name, epoch), map_location=device, weights_only=False)
            getattr(self, name).load_state_dict(value)


    def save_model(self, output, epoch):
        if hasattr(self, "action_spec"):
            (Path(output) / ("action_spec_{}.json".format(epoch))).write_text(
                json.dumps({"action_space": self.action_spec.metadata()}, indent=2), encoding="utf-8")
        torch.save(
            self.actor.state_dict(),
            '{}actor_{}.pkl'.format(output, epoch)
        )
        torch.save(
            self.critic.state_dict(),
            '{}critic_{}.pkl'.format(output, epoch)
        )
        torch.save(
            self.actor_target.state_dict(),
            '{}actor_target_{}.pkl'.format(output, epoch)
        )
        torch.save(
            self.critic_target.state_dict(),
            '{}critic_target_{}.pkl'.format(output, epoch)
        )
        torch.save(
            self.actor_optim.state_dict(),
            '{}actor_optim_{}.pkl'.format(output, epoch)
        )
        torch.save(
            self.critic_optim.state_dict(),
            '{}critic_optim_{}.pkl'.format(output, epoch)
        )
        if getattr(self, "kappa", None) is not None:
            torch.save(self.kappa.state_dict(), '{}kappa_{}.pkl'.format(output, epoch))
            torch.save(self.kappa_optim.state_dict(), '{}kappa_optim_{}.pkl'.format(output, epoch))

class TD3(Pricer):
    gamma = GAMMA                 # --gamma (discount of the TD3 target value)
    critic_target_tau = 1e-3      # --critic_target_tau (soft update of the critic target only)
    critic_reset_updates = 0      # critic_updates at the last critic reset (--forget), for lookahead_minutes
    update_stats = None           # --log_update_stats: dict of lists, filled here and emptied by the runner each epoch

    def next_udpate_step(self, update_time):
        if self.policy_delay  == 0: # return n/ln(n+1), given the update frequency = 10 and buffer_size = 100800 (small case),
            # for 10000 updates of the value networks, nearly all buffers (10*10000 steps) are the wanted data
            return min(10000, round(update_time / np.log(update_time + 1)))
        elif self.policy_delay == -1: # return n
            return min(10000, update_time)
        else: # constant gap
            return self.policy_delay


    def update_policy(self, batch_size, memory, iter, update_freq=1):
        # Sample batch
        batch = memory.sample(batch_size)
        if self.joint:
            state_batch, state2d_batch, action_batch, reward_batch, next_state_batch, next_state2d_batch, t_batch, next_t, terminal = batch
            iter = self.critic_updates
        else:
            state_batch, state2d_batch, action_batch, reward_batch, next_state_batch, next_state2d_batch, t_batch = batch
            next_t, terminal = t_batch + 1, 0.0

        share = getattr(self, "share", False)
        if share:
            period, n_price = self.share_period, self.num_price
            current_update = (t_batch % period == 0).float()
            next_update = (next_t % period == 0).float()
            width = self.share_actor_dim
            held = action_batch[:, n_price:n_price + width]  # executed (held) share dims of this transition
            kappa_now = None if self.kappa is None else self.kappa.normalized().detach().reshape(1, 1)
        with torch.no_grad():
            # noise = (torch.randn_like(action_batch) * self.policy_noise).clamp(-self.noise_clip, self.noise_clip)
            next_action = self.actor_target(next_state_batch, next_state2d_batch, next_t)
            if share:
                # two time scales: off update times the next share is the currently held one
                next_action = torch.cat([next_action[:, :n_price],
                                         next_update * next_action[:, n_price:] + (1.0 - next_update) * held], 1)
                if kappa_now is not None:
                    next_action = torch.cat([next_action, kappa_now.expand(next_action.size(0), 1)], 1)
            # Prepare for the target q batch
            target_Q1, target_Q2 = self.critic_target(next_state_batch, next_state2d_batch, next_action, next_t)
            target_q_batch = reward_batch + self.gamma * (1.0 - terminal) * torch.minimum(target_Q1, target_Q2)

        # Critic updates
        current_Q1, current_Q2 = self.critic(state_batch, state2d_batch, action_batch, t_batch)
        value_loss = 1/2 * (criterion(current_Q1, target_q_batch) + criterion(current_Q2, target_q_batch))
        value_loss = value_loss.mean()
        if not torch.isfinite(value_loss):
            raise FloatingPointError("non-finite TD3 critic loss")
        if self.writer is not None:
            self.writer.add_scalar("TD3_loss/value_loss", value_loss, iter)
        self.critic.zero_grad()
        value_loss.backward()
        critic_norm = torch.nn.utils.clip_grad_norm_(self.critic.parameters(), MAX_GRAD_NORM_CRITIC)
        if not torch.isfinite(critic_norm):
            raise FloatingPointError("non-finite TD3 critic gradient")
        self.critic_optim.step()
        self.critic_updates += 1
        self.last_metrics = {"value_loss": float(value_loss.detach()), "critic_gradient_norm": float(critic_norm)}
        if self.update_stats is not None:  # read-only: no random numbers, no effect on the update
            self.update_stats["critic_norm"].append(float(critic_norm))
            self.update_stats["q_gap"].append(float((current_Q1.detach() - current_Q2.detach()).abs().mean()))
        # Q target update
        self.soft_update(self.critic, self.critic_target, tau=self.critic_target_tau)
        # Delay policy updates
        if iter >= self.policy_freq:
            # print(current_Q1)
            # print(target_q_batch)
            # Actor update
            action = self.actor(state_batch, state2d_batch, t_batch)
            if share:
                # share dims only receive gradient at update times; elsewhere the held value is a constant
                action = torch.cat([action[:, :n_price],
                                    current_update * action[:, n_price:] + (1.0 - current_update) * held.detach()], 1)
                if self.kappa is not None:
                    action = torch.cat([action, self.kappa.normalized().reshape(1, 1).expand(action.size(0), 1)], 1)
                    self.kappa_optim.zero_grad()
            # print(action)
            policy_loss = self.critic(state_batch, state2d_batch, action, t_batch)
            policy_loss = - policy_loss[0] #- policy_loss[1])
            # print(policy_loss)
            policy_loss = policy_loss.mean()
            # print(policy_loss)
            if not torch.isfinite(policy_loss):
                raise FloatingPointError("non-finite TD3 actor loss")
            if self.writer is not None:
                self.writer.add_scalar("TD3_loss/policy_loss", policy_loss, iter)
            self.actor.zero_grad()
            policy_loss.backward()
            actor_norm = torch.nn.utils.clip_grad_norm_(self.actor.parameters(), MAX_GRAD_NORM_ACTOR)
            if not torch.isfinite(actor_norm):
                raise FloatingPointError("non-finite TD3 actor gradient")
            scale = getattr(self, "share_actor_lr_scale", 1.0)
            if share and scale != 1.0:
                last = self.actor.linears[-1]
                n_price = self.num_price
                before = (last.weight.data[n_price:].clone(), last.bias.data[n_price:].clone())
            self.actor_optim.step()
            if share and scale != 1.0:
                last.weight.data[n_price:] = before[0] + scale * (last.weight.data[n_price:] - before[0])
                last.bias.data[n_price:] = before[1] + scale * (last.bias.data[n_price:] - before[1])
            if share and self.kappa is not None:
                self.kappa_optim.step()  # no gradient clipping for kappa
                self.kappa.project()
                self.last_metrics.update(kappa=float(self.kappa.value.detach()))
            self.last_metrics.update(policy_loss=float(policy_loss.detach()), actor_gradient_norm=float(actor_norm))
            if self.update_stats is not None:
                self.update_stats["actor_norm"].append(float(actor_norm))
                if share:
                    self.update_stats["decision_samples"].append(int(current_update.sum()))
            self.update_time += 1
            self.policy_freq = iter + self.next_udpate_step(self.update_time) * update_freq
            # policy target update, directly copy, meanwhile forget the top layer of the Q-network
            self.soft_update(self.actor, self.actor_target, tau = 1e-3)
            # print(self.update_time)
            if self.forget and self.update_time % 10 == 0:
                print('Forget!')
                # A few iteration for fine tuning the Q function
                self.critic.forget()
                self.soft_update(self.critic, self.critic_target, tau = 1)
                self.critic_reset_updates = self.critic_updates
                # self.soft_update(self.actor, self.actor_target, tau=1)
                # reinitialize the optimizer
                self.critic_optim = Adam(self.critic.parameters(), lr=self.critic_lr)
                # self.policy_freq += 1000
                memory.forget()
                # self.update_time = 0

    def select_action(self, state, state2d,  t):
        action = self.actor(state, state2d, t)
        return action.detach()

class TD3_MLP(TD3):
    def __init__(self, num_zone, max_waiting, max_duration, max_traveling, actor_lr = 0.0001, critic_lr = 0.001, writer = None, policy_delay = 30,
                 position_encode = 32, forget = False, max_len = 10080, action_mode="price_only",
                 action_spec=None, share_period=30, kappa_init=0.75, kappa_lr=1e-2):
        
        self.critic_updates, self.last_metrics = 0, {}
        self.n_actor, self.n_action, extra = configure_share_mode(
            self, num_zone, max_duration, action_mode, action_spec, share_period, kappa_init, kappa_lr)
        self.actor = ActorMLP(num_zone, max_waiting, max_duration, max_traveling, [128, 128, self.n_actor], n=position_encode, max_len=max_len, extra_state_dim=extra, bounded_output=self.joint)
        self.actor_target = ActorMLP(num_zone, max_waiting, max_duration, max_traveling, [128, 128, self.n_actor], n=position_encode, max_len=max_len, extra_state_dim=extra, bounded_output=self.joint)
        self.actor_optim = Adam(self.actor.parameters(), lr=actor_lr)

        self.critic = TwinCriticMLP(num_zone, max_waiting, max_duration, max_traveling, [128, 128, 1], n=position_encode, max_len=max_len, extra_state_dim=extra, action_dim=self.n_action)
        self.critic_target = TwinCriticMLP(num_zone, max_waiting, max_duration, max_traveling, [128, 128, 1], n=position_encode, max_len=max_len, extra_state_dim=extra, action_dim=self.n_action)
        self.critic_optim = Adam(self.critic.parameters(), lr=critic_lr)

        self.writer = writer

        self.actor_target.eval()
        self.critic_target.eval()

        self.policy_noise = 0.01
        self.noise_clip = 0.05
        self.policy_freq = 3
        self.max_action = 1
        self.update_time = 0
        self.policy_delay = policy_delay
        self.critic_lr = critic_lr
        self.actor_lr = actor_lr

        self.forget = forget



class TD3_CNN_deep(TD3):
    def __init__(self, num_zone, max_duration, max_traveling, total_channel, kernel_size, stride, row_size, col_size, pooling, actor_lr = 0.0001,
                 critic_lr = 0.001, writer = None, policy_delay = 30, position_encode = 32, forget = False, max_len = 10080, action_mode="price_only",
                 action_spec=None, share_period=30, kappa_init=0.75, kappa_lr=1e-2):
        self.critic_updates, self.last_metrics = 0, {}
        self.n_actor, self.n_action, extra = configure_share_mode(
            self, num_zone, max_duration, action_mode, action_spec, share_period, kappa_init, kappa_lr)
        self.writer = writer
        self.actor = ActorCNN(row_size,\
            col_size, \
            num_zone * (max_traveling + max_duration) + extra, \
            num_zone, \
            channels = [total_channel, 128, 32], \
            kernel_size_conv=kernel_size,\
            stride_size_conv=stride,\
            kernel_size_pool=pooling,\
            stride_size_pool=pooling,\
            shapes = [128, 128, self.n_actor], n = position_encode, max_len = max_len, bounded_output=self.joint)
        self.actor_target = ActorCNN(row_size,\
            col_size, \
            num_zone * (max_traveling + max_duration) + extra, \
            num_zone, \
            channels = [total_channel, 128, 32], \
            kernel_size_conv=kernel_size,\
            stride_size_conv=stride,\
            kernel_size_pool=pooling,\
            stride_size_pool=pooling,\
            shapes = [128, 128, self.n_actor], n = position_encode, max_len = max_len, bounded_output=self.joint)
        self.actor_optim  = Adam(self.actor.parameters(), lr=actor_lr)

        self.critic = TwinCriticCNN(row_size,\
            col_size, \
            num_zone * (max_traveling + max_duration) + extra + self.n_action, \
            num_zone,\
            channels = [total_channel, 128, 32], \
            kernel_size_conv=kernel_size,\
            stride_size_conv=stride,\
            kernel_size_pool=pooling,\
            stride_size_pool=pooling,\
            shapes = [128, 128, 1], n = position_encode, max_len = max_len)
        self.critic_target = TwinCriticCNN(row_size,\
            col_size, \
            num_zone * (max_traveling + max_duration) + extra + self.n_action, \
            num_zone,\
            channels = [total_channel, 128, 32], \
            kernel_size_conv=kernel_size,\
            stride_size_conv=stride,\
            kernel_size_pool=pooling,\
            stride_size_pool=pooling,\
            shapes = [128, 128, 1], n = position_encode, max_len = max_len)
        self.critic_optim = Adam(self.critic.parameters(), lr=critic_lr)

        self.actor_target.eval()
        self.critic_target.eval()

        self.policy_noise = 0.01
        self.noise_clip = 0.05
        self.policy_freq = 1
        self.max_action = 1
        self.update_time = 0
        self.policy_delay = policy_delay
        self.critic_lr = critic_lr
        self.actor_lr = actor_lr

        self.forget = forget

class PPO(Pricer):
    def set_action_std(self, new_action_std):
        self.action_var = torch.full((self.n_action,), new_action_std * new_action_std)

    def update_policy(self, batch_size, memory, epoches, horizon_size = 500, update_freq=1):
        # train for 1 epoch
        old_log_probs = []
        old_values = []
        # print("Estimate rt")
        with torch.no_grad():
            for state_batch, state2d_batch, action_batch, reward_batch, t_batch in memory.iteration(
                    horizon_size):
                log_prob , _ = self.evaluate_actions(state_batch, state2d_batch, action_batch, t_batch)
                old_value = torch.sum(reward_batch.view(-1) * torch.tensor([(GAMMA ** i) for i in range(horizon_size)]).to(reward_batch.device))
                old_log_probs.append(log_prob.detach())
                old_values.append(old_value.detach())
        # Do a complete pass on the rollout buffer
        print("Updating policy")
        # continue_training = True
        for epoch in range(epoches):
            # print("Epoch" + str(epoch) + "/" + str(iter))
            total_loss = 0
            policy_loss = 0
            value_loss = 0
            for state_batch, state2d_batch, action_batch, t_batch, old_values_batch, old_log_probs_batch in memory.iteration2(horizon_size, batch_size, old_values, old_log_probs):
                # evaluate the policy
                # calculate Advantage, and odd of probability
                values = self.critic(state_batch, state2d_batch, t_batch)
                advantages = old_values_batch - values.detach()
                new_log_probs, new_dist_entropy = self.evaluate_actions(state_batch, state2d_batch, action_batch, t_batch)
                ratio = torch.exp(new_log_probs - old_log_probs_batch.detach())
                # clipped surrogate loss
                policy_loss_1 = advantages * ratio
                policy_loss_2 = advantages * torch.clamp(ratio, 1 - self.noise_clip, 1 + self.noise_clip)
                policy_loss = -torch.min(policy_loss_1, policy_loss_2).mean()
                value_loss = criterion(values, old_values_batch.unsqueeze(1))

                # Entropy loss favor exploration
                entropy_loss = -0.01 * torch.mean(-new_log_probs)
                loss = policy_loss + 0.5 * value_loss + entropy_loss
                total_loss += loss.detach()
                # with torch.no_grad():
                #     log_ratio = new_log_probs - old_log_probs_batch
                    # approx_kl_div = torch.mean((torch.exp(log_ratio)-1) - log_ratio).cpu().numpy()

                # limit the KL divergence of the update, disable it as it does not occur in the vanilla PPO
                # if self.target_kl is not None and approx_kl_div > 1.5 * self.target_kl:
                #     continue_training = False
                #     break
                self.actor.zero_grad()
                self.critic.zero_grad()

                loss.mean().backward()
                torch.nn.utils.clip_grad_norm_(self.critic.parameters(), MAX_GRAD_NORM_CRITIC)
                torch.nn.utils.clip_grad_norm_(self.actor.parameters(), MAX_GRAD_NORM_ACTOR)
                self.critic_optim.step()
                self.actor_optim.step()

            self.writer.add_scalar("PPO_loss/policy_loss", policy_loss, self.update_time)
            self.writer.add_scalar("PPO_loss/value_loss", value_loss, self.update_time)

            # if not continue_training:
            #     break
            self.update_time += 1
            if self.forget and self.update_time % 10 == 0:
                print('Forget!')
                # A few iteration for fine tuning the Q function
                self.critic.forget()
                # self.soft_update(self.critic, self.critic_target, tau = 1)
                # self.soft_update(self.actor, self.actor_target, tau=1)
                # reinitialize the optimizer
                self.critic_optim = Adam(self.critic.parameters(), lr=self.critic_lr)
                # self.policy_freq += 1000
                # memory.forget()
                # self.update_time = 0

        # clear the memory
        memory.clear()

    def eval(self):
        self.actor.eval()
        self.critic.eval()

    def cuda(self):
        self.actor.cuda()
        self.critic.cuda()

    def initialize(self, rng):
        self.actor.initialize(rng)
        self.critic.initialize(rng)

    def save_model(self, output, epoch):
        torch.save(
            self.actor.state_dict(),
            '{}actor_{}.pkl'.format(output, epoch)
        )
        torch.save(
            self.critic.state_dict(),
            '{}critic_{}.pkl'.format(output, epoch)
        )
        torch.save(
            self.actor_optim.state_dict(),
            '{}actor_optim_{}.pkl'.format(output, epoch)
        )
        torch.save(
            self.critic_optim.state_dict(),
            '{}critic_optim_{}.pkl'.format(output, epoch)
        )

    def load_weights(self, output, epoch):
        if output is None: return

        self.actor.load_state_dict(
            torch.load('{}actor_{}.pkl'.format(output, epoch))
        )

        self.critic.load_state_dict(
            torch.load('{}critic_{}.pkl'.format(output, epoch))
        )

        self.actor_optim.load_state_dict(
            torch.load('{}actor_optim_{}.pkl'.format(output, epoch))
        )

        self.critic_optim.load_state_dict(
            torch.load('{}critic_optim_{}.pkl'.format(output, epoch))
        )

class PPO_MLP(PPO):
    def __init__(self, num_zone, max_waiting, max_duration, max_traveling, actor_lr = 0.0001, critic_lr = 0.001, writer = None, position_encode = 32,
                 forget = False, max_len = 10080):
        self.n_action = num_zone
        self.actor = ProbActorMLP(num_zone, max_waiting, max_duration, max_traveling, [128, 128, num_zone], n = position_encode, max_len = max_len)
        # self.actor_target = ProbActorMLP(num_zone, max_waiting, max_duration, max_traveling, [128, 32, 2*num_zone], n = position_encode)
        self.actor_optim = Adam(self.actor.parameters(), lr=actor_lr)

        self.critic = CriticMLP(num_zone, max_waiting, max_duration, max_traveling, [128, 128, 1], n = position_encode, max_len = max_len)
        # self.critic_target = CriticMLP(num_zone, max_waiting, max_duration, max_traveling, [128, 32, 1], n = position_encode)
        self.critic_optim = Adam(self.critic.parameters(), lr=critic_lr)
        self.critic_lr = critic_lr
        self.writer = writer
        # self.actor_target.eval()
        # self.critic_target.eval()
        self.noise_clip = 0.1 # This is for odds truncating
        self.max_action = 1
        self.target_kl = 0.005
        self.update_time = 0
        self.forget = forget

    def evaluate_actions(self, states, state2d, actions, ts):
        action_mean = self.actor(states, ts)
        action_var = self.action_var.expand_as(action_mean).to(action_mean.device)
        cov_mat = torch.diag_embed(action_var)
        dist = MultivariateNormal(action_mean, cov_mat)

        action_logprobs = dist.log_prob(actions)
        dist_entropy = dist.entropy()
        return action_logprobs, dist_entropy

    def select_action(self, state, state2d,  t):
        action_mean = self.actor(state, t)
        cov_mat = torch.diag(self.action_var).unsqueeze(dim=0).to(action_mean.device)
        dist = MultivariateNormal(action_mean, cov_mat)
        action = dist.sample()
        return action.detach()

class PPO_CNN_deep(PPO):
    def __init__(self, num_zone, max_duration, max_traveling, total_channel, kernel_size, stride, row_size, col_size, pooling, actor_lr = 0.0001,
                 critic_lr = 0.001, writer = None, position_encode = 32, forget = False, max_len = 10080):
        self.n_action = num_zone
        self.writer = writer
        self.actor = ProbActorCNN(row_size,\
            col_size, \
            num_zone * (max_traveling + max_duration), \
            num_zone, \
            channels = [total_channel, 128, 32], \
            kernel_size_conv=kernel_size,\
            stride_size_conv=stride,\
            kernel_size_pool=pooling,\
            stride_size_pool=pooling,\
            shapes = [128, 128, num_zone], n = position_encode, max_len = max_len)
        # self.actor_target = ActorCNN(row_size,\
        #     col_size, \
        #     num_zone * (max_traveling + max_duration), \
        #     channels = [total_channel, 128, 32], \
        #     kernel_size_conv=kernel_size,\
        #     stride_size_conv=stride,\
        #     kernel_size_pool=pooling,\
        #     stride_size_pool=pooling,\
        #     shapes = [128, 32, 2*num_zone], n = position_encode)
        self.actor_optim  = Adam(self.actor.parameters(), lr=actor_lr)

        self.critic = CriticCNN(row_size,\
            col_size, \
            num_zone * (max_traveling + max_duration), \
            num_zone, \
            channels = [total_channel, 128, 32], \
            kernel_size_conv=kernel_size,\
            stride_size_conv=stride,\
            kernel_size_pool=pooling,\
            stride_size_pool=pooling,\
            shapes = [128, 128, 1], n = position_encode, max_len = max_len)
        # self.critic_target = TwinCriticCNN(row_size,\
        #     col_size, \
        #     num_zone * (max_traveling + max_duration + 1), \
        #     channels = [total_channel, 128, 32], \
        #     kernel_size_conv=kernel_size,\
        #     stride_size_conv=stride,\
        #     kernel_size_pool=pooling,\
        #     stride_size_pool=pooling,\
        #     shapes = [128, 32, 1], n = position_encode)
        self.critic_optim = Adam(self.critic.parameters(), lr=critic_lr)
        self.critic_lr = critic_lr

        # self.actor_target.eval()
        # self.critic_target.eval()

        self.noise_clip = 0.1
        self.max_action = 1
        self.update_time = 0
        self.target_kl = 0.005
        
        self.forget = forget

    def evaluate_actions(self, states, state2d, actions, ts):
        action_mean = self.actor(states, state2d, ts)
        action_var = self.action_var.expand_as(action_mean).to(action_mean.device)
        cov_mat = torch.diag_embed(action_var)
        dist = MultivariateNormal(action_mean, cov_mat)

        action_logprobs = dist.log_prob(actions)
        dist_entropy = dist.entropy()
        return action_logprobs, dist_entropy

    def select_action(self, state, state2d, t):
        action_mean = self.actor(state, state2d, t)
        cov_mat = torch.diag(self.action_var).unsqueeze(dim=0).to(action_mean.device)
        dist = MultivariateNormal(action_mean, cov_mat)
        action = dist.sample()
        return action.detach()

class SAC(Pricer):
    def set_action_std(self, new_action_std):
        self.action_var = torch.full((self.n_action,), new_action_std * new_action_std)

    def update_policy(self, batch_size, memory, iter, update_freq=1):
         # Sample batch
        state_batch, state2d_batch, action_batch, reward_batch, next_state_batch, next_state2d_batch, t_batch = memory.sample(batch_size)

        with torch.no_grad():
            # Prepare for the target q batch
            _, target_V = self.critic_target(next_state_batch, next_state2d_batch, action_batch, t_batch + 1)
            target_q_batch = reward_batch + GAMMA * target_V # (t_batch<10079)*next_q_values
        
        current_Q, _ = self.critic(state_batch, state2d_batch, action_batch, t_batch)
        q_loss = 1/2 * criterion(current_Q, target_q_batch)
        q_loss = q_loss.mean()
        self.writer.add_scalar("SAC_loss/q_loss", q_loss, iter)
        self.critic.zero_grad()
        q_loss.backward()

        torch.nn.utils.clip_grad_norm_(self.critic.parameters(), MAX_GRAD_NORM_CRITIC)
        self.critic_optim.step()

        # v updates
        with torch.no_grad():
            action = self.select_action(state_batch, state2d_batch, t_batch)
            new_log_probs, _ = self.evaluate_actions(state_batch, state2d_batch, action, t_batch)
            # Prepare for the target q batch
            target_Q, _ = self.critic(state_batch, state2d_batch, action, t_batch)
            target_v_batch = target_Q - self.temperature * new_log_probs.unsqueeze_(1)
        
        _, current_V = self.critic(state_batch, state2d_batch, action, t_batch)
        value_loss = 1/2 * criterion(current_V, target_v_batch)
        value_loss = value_loss.mean()
        self.writer.add_scalar("SAC_loss/value_loss", value_loss, iter)
        self.critic.zero_grad()
        value_loss.backward()

        torch.nn.utils.clip_grad_norm_(self.critic.parameters(), MAX_GRAD_NORM_CRITIC)
        self.critic_optim.step()
        
        # Policy update
        # policy_loss = self.critic(state_batch, state2d_batch, action, t_batch)
        policy_loss, _ = self.critic(state_batch, state2d_batch, action, t_batch)
        policy_loss = - policy_loss + (self.temperature * new_log_probs).unsqueeze_(1)
        policy_loss = policy_loss.mean()
        # print(policy_loss)
        self.writer.add_scalar("SAC_loss/policy_loss", policy_loss, iter)
        self.actor.zero_grad()
        policy_loss.backward()
        torch.nn.utils.clip_grad_norm_(self.actor.parameters(), MAX_GRAD_NORM_ACTOR)
        self.actor_optim.step()
        self.update_time += 1
        # policy target update, directly copy, meanwhile forget the top layer of the Q-network
        # self.soft_update(self.actor, self.actor_target, tau = 1e-3)
        # print(self.update_time)
        # Temperature update
        temperature_loss = new_log_probs + self.n_action
        self.temperature -= 0.0001 * temperature_loss.mean()
        self.temperature = max(self.temperature, 0)

        # V target update
        self.soft_update(self.critic, self.critic_target)

        if self.forget and self.update_time % 100 == 0:
            print('Forget!')
            # A few iteration for fine tuning the Q function
            self.critic.forget()
            self.soft_update(self.critic, self.critic_target, tau = 1)
            # self.soft_update(self.actor, self.actor_target, tau=1)
            # reinitialize the optimizer
            self.critic_optim = Adam(self.critic.parameters(), lr=self.critic_lr)
            # self.policy_freq += 1000
            memory.forget()
            # self.update_time = 0

    def eval(self):
        self.actor.eval()
        self.critic.eval()
        self.critic_target.eval()

    def cuda(self):
        self.actor.cuda()
        self.critic.cuda()
        self.critic_target.cuda()

    def initialize(self, rng):
        self.actor.initialize(rng)
        self.critic.initialize(rng)
        self.critic_target.load_state_dict(self.critic.state_dict())

    def load_weights(self, output, epoch):

        if output is None: return

        self.actor.load_state_dict(
            torch.load('{}actor_{}.pkl'.format(output, epoch))
        )

        self.critic.load_state_dict(
            torch.load('{}critic_{}.pkl'.format(output, epoch))
        )

        self.critic_target.load_state_dict(
            torch.load('{}critic_target_{}.pkl'.format(output, epoch))
        )

        self.actor_optim.load_state_dict(
            torch.load('{}actor_optim_{}.pkl'.format(output, epoch))
        )

        self.critic_optim.load_state_dict(
            torch.load('{}critic_optim_{}.pkl'.format(output, epoch))
        )


    def save_model(self, output, epoch):
        torch.save(
            self.actor.state_dict(),
            '{}actor_{}.pkl'.format(output, epoch)
        )
        torch.save(
            self.critic.state_dict(),
            '{}critic_{}.pkl'.format(output, epoch)
        )
        torch.save(
            self.critic_target.state_dict(),
            '{}critic_target_{}.pkl'.format(output, epoch)
        )
        torch.save(
            self.actor_optim.state_dict(),
            '{}actor_optim_{}.pkl'.format(output, epoch)
        )
        torch.save(
            self.critic_optim.state_dict(),
            '{}critic_optim_{}.pkl'.format(output, epoch)
        )
    
class SAC_MLP(SAC):
    def __init__(self, num_zone, max_waiting, max_duration, max_traveling, actor_lr = 0.0001, critic_lr = 0.001, writer = None, position_encode = 32,
                 forget = False, max_len = 10080):
        self.n_action = num_zone
        self.actor = ProbActorMLP(num_zone, max_waiting, max_duration, max_traveling, [128, 128, num_zone], n = position_encode, max_len = max_len)
        # self.actor_target = ProbActorMLP(num_zone, max_waiting, max_duration, max_traveling, [128, 32, 2*num_zone], n = position_encode)
        self.actor_optim = Adam(self.actor.parameters(), lr=actor_lr)
        self.critic = SACCriticMLP(num_zone, max_waiting, max_duration, max_traveling, [128, 128, 1], n = position_encode, max_len = max_len)
        self.critic_target = SACCriticMLP(num_zone, max_waiting, max_duration, max_traveling, [128, 128, 1], n = position_encode, max_len = max_len)
        self.critic_optim = Adam(self.critic.parameters(), lr=critic_lr)
        self.critic_lr = critic_lr
        self.max_action = 1
        self.temperature = 0.1
        self.writer = writer

        self.update_time = 0

        self.forget = forget

    def evaluate_actions(self, states, state2d, actions, ts):
        action_mean = self.actor(states, ts)
        action_var = self.action_var.expand_as(action_mean).to(action_mean.device)
        cov_mat = torch.diag_embed(action_var)
        dist = MultivariateNormal(action_mean, cov_mat)

        action_logprobs = dist.log_prob(actions)
        dist_entropy = dist.entropy()
        return action_logprobs, dist_entropy

    def select_action(self, state, state2d,  t):
        action_mean = self.actor(state, t)
        cov_mat = torch.diag(self.action_var).unsqueeze(dim=0).to(action_mean.device)
        dist = MultivariateNormal(action_mean, cov_mat)
        action = dist.sample()
        return action.detach()

class SAC_CNN(SAC):
    def __init__(self, num_zone, max_duration, max_traveling, total_channel, kernel_size, stride, row_size, col_size, pooling, actor_lr = 0.0001,
                 critic_lr = 0.001, writer = None, position_encode = 32, forget = False, max_len = 10080):
        self.n_action = num_zone
        self.actor = ProbActorCNN(row_size,\
            col_size, \
            num_zone * (max_traveling + max_duration), \
            num_zone, \
            channels = [total_channel, 128, 32], \
            kernel_size_conv=kernel_size,\
            stride_size_conv=stride,\
            kernel_size_pool=pooling,\
            stride_size_pool=pooling,\
            shapes = [128, 128, num_zone], n = position_encode, max_len = max_len)
        # self.actor_target = ProbActorMLP(num_zone, max_waiting, max_duration, max_traveling, [128, 32, 2*num_zone], n = position_encode)
        self.actor_optim = Adam(self.actor.parameters(), lr=actor_lr)        
        self.critic = SACCriticCNN(row_size,\
            col_size, \
            num_zone * (max_traveling + max_duration + 1), \
            num_zone,\
            channels = [total_channel, 128, 32], \
            kernel_size_conv=kernel_size,\
            stride_size_conv=stride,\
            kernel_size_pool=pooling,\
            stride_size_pool=pooling,\
            shapes = [128, 128, 1], n = position_encode, max_len = max_len)
        
        self.critic_target = SACCriticCNN(row_size,\
            col_size, \
            num_zone * (max_traveling + max_duration + 1), \
            num_zone,\
            channels = [total_channel, 128, 32], \
            kernel_size_conv=kernel_size,\
            stride_size_conv=stride,\
            kernel_size_pool=pooling,\
            stride_size_pool=pooling,\
            shapes = [128, 128, 1], n = position_encode, max_len = max_len)
        self.critic_optim = Adam(self.critic.parameters(), lr=critic_lr)
        self.critic_lr = critic_lr
        self.max_action = 1
        self.temperature = 0.1
        self.writer = writer

        self.update_time = 0 

        self.forget = forget

    def evaluate_actions(self, states, state2d, actions, ts):
        action_mean = self.actor(states, state2d, ts)
        action_var = self.action_var.expand_as(action_mean).to(action_mean.device)
        cov_mat = torch.diag_embed(action_var)
        dist = MultivariateNormal(action_mean, cov_mat)

        action_logprobs = dist.log_prob(actions)
        dist_entropy = dist.entropy()
        return action_logprobs, dist_entropy

    def select_action(self, state, state2d, t):
        action_mean = self.actor(state, state2d, t)
        cov_mat = torch.diag(self.action_var).unsqueeze(dim=0).to(action_mean.device)
        dist = MultivariateNormal(action_mean, cov_mat)
        action = dist.sample()
        return action.detach()

    

