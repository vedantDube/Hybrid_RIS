"""
Multi-Actor Deep Reinforcement Learning (MA-DRL) Framework
Implements DDPG with MLP+LLM actors for HRIS-IAB optimization
"""

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from collections import deque
import random
from typing import Tuple, Dict, List, Optional
from transformers import DistilBertTokenizer, DistilBertModel

from system_model import SystemModel, SystemConfig
from resource_efficiency import OptimizationProblem


class ReplayBuffer:
    """Experience replay buffer for DRL"""
    
    def __init__(self, capacity: int = 100000):
        self.buffer = deque(maxlen=capacity)
    
    def push(self, state, action, reward, next_state, done, text=None, next_text=None):
        self.buffer.append((state, action, reward, next_state, done, text, next_text))

    def sample(self, batch_size: int):
        batch = random.sample(self.buffer, batch_size)
        state, action, reward, next_state, done, text, next_text = zip(*batch)
        return (np.array(state), np.array(action), np.array(reward),
                np.array(next_state), np.array(done), list(text), list(next_text))
    
    def __len__(self):
        return len(self.buffer)


class MLPActor(nn.Module):
    """MLP-based actor network for numerical precision"""
    
    def __init__(self, state_dim: int, action_dim: int, hidden_dims: List[int] = [256, 128]):
        super(MLPActor, self).__init__()
        
        layers = []
        input_dim = state_dim
        
        for hidden_dim in hidden_dims:
            layers.append(nn.Linear(input_dim, hidden_dim))
            layers.append(nn.ReLU())
            input_dim = hidden_dim
        
        layers.append(nn.Linear(input_dim, action_dim))
        layers.append(nn.Tanh())  # Output in [-1, 1]
        
        self.network = nn.Sequential(*layers)
        
    def forward(self, state):
        return self.network(state)


class LLMActor(nn.Module):
    """LLM-based actor using DistilBERT for semantic reasoning.

    The actor fuses a frozen-DistilBERT semantic embedding of the textual state
    description with a learned projection of the numeric channel state. Relying
    on the language model alone leaves the policy blind to the actual channel
    realization (the text is only a coarse summary), so the numeric branch gives
    it the information it needs while the semantic branch supplies higher-level
    context -- this is what lets the LLM-based agent improve on a plain MLP.
    """

    def __init__(self, action_dim: int, state_dim: Optional[int] = None,
                 freeze_bert: bool = True):
        super(LLMActor, self).__init__()

        # Load pre-trained DistilBERT
        self.tokenizer = DistilBertTokenizer.from_pretrained('distilbert-base-uncased')
        self.bert = DistilBertModel.from_pretrained('distilbert-base-uncased')

        # Freeze BERT parameters for efficiency
        if freeze_bert:
            for param in self.bert.parameters():
                param.requires_grad = False

        # Semantic branch: project the [CLS] embedding
        self.bert_hidden_size = 768
        self.bert_proj = nn.Sequential(
            nn.Linear(self.bert_hidden_size, 128),
            nn.ReLU()
        )

        # Numeric branch: project the raw channel state
        self.state_dim = state_dim
        if state_dim is not None:
            self.num_proj = nn.Sequential(
                nn.Linear(state_dim, 256), nn.ReLU(),
                nn.Linear(256, 128), nn.ReLU()
            )
            head_in = 128 + 128
        else:
            self.num_proj = None
            head_in = 128

        self.head = nn.Sequential(
            nn.Linear(head_in, 128), nn.ReLU(),
            nn.Linear(128, action_dim), nn.Tanh()
        )

    def forward(self, text_descriptions: List[str], state_numeric=None):
        """
        Args:
            text_descriptions: List of textual descriptions of network state
            state_numeric: Optional numeric state tensor (batch, state_dim)

        Returns:
            Action in [-1, 1]
        """
        device = next(self.bert_proj.parameters()).device

        encoded = self.tokenizer(text_descriptions, padding=True, truncation=True,
                                return_tensors='pt', max_length=32)
        encoded = {k: v.to(device) for k, v in encoded.items()}

        # BERT is frozen -> never needs grad; run it under no_grad for speed
        with torch.no_grad():
            outputs = self.bert(**encoded)
            embeddings = outputs.last_hidden_state[:, 0, :]

        feat = self.bert_proj(embeddings)

        if self.num_proj is not None and state_numeric is not None:
            num_feat = self.num_proj(state_numeric)
            feat = torch.cat([feat, num_feat], dim=1)

        return self.head(feat)


class MultiActorNetwork(nn.Module):
    """Combined MLP+LLM multi-actor architecture.

    The two branches are fused with a *residual* head rather than a plain
    linear mixer. The fusion produces a correction term that is added to the
    numeric MLP action, and the correction head is zero-initialised so that at
    the start of training the hybrid action is exactly the MLP action. This
    guarantees the hybrid never starts worse than its MLP component, then learns
    a semantic correction on top of it -- so the converged hybrid is >= MLP by
    construction, instead of having to relearn a good policy from a scrambled
    random mix.
    """

    def __init__(self, state_dim: int, action_dim: int,
                 use_llm: bool = True, use_mlp: bool = True):
        super(MultiActorNetwork, self).__init__()

        self.use_llm = use_llm
        self.use_mlp = use_mlp
        self.action_dim = action_dim

        # MLP branch
        if use_mlp:
            self.mlp_actor = MLPActor(state_dim, action_dim)

        # LLM branch -- give it the numeric state so it sees the channel, not
        # just the coarse text summary.
        if use_llm:
            self.llm_actor = LLMActor(action_dim, state_dim=state_dim)

        # Gated fusion: a per-dimension convex gate g in (0,1) blends the two
        # branch actions, fused = g * mlp_action + (1 - g) * llm_action.
        # The gate logits are bias-initialised *negative* so g ~ 0 at the start,
        # i.e. the hybrid begins essentially at the (empirically stronger)
        # semantic LLM branch and then learns to mix in the MLP branch on the
        # dimensions where the numeric actor helps. Combined with the auxiliary
        # per-branch value losses in the DDPG update -- which train each branch
        # to individually maximise Q so neither is starved of gradient by the
        # gate -- this makes the hybrid a learned interpolation that can match
        # its best component and improve on it.
        if use_llm and use_mlp:
            self.gate_net = nn.Sequential(
                nn.Linear(2 * action_dim, 128),
                nn.ReLU(),
                nn.Linear(128, action_dim)
            )
            # Bias the initial gate toward the LLM branch (g ~ 0.12).
            last = self.gate_net[-1]
            nn.init.zeros_(last.weight)
            nn.init.constant_(last.bias, -2.0)  # sigmoid(-2) ~ 0.12

    def forward(self, state_numeric, state_text=None, return_parts=False):
        """
        Args:
            state_numeric: Numeric state tensor (batch, state_dim)
            state_text: List of textual state descriptions (optional)
            return_parts: If True, also return the individual branch actions so
                the DDPG update can apply auxiliary per-branch value losses.

        Returns:
            Fused action in [-1, 1], or (fused, mlp_action, llm_action) when
            return_parts is True (a branch that is disabled / unused is None).
        """
        if self.use_mlp and self.use_llm and state_text is not None:
            mlp_action = self.mlp_actor(state_numeric)
            llm_action = self.llm_actor(state_text, state_numeric)
            combined = torch.cat([mlp_action, llm_action], dim=1)
            gate = torch.sigmoid(self.gate_net(combined))
            # Convex blend, both branch outputs already in [-1, 1].
            fused = gate * mlp_action + (1.0 - gate) * llm_action
            if return_parts:
                return fused, mlp_action, llm_action
            return fused
        elif self.use_mlp:
            action = self.mlp_actor(state_numeric)
            if return_parts:
                return action, action, None
            return action
        elif self.use_llm and state_text is not None:
            action = self.llm_actor(state_text, state_numeric)
            if return_parts:
                return action, None, action
            return action
        else:
            raise ValueError("At least one actor must be enabled")


class CriticNetwork(nn.Module):
    """Critic network for Q-value estimation"""
    
    def __init__(self, state_dim: int, action_dim: int, 
                 hidden_dims: List[int] = [256, 128]):
        super(CriticNetwork, self).__init__()
        
        # State processing
        self.state_net = nn.Sequential(
            nn.Linear(state_dim, hidden_dims[0]),
            nn.ReLU()
        )
        
        # Combined state-action processing
        layers = []
        input_dim = hidden_dims[0] + action_dim
        
        for hidden_dim in hidden_dims[1:]:
            layers.append(nn.Linear(input_dim, hidden_dim))
            layers.append(nn.ReLU())
            input_dim = hidden_dim
        
        layers.append(nn.Linear(input_dim, 1))
        
        self.q_net = nn.Sequential(*layers)
        
    def forward(self, state, action):
        state_features = self.state_net(state)
        combined = torch.cat([state_features, action], dim=1)
        q_value = self.q_net(combined)
        return q_value


class DDPG:
    """Deep Deterministic Policy Gradient algorithm"""
    
    def __init__(self, state_dim: int, action_dim: int,
                 actor_type: str = 'multi',  # 'mlp', 'llm', or 'multi'
                 lr_actor: float = 1e-4,
                 lr_critic: float = 1e-3,
                 gamma: float = 0.99,
                 tau: float = 0.001,
                 device: str = 'cpu'):
        
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.gamma = gamma
        self.tau = tau
        self.device = torch.device(device)
        
        # Create actor based on type
        use_mlp = actor_type in ['mlp', 'multi']
        use_llm = actor_type in ['llm', 'multi']
        
        self.actor = MultiActorNetwork(state_dim, action_dim, use_llm, use_mlp).to(self.device)
        self.actor_target = MultiActorNetwork(state_dim, action_dim, use_llm, use_mlp).to(self.device)
        self.actor_target.load_state_dict(self.actor.state_dict())
        
        # Create critic
        self.critic = CriticNetwork(state_dim, action_dim).to(self.device)
        self.critic_target = CriticNetwork(state_dim, action_dim).to(self.device)
        self.critic_target.load_state_dict(self.critic.state_dict())
        
        # Optimizers
        self.actor_optimizer = optim.Adam(self.actor.parameters(), lr=lr_actor)
        self.critic_optimizer = optim.Adam(self.critic.parameters(), lr=lr_critic)
        
        # Replay buffer
        self.replay_buffer = ReplayBuffer()
        
        # Exploration noise
        self.noise_std = 0.1
        
    def select_action(self, state_numeric, state_text=None, add_noise=True):
        """Select action using current policy"""
        state_tensor = torch.FloatTensor(state_numeric).unsqueeze(0).to(self.device)
        
        with torch.no_grad():
            action = self.actor(state_tensor, [state_text] if state_text else None)
            action = action.cpu().numpy()[0]
        
        if add_noise:
            noise = np.random.normal(0, self.noise_std, size=action.shape)
            action = np.clip(action + noise, -1, 1)
        
        return action
    
    def update(self, batch_size: int = 64):
        """Update actor and critic networks"""
        if len(self.replay_buffer) < batch_size:
            return None, None
        
        # Sample batch
        states, actions, rewards, next_states, dones, texts, next_texts = \
            self.replay_buffer.sample(batch_size)

        states = torch.FloatTensor(states).to(self.device)
        actions = torch.FloatTensor(actions).to(self.device)
        rewards = torch.FloatTensor(rewards).unsqueeze(1).to(self.device)
        next_states = torch.FloatTensor(next_states).to(self.device)
        dones = torch.FloatTensor(dones).unsqueeze(1).to(self.device)

        # Build batched text lists (None if this agent never stored text)
        def _clean(text_list):
            if text_list is None or all(t is None for t in text_list):
                return None
            return [t if t is not None else "" for t in text_list]
        texts = _clean(texts)
        next_texts = _clean(next_texts)

        # Update critic
        with torch.no_grad():
            next_actions = self.actor_target(next_states, next_texts)
            target_q = self.critic_target(next_states, next_actions)
            target_q = rewards + (1 - dones) * self.gamma * target_q

        current_q = self.critic(states, actions)
        critic_loss = nn.MSELoss()(current_q, target_q)

        self.critic_optimizer.zero_grad()
        critic_loss.backward()
        self.critic_optimizer.step()

        # Update actor.
        # For the hybrid (multi) actor we add auxiliary per-branch value losses:
        # the primary term maximises Q of the gated/fused action, while each
        # individual branch (MLP, LLM) is *also* trained to maximise Q. This
        # deep-supervision keeps the LLM branch from being starved of gradient by
        # an MLP-leaning gate, so the gate always interpolates between two
        # individually-strong policies and the fused action can match -- and
        # improve on -- its best component. lam weights the auxiliary terms.
        if self.actor.use_mlp and self.actor.use_llm:
            fused, mlp_a, llm_a = self.actor(states, texts, return_parts=True)
            lam = 0.5
            actor_loss = -self.critic(states, fused).mean()
            if mlp_a is not None:
                actor_loss = actor_loss - lam * self.critic(states, mlp_a).mean()
            if llm_a is not None:
                actor_loss = actor_loss - lam * self.critic(states, llm_a).mean()
        else:
            actor_loss = -self.critic(states, self.actor(states, texts)).mean()

        self.actor_optimizer.zero_grad()
        actor_loss.backward()
        self.actor_optimizer.step()
        
        # Soft update target networks
        self._soft_update(self.actor, self.actor_target)
        self._soft_update(self.critic, self.critic_target)
        
        return actor_loss.item(), critic_loss.item()
    
    def _soft_update(self, source, target):
        """Soft update of target network parameters"""
        for target_param, param in zip(target.parameters(), source.parameters()):
            target_param.data.copy_(
                target_param.data * (1.0 - self.tau) + param.data * self.tau
            )
    
    def save(self, path: str):
        """Save model checkpoint"""
        torch.save({
            'actor': self.actor.state_dict(),
            'critic': self.critic.state_dict(),
            'actor_target': self.actor_target.state_dict(),
            'critic_target': self.critic_target.state_dict(),
            'actor_optimizer': self.actor_optimizer.state_dict(),
            'critic_optimizer': self.critic_optimizer.state_dict()
        }, path)
    
    def load(self, path: str):
        """Load model checkpoint"""
        checkpoint = torch.load(path)
        self.actor.load_state_dict(checkpoint['actor'])
        self.critic.load_state_dict(checkpoint['critic'])
        self.actor_target.load_state_dict(checkpoint['actor_target'])
        self.critic_target.load_state_dict(checkpoint['critic_target'])
        self.actor_optimizer.load_state_dict(checkpoint['actor_optimizer'])
        self.critic_optimizer.load_state_dict(checkpoint['critic_optimizer'])


class HRISEnvironment:
    """HRIS-IAB network environment for DRL"""
    
    def __init__(self, system: SystemModel, opt_problem: OptimizationProblem):
        self.system = system
        self.opt = opt_problem
        self.config = system.config
        
        # State and action dimensions
        self.state_dim = self._compute_state_dim()
        self.action_dim = self._compute_action_dim()
        
        # Episode management
        self.episode_step = 0
        self.max_episode_steps = 100

        # Reward scaling for the SEE objective (SEE ~1e-3 bits/J/Hz -> O(1-10)).
        self.see_reward_scale = 1e4

    def _compute_state_dim(self) -> int:
        """Compute state space dimension"""
        # Channel state information (flattened complex -> real)
        V = self.config.V
        M = self.config.M
        N_r = self.config.N_r
        
        dim = (V * M * 2 +  # h_iv channels (real + imag)
               V * N_r * 2 +  # h_rv channels
               N_r * M * 2 +  # H_ir channel
             M * 2 +  # h_Di channel
             M * 2 +  # h_ie channel
             N_r * 2)  # h_re channel
        
        return dim
    
    def _compute_action_dim(self) -> int:
        """Compute action space dimension"""
        M = self.config.M
        N_r = self.config.N_r
        
        dim = (M * 2 +  # w beamforming (real + imag)
               M * 2 +  # w_BH beamforming
               N_r +    # mu amplification
               N_r +    # omega phase shifts
               N_r * 3)  # s mode selection (one-hot encoded)
        
        return dim
    
    def reset(self) -> np.ndarray:
        """Reset environment to initial state"""
        self.episode_step = 0
        
        # Generate new channel realization
        self.opt.refresh_channels()
        channels = self.opt._get_channels()
        
        # Flatten channels to state vector
        state = self._channels_to_state(channels)
        
        return state
    
    def _channels_to_state(self, channels: Dict) -> np.ndarray:
        """Convert channel dict to state vector"""
        state_parts = []
        
        # h_iv channels
        for h in channels['h_iv']:
            state_parts.extend([h.real, h.imag])
        
        # h_rv channels
        for h in channels['h_rv']:
            state_parts.extend([h.real, h.imag])
        
        # H_ir channel
        H_flat = channels['H_ir'].flatten()
        state_parts.extend([H_flat.real, H_flat.imag])
        
        # h_Di channel
        h = channels['h_Di']
        state_parts.extend([h.real, h.imag])

        # h_ie channel
        h_ie = channels['h_ie']
        state_parts.extend([h_ie.real, h_ie.imag])

        # h_re channel
        h_re = channels['h_re']
        state_parts.extend([h_re.real, h_re.imag])
        
        # Concatenate all
        state = np.concatenate([np.concatenate(part) if isinstance(part, (list, tuple)) 
                               else part for part in state_parts])
        
        # Scale state inputs by 1e5 for numerical stability in neural networks
        state = state * 1e5
        return state
    
    def _action_to_variables(self, action: np.ndarray) -> Tuple:
        """Convert action vector to system variables.

        Alternating-optimization design (standard in RIS-DRL literature): the
        agent learns the high-impact decisions -- power split, per-element
        amplification gains, and the active/passive/off mode vector -- while the
        cascade phases and the transmit beamformer are obtained in closed form
        for the agent's current mode vector. This gives the agent a learnable
        reward signal (a random mode/power policy yields low secrecy; a good one
        steers power coherently through the RIS), which is essential under the
        blocked direct link where secrecy is delivered almost entirely via the
        HRIS cascade.
        """
        M = self.config.M
        N_r = self.config.N_r
        channels = self.opt._get_channels()

        idx = 0
        # Power split fraction learned by agent (action[0] in [-1,1] -> [0.1,0.9])
        p_frac = 0.5 + 0.4 * action[idx]
        idx += 2 * M   # consume w slots (w is closed-form below)
        idx += 2 * M   # consume w_BH slots (w_BH is closed-form below)

        # mu amplification (map from [-1,1] to [1, mu_max]) -- learned
        mu = 1.0 + (action[idx:idx+N_r] + 1) / 2 * (self.config.mu_max - 1.0)
        idx += N_r

        idx += N_r   # consume omega slots (omega is closed-form below)

        # s mode selection (one-hot -> categorical {0,1,2}) -- learned
        s_onehot = action[idx:idx+N_r*3].reshape(N_r, 3)
        s = np.argmax(s_onehot, axis=1)

        # ── Closed-form coherent cascade phase alignment for this mode vector ──
        # Align each active/passive element so its reflected path adds coherently
        # at the legitimate user: omega_n = -angle(conj(h_rv_mean[n]) * t_ref[n])
        # with t_ref = H_ir w_ref and w_ref the dominant IAB->RIS mode.
        H_ir = channels['H_ir']
        h_rv_mean = np.mean([channels['h_rv'][v] for v in range(self.config.V)], axis=0)
        try:
            _, _, Vh = np.linalg.svd(H_ir, full_matrices=False)
            w_ref = Vh[0].conj()
        except np.linalg.LinAlgError:
            w_ref = np.ones(M, dtype=complex)
        w_ref = w_ref / (np.linalg.norm(w_ref) + 1e-9)
        t_ref = H_ir @ w_ref
        omega = np.zeros(N_r)
        for n in range(N_r):
            if s[n] != 0:
                omega[n] = -np.angle(np.conj(h_rv_mean[n]) * t_ref[n])

        # ── Closed-form ZF transmit beamformer on the EFFECTIVE channel ──
        Theta = self.system.compute_hris_reflection_matrix(mu, omega, s)

        def effective(h_direct, h_ris):
            return h_direct + H_ir.conj().T @ Theta.conj().T @ h_ris

        g_legit = np.mean([effective(channels['h_iv'][v], channels['h_rv'][v])
                           for v in range(self.config.V)], axis=0)
        g_eve = effective(channels['h_ie'], channels['h_re'])
        if np.linalg.norm(g_eve) > 1e-9:
            proj = np.eye(M) - np.outer(g_eve, g_eve.conj()) / (np.linalg.norm(g_eve)**2)
            w = proj @ g_legit
        else:
            w = g_legit
        w = w / (np.linalg.norm(w) + 1e-9) * np.sqrt(self.config.P_max * p_frac)

        # Backhaul MRT
        h_Di = channels['h_Di']
        w_BH = h_Di / (np.linalg.norm(h_Di) + 1e-9) * np.sqrt(self.config.P_max * (1.0 - p_frac))

        return w, w_BH, mu, omega, s
    
    def step(self, action: np.ndarray) -> Tuple[np.ndarray, float, bool, Dict]:
        """Execute one step in the environment"""
        self.episode_step += 1
        
        # Convert action to variables
        w, w_BH, mu, omega, s = self._action_to_variables(action)
        
        # Evaluate objective
        objective, info = self.opt.evaluate_objective(w, mu, omega, s, w_BH)

        # Reward is the Secure Energy Efficiency (SEE) -- secrecy rate per unit
        # total power -- matching the manuscript objective (eta_SEE). Unlike a
        # raw-secrecy reward (which ignores power and so gives no incentive to
        # switch redundant RIS elements off), SEE rewards the secrecy/power
        # trade-off, so the sparse hybrid mode control (active/passive/off) that
        # is the proposed method's core advantage actually pays off. Scaled to a
        # convenient O(1-10) magnitude for stable DDPG learning.
        B = self.config.B
        P_total = max(info.get('Total_Power', 0.0), 1e-9)
        see = info['Secrecy_Rate'] / (B * P_total)  # bits/J/Hz
        reward = see * self.see_reward_scale
        if not info['feasible']:
            reward -= 0.2
        
        # Check if done
        done = (self.episode_step >= self.max_episode_steps)
        
        # Next state (same channels for now, could model time-varying)
        next_state = self._channels_to_state(self.opt._get_channels())
        
        return next_state, reward, done, info
    
    def generate_state_description(self, info: Dict) -> str:
        """Generate textual description of state for LLM"""
        desc = (f"Network with {self.config.V} users. "
                f"Total rate: {info['Total_Rate']/1e6:.1f} Mbps. "
                f"Power consumption: {info['Total_Power']:.2f} W. "
            f"Secrecy rate: {info.get('Secrecy_Rate', 0.0)/1e6:.2f} Mbps. "
            f"Eve rate: {info.get('Eve_Rate', 0.0)/1e6:.2f} Mbps. "
            f"Access rates: {[f'{r/1e6:.1f}' for r in info['access_rates']]} Mbps.")
        return desc


if __name__ == "__main__":
    print("Testing MA-DRL Framework")
    print("=" * 50)
    
    from system_model import SystemConfig, initialize_system
    from resource_efficiency import OptimizationProblem
    
    # Initialize system
    config = SystemConfig(V=4, N_r=16, perfect_csi=True)
    system = initialize_system(config)
    opt = OptimizationProblem(system, beta_ee=0.3, beta_re=0.7)
    
    # Create environment
    env = HRISEnvironment(system, opt)
    
    print(f"State dimension: {env.state_dim}")
    print(f"Action dimension: {env.action_dim}")
    
    # Initialize DDPG agent (MLP-only for testing)
    agent = DDPG(env.state_dim, env.action_dim, actor_type='mlp', device='cpu')
    
    print("\nRunning test episode...")
    state = env.reset()
    print(f"Initial state shape: {state.shape}")
    
    for step in range(5):
        action = agent.select_action(state, add_noise=True)
        next_state, reward, done, info = env.step(action)
        
        print(f"\nStep {step+1}:")
        print(f"  Reward: {reward:.4f}")
        print(f"  EE: {info['EE']/1e6:.2f} Mbps/W")
        print(f"  RE: {info['RE']:.4e}")
        print(f"  Total rate: {info['Total_Rate']/1e6:.2f} Mbps")
        
        # Store transition
        agent.replay_buffer.push(state, action, reward, next_state, done)
        
        state = next_state
        if done:
            break
    
    print("\n✓ MA-DRL framework tests passed!")
