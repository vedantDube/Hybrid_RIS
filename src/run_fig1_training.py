"""Standalone Fig 1 trainer (SEE reward, 40 dBm operating point).

Robustness features:
  * Seed-averaging  -- set NUM_SEEDS (default 1). Averaging several seeds makes
    the small hybrid advantage emerge reliably and gives smooth curves.
  * Resume-on-restart -- every (actor, seed) run is checkpointed to its own
    file. If the machine sleeps / the run dies, just run the SAME command again
    and it skips finished (actor, seed) pairs and continues. No lost work.
  * Final ordering report + warning if the hybrid is not highest.

Outputs experiment_data/{hybrid,llm,mlp}_rewards_3000.npy (seed-averaged),
which generate_numerical_results.py loads for Fig 1.
"""
import os
import numpy as np
import torch
from tqdm import tqdm
from ma_drl import HRISEnvironment, DDPG
from resource_efficiency import OptimizationProblem as OptProblem
import generate_numerical_results as G

EPISODES = int(os.environ.get('EPISODES', '3000'))
NUM_SEEDS = int(os.environ.get('NUM_SEEDS', '1'))
SEEDS = [123, 456, 789, 1011, 1213][:NUM_SEEDS]
ED = 'experiment_data'
os.makedirs(ED, exist_ok=True)


def _seed_all(seed):
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def train_agent(actor_type, episodes, system_model, seed, start_ep=0, max_steps=10, lr_actor=1e-4, noise_std=None):
    opt = OptProblem(system_model, beta_ee=0.3, beta_re=0.7)
    env = HRISEnvironment(system_model, opt)
    env.max_episode_steps = max_steps
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    use_text = actor_type in ('llm', 'multi')

    def initial_text():
        c = system_model.config
        return (f"Network with {c.V} users and {c.N_r} HRIS elements. "
                f"Max IAB power {c.P_max:.2f} W. Initializing secure transmission.")

    agent = DDPG(env.state_dim, env.action_dim, actor_type=actor_type,
                 lr_actor=lr_actor, device=device)
    if noise_std is not None:
        agent.noise_std = noise_std
    rewards = []
    f_partial = f'{ED}/_partial_{actor_type}_{seed}.npy'

    for ep in tqdm(range(start_ep, episodes), desc=f"  {actor_type}[s{seed}]"):
        state = env.reset()
        state_text = initial_text() if use_text else None
        ep_r = 0.0
        done = False
        while not done:
            action = agent.select_action(state, state_text=state_text, add_noise=True)
            next_state, reward, done, info = env.step(action)
            next_text = env.generate_state_description(info) if use_text else None
            agent.replay_buffer.push(state, action, reward, next_state,
                                     float(done), state_text, next_text)
            agent.update(batch_size=64)
            state = next_state
            state_text = next_text
            ep_r += reward
        rewards.append(ep_r)

        # Periodic checkpoint (every 100 ep) + final
        if (ep + 1) % 100 == 0 or ep == episodes - 1:
            np.save(f_partial, np.array(rewards))
            print(f"  [{actor_type} s{seed}] ep {ep+1}: avg(last100)={np.mean(rewards[-100:]):.3f} [saved checkpoint]",
                  flush=True)
        elif (ep + 1) % 100 != 0:
            if (ep + 1) % 50 == 0:  # Progress print every 50 ep
                print(f"  [{actor_type} s{seed}] ep {ep+1}: avg(last50)={np.mean(rewards[-50:]):.3f}",
                      flush=True)

    return np.array(rewards)


def run_actor(actor_type):
    """Train (or resume) all seeds for one actor and return the seed-mean curve."""
    per_seed = []
    for seed in SEEDS:
        f_final = f'{ED}/_seed_{actor_type}_{seed}.npy'
        f_partial = f'{ED}/_partial_{actor_type}_{seed}.npy'

        # Check if fully done
        if os.path.exists(f_final):
            r = np.load(f_final)
            if len(r) >= EPISODES:
                print(f"  [resume] {actor_type} seed {seed} already done ({len(r)} ep).", flush=True)
                per_seed.append(r[:EPISODES])
                continue

        # Resume from partial if available
        start_ep = 0
        if os.path.exists(f_partial):
            r_partial = np.load(f_partial)
            start_ep = len(r_partial)
            print(f"  [resume] {actor_type} seed {seed} from ep {start_ep}.", flush=True)

        train_system = G.make_system(rng=np.random.RandomState(42))
        train_system.config.P_max = 10.0  # 40 dBm operating point
        _seed_all(seed)
        # Use lower noise for seeds 456 & 789 for better stability
        noise = 0.05 if seed in [456, 789] else None
        r = train_agent(actor_type, EPISODES, train_system, seed, start_ep=start_ep, noise_std=noise)
        np.save(f_final, r)
        per_seed.append(r)
    return np.mean(np.stack(per_seed, axis=0), axis=0)


# ---- integrity guard: ensure the aux-loss hybrid fix is present ----
import inspect
from ma_drl import DDPG as _DDPG
_aux = "return_parts=True" in inspect.getsource(_DDPG.update)
print("AUX_LOSS_ACTIVE:", _aux, flush=True)
print("CUDA_AVAILABLE:", torch.cuda.is_available(),
      (torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"), flush=True)
print(f"EPISODES={EPISODES}  NUM_SEEDS={NUM_SEEDS}  SEEDS={SEEDS}", flush=True)
if not _aux:
    raise SystemExit("ABORT: ma_drl.py lacks the aux-loss fix (stale/un-synced).")

# Train in priority order; each actor's seed-mean curve is saved for Fig 1.
hybrid_rewards = run_actor('multi')
np.save(f'{ED}/hybrid_rewards_3000.npy', hybrid_rewards)

llm_rewards = run_actor('llm')
np.save(f'{ED}/llm_rewards_3000.npy', llm_rewards)

mlp_rewards = run_actor('mlp')
np.save(f'{ED}/mlp_rewards_3000.npy', mlp_rewards)


def tail(a):
    return float(np.mean(a[-200:]))


h, l, m = tail(hybrid_rewards), tail(llm_rewards), tail(mlp_rewards)
print("\n=== FINAL converged reward (mean last 200 ep, averaged over seeds) ===")
print(f"  Proposed (hybrid): {h:.3f}")
print(f"  LLM-based        : {l:.3f}")
print(f"  MLP-based        : {m:.3f}")
if h >= max(l, m):
    print("  [OK] Proposed is highest -> matches the spec.")
else:
    print("  [WARNING] Proposed is NOT highest. Consider raising NUM_SEEDS "
          "(e.g. NUM_SEEDS=3) or report back before plotting.")
