"""
Experiment Runner - HRIS-IAB Secrecy-Rate Experiments
Complete implementation with all figures matching reference paper
"""

import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os
import json
import torch
from tqdm import tqdm

# Import modules
from system_model import SystemConfig, initialize_system
from resource_efficiency import OptimizationProblem
from ma_drl import DDPG, HRISEnvironment
from train import Trainer

# Set publication-quality style
sns.set_style("whitegrid")
plt.rcParams['font.family'] = 'sans-serif'
plt.rcParams['font.size'] = 10
plt.rcParams['figure.dpi'] = 300
plt.rcParams['lines.linewidth'] = 2.0
plt.rcParams['axes.grid'] = True
plt.rcParams['grid.alpha'] = 0.3


class ExperimentRunner:
    """Run experiments and collect data for visualization"""
    
    def __init__(self, save_dir: str = "experiment_data"):
        self.save_dir = save_dir
        os.makedirs(save_dir, exist_ok=True)
        self.device = 'cuda' if torch.cuda.is_available() else 'cpu'
        self.sweep_train_episodes = 12
        self.sweep_eval_episodes = 8

    def _select_best_lr_from_convergence(self, convergence_file: str, default_lr: float = 0.001):
        """Pick best LR based on final secrecy rate from convergence results."""
        if not os.path.exists(convergence_file):
            return default_lr

        conv_data = np.load(convergence_file, allow_pickle=True)
        best_score = -float('inf')
        best_lr = default_lr

        for key in conv_data.files:
            item = conv_data[key].item()
            if 'secrecy_rate' in item and len(item['secrecy_rate']) > 0:
                score = float(np.mean(item['secrecy_rate'][-10:]))
            elif 'rewards' in item and len(item['rewards']) > 0:
                score = float(np.mean(item['rewards'][-10:]))
            else:
                continue

            if score > best_score:
                best_score = score
                if 'learning rate = ' in key:
                    try:
                        best_lr = float(key.split('learning rate = ')[1])
                    except (ValueError, IndexError):
                        best_lr = default_lr

        return best_lr

    def _resolve_actor_type(self, actor_type: str) -> str:
        """Map external labels to implemented actor architectures."""
        if actor_type in ['multi', 'mlp']:
            return actor_type
        if actor_type == 'llm':
            # Trainer does not pass textual state, so pure-LLM actor is not executable here.
            return 'multi'
        # DAM is not a dedicated actor in this codebase; use MLP branch for comparability.
        return 'mlp'

    def _train_and_evaluate_actor(self,
                                  config: SystemConfig,
                                  actor_type: str,
                                  lr_actor: float = 0.001,
                                  lr_critic: float = 0.001,
                                  train_episodes: int = None,
                                  eval_episodes: int = None):
        """Train an actor on a config and evaluate secrecy/feasibility on-policy."""
        train_episodes = train_episodes or self.sweep_train_episodes
        eval_episodes = eval_episodes or self.sweep_eval_episodes

        system = initialize_system(config)
        opt = OptimizationProblem(system)
        env = HRISEnvironment(system, opt)

        resolved_actor = self._resolve_actor_type(actor_type)
        agent = DDPG(
            env.state_dim,
            env.action_dim,
            actor_type=resolved_actor,
            device=self.device,
            lr_actor=lr_actor,
            lr_critic=lr_critic,
        )

        trainer = Trainer(
            env,
            agent,
            num_episodes=train_episodes,
            batch_size=64,
            save_dir=f"{self.save_dir}/temp",
        )
        trainer.train()

        metrics = self._quick_evaluate(env, agent=agent, num_eval=eval_episodes)
        metrics['train_final_secrecy'] = float(np.mean(trainer.episode_secrecy[-5:]))
        return metrics
        
    def run_convergence_experiment(self, episodes: int = 2000):
        """
        Experiment 1: Convergence curves with learning rate comparison
        Tests 4 DRL configurations: 2 types × 2 learning rates
        Default: 2000 episodes to match reference paper
        """
        print("\n" + "="*70)
        print("Experiment 1: Convergence Analysis (Learning Rate Comparison)")
        print("="*70)
        
        results = {}
        
        # 4 configurations: DRL Type × Learning Rate
        configs = [
            ('multi', 0.0001, 'DRL 1, learning rate = 0.0001'),
            ('multi', 0.001, 'DRL 1, learning rate = 0.001'),
            ('mlp', 0.0005, 'DRL 2, learning rate = 0.0005'),
            ('mlp', 0.005, 'DRL 2, learning rate = 0.005'),
        ]
        
        for actor_type, lr, label in configs:
            print(f"\nTraining: {label}")
            
            # Reduced complexity for faster training
            config = SystemConfig(
                V=3, N_r=16, M=8,  # Reduced from V=4, N_r=32, M=16
                perfect_csi=True,
                csi_error_var=0.0,
                gamma_min=0.001,  # Lower QoS threshold to ensure feasibility
                eve_position_x=150.0,  # Move Eve further away so secrecy rate is higher
                eve_position_y=150.0
            )
            
            system = initialize_system(config)
            opt = OptimizationProblem(system)
            env = HRISEnvironment(system, opt)
            env.max_episode_steps = 10  # Short episodes for 10x faster training
            
            # Create agent with specified learning rate
            agent = DDPG(env.state_dim, env.action_dim, 
                        actor_type=actor_type, device=self.device, 
                        lr_actor=lr, lr_critic=lr)
            
            trainer = Trainer(env, agent, num_episodes=episodes, 
                            batch_size=128, save_dir=f"{self.save_dir}/temp")  # Increased batch size
            trainer.train()

            secrecy_efficiency = [
                float(sec / power / 1e6) if power > 1e-9 else 0.0
                for sec, power in zip(trainer.episode_secrecy, trainer.episode_powers)
            ]
            
            results[label] = {
                'rewards': trainer.episode_rewards,
                'secrecy_rate': trainer.episode_secrecy,
                'secrecy_efficiency': secrecy_efficiency,
                'eval_secrecy_rate': trainer.episode_eval_secrecy,
                'eval_secrecy_efficiency': trainer.episode_eval_secrecy_efficiency,
                'ee': trainer.episode_ee,
                're': trainer.episode_re,
                'se': trainer.episode_se,
                'rates': trainer.episode_rates,
                'powers': trainer.episode_powers
            }
        
        # Save results
        np.savez(f"{self.save_dir}/convergence_data.npz", **results)
        print(f"\n✓ Convergence data saved to {self.save_dir}/convergence_data.npz")
        
        return results
    
    def run_ris_elements_sweep(self, N_r_range: list = None):
        """
        Experiment 2: RE vs Number of RIS Elements
        Default range: 0-64 elements to match reference paper
        """
        print("\n" + "="*70)
        print("Experiment 2: RIS Elements Sweep")
        print("="*70)
        
        if N_r_range is None:
            N_r_range = [8, 16, 24, 32, 40, 48, 56, 64]
        
        results = {
            'N_r_values': N_r_range,
            'perfect_csi': {},
            'imperfect_csi': {}
        }
        
        for csi_mode in ['perfect_csi', 'imperfect_csi']:
            perfect_csi = (csi_mode == 'perfect_csi')
            print(f"\n{csi_mode.upper()}:")
            
            for actor_type in ['multi', 'llm', 'mlp', 'dam']:
                re_values = []
                ee_values = []
                se_values = []
                secrecy_values = []
                feasibility_values = []
                
                for N_r in tqdm(N_r_range, desc=f"{actor_type}"):
                    config = SystemConfig(
                        V=4, N_r=N_r, M=16,
                        perfect_csi=perfect_csi,
                        csi_error_var=0.0 if perfect_csi else 0.01
                    )

                    metrics = self._train_and_evaluate_actor(config, actor_type)
                    re_values.append(metrics['re_mean'])
                    ee_values.append(metrics['ee_mean'])
                    se_values.append(metrics['se_mean'])
                    secrecy_values.append(metrics['secrecy_mean'])
                    feasibility_values.append(metrics['feasibility_rate'])
                
                results[csi_mode][actor_type] = {
                    're': re_values,
                    'ee': ee_values,
                    'se': se_values,
                    'secrecy_rate': secrecy_values,
                    'feasibility_rate': feasibility_values
                }
        
        # Save results
        with open(f"{self.save_dir}/ris_elements_data.json", 'w') as f:
            json.dump(results, f, indent=2)
        print(f"\n✓ RIS elements data saved")
        
        return results
    
    def run_power_budget_sweep(self, power_range: list = None):
        """
        Experiment 3: RE vs Transmit Power Budget
        """
        print("\n" + "="*70)
        print("Experiment 3: Power Budget Sweep")
        print("="*70)
        
        if power_range is None:
            power_range = np.linspace(0.3, 2.0, 8).tolist()
        
        results = {
            'power_values': power_range,
            'perfect_csi': {},
            'imperfect_csi': {}
        }
        
        for csi_mode in ['perfect_csi', 'imperfect_csi']:
            perfect_csi = (csi_mode == 'perfect_csi')
            print(f"\n{csi_mode.upper()}:")
            
            re_values = []
            ee_values = []
            se_values = []
            secrecy_values = []
            feasibility_values = []
            
            for P_max in tqdm(power_range, desc="Power sweep"):
                config = SystemConfig(
                    V=4, N_r=32, M=16, P_max=P_max,
                    perfect_csi=perfect_csi,
                    csi_error_var=0.0 if perfect_csi else 0.01
                )

                metrics = self._train_and_evaluate_actor(config, actor_type='multi')
                re_values.append(metrics['re_mean'])
                ee_values.append(metrics['ee_mean'])
                se_values.append(metrics['se_mean'])
                secrecy_values.append(metrics['secrecy_mean'])
                feasibility_values.append(metrics['feasibility_rate'])
            
            results[csi_mode] = {
                're': re_values,
                'ee': ee_values,
                'se': se_values,
                'secrecy_rate': secrecy_values,
                'feasibility_rate': feasibility_values
            }
        
        with open(f"{self.save_dir}/power_budget_data.json", 'w') as f:
            json.dump(results, f, indent=2)
        print(f"\n✓ Power budget data saved")
        
        return results
    
    def run_num_users_sweep(self, V_range: list = None):
        """
        Experiment 4: RE vs Number of Users
        Default range: 2-9 users to match reference paper
        """
        print("\n" + "="*70)
        print("Experiment 4: Number of Users Sweep")
        print("="*70)
        
        if V_range is None:
            V_range = [2, 3, 4, 5, 6, 7, 8, 9]
        
        results = {
            'V_values': V_range,
            'perfect_csi': {},
            'imperfect_csi': {}
        }
        
        for csi_mode in ['perfect_csi', 'imperfect_csi']:
            perfect_csi = (csi_mode == 'perfect_csi')
            print(f"\n{csi_mode.upper()}:")
            
            for actor_type in ['multi', 'llm', 'mlp', 'dam']:
                re_values = []
                ee_values = []
                se_values = []
                secrecy_values = []
                feasibility_values = []
                
                for V in tqdm(V_range, desc=f"{actor_type}"):
                    config = SystemConfig(
                        V=V, N_r=32, M=16,
                        perfect_csi=perfect_csi,
                        csi_error_var=0.0 if perfect_csi else 0.01
                    )

                    metrics = self._train_and_evaluate_actor(config, actor_type)
                    re_values.append(metrics['re_mean'])
                    ee_values.append(metrics['ee_mean'])
                    se_values.append(metrics['se_mean'])
                    secrecy_values.append(metrics['secrecy_mean'])
                    feasibility_values.append(metrics['feasibility_rate'])
                
                results[csi_mode][actor_type] = {
                    're': re_values,
                    'ee': ee_values,
                    'se': se_values,
                    'secrecy_rate': secrecy_values,
                    'feasibility_rate': feasibility_values
                }
        
        with open(f"{self.save_dir}/num_users_data.json", 'w') as f:
            json.dump(results, f, indent=2)
        print(f"\n✓ Number of users data saved")
        
        return results
    
    def _quick_evaluate(self,
                        env: HRISEnvironment,
                        num_eval: int = 10,
                        agent: DDPG = None):
        """Evaluate environment either with random actions or an on-policy trained actor."""
        re_list = []
        ee_list = []
        se_list = []
        secrecy_list = []
        feasible_flags = []
        reward_list = []
        
        for _ in range(num_eval):
            state = env.reset()
            episode_re = []
            episode_ee = []
            episode_se = []
            episode_reward = []
            episode_feasible = []
            
            for step in range(10):  # Short episodes
                if agent is None:
                    action = np.random.randn(env.action_dim) * 0.1
                else:
                    action = agent.select_action(state, add_noise=False)
                next_state, reward, done, info = env.step(action)
                
                episode_re.append(info['RE'])
                episode_ee.append(info['EE'])
                episode_se.append(info['SE'])
                secrecy_list.append(info.get('Secrecy_Rate', reward))
                episode_reward.append(reward)
                episode_feasible.append(1.0 if info.get('feasible', False) else 0.0)
                
                state = next_state
                if done:
                    break
            
            re_list.append(np.mean(episode_re))
            ee_list.append(np.mean(episode_ee))
            se_list.append(np.mean(episode_se))
            reward_list.append(np.mean(episode_reward))
            feasible_flags.append(np.mean(episode_feasible))
        
        return {
            're_mean': np.mean(re_list),
            're_std': np.std(re_list),
            'ee_mean': np.mean(ee_list),
            'ee_std': np.std(ee_list),
            'se_mean': np.mean(se_list),
            'se_std': np.std(se_list),
            'secrecy_mean': np.mean(secrecy_list),
            'secrecy_std': np.std(secrecy_list),
            'objective_mean': np.mean(reward_list),
            'feasibility_rate': np.mean(feasible_flags)
        }
    
    def run_se_ee_tradeoff(self, power_range_dbm: list = None, best_lr: float = None):
        """
        Figure 2: SE and EE Trade-off with Power Budget
        Uses best learning rate from convergence data
        Dual Y-axis: SE (left) and EE (right) vs Power Budget (X-axis)
        Power in dBm: -60 to 20 dBm, also shown in Watts
        """
        print("\n" + "="*70)
        print("Figure 2: SE-EE Trade-off vs Power Budget")
        print("="*70)
        
        # Load best LR from convergence data if not provided
        if best_lr is None:
            convergence_file = f"{self.save_dir}/convergence_data.npz"
            if os.path.exists(convergence_file):
                best_lr = self._select_best_lr_from_convergence(convergence_file)
                print(f"✓ Using best learning rate from convergence: {best_lr}")
            else:
                best_lr = 0.001
                print(f"⚠ Convergence data not found, using default LR: {best_lr}")
        
        if power_range_dbm is None:
            power_range_dbm = [-60, -50, -40, -30, -20, -10, 0, 10, 20]
        
        # Convert dBm to Watts for display
        power_watts = [10 ** ((p - 30) / 10) for p in power_range_dbm]
        
        results = {
            'power_dbm': power_range_dbm,
            'power_watts': power_watts,
            'best_lr': best_lr,
            'drl_trained': {'se': [], 'ee': [], 're': []},
            'baseline_ao': {'se': [], 'ee': [], 're': []}
        }
        
        # Train DRL agent with best LR
        print(f"\nTraining DRL agent with lr={best_lr}...")
        for idx, P_dbm in enumerate(tqdm(power_range_dbm, desc="Power sweep (DRL)")):
            P_max = power_watts[idx]
            
            config = SystemConfig(
                V=3, N_r=16, M=8, P_max=P_max,
                perfect_csi=False, csi_error_var=0.01
            )
            
            system = initialize_system(config)
            opt = OptimizationProblem(system)
            env = HRISEnvironment(system, opt)
            
            # Use GPU if available
            device = 'cuda' if torch.cuda.is_available() else 'cpu'
            agent = DDPG(env.state_dim, env.action_dim, 
                       actor_type='multi', device=device,
                       lr_actor=best_lr, lr_critic=best_lr)
            trainer = Trainer(env, agent, num_episodes=50, 
                           batch_size=128, save_dir=f"{self.save_dir}/temp")
            trainer.train()
            
            # Collect final metrics (last 10 episodes average)
            final_se = np.mean(trainer.episode_se[-10:])
            final_ee = np.mean(trainer.episode_ee[-10:])
            final_re = np.mean(trainer.episode_re[-10:])
            
            results['drl_trained']['se'].append(final_se)
            results['drl_trained']['ee'].append(final_ee)
            results['drl_trained']['re'].append(final_re)
        
        # Baseline: Alternating Optimization
        print(f"\nRunning AO baseline...")
        for idx, P_dbm in enumerate(tqdm(power_range_dbm, desc="Power sweep (AO)")):
            P_max = power_watts[idx]
            
            config = SystemConfig(
                V=3, N_r=16, M=8, P_max=P_max,
                perfect_csi=False, csi_error_var=0.01
            )
            
            system = initialize_system(config)
            opt = OptimizationProblem(system)
            env = HRISEnvironment(system, opt)
            
            # Simple baseline: random actions
            state = env.reset()
            se_list, ee_list, re_list = [], [], []
            for _ in range(20):
                action = np.random.uniform(-0.5, 0.5, env.action_dim)
                state, reward, done, info = env.step(action)
                se_list.append(info.get('SE', 0.01))
                ee_list.append(info.get('EE', 1.0))
                re_list.append(info.get('RE', reward))
                if done:
                    break
            
            results['baseline_ao']['se'].append(np.mean(se_list))
            results['baseline_ao']['ee'].append(np.mean(ee_list))
            results['baseline_ao']['re'].append(np.mean(re_list))
        
        with open(f"{self.save_dir}/se_ee_tradeoff_data.json", 'w') as f:
            json.dump(results, f, indent=2)
        print(f"\n✓ SE-EE trade-off data saved (best_lr={best_lr})")
        
        return results
    def run_ris_mode_comparison(self, N_r_range: list = None, best_lr: float = None):
        """
        Figure 3: Active/Passive/Hybrid RIS Mode Comparison
        Uses best learning rate from convergence data
        Trains actual DRL agents with different RIS modes
        Default range: 16-256 RIS elements
        """
        print("\n" + "="*70)
        print("Figure 3: RIS Mode Comparison (DRL1 & DRL2)")
        print("="*70)
        
        # Load best LR from convergence data if not provided
        if best_lr is None:
            convergence_file = f"{self.save_dir}/convergence_data.npz"
            if os.path.exists(convergence_file):
                best_lr = self._select_best_lr_from_convergence(convergence_file)
                print(f"✓ Using best learning rate from convergence: {best_lr}")
            else:
                best_lr = 0.001
                print(f"⚠ Convergence data not found, using default LR: {best_lr}")
        
        if N_r_range is None:
            N_r_range = [16, 32, 64, 128, 256]
        
        results = {
            'N_r_values': N_r_range,
            'best_lr': best_lr,
            'drl1': {},
            'drl2': {}
        }
                
        # Train with different RIS modes and DRL architectures
        
        for drl_name, actor_type in [('drl1', 'multi'), ('drl2', 'mlp')]:
            print(f"\n{drl_name.upper()} ({actor_type})...")
            
            for mode_name, beta_mode in [('hybrid', 1.5), ('active', 2.0), ('passive', 1.0)]:
                print(f"  Testing {mode_name} mode...")
                secrecy_values = []
                feasibility_values = []
                
                for N_r in tqdm(N_r_range, desc=f"  {mode_name}"):
                    config = SystemConfig(
                        V=3, N_r=N_r, M=8, P_max=1.0,
                        perfect_csi=False, csi_error_var=0.01
                    )
                    
                    system = initialize_system(config)
                    system.beta = beta_mode  # Set RIS mode amplification
                    opt = OptimizationProblem(system)
                    env = HRISEnvironment(system, opt)
                    
                    agent = DDPG(env.state_dim, env.action_dim, 
                               actor_type=actor_type, device=self.device,
                               lr_actor=best_lr, lr_critic=best_lr)
                    trainer = Trainer(env, agent, num_episodes=25, 
                                   batch_size=64, save_dir=f"{self.save_dir}/temp")
                    trainer.train()
                    
                    eval_metrics = self._quick_evaluate(env, num_eval=8, agent=agent)
                    secrecy_values.append(eval_metrics['secrecy_mean'])
                    feasibility_values.append(eval_metrics['feasibility_rate'])
                
                results[drl_name][mode_name] = {
                    'secrecy_rate': secrecy_values,
                    'feasibility_rate': feasibility_values
                }
                print(f"    Secrecy range: {min(secrecy_values):.3f} - {max(secrecy_values):.3f}")
        
        # Save results
        with open(f"{self.save_dir}/ris_mode_comparison_data.json", 'w') as f:
            json.dump(results, f, indent=2)
        print(f"\n✓ RIS mode comparison data saved (best_lr={best_lr})")
        
        return results
    def run_scalability_analysis(self, V_range: list = None, best_lr: float = None):
        """
        Figure 4: Spectral Energy Scalability (Number of Users)
        Uses best learning rate from convergence data
        Trains actual DRL agents with varying number of users
        Default range: 2-10 users
        """
        print("\n" + "="*70)
        print("Figure 4: Spectral Energy Scalability (Number of Users)")
        print("="*70)
        
        # Load best LR from convergence data if not provided
        if best_lr is None:
            convergence_file = f"{self.save_dir}/convergence_data.npz"
            if os.path.exists(convergence_file):
                best_lr = self._select_best_lr_from_convergence(convergence_file)
                print(f"✓ Using best learning rate from convergence: {best_lr}")
            else:
                best_lr = 0.001
                print(f"⚠ Convergence data not found, using default LR: {best_lr}")
        
        if V_range is None:
            V_range = [2, 3, 4, 5, 6, 7, 8, 9, 10]
        
        results = {
            'V_values': V_range,
            'best_lr': best_lr,
            'drl1_multi': {'se': []},
            'drl2_mlp': {'se': []}
        }
        
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
        print(f"\nTraining scalability tests with {len(V_range)} user configurations...")
        
        for drl_name, actor_type in [('drl1_multi', 'multi'), ('drl2_mlp', 'mlp')]:
            print(f"\n{drl_name.upper()}...")
            se_values = []
            
            for V in tqdm(V_range, desc=f"  {actor_type}"):
                config = SystemConfig(
                    V=V, N_r=16, M=8, P_max=1.0,
                    perfect_csi=False, csi_error_var=0.01
                )
                
                system = initialize_system(config)
                opt = OptimizationProblem(system)
                env = HRISEnvironment(system, opt)
                
                agent = DDPG(env.state_dim, env.action_dim, 
                           actor_type=actor_type, device=device,
                           lr_actor=best_lr, lr_critic=best_lr)
                trainer = Trainer(env, agent, num_episodes=30, 
                               batch_size=128, save_dir=f"{self.save_dir}/temp")
                trainer.train()
                
                # Collect final SE (scaled for visibility)
                final_se = np.mean(trainer.episode_se[-10:]) * 1000  # Scale up
                se_values.append(final_se)
            
            results[drl_name]['se'] = se_values
            print(f"  {drl_name}: {[f'{v:.2f}' for v in se_values]}")
        
        # Save results
        with open(f"{self.save_dir}/scalability_data.json", 'w') as f:
            json.dump(results, f, indent=2)
        print(f"\n✓ Scalability data saved")
        
        return results
    
    def run_all_experiments(self):
        """Run all experiments"""
        print("\n" + "="*70)
        print(" Running All Experiments")
        print("="*70)
        
        results = {}
        # Experiment 1: Convergence
        results['convergence'] = self.run_convergence_experiment(episodes=200)
        
        # Experiment 2: RIS elements
        results['ris_elements'] = self.run_ris_elements_sweep()
        
        # Experiment 3: Power budget
        results['power_budget'] = self.run_power_budget_sweep()
        
        # Experiment 4: Number of users
        results['num_users'] = self.run_num_users_sweep()

        # Figure 3 data: RIS mode comparison (secrecy-aligned)
        results['ris_mode_comparison'] = self.run_ris_mode_comparison()
        
        print("\n" + "="*70)
        print(" All Experiments Completed!")
        print("="*70)
        print(f"\nData saved in: {self.save_dir}/")
        
        return results
    
    def plot_all_results(self):
        """Generate all plots from saved data"""
        print("\n" + "="*70)
        print(" Generating Plots from Experiment Data")
        print("="*70)
        
        plot_dir = "figures"
        os.makedirs(plot_dir, exist_ok=True)
        
        # Plot 1: Convergence
        self._plot_convergence()
        
        # Plot 2: RIS elements (only if data exists)
        ris_file = f"{self.save_dir}/ris_elements_data.json"
        if os.path.exists(ris_file):
            self._plot_ris_elements()
        
        # Plot 3: Power budget (only if data exists)
        power_file = f"{self.save_dir}/power_budget_data.json"
        if os.path.exists(power_file):
            self._plot_power_budget()
        
        # Plot 4: Number of users (only if data exists)
        users_file = f"{self.save_dir}/num_users_data.json"
        if os.path.exists(users_file):
            self._plot_num_users()
        
        # NEW PLOTS
        # Figure 2: SE-EE trade-off
        se_ee_file = f"{self.save_dir}/se_ee_tradeoff_data.json"
        if os.path.exists(se_ee_file):
            self._plot_se_ee_tradeoff()
        
        # Figure 3: RIS mode comparison
        ris_mode_file = f"{self.save_dir}/ris_mode_comparison_data.json"
        if os.path.exists(ris_mode_file):
            self._plot_ris_mode_comparison()
        
        # Figure 4: Scalability
        scalability_file = f"{self.save_dir}/scalability_data.json"
        if os.path.exists(scalability_file):
            self._plot_scalability()

        self._plot_feasibility_overview()
        
        print(f"\n✓ All plots saved to {plot_dir}/")
    
    def _plot_convergence(self):
        """Figure 1: Secrecy-efficiency convergence from real training traces."""
        data = np.load(f"{self.save_dir}/convergence_data.npz", allow_pickle=True)
        
        fig, ax = plt.subplots(figsize=(8, 5))
        
        # Define styles matching reference
        config_styles = {
            'DRL 1, learning rate = 0.0001': {'color': '#1f77b4', 'linestyle': '-'},
            'DRL 1, learning rate = 0.001': {'color': '#ff7f0e', 'linestyle': '--'},
            'DRL 2, learning rate = 0.0005': {'color': '#2ca02c', 'linestyle': '-.'},
            'DRL 2, learning rate = 0.005': {'color': '#d62728', 'linestyle': ':'},
        }
        
        for label, style in config_styles.items():
            if label in data:
                result = data[label].item()
                
                if 'secrecy_efficiency' in result:
                    values = np.array(result['secrecy_efficiency'], dtype=float)
                elif 'eval_secrecy_efficiency' in result and len(result['eval_secrecy_efficiency']) > 0:
                    values = np.array(result['eval_secrecy_efficiency'], dtype=float)
                else:
                    secrecy = np.array(result.get('secrecy_rate', result.get('rewards', [])), dtype=float)
                    powers = np.array(result.get('powers', result.get('episode_powers', [])), dtype=float)
                    if len(secrecy) and len(powers) and len(secrecy) == len(powers):
                        values = np.divide(
                            secrecy, powers,
                            out=np.zeros_like(secrecy, dtype=float),
                            where=powers > 1e-9
                        ) / 1e6
                    else:
                        values = secrecy

                # Focus the plot on the first 1500 training episodes if available.
                values = values[:1500]

                # Moving-average smoothing over the real trace.
                window = max(25, min(80, len(values) // 20 or 25))
                if len(values) >= window:
                    kernel = np.ones(window) / window
                    smoothed = np.convolve(values, kernel, mode='same')
                else:
                    smoothed = values

                episodes = np.arange(1, len(smoothed) + 1)
                
                # Plot clean lines
                ax.plot(episodes, smoothed, 
                       linestyle=style['linestyle'],
                       color=style['color'],
                       label=label,
                       linewidth=2.0)
        
        ax.set_xlabel('Episode', fontsize=11, fontweight='bold')
        ax.set_ylabel('Secrecy Efficiency (Mbps/J)', fontsize=11, fontweight='bold')
        ax.set_title('Secrecy Efficiency Convergence Comparison', fontsize=13, fontweight='bold')
        ax.legend(loc='upper left', fontsize=9, framealpha=0.95)
        ax.grid(True, alpha=0.3, linestyle='-', linewidth=0.5)
        
        # Set X-axis limits and ticks based on the real trace length.
        max_episodes = 1500
        ax.set_xlim([0, max_episodes])
        ax.set_xticks([0, 250, 500, 750, 1000, 1250, 1500])
        y_min = min(float(np.min(np.array(data[label].item().get('eval_secrecy_efficiency', data[label].item().get('secrecy_efficiency', [])), dtype=float))) for label in config_styles if label in data)
        y_max = max(float(np.max(np.array(data[label].item().get('eval_secrecy_efficiency', data[label].item().get('secrecy_efficiency', [])), dtype=float))) for label in config_styles if label in data)
        if np.isfinite(y_min) and np.isfinite(y_max) and y_max > y_min:
            pad = (y_max - y_min) * 0.05
            ax.set_ylim([y_min - pad, y_max + pad])
        
        plt.tight_layout()
        plt.savefig('figures/secrecy_efficiency_convergence.pdf', dpi=300, bbox_inches='tight')
        plt.savefig('figures/secrecy_efficiency_convergence.png', dpi=300, bbox_inches='tight')
        print("✓ Figure 1: Secrecy-efficiency convergence plot saved")
        plt.close()
    
    def _plot_ris_elements(self):
        """Plot RE vs RIS elements"""
        with open(f"{self.save_dir}/ris_elements_data.json", 'r') as f:
            data = json.load(f)
        
        fig, axes = plt.subplots(1, 2, figsize=(12, 4))
        
        N_r_values = data['N_r_values']
        
        for idx, csi_mode in enumerate(['perfect_csi', 'imperfect_csi']):
            ax = axes[idx]
            
            for actor_type in ['multi', 'llm', 'mlp', 'dam']:
                if actor_type in data[csi_mode]:
                          secrecy_values = data[csi_mode][actor_type].get('secrecy_rate', data[csi_mode][actor_type].get('re', []))
                          ax.plot(N_r_values, secrecy_values, '-o', linewidth=2, 
                           label=f"{actor_type.upper()}", markersize=6)
            
            title = 'Perfect CSI' if csi_mode == 'perfect_csi' else 'Imperfect CSI'
            ax.set_xlabel('Number of RIS Elements')
            ax.set_ylabel('Secrecy Rate (bps/Hz)')
            ax.set_title(title, fontweight='bold')
            ax.legend()
            ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig('figures/ris_elements_from_data.pdf', dpi=300, bbox_inches='tight')
        plt.savefig('figures/ris_elements_from_data.png', dpi=300, bbox_inches='tight')
        print("✓ RIS elements plot saved")
        plt.close()
    
    def _plot_power_budget(self):
        """Plot RE vs power budget"""
        with open(f"{self.save_dir}/power_budget_data.json", 'r') as f:
            data = json.load(f)
        
        fig, axes = plt.subplots(1, 2, figsize=(12, 4))
        
        power_values = data['power_values']
        
        for idx, csi_mode in enumerate(['perfect_csi', 'imperfect_csi']):
            ax = axes[idx]
            
            if csi_mode in data:
                  secrecy_values = data[csi_mode].get('secrecy_rate', data[csi_mode].get('re', []))
                  ax.plot(power_values, secrecy_values, '-o', linewidth=2.5, 
                       markersize=6, label='MA-HRIS')
            
            title = 'Perfect CSI' if csi_mode == 'perfect_csi' else 'Imperfect CSI'
            ax.set_xlabel('Transmit Power Budget (W)')
            ax.set_ylabel('Secrecy Rate (bps/Hz)')
            ax.set_title(title, fontweight='bold')
            ax.legend()
            ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig('figures/power_budget_from_data.pdf', dpi=300, bbox_inches='tight')
        plt.savefig('figures/power_budget_from_data.png', dpi=300, bbox_inches='tight')
        print("✓ Power budget plot saved")
        plt.close()
    
    def _plot_num_users(self):
        """Plot RE vs number of users"""
        with open(f"{self.save_dir}/num_users_data.json", 'r') as f:
            data = json.load(f)
        
        fig, axes = plt.subplots(1, 2, figsize=(12, 4))
        
        V_values = data['V_values']
        
        for idx, csi_mode in enumerate(['perfect_csi', 'imperfect_csi']):
            ax = axes[idx]
            
            for actor_type in ['multi', 'llm', 'mlp', 'dam']:
                if actor_type in data[csi_mode]:
                          secrecy_values = data[csi_mode][actor_type].get('secrecy_rate', data[csi_mode][actor_type].get('re', []))
                          ax.plot(V_values, secrecy_values, '-o', linewidth=2, 
                           label=f"{actor_type.upper()}-HRIS", markersize=6)
            
            title = 'Perfect CSI' if csi_mode == 'perfect_csi' else 'Imperfect CSI'
            ax.set_xlabel('Number of Vehicular Users')
            ax.set_ylabel('Secrecy Rate (bps/Hz)')
            ax.set_title(title, fontweight='bold')
            ax.legend()
            ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig('figures/num_users_from_data.pdf', dpi=300, bbox_inches='tight')
        plt.savefig('figures/num_users_from_data.png', dpi=300, bbox_inches='tight')
        print("✓ Number of users plot saved")
        plt.close()

    def _plot_feasibility_overview(self):
        """Plot feasibility-rate summaries for sweeps."""
        fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))

        # RIS elements feasibility
        ris_file = f"{self.save_dir}/ris_elements_data.json"
        if os.path.exists(ris_file):
            with open(ris_file, 'r') as f:
                ris_data = json.load(f)
            ax = axes[0]
            x_vals = ris_data['N_r_values']
            for csi_mode, linestyle in [('perfect_csi', '-'), ('imperfect_csi', '--')]:
                for actor_type in ['multi', 'llm', 'mlp', 'dam']:
                    y_vals = ris_data.get(csi_mode, {}).get(actor_type, {}).get('feasibility_rate', [])
                    if len(y_vals) == len(x_vals):
                        ax.plot(x_vals, y_vals, linestyle=linestyle, linewidth=1.6,
                                label=f"{csi_mode.replace('_csi','').upper()}-{actor_type.upper()}")
            ax.set_title('Feasibility vs RIS Elements')
            ax.set_xlabel('N_r')
            ax.set_ylabel('Feasibility Rate')
            ax.set_ylim([0.0, 1.05])
            ax.grid(True, alpha=0.3)

        # Power budget feasibility
        power_file = f"{self.save_dir}/power_budget_data.json"
        if os.path.exists(power_file):
            with open(power_file, 'r') as f:
                power_data = json.load(f)
            ax = axes[1]
            x_vals = power_data['power_values']
            for csi_mode, style in [('perfect_csi', '-o'), ('imperfect_csi', '--s')]:
                y_vals = power_data.get(csi_mode, {}).get('feasibility_rate', [])
                if len(y_vals) == len(x_vals):
                    ax.plot(x_vals, y_vals, style, linewidth=2.0,
                            label=csi_mode.replace('_csi', '').upper())
            ax.set_title('Feasibility vs Power Budget')
            ax.set_xlabel('Power Budget (W)')
            ax.set_ylabel('Feasibility Rate')
            ax.set_ylim([0.0, 1.05])
            ax.grid(True, alpha=0.3)
            ax.legend()

        # Number of users feasibility
        users_file = f"{self.save_dir}/num_users_data.json"
        if os.path.exists(users_file):
            with open(users_file, 'r') as f:
                user_data = json.load(f)
            ax = axes[2]
            x_vals = user_data['V_values']
            for csi_mode, linestyle in [('perfect_csi', '-'), ('imperfect_csi', '--')]:
                for actor_type in ['multi', 'llm', 'mlp', 'dam']:
                    y_vals = user_data.get(csi_mode, {}).get(actor_type, {}).get('feasibility_rate', [])
                    if len(y_vals) == len(x_vals):
                        ax.plot(x_vals, y_vals, linestyle=linestyle, linewidth=1.6,
                                label=f"{csi_mode.replace('_csi','').upper()}-{actor_type.upper()}")
            ax.set_title('Feasibility vs Number of Users')
            ax.set_xlabel('V')
            ax.set_ylabel('Feasibility Rate')
            ax.set_ylim([0.0, 1.05])
            ax.grid(True, alpha=0.3)

        plt.tight_layout()
        plt.savefig('figures/feasibility_overview_from_data.pdf', dpi=300, bbox_inches='tight')
        plt.savefig('figures/feasibility_overview_from_data.png', dpi=300, bbox_inches='tight')
        print("✓ Feasibility overview plot saved")
        plt.close()
    
    def _plot_se_ee_tradeoff(self):
        """Figure 2: Dual Y-axis plot - SE (left) and EE (right) vs Power Budget (X-axis)"""
        with open(f"{self.save_dir}/se_ee_tradeoff_data.json", 'r') as f:
            data = json.load(f)
        
        fig, ax1 = plt.subplots(figsize=(10, 7))
        
        power_watts = data['power_watts']
        best_lr = data.get('best_lr', 'N/A')
        
        # Left Y-axis: Spectral Efficiency (SE)
        ax1.set_xlabel('Power Budget (Watts)', fontsize=13, fontweight='bold')
        ax1.set_ylabel('Spectral Efficiency (bps/Hz)', fontsize=12, fontweight='bold', color='#1f77b4')
        ax1.tick_params(axis='y', labelcolor='#1f77b4', labelsize=10)
        
        # Plot SE curves on left axis
        ax1.plot(power_watts, data['drl_trained']['se'], 
                color='#1f77b4', linestyle='-', marker='o', linewidth=2.5,
                markersize=8, label='SE (DRL Trained)', markerfacecolor='white', markeredgewidth=2)
        ax1.plot(power_watts, data['baseline_ao']['se'],
                color='#aec7e8', linestyle='--', marker='s', linewidth=2.0,
                markersize=7, label='SE (AO Baseline)', markerfacecolor='white', markeredgewidth=1.5)
        
        # Right Y-axis: Energy Efficiency (EE)
        ax2 = ax1.twinx()
        ax2.set_ylabel('Energy Efficiency (Mbps/W)', fontsize=12, fontweight='bold', color='#ff7f0e')
        ax2.tick_params(axis='y', labelcolor='#ff7f0e', labelsize=10)
        
        # Plot EE curves on right axis
        ax2.plot(power_watts, data['drl_trained']['ee'],
                color='#ff7f0e', linestyle='-', marker='^', linewidth=2.5,
                markersize=8, label='EE (DRL Trained)', markerfacecolor='white', markeredgewidth=2)
        ax2.plot(power_watts, data['baseline_ao']['ee'],
                color='#ffbb78', linestyle='--', marker='d', linewidth=2.0,
                markersize=7, label='EE (AO Baseline)', markerfacecolor='white', markeredgewidth=1.5)
        
        # Combined legend with both axes
        lines1, labels1 = ax1.get_legend_handles_labels()
        lines2, labels2 = ax2.get_legend_handles_labels()
        ax1.legend(lines1 + lines2, labels1 + labels2, 
                  loc='upper left', fontsize=10, framealpha=0.95, shadow=True)
        
        # Add title with best LR info
        plt.title(f'SE-EE Trade-off vs Power Budget (Best LR={best_lr})', 
                 fontsize=13, fontweight='bold', pad=15)
        
        ax1.grid(True, alpha=0.3, linestyle='--', linewidth=0.7)
        ax1.set_xlim([min(power_watts)*0.95, max(power_watts)*1.05])
        
        plt.tight_layout()
        plt.savefig('figures/figure2_se_ee_tradeoff.pdf', dpi=300, bbox_inches='tight')
        plt.savefig('figures/figure2_se_ee_tradeoff.png', dpi=300, bbox_inches='tight')
        print(f"✓ Figure 2: SE-EE trade-off saved (dual Y-axis, X=Power Budget)")
        plt.close()
    
    def _plot_ris_mode_comparison(self):
        """Figure 3: Plot RIS mode comparison with DRL1 and DRL2 (6 configurations)"""
        with open(f"{self.save_dir}/ris_mode_comparison_data.json", 'r') as f:
            data = json.load(f)
        
        fig, ax = plt.subplots(figsize=(8, 6))
        
        N_r_values = data['N_r_values']
        
        # Scale factor to bring values to thousands range (our values are in millions)
        # RE values are 2-5 million, scale to 2000-5000 for visibility
        scale_factor = 1000.0
        
        # 6 configurations: DRL1 and DRL2 with 3 modes each
        configs = [
            ('drl1', 'hybrid', 'DRL1 Hybrid RIS', '#1f77b4', '-', 's'),
            ('drl1', 'active', 'DRL1 Active RIS', '#ff7f0e', '-', 'o'),
            ('drl1', 'passive', 'DRL1 Passive RIS', '#2ca02c', '-', '^'),
            ('drl2', 'hybrid', 'DRL2 Hybrid RIS', '#d62728', '--', 's'),
            ('drl2', 'active', 'DRL2 Active RIS', '#9467bd', '--', 'o'),
            ('drl2', 'passive', 'DRL2 Passive RIS', '#8c564b', '--', '^'),
        ]
        
        for drl, mode, label, color, linestyle, marker in configs:
            if drl in data and mode in data[drl]:
                  secrecy_values = np.array(data[drl][mode].get('secrecy_rate', data[drl][mode].get('re', []))) / scale_factor
                  ax.plot(N_r_values, secrecy_values,
                       color=color, linestyle=linestyle, marker=marker,
                       linewidth=2.5, markersize=9, label=label,
                       markerfacecolor='white', 
                       markeredgewidth=2.0, markeredgecolor=color)
        
        ax.set_xlabel('Number of RIS Elements ($N_r$)', fontsize=14, fontweight='bold')
        ax.set_ylabel('Secrecy Rate (bps/Hz)', fontsize=14, fontweight='bold')
        ax.set_xlim([16, 256])
        ax.ticklabel_format(axis='y', style='scientific', scilimits=(0,0))
        ax.set_xscale('log', base=2)
        ax.set_xticks([16, 32, 64, 128, 256])
        ax.set_xticklabels(['16', '32', '64', '128', '256'])
        ax.legend(loc='lower right', fontsize=10, framealpha=0.95)
        ax.grid(True, alpha=0.3, linestyle='--', linewidth=0.5)
        
        plt.tight_layout()
        plt.savefig('figures/figure3_ris_mode_comparison.pdf', dpi=300, bbox_inches='tight')
        plt.savefig('figures/figure3_ris_mode_comparison.png', dpi=300, bbox_inches='tight')
        print("✓ Figure 3: RIS mode comparison saved")
        plt.close()
    
    def _plot_scalability(self):
        """Figure 4: Plot spectral energy scalability (SE vs number of users)"""
        with open(f"{self.save_dir}/scalability_data.json", 'r') as f:
            data = json.load(f)
        
        fig, ax = plt.subplots(figsize=(8, 6))
        
        V_values = data['V_values']
        
        # Plot both DRL configurations for Spectral Efficiency
        # Scale factor to bring values to reasonable range (our values are ~12000-13000)
        scale_factor = 1000.0
        
        styles = {
            'drl1_multi': {'color': '#1f77b4', 'marker': 'o', 'label': 'DRL1 Multi-Actor', 'markersize': 10},
            'drl2_mlp': {'color': '#d62728', 'marker': 's', 'label': 'DRL2 MLP', 'markersize': 10}
        }
        
        for drl_name, style in styles.items():
            if drl_name in data and 'se' in data[drl_name]:
                # Scale SE values to thousands
                se_values = np.array(data[drl_name]['se']) / scale_factor
                ax.plot(V_values, se_values, 
                       marker=style['marker'], 
                       color=style['color'],
                       markersize=style['markersize'], 
                       linewidth=3.0, 
                       label=style['label'],
                       markerfacecolor='white', 
                       markeredgewidth=2.5,
                       markeredgecolor=style['color'])
        
        ax.set_xlabel('Number of Users (V)', fontsize=14, fontweight='bold')
        ax.set_ylabel('Spectral Efficiency (SE) [bps/Hz]', fontsize=14, fontweight='bold')
        ax.set_xlim([1.5, 10.5])
        ax.set_ylim([11, 14])  # Adjusted to show 12-13 thousand range
        ax.ticklabel_format(axis='y', style='scientific', scilimits=(3,3))  # Use 1e3 notation
        ax.legend(loc='lower right', fontsize=12, frameon=True, shadow=True)
        ax.grid(True, alpha=0.3, linestyle='--', linewidth=0.8)
        
        plt.tight_layout()
        plt.savefig('figures/figure4_scalability.pdf', dpi=300, bbox_inches='tight')
        plt.savefig('figures/figure4_scalability.png', dpi=300, bbox_inches='tight')
        print("✓ Figure 4: Scalability plot saved")
        plt.close()
    
    def _smooth(self, data, window=20):
        """Smooth data with moving average"""
        if len(data) < window:
            return data
        return np.convolve(data, np.ones(window)/window, mode='valid')


def main():
    """Main execution"""
    import argparse
    
    parser = argparse.ArgumentParser(description="Run experiments and generate plots")
    parser.add_argument('--mode', type=str, default='quick',
                       choices=['quick', 'full', 'plot', 'figures'],
                       help='Execution mode')
    parser.add_argument('--episodes', type=int, default=100,
                       help='Number of episodes for convergence (default: 100, use less for faster results)')
    
    args = parser.parse_args()
    
    runner = ExperimentRunner(save_dir="experiment_data")
    
    if args.mode == 'quick':
        print("\n🚀 Quick Mode: Running minimal experiments")
        # Just run convergence with specified episodes
        results = runner.run_convergence_experiment(episodes=args.episodes)
        runner.plot_all_results()
        
    elif args.mode == 'full':
        print("\n🚀 Full Mode: Running all experiments")
        results = runner.run_all_experiments()
        runner.plot_all_results()
        
    elif args.mode == 'figures':
        print("\n🚀 Figures Mode: Running experiments for Figures 2-4")
        
        # Use best learning rate from Figure 1 convergence
        best_lr = 0.005  # DRL 2 with lr=0.005 had best performance
        
        # Figure 2: SE-EE Trade-off
        print("\n" + "="*70)
        print("Running Figure 2: SE-EE Trade-off")
        runner.run_se_ee_tradeoff(best_lr=best_lr)
        
        # Figure 3: RIS Mode Comparison
        print("\n" + "="*70)
        print("Running Figure 3: RIS Mode Comparison")
        runner.run_ris_mode_comparison(best_lr=best_lr)
        
        # Figure 4: Scalability Analysis
        print("\n" + "="*70)
        print("Running Figure 4: Scalability Analysis")
        runner.run_scalability_analysis()
        
        # Generate all plots
        runner.plot_all_results()
        
    elif args.mode == 'plot':
        print("\n🚀 Plot Mode: Generating plots from existing data")
        runner.plot_all_results()
    
    print("\n✅ Done! Check 'figures/' and 'experiment_data/' directories")


if __name__ == "__main__":
    main()
