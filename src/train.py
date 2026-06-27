"""
Training script for MA-DRL HRIS-IAB optimization
Trains agents and logs results
"""

import numpy as np
import torch
from tqdm import tqdm
import json
import os
import random
from datetime import datetime

from system_model import SystemConfig, initialize_system
from resource_efficiency import OptimizationProblem
from ma_drl import DDPG, HRISEnvironment


class Trainer:
    """Training manager for MA-DRL"""
    
    def __init__(self, env: HRISEnvironment, agent: DDPG,
                 num_episodes: int = 3000,
                 batch_size: int = 64,
                 save_dir: str = "results"):
        self.env = env
        self.agent = agent
        self.num_episodes = num_episodes
        self.batch_size = batch_size
        self.save_dir = save_dir
        
        # Metrics storage
        self.episode_rewards = []
        self.episode_secrecy = []
        self.episode_ee = []
        self.episode_re = []
        self.episode_se = []
        self.episode_rates = []
        self.episode_powers = []
        self.episode_eval_secrecy = []
        self.episode_eval_powers = []
        self.episode_eval_secrecy_efficiency = []
        
        # Create save directory
        os.makedirs(save_dir, exist_ok=True)
        
    def train(self):
        """Main training loop"""
        print(f"Starting training for {self.num_episodes} episodes...")
        
        for episode in tqdm(range(self.num_episodes), desc="Training"):
            state = self.env.reset()
            episode_reward = 0
            episode_metrics = {'Secrecy_Rate': [], 'EE': [], 'RE': [], 'SE': [], 'rate': [], 'power': []}
            
            done = False
            while not done:
                # Select action
                action = self.agent.select_action(state, add_noise=True)
                
                # Execute action
                next_state, reward, done, info = self.env.step(action)
                
                # Store transition
                self.agent.replay_buffer.push(state, action, reward, next_state, done)
                
                # Update networks
                if len(self.agent.replay_buffer) >= self.batch_size and random.random() < 0.2:
                    self.agent.update(self.batch_size)
                
                # Accumulate metrics
                episode_reward += reward
                episode_metrics['Secrecy_Rate'].append(info['Secrecy_Rate'])
                episode_metrics['EE'].append(info['EE'])
                episode_metrics['RE'].append(info['RE'])
                episode_metrics['SE'].append(info['SE'])
                episode_metrics['rate'].append(info['Total_Rate'])
                episode_metrics['power'].append(info['Total_Power'])
                
                state = next_state

            # Store episode metrics
            self.episode_rewards.append(episode_reward)
            self.episode_secrecy.append(np.mean(episode_metrics['Secrecy_Rate']))
            self.episode_ee.append(np.mean(episode_metrics['EE']))
            self.episode_re.append(np.mean(episode_metrics['RE']))
            self.episode_se.append(np.mean(episode_metrics['SE']))
            self.episode_rates.append(np.mean(episode_metrics['rate']))
            self.episode_powers.append(np.mean(episode_metrics['power']))

            eval_metrics = self._evaluate_policy()
            self.episode_eval_secrecy.append(eval_metrics['secrecy_rate'])
            self.episode_eval_powers.append(eval_metrics['total_power'])
            self.episode_eval_secrecy_efficiency.append(eval_metrics['secrecy_efficiency'])
            
            # Logging
            if (episode + 1) % 100 == 0:
                self._log_progress(episode + 1)
            
            # Save checkpoint
            if (episode + 1) % 500 == 0:
                self.save_checkpoint(episode + 1)
        
        print("\nTraining completed!")
        self.save_results()

    def _evaluate_policy(self):
        """Run one deterministic episode without exploration noise."""
        state = self.env.reset()
        done = False
        secrecy_values = []
        power_values = []

        while not done:
            action = self.agent.select_action(state, add_noise=False)
            next_state, reward, done, info = self.env.step(action)
            secrecy_values.append(info['Secrecy_Rate'])
            power_values.append(info['Total_Power'])
            state = next_state

        secrecy_rate = float(np.mean(secrecy_values)) if secrecy_values else 0.0
        total_power = float(np.mean(power_values)) if power_values else 0.0
        secrecy_efficiency = float(secrecy_rate / total_power / 1e6) if total_power > 1e-9 else 0.0
        return {
            'secrecy_rate': secrecy_rate,
            'total_power': total_power,
            'secrecy_efficiency': secrecy_efficiency,
        }
        
    def _log_progress(self, episode: int):
        """Log training progress"""
        recent = 100
        avg_reward = np.mean(self.episode_rewards[-recent:])
        avg_secrecy = np.mean(self.episode_secrecy[-recent:])
        avg_ee = np.mean(self.episode_ee[-recent:])
        avg_re = np.mean(self.episode_re[-recent:])
        avg_se = np.mean(self.episode_se[-recent:])
        
        print(f"\nEpisode {episode}:")
        print(f"  Avg Reward: {avg_reward:.4f}")
        print(f"  Avg Secrecy Rate: {avg_secrecy/1e6:.2f} Mbps")
        print(f"  Avg EE: {avg_ee/1e6:.2f} Mbps/W")
        print(f"  Avg RE: {avg_re:.4e}")
        print(f"  Avg SE: {avg_se:.2f} bps/Hz")
        
    def save_checkpoint(self, episode: int):
        """Save model checkpoint"""
        checkpoint_path = os.path.join(self.save_dir, f"checkpoint_ep{episode}.pt")
        self.agent.save(checkpoint_path)
        print(f"Checkpoint saved: {checkpoint_path}")
        
    def save_results(self):
        """Save training results"""
        results = {
            'episode_rewards': self.episode_rewards,
            'episode_secrecy': self.episode_secrecy,
            'secrecy_rate': self.episode_secrecy,
            'episode_secrecy_efficiency': [
                float(secrecy / power / 1e6) if power > 1e-9 else 0.0
                for secrecy, power in zip(self.episode_secrecy, self.episode_powers)
            ],
            'episode_eval_secrecy': self.episode_eval_secrecy,
            'episode_eval_powers': self.episode_eval_powers,
            'episode_eval_secrecy_efficiency': self.episode_eval_secrecy_efficiency,
            'episode_ee': self.episode_ee,
            'episode_re': self.episode_re,
            'episode_se': self.episode_se,
            'episode_rates': self.episode_rates,
            'episode_powers': self.episode_powers,
            'config': {
                'num_episodes': self.num_episodes,
                'batch_size': self.batch_size,
                'state_dim': self.agent.state_dim,
                'action_dim': self.agent.action_dim
            }
        }
        
        # Save as numpy
        np.savez(os.path.join(self.save_dir, 'training_results.npz'), **results)
        
        # Save config as JSON
        with open(os.path.join(self.save_dir, 'config.json'), 'w') as f:
            json.dump(results['config'], f, indent=2)
        
        print(f"Results saved to {self.save_dir}")


def train_multiple_configurations(base_config: SystemConfig,
                                  actor_types: list = ['mlp', 'llm', 'multi'],
                                  ris_modes: list = ['hybrid', 'active', 'passive', 'off'],
                                  csi_modes: list = ['perfect', 'imperfect']):
    """
    Train agents for multiple configurations
    """
    results_all = {}
    
    for csi_mode in csi_modes:
        perfect_csi = (csi_mode == 'perfect')
        
        for actor_type in actor_types:
            for ris_mode in ris_modes:
                print("\n" + "="*70)
                print(f"Training: {actor_type} actor, {ris_mode} RIS, {csi_mode} CSI")
                print("="*70)
                
                # Update config
                config = SystemConfig(
                    V=base_config.V,
                    N_r=base_config.N_r,
                    perfect_csi=perfect_csi,
                    csi_error_var=0.01 if not perfect_csi else 0.0
                )
                
                # Initialize system
                system = initialize_system(config)
                opt = OptimizationProblem(system, beta_ee=0.3, beta_re=0.7)
                env = HRISEnvironment(system, opt)
                
                # Initialize agent
                agent = DDPG(env.state_dim, env.action_dim, 
                           actor_type=actor_type, device='cpu')
                
                # Save directory
                save_dir = f"results/{actor_type}_{ris_mode}_{csi_mode}"
                
                # Train
                trainer = Trainer(env, agent, num_episodes=1000, 
                                batch_size=64, save_dir=save_dir)
                trainer.train()
                
                # Store results
                key = f"{actor_type}_{ris_mode}_{csi_mode}"
                results_all[key] = {
                    'rewards': trainer.episode_rewards,
                    'ee': trainer.episode_ee,
                    're': trainer.episode_re,
                    'se': trainer.episode_se
                }
    
    return results_all


if __name__ == "__main__":
    print("MA-DRL Training for HRIS-IAB Networks")
    print("=" * 70)
    
    # Base configuration
    base_config = SystemConfig(
        V=4,
        N_r=32,
        M=16,
        perfect_csi=True
    )
    
    # Quick test training (single configuration)
    print("\nRunning quick test training...")
    system = initialize_system(base_config)
    opt = OptimizationProblem(system, beta_ee=0.3, beta_re=0.7)
    env = HRISEnvironment(system, opt)
    
    agent = DDPG(env.state_dim, env.action_dim, actor_type='mlp', device='cpu')
    
    trainer = Trainer(env, agent, num_episodes=100, batch_size=32, 
                     save_dir="results/test_run")
    trainer.train()
    
    print("\n✓ Test training completed!")
    print("\nTo train all configurations, run:")
    print("  results = train_multiple_configurations(base_config)")
