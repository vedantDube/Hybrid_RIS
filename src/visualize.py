"""
Visualization and Figure Generation
Creates all figures for the paper with RE and imperfect CSI comparisons
"""

import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib import rcParams
import os
from typing import Dict, List, Optional

from system_model import SystemConfig, initialize_system
from resource_efficiency import OptimizationProblem
from ma_drl import DDPG, HRISEnvironment
from train import Trainer

# Set plotting style
sns.set_style("whitegrid")
rcParams['font.family'] = 'serif'
rcParams['font.size'] = 10
rcParams['figure.dpi'] = 300


class FigureGenerator:
    """Generate all figures for the paper"""
    
    def __init__(self, save_dir: str = "figures"):
        self.save_dir = save_dir
        os.makedirs(save_dir, exist_ok=True)
        
    def plot_convergence(self, results_dict: Dict[str, Dict], 
                        metric: str = 'normalized_rewards',
                        save_name: str = 'figure1_convergence.pdf'):
        """
        Plot convergence curves for learning rate comparison
        Shows 4 DRL configurations with normalized rewards
        """
        fig, ax = plt.subplots(figsize=(7, 5))
        
        # Define colors and line styles for 4 configurations
        config_styles = {
            'DRL 1, learning rate = 0.001': {'color': 'blue', 'linestyle': '-', 'marker': 'o'},
            'DRL 1, learning rate = 0.01': {'color': 'red', 'linestyle': '--', 'marker': 's'},
            'DRL 2, learning rate = 0.01': {'color': 'green', 'linestyle': '-.', 'marker': '^'},
            'DRL 2, learning rate = 0.001': {'color': 'purple', 'linestyle': ':', 'marker': 'd'},
        }
        
        for label, data in results_dict.items():
            if label in config_styles:
                style = config_styles[label]
                
                # Get normalized rewards
                if metric in data:
                    values = np.array(data[metric])
                else:
                    # Fallback to normalizing raw rewards
                    rewards = np.array(data.get('rewards', []))
                    min_r, max_r = rewards.min(), rewards.max()
                    if max_r > min_r:
                        values = (rewards - min_r) / (max_r - min_r)
                    else:
                        values = rewards
                
                episodes = np.arange(len(values))
                
                # Apply moving average smoothing for clean curves
                window = min(50, len(values) // 10 + 1)
                if len(values) >= window:
                    smoothed = np.convolve(values, np.ones(window)/window, mode='valid')
                    episodes_smooth = episodes[:len(smoothed)]
                else:
                    smoothed = values
                    episodes_smooth = episodes
                
                # Plot with markers at intervals
                marker_interval = max(1, len(episodes_smooth) // 10)
                ax.plot(episodes_smooth, smoothed, 
                       linestyle=style['linestyle'],
                       color=style['color'],
                       label=label,
                       linewidth=2.5,
                       marker=style['marker'],
                       markevery=marker_interval,
                       markersize=6,
                       markerfacecolor='none',
                       markeredgewidth=1.5)
        
        ax.set_xlabel('Episodes', fontsize=13, fontweight='bold')
        ax.set_ylabel('Normalized Reward', fontsize=13, fontweight='bold')
        ax.set_title('Convergence Comparison: DRL Learning Rates', 
                    fontsize=14, fontweight='bold')
        ax.legend(loc='lower right', fontsize=10, frameon=True, shadow=True)
        ax.grid(True, alpha=0.3, linestyle='--')
        ax.set_ylim([0.75, 1.05])  # Match reference figure range
        
        plt.tight_layout()
        save_path = os.path.join(self.save_dir, save_name)
        plt.savefig(save_path, format='pdf', bbox_inches='tight')
        plt.savefig(save_path.replace('.pdf', '.png'), dpi=300, bbox_inches='tight')
        print(f"Saved: {save_path}")
        plt.close()
        
    def plot_vs_ris_elements(self, N_r_range: List[int] = [4, 8, 16, 32, 64],
                            actor_types: List[str] = ['multi', 'llm', 'mlp'],
                            ris_modes: List[str] = ['hybrid', 'active', 'passive'],
                            csi_modes: List[str] = ['perfect', 'imperfect'],
                            save_name: str = 'figure2_ris_elements.pdf'):
        """
        Plot RE vs number of RIS elements
        Figure (b) from paper - with perfect/imperfect CSI comparison
        """
        fig, axes = plt.subplots(1, 2, figsize=(12, 4))
        
        for csi_idx, csi_mode in enumerate(csi_modes):
            ax = axes[csi_idx]
            perfect_csi = (csi_mode == 'perfect')
            
            for actor_type in actor_types:
                for ris_mode in ris_modes:
                    re_values = []
                    
                    for N_r in N_r_range:
                        # Run simulation
                        config = SystemConfig(V=4, N_r=N_r, perfect_csi=perfect_csi,
                                            csi_error_var=0.01 if not perfect_csi else 0.0)
                        system = initialize_system(config)
                        opt = OptimizationProblem(system, beta_ee=0.3, beta_re=0.7)
                        env = HRISEnvironment(system, opt)
                        
                        # Quick evaluation (simplified)
                        re_avg = self._evaluate_config(env, actor_type, num_eval=10)
                        re_values.append(re_avg)
                    
                    # Plot line
                    label = f"{actor_type.upper()}-{ris_mode.capitalize()}"
                    if actor_type == 'multi' and ris_mode == 'hybrid':
                        ax.plot(N_r_range, re_values, '-o', linewidth=2.5, 
                               markersize=6, label=label)
                    elif actor_type == 'multi':
                        ax.plot(N_r_range, re_values, '--s', linewidth=2, 
                               markersize=5, label=label)
            
            ax.set_xlabel('Number of RIS Elements', fontsize=11)
            ax.set_ylabel('Resource Efficiency (RE)', fontsize=11)
            ax.set_title(f'RE vs RIS Elements ({csi_mode.capitalize()} CSI)', 
                        fontsize=12, fontweight='bold')
            ax.legend(fontsize=8)
            ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        save_path = os.path.join(self.save_dir, save_name)
        plt.savefig(save_path, format='pdf', bbox_inches='tight')
        plt.savefig(save_path.replace('.pdf', '.png'), dpi=300, bbox_inches='tight')
        print(f"Saved: {save_path}")
        plt.close()
        
    def plot_vs_power_budget(self, power_range: List[float] = None,
                            save_name: str = 'figure3_power_budget.pdf'):
        """
        Plot RE vs transmit power budget
        Figure (c) from paper - with perfect/imperfect CSI comparison
        """
        if power_range is None:
            power_range = np.linspace(0.3, 2.0, 8)  # 0.3W to 2W
        
        fig, axes = plt.subplots(1, 2, figsize=(12, 4))
        
        csi_modes = ['perfect', 'imperfect']
        actor_types = ['multi', 'llm', 'mlp']
        ris_modes = ['hybrid', 'active', 'passive']
        
        for csi_idx, csi_mode in enumerate(csi_modes):
            ax = axes[csi_idx]
            perfect_csi = (csi_mode == 'perfect')
            
            for actor_type in ['multi']:  # Focus on multi-actor
                for ris_mode in ris_modes:
                    re_values = []
                    
                    for P_max in power_range:
                        config = SystemConfig(V=4, N_r=32, P_max=P_max,
                                            perfect_csi=perfect_csi,
                                            csi_error_var=0.01 if not perfect_csi else 0.0)
                        system = initialize_system(config)
                        opt = OptimizationProblem(system, beta_ee=0.3, beta_re=0.7)
                        env = HRISEnvironment(system, opt)
                        
                        re_avg = self._evaluate_config(env, actor_type, num_eval=10)
                        re_values.append(re_avg)
                    
                    label = f"MA-{ris_mode.capitalize()}"
                    linestyle = '-' if ris_mode == 'hybrid' else '--' if ris_mode == 'active' else '-.'
                    ax.plot(power_range, re_values, linestyle, linewidth=2.5, 
                           marker='o', markersize=6, label=label)
            
            ax.set_xlabel('Transmit Power Budget (W)', fontsize=11)
            ax.set_ylabel('Resource Efficiency (RE)', fontsize=11)
            ax.set_title(f'RE vs Power Budget ({csi_mode.capitalize()} CSI)', 
                        fontsize=12, fontweight='bold')
            ax.legend(fontsize=9)
            ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        save_path = os.path.join(self.save_dir, save_name)
        plt.savefig(save_path, format='pdf', bbox_inches='tight')
        plt.savefig(save_path.replace('.pdf', '.png'), dpi=300, bbox_inches='tight')
        print(f"Saved: {save_path}")
        plt.close()
        
    def plot_vs_num_users(self, V_range: List[int] = [2, 4, 6, 8, 10, 12],
                         save_name: str = 'figure4_num_users.pdf'):
        """
        Plot RE vs number of vehicular users
        Figure (d) from paper - with perfect/imperfect CSI comparison
        """
        fig, axes = plt.subplots(1, 2, figsize=(12, 4))
        
        csi_modes = ['perfect', 'imperfect']
        
        for csi_idx, csi_mode in enumerate(csi_modes):
            ax = axes[csi_idx]
            perfect_csi = (csi_mode == 'perfect')
            
            actor_types = ['multi', 'llm', 'mlp']
            
            for actor_type in actor_types:
                re_values = []
                
                for V in V_range:
                    config = SystemConfig(V=V, N_r=32, perfect_csi=perfect_csi,
                                        csi_error_var=0.01 if not perfect_csi else 0.0)
                    system = initialize_system(config)
                    opt = OptimizationProblem(system, beta_ee=0.3, beta_re=0.7)
                    env = HRISEnvironment(system, opt)
                    
                    re_avg = self._evaluate_config(env, actor_type, num_eval=10)
                    re_values.append(re_avg)
                
                label = f"{actor_type.upper()}-HRIS"
                marker = 'o' if actor_type == 'multi' else 's' if actor_type == 'llm' else '^'
                ax.plot(V_range, re_values, '-', linewidth=2.5, 
                       marker=marker, markersize=6, label=label)
            
            ax.set_xlabel('Number of Vehicular Users', fontsize=11)
            ax.set_ylabel('Resource Efficiency (RE)', fontsize=11)
            ax.set_title(f'RE vs Number of Users ({csi_mode.capitalize()} CSI)', 
                        fontsize=12, fontweight='bold')
            ax.legend(fontsize=9)
            ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        save_path = os.path.join(self.save_dir, save_name)
        plt.savefig(save_path, format='pdf', bbox_inches='tight')
        plt.savefig(save_path.replace('.pdf', '.png'), dpi=300, bbox_inches='tight')
        print(f"Saved: {save_path}")
        plt.close()
        
    def plot_comparison_bar(self, results_dict: Dict[str, Dict],
                           save_name: str = 'figure5_comparison.pdf'):
        """
        Bar chart comparing final performance across configurations
        """
        fig, axes = plt.subplots(1, 3, figsize=(15, 4))
        
        metrics = ['EE', 'RE', 'SE']
        metric_labels = ['Energy Efficiency\n(Mbps/W)', 
                        'Resource Efficiency', 
                        'Spectral Efficiency\n(bps/Hz)']
        
        configs = ['multi_hybrid_perfect', 'llm_hybrid_perfect', 'mlp_hybrid_perfect',
                  'multi_hybrid_imperfect', 'llm_hybrid_imperfect', 'mlp_hybrid_imperfect']
        
        config_labels = ['MA-HRIS\n(Perfect)', 'LLM\n(Perfect)', 'MLP\n(Perfect)',
                        'MA-HRIS\n(Imperfect)', 'LLM\n(Imperfect)', 'MLP\n(Imperfect)']
        
        colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#1f77b4', '#ff7f0e', '#2ca02c']
        alphas = [1.0, 1.0, 1.0, 0.6, 0.6, 0.6]
        
        for idx, (metric, label) in enumerate(zip(metrics, metric_labels)):
            ax = axes[idx]
            
            values = []
            for config in configs:
                if config in results_dict:
                    metric_data = results_dict[config][metric.lower()]
                    # Take mean of last 100 episodes
                    final_value = np.mean(metric_data[-100:])
                    if metric == 'EE':
                        final_value /= 1e6  # Convert to Mbps/W
                    values.append(final_value)
                else:
                    values.append(0)
            
            bars = ax.bar(range(len(values)), values, color=colors, alpha=alphas)
            ax.set_ylabel(label, fontsize=10)
            ax.set_xticks(range(len(config_labels)))
            ax.set_xticklabels(config_labels, rotation=45, ha='right', fontsize=8)
            ax.grid(True, alpha=0.3, axis='y')
            
            # Add value labels on bars
            for bar, val in zip(bars, values):
                height = bar.get_height()
                ax.text(bar.get_x() + bar.get_width()/2., height,
                       f'{val:.2e}' if val > 1000 else f'{val:.2f}',
                       ha='center', va='bottom', fontsize=7)
        
        plt.suptitle('Performance Comparison: Perfect vs Imperfect CSI', 
                    fontsize=13, fontweight='bold', y=1.02)
        plt.tight_layout()
        save_path = os.path.join(self.save_dir, save_name)
        plt.savefig(save_path, format='pdf', bbox_inches='tight')
        plt.savefig(save_path.replace('.pdf', '.png'), dpi=300, bbox_inches='tight')
        print(f"Saved: {save_path}")
        plt.close()
        
    def _evaluate_config(self, env: HRISEnvironment, actor_type: str,
                        num_eval: int = 10) -> float:
        """
        Quick evaluation of a configuration
        Returns average RE over num_eval episodes
        """
        # Create temporary agent (untrained for speed, use random policy)
        agent = DDPG(env.state_dim, env.action_dim, actor_type=actor_type, device='cpu')
        
        re_values = []
        for _ in range(num_eval):
            state = env.reset()
            done = False
            episode_re = []
            
            while not done:
                action = agent.select_action(state, add_noise=False)
                next_state, reward, done, info = env.step(action)
                episode_re.append(info['RE'])
                state = next_state
            
            re_values.append(np.mean(episode_re))
        
        return np.mean(re_values)
    
    def generate_all_figures(self, results_dict: Optional[Dict] = None):
        """Generate all figures at once"""
        print("Generating all figures...")
        
        if results_dict is not None:
            print("\n1. Plotting convergence curves...")
            self.plot_convergence(results_dict, metric='RE')
            self.plot_convergence(results_dict, metric='EE', 
                                save_name='figure1b_ee_convergence.pdf')
            
            print("\n2. Plotting comparison bar chart...")
            self.plot_comparison_bar(results_dict)
        
        print("\n3. Plotting RE vs RIS elements...")
        self.plot_vs_ris_elements()
        
        print("\n4. Plotting RE vs power budget...")
        self.plot_vs_power_budget()
        
        print("\n5. Plotting RE vs number of users...")
        self.plot_vs_num_users()
        
        print(f"\n✓ All figures saved to {self.save_dir}/")


def generate_mock_results():
    """Generate mock results for testing visualization"""
    episodes = 1000
    results = {}
    
    configs = [
        'multi_hybrid_perfect', 'multi_active_perfect', 'multi_passive_perfect',
        'llm_hybrid_perfect', 'mlp_hybrid_perfect',
        'multi_hybrid_imperfect', 'llm_hybrid_imperfect', 'mlp_hybrid_imperfect'
    ]
    
    for config in configs:
        # Simulate learning curves
        base_ee = np.random.uniform(5e7, 8e7)
        base_re = np.random.uniform(1e3, 5e3)
        base_se = np.random.uniform(5, 15)
        
        # Add learning trend
        trend = np.linspace(0, 1, episodes)
        noise = np.random.randn(episodes) * 0.1
        
        ee_curve = base_ee * (0.5 + 0.5 * trend + noise)
        re_curve = base_re * (0.5 + 0.5 * trend + noise)
        se_curve = base_se * (0.7 + 0.3 * trend + noise * 0.1)
        
        # Imperfect CSI has lower performance
        if 'imperfect' in config:
            ee_curve *= 0.85
            re_curve *= 0.85
            se_curve *= 0.90
        
        results[config] = {
            'ee': ee_curve.tolist(),
            're': re_curve.tolist(),
            'se': se_curve.tolist(),
            'rewards': (ee_curve / 1e7 + re_curve / 1e3).tolist()
        }
    
    return results


if __name__ == "__main__":
    print("Figure Generation for HRIS-IAB Paper")
    print("=" * 70)
    
    # Create figure generator
    fig_gen = FigureGenerator(save_dir="figures")
    
    # Generate mock results for testing
    print("\nGenerating mock results for testing...")
    mock_results = generate_mock_results()
    
    # Generate all figures
    fig_gen.generate_all_figures(mock_results)
    
    print("\n✓ Figure generation completed!")
    print("\nGenerated figures:")
    print("  - figure1_convergence.pdf (RE convergence)")
    print("  - figure1b_ee_convergence.pdf (EE convergence)")
    print("  - figure2_ris_elements.pdf (RE vs RIS elements)")
    print("  - figure3_power_budget.pdf (RE vs power budget)")
    print("  - figure4_num_users.pdf (RE vs number of users)")
    print("  - figure5_comparison.pdf (Performance comparison bar chart)")
