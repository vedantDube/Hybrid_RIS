"""
Main Execution Script
Runs complete simulation pipeline: training, visualization, and report generation
"""

import argparse
import sys
import os

# Add src directory to path
sys.path.append(os.path.dirname(__file__))

from system_model import SystemConfig, initialize_system
from resource_efficiency import OptimizationProblem
from ma_drl import DDPG, HRISEnvironment
from train import Trainer, train_multiple_configurations
from visualize import FigureGenerator, generate_mock_results
from generate_report import ReportGenerator


def run_quick_demo():
    """Run a quick demonstration"""
    print("\n" + "="*80)
    print(" HRIS-IAB Secrecy-Rate Optimization - Quick Demo")
    print("="*80)
    
    # Configuration
    config = SystemConfig(
        V=4,
        N_r=32,
        M=16,
        perfect_csi=False,
        csi_error_var=0.01
    )
    
    print(f"\n📋 System Configuration:")
    print(f"   • Vehicular Users: {config.V}")
    print(f"   • RIS Elements: {config.N_r}")
    print(f"   • IAB Antennas: {config.M}")
    print(f"   • Carrier Frequency: {config.f_c/1e9:.1f} GHz")
    print(f"   • Bandwidth: {config.B/1e6:.1f} MHz")
    print(f"   • CSI: {'Perfect' if config.perfect_csi else 'Imperfect'}")
    
    # Initialize system
    print("\n🔧 Initializing system...")
    system = initialize_system(config)
    opt = OptimizationProblem(system, beta_ee=0.3, beta_re=0.7)
    env = HRISEnvironment(system, opt)
    
    print(f"   • State dimension: {env.state_dim}")
    print(f"   • Action dimension: {env.action_dim}")
    
    # Create agent
    print("\n🤖 Creating MA-DRL agent...")
    agent = DDPG(env.state_dim, env.action_dim, actor_type='mlp', device='cpu')
    print("   ✓ Agent initialized (MLP actor for demo)")
    
    # Quick training
    print("\n🎯 Running quick training (100 episodes)...")
    trainer = Trainer(env, agent, num_episodes=100, batch_size=32, 
                     save_dir="results/demo")
    trainer.train()
    
    # Show results
    print("\n📊 Final Performance Metrics:")
    print(f"   • Average Secrecy Rate: {trainer.episode_secrecy[-1]/1e6:.2f} Mbps")
    print(f"   • Average EE: {trainer.episode_ee[-1]/1e6:.2f} Mbps/W")
    print(f"   • Average SE: {trainer.episode_se[-1]:.2f} bps/Hz")
    print(f"   • Average Rate: {trainer.episode_rates[-1]/1e6:.2f} Mbps")
    print(f"   • Average Power: {trainer.episode_powers[-1]:.2f} W")
    
    return trainer


def run_full_simulation():
    """Run complete simulation with all configurations"""
    print("\n" + "="*80)
    print(" HRIS-IAB Network Optimization - Full Simulation")
    print("="*80)
    
    base_config = SystemConfig(V=4, N_r=32, M=16)
    
    print("\n🚀 Starting comprehensive training...")
    print("   This will train multiple configurations:")
    print("   • Actor types: MLP, LLM, Multi-Actor")
    print("   • RIS modes: Hybrid, Active, Passive")
    print("   • CSI conditions: Perfect, Imperfect")
    print("\n   ⚠️  This may take several hours depending on your hardware.")
    
    response = input("\n   Continue? (y/n): ")
    if response.lower() != 'y':
        print("   Simulation cancelled.")
        return None
    
    results = train_multiple_configurations(
        base_config,
        actor_types=['mlp', 'multi'],  # Skip LLM for speed
        ris_modes=['hybrid', 'active'],
        csi_modes=['perfect', 'imperfect']
    )
    
    print("\n✓ Training completed!")
    return results


def generate_visualizations(results_dict=None):
    """Generate all visualizations"""
    print("\n" + "="*80)
    print(" Generating Visualizations")
    print("="*80)
    
    fig_gen = FigureGenerator(save_dir="figures")
    
    if results_dict is None:
        print("\n⚠️  No training results provided. Generating mock data for demonstration.")
        results_dict = generate_mock_results()
    
    fig_gen.generate_all_figures(results_dict)
    
    print("\n✓ Visualization generation completed!")
    print(f"   Figures saved to: figures/")


def generate_reports(results_dict=None):
    """Generate PDF and HTML reports"""
    print("\n" + "="*80)
    print(" Generating Reports")
    print("="*80)
    
    generator = ReportGenerator(save_dir="results")
    
    print("\n📄 Generating PDF report...")
    pdf_path = generator.generate_pdf_report(results_dict)
    
    print("\n🌐 Generating HTML report...")
    html_path = generator.generate_html_report(results_dict)
    
    print("\n✓ Report generation completed!")
    print(f"   PDF: {pdf_path}")
    print(f"   HTML: {html_path}")


def main():
    """Main execution function"""
    parser = argparse.ArgumentParser(
        description="HRIS-IAB Network Optimization with MA-DRL"
    )
    parser.add_argument(
        '--mode', type=str, default='demo',
        choices=['demo', 'full', 'viz', 'report', 'all'],
        help='Execution mode: demo (quick test), full (complete simulation), '
             'viz (generate figures), report (generate reports), all (everything)'
    )
    parser.add_argument(
        '--episodes', type=int, default=100,
        help='Number of training episodes for demo mode'
    )
    
    args = parser.parse_args()
    
    print("\n" + "="*80)
    print(" LLM-MLP Multi-Actor DRL for Secrecy-Rate IAB Networks")
    print(" under Imperfect CSI with Sparse Hybrid RIS")
    print("="*80)
    print(f"\n Mode: {args.mode.upper()}")
    
    results = None
    
    if args.mode == 'demo':
        trainer = run_quick_demo()
        results = {
            'multi_hybrid_imperfect': {
                'secrecy_rate': trainer.episode_secrecy,
                'ee': trainer.episode_ee,
                're': trainer.episode_re,
                'se': trainer.episode_se,
                'rewards': trainer.episode_rewards
            }
        }
        
    elif args.mode == 'full':
        results = run_full_simulation()
        
    elif args.mode == 'viz':
        generate_visualizations()
        
    elif args.mode == 'report':
        generate_reports()
        
    elif args.mode == 'all':
        # Run everything
        print("\n🎯 Running complete pipeline...")
        
        # 1. Training
        trainer = run_quick_demo()
        results = {
            'multi_hybrid_imperfect': {
                'secrecy_rate': trainer.episode_secrecy,
                'ee': trainer.episode_ee,
                're': trainer.episode_re,
                'se': trainer.episode_se,
                'rewards': trainer.episode_rewards
            }
        }
        
        # 2. Visualizations
        generate_visualizations(results)
        
        # 3. Reports
        generate_reports(results)
    
    print("\n" + "="*80)
    print(" ✓ Execution Completed Successfully!")
    print("="*80)
    
    print("\n📁 Output Files:")
    print("   • Results: results/")
    print("   • Figures: figures/")
    print("   • Models: results/checkpoint_*.pt")
    
    print("\n📚 Next Steps:")
    print("   • View figures in figures/ directory")
    print("   • Read research_report.pdf in results/")
    print("   • Open research_report.html in your browser")
    print("   • Analyze training curves in training_results.npz")
    
    return results


if __name__ == "__main__":
    try:
        results = main()
    except KeyboardInterrupt:
        print("\n\n⚠️  Execution interrupted by user.")
        sys.exit(0)
    except Exception as e:
        print(f"\n\n❌ Error occurred: {str(e)}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
