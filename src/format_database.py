"""
Format experimental data into structured database file
Creates CSV, JSON, and SQL-ready formats
"""

import numpy as np
import json
import pandas as pd
from pathlib import Path
from datetime import datetime
import sqlite3


class DatabaseFormatter:
    """Format and export experimental results to various database formats"""
    
    def __init__(self, data_dir='experiment_data'):
        self.data_dir = Path(data_dir)
        self.timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        
    def load_convergence_data(self):
        """Load convergence data from NPZ file"""
        data_file = self.data_dir / 'convergence_data.npz'
        if not data_file.exists():
            print(f"❌ Data file not found: {data_file}")
            return None
            
        data = np.load(data_file, allow_pickle=True)
        return data
    
    def format_to_csv(self, output_dir='database'):
        """Export data to CSV files"""
        print("\n📊 Formatting to CSV...")
        
        data = self.load_convergence_data()
        if data is None:
            return
        
        output_path = Path(output_dir)
        output_path.mkdir(exist_ok=True)
        
        # Create CSV for each configuration
        for config_name in data.keys():
            config_data = data[config_name].item()
            secrecy_values = config_data.get('secrecy_rate', config_data.get('episode_secrecy', config_data.get('rewards', [])))
            
            df = pd.DataFrame({
                'episode': range(1, len(config_data['rewards']) + 1),
                'reward': config_data['rewards'],
                'secrecy_rate_mbps': np.array(secrecy_values) / 1e6,
                'energy_efficiency_mbps_per_w': np.array(config_data['ee']) / 1e6,
                'resource_efficiency': config_data['re'],
                'spectral_efficiency_bps_per_hz': config_data['se'],
                'configuration': config_name,
                'timestamp': self.timestamp
            })
            
            filename = config_name.replace(' ', '_').replace('(', '').replace(')', '').lower()
            csv_file = output_path / f'{filename}.csv'
            df.to_csv(csv_file, index=False)
            print(f"  ✓ Saved: {csv_file}")
        
        # Create combined CSV
        all_data = []
        for config_name in data.keys():
            config_data = data[config_name].item()
            secrecy_values = config_data.get('secrecy_rate', config_data.get('episode_secrecy', config_data.get('rewards', [])))
            for i in range(len(config_data['rewards'])):
                all_data.append({
                    'configuration': config_name,
                    'episode': i + 1,
                    'reward': config_data['rewards'][i],
                    'secrecy_rate_mbps': secrecy_values[i] / 1e6 if len(secrecy_values) > i else float(config_data['rewards'][i]) / 1e6,
                    'energy_efficiency_mbps_per_w': config_data['ee'][i] / 1e6,
                    'resource_efficiency': config_data['re'][i],
                    'spectral_efficiency_bps_per_hz': config_data['se'][i],
                    'timestamp': self.timestamp
                })
        
        combined_df = pd.DataFrame(all_data)
        combined_file = output_path / f'all_convergence_data_{self.timestamp}.csv'
        combined_df.to_csv(combined_file, index=False)
        print(f"  ✓ Combined: {combined_file}")
        
        return combined_df
    
    def format_to_json(self, output_dir='database'):
        """Export data to structured JSON"""
        print("\n📋 Formatting to JSON...")
        
        data = self.load_convergence_data()
        if data is None:
            return
        
        output_path = Path(output_dir)
        output_path.mkdir(exist_ok=True)
        
        # Create structured JSON
        json_data = {
            'metadata': {
                'experiment': 'HRIS-IAB Convergence Analysis',
                'timestamp': self.timestamp,
                'metric': 'Secrecy Rate',
                'episodes': None,
                'configurations': list(data.keys())
            },
            'results': {}
        }
        
        for config_name in data.keys():
            config_data = data[config_name].item()
            secrecy_values = config_data.get('secrecy_rate', config_data.get('episode_secrecy', config_data.get('rewards', [])))
            episodes = len(config_data['rewards'])
            json_data['metadata']['episodes'] = episodes
            
            json_data['results'][config_name] = {
                'episodes': list(range(1, episodes + 1)),
                'rewards': [float(x) for x in config_data['rewards']],
                'secrecy_rate': {
                    'values': [float(x / 1e6) for x in secrecy_values],
                    'unit': 'Mbps'
                },
                'energy_efficiency': {
                    'values': [float(x / 1e6) for x in config_data['ee']],
                    'unit': 'Mbps/W'
                },
                'resource_efficiency': {
                    'values': [float(x) for x in config_data['re']],
                    'unit': 'dimensionless'
                },
                'spectral_efficiency': {
                    'values': [float(x) for x in config_data['se']],
                    'unit': 'bps/Hz'
                },
                'summary': {
                    'final_reward': float(config_data['rewards'][-1]),
                    'final_secrecy_rate': float(secrecy_values[-1] / 1e6) if len(secrecy_values) else 0.0,
                    'final_ee': float(config_data['ee'][-1] / 1e6),
                    'final_re': float(config_data['re'][-1]),
                    'final_se': float(config_data['se'][-1]),
                    'max_reward': float(np.max(config_data['rewards'])),
                    'max_secrecy_rate': float(np.max(secrecy_values) / 1e6) if len(secrecy_values) else 0.0,
                    'max_re': float(np.max(config_data['re'])),
                    'avg_reward': float(np.mean(config_data['rewards'])),
                    'avg_secrecy_rate': float(np.mean(secrecy_values) / 1e6) if len(secrecy_values) else 0.0,
                    'avg_re': float(np.mean(config_data['re']))
                }
            }
        
        json_file = output_path / f'convergence_database_{self.timestamp}.json'
        with open(json_file, 'w') as f:
            json.dump(json_data, f, indent=2)
        
        print(f"  ✓ Saved: {json_file}")
        return json_data
    
    def format_to_sqlite(self, output_dir='database'):
        """Export data to SQLite database"""
        print("\n💾 Formatting to SQLite...")
        
        data = self.load_convergence_data()
        if data is None:
            return
        
        output_path = Path(output_dir)
        output_path.mkdir(exist_ok=True)
        
        db_file = output_path / f'hris_experiments_{self.timestamp}.db'
        conn = sqlite3.connect(str(db_file))
        cursor = conn.cursor()
        
        # Create tables
        cursor.execute('''
            CREATE TABLE experiments (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                experiment_name TEXT,
                timestamp TEXT,
                total_episodes INTEGER,
                description TEXT
            )
        ''')
        
        cursor.execute('''
            CREATE TABLE configurations (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                experiment_id INTEGER,
                config_name TEXT,
                actor_type TEXT,
                csi_type TEXT,
                FOREIGN KEY (experiment_id) REFERENCES experiments (id)
            )
        ''')
        
        cursor.execute('''
            CREATE TABLE episode_data (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                config_id INTEGER,
                episode_number INTEGER,
                reward REAL,
                secrecy_rate REAL,
                energy_efficiency REAL,
                resource_efficiency REAL,
                spectral_efficiency REAL,
                FOREIGN KEY (config_id) REFERENCES configurations (id)
            )
        ''')
        
        # Insert experiment metadata
        episodes = len(data[list(data.keys())[0]].item()['rewards'])
        cursor.execute('''
            INSERT INTO experiments (experiment_name, timestamp, total_episodes, description)
            VALUES (?, ?, ?, ?)
          ''', ('HRIS-IAB Convergence', self.timestamp, episodes, 
              'Multi-Actor DRL optimization with secrecy-rate objective'))
        
        experiment_id = cursor.lastrowid
        
        # Insert configurations and episode data
        for config_name in data.keys():
            # Parse configuration name
            if 'MA-HRIS' in config_name:
                actor_type = 'Multi-Actor'
            elif 'LLM-HRIS' in config_name:
                actor_type = 'LLM'
            elif 'MLP-HRIS' in config_name:
                actor_type = 'MLP'
            else:
                actor_type = 'Unknown'
            
            csi_type = 'Perfect' if 'Perfect' in config_name else 'Imperfect'
            config_data = data[config_name].item()
            secrecy_values = config_data.get('secrecy_rate', config_data.get('rewards', []))
            
            cursor.execute('''
                INSERT INTO configurations (experiment_id, config_name, actor_type, csi_type)
                VALUES (?, ?, ?, ?)
            ''', (experiment_id, config_name, actor_type, csi_type))
            
            config_id = cursor.lastrowid
            
            # Insert episode data
            for i in range(len(config_data['rewards'])):
                cursor.execute('''
                    INSERT INTO episode_data 
                    (config_id, episode_number, reward, secrecy_rate, energy_efficiency, 
                     resource_efficiency, spectral_efficiency)
                    VALUES (?, ?, ?, ?, ?, ?, ?)
                ''', (config_id, i + 1, 
                      float(config_data['rewards'][i]),
                      float(secrecy_values[i] / 1e6) if len(secrecy_values) > i else float(config_data['rewards'][i]) / 1e6,
                      float(config_data['ee'][i] / 1e6),
                      float(config_data['re'][i]),
                      float(config_data['se'][i])))
        
        conn.commit()
        conn.close()
        
        print(f"  ✓ Database: {db_file}")
        print(f"  ✓ Tables: experiments, configurations, episode_data")
        
        return db_file
    
    def create_summary_report(self, output_dir='database'):
        """Create summary statistics report"""
        print("\n📈 Creating summary report...")
        
        data = self.load_convergence_data()
        if data is None:
            return
        
        output_path = Path(output_dir)
        output_path.mkdir(exist_ok=True)
        
        summary = []
        for config_name in data.keys():
            config_data = data[config_name].item()
            secrecy_values = config_data.get('secrecy_rate', config_data.get('episode_secrecy', config_data.get('rewards', [])))
            
            summary.append({
                'Configuration': config_name,
                'Episodes': len(config_data['rewards']),
                'Final Reward': f"{config_data['rewards'][-1]:.2f}",
                'Max Reward': f"{np.max(config_data['rewards']):.2f}",
                'Avg Reward': f"{np.mean(config_data['rewards']):.2f}",
                'Final Secrecy Rate (Mbps)': f"{secrecy_values[-1] / 1e6:.2f}" if len(secrecy_values) else '0.00',
                'Final RE': f"{config_data['re'][-1]:.4e}",
                'Max RE': f"{np.max(config_data['re']):.4e}",
                'Avg RE': f"{np.mean(config_data['re']):.4e}",
                'Final EE (Mbps/W)': f"{config_data['ee'][-1]/1e6:.2f}",
                'Final SE (bps/Hz)': f"{config_data['se'][-1]:.2f}"
            })
        
        summary_df = pd.DataFrame(summary)
        
        # Save as CSV
        summary_file = output_path / f'summary_statistics_{self.timestamp}.csv'
        summary_df.to_csv(summary_file, index=False)
        print(f"  ✓ Summary: {summary_file}")
        
        # Save as formatted text
        txt_file = output_path / f'summary_report_{self.timestamp}.txt'
        with open(txt_file, 'w') as f:
            f.write("=" * 80 + "\n")
            f.write("HRIS-IAB EXPERIMENT SUMMARY REPORT\n")
            f.write(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
            f.write("=" * 80 + "\n\n")
            f.write(summary_df.to_string(index=False))
            f.write("\n\n" + "=" * 80 + "\n")
        
        print(f"  ✓ Text Report: {txt_file}")
        
        return summary_df
    
    def format_all(self, output_dir='database'):
        """Format data to all available formats"""
        print("\n" + "=" * 70)
        print("🗄️  DATABASE FORMATTING")
        print("=" * 70)
        
        # Create output directory
        Path(output_dir).mkdir(exist_ok=True)
        
        # Format to all formats
        csv_df = self.format_to_csv(output_dir)
        json_data = self.format_to_json(output_dir)
        db_file = self.format_to_sqlite(output_dir)
        summary_df = self.create_summary_report(output_dir)
        
        print("\n" + "=" * 70)
        print("✅ DATABASE FORMATTING COMPLETE")
        print("=" * 70)
        print(f"\n📁 All files saved to: {Path(output_dir).absolute()}")
        print("\nFormats created:")
        print("  • CSV files (individual + combined)")
        print("  • JSON database (structured)")
        print("  • SQLite database (queryable)")
        print("  • Summary statistics (CSV + TXT)")
        
        return {
            'csv': csv_df,
            'json': json_data,
            'sqlite': db_file,
            'summary': summary_df
        }


def main():
    """Main execution"""
    import argparse
    
    parser = argparse.ArgumentParser(description='Format experimental data to database formats')
    parser.add_argument('--output', type=str, default='database',
                       help='Output directory for database files')
    parser.add_argument('--format', type=str, choices=['csv', 'json', 'sqlite', 'all'],
                       default='all', help='Output format')
    
    args = parser.parse_args()
    
    formatter = DatabaseFormatter()
    
    if args.format == 'all':
        formatter.format_all(args.output)
    elif args.format == 'csv':
        formatter.format_to_csv(args.output)
    elif args.format == 'json':
        formatter.format_to_json(args.output)
    elif args.format == 'sqlite':
        formatter.format_to_sqlite(args.output)
    
    print("\n✨ Done!")


if __name__ == '__main__':
    main()
