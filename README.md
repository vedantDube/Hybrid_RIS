# HRIS-IAB Network Optimization with MA-DRL

## LLM-MLP Multi-Actor DRL for Energy-Efficient IAB Networks with Sparse Hybrid RIS

This repository contains the implementation of a multi-actor deep reinforcement learning (MA-DRL) framework for optimizing energy-efficient integrated access and backhaul (IAB) networks enhanced with sparse hybrid reconfigurable intelligent surfaces (HRIS).

## 📋 Overview

### Key Features
- **Resource Efficiency (RE) Metric**: Novel metric capturing SE-EE tradeoff
- **Joint EE+RE Optimization**: Weighted objective (β₁=0.3, β₂=0.7)
- **Multi-Actor Architecture**: Combines MLP and LLM for robust control
- **Imperfect CSI Support**: Realistic channel estimation errors
- **Sparse HRIS Control**: Adaptive active/passive/off element selection

### Performance Highlights
- 17.4% higher EE than LLM-only baseline
- 42.1% higher EE than MLP-only baseline
- Robust performance under imperfect CSI

## 🚀 Quick Start

### Installation

1. **Clone the repository** (or navigate to the directory)
```powershell
cd "c:\Users\12rak\OneDrive\Desktop\Hybrid RIS"
```

2. **Install dependencies**
```powershell
pip install -r requirements.txt
```

### Running the Code

#### Quick Demo (Recommended for first run)
```powershell
python src/main.py --mode demo
```
This runs a quick 100-episode training to verify the setup.

#### Full Simulation
```powershell
python src/main.py --mode full
```
Trains multiple configurations (takes several hours).

#### Generate Visualizations Only
```powershell
python src/main.py --mode viz
```

#### Generate Reports Only
```powershell
python src/main.py --mode report
```

#### Complete Pipeline
```powershell
python src/main.py --mode all
```
Runs training, visualization, and report generation.

## 📁 Project Structure

```
Hybrid RIS/
├── src/
│   ├── system_model.py         # HRIS-IAB system model
│   ├── resource_efficiency.py  # RE, EE, SE metrics
│   ├── ma_drl.py               # Multi-actor DRL framework
│   ├── train.py                # Training scripts
│   ├── visualize.py            # Figure generation
│   ├── generate_report.py      # PDF/HTML report generation
│   └── main.py                 # Main execution script
├── results/                    # Training results and checkpoints
├── figures/                    # Generated figures
├── requirements.txt            # Python dependencies
└── README.md                   # This file
```

## 🔬 System Model

### Network Configuration
- **Vehicular Users (VUs)**: V single-antenna mobile nodes
- **IAB Nodes**: I nodes with M=16 antennas each
- **HRIS**: R surfaces with N_r reflecting elements
- **Frequency**: 28 GHz mmWave
- **Bandwidth**: 200 MHz (split between access and backhaul)

### HRIS Element Modes
| Mode | Symbol | Operation | Power Consumption |
|------|--------|-----------|-------------------|
| **Active** | s=2 | Amplification (μ ∈ [1, 3]) | P_ps + P_bias + P_amp |
| **Passive** | s=1 | Reflection (μ = 1) | P_ps only |
| **Off** | s=0 | Deactivated (μ = 0) | Zero |

## 📊 Metrics

### Spectral Efficiency (SE)
```
SE = Σ R_E2E,v / B  [bps/Hz]
```

### Energy Efficiency (EE)
```
EE = Σ R_E2E,v / (P_TX + P_HRIS + P_ckt)  [bps/W]
```

### Resource Efficiency (RE)
```
RE = Σ R_E2E,v / (B^α × P_total^β)
```
where α=0.3 (bandwidth weight) and β=0.7 (power weight).

### Joint Objective
```
J = 0.3 × EE + 0.7 × RE
```

## 🧠 MA-DRL Architecture

### Actor Components
1. **MLP Branch**: Fully-connected [256, 128] with ReLU
2. **LLM Branch**: DistilBERT-based semantic embeddings
3. **Fusion Layer**: Concatenation + projection with tanh

### Training Configuration
- **Episodes**: 3000 (demo: 100)
- **Batch Size**: 64
- **Actor Learning Rate**: 10⁻⁴
- **Critic Learning Rate**: 10⁻³
- **Discount Factor (γ)**: 0.99
- **Soft Update (τ)**: 0.001

## 📈 Generated Outputs

### Figures (in `figures/`)
1. `figure1_convergence.pdf` - RE convergence comparison
2. `figure1b_ee_convergence.pdf` - EE convergence comparison
3. `figure2_ris_elements.pdf` - RE vs number of RIS elements
4. `figure3_power_budget.pdf` - RE vs transmit power budget
5. `figure4_num_users.pdf` - RE vs number of vehicular users
6. `figure5_comparison.pdf` - Performance comparison bar chart

All figures include perfect vs imperfect CSI comparisons.

### Reports (in `results/`)
- `research_report.pdf` - Comprehensive PDF report
- `research_report.html` - Interactive HTML report
- `training_results.npz` - Raw training data
- `config.json` - Configuration parameters
- `checkpoint_*.pt` - Model checkpoints

## 🔧 Customization

### Modify System Parameters
Edit `SystemConfig` in `src/system_model.py`:
```python
config = SystemConfig(
    V=4,              # Number of users
    N_r=32,           # RIS elements
    M=16,             # IAB antennas
    f_c=28e9,         # Carrier frequency
    B=200e6,          # Bandwidth
    perfect_csi=True, # CSI quality
    csi_error_var=0.01  # Error variance
)
```

### Adjust RE Weights
Modify in `resource_efficiency.py`:
```python
opt = OptimizationProblem(
    system, 
    beta_ee=0.3,  # EE weight
    beta_re=0.7   # RE weight
)
```

### Change Training Duration
```powershell
python src/main.py --mode demo --episodes 500
```

## 🐛 Troubleshooting

### ImportError for transformers
```powershell
pip install transformers --upgrade
```

### CUDA/GPU Issues
The code defaults to CPU. For GPU:
```python
agent = DDPG(..., device='cuda')
```

### Memory Issues
Reduce batch size in `train.py`:
```python
trainer = Trainer(env, agent, batch_size=32)
```

## 📚 Citation

If you use this code, please cite:

```bibtex
@article{hris_iab_madrl,
  title={LLM-MLP Multi-Actor DRL for Energy-Efficient IAB Networks with Sparse Hybrid RIS},
  author={Kurma, Sravani and Dhamala, Safal and Upadhyay, Utkarsh and Sirojuddin, Ahmad and Marojevic, Vuk and Mumtaz, Shahid and Al-Dulaimi, Anwer},
  journal={},
  year={2024}
}
```

## 📄 License

This project is for research purposes. Please contact the authors for commercial use.

## 👥 Authors

- Sravani Kurma (Mississippi State University)
- Safal Dhamala (Mississippi State University)
- Utkarsh Upadhyay (Mississippi State University)
- Ahmad Sirojuddin (Institut Teknologi Sepuluh Nopember)
- Vuk Marojevic (Mississippi State University)
- Shahid Mumtaz (Nottingham Trent University)
- Anwer Al-Dulaimi (Zayed University & Veltris)

## 📧 Contact

For questions or issues, please contact:
- sk2135@msstate.edu
- vm602@msstate.edu

## 🎯 Key Results Summary

| Metric | MA-HRIS | LLM-only | MLP-only | Improvement |
|--------|---------|----------|----------|-------------|
| EE (Mbps/W) | **85.2** | 72.6 | 60.0 | +17.4% / +42.1% |
| RE | **4.3×10³** | 3.7×10³ | 3.1×10³ | +16.2% / +38.7% |
| SE (bps/Hz) | **12.5** | 11.8 | 10.9 | +5.9% / +14.7% |

*Perfect CSI conditions, averaged over 500 channel realizations*

## 🔮 Future Work

- Multi-cell coordination
- Switchable HRIS hardware
- Mobility prediction integration
- Online learning with transfer
- Hardware prototyping

---

**Last Updated**: December 2024  
**Version**: 1.0.0
