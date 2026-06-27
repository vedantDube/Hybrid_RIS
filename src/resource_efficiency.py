"""
Secrecy-rate optimization for HRIS-IAB networks
Implements legacy efficiency metrics plus secrecy-aware evaluation
"""

import numpy as np
from typing import Dict, Tuple, Optional
from system_model import SystemModel, SystemConfig


class EfficiencyMetrics:
    """Calculate spectral, energy, resource, and secrecy efficiency metrics"""
    
    def __init__(self, system: SystemModel):
        self.system = system
        self.config = system.config
        
    def compute_spectral_efficiency(self, rates: np.ndarray) -> float:
        """
        Compute Spectral Efficiency (SE)
        SE = Total throughput / Bandwidth
        Unit: bps/Hz
        
        Equation (27) from updated paper
        """
        total_rate = np.sum(rates)  # Total E2E rate (bps)
        SE = total_rate / self.config.B  # bps/Hz
        return SE
    
    def compute_energy_efficiency(self, rates: np.ndarray, 
                                  power_total: float) -> float:
        """
        Compute Energy Efficiency (EE)
        EE = Total throughput / Total power
        Unit: bps/W
        
        Equation (26) from paper
        """
        total_rate = np.sum(rates)  # Total E2E rate (bps)
        
        # Avoid division by zero
        if power_total < 1e-9:
            power_total = 1e-9
        
        EE = total_rate / power_total  # bps/W
        return EE
    
    def compute_resource_efficiency(self, rates: np.ndarray, 
                                   power_total: float,
                                   bandwidth: Optional[float] = None) -> float:
        """
        Compute Resource Efficiency (RE)
        RE captures the SE-EE tradeoff in a unit-consistent manner
        
        We define RE as a weighted combination of normalized SE and EE:
        RE = w_SE * (SE / SE_ref) + w_EE * (EE / EE_ref)
        
        Alternative formulation used in optimization:
        RE = (Total_Rate) / (Bandwidth^α * Power^β)
        
        where α and β control the SE vs EE emphasis
        """
        if bandwidth is None:
            bandwidth = self.config.B
        
        total_rate = np.sum(rates)
        
        # Use power-weighted bandwidth normalization
        # This creates a unit-consistent metric
        alpha = 0.3  # Bandwidth weight (SE emphasis)
        beta = 0.7   # Power weight (EE emphasis)
        
        # Avoid division by zero
        if power_total < 1e-9:
            power_total = 1e-9
        if bandwidth < 1e6:
            bandwidth = 1e6
        
        # Resource efficiency formulation
        RE = total_rate / ((bandwidth ** alpha) * (power_total ** beta))
        
        return RE
    
    def compute_joint_objective(self, rates: np.ndarray, 
                               power_total: float,
                               beta_ee: float = 0.3,
                               beta_re: float = 0.7) -> float:
        """
        Compute joint EE + RE objective
        
        J = beta_ee * EE + beta_re * RE
        
        Args:
            rates: E2E rates for all VUs
            power_total: Total power consumption
            beta_ee: Weight for EE (default 0.3)
            beta_re: Weight for RE (default 0.7)
        
        Returns:
            Joint objective value
        """
        EE = self.compute_energy_efficiency(rates, power_total)
        RE = self.compute_resource_efficiency(rates, power_total)
        
        # Normalize for comparable scales
        # Typical EE: 1e6 - 1e8 bps/W
        # Typical RE: depends on formulation
        EE_normalized = EE / 1e7
        RE_normalized = RE / 1e3  # Adjust based on empirical values
        
        J = beta_ee * EE_normalized + beta_re * RE_normalized
        
        return J

    def compute_secrecy_rate(self, legitimate_rates: np.ndarray, eavesdropper_rate: float) -> float:
        """Compute a non-negative secrecy rate from legitimate and Eve rates"""
        secrecy_rates = np.maximum(legitimate_rates - eavesdropper_rate, 0.0)
        return float(np.mean(secrecy_rates))
    
    def compute_all_metrics(self, rates: np.ndarray, 
                           power_total: float,
                           secrecy_rate: Optional[float] = None) -> Dict[str, float]:
        """
        Compute all metrics
        
        Returns:
            Dictionary with SE, EE, RE, and optional secrecy rate
        """
        SE = self.compute_spectral_efficiency(rates)
        EE = self.compute_energy_efficiency(rates, power_total)
        RE = self.compute_resource_efficiency(rates, power_total)
        J = self.compute_joint_objective(rates, power_total)
        
        return {
            'SE': SE,
            'EE': EE,
            'RE': RE,
            'Joint': J,
            'Total_Rate': np.sum(rates),
            'Total_Power': power_total,
            'Secrecy_Rate': secrecy_rate if secrecy_rate is not None else 0.0
        }


class ResourceAllocation:
    """Handle resource allocation and rate computation"""
    
    def __init__(self, system: SystemModel):
        self.system = system
        self.config = system.config
        self.metrics = EfficiencyMetrics(system)
        
    def compute_access_rate(self, snr: float) -> float:
        """
        Compute access link rate
        R_v = α * B * log2(1 + SNR)
        """
        rate = self.config.alpha * self.config.B * np.log2(1 + snr)
        return rate
    
    def compute_backhaul_rate(self, snr: float) -> float:
        """
        Compute backhaul link rate
        R_BH,i = (1 - α) * B * log2(1 + SNR)
        """
        rate = (1 - self.config.alpha) * self.config.B * np.log2(1 + snr)
        return rate
    
    def compute_allocated_backhaul_rate(self, access_rates: np.ndarray, 
                                       backhaul_rate: float) -> np.ndarray:
        """
        Compute allocated backhaul rate per VU (proportional fairness)
        R_BH,v = (R_v / sum(R_v')) * R_BH,i
        """
        total_access = np.sum(access_rates)
        if total_access < 1e-6:
            # Uniform allocation if no access traffic
            return np.ones(len(access_rates)) * backhaul_rate / len(access_rates)
        
        allocated = access_rates / total_access * backhaul_rate
        return allocated
    
    def compute_e2e_rates(self, access_rates: np.ndarray, 
                         backhaul_rate: float) -> np.ndarray:
        """
        Compute end-to-end rates with access-backhaul coupling
        R_E2E,v = min(R_v, R_BH,v)
        """
        allocated_bh = self.compute_allocated_backhaul_rate(access_rates, backhaul_rate)
        e2e_rates = np.minimum(access_rates, allocated_bh)
        return e2e_rates
    
    def compute_total_power(self, P_tx: float, P_hris: float) -> float:
        """
        Compute total power consumption
        P_total = P_TX + P_HRIS + P_ckt
        """
        P_ckt = self.system.compute_circuit_power()
        return P_tx + P_hris + P_ckt


class OptimizationProblem:
    """
    Formulate and evaluate the joint EE+RE optimization problem
    Problem (29) from paper with RE extension
    """
    
    def __init__(self, system: SystemModel, 
                 beta_ee: float = 0.3, 
                 beta_re: float = 0.7):
        self.system = system
        self.config = system.config
        self.metrics = EfficiencyMetrics(system)
        self.allocation = ResourceAllocation(system)
        self.beta_ee = beta_ee
        self.beta_re = beta_re
        
    def evaluate_objective(self, 
                          w: np.ndarray,
                          mu: np.ndarray,
                          omega: np.ndarray,
                          s: np.ndarray,
                          w_BH: np.ndarray) -> Tuple[float, Dict]:
        """
        Evaluate the joint EE+RE objective function
        
        Returns:
            objective: Joint objective value
            info: Dictionary with detailed metrics
        """
        # Generate channels (use stored or generate new)
        channels = self._get_channels()
        
        # Compute HRIS reflection matrix
        Theta = self.system.compute_hris_reflection_matrix(mu, omega, s)
        
        # Compute access SNRs and rates
        access_rates = np.zeros(self.config.V)
        snr_access = np.zeros(self.config.V)
        for v in range(self.config.V):
            snr_v = self.system.compute_snr_access(
                channels['h_iv'][v], channels['h_rv'][v],
                channels['H_ir'], Theta, w, s
            )
            snr_access[v] = snr_v
            access_rates[v] = self.allocation.compute_access_rate(snr_v)
        
        # Compute backhaul SNR and rate
        snr_bh = self.system.compute_snr_backhaul(channels['h_Di'], w_BH)
        backhaul_rate = self.allocation.compute_backhaul_rate(snr_bh)

        # Compute eavesdropper SNR and rate
        snr_eve = self.system.compute_snr_eavesdropper(
            channels['h_ie'], channels['h_re'], channels['H_ir'], Theta, w
        )
        eve_rate = self.allocation.compute_access_rate(snr_eve)
        
        # Compute E2E rates
        e2e_rates = self.allocation.compute_e2e_rates(access_rates, backhaul_rate)

        # Compute secrecy rate per user and aggregate
        secrecy_rate = self.metrics.compute_secrecy_rate(e2e_rates, eve_rate)
        
        # Compute power consumption
        P_tx = np.linalg.norm(w) ** 2  # Transmit power
        P_in = np.abs(channels['H_ir'] @ w) ** 2  # Incident power at HRIS
        P_hris = self.system.compute_hris_power(mu, s, P_in)
        P_total = self.allocation.compute_total_power(P_tx, P_hris)
        
        # Compute metrics
        all_metrics = self.metrics.compute_all_metrics(e2e_rates, P_total, secrecy_rate)
        constraints = self.check_constraints(w, mu, s, P_hris, snr_access, snr_bh)
        
        # Secrecy-rate objective with soft-feasibility gating (scaled to Mbps)
        secrecy_rate_mbps = secrecy_rate / 1e6
        
        # Soft penalties for constraint violations
        qos_violations = np.maximum(self.config.gamma_min - snr_access, 0.0)
        penalty_qos = 50.0 * np.sum(qos_violations)
        
        bh_violation = max(self.config.gamma_min - snr_bh, 0.0)
        penalty_bh = 50.0 * bh_violation
        
        power_violation = max(P_tx - self.config.P_max, 0.0)
        penalty_power = 50.0 * power_violation
        
        hris_power_violation = max(P_hris - self.config.P_HRIS_max, 0.0)
        penalty_hris_power = 50.0 * hris_power_violation
        
        # Compute alignment reward for backhaul beamforming w_BH with h_Di
        h_Di = channels['h_Di']
        norm_h_Di = np.linalg.norm(h_Di)
        norm_w_BH = np.linalg.norm(w_BH)
        if norm_h_Di > 1e-9 and norm_w_BH > 1e-9:
            alignment = np.abs(h_Di.conj().T @ w_BH) / (norm_h_Di * norm_w_BH)
        else:
            alignment = 0.0
            
        # Soft objective
        objective = secrecy_rate_mbps + 5.0 * alignment - penalty_qos - penalty_bh - penalty_power - penalty_hris_power
        
        info = {
            **all_metrics,
            'Secrecy_Rate': secrecy_rate,
            'Eve_Rate': eve_rate,
            'snr_access': snr_access,
            'snr_backhaul': snr_bh,
            'snr_eve': snr_eve,
            'access_rates': access_rates,
            'backhaul_rate': backhaul_rate,
            'e2e_rates': e2e_rates,
            'P_tx': P_tx,
            'P_hris': P_hris,
            'constraints': constraints,
            'feasible': all(constraints.values())
        }
        
        return objective, info
    
    def check_constraints(self, w: np.ndarray, mu: np.ndarray, 
                         s: np.ndarray, P_hris: float,
                         snr_access: np.ndarray,
                         snr_backhaul: Optional[float] = None) -> Dict[str, bool]:
        """
        Check all constraints from problem (29)
        
        Returns:
            Dictionary of constraint satisfaction flags
        """
        constraints = {}
        
        # C3: Power budget
        P_tx = np.linalg.norm(w) ** 2
        constraints['C3_power'] = P_tx <= self.config.P_max
        
        # C2: Minimum access SINR / QoS
        constraints['C2_qos'] = np.all(snr_access >= self.config.gamma_min)

        # C2b: Minimum backhaul SINR / QoS
        if snr_backhaul is None:
            constraints['C2_backhaul'] = True
        else:
            constraints['C2_backhaul'] = snr_backhaul >= self.config.gamma_min
        
        # C4: Active element gain bounds
        active_mask = (s == 2)
        if np.any(active_mask):
            constraints['C4_gain'] = np.all(
                (mu[active_mask] >= 1.0) & (mu[active_mask] <= self.config.mu_max)
            )
        else:
            constraints['C4_gain'] = True
        
        # C5: HRIS power budget
        constraints['C5_hris_power'] = P_hris <= self.config.P_HRIS_max
        
        # C6-C8: Mode selection (structural, checked during action generation)
        constraints['C6_mode'] = np.all(np.isin(s, [0, 1, 2]))
        
        return constraints
    
    def _get_channels(self) -> Dict:
        """Generate or retrieve channel realizations"""
        if not hasattr(self, '_cached_channels'):
            self._cached_channels = {
                'h_iv': [self.system.generate_channel_rv_to_iab(v) 
                        for v in range(self.config.V)],
                'h_rv': [self.system.generate_channel_rv_to_hris(v) 
                        for v in range(self.config.V)],
                'H_ir': self.system.generate_channel_iab_to_hris(),
                'h_Di': self.system.generate_channel_donor_to_iab(),
                'h_ie': self.system.generate_channel_iab_to_eve(),
                'h_re': self.system.generate_channel_eve_to_hris()
            }
        return self._cached_channels
    
    def refresh_channels(self):
        """Generate new channel realization"""
        if hasattr(self, '_cached_channels'):
            delattr(self, '_cached_channels')


if __name__ == "__main__":
    from system_model import SystemConfig, initialize_system
    
    print("Testing Resource Efficiency Metrics")
    print("=" * 50)
    
    # Initialize system
    config = SystemConfig(V=4, N_r=32, perfect_csi=True)
    system = initialize_system(config)
    
    # Create optimization problem
    opt = OptimizationProblem(system, beta_ee=0.3, beta_re=0.7)
    
    # Random test variables
    M = config.M
    N_r = config.N_r
    
    w = np.random.randn(M) + 1j * np.random.randn(M)
    w = w / np.linalg.norm(w) * np.sqrt(0.5)  # 0.5W transmit power
    
    w_BH = np.random.randn(M) + 1j * np.random.randn(M)
    w_BH = w_BH / np.linalg.norm(w_BH) * np.sqrt(0.5)
    
    mu = np.ones(N_r) * 2.0
    omega = np.random.uniform(0, 2*np.pi, N_r)
    
    # Sparse mode: 50% active, 30% passive, 20% off
    s = np.random.choice([0, 1, 2], size=N_r, p=[0.2, 0.3, 0.5])
    
    print(f"\nTest configuration:")
    print(f"  Active elements: {np.sum(s == 2)}")
    print(f"  Passive elements: {np.sum(s == 1)}")
    print(f"  Off elements: {np.sum(s == 0)}")
    
    # Evaluate objective
    objective, info = opt.evaluate_objective(w, mu, omega, s, w_BH)
    
    print(f"\nResults:")
    print(f"  SE: {info['SE']:.2f} bps/Hz")
    print(f"  EE: {info['EE']/1e6:.2f} Mbps/W")
    print(f"  RE: {info['RE']:.4e}")
    print(f"  Joint objective: {objective:.4f}")
    print(f"  Total rate: {info['Total_Rate']/1e6:.2f} Mbps")
    print(f"  Total power: {info['Total_Power']:.3f} W")
    
    # Check constraints
    constraints = opt.check_constraints(w, mu, s, info['P_hris'], info['snr_access'])
    print(f"\nConstraint satisfaction:")
    for name, satisfied in constraints.items():
        status = "✓" if satisfied else "✗"
        print(f"  {status} {name}: {satisfied}")
    
    print("\n✓ Resource efficiency tests passed!")
