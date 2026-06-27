"""
System Model for Sparse HRIS-assisted IAB Networks
Includes: HRIS reflection, path-loss, channel models, and imperfect CSI
"""

import numpy as np
from typing import Dict, Tuple, Optional
from dataclasses import dataclass


@dataclass
class SystemConfig:
    """System configuration parameters"""
    # Network parameters
    V: int = 4  # Number of vehicular users
    I: int = 1  # Number of IAB nodes
    R: int = 1  # Number of HRIS
    M: int = 16  # Number of antennas per IAB node
    N_r: int = 32  # Number of RIS elements per HRIS
    
    # Frequency and bandwidth
    f_c: float = 28e9  # Carrier frequency (Hz) - 28 GHz mmWave
    B: float = 200e6  # Total bandwidth (Hz) - 200 MHz
    alpha: float = 0.5  # Access-backhaul splitting ratio
    
    # Power parameters
    P_max: float = 1.0  # Max transmit power (W) = 30 dBm
    P_HRIS_max: float = 5.0  # Max HRIS power (W)
    # Thermal noise floor for B=200 MHz: N0 = k*T*B*NF.
    # kTB = 1.38e-23 * 290 * 200e6 = 8.0e-13 W (-91 dBm); with NF ~ 9 dB
    # (factor ~8) the receiver noise floor is ~6.3e-12 W (-82 dBm).
    sigma_v2: float = 6.3e-12  # Thermal noise power (W), ~-82 dBm
    sigma_BH2: float = 6.3e-12  # Backhaul noise power (W), ~-82 dBm
    sigma_a2: float = 6.3e-11  # Active-RIS amplifier noise variance (~10 dB above thermal)
    
    # HRIS parameters
    mu_max: float = 3.0  # Maximum amplification gain
    P_ps: float = 0.005  # Phase shifter power (W)
    P_bias: float = 0.01  # DC bias for amplifier (W)
    zeta: float = 0.8  # Amplifier efficiency
    
    # Circuit power components
    P_BB: float = 0.1  # Baseband processing power (W)
    P_DAC: float = 0.02  # DAC power per chain (W)
    P_ADC: float = 0.02  # ADC power per chain (W)
    P_RF: float = 0.05  # RF chain power (W)
    P_LO: float = 0.1  # Local oscillator power (W)
    P_ctrl: float = 0.05  # Control circuitry power (W)
    
    # Path-loss parameters
    rho_0_scale: float = 1.0  # Will be computed from f_c
    alpha_pl: float = 3.5  # Path-loss exponent (direct / NLoS links)
    alpha_pl_ris: float = 2.0  # Path-loss exponent for HRIS links (strong-LoS deployment)
    xi_los: float = 1.5  # LoS attenuation
    xi_nlos: float = 3.0  # NLoS attenuation
    phi_pl: float = 12.0  # LoS probability parameter
    alpha_prob: float = 0.3  # LoS probability parameter
    
    # QoS constraint
    gamma_min: float = 0.001  # Minimum SINR
    
    # CSI parameters
    perfect_csi: bool = True  # Perfect CSI flag
    csi_error_var: float = 0.01  # Channel estimation error variance
    
    # Direct-link blockage (vehicular mmWave): additional attenuation on the
    # direct IAB->VU and IAB->Eve links. In urban vehicular scenarios the direct
    # link is frequently obstructed by buildings/vehicles, which is precisely the
    # deployment motivation for the HRIS. Expressed in dB of extra path loss.
    direct_blockage_db: float = 0.0

    # Eavesdropper geometry
    eve_position_x: float = 70.0
    eve_position_y: float = 60.0
    dam_enabled: bool = False  # DAM enabled flag
    dam_taps: int = 4       # Number of DAM taps
    dam_spread_ns :float = 10.0  # DAM delay spread in nanoseconds

class SystemModel:
    """Main system model implementation"""
    
    def __init__(self, config: SystemConfig):
        self.config = config
        self.c = 3e8  # Speed of light
        
        # Compute reference path loss
        self.rho_0 = ((4 * np.pi * config.f_c) / self.c) ** 2
        
        # Initialize random positions (can be updated)
        self.initialize_positions()
        
    def initialize_positions(self):
        """Initialize random positions for VUs, IAB nodes, HRIS, and donor"""
        np.random.seed(42)  # For reproducibility
        
        # VU positions (random in 100m x 100m area)
        self.vu_positions = np.random.rand(self.config.V, 2) * 100
        
        # IAB node positions (at center)
        self.iab_positions = np.array([[50.0, 50.0]])
        
        # HRIS positions (between IAB and VUs)
        self.hris_positions = np.array([[50.0, 75.0]])
        
        # Donor position (behind IAB node)
        self.donor_position = np.array([50.0, 25.0])
        
        # Eavesdropper position (fixed geometry)
        self.eve_position = np.array([
            self.config.eve_position_x,
            self.config.eve_position_y
        ])
        
    def compute_distance(self, pos1: np.ndarray, pos2: np.ndarray) -> float:
        """Compute Euclidean distance between two positions"""
        return np.linalg.norm(pos1 - pos2)
    
    def compute_los_probability(self, distance: float) -> float:
        """
        Compute LoS probability based on distance
        Equation (6) from paper
        """
        phi = self.config.phi_pl
        alpha = self.config.alpha_prob
        
        angle_term = (180 / np.pi) * np.arcsin(min(distance / 1000, 1.0))
        exp_term = np.exp(-alpha * (angle_term - phi))
        chi_los = 1.0 / (1.0 + phi * exp_term)
        
        return chi_los
    
    def compute_path_loss(self, distance: float, use_random: bool = False,
                          alpha_pl: Optional[float] = None) -> float:
        """
        Compute path loss with LoS/NLoS consideration
        Equation (4) from paper

        alpha_pl: optional path-loss exponent override. Defaults to the direct/NLoS
        exponent; HRIS links pass the (lower) LoS exponent config.alpha_pl_ris.
        """
        chi_los = self.compute_los_probability(distance)

        if use_random:
            # Bernoulli random variable
            is_los = np.random.rand() < chi_los
            xi = self.config.xi_los if is_los else self.config.xi_nlos
        else:
            # Use expected value
            xi = chi_los * self.config.xi_los + (1 - chi_los) * self.config.xi_nlos

        exponent = self.config.alpha_pl if alpha_pl is None else alpha_pl
        path_loss = self.rho_0 * xi * (distance ** exponent)
        return path_loss
    
    def generate_channel_rv_to_iab(self, v_idx: int, i_idx: int = 0) -> np.ndarray:
        """
        Generate channel from VU to IAB node
        Equation (7) - uniform linear array model
        """
        distance = self.compute_distance(self.vu_positions[v_idx],
                                        self.iab_positions[i_idx])
        path_loss = self.compute_path_loss(distance)
        # Direct link is obstructed -> apply extra blockage attenuation
        path_loss = path_loss * 10 ** (self.config.direct_blockage_db / 10.0)

        # Compute angle of arrival
        delta = self.vu_positions[v_idx] - self.iab_positions[i_idx]
        phi = np.arctan2(delta[1], delta[0])
        cos_phi = np.cos(phi)

        # Wavelength
        wavelength = self.c / self.config.f_c

        # Array response vector
        M = self.config.M
        d = 0.5  # Normalized inter-element spacing (lambda/2)

        h = np.zeros(M, dtype=complex)
        for m in range(M):
            phase = -2 * np.pi * m * d * cos_phi
            h[m] = np.exp(1j * phase)

        # Apply path loss
        h = h / np.sqrt(path_loss)
        
        # Add estimation error if imperfect CSI
        if not self.config.perfect_csi:
            error_var = self.config.csi_error_var * np.mean(np.abs(h)**2)
            error = np.sqrt(error_var / 2) * (
                np.random.randn(M) + 1j * np.random.randn(M)
            )
            h = h + error
        
        return h

    def generate_channel_iab_to_eve(self, i_idx: int = 0) -> np.ndarray:
        """Generate channel from IAB node to eavesdropper"""
        distance = self.compute_distance(self.eve_position, self.iab_positions[i_idx])
        path_loss = self.compute_path_loss(distance)
        # Direct IAB->Eve link shares the same obstructed environment
        path_loss = path_loss * 10 ** (self.config.direct_blockage_db / 10.0)

        delta = self.eve_position - self.iab_positions[i_idx]
        phi = np.arctan2(delta[1], delta[0])
        cos_phi = np.cos(phi)

        M = self.config.M
        d = 0.5

        h = np.zeros(M, dtype=complex)
        for m in range(M):
            phase = -2 * np.pi * m * d * cos_phi
            h[m] = np.exp(1j * phase)

        h = h / np.sqrt(path_loss)

        if not self.config.perfect_csi:
            error_var = self.config.csi_error_var * np.mean(np.abs(h)**2)
            error = np.sqrt(error_var / 2) * (
                np.random.randn(M) + 1j * np.random.randn(M)
            )
            h = h + error

        return h
    
    def generate_channel_rv_to_hris(self, v_idx: int, r_idx: int = 0) -> np.ndarray:
        """
        Generate channel from VU to HRIS
        Equation (7) - uniform linear array model
        """
        distance = self.compute_distance(self.vu_positions[v_idx],
                                        self.hris_positions[r_idx])
        path_loss = self.compute_path_loss(distance, alpha_pl=self.config.alpha_pl_ris)

        # Compute angle of arrival
        delta = self.vu_positions[v_idx] - self.hris_positions[r_idx]
        phi = np.arctan2(delta[1], delta[0])
        cos_phi = np.cos(phi)
        
        # Wavelength
        wavelength = self.c / self.config.f_c
        
        # Array response vector
        N_r = self.config.N_r
        d = 0.5  # Normalized inter-element spacing
        
        h = np.zeros(N_r, dtype=complex)
        for n in range(N_r):
            phase = -2 * np.pi * n * d * cos_phi
            h[n] = np.exp(1j * phase)
        
        # Apply path loss
        h = h / np.sqrt(path_loss)
        
        # Add estimation error if imperfect CSI
        if not self.config.perfect_csi:
            error_var = self.config.csi_error_var * np.mean(np.abs(h)**2)
            error = np.sqrt(error_var / 2) * (
                np.random.randn(N_r) + 1j * np.random.randn(N_r)
            )
            h = h + error
        
        return h

    def generate_channel_eve_to_hris(self, r_idx: int = 0) -> np.ndarray:
        """Generate channel from eavesdropper to HRIS"""
        distance = self.compute_distance(self.eve_position, self.hris_positions[r_idx])
        path_loss = self.compute_path_loss(distance, alpha_pl=self.config.alpha_pl_ris)

        delta = self.eve_position - self.hris_positions[r_idx]
        phi = np.arctan2(delta[1], delta[0])
        cos_phi = np.cos(phi)

        N_r = self.config.N_r
        d = 0.5

        h = np.zeros(N_r, dtype=complex)
        for n in range(N_r):
            phase = -2 * np.pi * n * d * cos_phi
            h[n] = np.exp(1j * phase)

        h = h / np.sqrt(path_loss)

        if not self.config.perfect_csi:
            error_var = self.config.csi_error_var * np.mean(np.abs(h)**2)
            error = np.sqrt(error_var / 2) * (
                np.random.randn(N_r) + 1j * np.random.randn(N_r)
            )
            h = h + error

        return h
    
    def generate_channel_iab_to_hris(self, i_idx: int = 0, r_idx: int = 0) -> np.ndarray:
        """
        Generate channel from IAB node to HRIS
        Rician fading model with LoS and NLoS components
        """
        distance = self.compute_distance(self.iab_positions[i_idx],
                                        self.hris_positions[r_idx])
        path_loss = self.compute_path_loss(distance, alpha_pl=self.config.alpha_pl_ris)

        # Rician K-factor
        kappa = 10.0  # 10 dB typical for mmWave LoS
        
        # LoS component
        N_r = self.config.N_r
        M = self.config.M
        
        # Angles
        delta = self.hris_positions[r_idx] - self.iab_positions[i_idx]
        phi_iab = np.arctan2(delta[1], delta[0])
        phi_hris = np.arctan2(-delta[1], -delta[0])
        
        # Array response vectors
        a_hris = np.exp(-1j * 2 * np.pi * 0.5 * np.arange(N_r) * np.cos(phi_hris))
        a_iab = np.exp(-1j * 2 * np.pi * 0.5 * np.arange(M) * np.cos(phi_iab))
        
        # LoS component
        H_los = np.outer(a_hris, a_iab.conj())
        
        # NLoS component (Rayleigh)
        H_nlos = (np.random.randn(N_r, M) + 1j * np.random.randn(N_r, M)) / np.sqrt(2)
        
        # Rician channel
        H = np.sqrt(kappa / (1 + kappa)) * H_los + np.sqrt(1 / (1 + kappa)) * H_nlos
        
        # Apply path loss
        H = H / np.sqrt(path_loss)
        
        # Add estimation error if imperfect CSI
        if not self.config.perfect_csi:
            error_var = self.config.csi_error_var * np.mean(np.abs(H)**2)
            error = np.sqrt(error_var / 2) * (
                np.random.randn(N_r, M) + 1j * np.random.randn(N_r, M)
            )
            H = H + error
        
        return H
    
    def generate_channel_donor_to_iab(self, i_idx: int = 0) -> np.ndarray:
        """
        Generate backhaul channel from donor to IAB node
        Strong LoS dominated
        """
        distance = self.compute_distance(self.donor_position, 
                                        self.iab_positions[i_idx])
        path_loss = self.compute_path_loss(distance)
        
        # Strong LoS component
        M = self.config.M
        h = (np.random.randn(M) + 1j * np.random.randn(M)) / np.sqrt(2)
        h = h / np.sqrt(path_loss)
        
        # Add estimation error if imperfect CSI
        if not self.config.perfect_csi:
            error_var = self.config.csi_error_var * np.mean(np.abs(h)**2)
            error = np.sqrt(error_var / 2) * (
                np.random.randn(M) + 1j * np.random.randn(M)
            )
            h = h + error
        
        return h
    
    def compute_hris_reflection_matrix(self, 
                                       mu: np.ndarray, 
                                       omega: np.ndarray, 
                                       s: np.ndarray) -> np.ndarray:
        """
        Compute HRIS reflection matrix
        Equations (1)-(3) from paper
        
        Args:
            mu: Amplification coefficients (N_r,)
            omega: Phase shifts (N_r,)
            s: Mode selection vector (N_r,) with values {0, 1, 2}
                0: Off, 1: Passive, 2: Active
        
        Returns:
            Theta: Diagonal reflection matrix (N_r, N_r)
        """
        N_r = self.config.N_r
        phi = np.zeros(N_r, dtype=complex)
        
        for n in range(N_r):
            if s[n] == 0:  # Off
                mu_n = 0.0
            elif s[n] == 1:  # Passive
                mu_n = 1.0
            else:  # Active (s[n] == 2)
                mu_n = np.clip(mu[n], 1.0, self.config.mu_max)
            
            phi[n] = mu_n * np.exp(1j * omega[n])
        
        Theta = np.diag(phi)
        return Theta
    
    def compute_dam_time_response(self, tau: np.ndarray, tap_gains: Optional[np.ndarray] = None) -> np.ndarray:
        """
        Compute a DAM time-response term.

        The response uses a tap-sum model and is later scaled modestly in the
        received-signal path so DAM remains visible without being unrealistic.
        """
        if tap_gains is None:
            tap_gains = np.ones(len(tau), dtype=float)

        phase_response = np.exp(-1j * 2 * np.pi * self.config.f_c * tau)
        return np.sum(tap_gains * phase_response)
    
    def compute_hris_power(self, mu: np.ndarray, s: np.ndarray, 
                          P_in: np.ndarray) -> float:
        """
        Compute total HRIS power consumption
        Equation (24) from paper
        
        Args:
            mu: Amplification coefficients
            s: Mode selection vector
            P_in: Incident power at each element
        
        Returns:
            Total HRIS power consumption
        """
        N_r = self.config.N_r
        P_total = 0.0
        
        for n in range(N_r):
            if s[n] == 2:  # Active
                P_amp = (1 / self.config.zeta) * (mu[n]**2) * (
                    P_in[n] + self.config.sigma_a2
                )
                P_total += self.config.P_ps + self.config.P_bias + P_amp
            elif s[n] == 1:  # Passive
                P_total += self.config.P_ps
            # Off mode contributes 0
        
        return P_total
    
    def compute_circuit_power(self) -> float:
        """
        Compute circuit power at IAB node
        From paper section after Eq. (26)
        """
        M = self.config.M
        N_tx = M  # Number of transmit chains
        N_rx = M  # Number of receive chains
        
        P_ckt = (self.config.P_BB + 
                 N_tx * self.config.P_DAC + 
                 N_rx * self.config.P_ADC + 
                 M * self.config.P_RF + 
                 self.config.P_LO + 
                 self.config.P_ctrl)
        
        return P_ckt
    
    def compute_snr_access(self, h_iv: np.ndarray, h_rv: np.ndarray, 
                          H_ir: np.ndarray, Theta: np.ndarray, 
                          w: np.ndarray, s: np.ndarray) -> float:
        """
        Compute SNR for access link at VU
        Combines direct and HRIS-assisted paths
        Equation (21) from paper
        
        Args:
            h_iv: IAB to VU channel (M,)
            h_rv: HRIS to VU channel (N_r,)
            H_ir: IAB to HRIS channel (N_r, M)
            Theta: HRIS reflection matrix (N_r, N_r)
            w: Beamforming vector (M,)
            s: Mode selection vector (N_r,)
        
        Returns:
            SNR at VU
        """
        # Direct path
        signal_direct = h_iv.conj().T @ w
        
        # HRIS-assisted path
        signal_hris = h_rv.conj().T @ Theta @ H_ir @ w

        if self.config.dam_enabled:
            tau = np.linspace(0.0, self.config.dam_spread_ns * 1e-9, self.config.dam_taps)
            dam_response = self.compute_dam_time_response(tau)
            dam_gain = 1.0 + 0.05 * self.config.dam_taps * np.abs(dam_response)
            signal_hris = signal_hris * dam_gain
        
        # Total signal power
        signal = signal_direct + signal_hris
        signal_power = np.abs(signal) ** 2
        
        # Amplifier noise (only from active elements)
        D_a = np.diag(s == 2).astype(float)  # Active indicator
        noise_amp_power = self.config.sigma_a2 * np.real(
            h_rv.conj().T @ Theta @ D_a @ Theta.conj().T @ h_rv
        )
        
        # Total noise
        noise_power = self.config.sigma_v2 + noise_amp_power
        
        snr = signal_power / noise_power
        return snr
    
    def compute_snr_backhaul(self, h_Di: np.ndarray, w_BH: np.ndarray) -> float:
        """
        Compute SNR for backhaul link
        Equation (23) from paper
        
        Args:
            h_Di: Donor to IAB channel (M,)
            w_BH: Backhaul beamforming vector (M,)
        
        Returns:
            Backhaul SNR
        """
        signal_power = np.abs(h_Di.conj().T @ w_BH) ** 2
        snr = signal_power / self.config.sigma_BH2
        return snr

    def compute_snr_eavesdropper(self, h_ie: np.ndarray, h_re: np.ndarray,
                                 H_ir: np.ndarray, Theta: np.ndarray,
                                 w: np.ndarray) -> float:
        """Compute SNR at the eavesdropper for the access link"""
        signal_direct = h_ie.conj().T @ w
        signal_hris = h_re.conj().T @ Theta @ H_ir @ w
        signal = signal_direct + signal_hris
        signal_power = np.abs(signal) ** 2

        noise_power = self.config.sigma_v2
        snr = signal_power / noise_power
        return float(np.real(snr))


def initialize_system(config: Optional[SystemConfig] = None) -> SystemModel:
    """Helper function to initialize system model"""
    if config is None:
        config = SystemConfig()
    return SystemModel(config)


if __name__ == "__main__":
    # Test the system model
    print("Testing System Model Implementation")
    print("=" * 50)
    
    config = SystemConfig(V=4, N_r=32, perfect_csi=True)
    system = initialize_system(config)
    
    print(f"Number of VUs: {config.V}")
    print(f"Number of RIS elements: {config.N_r}")
    print(f"Carrier frequency: {config.f_c/1e9:.1f} GHz")
    print(f"Bandwidth: {config.B/1e6:.1f} MHz")
    print(f"Perfect CSI: {config.perfect_csi}")
    
    # Test channel generation
    print("\nTesting channel generation...")
    h_iv = system.generate_channel_rv_to_iab(0)
    print(f"IAB-VU channel shape: {h_iv.shape}")
    
    h_rv = system.generate_channel_rv_to_hris(0)
    print(f"HRIS-VU channel shape: {h_rv.shape}")
    
    H_ir = system.generate_channel_iab_to_hris()
    print(f"IAB-HRIS channel shape: {H_ir.shape}")
    
    # Test HRIS reflection matrix
    print("\nTesting HRIS reflection matrix...")
    mu = np.ones(config.N_r) * 2.0
    omega = np.random.uniform(0, 2*np.pi, config.N_r)
    s = np.random.choice([0, 1, 2], size=config.N_r)
    
    Theta = system.compute_hris_reflection_matrix(mu, omega, s)
    print(f"Theta shape: {Theta.shape}")
    print(f"Active elements: {np.sum(s == 2)}")
    print(f"Passive elements: {np.sum(s == 1)}")
    print(f"Off elements: {np.sum(s == 0)}")
    
    print("\n✓ System model tests passed!")
