import numpy as np
from scipy.io import wavfile

class AcousticModel():
    def __init__(self, sample_rate=44100, P_sub=800, rho=1.2, L=0.014, Cd=0.7):
        """
        Initializes the physical constants and formants for the 'Ah' vowel.
        Static coefficients have been removed to allow for dynamic biological drift.
        """
        self.sample_rate = sample_rate
        self.P_sub = P_sub
        self.c = Cd * L * np.sqrt(2 / rho)
        self.dt = 1.0 / sample_rate
        
        self.frequencies = [730, 1090, 2440, 3500]
        self.bandwidths = [80, 90, 100, 120]
        
        # Calculate static Damping (R) as bandwidths remain relatively constant
        self.R_coeffs = [np.exp(-np.pi * bw * self.dt) for bw in self.bandwidths]

    def calculate_orifice_flow(self, x_array):
        """
        Translates glottal space into airflow, adding tremor and aspiration noise.
        """
        x_clipped = np.clip(x_array, 0, None)
        t = np.arange(len(x_array)) * self.dt
        
        # 1. Neuromuscular Tremor: 5 Hz wobble with +/- 5% amplitude variance
        P_sub_dynamic = self.P_sub * (1 + 0.05 * np.sin(2 * np.pi * 5.0 * t))
        
        # Clean Aerodynamic Flow
        Ug_clean = self.c * x_clipped * np.sqrt(P_sub_dynamic)
        
        # 2. Aspiration Noise: 5% Gaussian noise scaled by glottal gap width
        # This creates realistic "chuffing" that peaks when the folds are open
        max_flow = np.max(Ug_clean) if np.max(Ug_clean) > 0 else 1.0
        noise = np.random.normal(0, 1, len(x_array))
        gap_modulation = x_clipped / (np.max(x_clipped) + 1e-9) # Normalize gap 0 to 1
        
        Ug_noisy = Ug_clean + (noise * 0.05 * max_flow * gap_modulation)
        
        return Ug_noisy

    def apply_vocal_tract_cascade(self, Ug_array):
        """
        Passes flow through F1-F4 with dynamic frequency drift to simulate micro-movements.
        """
        current_signal = np.copy(Ug_array)
        t = np.arange(len(Ug_array)) * self.dt
        
        for i in range(4):
            R = self.R_coeffs[i]
            base_f = self.frequencies[i]
            a2 = R**2
            
            # 3. Vocal Tract Drift: +/- 1.5% frequency drift at ~2 Hz
            random_phase = np.random.uniform(0, 2 * np.pi)
            f_drift = base_f * (1 + 0.015 * np.sin(2 * np.pi * 2.0 * t + random_phase))
            
            # Calculate dynamic a1 coefficient for every individual sample
            theta_array = 2 * np.pi * f_drift * self.dt
            a1_array = 2 * R * np.cos(theta_array)
            
            y = np.zeros_like(current_signal)
            
            # Difference Equation Loop
            for n in range(2, len(current_signal)):
                y[n] = current_signal[n] + (a1_array[n] * y[n-1]) - (a2 * y[n-2])
                
            current_signal = y
            
        return current_signal

    def calculate_radiation(self, vowel_current):
        """
        Converts volumetric flow into radiated sound pressure and applies an envelope.
        """
        P_sound = np.diff(vowel_current)
        P_sound = np.insert(P_sound, 0, 0)
        
        # 4. Biological Envelope: 50ms Attack, 100ms Release
        attack_samples = int(0.05 * self.sample_rate)
        release_samples = int(0.10 * self.sample_rate)
        total_samples = len(P_sound)
        
        envelope = np.ones(total_samples)
        if total_samples > attack_samples + release_samples:
            envelope[:attack_samples] = np.linspace(0, 1, attack_samples)
            envelope[-release_samples:] = np.linspace(1, 0, release_samples)
            
        return P_sound * envelope 

    def generate_audio_features(self, x_array):
        """
        The master pipeline function.
        """
        Ug = self.calculate_orifice_flow(x_array)
        vowel_current = self.apply_vocal_tract_cascade(Ug)
        audio_wave = self.calculate_radiation(vowel_current)
        return audio_wave

    def save_to_wav(self, filename, audio_array, sample_rate=44100):
        """
        Normalizes and saves the P_sound array as a playable 16-bit .wav file.
        """
        max_amplitude = np.max(np.abs(audio_array))
        if max_amplitude == 0:
            print(f"Warning: {filename} contains only silence. Saving anyway.")
            normalized_audio = np.int16(audio_array)
        else:
            normalized_audio = audio_array / max_amplitude
            normalized_audio = np.int16(normalized_audio * 32767)
        
        wavfile.write(filename, sample_rate, normalized_audio)
        print(f"Successfully saved: {filename}")