'''
Merges VF files into a single file to generate an acoustic .wav dataset to train the ML model.
Each .wav has a corresponding .json file with the parameters used to generate it.
'''
import os
import json
import random
import shutil
import numpy as np

# Import the classes from your other files
from VF_Physics_Model import VocalFoldModel
from VF_Acoustic_Model import AcousticModel

# NEW: Added kc as an argument
def simulate_vocal_fold_gap(k1, k2, b1, b2, kc, duration=0.5, sample_rate=44100):
    """
    Runs the mechanical physics simulation for a given duration.
    Returns the glottal gap array x(t) sampled at exactly 44100 Hz.
    """
    dt = 1.0 / sample_rate
    steps = int(duration * sample_rate)
    
    RHO_AIR = 1.2  
    P_LUNG  = 800  
    VF_LENGTH = 0.014 
    U_FLOW = 0.0002 
    
    # NEW: Passing the dynamic kc into the physics model
    vf = VocalFoldModel(
        m1=0.00015, m2=0.00005,   
        k1=k1,      k2=k2,        
        b1=b1,      b2=b2,     
        kc=kc,                    
        x0_1=0.0005, x0_2=0.0005  
    )
    
    # Initialize State Array: [x1, x2, v1, v2]
    state = np.array([vf.x0_1, vf.x0_2, 0.0, 0.0])
    
    x_array = np.zeros(steps)
    
    for i in range(steps):
        # Extract current effective glottal gap for the acoustic model
        x_effective = max((state[0] + state[1]) / 2.0, 0)
        x_array[i] = 2 * x_effective
        
        # Advance the physics by one RK4 step
        state = vf.rk4_step(state, dt, P_LUNG, RHO_AIR, VF_LENGTH, U_FLOW)

    return x_array

def generate_dataset(num_samples=1000, output_dir="ml_dataset"):
    """
    Master loop to generate the ML dataset. Clears the folder if it exists.
    """
    # Create or Clear the output directory
    if os.path.exists(output_dir):
        print(f"Clearing existing files in '{output_dir}'...")
        for filename in os.listdir(output_dir):
            file_path = os.path.join(output_dir, filename)
            try:
                if os.path.isfile(file_path):
                    os.unlink(file_path)
            except Exception as e:
                print(f"Failed to delete {file_path}. Reason: {e}")
    else:
        os.makedirs(output_dir)
        
    print(f"Starting generation of {num_samples} samples into '{output_dir}'...")
    
    acoustic_model = AcousticModel(sample_rate=44100, P_sub=800)
    
    # NEW: Added base_kc to the healthy baseline
    base_k1, base_k2, base_kc = 40.0, 10.0, 20.0
    base_b1, base_b2 = 0.005, 0.002
    
    for i in range(num_samples):
        # INDEPENDENT VARIANCE: Decoupling the physical parameters
        q_k1 = random.uniform(0.5, 1.0)
        q_k2 = random.uniform(0.5, 1.0)
        q_kc = random.uniform(0.5, 1.0)
        q_b1 = random.uniform(0.5, 1.0)
        q_b2 = random.uniform(0.5, 1.0)
        
        k1, k2, kc = base_k1 * q_k1, base_k2 * q_k2, base_kc * q_kc
        b1, b2 = base_b1 * q_b1, base_b2 * q_b2
        
        # Diagnosis based on average structural integrity
        avg_q = (q_k1 + q_k2 + q_kc + q_b1 + q_b2) / 5.0
        health_status = "Healthy" if avg_q >= 0.8 else "Weak"
        
        x_array = simulate_vocal_fold_gap(k1, k2, b1, b2, kc, duration=0.5) 
        P_sound = acoustic_model.generate_audio_features(x_array)
        
        file_prefix = f"patient_{i:04d}"
        wav_filename = os.path.join(output_dir, f"{file_prefix}.wav")
        json_filename = os.path.join(output_dir, f"{file_prefix}.json")
        
        acoustic_model.save_to_wav(wav_filename, P_sound, sample_rate=44100)
        
        metadata = {
            "id": i,
            "average_Q": round(avg_q, 4),
            "parameters": {
                "k1": round(k1, 4), "k2": round(k2, 4), "kc": round(kc, 4),
                "b1": round(b1, 5), "b2": round(b2, 5)
            },
            "diagnosis": health_status
        }
        
        with open(json_filename, 'w') as json_file:
            json.dump(metadata, json_file, indent=4)
            
        if i % 50 == 0 and i > 0:
            print(f"Generated {i}/{num_samples} files...")

    print(f"Dataset generation complete! Files saved to ./{output_dir}/")

if __name__ == "__main__":
    # Generate Training Data (80% of data)
    generate_dataset(num_samples=800, output_dir="ml_dataset")
    
    # Generate Testing Data (20% of data)
    generate_dataset(num_samples=200, output_dir="test_dataset")