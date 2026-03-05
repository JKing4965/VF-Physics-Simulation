"""
Hybrid CNN-LSTM Deep Learning Pipeline for Vocal Fold Mechanics Diagnosis.

Architecture Logic & Structure:
-------------------------------
1. Data Loading, Feature Extraction & Scaling (VocalFoldDataset):
   - Ingests the raw .wav and .json files.
   - Produces TWO feature sets per sample:
       a) X_temporal (15, T): 13 MFCCs + F0 contour + RMS — fed to the CNN-LSTM.
       b) X_scalar   (5,):   Jitter, Shimmer, HNR, F0_std, F0_range — bypassed
          directly to the FC layer. These are source-level features that are
          insensitive to the fixed vocal tract filter and directly reflect
          the mechanical regularity of glottal oscillation.
   - Separate StandardScalers are fit on X_temporal, X_scalar, and Y.

2. Spatial Feature Extraction (1D CNN Block):
   - Scans the 13 MFCC channels to detect localized acoustic anomalies
     such as aspiration bursts tied to damping-related gap irregularities.

3. Temporal Tracking (LSTM Block):
   - Input = CNN output (64ch) + F0 contour + RMS (2ch), concatenated along
     the channel axis after downsampling F0/RMS to match the pooled time dim.
   - Tracks continuous, time-dependent variation: 5 Hz neuromuscular tremor
     (encodes spring stiffness) and amplitude modulation (encodes damping).
   - F0 is kept as a FULL TIME SERIES here, not collapsed to a mean, so the
     network can observe frequency trajectory rather than just average pitch.

4. Regression Mapping (Fully Connected Block):
   - Concatenates LSTM temporal summary with the 5 scalar source features.
   - Two FC layers map this combined representation to the 5 physical targets.

5. Training Mechanics (Early Stopping & LR Scheduler):
   - Early Stopping: Halts training if validation loss stalls for `patience`
     epochs, restoring the best weights seen.
   - LR Scheduler: ReduceLROnPlateau halves the learning rate on plateaus,
     allowing finer weight adjustments late in training.
"""

import os
import json
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader, random_split
import numpy as np
import librosa
import matplotlib.pyplot as plt
from sklearn.metrics import r2_score
from sklearn.preprocessing import StandardScaler
import copy

# ==========================================
# 0. VOICE QUALITY FEATURE EXTRACTION
# ==========================================

def extract_voice_quality_scalars(y, sr, f0, hop_length):
    """
    Computes five source-level scalar features that are diagnostic of glottal
    mechanics and are independent of the vocal tract spectral envelope.

    These features survive the fixed formant filter in the acoustic model
    because they measure *periodicity* and *amplitude regularity* of the
    source waveform, not spectral shape.

    Parameters
    ----------
    y          : np.ndarray  Raw audio waveform
    sr         : int         Sample rate
    f0         : np.ndarray  F0 contour (Hz), shape (T,), 0 for unvoiced frames
    hop_length : int         Hop size used for F0/RMS extraction

    Returns
    -------
    jitter   : Cycle-to-cycle fundamental period variation (dimensionless ratio).
               High jitter → irregular spring oscillation → sensitive to k1, k2, kc.
    shimmer  : Cycle-to-cycle amplitude variation (dimensionless ratio).
               High shimmer → irregular fold closure → sensitive to b1, b2.
    hnr      : Harmonics-to-Noise Ratio (dB).
               Lower HNR → more aperiodic source → correlates with damping loss.
    f0_std   : Standard deviation of voiced F0 frames (Hz).
               Captures tremor depth and spring-constant-driven frequency wobble.
    f0_range : Max - Min of voiced F0 frames (Hz).
               Captures total pitch excursion over the utterance.
    """
    voiced_mask = f0 > 0
    voiced_f0   = f0[voiced_mask]

    # --- F0 Statistics ---
    f0_std   = float(np.std(voiced_f0))   if len(voiced_f0) > 1 else 0.0
    f0_range = float(np.ptp(voiced_f0))   if len(voiced_f0) > 1 else 0.0

    # --- Jitter (Local): mean |ΔT| / mean T ---
    # Period T = 1/F0. Jitter quantifies cycle-to-cycle frequency instability.
    if len(voiced_f0) > 2:
        periods = 1.0 / voiced_f0
        jitter  = float(np.mean(np.abs(np.diff(periods))) / (np.mean(periods) + 1e-9))
    else:
        jitter = 0.0

    # --- Shimmer (Local): mean |ΔA| / mean A ---
    # Amplitude A proxied by RMS energy per frame.
    rms_frames  = librosa.feature.rms(y=y, hop_length=hop_length)[0]
    min_len     = min(len(voiced_mask), len(rms_frames))
    voiced_rms  = rms_frames[:min_len][voiced_mask[:min_len]]
    if len(voiced_rms) > 2 and np.mean(voiced_rms) > 0:
        shimmer = float(np.mean(np.abs(np.diff(voiced_rms))) / (np.mean(voiced_rms) + 1e-9))
    else:
        shimmer = 0.0

    # --- HNR via Autocorrelation ---
    # The ratio of harmonic to noise energy in the signal.
    # Computed from full-signal autocorrelation, peak in the pitch-period range.
    hnr = 0.0
    if len(y) > sr // 50:
        y_norm   = y / (np.max(np.abs(y)) + 1e-9)
        autocorr = np.correlate(y_norm, y_norm, mode='full')
        autocorr = autocorr[len(autocorr) // 2:]
        r0       = autocorr[0] + 1e-9
        autocorr = autocorr / r0

        min_lag = int(sr / 500)   # corresponds to 500 Hz (upper pitch bound)
        max_lag = int(sr / 50)    # corresponds to 50  Hz (lower pitch bound)

        if max_lag < len(autocorr) and min_lag < max_lag:
            peak = np.clip(np.max(autocorr[min_lag:max_lag]), 1e-9, 1.0 - 1e-9)
            hnr  = float(10.0 * np.log10(peak / (1.0 - peak)))

    return jitter, shimmer, hnr, f0_std, f0_range


# ==========================================
# 1. DATASET, FEATURE EXTRACTION & SCALING
# ==========================================

class VocalFoldDataset(Dataset):
    """
    Loads .wav/.json pairs and produces two tensors per sample:
      X_temporal : (15, T)  — 13 MFCCs + F0 contour + RMS (temporal, for CNN-LSTM)
      X_scalar   : (5,)     — Jitter, Shimmer, HNR, F0_std, F0_range (for FC bypass)
      Y          : (5,)     — k1, k2, b1, b2, kc
    """

    def __init__(self, directory, target_length=88,
                 x_temporal_scaler=None, x_scalar_scaler=None, y_scaler=None,
                 is_train=True):

        self.directory     = directory
        self.target_length = target_length
        self.samples       = []

        raw_X_temporal = []
        raw_X_scalar   = []
        raw_Y          = []

        print(f"Loading data from '{directory}'...")

        for filename in sorted(os.listdir(directory)):
            if not filename.endswith(".json"):
                continue
            json_path = os.path.join(directory, filename)
            wav_path  = json_path.replace(".json", ".wav")
            if not os.path.exists(wav_path):
                continue

            self.samples.append(json_path)

            # ---- Temporal Features ----
            y, sr      = librosa.load(wav_path, sr=None)
            hop_length = 256

            mfccs = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=13, hop_length=hop_length)

            # F0 kept as full contour — NOT collapsed to mean
            f0, _, _ = librosa.pyin(y, fmin=50, fmax=500, sr=sr, hop_length=hop_length)
            f0       = np.nan_to_num(f0).reshape(1, -1)

            rms = librosa.feature.rms(y=y, hop_length=hop_length)

            features = np.vstack([mfccs, f0, rms])   # (15, T)

            # Pad / truncate to fixed length
            if features.shape[1] > self.target_length:
                features = features[:, :self.target_length]
            else:
                pad = self.target_length - features.shape[1]
                features = np.pad(features, ((0, 0), (0, pad)), mode='constant')

            raw_X_temporal.append(features)

            # ---- Scalar Source Features ----
            f0_flat                              = f0.flatten()
            jitter, shimmer, hnr, f0_std, f0_rng = extract_voice_quality_scalars(
                y, sr, f0_flat, hop_length
            )
            raw_X_scalar.append([jitter, shimmer, hnr, f0_std, f0_rng])

            # ---- Targets ----
            with open(json_path, 'r') as f:
                data   = json.load(f)
                params = data['parameters']
                raw_Y.append([params['k1'], params['k2'], params['b1'],
                               params['b2'], params['kc']])

        raw_X_temporal = np.array(raw_X_temporal, dtype=np.float32)  # (N, 15, T)
        raw_X_scalar   = np.array(raw_X_scalar,   dtype=np.float32)  # (N, 5)
        raw_Y          = np.array(raw_Y,           dtype=np.float32)  # (N, 5)

        # ---- Scaling ----
        N, C, T = raw_X_temporal.shape

        if is_train:
            # Y scaler
            self.y_scaler = StandardScaler()
            Y_scaled = self.y_scaler.fit_transform(raw_Y)

            # Temporal scaler: flatten (N*T, C) → fit → restore
            self.x_temporal_scaler = StandardScaler()
            X_flat        = raw_X_temporal.transpose(0, 2, 1).reshape(-1, C)
            X_flat_scaled = self.x_temporal_scaler.fit_transform(X_flat)
            X_scaled      = X_flat_scaled.reshape(N, T, C).transpose(0, 2, 1)

            # Scalar scaler
            self.x_scalar_scaler = StandardScaler()
            S_scaled = self.x_scalar_scaler.fit_transform(raw_X_scalar)
        else:
            self.y_scaler          = y_scaler
            self.x_temporal_scaler = x_temporal_scaler
            self.x_scalar_scaler   = x_scalar_scaler

            Y_scaled      = self.y_scaler.transform(raw_Y)
            X_flat        = raw_X_temporal.transpose(0, 2, 1).reshape(-1, C)
            X_flat_scaled = self.x_temporal_scaler.transform(X_flat)
            X_scaled      = X_flat_scaled.reshape(N, T, C).transpose(0, 2, 1)
            S_scaled      = self.x_scalar_scaler.transform(raw_X_scalar)

        self.X_temporal_tensors = torch.tensor(X_scaled,  dtype=torch.float32)
        self.X_scalar_tensors   = torch.tensor(S_scaled,  dtype=torch.float32)
        self.Y_tensors          = torch.tensor(Y_scaled,  dtype=torch.float32)

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        return (self.X_temporal_tensors[idx],
                self.X_scalar_tensors[idx],
                self.Y_tensors[idx])


# ==========================================
# 2. HYBRID CNN-LSTM MODEL ARCHITECTURE
# ==========================================

class HybridCNNLSTM(nn.Module):
    """
    Two-pathway architecture:

    Pathway A — CNN-LSTM (temporal texture + periodicity trajectory):
      13 MFCCs → Conv1 → BN → Pool
                              ↓ concat along channel axis with F0+RMS (downsampled)
                          Conv2 → BN → LSTM → temporal_summary (128d)

    Pathway B — Scalar bypass (source quality metrics):
      [jitter, shimmer, HNR, F0_std, F0_range] ──────────────────────────┐
                                                                           ↓
                                          cat(temporal_summary, scalars) → FC → output
    """

    def __init__(self, num_mfcc=13, hidden_size=128, num_lstm_layers=2,
                 output_targets=5, num_scalar_features=5):
        super().__init__()

        # --- CNN Block (MFCC only) ---
        self.conv1 = nn.Conv1d(num_mfcc, 32, kernel_size=3, padding=1)
        self.bn1   = nn.BatchNorm1d(32)
        self.pool  = nn.MaxPool1d(kernel_size=2)

        self.conv2 = nn.Conv1d(32, 64, kernel_size=3, padding=1)
        self.bn2   = nn.BatchNorm1d(64)

        # --- LSTM Block ---
        # input_size = 64 (CNN) + 2 (F0 contour + RMS, downsampled to pooled length)
        self.lstm = nn.LSTM(
            input_size=64 + 2,
            hidden_size=hidden_size,
            num_layers=num_lstm_layers,
            batch_first=True,
            dropout=0.2
        )

        # --- FC Block ---
        # hidden_size + num_scalar_features
        self.fc1     = nn.Linear(hidden_size + num_scalar_features, 64)
        self.dropout = nn.Dropout(0.3)
        self.fc2     = nn.Linear(64, output_targets)

    def forward(self, x_temporal, x_scalar):
        """
        x_temporal : (B, 15, T)
        x_scalar   : (B, 5)
        """
        mfcc   = x_temporal[:, :13, :]   # (B, 13, T)
        f0_rms = x_temporal[:, 13:, :]   # (B, 2,  T)

        # CNN pathway on MFCCs
        c = self.pool(F.relu(self.bn1(self.conv1(mfcc))))  # (B, 32, T/2)
        c = F.relu(self.bn2(self.conv2(c)))                # (B, 64, T/2)

        # Downsample F0+RMS to match pooled time dimension so LSTM sees aligned info
        T_pooled   = c.shape[2]
        f0_rms_dn  = F.interpolate(f0_rms, size=T_pooled,
                                   mode='linear', align_corners=False)  # (B, 2, T/2)

        # Concatenate CNN features with F0+RMS along channel axis
        combined = torch.cat([c, f0_rms_dn], dim=1)   # (B, 66, T/2)
        combined = combined.permute(0, 2, 1)           # (B, T/2, 66)

        _, (h_n, _)      = self.lstm(combined)
        temporal_summary = h_n[-1]                     # (B, 128)

        # Concatenate with scalar source features
        out = torch.cat([temporal_summary, x_scalar], dim=1)  # (B, 133)
        out = self.dropout(F.relu(self.fc1(out)))
        predictions = self.fc2(out)

        return predictions


# ==========================================
# 3. TRAINING & EVALUATION PIPELINE
# ==========================================

class VocalFoldPyTorchPipeline:
    def __init__(self, y_scaler):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(f"Executing on device: {self.device}")

        self.model     = HybridCNNLSTM(output_targets=5).to(self.device)
        self.criterion = nn.MSELoss()
        self.optimizer = optim.Adam(self.model.parameters(), lr=0.001)
        self.scheduler = optim.lr_scheduler.ReduceLROnPlateau(
            self.optimizer, mode='min', factor=0.5, patience=5
        )

        self.target_names = ['k1', 'k2', 'b1', 'b2', 'kc']
        self.y_scaler     = y_scaler

    def train_model(self, train_loader, val_loader, max_epochs=200, patience=15):
        print("\n--- Starting Neural Network Training (With Early Stopping) ---")

        best_val_loss      = float('inf')
        best_model_weights = None
        epochs_no_improve  = 0

        for epoch in range(max_epochs):
            # --- TRAIN PASS ---
            self.model.train()
            train_loss = 0.0
            for X_t, X_s, Y_b in train_loader:
                X_t, X_s, Y_b = (X_t.to(self.device),
                                  X_s.to(self.device),
                                  Y_b.to(self.device))
                self.optimizer.zero_grad()
                preds = self.model(X_t, X_s)
                loss  = self.criterion(preds, Y_b)
                loss.backward()
                self.optimizer.step()
                train_loss += loss.item()

            avg_train = train_loss / len(train_loader)

            # --- VALIDATION PASS ---
            self.model.eval()
            val_loss = 0.0
            with torch.no_grad():
                for X_t, X_s, Y_b in val_loader:
                    X_t, X_s, Y_b = (X_t.to(self.device),
                                     X_s.to(self.device),
                                     Y_b.to(self.device))
                    val_loss += self.criterion(self.model(X_t, X_s), Y_b).item()

            avg_val = val_loss / len(val_loader)
            self.scheduler.step(avg_val)

            if (epoch + 1) % 5 == 0:
                print(f"Epoch [{epoch+1}/{max_epochs}] "
                      f"Train Loss: {avg_train:.4f} | Val Loss: {avg_val:.4f}")

            # Early stopping
            if avg_val < best_val_loss:
                best_val_loss      = avg_val
                best_model_weights = copy.deepcopy(self.model.state_dict())
                epochs_no_improve  = 0
            else:
                epochs_no_improve += 1

            if epochs_no_improve >= patience:
                print(f"\n[Early Stopping] No improvement for {patience} epochs. "
                      f"Stopping at epoch {epoch+1}.")
                break

        if best_model_weights is not None:
            self.model.load_state_dict(best_model_weights)

    def evaluate_model(self, test_loader):
        print("\n--- Evaluating Model on Test Set ---")
        self.model.eval()
        all_preds, all_targets = [], []

        with torch.no_grad():
            for X_t, X_s, Y_b in test_loader:
                X_t, X_s = X_t.to(self.device), X_s.to(self.device)
                preds = self.model(X_t, X_s)
                all_preds.append(preds.cpu().numpy())
                all_targets.append(Y_b.numpy())

        Y_pred_scaled = np.vstack(all_preds)
        Y_true_scaled = np.vstack(all_targets)

        Y_pred = self.y_scaler.inverse_transform(Y_pred_scaled)
        Y_true = self.y_scaler.inverse_transform(Y_true_scaled)

        print("\n========================================")
        print("     REGRESSION ACCURACY (TEST SET)     ")
        print("========================================")
        for i, name in enumerate(self.target_names):
            r2 = r2_score(Y_true[:, i], Y_pred[:, i])
            print(f"{name} R² Score: {r2 * 100:.2f}%")

        self.plot_regression_results(Y_true, Y_pred)

    def plot_regression_results(self, y_true, y_pred,
                                filename="regression_accuracy.png"):
        fig, axes = plt.subplots(1, 5, figsize=(20, 4))
        fig.suptitle(
            "Deep Learning Evaluation: Actual vs. Predicted Parameters (Testing Set)",
            fontsize=16
        )
        for i, name in enumerate(self.target_names):
            ax = axes[i]
            ax.scatter(y_true[:, i], y_pred[:, i],
                       alpha=0.6, color='dodgerblue', edgecolor='k', s=40)
            lo = min(y_true[:, i].min(), y_pred[:, i].min())
            hi = max(y_true[:, i].max(), y_pred[:, i].max())
            ax.plot([lo, hi], [lo, hi], 'r--', lw=2, label='Perfect Prediction (y=x)')
            ax.set_title(name, fontweight='bold')
            ax.set_xlabel("Actual Values")
            ax.set_ylabel("Predicted Values")
            ax.grid(True, linestyle='--', alpha=0.5)
            if i == 0:
                ax.legend(loc='upper left')

        plt.tight_layout()
        plt.savefig(filename, dpi=300)
        print(f"\n[Visualization Saved] Plot saved as '{filename}'.")


# ==========================================
# 4. ENTRY POINT
# ==========================================

if __name__ == "__main__":
    train_dir = "ml_dataset"
    test_dir  = "test_dataset"

    if not (os.path.exists(train_dir) and os.path.exists(test_dir)):
        print("Error: Datasets missing. Please run VF_Dataset_Producer.py first.")
    else:
        # 1. Build training dataset — fits all three scalers
        full_train = VocalFoldDataset(train_dir, is_train=True)

        # 2. Validation split (80 / 20)
        train_size = int(0.8 * len(full_train))
        val_size   = len(full_train) - train_size
        train_sub, val_sub = random_split(
            full_train, [train_size, val_size],
            generator=torch.Generator().manual_seed(42)   # reproducible split
        )

        # 3. DataLoaders
        train_loader = DataLoader(train_sub, batch_size=32, shuffle=True)
        val_loader   = DataLoader(val_sub,   batch_size=32, shuffle=False)

        # 4. Test dataset — MUST use scalers fit on training data
        test_dataset = VocalFoldDataset(
            test_dir,
            x_temporal_scaler = full_train.x_temporal_scaler,
            x_scalar_scaler   = full_train.x_scalar_scaler,
            y_scaler          = full_train.y_scaler,
            is_train          = False
        )
        test_loader = DataLoader(test_dataset, batch_size=32, shuffle=False)

        # 5. Train & evaluate
        pipeline = VocalFoldPyTorchPipeline(y_scaler=full_train.y_scaler)
        pipeline.train_model(train_loader, val_loader, max_epochs=200, patience=15)
        pipeline.evaluate_model(test_loader)