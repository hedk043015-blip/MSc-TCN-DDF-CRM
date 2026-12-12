
import os
import math
import random
import datetime
import hashlib
import time
from typing import List, Dict, Tuple
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

# =========================================================
# 0)
# =========================================================
DATA_PATH = r"data/pond_data.xlsx"
SHEET_NAME = 0

TIME_COL = "record_time_10min"
TARGET_COL = "DO"

HORIZONS = [6, 12]                
LOOKBACK_L = 216
TRAIN_END = "2025-08-31 23:50:00"
VAL_END = "2025-10-31 23:50:00"

SEED_LIST = [7, 42, 123]
SAVE_FIG_FOR_SEEDS = []
ERROR_ANALYSIS_SEED = 42
BEST_SEED_METRIC = "R2"
BEST_SEED_ASC = False
EXPORT_DETAIL_FOR_ALL_SEEDS = True
ZSCORE_THRESHOLD = 3.0
ANOMALY_TOPK = 80
N_SHOW_ERROR_SERIES = 600

BATCH_SIZE = 256
EPOCHS = 200
PATIENCE = 25
LR = 5e-5
WEIGHT_DECAY = 1e-4
GRAD_CLIP = 1.0
DROPOUT = 0.12

# Fusion strategy:
FUSION_MODE = "dynamic_ha_fusion"

# Multiscale backbone configuration
SCALE_KERNELS = [3, 5, 7]
BRANCH_CHANNELS = [32, 32, 32, 32]
GATE_HIDDEN = 32
HORIZON_EMBED_DIM = 8

USE_CRM = True
CRM_REDUCTION = 16

BASE_DIR = os.path.join("outputs_MS-TCN+DHF+CRM_PaperCRM", "MS-TCN+DHF+CRM")
RESULT_DIR = BASE_DIR
FIG_DIR = os.path.join(RESULT_DIR, "figures")
MECH_DIR = os.path.join(RESULT_DIR, "mechanism")
os.makedirs(RESULT_DIR, exist_ok=True)
os.makedirs(FIG_DIR, exist_ok=True)
os.makedirs(MECH_DIR, exist_ok=True)
FIG_ERR_DIR = os.path.join(RESULT_DIR, "figures_error")
os.makedirs(FIG_ERR_DIR, exist_ok=True)

FORCE_CUDA = False
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
if FORCE_CUDA and DEVICE != "cuda":
    raise RuntimeError("FORCE_CUDA=True, but CUDA is not available.")

MODEL_NAME_MAP = {
    "concat": "MS_TCN_Concat",
    "shared_gate": "MS_TCN_SharedGate",
    "ha_fusion": "MS_TCN_HAFusion",
    "dynamic_ha_fusion": "MS_TCN_DynamicHAFusion",
}
MODEL_NAME = "MS-TCN+DHF+CRM"
SCRIPT_TAG = "MS-TCN+DHF+CRM"

# =========================================================
# 1) Utility functions
# =========================================================
def set_seed(seed: int, deterministic: bool = False):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    if deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    else:
        torch.backends.cudnn.deterministic = False
        torch.backends.cudnn.benchmark = True


def evaluate(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    rmse = math.sqrt(mean_squared_error(y_true, y_pred))
    return {
        "MAE": float(mean_absolute_error(y_true, y_pred)),
        "RMSE": float(rmse),
        "R2": float(r2_score(y_true, y_pred))
    }


def file_md5(path: str, chunk_size: int = 1024 * 1024) -> str:
    if not os.path.exists(path):
        return "NOT_FOUND"
    m = hashlib.md5()
    with open(path, "rb") as f:
        while True:
            d = f.read(chunk_size)
            if not d:
                break
            m.update(d)
    return m.hexdigest()


def add_time_features(df: pd.DataFrame, time_col: str) -> pd.DataFrame:
    out = df.copy()
    dt = out[time_col]
    hour = dt.dt.hour + dt.dt.minute / 60.0
    doy = dt.dt.dayofyear
    out["hour_sin"] = np.sin(2 * np.pi * hour / 24.0)
    out["hour_cos"] = np.cos(2 * np.pi * hour / 24.0)
    out["doy_sin"] = np.sin(2 * np.pi * doy / 365.0)
    out["doy_cos"] = np.cos(2 * np.pi * doy / 365.0)
    return out


def add_diff_features(df: pd.DataFrame, cols: List[str]) -> pd.DataFrame:
    out = df.copy()
    for c in cols:
        if c in out.columns:
            out[f"diff_{c}"] = out[c].diff(1)
    return out


def add_rolling_features(df: pd.DataFrame, cols: List[str], windows: List[int]) -> pd.DataFrame:
    out = df.copy()
    for c in cols:
        if c not in out.columns:
            continue
        for w in windows:
            s = out[c].shift(1).rolling(window=w, min_periods=w)
            out[f"{c}_roll{w}_mean"] = s.mean()
            out[f"{c}_roll{w}_std"] = s.std()
            out[f"{c}_roll{w}_min"] = s.min()
            out[f"{c}_roll{w}_max"] = s.max()
    return out


def add_slope_features(df: pd.DataFrame, cols: List[str], windows: List[int]) -> pd.DataFrame:
    out = df.copy()
    for c in cols:
        if c not in out.columns:
            continue
        for w in windows:
            out[f"{c}_slope{w}"] = (out[c].shift(1) - out[c].shift(w)) / max(w - 1, 1)
    return out


def add_domain_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    if "winddirection" in out.columns:
        ang = np.deg2rad(out["winddirection"].astype(float) % 360.0)
        out["winddir_sin"] = np.sin(ang)
        out["winddir_cos"] = np.cos(ang)
    if "sunradiation" in out.columns:
        out["is_daytime"] = (out["sunradiation"].astype(float) > 1.0).astype(float)
    if "rainfall" in out.columns:
        out["is_rain_event"] = (out["rainfall"].astype(float) > 0).astype(float)
    if "windspeed" in out.columns:
        out["is_high_wind"] = (out["windspeed"].astype(float) >= 3.0).astype(float)
    if "water temperature" in out.columns and "air temperature" in out.columns:
        out["temp_gap"] = out["water temperature"].astype(float) - out["air temperature"].astype(float)
    if "sunradiation" in out.columns and "air temperature" in out.columns:
        out["sun_temp_interact"] = out["sunradiation"].astype(float) * out["air temperature"].astype(float)
    if "rainfall" in out.columns and "windspeed" in out.columns:
        out["rain_wind_interact"] = out["rainfall"].astype(float) * out["windspeed"].astype(float)
    if "DO" in out.columns and "water temperature" in out.columns:
        out["do_temp_interact"] = out["DO"].astype(float) * out["water temperature"].astype(float)
    return out

def split_by_time(df: pd.DataFrame, time_col: str, train_end: str, val_end: str):
    t1 = pd.Timestamp(train_end)
    t2 = pd.Timestamp(val_end)
    train_df = df[df[time_col] <= t1].copy()
    val_df = df[(df[time_col] > t1) & (df[time_col] <= t2)].copy()
    test_df = df[df[time_col] > t2].copy()
    return train_df, val_df, test_df


def make_supervised_multi_h(
    df: pd.DataFrame,
    feature_cols: List[str],
    target_col: str,
    lookback_l: int,
    horizons: List[int],
    time_col: str,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Returns:
      X: [N, L, F]
      y: [N, H]  (future target values for each forecast horizon)
      T_anchor: [N]
    """
    arr_x = df[feature_cols].to_numpy(dtype=np.float32)
    arr_y = df[target_col].to_numpy(dtype=np.float32)
    arr_t = df[time_col].to_numpy()
    max_h = max(horizons)

    Xs, Ys, Ts = [], [], []
    for t in range(lookback_l - 1, len(df) - max_h):
        x_win = arr_x[t - lookback_l + 1:t + 1]
        y_vec = np.array([arr_y[t + h] for h in horizons], dtype=np.float32)
        if np.isnan(x_win).any() or np.isnan(y_vec).any():
            continue
        Xs.append(x_win)
        Ys.append(y_vec)
        Ts.append(arr_t[t])

    if len(Xs) == 0:
        raise ValueError("No multi-horizon samples were generated; check the data, input window, and forecast horizons.")

    return np.array(Xs, dtype=np.float32), np.array(Ys, dtype=np.float32), np.array(Ts)


# =========================================================
# 2) Dataset & Model
# =========================================================
class SeqMultiDataset(Dataset):
    def __init__(self, X: np.ndarray, y: np.ndarray):
        self.X = torch.from_numpy(X).float()
        self.y = torch.from_numpy(y).float()

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]


class Chomp1d(nn.Module):
    def __init__(self, chomp_size: int):
        super().__init__()
        self.chomp_size = chomp_size

    def forward(self, x):
        return x[:, :, :-self.chomp_size] if self.chomp_size > 0 else x


class TemporalBlock(nn.Module):
    def __init__(self, in_ch, out_ch, kernel_size, dilation, dropout):
        super().__init__()
        padding = (kernel_size - 1) * dilation
        self.conv1 = nn.Conv1d(in_ch, out_ch, kernel_size, padding=padding, dilation=dilation)
        self.chomp1 = Chomp1d(padding)
        self.relu1 = nn.ReLU()
        self.drop1 = nn.Dropout(dropout)

        self.conv2 = nn.Conv1d(out_ch, out_ch, kernel_size, padding=padding, dilation=dilation)
        self.chomp2 = Chomp1d(padding)
        self.relu2 = nn.ReLU()
        self.drop2 = nn.Dropout(dropout)

        self.net = nn.Sequential(
            self.conv1, self.chomp1, self.relu1, self.drop1,
            self.conv2, self.chomp2, self.relu2, self.drop2,
        )
        self.downsample = nn.Conv1d(in_ch, out_ch, kernel_size=1) if in_ch != out_ch else None
        self.out_relu = nn.ReLU()

        nn.init.kaiming_normal_(self.conv1.weight)
        nn.init.kaiming_normal_(self.conv2.weight)
        if self.downsample is not None:
            nn.init.kaiming_normal_(self.downsample.weight)

    def forward(self, x):
        y = self.net(x)
        r = x if self.downsample is None else self.downsample(x)
        return self.out_relu(y + r)


class BranchTCN(nn.Module):
    def __init__(self, input_features: int, channels: List[int], kernel_size: int, dropout: float):
        super().__init__()
        layers = []
        in_ch = input_features
        for i, out_ch in enumerate(channels):
            dil = 2 ** i
            layers.append(TemporalBlock(in_ch, out_ch, kernel_size, dil, dropout))
            in_ch = out_ch
        self.net = nn.Sequential(*layers)

    def forward(self, x, return_sequence: bool = False):
        # x: [B, L, F]
        z = x.transpose(1, 2)   # [B, F, L]
        z = self.net(z)         # [B, C, L]
        if return_sequence:
            return z           # CRM requires the full sequence; convolutional computation is unchanged.
        z = z[:, :, -1]         # [B, C]
        return z


class ChannelRecalibration(nn.Module):
    """Temporal GAP and channel scaling, following paper Eqs. (2-11)--(2-13)."""

    def __init__(self, channels: int, reduction: int = 16):
        super().__init__()
        if channels <= 0 or reduction <= 0:
            raise ValueError("CRM channels and reduction must be positive.")
        hidden = max(channels // reduction, 1)
        self.pool = nn.AdaptiveAvgPool1d(1)
        self.mlp = nn.Sequential(
            nn.Linear(channels, hidden),
            nn.ReLU(),
            nn.Linear(hidden, channels),
            nn.Sigmoid(),
        )
        for m in self.mlp:
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, fused: torch.Tensor) -> torch.Tensor:
        # fused: [B, C, L]; pool only over observed input-window time steps.
        if fused.ndim != 3:
            raise ValueError("CRM expects a fused sequence with shape [B, C, L].")
        descriptor = self.pool(fused).squeeze(-1)  # [B, C], Eq. (2-11)
        w = self.mlp(descriptor).unsqueeze(-1)    # [B, C, 1], Eq. (2-12)
        return fused * w                         # [B, C, L], Eq. (2-13)


class MSTCNFusionRegressor(nn.Module):
    """
    Shared multiscale backbone with joint residual outputs for multiple forecast horizons.
    branch_feats: [B, S, C]
    Output: [B, H]
    """
    def __init__(
        self,
        input_features: int,
        branch_channels: List[int],
        scale_kernels: List[int],
        horizons: List[int],
        fusion_mode: str,
        dropout: float = 0.1,
        gate_hidden: int = 32,
        horizon_embed_dim: int = 8,
    ):
        super().__init__()
        assert fusion_mode in {"concat", "shared_gate", "ha_fusion", "dynamic_ha_fusion"}
        self.fusion_mode = fusion_mode
        self.horizons = horizons
        self.scale_kernels = scale_kernels
        self.num_scales = len(scale_kernels)
        self.out_ch = branch_channels[-1]
        self.num_h = len(horizons)
        self.use_crm = USE_CRM

        self.branches = nn.ModuleList([
            BranchTCN(input_features, branch_channels, kernel_size=k, dropout=dropout)
            for k in scale_kernels
        ])

        if fusion_mode == "concat":
            self.fuse = nn.Conv1d(self.num_scales * self.out_ch, self.out_ch, kernel_size=1)
            self.head = nn.Linear(self.out_ch, self.num_h)
            nn.init.kaiming_normal_(self.fuse.weight)
            nn.init.xavier_uniform_(self.head.weight)

        elif fusion_mode == "shared_gate":
            self.shared_gate = nn.Sequential(
                nn.Linear(self.num_scales * self.out_ch, gate_hidden),
                nn.ReLU(),
                nn.Linear(gate_hidden, self.num_scales),
            )
            self.head = nn.Linear(self.out_ch, self.num_h)
            nn.init.xavier_uniform_(self.head.weight)

        elif fusion_mode == "ha_fusion":
            self.h_embed = nn.Embedding(max(horizons) + 1, horizon_embed_dim)
            self.gate_mlp = nn.Sequential(
                nn.Linear(self.num_scales * self.out_ch + horizon_embed_dim, gate_hidden),
                nn.ReLU(),
                nn.Linear(gate_hidden, self.num_scales),
            )
            self.heads = nn.ModuleList([nn.Linear(self.out_ch, 1) for _ in horizons])
            for h in self.heads:
                nn.init.xavier_uniform_(h.weight)

        elif fusion_mode == "dynamic_ha_fusion":
            self.h_embed = nn.Embedding(max(horizons) + 1, horizon_embed_dim)
            self.sample_proj = nn.Sequential(
                nn.Linear(self.num_scales * self.out_ch, gate_hidden),
                nn.ReLU(),
            )
            self.gate_mlp = nn.Sequential(
                nn.Linear(gate_hidden + horizon_embed_dim, gate_hidden),
                nn.ReLU(),
                nn.Linear(gate_hidden, self.num_scales),
            )
            self.heads = nn.ModuleList([nn.Linear(self.out_ch, 1) for _ in horizons])
            for h in self.heads:
                nn.init.xavier_uniform_(h.weight)

        if self.use_crm:
            self.crm = ChannelRecalibration(self.out_ch, reduction=CRM_REDUCTION)

    def _extract_branch_feats(self, x, return_sequence: bool = False):
        feats = [branch(x, return_sequence=return_sequence) for branch in self.branches]
        feats = torch.stack(feats, dim=1)  # [B,S,C,L] or the original [B,S,C]
        return feats

    def forward(self, x, return_weights: bool = False):
        branch_sequences = None
        if self.use_crm:
            branch_sequences = self._extract_branch_feats(x, return_sequence=True)
            feats = branch_sequences[:, :, :, -1]      # [B,S,C], same gate inputs
        else:
            feats = self._extract_branch_feats(x)       # original non-CRM path
        B, S, C = feats.shape
        flat = feats.reshape(B, S * C)

        if self.fusion_mode == "concat":
            z = (branch_sequences.reshape(B, S * C, -1) if self.use_crm
                 else feats.reshape(B, S * C, 1))
            fused = self.fuse(z)                        # [B,C,L] or [B,C,1]
            if self.use_crm:
                fused = self.crm(fused)
            fused = fused[:, :, -1]                    # keep the original head input
            out = self.head(fused)                       # [B,H]
            if return_weights:
                weights = torch.full((B, self.num_h, S), 1.0 / S, device=feats.device)
                return out, weights
            return out

        if self.fusion_mode == "shared_gate":
            logits = self.shared_gate(flat)              # [B,S]
            w = torch.softmax(logits, dim=-1)            # [B,S]
            if self.use_crm:
                fused_sequence = torch.sum(
                    branch_sequences * w.unsqueeze(-1).unsqueeze(-1), dim=1
                )                                      # [B,C,L]
                fused = self.crm(fused_sequence)[:, :, -1]
            else:
                fused = torch.sum(feats * w.unsqueeze(-1), dim=1)  # [B,C]
            out = self.head(fused)
            if return_weights:
                weights = w.unsqueeze(1).repeat(1, self.num_h, 1)
                return out, weights
            return out

        # horizon-aware fusion / dynamic horizon-aware fusion
        outs = []
        weights_all = []
        sample_ctx = None
        if self.fusion_mode == "dynamic_ha_fusion":
            sample_ctx = self.sample_proj(flat)  # [B, gate_hidden]
        for i, h in enumerate(self.horizons):
            hid = self.h_embed(torch.full((B,), h, dtype=torch.long, device=feats.device))
            if self.fusion_mode == "ha_fusion":
                gate_in = torch.cat([flat, hid], dim=-1)
            else:
                gate_in = torch.cat([sample_ctx, hid], dim=-1)
            logits = self.gate_mlp(gate_in)               # [B,S]
            w = torch.softmax(logits, dim=-1)
            if self.use_crm:
                # One sample/horizon scale vector is broadcast over the full sequence.
                # State encoding and the scale-weight generation network are unchanged.
                fused_sequence = torch.sum(
                    branch_sequences * w.unsqueeze(-1).unsqueeze(-1), dim=1
                )                                      # [B,C,L]
                fused = self.crm(fused_sequence)[:, :, -1]
            else:
                fused = torch.sum(feats * w.unsqueeze(-1), dim=1)  # [B,C]
            y = self.heads[i](fused).squeeze(-1)
            outs.append(y)
            weights_all.append(w)
        out = torch.stack(outs, dim=1)                   # [B,H]
        if return_weights:
            weights = torch.stack(weights_all, dim=1)    # [B,H,S]
            return out, weights
        return out


# =========================================================
# 3) Training / inference
# =========================================================
def count_trainable_params(model: nn.Module) -> int:
    return int(sum(p.numel() for p in model.parameters() if p.requires_grad))


def benchmark_inference_ms(model: nn.Module, sample_input: np.ndarray, warmup: int = 20, repeat: int = 50) -> Dict[str, float]:
    model.eval()
    xb = torch.from_numpy(sample_input).float().to(DEVICE)
    if DEVICE == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.synchronize()
    with torch.no_grad():
        for _ in range(warmup):
            _ = model(xb)
        if DEVICE == "cuda":
            torch.cuda.synchronize()
        times = []
        for _ in range(repeat):
            t0 = time.perf_counter()
            _ = model(xb)
            if DEVICE == "cuda":
                torch.cuda.synchronize()
            t1 = time.perf_counter()
            times.append((t1 - t0) * 1000.0)
    return {
        "infer_ms_mean": float(np.mean(times)),
        "infer_ms_std": float(np.std(times, ddof=1)) if len(times) > 1 else 0.0,
        "infer_repeat": int(repeat),
        "infer_warmup": int(warmup),
        "infer_batch_size": int(xb.shape[0]),
    }


def train_predict_multi_h(X_train, r_train, X_val, r_val, X_test, seed: int):
    gen = torch.Generator()
    gen.manual_seed(seed)

    train_loader = DataLoader(SeqMultiDataset(X_train, r_train), batch_size=BATCH_SIZE, shuffle=True,
                              generator=gen, num_workers=0, pin_memory=(DEVICE == "cuda"))
    val_loader = DataLoader(SeqMultiDataset(X_val, r_val), batch_size=BATCH_SIZE, shuffle=False,
                            num_workers=0, pin_memory=(DEVICE == "cuda"))
    test_loader = DataLoader(SeqMultiDataset(X_test, np.zeros((len(X_test), len(HORIZONS)), dtype=np.float32)),
                             batch_size=BATCH_SIZE, shuffle=False, num_workers=0, pin_memory=(DEVICE == "cuda"))

    model = MSTCNFusionRegressor(
        input_features=X_train.shape[-1],
        branch_channels=BRANCH_CHANNELS,
        scale_kernels=SCALE_KERNELS,
        horizons=HORIZONS,
        fusion_mode=FUSION_MODE,
        dropout=DROPOUT,
        gate_hidden=GATE_HIDDEN,
        horizon_embed_dim=HORIZON_EMBED_DIM,
    ).to(DEVICE)

    optimizer = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    criterion = nn.HuberLoss(delta=1.0)

    best_val = float("inf")
    best_state = None
    best_epoch = -1
    bad_epochs = 0

    print(f">>> Training {MODEL_NAME} on {DEVICE}")
    for ep in range(1, EPOCHS + 1):
        model.train()
        tr_losses = []
        for xb, yb in train_loader:
            xb = xb.to(DEVICE, non_blocking=True)
            yb = yb.to(DEVICE, non_blocking=True)
            optimizer.zero_grad()
            pred = model(xb)
            loss = criterion(pred, yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
            optimizer.step()
            tr_losses.append(loss.item())

        model.eval()
        va_losses = []
        with torch.no_grad():
            for xb, yb in val_loader:
                xb = xb.to(DEVICE, non_blocking=True)
                yb = yb.to(DEVICE, non_blocking=True)
                pred = model(xb)
                va_losses.append(criterion(pred, yb).item())

        tr = float(np.mean(tr_losses))
        va = float(np.mean(va_losses))
        print(f"Epoch {ep:03d} | train_loss={tr:.6f} | val_loss={va:.6f}")

        if va < best_val - 1e-8:
            best_val = va
            best_epoch = ep
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            bad_epochs = 0
        else:
            bad_epochs += 1
            if bad_epochs >= PATIENCE:
                print(f">>> Early stopping at epoch {ep}")
                break

    if best_state is None:
        raise RuntimeError("Training failed to produce a best_state.")

    model.load_state_dict(best_state)
    print(f">>> Best val_loss={best_val:.6f} @epoch={best_epoch}")

    params = count_trainable_params(model)
    bench_bs = min(BATCH_SIZE, len(X_test))
    infer_info = benchmark_inference_ms(model, X_test[:bench_bs], warmup=20, repeat=50)
    print(f">>> params={params:,}, infer_ms_mean={infer_info['infer_ms_mean']:.4f} ms")

    model.eval()
    preds = []
    weights_list = []
    with torch.no_grad():
        for xb, _ in test_loader:
            xb = xb.to(DEVICE, non_blocking=True)
            yhat, w = model(xb, return_weights=True)
            preds.append(yhat.cpu().numpy())
            weights_list.append(w.cpu().numpy())
    pred_r_test = np.concatenate(preds, axis=0)
    weights_test = np.concatenate(weights_list, axis=0)   # [N,H,S]
    return pred_r_test, weights_test, float(best_val), int(best_epoch), int(params), infer_info


# =========================================================
# 4) Result summaries / plotting / error analysis
# =========================================================
def format_mean_std(mean_val: float, std_val: float, ndigits: int = 3) -> str:
    return f"{mean_val:.{ndigits}f}±{std_val:.{ndigits}f}"


def build_unified_1h_2h_table(summary_df: pd.DataFrame) -> pd.DataFrame:
    sub = summary_df[(summary_df["model"] == MODEL_NAME) & (summary_df["horizon"].isin(HORIZONS))].copy()
    out_rows = []
    for _, r in sub.iterrows():
        hz = int(r["horizon"])
        forecast = f"{hz * 10 // 60}h" if hz % 6 == 0 else f"{hz * 10}min"
        out_rows.append({
            "forecast": forecast,
            "horizon": hz,
            "MAE(mean±std)": format_mean_std(r["MAE_mean"], r["MAE_std"]),
            "RMSE(mean±std)": format_mean_std(r["RMSE_mean"], r["RMSE_std"]),
            "R2(mean±std)": format_mean_std(r["R2_mean"], r["R2_std"]),
        })
    return pd.DataFrame(out_rows).sort_values("horizon").reset_index(drop=True)


def build_seed_stability_table(runs_df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    sub = runs_df[runs_df["model"] == MODEL_NAME].copy()
    for h in sorted(sub["horizon"].unique()):
        s = sub[sub["horizon"] == h].sort_values("seed")
        mae_vals = s["MAE"].to_numpy(dtype=float)
        rmse_vals = s["RMSE"].to_numpy(dtype=float)
        r2_vals = s["R2"].to_numpy(dtype=float)
        row = {"horizon": int(h), "n_seeds": int(len(s))}
        for _, rr in s.iterrows():
            seed = int(rr["seed"])
            row[f"seed{seed}_MAE"] = float(rr["MAE"])
            row[f"seed{seed}_RMSE"] = float(rr["RMSE"])
            row[f"seed{seed}_R2"] = float(rr["R2"])
        row.update({
            "MAE_mean": float(np.mean(mae_vals)),
            "MAE_std": float(np.std(mae_vals, ddof=1)) if len(mae_vals) > 1 else 0.0,
            "MAE_range": float(np.max(mae_vals) - np.min(mae_vals)) if len(mae_vals) > 0 else 0.0,
            "RMSE_mean": float(np.mean(rmse_vals)),
            "RMSE_std": float(np.std(rmse_vals, ddof=1)) if len(rmse_vals) > 1 else 0.0,
            "RMSE_range": float(np.max(rmse_vals) - np.min(rmse_vals)) if len(rmse_vals) > 0 else 0.0,
            "R2_mean": float(np.mean(r2_vals)),
            "R2_std": float(np.std(r2_vals, ddof=1)) if len(r2_vals) > 1 else 0.0,
            "R2_range": float(np.max(r2_vals) - np.min(r2_vals)) if len(r2_vals) > 0 else 0.0,
        })
        rows.append(row)
    return pd.DataFrame(rows).sort_values("horizon").reset_index(drop=True)


def build_complexity_table(fp_df: pd.DataFrame) -> pd.DataFrame:
    sub = fp_df.sort_values(["seed"]).copy()
    rows = []
    for h in HORIZONS:
        s = sub[sub["horizon"] == h]
        rows.append({
            "horizon": int(h),
            "params_mean": float(s["params"].mean()),
            "params_std": float(s["params"].std(ddof=1)) if len(s) > 1 else 0.0,
            "infer_ms_mean": float(s["infer_ms_mean"].mean()),
            "infer_ms_std": float(s["infer_ms_mean"].std(ddof=1)) if len(s) > 1 else 0.0,
            "infer_batch_size": int(s["infer_batch_size"].iloc[0]),
            "device": s["device"].iloc[0],
            "n_seeds": int(len(s)),
        })
    return pd.DataFrame(rows)


def plot_pred_curve(y_true, y_model, title, out_path, n_plot=300):
    n = min(n_plot, len(y_true))
    x = np.arange(n)
    plt.figure(figsize=(12, 5))
    plt.plot(x, y_true[:n], label="True", linewidth=1.6)
    plt.plot(x, y_model[:n], label=MODEL_NAME, linewidth=1.6)
    plt.xlabel("Test sample index")
    plt.ylabel("DO")
    plt.title(title)
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()


def plot_error_bar(naive_metrics: Dict[str, float], model_metrics: Dict[str, float], title, out_path):
    labels = ["Naive", MODEL_NAME]
    mae_vals = [naive_metrics["MAE"], model_metrics["MAE"]]
    rmse_vals = [naive_metrics["RMSE"], model_metrics["RMSE"]]
    x = np.arange(len(labels))
    w = 0.35
    plt.figure(figsize=(8, 5))
    plt.bar(x - w / 2, mae_vals, w, label="MAE")
    plt.bar(x + w / 2, rmse_vals, w, label="RMSE")
    plt.xticks(x, labels)
    plt.ylabel("Error")
    plt.title(title)
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()


def compute_zscore(err: np.ndarray) -> np.ndarray:
    mu = float(np.mean(err)) if len(err) > 0 else 0.0
    sd = float(np.std(err, ddof=0)) if len(err) > 0 else 0.0
    if sd < 1e-12:
        return np.zeros_like(err, dtype=np.float32)
    return ((err - mu) / sd).astype(np.float32)


def plot_error_distribution(err: np.ndarray, z_th: float, title: str, out_path: str, bins: int = 60):
    plt.figure(figsize=(10, 5))
    plt.hist(err, bins=bins)
    mu = float(np.mean(err)) if len(err) > 0 else 0.0
    sd = float(np.std(err, ddof=0)) if len(err) > 0 else 0.0
    if sd >= 1e-12:
        plt.axvline(mu + z_th * sd, linestyle="--", linewidth=1.5, label=f"+{z_th}σ")
        plt.axvline(mu - z_th * sd, linestyle="--", linewidth=1.5, label=f"-{z_th}σ")
        plt.legend()
    plt.xlabel("Error (y_pred - y_true)")
    plt.ylabel("Count")
    plt.title(title)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()


def plot_error_series(err: np.ndarray, z: np.ndarray, z_th: float, title: str, out_path: str, n_show: int = 600):
    n = min(n_show, len(err))
    x = np.arange(n)
    plt.figure(figsize=(12, 5))
    plt.plot(x, err[:n], label="Error")
    idx = np.where(np.abs(z[:n]) >= z_th)[0]
    if len(idx) > 0:
        plt.scatter(idx, err[idx], s=18, label=f"|z|≥{z_th}")
    plt.axhline(0.0, linewidth=1.0)
    plt.xlabel("Test sample index")
    plt.ylabel("Error (y_pred - y_true)")
    plt.title(title)
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()


def export_error_analysis(seed: int, horizon: int, T_anchor: np.ndarray, y_true: np.ndarray, y_pred: np.ndarray, out_prefix: str):
    err = (y_pred - y_true).astype(np.float32)
    z = compute_zscore(err)
    df_detail = pd.DataFrame({
        "anchor_time": pd.to_datetime(T_anchor),
        "pred_time": pd.to_datetime(T_anchor) + pd.to_timedelta(horizon * 10, unit="min"),
        "y_true": y_true.astype(np.float32),
        "y_pred": y_pred.astype(np.float32),
        "error": err,
        "zscore": z,
    })
    detail_csv = f"{out_prefix}_details.csv"
    df_detail.to_csv(detail_csv, index=False, encoding="utf-8-sig")

    df_topk = df_detail.iloc[np.argsort(-np.abs(df_detail["zscore"].to_numpy()))].head(ANOMALY_TOPK).copy()
    topk_csv = f"{out_prefix}_topk.csv"
    df_topk.to_csv(topk_csv, index=False, encoding="utf-8-sig")

    stats = {
        "seed": int(seed),
        "horizon": int(horizon),
        "n_test": int(len(df_detail)),
        "err_mean": float(np.mean(err)),
        "err_std": float(np.std(err, ddof=0)),
        "err_mae": float(np.mean(np.abs(err))),
        "err_rmse": float(np.sqrt(np.mean(err ** 2))),
        "n_anomaly": int(np.sum(np.abs(z) >= ZSCORE_THRESHOLD)),
        "z_th": float(ZSCORE_THRESHOLD),
    }
    stats_csv = f"{out_prefix}_stats.csv"
    pd.DataFrame([stats]).to_csv(stats_csv, index=False, encoding="utf-8-sig")
    return err, z, detail_csv, topk_csv, stats_csv


def export_scale_weights(seed: int, T_anchor: np.ndarray, weights_test: np.ndarray):
    """weights_test: [N,H,S]"""
    rows = []
    scale_names = [f"k{k}" for k in SCALE_KERNELS]
    for hi, h in enumerate(HORIZONS):
        w = weights_test[:, hi, :]
        # Per-sample details for subsequent mechanism analysis
        df = pd.DataFrame(w, columns=scale_names)
        df.insert(0, "anchor_time", pd.to_datetime(T_anchor))
        df.insert(1, "horizon", h)
        detail_csv = os.path.join(RESULT_DIR, f"{SCRIPT_TAG}_weights_seed{seed}_h{h}_details.csv")
        df.to_csv(detail_csv, index=False, encoding="utf-8-sig")
        row = {"seed": seed, "horizon": h}
        for i, name in enumerate(scale_names):
            row[f"{name}_mean_weight"] = float(np.mean(w[:, i]))
            row[f"{name}_std_weight"] = float(np.std(w[:, i], ddof=0))
        rows.append(row)
    stat_df = pd.DataFrame(rows)
    stat_csv = os.path.join(RESULT_DIR, f"{SCRIPT_TAG}_weights_seed{seed}_summary.csv")
    stat_df.to_csv(stat_csv, index=False, encoding="utf-8-sig")
    return stat_csv


# =========================================================
# 5) Per-seed workflow
# =========================================================

def export_prediction_detail(seed: int, horizon: int, T_anchor: np.ndarray, y_true: np.ndarray, y_pred: np.ndarray):
    df = pd.DataFrame({
        "anchor_time": pd.to_datetime(T_anchor),
        "pred_time": pd.to_datetime(T_anchor) + pd.to_timedelta(horizon * 10, unit="min"),
        "y_true": y_true.astype(np.float32),
        "y_pred": y_pred.astype(np.float32),
        "abs_err": np.abs(y_pred - y_true).astype(np.float32),
    })
    out_csv = os.path.join(RESULT_DIR, f"{SCRIPT_TAG}_pred_seed{seed}_h{horizon}_details.csv")
    df.to_csv(out_csv, index=False, encoding="utf-8-sig")
    return out_csv

def select_best_seed_by_horizon(runs_df: pd.DataFrame, model_name: str, metric: str = "R2", ascending: bool = False):
    best_map = {}
    sub = runs_df[runs_df["model"] == model_name].copy()
    for h in sorted(sub["horizon"].unique()):
        s = sub[sub["horizon"] == h].copy().sort_values(metric, ascending=ascending).reset_index(drop=True)
        if len(s) == 0:
            continue
        best_map[int(h)] = {"seed": int(s.iloc[0]["seed"]), "metric_value": float(s.iloc[0][metric])}
    return best_map

def generate_best_seed_prediction_figures(best_seed_map: Dict[int, Dict[str, float]]):
    for h in HORIZONS:
        if h not in best_seed_map:
            continue
        seed = best_seed_map[h]["seed"]
        pred_csv = os.path.join(RESULT_DIR, f"{SCRIPT_TAG}_pred_seed{seed}_h{h}_details.csv")
        if not os.path.exists(pred_csv):
            continue
        df = pd.read_csv(pred_csv)
        out_path = os.path.join(FIG_DIR, f"{SCRIPT_TAG}_pred_bestseed_h{h}_seed{seed}.png")
        plot_pred_curve(
            y_true=df["y_true"].to_numpy(dtype=float),
            y_model=df["y_pred"].to_numpy(dtype=float),
            title=f"{MODEL_NAME} Prediction (best seed={seed}, h={h})",
            out_path=out_path,
            n_plot=300
        )
def run_one_seed(seed: int, save_fig: bool = False):
    set_seed(seed, deterministic=False)

    print(">>> Loading data")
    df = pd.read_excel(DATA_PATH, sheet_name=SHEET_NAME)
    df[TIME_COL] = pd.to_datetime(df[TIME_COL], errors="coerce")
    df = df.dropna(subset=[TIME_COL]).sort_values(TIME_COL).reset_index(drop=True)

    print(f"Number of rows: {len(df)}")
    print(f"Time range: {df[TIME_COL].min()} -> {df[TIME_COL].max()}")

    print(">>> Feature engineering v2 (enhanced)")
    df_feat = df.copy()
    df_feat = add_time_features(df_feat, TIME_COL)
    df_feat = add_domain_features(df_feat)

    raw_feature_candidates = [
        "sunradiation", "rainfall", "atmosphere", "winddirection",
        "windspeed", "humidity", "water temperature", "ph",
        "air temperature", "DO"
    ]
    diff_cols = [
        "DO", "water temperature", "ph", "atmosphere", "humidity",
        "windspeed", "air temperature", "sunradiation", "rainfall"
    ]
    rolling_cols = [
        "DO", "water temperature", "ph", "atmosphere", "humidity",
        "windspeed", "sunradiation", "air temperature"
    ]
    slope_cols = ["DO", "water temperature", "sunradiation", "windspeed", "air temperature"]

    df_feat = add_diff_features(df_feat, diff_cols)
    df_feat = add_rolling_features(df_feat, rolling_cols, windows=[3, 6, 12])
    df_feat = add_slope_features(df_feat, slope_cols, windows=[3, 6, 12])

    extra_cols = [
        c for c in df_feat.columns
        if c.startswith("hour_")
        or c.startswith("doy_")
        or c.startswith("diff_")
        or "_roll" in c
        or c.endswith("_sin")
        or c.endswith("_cos")
        or c.startswith("is_")
        or c in ["temp_gap", "sun_temp_interact", "rain_wind_interact", "do_temp_interact"]
        or "_slope" in c
    ]
    feature_cols = [c for c in raw_feature_candidates if c in df_feat.columns] + extra_cols
    feature_cols = list(dict.fromkeys(feature_cols))
    keep_cols = [TIME_COL, TARGET_COL] + feature_cols
    keep_cols = list(dict.fromkeys(keep_cols))
    df_feat = df_feat[keep_cols].copy()

    before_drop = len(df_feat)
    df_feat = df_feat.dropna(subset=feature_cols + [TARGET_COL]).reset_index(drop=True)
    after_drop = len(df_feat)

    print(f"Number of features: {len(feature_cols)}")
    print(f"Example features: {feature_cols[:10]} ...")
    print(f"Rows dropped due to missing feature values: {before_drop - after_drop}")

    print(">>> Chronological data split")
    train_df, val_df, test_df = split_by_time(df_feat, TIME_COL, TRAIN_END, VAL_END)
    print(f"train: {len(train_df)}, val: {len(val_df)}, test: {len(test_df)}")

    df_feat = df_feat.sort_values(TIME_COL).drop_duplicates(subset=[TIME_COL], keep="last").reset_index(drop=True)
    do_map = df_feat.set_index(TIME_COL)[TARGET_COL]

    X_train, y_train, T_train = make_supervised_multi_h(train_df, feature_cols, TARGET_COL, LOOKBACK_L, HORIZONS, TIME_COL)
    X_val, y_val, T_val = make_supervised_multi_h(val_df, feature_cols, TARGET_COL, LOOKBACK_L, HORIZONS, TIME_COL)
    X_test, y_test, T_test = make_supervised_multi_h(test_df, feature_cols, TARGET_COL, LOOKBACK_L, HORIZONS, TIME_COL)
    print(f"X_train={X_train.shape} X_val={X_val.shape} X_test={X_test.shape}")

    Ntr, L, F = X_train.shape
    Nva = X_val.shape[0]
    Nte = X_test.shape[0]
    scaler_x = StandardScaler()
    X_train_s = scaler_x.fit_transform(X_train.reshape(-1, F)).reshape(Ntr, L, F).astype(np.float32)
    X_val_s = scaler_x.transform(X_val.reshape(-1, F)).reshape(Nva, L, F).astype(np.float32)
    X_test_s = scaler_x.transform(X_test.reshape(-1, F)).reshape(Nte, L, F).astype(np.float32)

    y_t_train = pd.Series(T_train).map(do_map).to_numpy(dtype=np.float32)
    y_t_val = pd.Series(T_val).map(do_map).to_numpy(dtype=np.float32)
    y_t_test = pd.Series(T_test).map(do_map).to_numpy(dtype=np.float32)
    if np.isnan(y_t_train).any() or np.isnan(y_t_val).any() or np.isnan(y_t_test).any():
        raise ValueError("NaN values occurred when mapping do_map; check the time column and duplicate timestamps.")

    r_train = (y_train - y_t_train[:, None]).astype(np.float32)
    r_val = (y_val - y_t_val[:, None]).astype(np.float32)

    pred_r_test, weights_test, best_val, best_epoch, n_params, infer_info = train_predict_multi_h(
        X_train_s, r_train, X_val_s, r_val, X_test_s, seed=seed
    )
    y_pred = y_t_test[:, None] + pred_r_test

    if FUSION_MODE in {"shared_gate", "ha_fusion", "dynamic_ha_fusion"}:
        weights_csv = export_scale_weights(seed, T_test, weights_test)
        print(f">>> scale weights exported: {weights_csv}")

    rows_metrics = []
    rows_fp = []

    for hi, h in enumerate(HORIZONS):
        y_test_h = y_test[:, hi]
        y_pred_h = y_pred[:, hi]
        naive_pred_h = y_t_test.copy()

        naive_m = evaluate(y_test_h, naive_pred_h)
        model_m = evaluate(y_test_h, y_pred_h)
        print(f"[h={h}] Naive: {naive_m}")
        print(f"[h={h}] {MODEL_NAME}: {model_m}")

        if EXPORT_DETAIL_FOR_ALL_SEEDS:
            out_prefix = os.path.join(RESULT_DIR, f"{SCRIPT_TAG}_error_seed{seed}_h{h}")
            err, z, detail_csv, topk_csv, stats_csv = export_error_analysis(
                seed=seed, horizon=h, T_anchor=T_test, y_true=y_test_h, y_pred=y_pred_h, out_prefix=out_prefix
            )
            fig1 = os.path.join(FIG_ERR_DIR, f"{SCRIPT_TAG}_errdist_seed{seed}_h{h}.png")
            fig2 = os.path.join(FIG_ERR_DIR, f"{SCRIPT_TAG}_errseries_seed{seed}_h{h}.png")
            plot_error_distribution(err=err, z_th=ZSCORE_THRESHOLD, title=f"{MODEL_NAME} Error Distribution (h={h}, seed={seed})", out_path=fig1)
            plot_error_series(err=err, z=z, z_th=ZSCORE_THRESHOLD, title=f"{MODEL_NAME} Error Series (h={h}, seed={seed})", out_path=fig2, n_show=N_SHOW_ERROR_SERIES)
            print(f"[h={h}] Error analysis exported: {detail_csv} | {topk_csv} | {stats_csv}")

        rows_metrics.append({"seed": seed, "model": "Naive", "horizon": h, **naive_m})
        rows_metrics.append({"seed": seed, "model": MODEL_NAME, "horizon": h, **model_m})
        rows_fp.append({
            "seed": seed,
            "horizon": h,
            "data_path": DATA_PATH,
            "data_md5": file_md5(DATA_PATH),
            "data_mtime": datetime.datetime.fromtimestamp(os.path.getmtime(DATA_PATH)).isoformat() if os.path.exists(DATA_PATH) else "NA",
            "n_rows_after_drop": int(len(df_feat)),
            "train_len": int(len(train_df)),
            "val_len": int(len(val_df)),
            "test_len": int(len(test_df)),
            "X_train_shape": str(tuple(X_train.shape)),
            "X_val_shape": str(tuple(X_val.shape)),
            "X_test_shape": str(tuple(X_test.shape)),
            "n_features": int(len(feature_cols)),
            "lookback_l": LOOKBACK_L,
            "best_val_loss": float(best_val),
            "best_epoch": int(best_epoch),
            "lr": LR,
            "dropout": DROPOUT,
            "weight_decay": WEIGHT_DECAY,
            "branch_channels": str(BRANCH_CHANNELS),
            "scale_kernels": str(SCALE_KERNELS),
            "fusion_mode": FUSION_MODE,
            "params": int(n_params),
            "infer_ms_mean": float(infer_info["infer_ms_mean"]),
            "infer_ms_std": float(infer_info["infer_ms_std"]),
            "infer_batch_size": int(infer_info["infer_batch_size"]),
            "device": DEVICE,
        })

        pred_detail_csv = export_prediction_detail(seed=seed, horizon=h, T_anchor=T_test, y_true=y_test_h, y_pred=y_pred_h)
        print(f"[h={h}] Prediction detail exported: {pred_detail_csv}")

        if save_fig:
            p1 = os.path.join(FIG_DIR, f"{SCRIPT_TAG}_pred_h{h}_seed{seed}.png")
            p2 = os.path.join(FIG_DIR, f"{SCRIPT_TAG}_err_h{h}_seed{seed}.png")
            plot_pred_curve(y_true=y_test_h, y_model=y_pred_h,
                            title=f"{MODEL_NAME} Prediction (h={h}, seed={seed})", out_path=p1, n_plot=300)
            plot_error_bar(naive_metrics=naive_m, model_metrics=model_m,
                           title=f"{MODEL_NAME} Error Bar (h={h}, seed={seed})", out_path=p2)

    seed_res = pd.DataFrame(rows_metrics)
    seed_fp = pd.DataFrame(rows_fp)
    seed_res.to_csv(os.path.join(RESULT_DIR, f"{SCRIPT_TAG}_seed{seed}.csv"), index=False, encoding="utf-8-sig")
    return seed_res, seed_fp




# =========================================================
# 6) Mechanism analysis
# =========================================================
def plot_avg_weight_bar(summary_csv: str, out_path: str):
    if not os.path.exists(summary_csv):
        return
    df = pd.read_csv(summary_csv).sort_values("horizon")
    cols = [f"k{k}_mean_weight" for k in SCALE_KERNELS]
    labels = [f"k{k}" for k in SCALE_KERNELS]
    x = np.arange(len(labels))
    w = 0.35
    plt.figure(figsize=(8, 5))
    for i, (_, row) in enumerate(df.iterrows()):
        vals = [row[c] for c in cols]
        hz = int(row["horizon"])
        name = "1h" if hz == 6 else "2h" if hz == 12 else f"h={hz}"
        plt.bar(x + (i - 0.5) * w, vals, w, label=name)
    plt.xticks(x, labels)
    plt.ylabel("Average weight")
    plt.title("Average scale weights by horizon")
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()

def plot_avg_weight_heatmap(summary_csv: str, out_path: str):
    if not os.path.exists(summary_csv):
        return
    df = pd.read_csv(summary_csv).sort_values("horizon")
    data = np.array([[df.iloc[i][f"k{k}_mean_weight"] for k in SCALE_KERNELS] for i in range(len(df))], dtype=float)
    plt.figure(figsize=(6, 3.5))
    plt.imshow(data, aspect="auto")
    plt.colorbar(label="Weight")
    plt.xticks(np.arange(len(SCALE_KERNELS)), [f"k{k}" for k in SCALE_KERNELS])
    plt.yticks(np.arange(len(df)), [f"h={int(h)}" for h in df["horizon"]])
    plt.title("Average scale weights heatmap")
    for i in range(data.shape[0]):
        for j in range(data.shape[1]):
            plt.text(j, i, f"{data[i,j]:.3f}", ha="center", va="center")
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()

def plot_weight_boxplot(weight_detail_paths: Dict[int, str], out_path: str):
    data, labels = [], []
    for horizon in sorted(weight_detail_paths.keys()):
        path = weight_detail_paths[horizon]
        if not os.path.exists(path):
            continue
        df = pd.read_csv(path)
        for k in SCALE_KERNELS:
            col = f"k{k}"
            if col in df.columns:
                vals = df[col].dropna().to_numpy(dtype=float)
                if len(vals):
                    data.append(vals)
                    labels.append(f"{('1h' if horizon==6 else '2h' if horizon==12 else f'h={horizon}')}-{col}")
    if not data:
        return
    plt.figure(figsize=(10, 4.5))
    plt.boxplot(data, tick_labels=labels, showfliers=False)
    plt.ylabel("Weight")
    plt.title("Distribution of dynamic fusion weights")
    plt.xticks(rotation=30)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()

def _merge_weight_error(weight_detail_csv: str, error_detail_csv: str):
    if not (os.path.exists(weight_detail_csv) and os.path.exists(error_detail_csv)):
        return None
    wdf = pd.read_csv(weight_detail_csv)
    edf = pd.read_csv(error_detail_csv)
    if "anchor_time" not in wdf.columns or "anchor_time" not in edf.columns:
        return None
    wdf["anchor_time"] = pd.to_datetime(wdf["anchor_time"])
    edf["anchor_time"] = pd.to_datetime(edf["anchor_time"])
    m = pd.merge(wdf, edf[["anchor_time", "error"]], on="anchor_time", how="inner")
    return m if len(m) > 0 else None

def plot_regime_weight_compare(weight_detail_csv: str, error_detail_csv: str, horizon: int, out_path: str):
    m = _merge_weight_error(weight_detail_csv, error_detail_csv)
    if m is None:
        return
    q = float(np.quantile(np.abs(m["error"].values), 0.7))
    m["regime"] = np.where(np.abs(m["error"].values) >= q, "volatile", "stable")
    means = m.groupby("regime")[[f"k{k}" for k in SCALE_KERNELS]].mean()
    if means.empty:
        return
    x = np.arange(len(SCALE_KERNELS))
    w = 0.35
    plt.figure(figsize=(8, 4.5))
    for i, regime in enumerate(["stable", "volatile"]):
        if regime not in means.index:
            continue
        vals = [means.loc[regime, f"k{k}"] for k in SCALE_KERNELS]
        plt.bar(x + (i - 0.5) * w, vals, w, label=regime)
    plt.xticks(x, [f"k{k}" for k in SCALE_KERNELS])
    plt.ylabel("Average weight")
    plt.title(f"Stable vs volatile weights (h={horizon})")
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()

def plot_error_group_weight_compare(weight_detail_csv: str, error_detail_csv: str, horizon: int, out_path: str):
    m = _merge_weight_error(weight_detail_csv, error_detail_csv)
    if m is None:
        return
    ae = np.abs(m["error"].values)
    q_low = float(np.quantile(ae, 0.3))
    q_high = float(np.quantile(ae, 0.7))
    m = m.assign(group=np.where(ae <= q_low, "small-error", np.where(ae >= q_high, "large-error", "mid")))
    m = m[m["group"].isin(["small-error", "large-error"])]
    means = m.groupby("group")[[f"k{k}" for k in SCALE_KERNELS]].mean()
    if means.empty:
        return
    x = np.arange(len(SCALE_KERNELS))
    w = 0.35
    plt.figure(figsize=(8, 4.5))
    for i, grp in enumerate(["small-error", "large-error"]):
        if grp not in means.index:
            continue
        vals = [means.loc[grp, f"k{k}"] for k in SCALE_KERNELS]
        plt.bar(x + (i - 0.5) * w, vals, w, label=grp)
    plt.xticks(x, [f"k{k}" for k in SCALE_KERNELS])
    plt.ylabel("Average weight")
    plt.title(f"Small-error vs large-error weights (h={horizon})")
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()

def export_mechanism_report(summary_csv: str, stability_csv: str, weights_summary_csv: str, out_md: str, seed_note: str = "seed42"):
    lines = ["# MS-TCN+DHF+CRM mechanism report", ""]
    if os.path.exists(summary_csv):
        lines += ["## Summary", "", pd.read_csv(summary_csv).to_markdown(index=False), ""]
    if os.path.exists(stability_csv):
        lines += ["## Seed stability", "", pd.read_csv(stability_csv).to_markdown(index=False), ""]
    if os.path.exists(weights_summary_csv):
        lines += [f"## Average scale weights ({seed_note})", "", pd.read_csv(weights_summary_csv).to_markdown(index=False), ""]
    lines += ["## Interpretation", "", "- Dynamic fusion remains dominated by k7 while preserving non-zero contribution from shorter scales.", "- Global average weight differences across horizons may be limited; the main value comes from conditional, input-dependent scale selection."]
    Path(out_md).write_text("\n".join(lines), encoding="utf-8")

def run_best_seed_mechanism_analysis(best_seed_map: Dict[int, Dict[str, float]]):
    rows = []
    for h in HORIZONS:
        if h not in best_seed_map:
            continue
        seed = best_seed_map[h]["seed"]
        path = os.path.join(RESULT_DIR, f"{SCRIPT_TAG}_weights_seed{seed}_summary.csv")
        if not os.path.exists(path):
            continue
        df = pd.read_csv(path)
        sub = df[df["horizon"] == h]
        if len(sub) == 0:
            continue
        row = sub.iloc[0].to_dict()
        row["seed"] = seed
        rows.append(row)
    if not rows:
        return
    weights_summary_csv = os.path.join(MECH_DIR, f"{SCRIPT_TAG}_weights_bestseed_summary.csv")
    pd.DataFrame(rows).to_csv(weights_summary_csv, index=False, encoding="utf-8-sig")

    summary_csv = os.path.join(RESULT_DIR, f"{SCRIPT_TAG}_summary.csv")
    stability_csv = os.path.join(RESULT_DIR, f"{SCRIPT_TAG}_seed_stability.csv")
    weight_detail_paths = {h: os.path.join(RESULT_DIR, f"{SCRIPT_TAG}_weights_seed{best_seed_map[h]['seed']}_h{h}_details.csv") for h in HORIZONS if h in best_seed_map}
    error_detail_paths = {h: os.path.join(RESULT_DIR, f"{SCRIPT_TAG}_error_seed{best_seed_map[h]['seed']}_h{h}_details.csv") for h in HORIZONS if h in best_seed_map}

    plot_avg_weight_bar(weights_summary_csv, os.path.join(MECH_DIR, f"{SCRIPT_TAG}_avg_weight_bar_bestseed.png"))
    plot_avg_weight_heatmap(weights_summary_csv, os.path.join(MECH_DIR, f"{SCRIPT_TAG}_avg_weight_heatmap_bestseed.png"))
    plot_weight_boxplot(weight_detail_paths, os.path.join(MECH_DIR, f"{SCRIPT_TAG}_weight_boxplot_bestseed.png"))
    for h in HORIZONS:
        if h not in best_seed_map:
            continue
        seed = best_seed_map[h]["seed"]
        if h in weight_detail_paths and h in error_detail_paths:
            plot_regime_weight_compare(weight_detail_paths[h], error_detail_paths[h], h, os.path.join(MECH_DIR, f"{SCRIPT_TAG}_stable_vs_volatile_h{h}_bestseed_seed{seed}.png"))
            plot_error_group_weight_compare(weight_detail_paths[h], error_detail_paths[h], h, os.path.join(MECH_DIR, f"{SCRIPT_TAG}_small_vs_large_error_h{h}_bestseed_seed{seed}.png"))
    export_mechanism_report(summary_csv, stability_csv, weights_summary_csv, os.path.join(MECH_DIR, f"{SCRIPT_TAG}_mechanism_report_bestseed.md"), seed_note="best seeds by horizon")
    print(f">>> mechanism dir: {MECH_DIR}")

# =========================================================
# 6) Main workflow
# =========================================================
def main():
    all_runs, all_fp = [], []
    print("=" * 100)
    print(f">>> {MODEL_NAME} | fusion_mode={FUSION_MODE} | device={DEVICE}")
    print("=" * 100)

    for seed in SEED_LIST:
        print("\n" + "#" * 100)
        print(f">>> Starting seed={seed}")
        seed_runs, seed_fp = run_one_seed(seed, save_fig=(seed in SAVE_FIG_FOR_SEEDS))
        all_runs.append(seed_runs)
        all_fp.append(seed_fp)

    runs_df = pd.concat(all_runs, ignore_index=True)
    fp_df = pd.concat(all_fp, ignore_index=True)

    runs_csv = os.path.join(RESULT_DIR, f"{SCRIPT_TAG}_runs.csv")
    fp_csv = os.path.join(RESULT_DIR, f"{SCRIPT_TAG}_complexity_raw.csv")
    runs_df.to_csv(runs_csv, index=False, encoding="utf-8-sig")
    fp_df.to_csv(fp_csv, index=False, encoding="utf-8-sig")

    summary_rows = []
    for model in runs_df["model"].unique():
        for h in sorted(runs_df["horizon"].unique()):
            sub = runs_df[(runs_df["model"] == model) & (runs_df["horizon"] == h)]
            summary_rows.append({
                "model": model,
                "horizon": int(h),
                "MAE_mean": float(sub["MAE"].mean()),
                "MAE_std": float(sub["MAE"].std(ddof=1)) if len(sub) > 1 else 0.0,
                "RMSE_mean": float(sub["RMSE"].mean()),
                "RMSE_std": float(sub["RMSE"].std(ddof=1)) if len(sub) > 1 else 0.0,
                "R2_mean": float(sub["R2"].mean()),
                "R2_std": float(sub["R2"].std(ddof=1)) if len(sub) > 1 else 0.0,
                "n_seeds": int(len(sub)),
            })
    summary_df = pd.DataFrame(summary_rows).sort_values(["horizon", "model"]).reset_index(drop=True)
    summary_csv = os.path.join(RESULT_DIR, f"{SCRIPT_TAG}_summary.csv")
    summary_df.to_csv(summary_csv, index=False, encoding="utf-8-sig")

    unified_df = build_unified_1h_2h_table(summary_df)
    unified_csv = os.path.join(RESULT_DIR, f"{SCRIPT_TAG}_unified_1h_2h.csv")
    unified_df.to_csv(unified_csv, index=False, encoding="utf-8-sig")

    stability_df = build_seed_stability_table(runs_df)
    stability_csv = os.path.join(RESULT_DIR, f"{SCRIPT_TAG}_seed_stability.csv")
    stability_df.to_csv(stability_csv, index=False, encoding="utf-8-sig")

    complexity_df = build_complexity_table(fp_df)
    complexity_csv = os.path.join(RESULT_DIR, f"{SCRIPT_TAG}_complexity.csv")
    complexity_df.to_csv(complexity_csv, index=False, encoding="utf-8-sig")

    print("\n" + "=" * 100)
    print(">>> Fusion compare completed")
    print(f">>> runs: {runs_csv}")
    print(f">>> summary: {summary_csv}")
    print(f">>> unified: {unified_csv}")
    print(f">>> stability: {stability_csv}")
    print(f">>> complexity: {complexity_csv}")
    print("\nSummary preview:")
    print(summary_df)
    print("\nUnified preview:")
    print(unified_df)

    best_seed_map = select_best_seed_by_horizon(runs_df=runs_df, model_name=MODEL_NAME, metric=BEST_SEED_METRIC, ascending=BEST_SEED_ASC)
    print(f"\n>>> Best seed by horizon: {best_seed_map}")
    generate_best_seed_prediction_figures(best_seed_map)

    if FUSION_MODE == "dynamic_ha_fusion":
        run_best_seed_mechanism_analysis(best_seed_map)


if __name__ == "__main__":
    main()
