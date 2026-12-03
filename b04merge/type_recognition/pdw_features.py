"""Generic PDW encodings shared by the v2 training and inference scripts.

The encodings are deliberately type-agnostic:
  - PW is expanded on a dense RBF grid, so shifted PW centres are still covered;
  - RF is expanded with Fourier features at several MHz periods, so channel changes
    are learnable rather than hard-coded;
  - each sequence gets a PW histogram, PW minimum, and RF mean/std, which lets the
    network learn the low-PW anchor and RF-band occupancy from labels.
"""
import math

import torch

PW_CENTERS = torch.linspace(0.2, 3.0, 29)
PW_SIGMA = 0.06
PW_HIST_CENTERS = torch.linspace(0.2, 3.0, 15)
PW_HIST_SIGMA = 0.10
RF_PERIODS = torch.tensor([0.2, 0.5, 1.0, 2.0, 5.0, 10.0, 20.0])
# RF is in MHz (e.g. 28877.5 .. 35432.5); bands are 0.5 GHz wide.
RF_BANDS = torch.linspace(28500.0, 35500.0, 15)
RF_BAND_SIGMA = 500.0
SEQ_DIM = 15 + 1 + 2 + 15  # RF band histogram + PW min + RF mean/std + PW histogram
INPUT_SIZE = 4 + 29 + 14 + 15 + SEQ_DIM  # base + PW RBF + RF Fourier + per-pulse RF bands + sequence stats


def build_pdw_features(base, raw, valid, pw_mean, pw_scale, rf_mean, rf_scale):
    """base: normalized (B,L,4); raw: raw (B,L,4) [toa, RF, PW, PA]; valid: (B,L) bool."""
    device = base.device
    rf = raw[..., 1]
    pw = raw[..., 2]
    centers = PW_CENTERS.to(device)
    hist_centers = PW_HIST_CENTERS.to(device)
    periods = RF_PERIODS.to(device)

    pw_rbf = torch.exp(-((pw.unsqueeze(-1) - centers) / PW_SIGMA) ** 2)

    # RF is ~30,000 MHz; compute the phase in float64 and reduce modulo one period
    # so float32 sine/cosine does not lose the fine channel structure.
    rf_frac = torch.remainder(rf.double().unsqueeze(-1) / periods.double(), 1.0)
    angle = 2 * math.pi * rf_frac
    rf_fourier = torch.cat([torch.sin(angle), torch.cos(angle)], dim=-1).to(base.dtype)

    bands = RF_BANDS.to(device)
    rf_band = torch.exp(-((rf.unsqueeze(-1) - bands) / RF_BAND_SIGMA) ** 2)

    valid_f = valid.to(base.dtype)
    count = valid_f.sum(dim=1).clamp_min(1.0)
    pw_min = pw.masked_fill(~valid, 1e9).min(dim=1).values
    pw_min_feature = ((pw_min - pw_mean) / pw_scale).unsqueeze(-1)

    soft = torch.exp(-((pw.unsqueeze(-1) - hist_centers) / PW_HIST_SIGMA) ** 2)
    hist = (soft * valid_f.unsqueeze(-1)).sum(dim=1) / count.unsqueeze(-1)

    rf_band_hist = (rf_band * valid_f.unsqueeze(-1)).sum(dim=1) / count.unsqueeze(-1)

    rf_seq_mean = (rf * valid_f).sum(dim=1) / count
    rf_var = (((rf - rf_seq_mean.unsqueeze(1)) ** 2) * valid_f).sum(dim=1) / count
    rf_seq_std = torch.sqrt(rf_var.clamp_min(0.0))
    rf_stats = torch.stack([(rf_seq_mean - rf_mean) / rf_scale,
                            rf_seq_std / rf_scale], dim=-1)

    sequence_features = torch.cat([rf_band_hist, pw_min_feature, rf_stats, hist], dim=-1)
    sequence_features = sequence_features.unsqueeze(1).expand(-1, base.shape[1], -1)
    return torch.cat([base, pw_rbf, rf_fourier, rf_band, sequence_features], dim=-1)
