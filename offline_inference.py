"""Offline programmatic inference wrapper for ChordMini (ChordNet 2E1D & Retrained BTC).

Returns full per-frame softmax probability matrices `(T, 170)` for beat-synchronized
decoding, key-aware diatonic smoothing, and multi-model / multi-stem ensembling.
Compatible with PyTorch 2.x (CUDA / MPS / CPU), NumPy 2.x, and librosa 0.10+.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Tuple

import librosa
import numpy as np
import torch
import torch.nn.functional as F

from src.models.btc_model import create_btc_model
from src.models.chord_net import ChordNet
from src.models.common.config import get_btc_config


def select_device(device: Optional[str] = None) -> torch.device:
    if device:
        return torch.device(device)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def extract_cqt_features(
    audio_path: str,
    sr_target: int = 22050,
    inst_len: float = 10.0,
    n_bins: int = 144,
    bins_per_octave: int = 24,
    hop_length: int = 2048,
    seq_len: int = 108,
) -> Tuple[np.ndarray, float, float]:
    wav, sr = librosa.load(audio_path, sr=sr_target, mono=True)
    if wav.size == 0:
        raise ValueError(f"Audio file is empty: {audio_path}")

    chunk_samples = int(sr_target * inst_len)
    chunks: List[np.ndarray] = []
    pos = 0
    while len(wav) > pos + chunk_samples:
        chunks.append(
            librosa.cqt(
                y=wav[pos : pos + chunk_samples],
                sr=sr,
                n_bins=n_bins,
                bins_per_octave=bins_per_octave,
                hop_length=hop_length,
            )
        )
        pos += chunk_samples

    tail = wav[pos:]
    if len(tail) > 0:
        if len(tail) < hop_length:
            tail = np.pad(tail, (0, hop_length - len(tail)))
        chunks.append(
            librosa.cqt(
                y=tail,
                sr=sr,
                n_bins=n_bins,
                bins_per_octave=bins_per_octave,
                hop_length=hop_length,
            )
        )

    feature = chunks[0] if len(chunks) == 1 else np.concatenate(chunks, axis=1)
    feature = np.log(np.abs(feature) + 1e-6)
    time_unit = float(hop_length) / float(sr_target)
    song_length_second = float(len(wav)) / float(sr_target)
    return feature, time_unit, song_length_second


def _build_chordnet_from_state_dict(sd: Dict[str, torch.Tensor]) -> ChordNet:
    f_layers = sorted({int(k.split(".")[4]) for k in sd if k.startswith("transformer.encoder_f.0.attn_layer.")})
    t_layers = sorted({int(k.split(".")[4]) for k in sd if k.startswith("transformer.encoder_t.0.attn_layer.")})
    d_layers = sorted({int(k.split(".")[3]) for k in sd if k.startswith("transformer.decoder.attn_layer1.")})
    f_dim = int(sd["transformer.encoder_f.0.attn_layer.0.out_proj.weight"].shape[0])
    n_classes, n_freq = int(sd["fc.weight"].shape[0]), int(sd["fc.weight"].shape[1])
    n_group = max(1, n_freq // f_dim)
    return ChordNet(
        n_freq=n_freq,
        n_classes=n_classes,
        n_group=n_group,
        f_layer=max(1, len(f_layers)),
        f_head=8,
        t_layer=max(1, len(t_layers)),
        t_head=8,
        d_layer=max(1, len(d_layers)),
        d_head=8,
    )


def predict_chord_probs(
    audio_path: str,
    variant: str = "2e1d",
    model_file: Optional[str] = None,
    device: Optional[str] = None,
) -> Tuple[np.ndarray, Dict[int, str], float, float]:
    """Run strictly offline ChordMini inference and return framewise softmax probabilities.

    Args:
        audio_path: Path to audio file.
        variant: `"2e1d"` (ChordNet 2E1D distilled model) or `"btc"` (ChordMini retrained BTC).
        model_file: Optional custom checkpoint path.
        device: Optional torch device string.

    Returns:
        `(probs, idx_to_chord, time_unit, song_length_second)` where `probs` has shape `(T, 170)`.
    """
    repo_root = Path(__file__).resolve().parent
    v = (variant or "2e1d").strip().lower()
    if model_file:
        ckpt_path = Path(model_file)
    elif v in ("2e1d", "chordnet", "chordmini"):
        ckpt_path = repo_root / "checkpoints" / "2e1d_model_best.pth"
    elif v in ("btc", "btc_retrained", "chordmini_btc"):
        ckpt_path = repo_root / "checkpoints" / "btc_model_best.pth"
    else:
        raise ValueError(f"Unsupported ChordMini variant: {variant}")

    if not ckpt_path.is_file():
        raise FileNotFoundError(f"ChordMini checkpoint not found: {ckpt_path}")

    torch_device = select_device(device)
    ckpt = torch.load(str(ckpt_path), map_location=torch_device, weights_only=False)
    sd = ckpt.get("model_state_dict") or ckpt.get("model") or ckpt

    norm = ckpt.get("normalization") or {}
    mean_raw = norm.get("mean", ckpt.get("mean", -2.2280))
    std_raw = norm.get("std", ckpt.get("std", 1.7191))
    mean = float(mean_raw.item() if hasattr(mean_raw, "item") else mean_raw)
    std = float(std_raw.item() if hasattr(std_raw, "item") else std_raw)

    raw_itc = ckpt.get("idx_to_chord")
    if isinstance(raw_itc, dict):
        idx_to_chord = {int(k): str(val) for k, val in raw_itc.items()}
    elif isinstance(raw_itc, list):
        idx_to_chord = {i: str(val) for i, val in enumerate(raw_itc)}
    else:
        raise ValueError("Checkpoint missing idx_to_chord mapping.")

    if v in ("2e1d", "chordnet", "chordmini"):
        model = _build_chordnet_from_state_dict(sd).to(torch_device)
        model.load_state_dict(sd, strict=True)
    else:
        cfg = get_btc_config()
        model = create_btc_model(cfg).to(torch_device)
        model.load_state_dict(sd, strict=True)
    model.eval()

    feature, time_unit, song_length_second = extract_cqt_features(str(audio_path))
    feature = (feature.T - mean) / std  # (T, 144)

    seq_len = 108
    orig_frames = feature.shape[0]
    rem = orig_frames % seq_len
    pad_len = (seq_len - rem) if rem != 0 else 0
    if pad_len > 0:
        feature = np.pad(feature, ((0, pad_len), (0, 0)), mode="constant", constant_values=0.0)
    num_chunks = feature.shape[0] // seq_len

    prob_chunks: List[np.ndarray] = []
    with torch.no_grad():
        x_all = torch.tensor(feature, dtype=torch.float32, device=torch_device).unsqueeze(0)
        for t in range(num_chunks):
            chunk = x_all[:, seq_len * t : seq_len * (t + 1), :]
            out = model(chunk)
            logits = out[0] if isinstance(out, tuple) else out
            probs = F.softmax(logits, dim=-1).squeeze(0).detach().cpu().numpy()
            prob_chunks.append(probs)

    all_probs = np.concatenate(prob_chunks, axis=0)[:orig_frames]
    return all_probs.astype(np.float32), idx_to_chord, time_unit, song_length_second


def predict_chords(
    audio_path: str,
    variant: str = "2e1d",
    model_file: Optional[str] = None,
    device: Optional[str] = None,
) -> List[Tuple[float, float, str]]:
    probs, idx_to_chord, time_unit, song_length_second = predict_chord_probs(
        audio_path=audio_path,
        variant=variant,
        model_file=model_file,
        device=device,
    )
    if probs.shape[0] == 0:
        return []
    preds = np.argmax(probs, axis=-1).tolist()
    segments: List[Tuple[float, float, str]] = []
    start_time = 0.0
    prev = preds[0]
    for i in range(1, len(preds)):
        if preds[i] != prev:
            end_time = min(song_length_second, time_unit * i)
            if end_time > start_time:
                segments.append((round(start_time, 3), round(end_time, 3), idx_to_chord[prev]))
            start_time = end_time
            prev = preds[i]
    final_end = max(start_time, min(song_length_second, time_unit * len(preds)))
    if final_end > start_time:
        segments.append((round(start_time, 3), round(final_end, 3), idx_to_chord[prev]))
    return segments
