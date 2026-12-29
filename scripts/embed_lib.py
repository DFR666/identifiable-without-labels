"""Shared embedding extraction helpers (BirdNET v2.4 penultimate 1024-d + Perch v2 1536-d).

Author: Fengrui Dong
"""
import os

import librosa
import numpy as np
import onnxruntime as ort
import soundfile as sf

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BN_MODEL = os.path.join(ROOT, "models", "birdnet_v24_fp32_emb.onnx")
PC_MODEL = os.path.join(ROOT, "models", "perch_v2_no_dft.onnx")


def _sess(path):
    so = ort.SessionOptions()
    so.log_severity_level = 3
    n = int(os.environ.get("ORT_THREADS", "0") or 0)
    so.intra_op_num_threads = n if n > 0 else (os.cpu_count() or 4)
    return ort.InferenceSession(path, so, providers=["CPUExecutionProvider"])


def load_audio(path, sr_target):
    y, sr = sf.read(path, dtype="float32", always_2d=False)
    if y.ndim > 1:
        y = y.mean(axis=1)
    if sr != sr_target:
        y = librosa.resample(y, orig_sr=sr, target_sr=sr_target)
    return y.astype(np.float32)


def windows(y, win, hop):
    if len(y) < win:
        y = np.pad(y, (0, win - len(y)))
    if len(y) == win:
        return y[None, :]
    idx = list(range(0, len(y) - win + 1, hop))
    if idx[-1] + win < len(y) and (len(y) - win) - idx[-1] > win // 4:
        idx.append(len(y) - win)
    return np.stack([y[i:i + win] for i in idx])


class Embedder:
    def __init__(self, birdnet=True, perch=True):
        self.bn = _sess(BN_MODEL) if birdnet else None
        self.pc = _sess(PC_MODEL) if perch else None

    def birdnet(self, y48, batch=8):
        """y48: float32 @48k. Returns window-level emb [W,1024], logits [W,6522]."""
        xs = windows(y48, 144000, 72000)
        embs, logs = [], []
        for i in range(0, len(xs), batch):
            o = self.bn.run(["output", "penultimate"], {"input": xs[i:i + batch]})
            logs.append(o[0])
            embs.append(o[1])
        return np.concatenate(embs), np.concatenate(logs), len(xs)

    def perch(self, y32, batch=4):
        """y32: float32 @32k. Returns window-level emb [W,1536], logits [W,14795]."""
        xs = windows(y32, 160000, 80000)
        embs, logs = [], []
        for i in range(0, len(xs), batch):
            o = self.pc.run(["embedding", "label"], {"inputs": xs[i:i + batch]})
            embs.append(o[0])
            logs.append(o[1])
        return np.concatenate(embs), np.concatenate(logs), len(xs)
