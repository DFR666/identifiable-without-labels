"""E42: zero-shot scores of a third independent model family (Bird-MAE, fine-tuned on BirdSet XCL,
HuggingFace DBD-research-group/BirdMAE-XCL) on the three external collections (CEB, WUS, Kenya).

BirdMAE-XCL is a masked-autoencoder ViT (base, 12 layers, 768-d) fine-tuned on BirdSet XCL with a
9,736-way classifier whose labels are eBird codes; it is a different architecture and training
recipe from BirdNET (CNN/spectrogram, multi-label sigmoid) and Perch (CNN, sigmoid).

Preprocessing follows the model's own feature extractor: 32 kHz mono, 5 s, per-clip mean removal,
Kaldi fbank (128 mel, 10 ms shift), pad to 512 frames, standardise.  Clips are the same as in the
existing score tables: CEB target clips at the stored start times and the first 5 s of every focal
source recording; WUS and Kenya every second 5 s clip of each recording (t = 0, 10, ...).

Writes outputs/e42_ceb_birdmae.npz, e42_wus_birdmae.npz, e42_kenya_birdmae.npz.
"""
import json
import os
import time

import numpy as np
import pandas as pd
import soundfile as sf
import torch

from e16_ceb_scores import read_clip, species_maps as ceb_species_maps
from e20_wus_scores import iter_5s

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "outputs")
MODEL_DIR = os.path.join(ROOT, "models", "birdmae_xcl")
BATCH = 64

_loaded = {}


def load_model():
    if _loaded:
        return _loaded["fe"], _loaded["model"], _loaded["code2idx"]
    from transformers import AutoFeatureExtractor
    from transformers.dynamic_module_utils import get_class_from_dynamic_module
    from safetensors.torch import load_file
    fe = AutoFeatureExtractor.from_pretrained(MODEL_DIR, trust_remote_code=True)
    Cls = get_class_from_dynamic_module("modeling_bird_mae.BirdMAEForSequenceClassification", MODEL_DIR)
    Cfg = get_class_from_dynamic_module("configuration_bird_mae.BirdMAEConfig", MODEL_DIR)
    cfg = Cfg.from_pretrained(MODEL_DIR)
    model = Cls(cfg)
    model.load_state_dict(load_file(os.path.join(MODEL_DIR, "model.safetensors")))
    model.eval().cuda()
    id2 = cfg.id2label
    code2idx = {}
    for k, v in id2.items():
        code2idx.setdefault(str(v), int(k))
    _loaded.update(fe=fe, model=model, code2idx=code2idx)
    print("model loaded; classes", len(code2idx), flush=True)
    return fe, model, code2idx


@torch.no_grad()
def score(waves, cols):
    """waves: list of 5 s float32 arrays at 32 kHz; cols: column indices into the 9736 logits."""
    fe, model, _ = load_model()
    out = np.zeros((len(waves), len(cols)), dtype=np.float32)
    for i in range(0, len(waves), BATCH):
        x = np.stack(waves[i:i + BATCH]).astype(np.float32)
        f = fe(x).cuda()
        logits = model(input_values=f).logits
        out[i:i + len(x)] = logits[:, cols].float().cpu().numpy()
    return out


def codes_to_cols(codes, code2idx):
    miss = [c for c in codes if c not in code2idx]
    if miss:
        print("unmapped codes dropped:", miss, flush=True)
    cols = [code2idx[c] for c in codes if c in code2idx]
    return cols, [i for i, c in enumerate(codes) if c in code2idx]


def run_ceb():
    _, _, code2idx = load_model()
    z = np.load(os.path.join(OUT, "e16_ceb_scores.npz"), allow_pickle=True)
    species = [str(s) for s in z["species"]]
    te = pd.read_csv(os.path.join(ROOT, "data", "ceb", "test_soundscape.csv"))
    code = {}
    for s, g in te[te.scientific_name.isin(species)].groupby("scientific_name"):
        code[s] = str(g.ebird_code_multilabel.iloc[0]).split("|")[0]
    codes = [code[s] for s in species]
    cols, _ = codes_to_cols(codes, code2idx)
    print("CEB mapped", len(cols), "of", len(species), flush=True)
    tgt_files = [str(f) for f in z["tgt_files"]]
    tgt_start = z["tgt_start"]
    src_files = [str(f) for f in z["src_files"]]
    t0 = time.time()
    waves = [read_clip(os.path.join(ROOT, "data", "ceb", "test_soundscape", f), float(s), 5.0, 32000)
             for f, s in zip(tgt_files, tgt_start)]
    T = score(waves, cols)
    print("CEB target", T.shape, round(time.time() - t0, 1), "s", flush=True)
    t0 = time.time()
    waves = [read_clip(os.path.join(ROOT, "data", "ceb", "train_xenocanto", f), 0.0, 5.0, 32000) for f in src_files]
    S = score(waves, cols)
    print("CEB source", S.shape, round(time.time() - t0, 1), "s", flush=True)
    np.savez_compressed(os.path.join(OUT, "e42_ceb_birdmae.npz"), species=np.array(species), codes=np.array(codes),
                        bm_t=T, bm_s=S, Yt=z["Yt"], Ys=z["Ys"])


def run_soundscapes(name, audio_dir, ann_csv, files, codes, out_name, per_file_counts=None):
    _, _, code2idx = load_model()
    cols, keep_idx = codes_to_cols(codes, code2idx)
    kept = [codes[i] for i in keep_idx]
    t0 = time.time()
    blocks = []
    counts = []
    for f in files:
        waves = [y for k, y in enumerate(iter_5s(os.path.join(audio_dir, f))) if k % 2 == 0]
        counts.append(len(waves))
        blocks.append(score(waves, cols))
        print(f"  {f} {len(waves)} clips {round(time.time()-t0,1)}s", flush=True)
    X = np.vstack(blocks)
    print(name, X.shape, round(time.time() - t0, 1), "s", flush=True)
    np.savez_compressed(os.path.join(OUT, out_name), species=np.array(kept), files=np.array(files),
                        counts=np.array(counts), logits=X)


def run_wus():
    z = np.load(os.path.join(OUT, "e20_wus_scores.npz"), allow_pickle=True)
    codes = [str(c) for c in z["codes"]]
    ann = pd.read_csv(os.path.join(ROOT, "data", "wus", "annotations.csv"))
    files = sorted(ann.Filename.unique())
    run_soundscapes("WUS", os.path.join(ROOT, "data", "wus", "soundscape_data"), None, files, codes, "e42_wus_birdmae.npz")


def run_kenya():
    z = np.load(os.path.join(OUT, "e34_kenya_scores.npz"), allow_pickle=True)
    codes = [str(c) for c in z["codes"]]
    ann = pd.read_csv(os.path.join(ROOT, "data", "kenya", "annotations.csv"))
    files = sorted(ann.Filename.unique())
    run_soundscapes("Kenya", os.path.join(ROOT, "data", "kenya", "soundscape_data"), None, files, codes, "e42_kenya_birdmae.npz")


if __name__ == "__main__":
    import sys
    what = sys.argv[1] if len(sys.argv) > 1 else "ceb"
    if what == "ceb":
        run_ceb()
    elif what == "wus":
        run_wus()
    elif what == "kenya":
        run_kenya()
