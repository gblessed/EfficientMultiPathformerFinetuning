"""Contextual SOS embedding extraction for facility-location selection."""

from __future__ import annotations

import gc
from pathlib import Path

import numpy as np
import torch
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

from multiscenario_direct_training_first_step_residual import (
    FirstStepResidualPathDecoder,
    load_best_checkpoint,
)


@torch.inference_mode()
def extract_contextual_sos_embeddings(
    standardized_prompts,
    checkpoint,
    *,
    hidden_dim=1024,
    n_layers=12,
    n_heads=8,
    batch_size=128,
    device=None,
):
    """Return the pretrained backbone hidden state at the SOS path token."""
    checkpoint = Path(checkpoint)
    if not checkpoint.exists():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint}")
    if batch_size < 1:
        raise ValueError("batch_size must be at least 1")
    if not standardized_prompts:
        raise ValueError("standardized_prompts must not be empty")

    torch_device = torch.device(
        device if device is not None else ("cuda" if torch.cuda.is_available() else "cpu")
    )
    prompt_dim = int(standardized_prompts[0].numel())
    model = FirstStepResidualPathDecoder(
        prompt_dim=prompt_dim,
        hidden_dim=hidden_dim,
        n_layers=n_layers,
        n_heads=n_heads,
    ).to(torch_device)
    load_best_checkpoint(model, str(checkpoint))
    model.eval()

    chunks = []
    for start in range(0, len(standardized_prompts), batch_size):
        prompt = torch.stack(
            standardized_prompts[start : start + batch_size], dim=0
        ).to(torch_device)
        batch = len(prompt)
        sos_path = torch.zeros((batch, 1, 7), dtype=torch.float32, device=torch_device)
        sos_interaction = torch.full(
            (batch, 1, 4), -1.0, dtype=torch.float32, device=torch_device
        )
        hidden, _ = model.backbone.forward_hidden(prompt, sos_path, sos_interaction)
        chunks.append(hidden[:, 0, :].cpu().numpy().astype(np.float32))

    embeddings = np.concatenate(chunks, axis=0)
    del model
    gc.collect()
    if torch_device.type == "cuda":
        torch.cuda.empty_cache()
    return embeddings


def reduce_contextual_embeddings(
    embeddings,
    *,
    pca_variance=0.95,
    pca_fit_sample_size=10_000,
    seed=42,
):
    """Standardize, sample-fit PCA, transform all users, and L2-normalize."""
    values = np.asarray(embeddings, dtype=np.float32)
    if values.ndim != 2 or len(values) == 0:
        raise ValueError("embeddings must be a non-empty two-dimensional array")
    if not 0 < pca_variance <= 1:
        raise ValueError("pca_variance must lie in (0, 1]")
    if pca_fit_sample_size < 2:
        raise ValueError("pca_fit_sample_size must be at least 2")

    standardized = StandardScaler().fit_transform(values).astype(np.float32)
    fit_count = min(int(pca_fit_sample_size), len(standardized))
    if fit_count < len(standardized):
        rng = np.random.default_rng(seed)
        fit_indices = np.sort(rng.choice(len(standardized), fit_count, replace=False))
        fit_values = standardized[fit_indices]
    else:
        fit_values = standardized

    if pca_variance < 1.0 and len(fit_values) > 1:
        reducer = PCA(n_components=pca_variance, svd_solver="full")
        reducer.fit(fit_values)
        reduced = reducer.transform(standardized).astype(np.float32)
        retained_variance = float(reducer.explained_variance_ratio_.sum())
    else:
        reduced = standardized
        retained_variance = 1.0

    norms = np.linalg.norm(reduced, axis=1, keepdims=True)
    reduced /= np.maximum(norms, 1e-8)
    metadata = {
        "embedding_raw_dimension": int(values.shape[1]),
        "embedding_reduced_dimension": int(reduced.shape[1]),
        "embedding_pca_variance_target": float(pca_variance),
        "embedding_pca_variance_retained_on_fit_sample": retained_variance,
        "embedding_pca_fit_sample_size": int(fit_count),
        "embedding_postprocess": "standardize_then_pca_then_l2_normalize",
    }
    return reduced, metadata
