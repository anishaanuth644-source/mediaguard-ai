"""Multi-signal digital media manipulation detection and result generation module."""

import io
from datetime import datetime, timezone
from typing import Any, Dict, List

import cv2
import numpy as np
from PIL import Image

from utils.image_processor import encode_rgb_to_base64

EDITING_SOFTWARE_KEYWORDS = (
    "photoshop",
    "adobe",
    "gimp",
    "canva",
    "lightroom",
    "snapseed",
    "picsart",
    "pixlr",
    "illustrator",
    "affinity",
    "corel",
    "midjourney",
    "stable diffusion",
    "dall-e",
)


def compute_error_level_analysis(
    rgb_pil: Image.Image,
    rgb_array: np.ndarray,
    quality: int = 90,
    scale_factor: int = 16,
) -> Dict[str, Any]:
    """Perform Error Level Analysis (ELA) via JPEG re-compression comparison."""
    recompressed_buffer = io.BytesIO()
    rgb_pil.save(recompressed_buffer, format="JPEG", quality=quality)
    recompressed_buffer.seek(0)

    with Image.open(recompressed_buffer) as recompressed_pil:
        recompressed_arr = np.array(recompressed_pil.convert("RGB"), dtype=np.uint8)

    abs_diff = cv2.absdiff(rgb_array, recompressed_arr)
    gray_diff = np.mean(abs_diff.astype(np.float32), axis=2)

    ela_mean = float(np.mean(gray_diff))
    ela_std = float(np.std(gray_diff))
    ela_max = float(np.max(gray_diff))

    # Measure localized spikes vs global baseline (hallmark of splicing/pasting)
    spike_threshold = ela_mean + (2.5 * ela_std) + 2.0
    high_ela_ratio = float(np.mean(gray_diff > spike_threshold))

    # Localized block contrast of ELA residuals (stabilized against near-zero baselines)
    h, w = gray_diff.shape
    bh, bw = max(16, h // 12), max(16, w // 12)
    block_means = []
    for y in range(0, h - bh + 1, bh):
        for x in range(0, w - bw + 1, bw):
            block_means.append(float(np.mean(gray_diff[y : y + bh, x : x + bw])))

    block_dispersion = (
        float(np.std(block_means) / (np.mean(block_means) + 0.6))
        if len(block_means) > 1
        else 0.0
    )

    # Normalize ELA score to [0, 100]
    raw_ela_score = (
        (ela_std * 24.0)
        + (max(0.0, ela_max - 8.0) * 1.4)
        + (high_ela_ratio * 950.0)
        + (block_dispersion * 22.0)
    )
    ela_score = round(float(np.clip(raw_ela_score, 0.0, 100.0)), 2)

    # Generate color-mapped ELA visualization
    amplified = np.clip(gray_diff * scale_factor, 0, 255).astype(np.uint8)
    heatmap_bgr = cv2.applyColorMap(amplified, cv2.COLORMAP_JET)
    heatmap_rgb = cv2.cvtColor(heatmap_bgr, cv2.COLOR_BGR2RGB)

    return {
        "ela_score": ela_score,
        "ela_mean": round(ela_mean, 3),
        "ela_std": round(ela_std, 3),
        "ela_max": round(ela_max, 3),
        "high_ela_ratio_pct": round(high_ela_ratio * 100.0, 2),
        "block_dispersion": round(block_dispersion, 3),
        "ela_heatmap_b64": encode_rgb_to_base64(heatmap_rgb),
    }


def compute_noise_consistency(gray_array: np.ndarray) -> Dict[str, Any]:
    """Analyze spatial noise residual variance across image patches (edge-suppressed)."""
    gray_float = gray_array.astype(np.float32)
    denoised = cv2.GaussianBlur(gray_float, (5, 5), 0)
    noise_residual = np.abs(gray_float - denoised)

    # Suppress strong natural structural edges so object boundaries do not skew noise CV
    grad_x = cv2.Sobel(gray_float, cv2.CV_32F, 1, 0, ksize=3)
    grad_y = cv2.Sobel(gray_float, cv2.CV_32F, 0, 1, ksize=3)
    grad_mag = np.sqrt(grad_x ** 2 + grad_y ** 2)
    edge_cutoff = float(np.percentile(grad_mag, 75))
    flat_mask = grad_mag <= max(edge_cutoff, 12.0)

    h, w = noise_residual.shape
    patch_size = max(24, min(h, w) // 10)
    patch_stds: List[float] = []

    for y in range(0, h - patch_size + 1, patch_size):
        for x in range(0, w - patch_size + 1, patch_size):
            patch_res = noise_residual[y : y + patch_size, x : x + patch_size]
            patch_flat = flat_mask[y : y + patch_size, x : x + patch_size]
            if np.sum(patch_flat) >= 30:
                patch_stds.append(float(np.std(patch_res[patch_flat])))
            else:
                patch_stds.append(float(np.std(patch_res)))

    if len(patch_stds) > 1:
        mean_patch_std = float(np.mean(patch_stds))
        std_patch_std = float(np.std(patch_stds))
        noise_cv = std_patch_std / (mean_patch_std + 0.8)
        p95 = float(np.percentile(patch_stds, 95))
        p25 = float(np.percentile(patch_stds, 25))
        dynamic_gap = (p95 - p25) / (mean_patch_std + 0.8)
    else:
        mean_patch_std = float(np.std(noise_residual))
        noise_cv = 0.0
        dynamic_gap = 0.0

    raw_noise_score = (noise_cv * 58.0) + (dynamic_gap * 18.0)
    noise_score = round(float(np.clip(raw_noise_score, 0.0, 100.0)), 2)

    # Visualize amplified noise residual map
    vis_noise = np.clip(noise_residual * 8.0, 0, 255).astype(np.uint8)
    vis_noise_bgr = cv2.applyColorMap(vis_noise, cv2.COLORMAP_INFERNO)
    vis_noise_rgb = cv2.cvtColor(vis_noise_bgr, cv2.COLOR_BGR2RGB)

    return {
        "noise_score": noise_score,
        "mean_noise_std": round(mean_patch_std, 3),
        "noise_cv": round(noise_cv, 3),
        "noise_dynamic_gap": round(dynamic_gap, 3),
        "noise_map_b64": encode_rgb_to_base64(vis_noise_rgb),
    }


def compute_edge_frequency_analysis(gray_array: np.ndarray) -> Dict[str, Any]:
    """Evaluate Laplacian edge gradient anomalies and 2D FFT high-frequency energy."""
    laplacian = cv2.Laplacian(gray_array, cv2.CV_64F)
    abs_lap = np.abs(laplacian)
    lap_mean = float(np.mean(abs_lap))
    lap_p99 = float(np.percentile(abs_lap, 99.5))
    lap_spike_ratio = lap_p99 / (lap_mean + 2.0)

    # 2D Fast Fourier Transform frequency distribution
    fft = np.fft.fft2(gray_array.astype(np.float32))
    fft_shift = np.fft.fftshift(fft)
    magnitude = np.log1p(np.abs(fft_shift))

    h, w = magnitude.shape
    cy, cx = h // 2, w // 2
    radius = max(8, min(h, w) // 8)
    yy, xx = np.ogrid[:h, :w]
    low_freq_mask = ((yy - cy) ** 2 + (xx - cx) ** 2) <= (radius ** 2)

    total_energy = float(np.sum(magnitude) + 1e-5)
    high_freq_ratio = float(np.sum(magnitude[~low_freq_mask]) / total_energy)

    # Excess sharp gradient density and elevated high-frequency energy indicate synthetic/spliced edges
    raw_freq_score = (
        max(0.0, (lap_mean - 3.0) * 6.0)
        + max(0.0, (lap_spike_ratio - 7.5) * 4.5)
        + max(0.0, (high_freq_ratio - 0.93) * 450.0)
    )
    freq_score = round(float(np.clip(raw_freq_score, 0.0, 100.0)), 2)

    # Normalize magnitude spectrum for UI display
    spec_norm = cv2.normalize(magnitude, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    spec_bgr = cv2.applyColorMap(spec_norm, cv2.COLORMAP_VIRIDIS)
    spec_rgb = cv2.cvtColor(spec_bgr, cv2.COLOR_BGR2RGB)

    return {
        "freq_score": freq_score,
        "laplacian_mean": round(lap_mean, 3),
        "edge_spike_ratio": round(lap_spike_ratio, 2),
        "high_freq_energy_ratio": round(high_freq_ratio, 4),
        "fft_spectrum_b64": encode_rgb_to_base64(spec_rgb),
    }


def analyze_metadata_risk(exif_info: Dict[str, Any], original_format: str) -> Dict[str, Any]:
    """Inspect EXIF tags for editing software signatures or stripped metadata."""
    tags = exif_info.get("tags", {})
    has_exif = exif_info.get("has_exif", False)

    matched_software: List[str] = []
    for tag_name, tag_val in tags.items():
        combined = f"{tag_name} {tag_val}".lower()
        for keyword in EDITING_SOFTWARE_KEYWORDS:
            if keyword in combined:
                matched_software.append(f"{tag_name}: {tag_val}")
                break

    if matched_software:
        meta_score = 82.0
    elif not has_exif and original_format.upper() in {"JPEG", "JPG"}:
        meta_score = 45.0
    elif not has_exif:
        meta_score = 35.0
    else:
        meta_score = 10.0

    return {
        "metadata_score": round(meta_score, 2),
        "has_exif": has_exif,
        "matched_software": matched_software,
    }


def generate_detection_result(
    preprocessed: Dict[str, Any],
    ela_res: Dict[str, Any],
    noise_res: Dict[str, Any],
    freq_res: Dict[str, Any],
    meta_res: Dict[str, Any],
) -> Dict[str, Any]:
    """Aggregate forensic signals into the final manipulation verdict payload."""
    weighted_score = (
        0.38 * ela_res["ela_score"]
        + 0.27 * noise_res["noise_score"]
        + 0.20 * freq_res["freq_score"]
        + 0.15 * meta_res["metadata_score"]
    )
    manipulation_score = round(float(np.clip(weighted_score, 0.0, 100.0)), 2)

    if manipulation_score >= 58.0:
        verdict = "Manipulated"
        risk_level = "High Risk"
        badge_class = "danger"
        confidence = round(min(97.5, 65.0 + (manipulation_score - 58.0) * 0.75), 1)
    elif manipulation_score >= 32.0:
        verdict = "Suspicious"
        risk_level = "Moderate Risk"
        badge_class = "warning"
        confidence = round(55.0 + abs(manipulation_score - 45.0) * 0.9, 1)
    else:
        verdict = "Authentic"
        risk_level = "Low Risk"
        badge_class = "safe"
        confidence = round(min(98.0, 72.0 + (32.0 - manipulation_score) * 0.8), 1)

    findings: List[str] = []
    if ela_res["ela_score"] >= 50.0:
        findings.append(
            f"Error Level Analysis detected uneven compression residuals "
            f"(ELA score {ela_res['ela_score']}%, {ela_res['high_ela_ratio_pct']}% high-variance pixels)."
        )
    else:
        findings.append(
            f"Error Level Analysis shows relatively uniform JPEG compression residuals "
            f"(ELA score {ela_res['ela_score']}%)."
        )

    if noise_res["noise_score"] >= 50.0:
        findings.append(
            f"Spatial noise analysis indicates inconsistent sensor noise variance across blocks "
            f"(CV = {noise_res['noise_cv']})."
        )
    else:
        findings.append(
            f"Noise residual distribution remains consistent across spatial regions "
            f"(CV = {noise_res['noise_cv']})."
        )

    if freq_res["freq_score"] >= 45.0:
        findings.append(
            f"Edge and 2D-FFT frequency analysis flagged sharp gradient/high-frequency anomalies "
            f"(edge spike ratio {freq_res['edge_spike_ratio']})."
        )
    else:
        findings.append(
            f"Edge sharpness and frequency spectrum are within normal natural bounds "
            f"(high-freq ratio {freq_res['high_freq_energy_ratio']})."
        )

    if meta_res["matched_software"]:
        findings.append(
            f"EXIF metadata contains image-editing software signature(s): "
            f"{', '.join(meta_res['matched_software'])}."
        )
    elif not meta_res["has_exif"]:
        findings.append(
            "EXIF metadata headers are absent or stripped, which can occur during re-export or social-media compression."
        )
    else:
        findings.append(
            f"EXIF metadata is intact ({preprocessed['exif']['tag_count']} tags inspected) with no editing software signatures."
        )

    return {
        "success": True,
        "verdict": verdict,
        "risk_level": risk_level,
        "badge_class": badge_class,
        "manipulation_score": manipulation_score,
        "confidence": confidence,
        "analyzed_at": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
        "file_info": {
            "filename": preprocessed["filename"],
            "format": preprocessed["original_format"],
            "mode": preprocessed["original_mode"],
            "dimensions": f"{preprocessed['original_width']} x {preprocessed['original_height']} px",
            "analysis_dimensions": f"{preprocessed['analysis_width']} x {preprocessed['analysis_height']} px",
            "file_size_kb": preprocessed["file_size_kb"],
            "sha256": preprocessed["sha256"],
        },
        "indicators": {
            "ela": {
                "label": "Error Level Analysis (ELA)",
                "weight": "38%",
                "score": ela_res["ela_score"],
                "details": {
                    "mean_diff": ela_res["ela_mean"],
                    "std_diff": ela_res["ela_std"],
                    "high_ela_ratio_pct": ela_res["high_ela_ratio_pct"],
                    "block_dispersion": ela_res["block_dispersion"],
                },
            },
            "noise": {
                "label": "Noise Variance Consistency",
                "weight": "27%",
                "score": noise_res["noise_score"],
                "details": {
                    "mean_noise_std": noise_res["mean_noise_std"],
                    "noise_cv": noise_res["noise_cv"],
                    "noise_dynamic_gap": noise_res["noise_dynamic_gap"],
                },
            },
            "frequency": {
                "label": "Edge & 2D-FFT Frequency Analysis",
                "weight": "20%",
                "score": freq_res["freq_score"],
                "details": {
                    "laplacian_mean": freq_res["laplacian_mean"],
                    "edge_spike_ratio": freq_res["edge_spike_ratio"],
                    "high_freq_energy_ratio": freq_res["high_freq_energy_ratio"],
                },
            },
            "metadata": {
                "label": "EXIF & Software Forensics",
                "weight": "15%",
                "score": meta_res["metadata_score"],
                "details": {
                    "has_exif": meta_res["has_exif"],
                    "tag_count": preprocessed["exif"]["tag_count"],
                    "matched_software": meta_res["matched_software"],
                },
            },
        },
        "exif_tags": preprocessed["exif"]["tags"],
        "findings": findings,
        "visualizations": {
            "original_b64": preprocessed["original_b64"],
            "ela_heatmap_b64": ela_res["ela_heatmap_b64"],
            "noise_map_b64": noise_res["noise_map_b64"],
            "fft_spectrum_b64": freq_res["fft_spectrum_b64"],
        },
    }
