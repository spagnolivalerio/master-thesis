"""Compare whole-image RMC means and variability across all classes."""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import tifffile


PROJECT_ROOT = Path(__file__).resolve().parent
CONFIG_PATH = PROJECT_ROOT / "experiments/DDPM/config.json"
APPROACHES = ("Real", "LLUM", "DDPM", "SD1.5")
COLORS = {
    "Real": "#111111",
    "LLUM": "#1F77B4",
    "DDPM": "#2CA02C",
    "SD1.5": "#FF7F0E",
}
OUTPUT_DIRECTORY = PROJECT_ROOT / "outputs/results/global_rmc_eval"


def load_config():
    return json.loads(CONFIG_PATH.read_text(encoding="utf-8"))


def tiff_files(directory):
    return sorted((*directory.glob("*.tif"), *directory.glob("*.tiff")))


def find_generated_samples(approach, classes):
    root = PROJECT_ROOT / "outputs/results" / approach
    candidates = []
    for directory in root.rglob("samples"):
        files = {
            name: tiff_files(directory / name / "MS")
            for name in classes
        }
        if any(len(class_files) < 2 for class_files in files.values()):
            continue
        if approach == "LLUM" and any(
            "_basis_conditioned_" in path.stem
            for class_files in files.values()
            for path in class_files
        ):
            continue
        standard_llum_evaluation = approach == "LLUM" and all(
            path.stem.endswith("_eval")
            for class_files in files.values()
            for path in class_files
        )
        candidates.append(
            (standard_llum_evaluation, directory.stat().st_mtime, directory)
        )
    if not candidates:
        raise FileNotFoundError(
            f"Nessuna cartella samples completa per {approach} sotto {root}"
        )
    selected = max(candidates, key=lambda item: item[:2])[2]
    print(f"Campioni {approach}: {selected}")
    return selected


def image_spectra(paths, scale):
    spectra = []
    for path in paths:
        image = tifffile.imread(path).astype(np.float64)
        if image.ndim != 3:
            raise ValueError(f"TIFF non valido {path}: {image.shape}")
        spectra.append((image / scale).mean(axis=(0, 1)))
    if len(spectra) < 2:
        raise ValueError(
            f"Servono almeno due immagini per stimare la variabilità: {paths[0].parent}"
        )
    return np.stack(spectra)


def collect_spectra(config):
    real_root = PROJECT_ROOT / config["data"]["root"]
    classes = sorted(path.name for path in real_root.iterdir() if path.is_dir())
    if len(classes) != 10:
        raise ValueError(f"Attese 10 classi EuroSAT, trovate {len(classes)}: {classes}")
    generated_roots = {
        approach: find_generated_samples(approach, classes)
        for approach in APPROACHES
        if approach != "Real"
    }
    spectra = {approach: {} for approach in APPROACHES}

    for class_name in classes:
        real_paths = tiff_files(real_root / class_name)
        spectra["Real"][class_name] = image_spectra(
            real_paths, config["data"]["normalization_max"]
        )
        for approach, samples_root in generated_roots.items():
            paths = tiff_files(samples_root / class_name / "MS")
            spectra[approach][class_name] = image_spectra(paths, 1.0)

    return classes, spectra


def plot_mean_rmcs(classes, spectra, config, output_path):
    wavelengths = np.asarray(config["data"]["wavelengths_nm"])
    order = np.argsort(wavelengths)
    wavelengths = wavelengths[order]
    maximum = max(
        float(values[class_name].mean(axis=0)[order].max())
        for values in spectra.values()
        for class_name in classes
    )
    figure, axes = plt.subplots(2, 5, figsize=(23, 9), sharex=True, sharey=True)
    for axis, class_name in zip(axes.flat, classes):
        for approach in APPROACHES:
            mean = spectra[approach][class_name].mean(axis=0)[order]
            axis.plot(
                wavelengths, mean, "o-", color=COLORS[approach],
                linewidth=1.8, markersize=3, label=approach,
            )
        axis.set_title(class_name)
        axis.grid(alpha=0.25, linestyle="--")
    axes.flat[0].set_ylim(0, maximum + max(maximum * 0.1, 0.01))
    handles, labels = axes.flat[0].get_legend_handles_labels()
    figure.legend(handles, labels, loc="upper center", ncol=4, frameon=False)
    figure.supxlabel("Wavelength (nm)")
    figure.supylabel("Reflectance")
    figure.tight_layout(rect=(0.02, 0.02, 1, 0.92))
    figure.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(figure)


def plot_std_parallel(classes, spectra, config, output_path):
    wavelengths = np.asarray(config["data"]["wavelengths_nm"])
    order = np.argsort(wavelengths)
    band_names = config["data"]["band_names"]
    labels = [band_names[index] for index in order]
    positions = np.arange(len(labels))
    deviations = {
        approach: {
            class_name: spectra[approach][class_name].std(axis=0, ddof=1)[order]
            for class_name in classes
        }
        for approach in APPROACHES
    }
    maximum = max(
        float(values[class_name].max())
        for values in deviations.values()
        for class_name in classes
    )
    y_max = max(maximum * 1.05, 1e-6)
    figure, axes = plt.subplots(2, 5, figsize=(23, 10), sharey=True)

    for axis, class_name in zip(axes.flat, classes):
        axis.vlines(positions, 0, y_max, color="#555555", linewidth=0.8, zorder=0)
        for approach in APPROACHES:
            axis.plot(
                positions, deviations[approach][class_name],
                color=COLORS[approach], linewidth=1.8, label=approach,
            )
        axis.set_xticks(positions, labels)
        axis.xaxis.set_ticks_position("top")
        axis.tick_params(axis="x", top=True, labeltop=True, bottom=False, labelbottom=False, pad=5)
        axis.set_xlim(-0.4, positions[-1] + 0.4)
        axis.set_ylim(0, y_max)
        axis.set_title(class_name, pad=23)
        axis.grid(False)
        axis.spines["top"].set_visible(False)
        axis.spines["right"].set_visible(False)
        axis.spines["bottom"].set_visible(False)

    handles, labels = axes.flat[0].get_legend_handles_labels()
    figure.legend(handles, labels, loc="upper center", ncol=4, frameon=False)
    figure.text(0.025, 0.5, "Reflectance standard deviation", rotation=90, va="center")
    figure.subplots_adjust(left=0.08, right=0.99, top=0.89, bottom=0.06, hspace=0.48, wspace=0.15)
    figure.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(figure)


def main():
    config = load_config()
    classes, spectra = collect_spectra(config)
    OUTPUT_DIRECTORY.mkdir(parents=True, exist_ok=True)
    plot_mean_rmcs(
        classes, spectra, config, OUTPUT_DIRECTORY / "global_rmc_means.png"
    )
    plot_std_parallel(
        classes, spectra, config, OUTPUT_DIRECTORY / "global_rmc_std_parallel.png"
    )
    print(f"Confronto RMC completo per {len(classes)} classi: {OUTPUT_DIRECTORY}")


if __name__ == "__main__":
    main()
