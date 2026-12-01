import argparse
import csv
import json
import random
import tempfile
from pathlib import Path

import numpy as np
import tifffile
import torch
from PIL import Image


PROJECT_ROOT = Path(__file__).resolve().parent
REAL_ROOT = PROJECT_ROOT / "data/EuroSAT_MS"
RUNS_ROOT = PROJECT_ROOT / "outputs/results/FID_RGB"
SD_SAMPLES_ROOT = PROJECT_ROOT / "kaggle/samples"
IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".webp", ".tif", ".tiff"}


def latest_run():
    runs = sorted(RUNS_ROOT.glob("FID_RGB-comparison_*"))
    if not runs:
        raise FileNotFoundError(f"Nessun run trovato in {RUNS_ROOT}")
    return max(runs, key=lambda path: int(path.name.rsplit("_", 1)[1]))


def images_in(directory):
    return sorted(
        path for path in directory.iterdir()
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
    )


def link_dataset(source_images, destination):
    count = 0
    for class_name, images in source_images:
        (destination / class_name).mkdir(parents=True)
        for image in images:
            (destination / class_name / image.name).symlink_to(image.resolve())
            count += 1
    return count


def render_dataset(source_images, destination, data):
    """Render real TIFFs to RGB PNGs exactly like the generated samples (B4/B3/B2, fixed white point)."""
    count = 0
    for class_name, images in source_images:
        (destination / class_name).mkdir(parents=True)
        for image in images:
            reflectance = tifffile.imread(image).astype(np.float32) / data["normalization_max"]
            rgb = np.clip(reflectance[..., [3, 2, 1]] / data["rgb_display_max"], 0, 1)
            # Same rounding as torchvision.utils.save_image used for the generated PNGs.
            Image.fromarray((rgb * 255 + 0.5).astype(np.uint8)).save(
                destination / class_name / f"{image.stem}.png"
            )
            count += 1
    return count


def generated_directory(generated_root, model_name, class_name):
    if model_name == "SD":
        return generated_root / f"fid_samples_{class_name}" / "RGB"
    return generated_root / class_name / "RGB"


def common_sources(real_sources, models, seed):
    """Select the same number of images per class for every model and one shared real subset.

    For each class, N is the minimum between the real images and the images generated
    by each model. The N real images are drawn once with a fixed seed and are used as
    the reference for all models, so the FID values are directly comparable.
    """
    rng = random.Random(seed)
    real_images = []
    generated_images = {model_name: [] for model_name, _ in models}
    class_counts = {}
    for class_name, real_directory in real_sources:
        real_class_images = images_in(real_directory)
        generated_class_images = {}
        for model_name, generated_root in models:
            directory = generated_directory(generated_root, model_name, class_name)
            if not directory.is_dir():
                raise FileNotFoundError(
                    f"Campioni RGB mancanti per {model_name}/{class_name}: {directory}"
                )
            generated_class_images[model_name] = images_in(directory)
        used = min(
            len(real_class_images),
            *(len(images) for images in generated_class_images.values()),
        )
        if used == 0:
            raise ValueError(f"Nessuna immagine confrontabile per {class_name}")
        real_images.append((class_name, sorted(rng.sample(real_class_images, used))))
        for model_name, images in generated_class_images.items():
            generated_images[model_name].append((class_name, images[:used]))
        class_counts[class_name] = {
            "real": len(real_class_images),
            **{name: len(images) for name, images in generated_class_images.items()},
            "used": used,
        }
    return real_images, generated_images, class_counts


def main():
    parser = argparse.ArgumentParser(
        description="Calcola la clean-FID complessiva dai campioni RGB esistenti"
    )
    parser.add_argument(
        "run_directory",
        nargs="?",
        type=Path,
        help="Run da valutare; se omesso usa il run FID_RGB più recente",
    )
    args = parser.parse_args()
    run_directory = args.run_directory or latest_run()
    if not run_directory.is_absolute():
        run_directory = PROJECT_ROOT / run_directory
    run_directory = run_directory.resolve()

    real_classes = sorted(path for path in REAL_ROOT.iterdir() if path.is_dir())
    real_sources = [(path.name, path) for path in real_classes]
    device = "cuda" if torch.cuda.is_available() else "cpu"
    config = json.loads(
        (PROJECT_ROOT / "experiments/DDPM/config.json").read_text(encoding="utf-8")
    )
    settings = config["fid_evaluation"]
    try:
        from cleanfid import fid
    except ImportError as error:
        raise ImportError("Installa clean-fid con: pip install clean-fid") from error
    results = []
    models = (
        ("LLUM", run_directory / "samples/LLUM"),
        ("DDPM", run_directory / "samples/DDPM"),
        ("SD", SD_SAMPLES_ROOT),
    )
    seed = config["experiment"]["seed"]
    real_images, generated_images, class_counts = common_sources(
        real_sources, models, seed
    )

    def compute(real_directory, generated_directory):
        return float(fid.compute_fid(
            str(real_directory),
            str(generated_directory),
            mode="clean",
            batch_size=settings["batch_size"],
            num_workers=settings["num_workers"],
            device=device,
        ))

    with tempfile.TemporaryDirectory(dir=run_directory, prefix="fid_overall_") as temp:
        temp = Path(temp)
        # One real reference shared by all models, one subfolder per class;
        # clean-fid reads subfolders recursively for the overall score.
        real_flat = temp / "real"
        real_count = render_dataset(real_images, real_flat, config["data"])
        for model_name, _ in models:
            generated_flat = temp / model_name
            generated_count = link_dataset(generated_images[model_name], generated_flat)
            if generated_count != real_count:
                raise ValueError(
                    f"Conteggi totali diversi: reali={real_count}, "
                    f"{model_name}={generated_count}"
                )
            score = compute(real_flat, generated_flat)
            print(
                f"{model_name} vs EuroSAT_MS (RGB render): FID = {score:.6f} "
                f"({real_count} images)"
            )
            per_class = {}
            for class_name, _ in real_sources:
                per_class[class_name] = compute(
                    real_flat / class_name, generated_flat / class_name
                )
                print(f"  {class_name}: FID = {per_class[class_name]:.6f}")
            results.append({
                "model": model_name,
                "fid": score,
                "images": real_count,
                "per_class_fid": per_class,
                "real_subset_seed": seed,
                "class_counts": class_counts,
            })

    with (run_directory / "fid_overall.csv").open(
        "w", encoding="utf-8", newline=""
    ) as file:
        writer = csv.DictWriter(file, fieldnames=["model", "fid", "images"])
        writer.writeheader()
        writer.writerows(
            {name: row[name] for name in writer.fieldnames} for row in results
        )
    with (run_directory / "fid_per_class.csv").open(
        "w", encoding="utf-8", newline=""
    ) as file:
        writer = csv.writer(file)
        writer.writerow(["class", "images", *(row["model"] for row in results)])
        for class_name, counts in class_counts.items():
            writer.writerow([
                class_name,
                counts["used"],
                *(row["per_class_fid"][class_name] for row in results),
            ])
    (run_directory / "fid_overall.json").write_text(
        json.dumps(results, indent=2), encoding="utf-8"
    )
    print(f"Results saved to {run_directory}")


if __name__ == "__main__":
    main()
