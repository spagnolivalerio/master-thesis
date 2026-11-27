import argparse
import csv
import json
import tempfile
from pathlib import Path

import torch


PROJECT_ROOT = Path(__file__).resolve().parent
REAL_ROOT = PROJECT_ROOT / "data/EuroSAT_RGB"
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
    destination.mkdir()
    count = 0
    for class_name, images in source_images:
        for image in images:
            (destination / f"{class_name}_{image.name}").symlink_to(image.resolve())
            count += 1
    return count


def matched_sources(real_sources, generated_root, model_name):
    """Select the largest balanced real/generated subset for each class."""
    real_images = []
    generated_images = []
    class_counts = {}
    for class_name, real_directory in real_sources:
        if model_name == "SD":
            generated_directory = generated_root / f"fid_samples_{class_name}" / "RGB"
        else:
            generated_directory = generated_root / class_name / "RGB"
        if not generated_directory.is_dir():
            raise FileNotFoundError(
                f"Campioni RGB mancanti per {model_name}/{class_name}: "
                f"{generated_directory}"
            )
        real_class_images = images_in(real_directory)
        generated_class_images = images_in(generated_directory)
        used = min(len(real_class_images), len(generated_class_images))
        if used == 0:
            raise ValueError(f"Nessuna immagine confrontabile per {model_name}/{class_name}")
        real_images.append((class_name, real_class_images[:used]))
        generated_images.append((class_name, generated_class_images[:used]))
        class_counts[class_name] = {
            "real": len(real_class_images),
            "generated": len(generated_class_images),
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

    with tempfile.TemporaryDirectory(dir=run_directory, prefix="fid_overall_") as temp:
        temp = Path(temp)
        models = (
            ("LLUM", run_directory / "samples/LLUM"),
            ("DDPM", run_directory / "samples/DDPM"),
            ("SD", SD_SAMPLES_ROOT),
        )
        for model_name, generated_root in models:
            real_sources_for_model, generated_sources, class_counts = matched_sources(
                real_sources, generated_root, model_name
            )
            real_flat = temp / f"real_{model_name}"
            generated_flat = temp / model_name
            real_count = link_dataset(real_sources_for_model, real_flat)
            generated_count = link_dataset(generated_sources, generated_flat)
            if generated_count != real_count:
                raise ValueError(
                    f"Conteggi totali diversi: reali={real_count}, "
                    f"{model_name}={generated_count}"
                )
            score = fid.compute_fid(
                str(real_flat),
                str(generated_flat),
                mode="clean",
                batch_size=settings["batch_size"],
                num_workers=settings["num_workers"],
                device=device,
            )
            row = {
                "model": model_name,
                "fid": float(score),
                "images": real_count,
                "class_counts": class_counts,
            }
            results.append(row)
            print(
                f"{model_name} vs EuroSAT_RGB: FID = {score:.6f} "
                f"({real_count} images)"
            )

    with (run_directory / "fid_overall.csv").open(
        "w", encoding="utf-8", newline=""
    ) as file:
        writer = csv.DictWriter(file, fieldnames=["model", "fid", "images"])
        writer.writeheader()
        writer.writerows(
            {name: row[name] for name in writer.fieldnames} for row in results
        )
    (run_directory / "fid_overall.json").write_text(
        json.dumps(results, indent=2), encoding="utf-8"
    )
    print(f"Results saved to {run_directory}")


if __name__ == "__main__":
    main()
