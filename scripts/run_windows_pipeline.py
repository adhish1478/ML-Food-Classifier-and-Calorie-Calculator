"""
NutriVision Single-Command Pipeline Runner (Dataset -> Augmentation -> ConvNeXt Training -> App).
Designed so running one command executes the complete ML pipeline cleanly without
manual step-by-step chaining.
"""

import os
import sys
import subprocess
import argparse

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))


def run_step(title: str, cmd: list):
    print("\n" + "=" * 72)
    print(f"[NutriVision Pipeline] {title}")
    print(f"Command: {' '.join(cmd)}")
    print("=" * 72)
    res = subprocess.run(cmd, cwd=PROJECT_ROOT)
    if res.returncode != 0:
        print(f"\n[ERROR] Step failed with exit code {res.returncode}: {title}")
        sys.exit(res.returncode)


def ensure_dependencies(py_exec: str):
    """Installs lightweight missing dependencies (e.g., sentencepiece/protobuf) if absent."""
    missing = []
    for mod, pkg in [("sentencepiece", "sentencepiece"), ("google.protobuf", "protobuf")]:
        try:
            __import__(mod)
        except ImportError:
            missing.append(pkg)
    if missing:
        run_step(f"Installing missing dependencies ({', '.join(missing)})", [py_exec, "-m", "pip", "install", *missing])


def main():
    parser = argparse.ArgumentParser(description="Run full NutriVision 2k+ dataset, training, and app pipeline.")
    parser.add_argument("--images-per-class", type=int, default=26)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--aug-factor", type=int, default=4)
    parser.add_argument("--min-per-class", type=int, default=75)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--warmup-epochs", type=int, default=4)
    parser.add_argument("--finetune-epochs", type=int, default=14)
    parser.add_argument("--skip-download", action="store_true", help="Skip downloading images if already complete")
    parser.add_argument("--no-app", action="store_true", help="Exit after training without launching Streamlit")
    args = parser.parse_args()

    py_exec = sys.executable
    ensure_dependencies(py_exec)

    if not args.skip_download:
        run_step(
            "Step 1/4: Building 2,000+ Food Image Dataset (Resumes Automatically)",
            [
                py_exec,
                os.path.join("scripts", "build_2k_food_dataset.py"),
                "--images-per-class", str(args.images_per_class),
                "--workers", str(args.workers),
            ]
        )

    run_step(
        "Step 2/4: Stratified 75/15/10 Split & Image Augmentation",
        [
            py_exec,
            os.path.join("scripts", "augment_dataset.py"),
            "--aug-factor", str(args.aug_factor),
            "--min-per-class", str(args.min_per_class),
        ]
    )

    run_step(
        "Step 3/4: Fine-Tuning ConvNeXt-Tiny on GPU",
        [
            py_exec,
            os.path.join("scripts", "train_convnext.py"),
            "--batch-size", str(args.batch_size),
            "--warmup-epochs", str(args.warmup_epochs),
            "--finetune-epochs", str(args.finetune_epochs),
        ]
    )

    if not args.no_app:
        run_step(
            "Step 4/4: Launching NutriVision Streamlit Dashboard",
            [py_exec, "-m", "streamlit", "run", "app.py"]
        )
    else:
        print("\nPipeline complete! Launch manually anytime with: streamlit run app.py")


if __name__ == "__main__":
    main()
