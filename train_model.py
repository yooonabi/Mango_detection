import sys
import os
import time
from ultralytics import YOLO
import glob
import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

# --- Configuration ---
PROJECT_NAME = "mango-yolov8n_50e"
DATA_YAML = "data.yaml"
IMG_SIZE = 640
EPOCHS = 50
BATCH_SIZE = 8
WORKERS = 4
PATIENCE = 10
DEVICE = 0

if __name__ == "__main__":
    train_args = {
        "data": DATA_YAML,
        "imgsz": IMG_SIZE,
        "epochs": EPOCHS,
        "batch": BATCH_SIZE,
        "name": PROJECT_NAME,
        "device": DEVICE,
        "patience": PATIENCE,
        "workers": WORKERS,
        "exist_ok": True,
        "verbose": True,
        "plots": True,
    }

    model = YOLO("yolov8n.pt")

    print("\n" + "=" * 50)
    print(f"Starting YOLOv8 Training: {PROJECT_NAME}")
    print("=" * 50 + "\n")

    model.train(**train_args)

    print("\n" + "=" * 50)
    print("Exporting Model to ONNX format...")
    print("=" * 50 + "\n")

    best_model_path = os.path.join("runs", "detect", PROJECT_NAME, "weights", "best.pt")

    try:
        if os.path.exists(best_model_path):
            print(f"Loading best model from {best_model_path}...")
            export_model = YOLO(best_model_path)
            success = export_model.export(format="onnx")
            print(f"Export completed: {success}")
        else:
            print(
                f"Warning: Best model not found at {best_model_path}. Exporting current model state."
            )
            success = model.export(format="onnx")
            print(f"Export completed: {success}")
    except Exception as e:
        print(f"Export functionality encountered an error: {e}")

    # --- Force Correlogram Generation ---
    print("\n" + "=" * 50)
    print("Generating labels_correlogram.jpg manually...")
    print("=" * 50 + "\n")

    try:
        # Define paths
        TRAIN_LABELS_PATH = os.path.join("train", "labels")
        SAVE_DIR = os.path.join("runs", "detect", PROJECT_NAME)

        if not os.path.exists(TRAIN_LABELS_PATH):
            print(f"Error: Labels directory not found at {TRAIN_LABELS_PATH}")
        else:
            # 1. Load Labels
            label_files = glob.glob(os.path.join(TRAIN_LABELS_PATH, "*.txt"))
            if not label_files:
                print("No label files found.")
            else:
                labels_data = []
                for lf in label_files:
                    with open(lf, "r") as f:
                        for line in f:
                            parts = line.strip().split()
                            if len(parts) >= 5:
                                # class, x, y, w, h
                                labels_data.append([float(x) for x in parts[:5]])

                if labels_data:
                    # 2. Plot
                    df = pd.DataFrame(
                        labels_data, columns=["class", "x", "y", "width", "height"]
                    )
                    sns.pairplot(
                        df,
                        corner=True,
                        diag_kind="auto",
                        plot_kws={"alpha": 0.5, "s": 10},
                    )

                    save_path = os.path.join(SAVE_DIR, "labels_correlogram.jpg")
                    plt.savefig(save_path)
                    print(f"Successfully generated: {save_path}")
                else:
                    print("Labels files were empty.")

    except Exception as e:
        print(f"Manual generation failed: {e}")
