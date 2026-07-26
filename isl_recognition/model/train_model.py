"""Training script for ISL Recognition System.

Trains a MobileNetV2 or custom CNN on the ISL dataset using
ImageDataGenerator.flow_from_directory() so images are streamed
from disk in mini-batches. Peak RAM stays well under 1 GB regardless
of dataset size.

Fix history:
  v2 — auto-detect populated classes, lower LR, reduced dropout,
        patience=15, class-weight balancing, fine-tune phase.
  v3 — replace in-RAM numpy load with streaming ImageDataGenerator;
        accepts --data_dir data/processed (contains train/val/test);
        class ordering explicitly fixed to match label_map;
        class weights computed from file counts (zero RAM overhead);
        confusion matrix / per-class report use generator.classes.

Usage:
    python model/train_model.py --data_dir data/processed --epochs 30
    python model/train_model.py --data_dir data/processed --epochs 30 \\
        --model_type cnn --no_fine_tune
"""

import argparse
import json
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# ── Label superset (canonical order: A-Z, 0-9, words) ────────────────────────
ALPHABET_LABELS = [chr(c) for c in range(ord("A"), ord("Z") + 1)]
NUMERAL_LABELS  = [str(n) for n in range(10)]
WORD_LABELS     = [
    "HELLO", "THANK_YOU", "YES", "NO", "HELP",
    "PLEASE", "SORRY", "GOOD", "BAD", "LOVE",
]
ALL_POSSIBLE_LABELS = ALPHABET_LABELS + NUMERAL_LABELS + WORD_LABELS

IMG_SIZE  = (224, 224)
IMG_EXTS  = (".jpg", ".jpeg", ".png", ".bmp")


# ─────────────────────────────────────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────────────────────────────────────

def parse_args() -> argparse.Namespace:
    """Parse command-line arguments.

    Returns:
        Namespace containing data_dir, epochs, batch_size, model_type,
        fine_tune, and no_class_weights.
    """
    p = argparse.ArgumentParser(
        description="Train ISL Recognition Model (v3 — streaming generator)",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument(
        "--data_dir", type=str, required=True,
        help=(
            "Root of the processed dataset. Must contain train/, val/, and "
            "test/ sub-directories, each holding per-class image folders."
        ),
    )
    p.add_argument(
        "--epochs", type=int, default=30,
        help="Maximum epochs for Phase-1 (head-only) training.",
    )
    p.add_argument(
        "--batch_size", type=int, default=32,
        help="Mini-batch size for all generators.",
    )
    p.add_argument(
        "--model_type", type=str, choices=["mobilenet", "cnn"],
        default="mobilenet",
        help="Backbone architecture.",
    )
    p.add_argument(
        "--fine_tune", action="store_true", default=True,
        help="Unfreeze top MobileNetV2 layers after Phase 1.",
    )
    p.add_argument(
        "--no_fine_tune", dest="fine_tune", action="store_false",
        help="Disable Phase-2 fine-tuning.",
    )
    p.add_argument(
        "--no_class_weights", action="store_true", default=False,
        help="Disable balanced class-weight computation.",
    )
    return p.parse_args()


# ─────────────────────────────────────────────────────────────────────────────
# Class detection
# ─────────────────────────────────────────────────────────────────────────────

def detect_populated_classes(train_dir: str) -> list:
    """Return canonical-ordered class names that have images in train_dir.

    Scans only the training split so the label map is built from real data.
    Ghost classes (empty word folders) are silently skipped.

    Args:
        train_dir: Path to the training split directory (e.g. data/processed/train).

    Returns:
        Ordered list of class-name strings present in train_dir.

    Raises:
        SystemExit: When train_dir is missing or contains no recognised classes.
    """
    if not os.path.isdir(train_dir):
        print(f"ERROR: training directory not found: {train_dir}", file=sys.stderr)
        print(
            "Expected structure:\n"
            "  data/processed/\n"
            "    train/  A/  B/ ... Z/  0/ ... 9/\n"
            "    val/    A/  B/ ... Z/  0/ ... 9/\n"
            "    test/   A/  B/ ... Z/  0/ ... 9/",
            file=sys.stderr,
        )
        sys.exit(1)

    populated = set()
    for entry in os.listdir(train_dir):
        if entry not in ALL_POSSIBLE_LABELS:
            continue
        class_path = os.path.join(train_dir, entry)
        if not os.path.isdir(class_path):
            continue
        has_image = any(
            f.lower().endswith(IMG_EXTS) for f in os.listdir(class_path)
        )
        if has_image:
            populated.add(entry)

    ordered = [lbl for lbl in ALL_POSSIBLE_LABELS if lbl in populated]

    if not ordered:
        print(
            f"ERROR: no recognised class folders with images found in {train_dir}.",
            file=sys.stderr,
        )
        sys.exit(1)

    return ordered


# ─────────────────────────────────────────────────────────────────────────────
# Label map
# ─────────────────────────────────────────────────────────────────────────────

def build_label_map(class_names: list) -> dict:
    """Build {int_index: label_string} mapping for present classes only.

    Args:
        class_names: Ordered list of class-name strings.

    Returns:
        Dict mapping integer index → label string.
    """
    return {i: name for i, name in enumerate(class_names)}


def save_label_map(label_map: dict, path: str) -> None:
    """Persist label map to JSON (string keys for JSON compatibility).

    Args:
        label_map: {int_index: label_string} mapping.
        path: Destination file path.
    """
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump({str(k): v for k, v in label_map.items()}, f, indent=4)
    print(f"  Label map ({len(label_map)} classes) → {path}")


# ─────────────────────────────────────────────────────────────────────────────
# Streaming generators  (replaces load_dataset — zero bulk RAM)
# ─────────────────────────────────────────────────────────────────────────────

def make_generators(
    data_dir: str,
    active_classes: list,
    batch_size: int = 32,
):
    """Create ImageDataGenerator objects that stream images from disk.

    Training generator applies on-the-fly augmentation (rotation ±15°,
    horizontal flip, zoom ±10 %, brightness ±20 %).  Validation and test
    generators apply only pixel rescaling so metrics are unbiased.

    Class order is locked to *active_classes* (canonical A-Z, 0-9) via the
    ``classes`` parameter of flow_from_directory, ensuring the generator's
    integer encoding matches the saved label_map exactly.

    Args:
        data_dir: Root processed directory containing train/, val/, test/.
        active_classes: Ordered list of class names to include.
        batch_size: Mini-batch size (images per gradient step).

    Returns:
        Tuple (train_gen, val_gen, test_gen) of DirectoryIterator objects.

    Raises:
        SystemExit: If any required split sub-directory is missing.
    """
    from tensorflow.keras.preprocessing.image import ImageDataGenerator

    train_dir = os.path.join(data_dir, "train")
    val_dir   = os.path.join(data_dir, "val")
    test_dir  = os.path.join(data_dir, "test")

    for split_name, split_path in [
        ("train", train_dir), ("val", val_dir), ("test", test_dir)
    ]:
        if not os.path.isdir(split_path):
            print(
                f"ERROR: {split_name} directory not found: {split_path}\n"
                f"Run data/download_and_prepare.py first.",
                file=sys.stderr,
            )
            sys.exit(1)

    # ── Training: augmentation + rescale ─────────────────────────────────────
    train_datagen = ImageDataGenerator(
        rescale=1.0 / 255,
        rotation_range=15,          # ±15 degrees
        width_shift_range=0.10,     # ±10 % horizontal shift
        height_shift_range=0.10,    # ±10 % vertical shift
        zoom_range=0.10,            # ±10 % zoom
        brightness_range=[0.80, 1.20],   # ±20 % brightness
        horizontal_flip=True,
        fill_mode="reflect",
    )

    # ── Val / test: rescale only (no augmentation — unbiased evaluation) ─────
    eval_datagen = ImageDataGenerator(rescale=1.0 / 255)

    common = dict(
        target_size=IMG_SIZE,
        color_mode="rgb",
        batch_size=batch_size,
        classes=active_classes,   # lock ordering to our canonical label_map
        class_mode="categorical",
    )

    train_gen = train_datagen.flow_from_directory(
        train_dir, shuffle=True, **common
    )
    val_gen = eval_datagen.flow_from_directory(
        val_dir, shuffle=False, **common
    )
    test_gen = eval_datagen.flow_from_directory(
        test_dir, shuffle=False, **common
    )

    return train_gen, val_gen, test_gen


# ─────────────────────────────────────────────────────────────────────────────
# Class-weight computation from file counts (no RAM cost)
# ─────────────────────────────────────────────────────────────────────────────

def compute_class_weights_from_dir(train_dir: str, active_classes: list) -> dict:
    """Compute balanced class weights by counting files, not loading images.

    Avoids all memory pressure: walks each class folder once and counts
    image filenames. Uses sklearn balanced formula:
        w_c = n_total / (n_classes * n_c)

    Args:
        train_dir: Path to training split directory.
        active_classes: Ordered list of class-name strings.

    Returns:
        Dict {int_class_index: float_weight}.
    """
    from sklearn.utils.class_weight import compute_class_weight

    counts = []
    for cls in active_classes:
        cls_dir = os.path.join(train_dir, cls)
        if os.path.isdir(cls_dir):
            n = sum(
                1 for f in os.listdir(cls_dir)
                if f.lower().endswith(IMG_EXTS)
            )
        else:
            n = 0
        counts.append(n)

    # Build a compact integer label array (equivalent to y_train without images)
    y_raw = np.concatenate([
        np.full(cnt, idx, dtype=np.int32)
        for idx, cnt in enumerate(counts)
        if cnt > 0
    ])

    classes_present = np.array([
        idx for idx, cnt in enumerate(counts) if cnt > 0
    ])
    weights = compute_class_weight(
        class_weight="balanced",
        classes=classes_present,
        y=y_raw,
    )

    # Return full dict covering all indices (absent classes get weight 1.0)
    weight_dict = {i: 1.0 for i in range(len(active_classes))}
    for cls_idx, w in zip(classes_present, weights):
        weight_dict[int(cls_idx)] = float(w)
    return weight_dict


# ─────────────────────────────────────────────────────────────────────────────
# Model builders
# ─────────────────────────────────────────────────────────────────────────────

def build_mobilenet_model(num_classes: int):
    """Build MobileNetV2 transfer-learning model.

    Phase-1: base frozen, head trained at lr=1e-4.
    Phase-2 (fine_tune): top 30 base layers unfrozen at lr=1e-5.
    Dropout reduced to 0.30/0.10 to avoid over-regularising small datasets.

    Args:
        num_classes: Number of output classes (from detected data only).

    Returns:
        Tuple (compiled Model, base_model reference for fine-tuning).
    """
    from tensorflow.keras.applications import MobileNetV2
    from tensorflow.keras.layers import (
        BatchNormalization, Dense, Dropout, GlobalAveragePooling2D,
    )
    from tensorflow.keras.models import Model
    from tensorflow.keras.optimizers import Adam

    base = MobileNetV2(
        weights="imagenet",
        include_top=False,
        input_shape=(*IMG_SIZE, 3),
    )
    base.trainable = False

    x = base.output
    x = GlobalAveragePooling2D()(x)
    x = BatchNormalization()(x)
    x = Dense(256, activation="relu")(x)
    x = Dropout(0.30)(x)
    x = Dense(128, activation="relu")(x)
    x = Dropout(0.10)(x)
    outputs = Dense(num_classes, activation="softmax")(x)

    model = Model(inputs=base.input, outputs=outputs)
    model.compile(
        optimizer=Adam(learning_rate=1e-4),
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model, base


def unfreeze_top_layers(model, base_model, num_layers: int = 30) -> None:
    """Unfreeze the top N layers of base_model for fine-tuning at lr=1e-5.

    Args:
        model: Full compiled Keras model to re-compile after unfreezing.
        base_model: The MobileNetV2 base whose layers are modified.
        num_layers: Number of layers from the top of base_model to unfreeze.
    """
    from tensorflow.keras.optimizers import Adam

    base_model.trainable = True
    for layer in base_model.layers[:-num_layers]:
        layer.trainable = False

    model.compile(
        optimizer=Adam(learning_rate=1e-5),
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )
    n_trainable = sum(1 for la in base_model.layers if la.trainable)
    print(f"  Fine-tune: {n_trainable} base layers unfrozen (lr=1e-5)")


def build_cnn_model(num_classes: int):
    """Build lightweight custom CNN for smaller datasets.

    Reduced dropout vs original. Returns (model, None) for API parity
    with build_mobilenet_model.

    Args:
        num_classes: Number of output classes.

    Returns:
        Tuple (compiled Model, None).
    """
    from tensorflow.keras.layers import (
        BatchNormalization, Conv2D, Dense, Dropout,
        GlobalAveragePooling2D, Input, MaxPooling2D,
    )
    from tensorflow.keras.models import Model
    from tensorflow.keras.optimizers import Adam

    inputs = Input(shape=(*IMG_SIZE, 3))
    x = Conv2D(32,  (3, 3), activation="relu", padding="same")(inputs)
    x = BatchNormalization()(x)
    x = MaxPooling2D((2, 2))(x)

    x = Conv2D(64,  (3, 3), activation="relu", padding="same")(x)
    x = BatchNormalization()(x)
    x = MaxPooling2D((2, 2))(x)

    x = Conv2D(128, (3, 3), activation="relu", padding="same")(x)
    x = BatchNormalization()(x)
    x = MaxPooling2D((2, 2))(x)

    x = Conv2D(256, (3, 3), activation="relu", padding="same")(x)
    x = BatchNormalization()(x)
    x = MaxPooling2D((2, 2))(x)

    x = GlobalAveragePooling2D()(x)
    x = Dense(512, activation="relu")(x)
    x = Dropout(0.30)(x)
    x = Dense(256, activation="relu")(x)
    x = Dropout(0.10)(x)
    outputs = Dense(num_classes, activation="softmax")(x)

    model = Model(inputs=inputs, outputs=outputs)
    model.compile(
        optimizer=Adam(learning_rate=1e-4),
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model, None


# ─────────────────────────────────────────────────────────────────────────────
# Callbacks factory
# ─────────────────────────────────────────────────────────────────────────────

def make_callbacks(patience_es: int = 15, patience_lr: int = 5) -> list:
    """Return EarlyStopping + ReduceLROnPlateau callbacks.

    EarlyStopping monitors val_accuracy (higher is better).
    ReduceLROnPlateau monitors val_loss and halves LR on plateau.

    Args:
        patience_es: Epochs without val_accuracy improvement before stopping.
        patience_lr: Epochs without val_loss improvement before halving LR.

    Returns:
        List of Keras callback instances.
    """
    from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau

    return [
        EarlyStopping(
            monitor="val_accuracy",
            patience=patience_es,
            restore_best_weights=True,
            verbose=1,
            mode="max",
        ),
        ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=patience_lr,
            min_lr=1e-7,
            verbose=1,
        ),
    ]


# ─────────────────────────────────────────────────────────────────────────────
# Evaluation helpers (generator-based — no bulk RAM)
# ─────────────────────────────────────────────────────────────────────────────

def predict_generator(model, gen) -> tuple:
    """Run model.predict over a generator and return aligned predictions.

    Resets the generator before prediction so iteration always starts at
    batch 0. Uses generator.classes for ground-truth labels (only valid
    when generator was created with shuffle=False).

    Args:
        model: Trained Keras model.
        gen: DirectoryIterator with shuffle=False.

    Returns:
        Tuple (y_true, y_pred) — both 1-D integer arrays.
    """
    gen.reset()
    steps = math.ceil(gen.samples / gen.batch_size)
    y_pred_proba = model.predict(gen, steps=steps, verbose=1)
    y_pred = np.argmax(y_pred_proba, axis=1)
    y_true = gen.classes[: len(y_pred)]   # trim to exact prediction count
    return y_true, y_pred


def print_per_class_report(
    y_true: np.ndarray, y_pred: np.ndarray, label_map: dict
) -> None:
    """Print sklearn classification report to stdout.

    Args:
        y_true: Ground-truth integer class indices.
        y_pred: Predicted integer class indices.
        label_map: {int_index: label_string}.
    """
    from sklearn.metrics import classification_report

    target_names = [label_map[i] for i in sorted(label_map.keys())]
    print("\nPer-class Classification Report:")
    print(
        classification_report(
            y_true, y_pred,
            target_names=target_names,
            zero_division=0,
        )
    )


# ─────────────────────────────────────────────────────────────────────────────
# Plot helpers
# ─────────────────────────────────────────────────────────────────────────────

def plot_training_history(history_list: list, output_path: str) -> None:
    """Save accuracy + loss curves, merging multiple training phases.

    Args:
        history_list: List of Keras History objects (one per training phase).
        output_path: Destination PNG file path.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    acc, val_acc, loss, val_loss = [], [], [], []
    for h in history_list:
        acc.extend(h.history.get("accuracy", []))
        val_acc.extend(h.history.get("val_accuracy", []))
        loss.extend(h.history.get("loss", []))
        val_loss.extend(h.history.get("val_loss", []))

    epochs_range = range(1, len(acc) + 1)
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    axes[0].plot(epochs_range, acc,     label="Train Acc")
    axes[0].plot(epochs_range, val_acc, label="Val Acc")
    if len(history_list) > 1:
        boundary = len(history_list[0].history["accuracy"])
        axes[0].axvline(boundary, color="gray", linestyle="--",
                        label="Fine-tune start")
    axes[0].set_title("Accuracy")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Accuracy")
    axes[0].legend()
    axes[0].grid(True)

    axes[1].plot(epochs_range, loss,     label="Train Loss")
    axes[1].plot(epochs_range, val_loss, label="Val Loss")
    if len(history_list) > 1:
        axes[1].axvline(boundary, color="gray", linestyle="--",
                        label="Fine-tune start")
    axes[1].set_title("Loss")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Loss")
    axes[1].legend()
    axes[1].grid(True)

    plt.tight_layout()
    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    plt.savefig(output_path, dpi=100, bbox_inches="tight")
    plt.close()
    print(f"  Training history → {output_path}")


def plot_confusion_matrix(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    label_map: dict,
    output_path: str,
) -> None:
    """Generate and save a labelled confusion-matrix heatmap.

    Args:
        y_true: Ground-truth integer class indices.
        y_pred: Predicted integer class indices.
        label_map: {int_index: label_string}.
        output_path: Destination PNG file path.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import seaborn as sns
    from sklearn.metrics import confusion_matrix

    present     = sorted(set(y_true.tolist()) | set(y_pred.tolist()))
    tick_labels = [label_map.get(i, str(i)) for i in present]
    cm          = confusion_matrix(y_true, y_pred, labels=present)

    sz  = max(8, len(tick_labels) // 2)
    fig, ax = plt.subplots(figsize=(sz, sz))
    sns.heatmap(
        cm, annot=True, fmt="d",
        xticklabels=tick_labels, yticklabels=tick_labels,
        cmap="Blues", ax=ax,
    )
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title("Confusion Matrix")
    plt.tight_layout()

    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    plt.savefig(output_path, dpi=100, bbox_inches="tight")
    plt.close()
    print(f"  Confusion matrix → {output_path}")


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────

def main() -> None:
    """Orchestrate detection, generator setup, training, evaluation, and save."""
    args = parse_args()

    train_dir = os.path.join(args.data_dir, "train")
    val_dir   = os.path.join(args.data_dir, "val")
    test_dir  = os.path.join(args.data_dir, "test")

    print("=" * 65)
    print("ISL Recognition System — Training Pipeline v3 (streaming)")
    print("=" * 65)
    print(f"  data_dir    : {args.data_dir}")
    print(f"  train_dir   : {train_dir}")
    print(f"  val_dir     : {val_dir}")
    print(f"  test_dir    : {test_dir}")
    print(f"  epochs      : {args.epochs}")
    print(f"  batch_size  : {args.batch_size}")
    print(f"  model_type  : {args.model_type}")
    print(f"  fine_tune   : {args.fine_tune}")
    print(f"  class_wts   : {not args.no_class_weights}")
    print("=" * 65)

    os.makedirs("models",  exist_ok=True)
    os.makedirs("outputs", exist_ok=True)

    # ── 1. Detect populated classes from TRAIN split ──────────────────────────
    print("\n[1/6] Scanning training split for populated class folders...")
    active_classes = detect_populated_classes(train_dir)
    num_classes    = len(active_classes)
    print(f"  Detected {num_classes} classes: {active_classes}")

    # ── 2. Build & save label map ─────────────────────────────────────────────
    label_map = build_label_map(active_classes)
    save_label_map(label_map, "models/label_map.json")

    # ── 3. Create streaming generators ───────────────────────────────────────
    print("\n[2/6] Creating ImageDataGenerators (streaming from disk)...")
    train_gen, val_gen, test_gen = make_generators(
        args.data_dir, active_classes, args.batch_size
    )

    print(f"  train: {train_gen.samples:>6} images | "
          f"{math.ceil(train_gen.samples / args.batch_size)} steps/epoch")
    print(f"  val  : {val_gen.samples:>6} images | "
          f"{math.ceil(val_gen.samples / args.batch_size)} steps")
    print(f"  test : {test_gen.samples:>6} images | "
          f"{math.ceil(test_gen.samples / args.batch_size)} steps")
    print(f"  Peak RAM estimate: ~{args.batch_size * 224 * 224 * 3 * 4 / 1e6:.1f} MB "
          f"(one batch) vs {train_gen.samples * 224 * 224 * 3 * 4 / 1e9:.1f} GB "
          f"(old in-RAM approach)")

    # ── 4. Class weights from file counts (zero RAM cost) ────────────────────
    class_weight = None
    if not args.no_class_weights:
        print("\n[3/6] Computing class weights from file counts...")
        class_weight = compute_class_weights_from_dir(train_dir, active_classes)
        weights_vals = list(class_weight.values())
        print(f"  Range: {min(weights_vals):.3f} – {max(weights_vals):.3f}")
    else:
        print("\n[3/6] Class weights disabled.")

    # ── 5. Build model ────────────────────────────────────────────────────────
    print(f"\n[4/6] Building {args.model_type} model ({num_classes} classes)...")
    if args.model_type == "mobilenet":
        model, base_model = build_mobilenet_model(num_classes)
    else:
        model, base_model = build_cnn_model(num_classes)
    model.summary(line_length=90)

    histories = []

    # ── 6a. Phase 1 — train head only ────────────────────────────────────────
    print(f"\n[5/6] Phase 1: head training ({args.epochs} epochs max, lr=1e-4)...")
    h1 = model.fit(
        train_gen,
        validation_data=val_gen,
        epochs=args.epochs,
        steps_per_epoch=math.ceil(train_gen.samples / args.batch_size),
        validation_steps=math.ceil(val_gen.samples / args.batch_size),
        class_weight=class_weight,
        callbacks=make_callbacks(patience_es=15, patience_lr=5),
        verbose=1,
    )
    histories.append(h1)
    best_val_acc = max(h1.history["val_accuracy"])
    print(f"\n  Phase 1 best val_accuracy: {best_val_acc * 100:.2f}%")

    # ── 6b. Phase 2 — fine-tune top MobileNetV2 layers ───────────────────────
    if args.fine_tune and args.model_type == "mobilenet" and base_model is not None:
        fine_epochs = max(10, args.epochs // 3)
        print(f"\n[5b] Phase 2: fine-tuning ({fine_epochs} epochs max, lr=1e-5)...")
        unfreeze_top_layers(model, base_model, num_layers=30)

        fine_batch = max(16, args.batch_size // 2)
        h2 = model.fit(
            train_gen,
            validation_data=val_gen,
            epochs=fine_epochs,
            steps_per_epoch=math.ceil(train_gen.samples / fine_batch),
            validation_steps=math.ceil(val_gen.samples / fine_batch),
            class_weight=class_weight,
            callbacks=make_callbacks(patience_es=10, patience_lr=3),
            verbose=1,
        )
        histories.append(h2)
        phase2_best = max(h2.history["val_accuracy"])
        best_val_acc = max(best_val_acc, phase2_best)
        print(f"\n  Phase 2 best val_accuracy: {phase2_best * 100:.2f}%")

    # ── 7. Final evaluation on test split ────────────────────────────────────
    print("\n[6/6] Evaluating on held-out test split...")
    test_steps = math.ceil(test_gen.samples / args.batch_size)
    test_loss, test_acc = model.evaluate(test_gen, steps=test_steps, verbose=1)

    print("\n" + "─" * 65)
    print(f"  Test Accuracy  : {test_acc * 100:6.2f}%")
    print(f"  Test Loss      : {test_loss:.4f}")
    print(f"  Best Val Acc   : {best_val_acc * 100:6.2f}%")
    print(f"  Classes trained: {num_classes}")
    print("─" * 65)

    if test_acc >= 0.90:
        print(f"\n  ✅ Target achieved: {test_acc * 100:.2f}% ≥ 90%")
    else:
        print(
            f"\n  ⚠  {test_acc * 100:.2f}% < 90% target. Suggestions:\n"
            "      • More images per class (aim for 500+ raw, 2000+ augmented)\n"
            "      • Increase --epochs 50 or re-run with --model_type mobilenet\n"
            "      • Check images contain clear hand gestures (use MediaPipe ROI)\n"
            "      • Increase aug_multiplier in download_and_prepare.py"
        )

    # ── 8. Save model ─────────────────────────────────────────────────────────
    model_path = "models/isl_model.h5"
    model.save(model_path)
    print(f"\n  Model saved → {model_path}")

    # ── 9. Per-class report & confusion matrix (generator-based) ─────────────
    print("\nGenerating per-class report and confusion matrix...")
    try:
        y_true, y_pred = predict_generator(model, test_gen)
        print_per_class_report(y_true, y_pred, label_map)
    except Exception as exc:
        print(f"  (per-class report skipped: {exc})")
        y_true, y_pred = None, None

    # ── 10. Training curves ───────────────────────────────────────────────────
    try:
        plot_training_history(histories, "outputs/training_history.png")
    except Exception as exc:
        print(f"  (history plot skipped: {exc})")

    if y_true is not None:
        try:
            plot_confusion_matrix(
                y_true, y_pred, label_map, "outputs/confusion_matrix.png"
            )
        except Exception as exc:
            print(f"  (confusion matrix skipped: {exc})")

    print("\n" + "=" * 65)
    print("Training complete!")
    print("=" * 65)


if __name__ == "__main__":
    main()
