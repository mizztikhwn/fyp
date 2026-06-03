"""
=============================================================
  Hand Gesture Classifier — Optimised Training Script
  Model  : MobileNetV2 (transfer learning + fine-tuning)
  Target : 98-99 %+ validation accuracy
=============================================================
"""

import os
import json
import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from tensorflow.keras.optimizers import Adam
import matplotlib.pyplot as plt
from sklearn.utils.class_weight import compute_class_weight

# CONFIG
IMG_SIZE = 224
BATCH_SIZE = 32
SEED = 123

PHASE1_EPOCHS = 20
PHASE1_LR = 1e-3

PHASE2_EPOCHS = 80
PHASE2_LR = 1e-5
UNFREEZE_LAYERS = 50

DATA_DIR = r"C:\Users\User\OneDrive\Desktop\fyp\data"
MODEL_DIR = r"C:\Users\User\OneDrive\Desktop\fyp\Model"

os.makedirs(MODEL_DIR, exist_ok=True)

print("\n── Class distribution ──────────────────────────────────")
class_counts = {}
for cls in sorted(os.listdir(DATA_DIR)):
    cls_path = os.path.join(DATA_DIR, cls)
    if os.path.isdir(cls_path):
        count = len([
            f for f in os.listdir(cls_path)
            if f.lower().endswith(('.jpg', '.jpeg', '.png'))
        ])
        class_counts[cls] = count
        flag = " ⚠ LOW (<200)" if count < 200 else ""
        print(f" {cls:<20} {count:>4} images{flag}")

min_c, max_c = min(class_counts.values()), max(class_counts.values())
if max_c / max(min_c, 1) > 2:
    print("\n ⚠ Imbalance detected — class weights will be applied.")

train_ds_raw = tf.keras.preprocessing.image_dataset_from_directory(
    DATA_DIR,
    validation_split=0.2,
    subset="training",
    seed=SEED,
    image_size=(IMG_SIZE, IMG_SIZE),
    batch_size=BATCH_SIZE,
    label_mode='int'
)

val_ds_raw = tf.keras.preprocessing.image_dataset_from_directory(
    DATA_DIR,
    validation_split=0.2,
    subset="validation",
    seed=SEED,
    image_size=(IMG_SIZE, IMG_SIZE),
    batch_size=BATCH_SIZE,
    label_mode='int'
)

class_names = train_ds_raw.class_names
num_classes = len(class_names)
print(f"Classes ({num_classes}):", class_names)

labels_txt_path = os.path.join(MODEL_DIR, "labels.txt")
labels_json_path = os.path.join(MODEL_DIR, "labels.json")

with open(labels_txt_path, "w") as f:
    for name in class_names:
        f.write(name + "\n")

with open(labels_json_path, "w") as f:
    json.dump(class_names, f)

print(f"Labels saved → {labels_txt_path}")
print(f"Labels saved → {labels_json_path}")
print("Label order:", class_names)

all_labels = np.concatenate([y.numpy() for _, y in train_ds_raw])
cw_values = compute_class_weight(
    class_weight='balanced',
    classes=np.arange(num_classes),
    y=all_labels
)
class_weight_dict = dict(enumerate(cw_values))
print("\nClass weights:", {class_names[k]: round(v, 3) for k, v in class_weight_dict.items()})

augment = keras.Sequential([
    layers.RandomFlip("horizontal"),
    layers.RandomRotation(0.10),
    layers.RandomZoom(0.15),
    layers.RandomBrightness(0.20),
    layers.RandomContrast(0.20),
    layers.RandomTranslation(0.05, 0.05),
], name="augmentation")

def prepare_train(x, y):
    x = augment(x, training=True)
    x = tf.keras.applications.mobilenet_v2.preprocess_input(x)
    return x, y

def prepare_val(x, y):
    x = tf.keras.applications.mobilenet_v2.preprocess_input(x)
    return x, y

AUTOTUNE = tf.data.AUTOTUNE

train_ds = (
    train_ds_raw
    .map(prepare_train, num_parallel_calls=AUTOTUNE)
    .cache()
    .shuffle(2000, seed=SEED)
    .prefetch(AUTOTUNE)
)

val_ds = (
    val_ds_raw
    .map(prepare_val, num_parallel_calls=AUTOTUNE)
    .cache()
    .prefetch(AUTOTUNE)
)

base_model = keras.applications.MobileNetV2(
    input_shape=(IMG_SIZE, IMG_SIZE, 3),
    include_top=False,
    weights='imagenet'
)
base_model.trainable = False

inputs = keras.Input(shape=(IMG_SIZE, IMG_SIZE, 3))
x = base_model(inputs, training=False)
x = layers.GlobalAveragePooling2D()(x)
x = layers.BatchNormalization()(x)
x = layers.Dense(256, activation='relu')(x)
x = layers.Dropout(0.40)(x)
x = layers.Dense(128, activation='relu')(x)
x = layers.Dropout(0.30)(x)
outputs = layers.Dense(num_classes, activation='softmax')(x)

model = keras.Model(inputs, outputs)
model.summary()

best_ckpt = os.path.join(MODEL_DIR, "best_model.h5")

def make_callbacks(patience_es=12, patience_lr=5):
    return [
        keras.callbacks.ModelCheckpoint(
            filepath=best_ckpt,
            monitor='val_accuracy',
            save_best_only=True,
            verbose=1
        ),
        keras.callbacks.EarlyStopping(
            monitor='val_accuracy',
            patience=patience_es,
            restore_best_weights=True,
            verbose=1
        ),
        keras.callbacks.ReduceLROnPlateau(
            monitor='val_loss',
            factor=0.3,
            patience=patience_lr,
            min_lr=1e-8,
            verbose=1
        ),
    ]

print("\n══════════════════════════════════════════════════")
print(" PHASE 1 — Training head (base frozen)")
print("══════════════════════════════════════════════════")

model.compile(
    optimizer=Adam(learning_rate=PHASE1_LR),
    loss='sparse_categorical_crossentropy',
    metrics=['accuracy']
)

history1 = model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=PHASE1_EPOCHS,
    class_weight=class_weight_dict,
    callbacks=make_callbacks(patience_es=8, patience_lr=4),
    verbose=1
)

print(f"\nPhase 1 best val_accuracy : {max(history1.history['val_accuracy']):.4f}")

print("\n══════════════════════════════════════════════════")
print(f" PHASE 2 — Fine-tuning last {UNFREEZE_LAYERS} layers")
print("══════════════════════════════════════════════════")

base_model.trainable = True
for layer in base_model.layers[:-UNFREEZE_LAYERS]:
    layer.trainable = False

trainable_count = sum(1 for l in base_model.layers if l.trainable)
print(f"Trainable base layers: {trainable_count} / {len(base_model.layers)}")

model.compile(
    optimizer=Adam(learning_rate=PHASE2_LR),
    loss='sparse_categorical_crossentropy',
    metrics=['accuracy']
)

history2 = model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=PHASE2_EPOCHS,
    class_weight=class_weight_dict,
    callbacks=make_callbacks(patience_es=15, patience_lr=6),
    verbose=1
)

print(f"\nPhase 2 best val_accuracy : {max(history2.history['val_accuracy']):.4f}")

print("\nLoading best checkpoint...")
model = keras.models.load_model(best_ckpt)

final_model_path = os.path.join(MODEL_DIR, "keras_model.h5")
model.save(final_model_path)
print(f"Final model saved → {final_model_path}")

print("\n── Final evaluation on validation set ─────────────────")
loss, acc = model.evaluate(val_ds, verbose=0)
print(f" Loss : {loss:.4f}")
print(f" Accuracy : {acc:.4f} ({acc*100:.2f} %)")

print("\n── Per-class accuracy ──────────────────────────────────")
y_true, y_pred = [], []
for x_batch, y_batch in val_ds:
    preds = model.predict(x_batch, verbose=0)
    y_pred.extend(np.argmax(preds, axis=1))
    y_true.extend(y_batch.numpy())

y_true = np.array(y_true)
y_pred = np.array(y_pred)

for i, name in enumerate(class_names):
    mask = y_true == i
    if mask.sum() == 0:
        continue
    cls_acc = (y_pred[mask] == i).mean()
    bar = "█" * int(cls_acc * 20) + "░" * (20 - int(cls_acc * 20))
    print(f" {name:<20} {bar} {cls_acc*100:5.1f} % ({mask.sum()} samples)")

acc1 = history1.history['accuracy']
vacc1 = history1.history['val_accuracy']
acc2 = history2.history['accuracy']
vacc2 = history2.history['val_accuracy']

all_acc = acc1 + acc2
all_vacc = vacc1 + vacc2
epochs_range = range(1, len(all_acc) + 1)
phase2_start = len(acc1) + 1

fig, axes = plt.subplots(1, 2, figsize=(14, 5))
fig.suptitle("Training History — MobileNetV2 Transfer Learning", fontsize=14)

for ax, metric, title in zip(
    axes,
    [all_acc, history1.history['loss'] + history2.history['loss']],
    ['Accuracy', 'Loss']
):
    val_m = all_vacc if title == 'Accuracy' else history1.history['val_loss'] + history2.history['val_loss']
    ax.plot(epochs_range, metric, label=f'Train {title}')
    ax.plot(epochs_range, val_m, label=f'Val {title}')
    ax.axvline(phase2_start, color='red', linestyle='--', label='Phase 2 start', alpha=0.6)
    ax.set_title(title)
    ax.set_xlabel('Epoch')
    ax.legend()
    ax.grid(alpha=0.3)

plt.tight_layout()
plot_path = os.path.join(MODEL_DIR, "training_curves.png")
plt.savefig(plot_path, dpi=150)
plt.show()

print(f"\nTraining curves saved → {plot_path}")
print("\nDone! ✓")