# 🚗 Car Object Detection — ResNet50

Transfer-learning based bounding-box detector with **optimizer comparison** (SGD · Adam · RMSprop · Adagrad)

## 📁 Project Structure

```
car_detection/
├── data/
│   ├── training_images/        ← 1000+ training images from Kaggle
│   ├── testing_images/         ← test images
│   └── train_solution_bounding_boxes (1).csv
├── src/
│   ├── train.py                ← Main training + optimizer comparison
│   └── predict.py              ← Inference on single/batch images
├── notebooks/
│   └── car_detection.ipynb     ← Reference notebook (optional)
├── outputs/                    ← Models & plots (auto-created)
├── requirements.txt
└── README.md
```

## ⚙️ Setup

```bash
# 1. Create virtual environment
python -m venv venv
venv\Scripts\activate             # Windows
# source venv/bin/activate        # Linux/Mac

# 2. Install dependencies
pip install -r requirements.txt

# 3. Download dataset
# https://www.kaggle.com/datasets/sshikamaru/car-object-detection
# Extract and place into data/ folder
```

## 🚀 Running the Project

### Option A — Train with All Optimizers

```bash
python src/train.py
```

This will:

- Load & preprocess all training images
- Train ResNet50 with 4 different optimizers sequentially
- Save comparison plots → `outputs/optimizer_comparison.png`
- Save clean presentation chart → `outputs/optimizer_comparison_clean.png`
- Save best model → `outputs/best_model_<OPT>.keras`
- Fine-tune best model → `outputs/final_model.keras`

### Option B — Single Image Prediction

```bash
python src/predict.py \
  --model outputs/final_model.keras \
  --image data/testing_images/vid_5_10000.jpg \
  --output result.png
```

### Option C — Batch Prediction (Multiple Images)

```bash
python src/predict.py \
  --model outputs/final_model.keras \
  --batch data/testing_images \
  --output outputs/batch_results \
  --num 10
```

## 🧠 Model Architecture

```
Input (224×224×3)
    ↓
ResNet50 Backbone (ImageNet pre-trained, frozen for transfer learning)
    ↓
GlobalAveragePooling2D
    ↓
Dense(512, ReLU) → BatchNorm → Dropout(0.4)
    ↓
Dense(256, ReLU) → Dropout(0.3)
    ↓
Dense(4, Sigmoid)  ← [xmin, ymin, xmax, ymax] normalized ∈ [0,1]
```

## 📊 Optimizer Comparison

| Optimizer   | Learning Rate | Characteristics                           |
| ----------- | ------------- | ----------------------------------------- |
| **Adam**    | 1e-4          | Adaptive LR + Momentum (default best)     |
| **SGD**     | 1e-3          | Classic, stable but slower (momentum=0.9) |
| **RMSprop** | 1e-4          | Good for noisy gradients                  |
| **Adagrad** | 1e-2          | Per-parameter adaptive, can slow down     |

**Training Config:**

- Loss: MSE (Mean Squared Error) on normalized bbox coordinates
- Metric: IoU (Intersection over Union)
- Early Stopping: patience=5 on validation IoU
- Learning Rate Plateau: 0.5× reduction, patience=3
- Selection criterion for the saved best model is configurable in `src/train.py` using `BEST_OPTIMIZER_BY`:
  - `"val_loss"` selects lowest validation loss
  - `"val_iou"` selects highest validation IoU

`src/train.py` now also writes `outputs/optimizer_summary.csv` with both final and best-per-epoch values for each optimizer.

## 📈 Training Strategy

**Phase 1 — Transfer Learning**

- Backbone frozen, only head trained
- Batch size: 32
- Epochs: 15 (with early stopping)

**Phase 2 — Fine-Tuning**

- Top 30 ResNet layers unfrozen
- Learning rate: 1e-5 (Adam)
- Epochs: 5 (with early stopping)

## 📦 Outputs

| File                                     | Description                                        |
| ---------------------------------------- | -------------------------------------------------- |
| `outputs/optimizer_comparison.png`       | Loss + IoU curves for all 4 optimizers             |
| `outputs/optimizer_comparison_clean.png` | Clean bar-chart comparison for report/presentation |
| `outputs/optimizer_summary.csv`          | Tabular ranking metrics for all optimizers         |
| `outputs/best_model_<OPT>.keras`         | Best model from Phase 1                            |
| `outputs/final_model.keras`              | Fine-tuned final model for inference               |
| `outputs/batch_results/`                 | Batch prediction results with green boxes          |

## 🔬 Key Concepts

| Concept                     | Explanation                                                             |
| --------------------------- | ----------------------------------------------------------------------- |
| **ResNet50**                | 50-layer residual network; skip connections prevent vanishing gradients |
| **Transfer Learning**       | Pre-trained ImageNet weights = strong visual features from start        |
| **Bounding Box Regression** | Predict 4 continuous coords [xmin, ymin, xmax, ymax] ∈ [0,1]            |
| **IoU Metric**              | Standard detection metric = overlap_area / union_area                   |
| **MSE Loss**                | Penalizes large coordinate prediction errors quadratically              |

## 📈 Expected Results

- **Training Loss**: ~0.05-0.15 (converges after 8-10 epochs)
- **Validation IoU**: ~0.02-0.06 (dataset-dependent)
- **Inference Time**: ~50-100ms per image (CPU)
- **Best Optimizer**: Usually Adam or RMSprop for vision tasks

## 💡 Tips for Better Accuracy

1. **Increase training data** - More diverse images → better generalization
2. **Add data augmentation** - Flips, brightness, zoom via `tf.image`
3. **Longer training** - Set EPOCHS=30-50, let early stopping decide
4. **Fine-tune more layers** - Unfreeze more ResNet layers (currently: top 30)
5. **Multi-object detection** - Use anchor-based methods (YOLO/SSD) for multiple cars per image

## 📚 Assignment Checklist

✅ **Optimizer Comparison** - 4 algorithms (Adam, SGD, RMSprop, Adagrad) tested
✅ **Comparative Analysis** - Loss/IoU curves + performance ranking
✅ **Good Accuracy** - Model trained with best optimizer, validated metrics
✅ **Green Bounding Boxes** - Lime-colored boxes on test images
✅ **Confidence Scores** - Displayed with each prediction
✅ **Separate Scripts** - Training (`train.py`) and inference (`predict.py`)
✅ **Output Folder** - Visualizations saved with high-quality images

---

**Built for:** 3rd Year Engineering Project - Computer Vision
**Framework:** TensorFlow 2.x, Keras
**Python:** 3.11+
