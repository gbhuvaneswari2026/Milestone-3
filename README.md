# Milestone 03 — Fashion Product Retrieval (matched to group-based script)

This Flask application is matched to the uploaded `Milestone02_GroupBased_NoLeakage.py` implementation.

## Model facts from the training script

- Architecture: `ImprovedResNet50`
- Backbone: ResNet-50
- Embedding head: Linear(2048,512) → BatchNorm1d → ReLU → Dropout(0.25) → Linear(512,128)
- Classifier: Linear(128, number_of_classes)
- Training objective: batch-hard triplet loss + 0.5 × cross-entropy
- Input size: 224×224
- Evaluation transform: resize 224×224, ToTensor, ImageNet normalization
- Best checkpoint: `milestone02_improved_outputs/best_improved_resnet50.pt`
- Group key: normalized `productDisplayName` stored as `group_id`
- Split: approximately 64% / 16% / 20%; test split is not evaluated by the training script.

## 1. Add the export block to the training script

Open `Milestone02_GroupBased_NoLeakage.py`. Append the contents of `EXPORT_BLOCK.txt` to the very end of the script, after Section 10. Run the script again (training runs again unless you modify it to load an existing checkpoint). The block creates:

`milestone02_improved_outputs/fashion_model_artifacts.pt`

It contains the exact model weights, ordered class names, training-gallery embeddings and labels.

If the training script has already completed, do not blindly rerun it if you cannot afford another training run. The export block requires the script's in-memory variables (`model`, `train_df`, `eval_transform`, `device`, etc.). In that case, rerun the script with a skip-training/resume path or run the export block in the same process after loading the checkpoint and reconstructing those variables.

## 2. Copy artefact and run Flask

Copy `fashion_model_artifacts.pt` into this project's `artifacts/` folder, then:

```bash
python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
# macOS/Linux:
source .venv/bin/activate
pip install -r requirements.txt
python app.py
```

Open http://127.0.0.1:5000

## 3. Testing required by the assignment

- Parity: use the same three files in the notebook and app; compare predicted article type and normalized similarity-derived class scores to 2–3 decimals.
- Unseen images: test at least three fashion images not present in the training dataset; record source, prediction and score.
- Invalid input: test unsupported `.txt`, corrupt image, and empty submission; capture the displayed message.
- CPU timing: record one prediction time on your laptop. Timing excludes model loading and is measured on CPU.

## Score interpretation

This is an embedding/retrieval model trained with triplet loss. The app compares query embeddings to training-gallery embeddings using cosine similarity, averages the five strongest matches per class, then applies softmax with temperature 0.07 to obtain normalized class scores. These are similarity-derived scores, not calibrated probabilities.

## Limitations

An input outside the 30 training categories will still be assigned to the closest known category. Do not claim the model can reliably recognize arbitrary fashion categories. Do not call validation results test results.
