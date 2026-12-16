# Milestone 03 — Application and Testing

Replace bracketed fields with your actual evidence. Do not invent test outputs.

## 1. Export

The deployed model is the `ImprovedResNet50` from Milestone 02: a ResNet-50 backbone, 128-dimensional embedding head and category classifier. The model was trained using batch-hard triplet loss combined with cross-entropy. The selected checkpoint is saved as `best_improved_resnet50.pt`, chosen using validation mAP.

For deployment, I exported the model state dictionary, class mapping, normalized embeddings of the training gallery, gallery labels and image preprocessing configuration.

## 2. Design

Insert diagram: Browser → Flask route → input validation → inference module → ImprovedResNet50 → cosine similarity against training gallery → predicted article type and similarity-derived score.

The application resizes input images to 224×224 and applies ImageNet normalization, matching the training script's evaluation transform. The query embedding is compared with the saved training-gallery embeddings. The five strongest gallery similarities per class are averaged, then normalized with softmax (temperature 0.07).

The displayed score is a normalized similarity-derived score, not a calibrated probability.

## 3. Interface

Insert screenshot of upload interface and screenshot of a successful prediction showing article type, score and CPU time.

## 4. Testing evidence

### 4.1 Parity check
Use the same three image files in the notebook and application.

| Image | Notebook class | App class | Notebook score | App score | Match |
|---|---|---|---:|---:|---|
| 1 | [actual] | [actual] | [actual] | [actual] | [yes/no] |
| 2 | [actual] | [actual] | [actual] | [actual] | [yes/no] |
| 3 | [actual] | [actual] | [actual] | [actual] | [yes/no] |

### 4.2 Three unseen images
Use three fashion images not present in the downloaded dataset. Record image/source, predicted class and score.

| Image/source | Predicted article type | Score |
|---|---|---:|
| [actual] | [actual] | [actual] |
| [actual] | [actual] | [actual] |
| [actual] | [actual] | [actual] |

### 4.3 Invalid input
Insert screenshot of an unsupported file or corrupt image being rejected with a message rather than a crash.

### 4.4 CPU timing
One prediction on laptop CPU: [actual] ms. Laptop CPU: [model]. Timing is after model load.

## 5. Run instructions

```bash
python -m venv .venv
pip install -r requirements.txt
python app.py
```
Open `http://127.0.0.1:5000`.

## 6. Limitations
The model predicts among the 30 trained `articleType` classes. An unseen category may be assigned to the closest known category. Similarity-derived scores are not calibrated probabilities. Results may vary with image quality, pose, background and framing.
