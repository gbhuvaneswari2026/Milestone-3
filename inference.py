from pathlib import Path
import time
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image, UnidentifiedImageError
from torchvision import models, transforms as T


class ImprovedResNet50(nn.Module):
    """Exact architecture from Milestone02_GroupBased_NoLeakage.py."""
    def __init__(self, num_classes, embedding_dim=128):
        super().__init__()
        self.backbone = models.resnet50(weights=None)
        self.backbone.fc = nn.Identity()
        self.embedding_head = nn.Sequential(
            nn.Linear(2048, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(inplace=True),
            nn.Dropout(p=0.25),
            nn.Linear(512, embedding_dim),
        )
        self.classifier = nn.Linear(embedding_dim, num_classes)

    def forward(self, x):
        features = self.backbone(x)
        embedding = F.normalize(self.embedding_head(features), dim=1)
        logits = self.classifier(embedding)
        return embedding, logits


class FashionInference:
    def __init__(self, artifact_path, temperature=0.07):
        self.device = torch.device("cpu")
        artifact_path = Path(artifact_path)
        if not artifact_path.is_file():
            raise FileNotFoundError(
                f"Model artefact not found: {artifact_path}. "
                "Run the export block at the end of Milestone02_GroupBased_NoLeakage.py."
            )
        try:
            artifact = torch.load(artifact_path, map_location="cpu", weights_only=False)
        except TypeError:
            artifact = torch.load(artifact_path, map_location="cpu")

        self.class_names = list(artifact["class_names"])
        self.gallery_embeddings = F.normalize(
            artifact["gallery_embeddings"].float(), dim=1
        )
        self.gallery_labels = artifact["gallery_labels"].long()
        self.temperature = float(temperature)

        self.model = ImprovedResNet50(
            num_classes=len(self.class_names),
            embedding_dim=int(artifact.get("embedding_dim", 128)),
        )
        self.model.load_state_dict(artifact["model_state_dict"])
        self.model.to(self.device).eval()

        image_size = int(artifact.get("image_size", 224))
        self.transform = T.Compose([
            T.Resize((image_size, image_size)),
            T.ToTensor(),
            T.Normalize([.485, .456, .406], [.229, .224, .225]),
        ])

    def predict(self, image):
        if not isinstance(image, Image.Image):
            raise ValueError("Please upload a valid image file.")
        image = image.convert("RGB")
        tensor = self.transform(image).unsqueeze(0).to(self.device)

        start = time.perf_counter()
        with torch.inference_mode():
            query_embedding, _ = self.model(tensor)
            query_embedding = F.normalize(query_embedding.float(), dim=1)
            similarities = query_embedding @ self.gallery_embeddings.T

            class_scores = []
            for class_index in range(len(self.class_names)):
                mask = self.gallery_labels == class_index
                if not torch.any(mask):
                    class_scores.append(torch.tensor(float("-inf")))
                    continue
                values = similarities[0, mask]
                top_values = torch.topk(values, k=min(5, values.numel())).values
                class_scores.append(top_values.mean())

            score_tensor = torch.stack(class_scores)
            normalized_scores = torch.softmax(score_tensor / self.temperature, dim=0)
            best_index = int(torch.argmax(normalized_scores).item())
            top_indices = torch.argsort(normalized_scores, descending=True)[:5]

        elapsed_ms = (time.perf_counter() - start) * 1000
        return {
            "prediction": self.class_names[best_index],
            "confidence": float(normalized_scores[best_index].item()),
            "top_scores": [
                {"label": self.class_names[int(i)],
                 "score": float(normalized_scores[int(i)].item())}
                for i in top_indices
            ],
            "cpu_time_ms": elapsed_ms,
        }


def open_uploaded_image(file_storage):
    if file_storage is None or not file_storage.filename:
        raise ValueError("Please choose an image before submitting.")
    suffix = Path(file_storage.filename.lower()).suffix
    if suffix not in {".jpg", ".jpeg", ".png", ".webp", ".bmp"}:
        raise ValueError("Unsupported file type. Upload JPG, JPEG, PNG, WEBP or BMP.")
    try:
        image = Image.open(file_storage.stream)
        image.load()
        return image.convert("RGB")
    except (UnidentifiedImageError, OSError, ValueError):
        raise ValueError("The uploaded file is not a readable image. Please try another file.")
