from pathlib import Path
from flask import Flask, render_template, request
from inference import FashionInference, open_uploaded_image

BASE_DIR = Path(__file__).resolve().parent
ARTIFACT = BASE_DIR / "artifacts" / "fashion_model_artifacts.pt"
app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 8 * 1024 * 1024

engine = None
model_error = None
try:
    engine = FashionInference(ARTIFACT)
except Exception as exc:
    model_error = str(exc)

@app.route("/", methods=["GET", "POST"])
def index():
    result, error = None, model_error
    if request.method == "POST":
        if engine is None:
            error = "Model is not ready. " + (model_error or "")
        else:
            try:
                image = open_uploaded_image(request.files.get("image"))
                result = engine.predict(image)
            except ValueError as exc:
                error = str(exc)
    return render_template("index.html", result=result, error=error)

@app.errorhandler(413)
def too_large(_error):
    return render_template("index.html", result=None,
        error="File too large. Please upload an image smaller than 8 MB."), 413

if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=False)
