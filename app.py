import torch
from torch import nn
from torchvision import transforms
from PIL import Image
import io
import base64
from flask import Flask, request, jsonify, render_template

app = Flask(__name__)

device = "cuda" if torch.cuda.is_available() else "cpu"

# ── Definisi model (harus sama persis dengan train.ipynb) ──────────────────
class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(3, 32, 3, padding=1)
        self.bn1   = nn.BatchNorm2d(32)
        self.conv2 = nn.Conv2d(32, 64, 3, padding=1)
        self.bn2   = nn.BatchNorm2d(64)
        self.conv3 = nn.Conv2d(64, 128, 3, padding=1)
        self.bn3   = nn.BatchNorm2d(128)
        self.pool    = nn.MaxPool2d(2, 2)
        self.relu    = nn.ReLU()
        self.flatten = nn.Flatten()
        self.fc1     = nn.Linear(128 * 16 * 16, 128)
        self.dropout = nn.Dropout(0.5)
        self.fc2     = nn.Linear(128, 3)          # 3 kelas: cat, dog, wild

    def forward(self, x):
        x = self.pool(self.relu(self.bn1(self.conv1(x))))
        x = self.pool(self.relu(self.bn2(self.conv2(x))))
        x = self.pool(self.relu(self.bn3(self.conv3(x))))
        x = self.flatten(x)
        x = self.fc1(x)
        x = self.dropout(x)
        x = self.fc2(x)
        return x

# ── Load model ─────────────────────────────────────────────────────────────
model = Net().to(device)
model.load_state_dict(torch.load("model.pth", map_location=device))
model.eval()

CLASS_NAMES = ["cat", "dog", "wild"]   # urutan sesuai LabelEncoder fit(sorted)

transform = transforms.Compose([
    transforms.Resize((128, 128)),
    transforms.ToTensor(),
])

# ── Routes ─────────────────────────────────────────────────────────────────
@app.route("/")
def index():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():
    if "file" not in request.files:
        return jsonify({"error": "No file uploaded"}), 400

    file = request.files["file"]
    img_bytes = file.read()

    try:
        image = Image.open(io.BytesIO(img_bytes)).convert("RGB")
    except Exception:
        return jsonify({"error": "Invalid image file"}), 400

    tensor = transform(image).unsqueeze(0).to(device)

    with torch.no_grad():
        output = model(tensor)
        probs  = torch.softmax(output, dim=1)[0]
        print("Raw output:", output)
        print("Probabilities:", probs)
        print("Predicted class:", CLASS_NAMES[probs.argmax().item()])

    results = [
        {"label": CLASS_NAMES[i], "confidence": round(probs[i].item() * 100, 2)}
        for i in range(len(CLASS_NAMES))
    ]
    results.sort(key=lambda x: x["confidence"], reverse=True)

    # encode preview image to base64
    img_b64 = base64.b64encode(img_bytes).decode("utf-8")

    return jsonify({"prediction": results[0]["label"],
                    "confidence": results[0]["confidence"],
                    "all": results,
                    "image": img_b64})


if __name__ == "__main__":
    app.run(debug=True)
