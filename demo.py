import sys
import torch
import torch.nn as nn
import torchvision.models as models
from torchvision import transforms
from PIL import Image

CLASSES = ['apple', 'cucumber', 'orange', 'potato', 'tomato']
WEIGHTS_PATH = 'weights/resnet18_ft_seed2024.pth'

def predict(image_path, weights_path=WEIGHTS_PATH):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = models.resnet18(weights=None)
    model.fc = nn.Linear(model.fc.in_features, len(CLASSES))
    model.load_state_dict(torch.load(weights_path, map_location=device))
    model.to(device).eval()

    tf = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])
    img = tf(Image.open(image_path).convert('RGB')).unsqueeze(0).to(device)
    with torch.no_grad():
        probs = torch.softmax(model(img), dim=1)[0]
    top3_prob, top3_idx = torch.topk(probs, 3)

    print(f"Image: {image_path}")
    print(f"Predicted: {CLASSES[top3_idx[0]]} ({top3_prob[0]*100:.1f}%)")
    print("Top-3 probabilities:")
    for p, idx in zip(top3_prob, top3_idx):
        print(f"  - {CLASSES[idx]}: {p*100:.2f}%")

if __name__ == '__main__':
    if len(sys.argv) < 2:
        print("Usage: python demo.py test_set/tomato/tomato_001.jpg")
        sys.exit(1)
    predict(sys.argv[1])
