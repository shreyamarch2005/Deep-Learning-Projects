import torch
import torch.nn.functional as F

def predict(image, model, transform, classes, device):
    img = transform(image).unsqueeze(0).to(device)

    with torch.no_grad():
        outputs = model(img)
        probs = F.softmax(outputs, dim=1)

    top3_prob, top3_idx = torch.topk(probs, 3)

    results = []
    for i in range(3):
        cls = classes[top3_idx[0][i]]
        conf = top3_prob[0][i].item() * 100
        results.append((cls, conf))

    return results