import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image
import gradio as gr
import numpy as np

TARGET_SIZE = (224, 224)
imagenet_mean = [0.485, 0.456, 0.406]
imagenet_std = [0.229, 0.224, 0.225]

transform_inference = transforms.Compose([
    transforms.Resize(TARGET_SIZE),
    transforms.ToTensor(),
    transforms.Normalize(mean=imagenet_mean, std=imagenet_std)
])

NUM_CLASSES = 24
MODEL_PATH = 'best_asl_resnet18_416.pth' 


class_names = [
    'A', 'B', 'C', 'D', 'E', 'F', 'G', 'H', 'I',
    'K', 'L', 'M', 'N', 'O', 'P', 'Q', 'R', 'S', 
    'T', 'U', 'V', 'W', 'X', 'Y'                 
]

def load_model(model_path):
    model = models.resnet18(pretrained=False) 
    num_ftrs = model.fc.in_features
    model.fc = nn.Linear(num_ftrs, NUM_CLASSES)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model.load_state_dict(torch.load(model_path, map_location=device)) 
    model.to(device)
    model.eval()

    return model, device

model, device = load_model(MODEL_PATH)

def predict(input_image):
    if input_image is None:
        return {}

    image = input_image.convert("RGB")

    image = transform_inference(image)

    image = image.unsqueeze(0).to(device)

    with torch.no_grad():
        outputs = model(image)
        probabilities = torch.nn.functional.softmax(outputs, dim=1)[0]
    
    confidences = {class_names[i]: float(probabilities[i]) for i in range(NUM_CLASSES)}
    
    return confidences

if __name__ == "__main__":
    
    iface = gr.Interface(
        fn=predict, 
        
        inputs=gr.Image(
            type="pil", 
            label="上传手语图片"
        ),
        
        outputs=gr.Label(
            num_top_classes=3, 
            label="预测结果"
        ), 
        
        title="ASL 美国手语字母识别系统",
        description="一个基于 ResNet-18 的交互式演示。上传一张美国手语字母图片 (A-Y)，模型将识别它。",

    )
    iface.launch()