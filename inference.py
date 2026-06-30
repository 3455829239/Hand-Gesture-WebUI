# -*- coding: utf-8 -*- #
# 移除mediapipe手部检测，纯手势图像分类推理
import torch
import numpy as np
from PIL import Image
from torchvision.transforms import ToTensor, Resize, Compose

# 图像预处理（与训练保持64×64输入）
transform = Compose([
    Resize((64, 64)),
    ToTensor()
])

def inference(image, model, device):
    """
    纯手势图片分类，无手部检测
    :param image: PIL.Image对象（支持文件读取/摄像头帧）
    :param model: 训练好的CNN模型
    :param device: cpu/cuda
    :return pred_idx: 手势数字0~9
    :return confidence: 置信度百分比
    """
    model.eval()
    img_tensor = transform(image)
    input_tensor = torch.unsqueeze(img_tensor, dim=0).to(device)

    with torch.no_grad():
        output = model(input_tensor)
        prob = torch.softmax(output, dim=1)
        pred_idx = torch.argmax(prob, dim=1).item()
        confidence = prob[0][pred_idx].item() * 100

    return pred_idx, confidence

if __name__ == "__main__":
    test_img_path = "./images/test/signs/img_0006.png"
    model = torch.load('./models/model.pkl', weights_only=False)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)

    img = Image.open(test_img_path).convert("RGB")
    pred_id, conf = inference(img, model, device)
    print(f"预测手势数字：{pred_id}")
    print(f"识别置信度：{conf:.2f} %")