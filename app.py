import torch
import gradio as gr
from PIL import Image
from torchvision.transforms import ToTensor, Resize, Compose

# 加载模型
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = torch.load('./models/model.pkl', weights_only=False)
model.to(device)
model.eval()

transform = Compose([
    Resize((64, 64)),
    ToTensor()
])


def predict_hand(image):
    # 空图片容错
    if image is None:
        return "请先输入手势图片再识别"
    # image为gradio传入的RGB图片数组，转为PIL
    img = Image.fromarray(image).convert("RGB")
    img_tensor = transform(img)
    input_tensor = torch.unsqueeze(img_tensor, dim=0).to(device)
    with torch.no_grad():
        out = model(input_tensor)
        prob = torch.softmax(out, dim=1)[0]
        pred_cls = torch.argmax(prob).item()
        score = round(prob[pred_cls].item() * 100, 2)
    return f"识别手势数字：{pred_cls}，置信度：{score}%"


# 用Blocks布局实现双区域分开展示
with gr.Blocks(title="手势数字识别系统（0-9）") as demo:
    gr.Markdown("# 手势数字识别系统（0-9）")
    gr.Markdown("## 两种识别通道分离：本地图片上传 / 摄像头实时拍摄")

    # 左右分栏
    with gr.Row():
        # 左侧区域：上传照片识别
        with gr.Column(scale=1):
            gr.Markdown("### 通道1：上传本地手势图片")
            upload_input = gr.Image(type="numpy", label="上传图片")
            upload_btn = gr.Button("点击识别上传图片", variant="primary")

        # 右侧区域：实时摄像头识别
        with gr.Column(scale=1):
            gr.Markdown("### 通道2：摄像头实时拍摄识别")
            # 修改后
            cam_input = gr.Image(type="numpy", streaming=True, label="实时摄像头画面", sources="webcam")
            cam_btn = gr.Button("识别当前摄像头画面", variant="secondary")

    # 统一结果输出框
    result_output = gr.Textbox(label="识别结果", lines=2, interactive=False)

    # 绑定按钮点击事件，共用推理函数
    upload_btn.click(fn=predict_hand, inputs=upload_input, outputs=result_output)
    cam_btn.click(fn=predict_hand, inputs=cam_input, outputs=result_output)

if __name__ == "__main__":
    demo.launch()