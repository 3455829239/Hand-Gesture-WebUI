import torch
from torch.utils.data import DataLoader
from torchvision.transforms import ToTensor
from dataset import CustomDataset


def test(dataloader, model, device):
    """定义测试流程。
    :param dataloader: 数据加载器
    :param model: 训练好的模型
    :param device: 测试使用的设备，即使用哪一块CPU、GPU进行模型测试
    """
    # 将模型置为评估（测试）模式
    model.eval()

    size = len(dataloader.dataset)  # 测试集样本总数
    correct_num = 0                 # 预测正确的样本数

    # START----------------------------------------------------------
    # 测试不计算梯度，节省内存
    with torch.no_grad():
        for batch in dataloader:
            # dataset返回字典格式，读取图片与标签
            img = batch["image"].to(device)
            label = batch["label"].to(device)
            # 前向传播预测
            pred = model(img)
            # 取预测概率最大的类别
            pred_class = torch.argmax(pred, dim=1)
            # 累加正确样本数量
            correct_num += torch.sum(pred_class == label).item()
    # 计算整体准确率
    accuracy = correct_num / size
    print(f"测试集总样本数：{size}，预测正确数：{correct_num}")
    print(f"测试集识别准确率：{accuracy * 100:.2f}%")
    # END------------------------------------------------------------


if __name__ == "__main__":
    # 加载训练好的模型
    model = torch.load('./models/model.pkl',weights_only=False)
    if torch.cuda.is_available():
        device = torch.device("cuda")
    else:
        device = torch.device("cpu")
    model.to(device)

    # 测试数据加载器
    test_dataloader = DataLoader(CustomDataset('./images/test.txt', './images/test', ToTensor),
                                 batch_size=32)
    # 运行测试函数
    test(test_dataloader, model, device)