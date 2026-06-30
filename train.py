import torch
from torch import nn
from torchvision.transforms import ToTensor
from torch.utils.data import DataLoader
from dataset import CustomDataset
from model import CustomNet


def train_loop(epoch, dataloader, model, loss_fn, optimizer, device):
    """定义训练流程。
    :param epoch: 定义训练的总轮次
    :param dataloader: 数据加载器
    :param model: 模型，需在model.py文件中定义好
    :param loss_fn: 损失函数
    :param optimizer: 优化器
    :param device: 训练设备，即使用哪一块CPU、GPU进行训练
    """
    # 将模型置为训练模式
    model.train()

    # START----------------------------------------------------------
    for cur_epoch in range(epoch):
        total_loss = 0.0
        total_correct = 0
        total_samples = 0
        for batch in dataloader:
            # dataset返回字典，取image、label
            img = batch["image"].to(device)
            label = batch["label"].to(device)

            optimizer.zero_grad()
            pred = model(img)
            loss = loss_fn(pred, label)
            loss.backward()
            optimizer.step()

            total_loss += loss.item()
            _, pred_cls = torch.max(pred, dim=1)
            total_correct += torch.sum(pred_cls == label).item()
            total_samples += img.size(0)
        avg_loss = total_loss / len(dataloader)
        acc = 100 * total_correct / total_samples
        print(f"Epoch {cur_epoch+1:3d} | Loss: {avg_loss:.4f} | Acc: {acc:.2f}%")
    # END------------------------------------------------------------

    # 保存模型
    torch.save(model, './models/model.pkl')


if __name__ == "__main__":
    # 定义模型超参数
    BATCH_SIZE = 32
    LEARNING_RATE = 1e-3
    EPOCH = 100

    # 模型实例化
    model = CustomNet()
    if torch.cuda.is_available():
        device = torch.device("cuda")
    else:
        device = torch.device("cpu")
    model.to(device)

    # 训练数据加载器
    train_dataloader = DataLoader(CustomDataset('./images/train.txt', './images/train', ToTensor),
                                  batch_size=BATCH_SIZE)
    # 损失函数
    loss_fn = nn.CrossEntropyLoss()
    # 学习率和优化器
    optimizer = torch.optim.SGD(model.parameters(), lr=LEARNING_RATE)
    # 调用训练方法
    train_loop(EPOCH, train_dataloader, model, loss_fn, optimizer, device)