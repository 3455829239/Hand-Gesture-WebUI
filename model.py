import torch
from torch import nn


class CustomNet(nn.Module):
    """自定义神经网络模型。
    请完成对__init__、forward方法的实现，以完成CustomNet类的定义。
    """

    def __init__(self):
        """初始化方法。
        在本方法中，请完成神经网络的各个模块/层的定义。
        请确保每层的输出维度与下一层的输入维度匹配。
        """
        super(CustomNet, self).__init__()

        # START----------------------------------------------------------
        # 卷积特征提取层 + BN层，提升收敛与区分度
        self.conv1 = nn.Conv2d(3, 16, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(16)
        self.conv2 = nn.Conv2d(16, 32, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm2d(32)

        self.max_pool = nn.MaxPool2d(2, 2)
        self.relu = nn.ReLU()
        # 自适应池化，自动统一特征尺寸，避免图片尺寸不匹配报错
        self.adap_pool = nn.AdaptiveAvgPool2d((8, 8))
        # 全连接分类层
        self.fc1 = nn.Linear(32 * 8 * 8, 128)
        self.dropout = nn.Dropout(0.4)
        self.fc2 = nn.Linear(128, 10)
        # END------------------------------------------------------------

    def forward(self, x):
        """前向传播过程。
        在本方法中，请完成对神经网络前向传播计算的定义。
        """
        # START----------------------------------------------------------
        # 卷积+BN+激活+池化
        x = self.max_pool(self.relu(self.bn1(self.conv1(x))))
        x = self.max_pool(self.relu(self.bn2(self.conv2(x))))
        # 自适应池化固定特征图大小
        x = self.adap_pool(x)
        # 展平特征，保留batch维度
        x = torch.flatten(x, start_dim=1)
        # 全连接前向计算
        x = self.relu(self.fc1(x))
        x = self.dropout(x)
        out = self.fc2(x)
        return out
        # END------------------------------------------------------------


if __name__ == "__main__":
    # 测试
    from dataset import CustomDataset
    from torchvision.transforms import ToTensor

    c = CustomDataset('./images/train.txt', './images/train', ToTensor)
    net = CustomNet()  # 实例化
    x = torch.unsqueeze(c[10]['image'], 0)  # 模拟一个模型的输入数据
    print(net.forward(x))  # 测试forward方法