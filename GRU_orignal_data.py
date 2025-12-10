import os
import torch
import torch.nn as nn
import pandas as pd
from torch.utils.data import Dataset, DataLoader


# 自定义数据集
class GeomagneticDataset(Dataset):

    def __init__(self, data, window_size=300, step_size=50):
        self.window_size = window_size
        self.step_size = step_size
        self.features = data.iloc[:, 1:4].values  # x, y, z地磁数据
        self.labels = data.iloc[:, 14:16].values  # 二维坐标

    def __len__(self):
        return (len(self.features) - self.window_size) // self.step_size + 1

    def __getitem__(self, idx):
        start = idx * self.step_size
        end = start + self.window_size
        x = self.features[start:end]
        y = self.labels[end - 1]  # 滑动窗口最后一个点的坐标
        return torch.tensor(x, dtype=torch.float32), torch.tensor(
            y, dtype=torch.float32)


# 定义GRU模型
class GRUModel(nn.Module):

    def __init__(self,
                 input_size=3,
                 hidden_size=128,
                 num_layers=2,
                 output_size=2):
        super(GRUModel, self).__init__()
        self.gru = nn.GRU(input_size,
                          hidden_size,
                          num_layers,
                          batch_first=True)
        self.fc = nn.Linear(hidden_size, output_size)

    def forward(self, x):
        out, _ = self.gru(x)
        out = self.fc(out[:, -1, :])  # 使用最后一个时间步的输出
        return out


def train_model():
    # 设置设备
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # 加载数据（使用全部数据作为训练集）
    X = pd.read_csv(
        "/home/jingl8001/GRU_orignal_data /增强数据-merge-mag-acc-200.csv",
        header=None)

    # 超参数设置
    window_size = 300
    batch_size = 256
    learning_rate = 0.001
    num_epochs = 500
    input_size = X.shape[1]  # 自动获取输入特征维度

    # 初始化数据集和数据加载器
    dataset = GeomagneticDataset(X, window_size=window_size, step_size=50)
    dataloader = DataLoader(dataset,
                            batch_size=batch_size,
                            shuffle=True,
                            num_workers=8)

    # 初始化模型、损失函数和优化器
    model = GRUModel(input_size=input_size).to(device)
    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)

    # 创建保存目录
    save_dir = "/home/jingl8001/GRU_orignal_data/train_result"
    os.makedirs(save_dir, exist_ok=True)

    # 训练循环
    best_loss = float('inf')
    best_epoch = 0

    for epoch in range(num_epochs):
        model.train()
        train_loss = 0.0

        for i, (x, y) in enumerate(dataloader):
            x, y = x.to(device), y.to(device)

            # 前向传播
            outputs = model(x)
            loss = criterion(outputs, y)

            # 反向传播和优化
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            train_loss += loss.item() * x.size(0)

        # 计算平均训练损失
        train_loss /= len(dataset)

        # 打印训练进度
        print(
            f'Epoch [{epoch + 1}/{num_epochs}], Train Loss: {train_loss:.4f}')

        # 保存最佳模型（基于训练损失）
        if train_loss < best_loss:
            best_loss = train_loss
            best_epoch = epoch + 1
            torch.save(model.state_dict(),
                       os.path.join(save_dir, f"best_gru.pth"))
            print(
                f'Saved best model at epoch {best_epoch} with Train Loss: {best_loss:.4f}'
            )

    print(
        f'Training completed. Best model saved at epoch {best_epoch} with Train Loss: {best_loss:.4f}'
    )


if __name__ == '__main__':
    train_model()
