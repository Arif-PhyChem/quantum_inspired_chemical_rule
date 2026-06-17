import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
import torch.nn.functional as F


# Complex linear layer (no bias) / 复数线性层（无偏置）
class ComplexLinear(nn.Module):
    def __init__(self, input_dim, output_dim):
        super().__init__()
        # 初始化实数权重和虚数权重，使用小随机数避免梯度爆炸
        self.real_weight = nn.Parameter(torch.randn(input_dim, output_dim) * 0.1)
        self.imag_weight = nn.Parameter(torch.randn(input_dim, output_dim) * 0.1)

    def forward(self, x):
        # 分离输入的实部和虚部
        real = x.real
        imag = x.imag
        # 复数矩阵乘法: (a+bi)(c+di) = (ac-bd) + (ad+bc)i
        out_real = torch.matmul(real, self.real_weight) - torch.matmul(imag, self.imag_weight)
        out_imag = torch.matmul(real, self.imag_weight) + torch.matmul(imag, self.real_weight)
        return torch.complex(out_real, out_imag)


# Complex fully connected neural network 54-15-2 / 复数全连接神经网络 54-15-2
class ComplexFCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1 = ComplexLinear(54, 15)  # 输入维度54，隐藏层15
        self.fc2 = ComplexLinear(15, 2)  # 隐藏层15，输出2（二分类）

    def forward(self, x):
        x = self.fc1(x)
        x = self.fc2(x)
        # 计算复数输出的模长作为分类依据：|a+bi| = sqrt(a^2 + b^2)
        mag = x.real ** 2 + x.imag ** 2
        # 使用softmax归一化得到概率分布
        mag = F.softmax(mag, dim=1)
        return mag


# Calculate accuracy / 计算准确率
def get_accuary(result, data_y):
    """计算批次的准确率"""
    result, data_y = result.detach().cpu().numpy(), data_y.detach().cpu().numpy()
    score = np.sum(np.argmax(result, axis=1) == np.argmax(data_y, axis=1))
    return score


# ========== 训练数据加载函数 ==========
def get_train_data(val_start, val_end):
    """
    获取训练数据（删除当前折的验证集部分）

    数据处理流程（确保复数模平方和为1）：
    1. 原始数据 → 行归一化（每行和为1）
    2. 除以2 → 得到 p_i/2
    3. 开平方 → 得到振幅 sqrt(p_i/2)
    4. 转复数（实部=虚部=振幅）→ 模平方 = 2*(p_i/2) = p_i
    5. 整体模平方和 = sum(p_i) = 1 ✅

    参数:
        val_start: 验证集起始索引
        val_end: 验证集结束索引
    返回:
        data_xx_tensor: 复数类型的训练特征张量 [N, 54]
        data_yy_tensor: one-hot编码的训练标签张量 [N, 2]
    """
    data = pd.read_csv("data_train8000.csv")
    data = data.fillna(0)  # 填充缺失值
    data = np.array(data)

    data = np.delete(data, 0, 1)
    data = np.delete(data, 0, 1)

    label = data[:, 0]  # 标签列
    label = np.array(label, np.int32)
    data_yy = np.eye(2)[label].reshape(-1, 2)

    data_xx = np.delete(data, 0, 1)

    data_xx = np.array(data_xx, dtype=np.float64)

    # 行归一化（使每行和为1）=====
    row_sum = np.sum(data_xx, axis=1)
    row_sum = row_sum.reshape(-1, 1)
    data_xx = data_xx / row_sum

    data_xx = data_xx / 2.0
    data_xx = np.sqrt(data_xx)

    # 根据传入的验证集范围删除数据（删除验证集部分，只保留训练集）
    data_xx = np.delete(data_xx, slice(val_start, val_end), axis=0)
    data_yy = np.delete(data_yy, slice(val_start, val_end), axis=0)

    # 转换为复数格式（实部=特征值，虚部=特征值）
    x_complex = data_xx + data_xx * 1.0j
    x_complex = x_complex.real + x_complex.imag * 1j

    data_xx_tensor = torch.from_numpy(x_complex).to(torch.complex64)
    data_yy_tensor = torch.from_numpy(data_yy).to(torch.float32)

    return data_xx_tensor, data_yy_tensor


# ========== 验证数据加载函数 ==========
def get_val_data(val_start, val_end):
    """
    获取验证数据（取出当前折的验证集部分）
    数据处理流程与 get_train_data 完全相同

    参数:
        val_start: 验证集起始索引
        val_end: 验证集结束索引
    返回:
        data_xx_tensor: 复数类型的验证特征张量 [800, 54]
        data_yy_tensor: one-hot编码的验证标签张量 [800, 2]
    """
    data = pd.read_csv("data_train8000.csv")
    data = data.fillna(0)
    data = np.array(data)

    data = np.delete(data, 0, 1)
    data = np.delete(data, 0, 1)

    label = data[:, 0]
    label = np.array(label, np.int32)
    data_yy = np.eye(2)[label].reshape(-1, 2)

    data_xx = np.delete(data, 0, 1)
    data_xx = np.array(data_xx, dtype=np.float64)

    # 行归一化（使每行和为1）与 get_train_data 完全一致
    row_sum = np.sum(data_xx, axis=1)
    row_sum = row_sum.reshape(-1, 1)
    data_xx = data_xx / row_sum

    data_xx = data_xx / 2.0
    data_xx = np.sqrt(data_xx)

    # 只取验证集部分
    data_xx = data_xx[val_start:val_end, :]
    data_yy = data_yy[val_start:val_end, :]

    # 转换为复数格式和张量
    x_complex = data_xx + data_xx * 1.0j
    x_complex = x_complex.real + x_complex.imag * 1j
    data_xx_tensor = torch.from_numpy(x_complex).to(torch.complex64)
    data_yy_tensor = torch.from_numpy(data_yy).to(torch.float32)

    return data_xx_tensor, data_yy_tensor


# ========== 训练函数 ==========
def train_model(x_train, y_train, fold_num, epochs=100, lr=0.002):
    """
    训练CVNN模型

    参数:
        x_train, y_train: 训练数据
        fold_num: 当前折数（用于日志）
        epochs: 训练轮数
        lr: 学习率
    返回:
        model: 训练好的模型
    """
    model = ComplexFCNN()
    optimizer = optim.Adam(model.parameters(), lr=lr)
    criterion = nn.CrossEntropyLoss()

    # 创建训练数据加载器
    dataset = TensorDataset(x_train, y_train)
    train_loader = DataLoader(dataset, batch_size=64, shuffle=True)

    for epoch in range(epochs):
        # ----- 训练阶段 -----
        model.train()
        sum_loss = 0
        accuary = 0
        total = 0

        for data_x, data_y in train_loader:
            optimizer.zero_grad()
            output = model(data_x)
            loss = criterion(output, data_y)
            loss.backward()
            optimizer.step()

            sum_loss += loss.item() * data_x.size(0)
            accuary += get_accuary(output, data_y)
            total += data_x.size(0)

        epoch_train_loss = sum_loss / total
        epoch_train_acc = accuary / total

        # 打印训练信息
        if epoch % 10 == 0:
            print(f"Fold {fold_num} Epoch {epoch}: train_loss={epoch_train_loss:.6f}, train_acc={epoch_train_acc:.6f}")
    return model


# ========== 训练集测试函数 ==========
def evaluate_train_set(model, x_train, y_train):
    """
    在训练集上测试模型（训练结束后测试）

    参数:
        model: 训练好的模型
        x_train, y_train: 训练数据
    返回:
        train_test_loss: 训练集测试损失
        train_test_acc: 训练集测试准确率
    """
    model.eval()
    criterion = nn.CrossEntropyLoss()

    train_loader = DataLoader(TensorDataset(x_train, y_train), batch_size=1, shuffle=False)

    sum_loss = 0
    accuary = 0
    total = 0

    with torch.no_grad():
        for data_x, data_y in train_loader:
            output = model(data_x)
            accuary += get_accuary(output, data_y)
            loss = criterion(output, data_y)
            sum_loss += loss.item()
            total += 1

    train_loss = sum_loss / total
    train_acc = accuary / total

    return train_loss, train_acc


# ========== 验证集测试函数 ==========
def evaluate_val_set(model, x_val, y_val):
    """
    在验证集上测试模型

    参数:
        model: 训练好的模型
        x_val, y_val: 验证数据
    返回:
        val_loss: 验证损失
        val_acc: 验证准确率
    """
    model.eval()
    criterion = nn.CrossEntropyLoss()

    val_loader = DataLoader(TensorDataset(x_val, y_val), batch_size=1, shuffle=False)

    val_sum_loss = 0
    val_accuary = 0
    val_total = 0

    with torch.no_grad():
        for data_x, data_y in val_loader:
            output = model(data_x)
            val_accuary += get_accuary(output, data_y)
            loss = criterion(output, data_y)
            val_sum_loss += loss.item()
            val_total += 1

    val_loss = val_sum_loss / val_total
    val_acc = val_accuary / val_total

    return val_loss, val_acc


# ========== 权重计算函数 ==========
def compute_weight_result(model):
    """
    对训练好的模型权重进行计算，返回wv结果
    """
    torch.set_printoptions(threshold=float('inf'))
    cc = model.state_dict()

    w1_real_weight = list(cc.values())[0]
    w1_imag_weight = list(cc.values())[1]
    w2_real_weight = list(cc.values())[2]
    w2_imag_weight = list(cc.values())[3]

    w1_real_weight = w1_real_weight.numpy()
    w1_imag_weight = w1_imag_weight.numpy()
    w2_real_weight = w2_real_weight.numpy()
    w2_imag_weight = w2_imag_weight.numpy()

    w1 = w1_real_weight + 1j * w1_imag_weight
    w2 = w2_real_weight + 1j * w2_imag_weight
    w1 = w1.T
    w2 = w2.T
    w = np.dot(w2, w1)

    w_shang = []
    w_0 = w[0]
    for k in range(0, 54):
        for j in range(k, 54):
            t = 0
            aa = w_0[k]
            bb = w_0[j]
            u0 = aa.real
            v0 = aa.imag
            u1 = bb.real
            v1 = bb.imag
            if k == j:
                t = u0 * u1 + v0 * v1
            elif k != j:
                t = 2 * u0 * u1 + 2 * v0 * v1
            w_shang.append(t)

    w_xia = []
    w_0 = w[1]
    for k in range(0, 54):
        for j in range(k, 54):
            t = 0
            aa = w_0[k]
            bb = w_0[j]
            u0 = aa.real
            v0 = aa.imag
            u1 = bb.real
            v1 = bb.imag
            if k == j:
                t = u0 * u1 + v0 * v1
            elif k != j:
                t = 2 * u0 * u1 + 2 * v0 * v1
            w_xia.append(t)

    wv = [x - y for x, y in zip(w_xia, w_shang)]
    return wv


# ========== 10折交叉验证主函数 ==========
def run_10fold_cv(epochs=100, lr=0.002):
    """
    运行10折交叉验证

    参数:
        epochs: 训练轮数
        lr: 学习率
    """
    # 10折对应的随机种子（保持与原代码一致）
    seeds = [70, 208, 236, 7, 156, 32, 87, 94, 84, 51]
    fold_size = 800  # 每折800个样本（总共8000个样本）

    for fold in range(10):
        print(f"\n========== Fold {fold + 1}/10 ==========")

        # 1. 设置随机种子（保证可重复性）
        torch.manual_seed(seeds[fold])
        np.random.seed(seeds[fold])

        # 2. 计算当前折的验证集范围
        val_start = fold * fold_size
        val_end = (fold + 1) * fold_size

        print(f"训练集: 删除 [{val_start}, {val_end}) 的样本 (共{8000 - fold_size}个)")
        print(f"验证集: 取 [{val_start}, {val_end}) 的样本 (共{fold_size}个)")

        # 3. 获取训练数据（删除当前折的验证集）
        x_train, y_train = get_train_data(val_start, val_end)

        # 4. 获取验证数据
        x_val, y_val = get_val_data(val_start, val_end)

        # 5. 训练模型
        model = train_model(x_train, y_train, fold + 1, epochs, lr)

        # 6. 训练结束后，先测试训练集数据
        train_test_loss, train_test_acc = evaluate_train_set(model, x_train, y_train)
        print(
            f"Fold {fold + 1} Training Set Test (after training) / 训练集测试: Loss={train_test_loss:.6f}, Acc={train_test_acc:.6f}")

        # 7. 再测试验证集数据
        val_loss, val_acc = evaluate_val_set(model, x_val, y_val)
        print(f"Fold {fold + 1} Validation Set Test / 验证集测试: Loss={val_loss:.6f}, Acc={val_acc:.6f}")

        # 8. 对权重参数进行计算并打印结果
        print(f"\nFold {fold + 1} Weight Calculation Result / 权重计算结果:")
        wv_result = compute_weight_result(model)
        print(wv_result)

        print(f"\n========== Fold {fold + 1} Complete / 完成 ==========\n")


if __name__ == "__main__":
    # 运行10折交叉验证
    run_10fold_cv(epochs=100, lr=0.002)