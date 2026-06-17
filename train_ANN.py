import numpy as np
import pandas as pd
from pyvqnet.optim import adam
from pyvqnet.nn.loss import CategoricalCrossEntropy
from pyvqnet.nn.linear import Linear
from pyvqnet.nn.module import Module
from pyvqnet.data import data_generator as dataloader
from pyvqnet.nn import activation as F
from pyvqnet.utils import set_random_seed



# 模型定义
class Model(Module):
    def __init__(self):
        super(Model, self).__init__()
        self.layer1 = Linear(input_channels=54, output_channels=30, use_bias=None)
        self.layer2 = Linear(input_channels=30, output_channels=2, use_bias=None)

    def forward(self, x):
        x = self.layer1(x)
        x = self.layer2(x)
        x = F.Softmax()(x)
        return x


def get_accuary(result, data_y):
    result, data_y = np.array(result.data), np.array(data_y.data)
    score = np.sum(np.argmax(result, axis=1) == np.argmax(data_y, axis=1))
    return score


# 获取训练数据（删除验证集部分）
def get_train_data(delete_start, delete_end):
    data = pd.read_csv("data_train8000.csv")
    data = data.fillna(0)
    data = np.array(data)
    data = np.delete(data, 0, 1)
    data = np.delete(data, 0, 1)

    label = data[:, 0]
    label = np.array(label, np.int32)
    data_yy = np.eye(2)[label].reshape(-1, 2)

    data_xx = np.delete(data, 0, 1)

    data_xxx = np.sum(data_xx, axis=1, keepdims=True)
    data_xx = data_xx / data_xxx
    data_xx = np.array(data_xx)

    # 删除当前折的验证集
    data_xx = np.delete(data_xx, slice(delete_start, delete_end), axis=0)
    data_yy = np.delete(data_yy, slice(delete_start, delete_end), axis=0)

    return data_xx, data_yy

# 获取验证数据
def get_val_data(val_start, val_end):
    """获取当前折的验证集数据"""
    data = pd.read_csv("data_train8000.csv")
    data = data.fillna(0)
    data = np.array(data)
    data = np.delete(data, 0, 1)
    data = np.delete(data, 0, 1)

    label = data[:, 0]
    label = np.array(label, np.int32)
    data_yy = np.eye(2)[label].reshape(-1, 2)

    data_xx = np.delete(data, 0, 1)

    data_xxx = np.sum(data_xx, axis=1, keepdims=True)
    data_xx = data_xx / data_xxx
    data_xx = np.array(data_xx)

    # 只取验证集部分
    data_xx = data_xx[val_start:val_end, :]
    data_yy = data_yy[val_start:val_end, :]

    return data_xx, data_yy



# 训练单个模型
def train_model(x_train, y_train, fold_num, epochs=100, lr=0.01, batch_size=64):
    model = Model()
    optimizer = adam.Adam(model.parameters(), lr=lr)
    criterion = CategoricalCrossEntropy()

    for epoch in range(epochs):
        model.train()
        sum_loss = 0
        accuary = 0
        total = 0
        for data_x, data_y in dataloader(x_train, y_train, batch_size, False):
            optimizer.zero_grad()
            output = model(data_x)
            loss = criterion(data_y, output)
            loss.backward()
            optimizer.step()

            sum_loss += loss.item() * len(data_x)
            accuary += get_accuary(output, data_y)
            total += len(data_x)

        epoch_train_loss = sum_loss / total
        epoch_train_acc = accuary / total

        if epoch % 10 == 0 or epoch == epochs - 1:
            print(
                f"Fold {fold_num} Epoch {epoch}: train_loss={epoch_train_loss:.16f}, train_acc={epoch_train_acc:.16f}")

    return model

# ========== 训练集测试函数 ==========
def evaluate_train_set(model, x_train, y_train):
    """在训练集上测试模型（训练结束后测试）"""
    model.eval()
    criterion = CategoricalCrossEntropy()

    sum_loss = 0
    accuary = 0
    total = 0

    for data_x, data_y in dataloader(x_train, y_train, 1, False):
        output = model(data_x)
        accuary += get_accuary(output, data_y)
        loss = criterion(data_y, output)
        sum_loss += loss.item()
        total += 1

    train_loss = sum_loss / total
    train_acc = accuary / total

    return train_loss, train_acc

# ========== 验证集测试函数 ==========
def evaluate_val_set(model, x_val, y_val):
    """在验证集上测试模型"""
    model.eval()
    criterion = CategoricalCrossEntropy()

    val_sum_loss = 0
    val_accuary = 0
    val_total = 0

    for data_x, data_y in dataloader(x_val, y_val, 1, False):
        output = model(data_x)
        val_accuary += get_accuary(output, data_y)
        loss = criterion(data_y, output)
        val_sum_loss += loss.item()
        val_total += 1

    val_loss = val_sum_loss / val_total
    val_acc = val_accuary / val_total

    return val_loss, val_acc

# 10折交叉验证
def run_10fold_cv(epochs=100, lr=0.01, batch_size=64):
    # 随机种子列表（对应你的10个种子）
    seeds = [36, 233, 250, 28, 31, 160, 180, 4, 142, 78]
    fold_size = 800

    for fold in range(10):
        print(f"\n========== Fold {fold + 1}/10 ==========")

        # 设置随机种子
        set_random_seed(seeds[fold])

        val_start = fold * fold_size
        val_end = (fold + 1) * fold_size

        print(f"训练集: 删除 [{val_start}, {val_end})")
        print(f"验证集: 取 [{val_start}, {val_end})")

        # 获取训练数据
        x_train, y_train = get_train_data(val_start, val_end)

        # 获取验证数据
        x_val, y_val = get_val_data(val_start, val_end)

        # 训练
        model = train_model(x_train, y_train, fold + 1, epochs, lr, batch_size)

        # 训练结束后，测试训练集数据
        train_test_loss, train_test_acc = evaluate_train_set(model, x_train, y_train)
        print(
            f"Fold {fold + 1} Training Set Test (after training): Loss={train_test_loss:.16f}, Acc={train_test_acc:.16f}")

        # 测试验证集数据
        val_loss, val_acc = evaluate_val_set(model, x_val, y_val)
        print(f"Fold {fold + 1} Validation Set Test: Loss={val_loss:.16f}, Acc={val_acc:.16f}")

        # 训练结束后计算参数
        np.set_printoptions(threshold=np.inf)
        cc = model.state_dict()
        w1 = list(cc.values())[0]
        w2 = list(cc.values())[1]
        w1 = w1.to_numpy()
        w2 = w2.to_numpy()
        ww = np.dot(w1, w2)

        topogivitys = []
        for i in range(0, 54):
            wl = ww[i][1] - ww[i][0]
            topogivitys.append(wl)

        print(f"\n========== Fold {fold + 1} Parameter Calculation Results ==========")
        print(topogivitys)
        print("=" * 50)

if __name__ == "__main__":
    run_10fold_cv(epochs=100, lr=0.01, batch_size=64)