import pyvqnet.utils.storage
from pyqpanda import *
from pyvqnet.qnn.quantumlayer import QuantumLayer
from pyvqnet.optim import adam
from pyvqnet.nn.loss import CategoricalCrossEntropy
from pyvqnet.nn.linear import Linear
from pyvqnet.nn import ReLu
from pyvqnet.tensor import QTensor
from pyvqnet.nn.module import Module
from pyvqnet import nn
from pyvqnet.data import data_generator as dataloader
import numpy as np
import pandas as pd
from pyvqnet.qnn.measure import ProbsMeasure
from pyvqnet.nn import activation as F
from pyvqnet.utils import set_random_seed

# ========== 手动配置区域（每折修改这里）==========
# ========== Manual configuration area (modify per fold) ==========
# 当前是第几折 (1-10)
# Current fold number (1-10)
FOLD_NUM = 1

# 随机种子 (10折对应的种子)
# Fold 1: 184
# Fold 2: 25
# Fold 3: 205
# Fold 4: 57
# Fold 5: 137
# Fold 6: 72
# Fold 7: 203
# Fold 8: 77
# Fold 9: 190
# Fold 10: 3
SEED = 184

# 验证集的起始和结束位置 (每折800个)
# Validation set start and end indices (800 samples per fold)
# Fold 1: 0-800
# Fold 2: 800-1600
# Fold 3: 1600-2400
# Fold 4: 2400-3200
# Fold 5: 3200-4000
# Fold 6: 4000-4800
# Fold 7: 4800-5600
# Fold 8: 5600-6400
# Fold 9: 6400-7200
# Fold 10: 7200-8000
VAL_START = 0
VAL_END = 800

# 保存目录
# Save directory
SAVE_DIR = "results_HQCNN"
# ================================================
set_random_seed(SEED)

def to_list(data):
    """将特征向量转换为振幅编码所需格式"""
    """Convert feature vector to amplitude encoding format"""
    d_sum = np.sum(data, axis=0)
    data = data.tolist()
    new_data = [num / d_sum for num in data]
    new_data = np.sqrt(new_data)
    return new_data


def qvc_circuits(data, weights, qlist, clist, machine):
    """量子线路构建函数"""
    """Quantum circuit construction function"""
    machine = CPUQVM()
    machine.init_qvm()
    data = to_list(data)
    data = np.asarray(data)
    qubit = machine.qAlloc_many(6)
    cir_encode = Encode()
    cir_encode.amplitude_encode(qubit, data)

    prog = QProg()
    prog << cir_encode.get_circuit() \
    # 4个重复的块 (block)
    num_blocks = 4
    weight_idx = 0

    for block in range(num_blocks):
        # RX门层
        for i in range(6):
            prog << RX(qubit[i], weights[weight_idx])
            weight_idx += 1

        # RZ门层
        for i in range(6):
            prog << RZ(qubit[i], weights[weight_idx])
            weight_idx += 1

        # CNOT门层：所有可能的控制-目标组合（控制从5到0，目标从5到0，跳过相同）
        for control in range(5, -1, -1):
            for target in range(5, -1, -1):
                if control != target:
                    prog << CNOT(qubit[control], qubit[target])

    prob = ProbsMeasure([5, 4, 3, 2, 1, 0], prog, machine, qubit)
    return prob


class Model(Module):
    """HQCNN模型定义"""
    """HQCNN model definition"""
    def __init__(self):
        super(Model, self).__init__()
        # 量子层：48个参数，6个量子比特
        # Quantum layer: 48 parameters, 6 qubits
        self.qvc = QuantumLayer(qvc_circuits, 48, "cpu", 6)
        # 全连接层：64->24
        # Fully connected layer: 64->24
        self.layer1 = Linear(input_channels=64, output_channels=24, use_bias=None)
        # 全连接层：24->2
        # Fully connected layer: 24->2
        self.layer2 = Linear(input_channels=24, output_channels=2, use_bias=None)

    def forward(self, x):
        x = self.qvc(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = F.Softmax()(x)
        return x


def get_train_data():
    """获取训练数据（删除验证集部分）"""
    """Get training data (remove validation set portion)"""
    data = pd.read_csv("data_train8000.csv")
    data = data.fillna(0)
    data = np.array(data)
    data = np.delete(data, 0, 1)
    data = np.delete(data, 0, 1)

    label = data[:, 0]
    label = np.array(label, np.int32)
    data_yy = np.eye(2)[label].reshape(-1, 2)

    data_xx = np.delete(data, 0, 1)

    matrix_0 = np.zeros((8000, 10), dtype=float)
    data_xx = np.append(data_xx, matrix_0, axis=1)
    data_xx = np.array(data_xx, dtype=int)

    # 删除验证集部分
    # Remove validation set portion
    data_xx = np.delete(data_xx, slice(VAL_START, VAL_END), axis=0)
    data_yy = np.delete(data_yy, slice(VAL_START, VAL_END), axis=0)

    return data_xx, data_yy

def get_val_data():
    """获取验证数据（取出当前折的验证集部分）"""
    data = pd.read_csv("data_train8000.csv")
    data = data.fillna(0)
    data = np.array(data)
    data = np.delete(data, 0, 1)
    data = np.delete(data, 0, 1)

    label = data[:, 0]
    label = np.array(label, np.int32)
    data_yy = np.eye(2)[label].reshape(-1, 2)

    data_xx = np.delete(data, 0, 1)

    matrix_0 = np.zeros((8000, 10), dtype=float)
    data_xx = np.append(data_xx, matrix_0, axis=1)
    data_xx = np.array(data_xx, dtype=int)

    # 只取验证集部分
    data_xx = data_xx[VAL_START:VAL_END, :]
    data_yy = data_yy[VAL_START:VAL_END, :]

    return data_xx, data_yy

def get_accuary(result, data_y):
    """计算准确率"""
    """Calculate accuracy"""
    result, data_y = np.array(result.data), np.array(data_y.data)
    score = np.sum(np.argmax(result, axis=1) == np.argmax(data_y, axis=1))
    return score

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

# ========== 主训练流程 ==========
# ========== Main training loop ==========
print(f"\n========== Fold {FOLD_NUM}/10 ==========")
print(f"训练集: 删除 [{VAL_START}, {VAL_END})")  # Training set: remove

model = Model()
optimizer = adam.Adam(model.parameters(), lr=0.01)
criterion = CategoricalCrossEntropy()

# 获取训练数据
# Get training data
x_train, y_train = get_train_data()
x_val, y_val = get_val_data()

train_loss_list = []
train_acc_list = []
epochs = 100
batch_size = 64

for epoch in range(epochs):
    # 训练阶段
    # Training phase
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
    train_loss_list.append(epoch_train_loss)
    train_acc_list.append(epoch_train_acc)

    print(
        f"Fold {FOLD_NUM} Epoch {epoch}: train_loss={epoch_train_loss:.6f}, train_acc={epoch_train_acc:.6f}")

    # 训练结束后，测试训练集数据
    train_test_loss, train_test_acc = evaluate_train_set(model, x_train, y_train)
    print(f"Fold {FOLD_NUM} Training Set Test (after training): Loss={train_test_loss:.6f}, Acc={train_test_acc:.6f}")

    # 测试验证集数据
    val_loss, val_acc = evaluate_val_set(model, x_val, y_val)
    print(f"Fold {FOLD_NUM} Validation Set Test: Loss={val_loss:.6f}, Acc={val_acc:.6f}")

print(f"\n========== Fold {FOLD_NUM} 完成 ==========")
print(f"\n========== Fold {FOLD_NUM} Completed ==========")

np.set_printoptions(threshold=np.inf)
para = model.state_dict()
print(para)


# def calculate_topology_value(quantum_weights, w1, w2):
#     """
#     计算拓扑值 topo
#     quantum_weights: 量子线路的48个参数
#     w1: layer1的权重矩阵 (64x24)
#     w2: layer2的权重矩阵 (24x2)
#     """
#     # 构建量子线路并获取酉矩阵
#     machine = CPUQVM()
#     machine.init_qvm()
#     qubit = machine.qAlloc_many(6)
#
#     prog = QProg()
#     num_blocks = 4
#     weight_idx = 0
#
#     for block in range(num_blocks):
#         for i in range(6):
#             prog << RX(qubit[i], quantum_weights[weight_idx])
#             weight_idx += 1
#         for i in range(6):
#             prog << RZ(qubit[i], quantum_weights[weight_idx])
#             weight_idx += 1
#         for control in range(5, -1, -1):
#             for target in range(5, -1, -1):
#                 if control != target:
#                     prog << CNOT(qubit[control], qubit[target])
#
#     # 获取酉矩阵
#     result = get_unitary(prog, positive_seq=False)
#     matrix = np.array(result).reshape(64, 64)
#     matrix = np.delete(matrix, (54, 55, 56, 57, 58, 59, 60, 61, 62, 63), axis=1)
#
#     # 计算 ww = w1 * w2
#     ww = np.dot(w1, w2)
#
#     # 计算 www (64个值)
#     www = []
#     for i in range(0, 64):
#         wl = ww[i][1] - ww[i][0]
#         www.append(wl)
#
#     # 计算 topo
#     topo = []
#     for k in range(0, 54):
#         for j in range(k, 54):
#             t = 0
#             for i in range(0, 64):
#                 a = matrix[i][k]
#                 b = matrix[i][j]
#                 u1 = a.real
#                 v1 = a.imag
#                 u2 = b.real
#                 v2 = b.imag
#                 if k == j:
#                     t = t + www[i] * (u1 * u2) + www[i] * (v1 * v2)
#                 else:
#                     t = t + 2 * www[i] * (u1 * u2) + 2 * www[i] * (v1 * v2)
#             topo.append(t)
#
#     return topo