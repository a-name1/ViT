import os
import numpy as np
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from timm import create_model

# 配置设备
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
# 数据集/模型路径
CIFAR100_DIR = "./vit_datasets/cifar100"
MODEL_SAVE_DIR = "./vit_inductive_bias_models"
os.makedirs(MODEL_SAVE_DIR, exist_ok=True)

# CIFAR-100预处理
transform_train = transforms.Compose([
    transforms.RandomCrop(32, padding=4),
    transforms.RandomHorizontalFlip(),
    transforms.ToTensor(),
    transforms.Normalize((0.5071, 0.4867, 0.4408), (0.2675, 0.2565, 0.2761))
])
transform_test = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.5071, 0.4867, 0.4408), (0.2675, 0.2565, 0.2761))
])

def load_cifar100():
    """加载CIFAR-100数据集（小规模训练）"""
    train_dataset = datasets.CIFAR100(
        root=CIFAR100_DIR, train=True, download=False, transform=transform_train
    )
    test_dataset = datasets.CIFAR100(
        root=CIFAR100_DIR, train=False, download=False, transform=transform_test
    )
    # 小规模采样（模拟60k样本）
    train_subset = torch.utils.data.Subset(train_dataset, range(60000))
    test_subset = torch.utils.data.Subset(test_dataset, range(10000))
    
    train_loader = DataLoader(train_subset, batch_size=128, shuffle=True, num_workers=4)
    test_loader = DataLoader(test_subset, batch_size=128, shuffle=False, num_workers=4)
    return train_loader, test_loader

def train_model(model, train_loader, test_loader, model_name, epochs=10):
    """从零训练模型（归纳偏置实验）"""
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.SGD(model.parameters(), lr=0.1, momentum=0.9, weight_decay=5e-4)
    scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=30, gamma=0.1)
    
    model.to(DEVICE)
    acc_history = []

    print(f"\n🚀 开始训练 {model_name} (从零训练)...")
    for epoch in range(epochs):
        model.train()
        train_loss = 0.0
        for batch_idx, (data, target) in enumerate(train_loader):
            data, target = data.to(DEVICE), target.to(DEVICE)
            optimizer.zero_grad()
            output = model(data)
            loss = criterion(output, target)
            loss.backward()
            optimizer.step()
            train_loss += loss.item()

        # 测试准确率
        model.eval()
        correct = 0
        total = 0
        with torch.no_grad():
            for data, target in test_loader:
                data, target = data.to(DEVICE), target.to(DEVICE)
                output = model(data)
                _, predicted = torch.max(output.data, 1)
                total += target.size(0)
                correct += (predicted == target).sum().item()
        acc = 100 * correct / total
        acc_history.append(acc)
        scheduler.step()

        print(f"Epoch [{epoch+1}/{epochs}] | Loss: {train_loss/len(train_loader):.4f} | Test Acc: {acc:.2f}%")

    # 保存模型
    torch.save(model.state_dict(), os.path.join(MODEL_SAVE_DIR, f"{model_name}_scratch.pth"))
    return acc_history

def inductive_bias_experiment():
    """归纳偏置实验（ViT-B/16 vs ResNet-50）"""
    # 1. 加载数据集
    print("📥 加载CIFAR-100数据集...")
    train_loader, test_loader = load_cifar100()

    # 2. 初始化模型（无预训练权重）
    print("🔧 初始化模型（从零训练）...")
    vit_b16 = create_model(
        "vit_base_patch16_224", pretrained=False, num_classes=100, img_size=32
    )
    resnet50 = create_model(
        "resnet50", pretrained=False, num_classes=100
    )

    # 3. 训练模型
    vit_acc = train_model(vit_b16, train_loader, test_loader, "ViT-B/16", epochs=10)
    resnet_acc = train_model(resnet50, train_loader, test_loader, "ResNet-50", epochs=10)

    # 4. 绘制收敛曲线
    plt.figure(figsize=(10, 6))
    plt.plot(range(1, 11), vit_acc, label="ViT-B/16", color="orange", linewidth=2)
    plt.plot(range(1, 11), resnet_acc, label="ResNet-50", color="blue", linewidth=2)
    plt.xlabel("训练轮数 (Epoch)")
    plt.ylabel("Test Top-1 准确率 (%)")
    plt.title("归纳偏置实验（从零训练CIFAR-100）")
    plt.legend()
    plt.grid(True)
    plt.savefig("./inductive_bias_result.png", dpi=300, bbox_inches="tight")
    print("\n✅ 归纳偏置实验完成！结果图保存为: inductive_bias_result.png")

if __name__ == "__main__":
    inductive_bias_experiment()