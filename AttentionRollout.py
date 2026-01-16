
#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
基于Attention Rollout可视化ViT与CNN感受野（单文件全本地版）
依赖：torch==2.1.0, transformers==4.35.2, matplotlib==3.8.2
输出：vit_vs_cnn_receptive_field.png（300DPI高清图，适配PPT）
说明：全流程本地处理，无任何网络依赖，模型、图像均从本地加载
"""

# 全局导入（整合所有所需库，无冗余网络依赖）
import torch
import numpy as np
import matplotlib.pyplot as plt
import torchvision.models as models
from PIL import Image
from transformers import ViTForImageClassification, ViTImageProcessor
from torchvision import transforms
import os  # 用于本地文件、路径校验

# -------------------------- 1. 环境验证 --------------------------
def verify_environment():
    """验证环境配置与库版本兼容性"""
    print("="*50)
    print("环境验证中...")
    print("Transformers 版本：", __import__('transformers').__version__)
    print("PyTorch 版本：", torch.__version__)
    print("CUDA 是否可用（GPU加速）：", torch.cuda.is_available())
    if torch.cuda.is_available():
        print("GPU 设备：", torch.cuda.get_device_name(0))
    print("="*50)

# -------------------------- 2. 本地图像加载（全本地逻辑） --------------------------
def load_local_image(img_path="test_image.jpg"):
    """
    加载本地测试图像（无网络依赖）
    参数：img_path - 本地图像路径（默认脚本同目录下的test_image.jpg）
    返回：加载后的RGB图像
    """
    # 检查图像文件是否存在
    if not os.path.exists(img_path):
        raise FileNotFoundError(f"本地图像文件不存在：{img_path}\n请将图像文件放在指定路径，或修改img_path参数")
    
    # 加载并转换为RGB格式（适配后续模型处理）
    try:
        img = Image.open(img_path).convert('RGB')
        print(f"本地图像加载成功，路径：{img_path}，尺寸：{img.size}")
        return img
    except Exception as e:
        raise RuntimeError(f"加载本地图像失败：{e}\n请检查图像格式（支持JPG/PNG等常见格式）")

# -------------------------- 3. ViT模型（本地加载） --------------------------
def load_local_vit_model(vit_model_dir="./local_vit_model"):
    """
    加载本地预训练ViT模型与图像处理器（全离线，无网络下载）
    参数：vit_model_dir - 本地ViT模型文件夹路径（需提前缓存完整模型文件）
    返回：本地加载的ViT模型、图像处理器
    """
    # 校验本地模型文件夹是否存在
    if not os.path.isdir(vit_model_dir):
        raise FileNotFoundError(
            f"本地ViT模型文件夹不存在：{vit_model_dir}\n"
            "请提前下载模型文件至该目录，模型下载地址：https://huggingface.co/google/vit-base-patch16-224\n"
            "需下载的核心文件：config.json、pytorch_model.bin、preprocessor_config.json、tokenizer_config.json"
        )
    
    # 从本地文件夹加载模型与处理器
    try:
        image_processor = ViTImageProcessor.from_pretrained(vit_model_dir)
        vit_model = ViTForImageClassification.from_pretrained(
            vit_model_dir,
            output_attentions=True,  # 启用注意力权重输出（核心参数）
            return_dict=True
        )
        vit_model.eval()  # 评估模式，关闭训练层（dropout等）
        print(f"本地ViT模型加载成功，路径：{os.path.abspath(vit_model_dir)}")
        return vit_model, image_processor
    except Exception as e:
        raise RuntimeError(
            f"加载本地ViT模型失败：{e}\n"
            "请检查文件夹内文件完整性，确保包含所有必要的模型配置与权重文件"
        )

def attention_rollout(vit_model, inputs, img, discard_ratio=0.9, head_fusion="mean"):
    """
    实现修正后的 Attention Rollout 算法
    """
    with torch.no_grad():
        # 将输入移至模型相同设备（适配 GPU/CPU）
        inputs = {k: v.to(vit_model.device) for k, v in inputs.items()}
        outputs = vit_model(**inputs)
    
    # attentions 结构: (layer_1_attn, layer_2_attn, ..., layer_12_attn)
    # 每层形状: [batch_size, num_heads, seq_len, seq_len]
    attentions = outputs.attentions
    seq_len = attentions[0].shape[-1]
    device = attentions[0].device
    
    # 初始化 Rollout 矩阵为单位矩阵
    rollout_attn = torch.eye(seq_len, device=device)

    for layer_attn in attentions:
        # 1. 提取当前层的注意力，取 batch 中的第一个样本
        # 此时形状: [num_heads, seq_len, seq_len] -> [12, 197, 197]
        attn_heads = layer_attn[0]

        # 2. 融合多头 (Head Fusion)
        if head_fusion == "mean":
            # 在 0 维(heads)求平均，形状变为 [197, 197]
            fused_attn = attn_heads.mean(dim=0)
        elif head_fusion == "max":
            fused_attn = attn_heads.max(dim=0)[0]
        else:
            raise ValueError("head_fusion 仅支持 'mean' 或 'max'")

        # 3. 模拟残差连接 (Residual Connection)
        # 算法公式: A = 0.5 * V + 0.5 * I
        identity = torch.eye(seq_len, device=device)
        fused_attn = 0.5 * fused_attn + 0.5 * identity
        
        # 4. 归一化，确保每一行权重之和为 1
        fused_attn = fused_attn / (fused_attn.sum(dim=-1, keepdim=True) + 1e-8)

        # 5. 矩阵相乘累积 (Rollout)
        # [197, 197] * [197, 197] -> [197, 197]
        rollout_attn = torch.matmul(fused_attn, rollout_attn)

    # 6. 提取 [CLS] Token 结果
    # 我们关注 [CLS] 对所有 Patch 的注意力，排除 [CLS] 对自身的注意力
    cls_attn = rollout_attn[0, 1:] 
    
    # 7. 丢弃低权重噪声（可选，增强对比度）
    if discard_ratio > 0:
        flat_attn = cls_attn.flatten()
        threshold = torch.quantile(flat_attn, discard_ratio)
        cls_attn = torch.where(cls_attn > threshold, cls_attn, torch.tensor(0.0, device=device))

    # 8. 重构为二维网格 (14x14 for ViT-B/16)
    num_patches_side = int(np.sqrt(seq_len - 1))
    attn_grid = cls_attn.reshape(num_patches_side, num_patches_side).cpu().numpy()

    # 9. 线性插值上采样到原图尺寸
    upsample_transform = transforms.Compose([
        transforms.ToPILImage(),
        transforms.Resize((img.size[1], img.size[0]), Image.BICUBIC),
        transforms.ToTensor()
    ])
    
    attn_tensor = torch.from_numpy(attn_grid).unsqueeze(0)
    attn_map = upsample_transform(attn_tensor).squeeze().numpy()
    
    return attn_map

# -------------------------- 4. CNN模型（本地加载） --------------------------
def load_local_cnn_model(cnn_weights_path="./local_cnn_weights/resnet50-19c8e357.pth"):
    """
    加载本地预训练ResNet50模型（全离线，无网络下载）
    参数：cnn_weights_path - 本地ResNet50权重文件路径（需提前缓存）
    返回：本地加载的ResNet50模型、图像预处理流程
    """
    # 校验本地权重文件是否存在
    if not os.path.exists(cnn_weights_path):
        raise FileNotFoundError(
            f"本地ResNet50权重文件不存在：{cnn_weights_path}\n"
            "请提前下载权重文件至该路径，下载地址：https://download.pytorch.org/models/resnet50-19c8e357.pth"
        )
    
    # 初始化模型并加载本地权重
    try:
        cnn_model = models.resnet50(pretrained=False)  # 禁用在线下载
        cnn_model.load_state_dict(torch.load(cnn_weights_path))  # 加载本地权重
        cnn_model.eval()  # 评估模式
        print(f"本地ResNet50模型加载成功，权重路径：{os.path.abspath(cnn_weights_path)}")
    except Exception as e:
        raise RuntimeError(
            f"加载本地ResNet50模型失败：{e}\n"
            "请检查权重文件完整性，确保文件路径正确且未损坏"
        )
    
    # 定义与ViT一致的预处理逻辑，保证对比公平性
    cnn_preprocess = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    return cnn_model, cnn_preprocess

def grad_cam(cnn_model, input_tensor, img, target_layer=None):
    """实现Grad-CAM，生成CNN感受野热力图（本地模型适配版）"""
    # 默认目标层：ResNet50的layer4最后一个卷积层（感受野最大，特征最抽象）
    if target_layer is None:
        target_layer = cnn_model.layer4[-1]

    # 注册钩子提取特征图与梯度（适配本地CNN模型结构）
    feature_map = None
    grads = None
    def forward_hook(module, input, output):
        nonlocal feature_map
        feature_map = output.detach()
    def backward_hook(module, grad_input, grad_output):
        nonlocal grads
        grads = grad_output[0].detach()

    forward_handle = target_layer.register_forward_hook(forward_hook)
    backward_handle = target_layer.register_backward_hook(backward_hook)

    # 前向与反向传播，计算目标类别梯度
    output = cnn_model(input_tensor)
    pred_class = output.argmax(dim=1).item()
    cnn_model.zero_grad()
    output[0, pred_class].backward()

    # 计算Grad-CAM热力图核心逻辑
    weights = torch.mean(grads, dim=(2, 3), keepdim=True)  # 梯度全局平均池化
    cam = torch.sum(weights * feature_map, dim=1).squeeze()
    cam = torch.nn.functional.relu(cam)  # 只保留正贡献区域，过滤无效信息
    cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)  # 归一化至[0,1]

    # 上采样至原图尺寸，适配可视化需求
    upsample_transform = transforms.Compose([
        transforms.ToPILImage(),
        transforms.Resize((img.size[1], img.size[0]), Image.BICUBIC),
        transforms.ToTensor()
    ])
    cam_map = upsample_transform(cam.unsqueeze(0)).squeeze().numpy()

    # 移除钩子，避免影响模型后续使用
    forward_handle.remove()
    backward_handle.remove()
    return cam_map

# -------------------------- 5. 结果可视化与保存（全本地） --------------------------
def visualize_and_save(img, vit_attn_map, cnn_cam_map, save_path="vit_vs_cnn_receptive_field.png"):
    """对比可视化ViT与CNN结果，本地保存高分辨率图像（无网络依赖）"""
    # 图表样式配置（适配PPT，白色背景无网格，高清显示）
    plt.rcParams['font.size'] = 14
    plt.rcParams['figure.figsize'] = (18, 6)
    plt.rcParams['axes.grid'] = False
    plt.rcParams['savefig.dpi'] = 300
    plt.rcParams['figure.facecolor'] = 'white'

    # 创建1×3子图，依次展示原图、ViT热力图、CNN热力图
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3)

    # 绘制原图
    ax1.imshow(img)
    ax1.set_title("Original Image")
    ax1.axis('off')

    # 绘制ViT注意力热力图（叠加原图，透明度平衡显示）
    ax2.imshow(img)
    im2 = ax2.imshow(vit_attn_map, cmap='jet', alpha=0.5)
    ax2.set_title("ViT-B/16 (Attention Rollout)")
    ax2.axis('off')

    # 绘制CNN感受野热力图
    ax3.imshow(img)
    im3 = ax3.imshow(cnn_cam_map, cmap='jet', alpha=0.5)
    ax3.set_title("ResNet50 (Grad-CAM / Receptive Field)")
    ax3.axis('off')

    # 添加统一颜色条，保证对比度一致性
    cbar_ax = fig.add_axes([0.92, 0.15, 0.02, 0.7])
    fig.colorbar(im2, cax=cbar_ax, label='Attention Intensity')

    # 调整布局并本地保存图像，避免空白冗余
    plt.tight_layout()
    plt.savefig(
        save_path,
        bbox_inches='tight',
        facecolor='white',
        dpi=300
    )
    print(f"可视化图像已本地保存至：{os.path.abspath(save_path)}")
    plt.show()

# -------------------------- 6. 主执行流程（全本地，无网络） --------------------------
if __name__ == "__main__":
    # 可配置本地路径参数（根据实际文件位置调整）
    LOCAL_IMG_PATH = "/root/image.png"  # 本地测试图像路径
    LOCAL_VIT_DIR = "/root/models/vit-base-patch16-224"  # 本地ViT模型文件夹路径
    LOCAL_CNN_WEIGHTS = "/root/models/resnet50.pth"  # 本地ResNet50权重路径
    SAVE_IMG_PATH = "vit_vs_cnn_receptive_field.png"  # 结果图像保存路径

    try:
        # 步骤1：验证本地环境（确保库版本兼容）
        verify_environment()
        
        # 步骤2：加载本地图像（核心本地逻辑）
        img = load_local_image(LOCAL_IMG_PATH)
        
        # 步骤3：加载本地ViT模型并生成热力图
        vit_model, image_processor = load_local_vit_model(LOCAL_VIT_DIR)
        inputs = image_processor(images=img, return_tensors="pt")
        vit_attn_map = attention_rollout(vit_model, inputs, img, discard_ratio=0.9, head_fusion="mean")
        
        # 步骤4：加载本地CNN模型并生成热力图
        cnn_model, cnn_preprocess = load_local_cnn_model(LOCAL_CNN_WEIGHTS)
        cnn_input = cnn_preprocess(img).unsqueeze(0)
        cnn_cam_map = grad_cam(cnn_model, cnn_input, img)
        
        # 步骤5：本地可视化与保存结果
        visualize_and_save(img, vit_attn_map, cnn_cam_map, SAVE_IMG_PATH)
        
        print("="*50)
        print("执行完成！全流程本地处理，无任何网络依赖。")
        print("="*50)
    except Exception as e:
        print(f"="*50)
        print(f"执行失败：{e}")
        print(f"="*50)
