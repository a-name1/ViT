# ViT与CNN感受野可视化工具（基于Attention Rollout）

## 项目简介
这是一个用于可视化Vision Transformer (ViT) 和CNN模型感受野的工具，通过**Attention Rollout**算法生成ViT的注意力热力图，结合**Grad-CAM**生成CNN的感受野热力图，实现两者的直观对比。工具支持全本地运行，无任何网络依赖，模型和图像均从本地加载。

## 功能特点
- 全流程本地处理，无需网络连接
- 支持ViT模型的Attention Rollout可视化
- 支持ResNet50模型的Grad-CAM可视化
- 生成高分辨率对比图像（300DPI），适配PPT展示
- 自动验证环境依赖与版本兼容性
- 详细的错误提示与路径校验

## 依赖环境
- Python 3.x
- torch==2.1.0
- transformers==4.35.2
- matplotlib==3.8.2
- torchvision（兼容PyTorch版本）
- Pillow（图像处理）

## 安装方法
1. 克隆或下载本项目代码
2. 安装依赖包：
```bash
pip install torch==2.1.0 transformers==4.35.2 matplotlib==3.8.2 torchvision pillow
```

## 准备工作
需提前准备以下本地文件：
1. **测试图像**：支持JPG/PNG等常见格式
2. **ViT模型文件**：
   - 下载地址：[google/vit-base-patch16-224](https://huggingface.co/google/vit-base-patch16-224)
   - 需包含文件：`config.json`、`pytorch_model.bin`、`preprocessor_config.json`、`tokenizer_config.json`
3. **ResNet50权重文件**：
   - 下载地址：[resnet50-19c8e357.pth](https://download.pytorch.org/models/resnet50-19c8e357.pth)

## 使用步骤
1. 修改脚本中的路径配置（位于`if __name__ == "__main__":`部分）：
```python
LOCAL_IMG_PATH = "/path/to/your/image.png"  # 本地测试图像路径
LOCAL_VIT_DIR = "/path/to/vit-base-patch16-224"  # 本地ViT模型文件夹路径
LOCAL_CNN_WEIGHTS = "/path/to/resnet50.pth"  # 本地ResNet50权重路径
SAVE_IMG_PATH = "vit_vs_cnn_receptive_field.png"  # 结果图像保存路径
```

2. 运行脚本：
```bash
python AttentionRollout.py
```

3. 查看结果：
   - 程序会在控制台输出执行日志
   - 生成的对比图像会保存至`SAVE_IMG_PATH`指定路径

## 核心算法说明
### Attention Rollout（ViT可视化）
1. 提取ViT各层的注意力权重
2. 多头注意力融合（支持mean/max两种方式）
3. 模拟残差连接（A = 0.5 * V + 0.5 * I）
4. 矩阵相乘累积得到最终注意力分布
5. 提取[CLS] token对所有图像块的注意力
6. 上采样至原图尺寸生成热力图

### Grad-CAM（CNN可视化）
1. 选择ResNet50的layer4最后一个卷积层作为目标层
2. 通过前向钩子提取特征图，反向钩子提取梯度
3. 梯度全局平均池化计算权重
4. 权重与特征图加权求和生成热力图
5. ReLU激活保留正贡献区域
6. 上采样至原图尺寸生成最终热力图

## 输出说明
生成的图像包含三个部分：
- 左侧：原始输入图像
- 中间：ViT模型的Attention Rollout热力图
- 右侧：ResNet50的Grad-CAM热力图
- 右侧附带颜色条，表示注意力强度

## 注意事项
- 确保所有本地文件路径正确且文件完整
- 首次运行前请验证环境依赖是否满足
- 大型图像可能需要较长处理时间
- GPU加速需确保CUDA环境配置正确（程序会自动检测CUDA可用性）

## 常见问题
- **文件不存在错误**：检查图像、模型文件的路径是否正确
- **模型加载失败**：确认模型文件完整，未损坏
- **可视化异常**：尝试调整`discard_ratio`参数（建议范围0.8-0.95）
- **性能问题**：大型图像可先 resize 至合适尺寸再处理