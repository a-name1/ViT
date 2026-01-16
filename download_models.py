import os
import subprocess
import sys

# 配置HF国内镜像
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"

def install_dependencies():
    """安装ViT实验所需依赖"""
    print("🔧 安装ViT实验依赖库...")
    dependencies = [
        "torch>=2.0.0",
        "torchvision>=0.15.0",
        "timm>=0.9.0",  # 提供ViT/ResNet预训练模型
        "huggingface-hub>=0.16.4",
        "numpy",
        "matplotlib",
        "opencv-python"
    ]
    try:
        subprocess.check_call(
            [sys.executable, "-m", "pip", "install", "-q", "--no-cache-dir", *dependencies],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE
        )
        print("✅ 依赖安装完成")
    except Exception as e:
        print(f"❌ 依赖安装失败: {e}")
        sys.exit(1)

install_dependencies()

from huggingface_hub import snapshot_download
import timm

def download_vit_models(save_dir="./vit_models", skip_existing=True):
    """
    下载ViT实验所需模型（ViT-B/16、ResNet-50、ViT-L/16等）
    :param save_dir: 模型保存目录
    :param skip_existing: 跳过已下载模型
    """
    os.makedirs(save_dir, exist_ok=True)

    # 实验核心模型列表
    model_list = {
        "vit_base_patch16_224": "timm/vit_base_patch16_224.augreg_in21k",  # ViT-B/16
        "resnet50": "timm/resnet50.a1_in1k",  # ResNet-50
        "vit_large_patch16_224": "timm/vit_large_patch16_224.augreg_in21k",  # ViT-L/16
        "vit_huge_patch14_224": "timm/vit_huge_patch14_224.in21k"  # ViT-H/14
    }

    for model_name, hf_repo in model_list.items():
        model_path = os.path.join(save_dir, model_name)
        if skip_existing and os.path.exists(model_path):
            print(f"✅ {model_name} 已存在，跳过下载")
            continue

        print(f"\n📥 下载 {model_name} 模型...")
        try:
            # 方式1: 通过timm自动下载预训练权重
            model = timm.create_model(model_name, pretrained=True)
            timm.models.save_checkpoint(model, model_path)
            
            # 方式2: 兜底（HF Hub下载）
            if not os.path.exists(model_path):
                snapshot_download(
                    repo_id=hf_repo,
                    repo_type="model",
                    local_dir=model_path
                )
            print(f"✅ {model_name} 下载完成")
        except Exception as e:
            print(f"❌ {model_name} 下载失败: {e}")
            continue

    # 模型汇总
    print("\n" + "="*50)
    print("📋 ViT实验模型下载完成！")
    print(f"模型保存目录: {os.path.abspath(save_dir)}")
    print("💡 模型加载示例:")
    print("""
import timm
# 加载ViT-B/16
vit_b16 = timm.create_model('vit_base_patch16_224', pretrained=True, checkpoint_path='./vit_models/vit_base_patch16_224')
# 加载ResNet-50
resnet50 = timm.create_model('resnet50', pretrained=True, checkpoint_path='./vit_models/resnet50')
    """)
    print("="*50)

if __name__ == "__main__":
    download_vit_models(save_dir="./vit_models", skip_existing=True)