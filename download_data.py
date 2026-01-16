import os
import zipfile
import tarfile
import subprocess
from huggingface_hub import snapshot_download

# 配置HF国内镜像，提升下载速度
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"

def download_vit_datasets(root_dir="./vit_datasets", skip_existing=True):
    """
    下载ViT实验所需核心数据集（ImageNet/ImageNet-21k/CIFAR-100/JFT-300M采样版）
    :param root_dir: 数据集根目录
    :param skip_existing: 跳过已下载数据集
    """
    os.makedirs(root_dir, exist_ok=True)

    # ========== 1. ImageNet-Val (遮挡测试/基础评估) ==========
    imagenet_val_dir = os.path.join(root_dir, "imagenet_val")
    if skip_existing and os.path.exists(imagenet_val_dir):
        print("✅ ImageNet-Val 已存在，跳过下载")
    else:
        print("📥 下载 ImageNet-Val (遮挡测试数据集)...")
        # 下载ImageNet-Val精简版（HF镜像）
        snapshot_download(
            repo_id="imagenet-1k/val",
            repo_type="dataset",
            local_dir=imagenet_val_dir,
            ignore_patterns=["*.txt", "README.md"]
        )
        print("✅ ImageNet-Val 下载完成")

    # ========== 2. CIFAR-100 (归纳偏置实验) ==========
    cifar100_dir = os.path.join(root_dir, "cifar100")
    if skip_existing and os.path.exists(cifar100_dir):
        print("✅ CIFAR-100 已存在，跳过下载")
    else:
        print("📥 下载 CIFAR-100 (归纳偏置实验数据集)...")
        # 自动下载并解压CIFAR-100
        import torchvision.datasets as datasets
        datasets.CIFAR100(root=cifar100_dir, train=True, download=True)
        datasets.CIFAR100(root=cifar100_dir, train=False, download=True)
        print("✅ CIFAR-100 下载完成")

    # ========== 3. ImageNet-21k 采样版 (预训练规模实验) ==========
    imagenet21k_dir = os.path.join(root_dir, "imagenet21k_sample")
    if skip_existing and os.path.exists(imagenet21k_dir):
        print("✅ ImageNet-21k 采样版已存在，跳过下载")
    else:
        print("📥 下载 ImageNet-21k 采样版 (预训练规模实验)...")
        # 下载ImageNet-21k小采样集（避免全量200GB+）
        subprocess.run(
            ["wget", "-c", "https://storage.googleapis.com/imagenet21k_resized/imagenet21k_train.tar.gz", "-P", root_dir],
            check=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE
        )
        # 解压
        with tarfile.open(os.path.join(root_dir, "imagenet21k_train.tar.gz"), "r:gz") as tar:
            tar.extractall(imagenet21k_dir)
        os.remove(os.path.join(root_dir, "imagenet21k_train.tar.gz"))
        print("✅ ImageNet-21k 采样版下载完成")

    # ========== 4. JFT-300M 采样版 (预训练规模实验) ==========
    jft300m_dir = os.path.join(root_dir, "jft300m_sample")
    if skip_existing and os.path.exists(jft300m_dir):
        print("✅ JFT-300M 采样版已存在，跳过下载")
    else:
        print("📥 下载 JFT-300M 采样版 (预训练规模实验)...")
        snapshot_download(
            repo_id="google/jft-300m-sample",
            repo_type="dataset",
            local_dir=jft300m_dir
        )
        print("✅ JFT-300M 采样版下载完成")

    # 目录汇总
    print("\n" + "="*50)
    print("📋 ViT实验数据集下载完成！目录结构：")
    print(f"  - ImageNet-Val (遮挡测试): {imagenet_val_dir}")
    print(f"  - CIFAR-100 (归纳偏置): {cifar100_dir}")
    print(f"  - ImageNet-21k (预训练规模): {imagenet21k_dir}")
    print(f"  - JFT-300M (预训练规模): {jft300m_dir}")
    print("="*50)

if __name__ == "__main__":
    download_vit_datasets(root_dir="./vit_datasets", skip_existing=True)