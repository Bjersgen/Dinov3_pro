from transformers import AutoImageProcessor, AutoModel
from transformers.image_utils import load_image
import torch
import numpy as np
from PIL import Image
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from torchvision import transforms
import os
import sys
import math
import cv2
import torch.nn.functional as F

# 配置：你的本地仓库与权重路径
REPO_DIR = r"C://Users//60105//Desktop//Dinov3_project//dinov3"
# CKPT_PATH = r"C://Users//60105//Desktop//Dinov3_project//model//dinov3_vits16plus_pretrain_lvd1689m-4057cbaa.pth"
CKPT_PATH = r"model//dinov3_vitl16_pretrain_lvd1689m-8aa4cbdd.pth"
IMAGE_SOURCE=r"C://Users//60105//Desktop//Dinov3_project//data//2021-07-14 大理洱源马鞍山风电场光伏区//巡检影像//DJI_202107151000_004_#03-route-60m//DJI_20210715102827_0001_W.jpg"
# IMAGE_SOURCE = r"C://Users//60105//Desktop//双光数据集//mix_PV_data_yiran//images//train//DJI_20230308110334_0027_T.jpg"
# IMAGE_SOURCE = "http://images.cocodataset.org/val2017/000000039769.jpg"  # 可改成本地图片路径

IMG_SIZE = 2048  # 输入尺寸（建议取16的倍数，便于vits16网格整除）
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def load_image_any(src: str) -> Image.Image:
    if src.startswith("http://") or src.startswith("https://"):
        from transformers.image_utils import load_image as hf_load_image
        img = hf_load_image(src)
    else:
        img = Image.open(src).convert("RGB")
    return img
def build_transform(img_size: int):
    # 标准 ImageNet 归一化
    IMAGENET_MEAN = (0.485, 0.456, 0.406)
    IMAGENET_STD = (0.229, 0.224, 0.225)
    return transforms.Compose([
        transforms.Resize(img_size, interpolation=Image.BICUBIC),
        transforms.CenterCrop(img_size),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])
def try_load_dinov3_model(repo_dir: str, ckpt_path: str, device: torch.device):
    # 优先通过 torch.hub 从本地仓库加载（要求仓库包含 hubconf.py）
    names_to_try = [
        # "dinov3_vits16plus",
        # "dinov3_vitb16",
        "dinov3_vitl16",
        # "vit_small16plus",
        # "vit_small_patch16",
    ]
    model = None
    last_err = None
    for name in names_to_try:
        try:
            model = torch.hub.load(repo_dir, name, source="local", pretrained=False)
            print(f"[info] loaded model via torch.hub: {name}")
            break
        except Exception as e:
            last_err = e
    if model is None:
        # 退路：将仓库加入 sys.path，尝试常见的模型构造函数
        sys.path.insert(0, repo_dir)
        tried = False
        try:
            from models.vision_transformer import vit_small
            model = vit_small(patch_size=16)
            tried = True
            print("[info] built model via models.vision_transformer.vit_small(patch_size=16)")
        except Exception:
            pass
        if model is None:
            # 根据你仓库的实际API调整这里
            raise RuntimeError(f"无法从 {repo_dir} 构建 dinov3 模型，请告知仓库的模型构造函数或提供 hubconf.py。最后错误：{last_err}")

    # 加载权重
    state = torch.load(ckpt_path, map_location="cpu")
    if isinstance(state, dict):
        if "model" in state:
            state = state["model"]
        elif "state_dict" in state:
            state = state["state_dict"]
    missing, unexpected = model.load_state_dict(state, strict=False)
    if missing:
        print(f"[warn] missing keys: {len(missing)} (showing first 10): {missing[:10]}")
    if unexpected:
        print(f"[warn] unexpected keys: {len(unexpected)} (showing first 10): {unexpected[:10]}")

    model.eval().to(device)
    return model
@torch.no_grad()
def forward_patch_tokens(model, x: torch.Tensor):
    # 兼容多种前向返回，目标是拿到 patch token 特征 (B, N, C)
    y = None
    try:
        y = model.forward_features(x)  # timm风格
    except Exception:
        y = model(x)
    # print(f"[info] model output tokens: {y}")
    tokens = None
    if isinstance(y, dict):
        for k in ["x_norm_patchtokens", "patch_tokens", "tokens", "last_hidden_state", "x"]:
            if k in y and torch.is_tensor(y[k]):
                tokens = y[k]
                break
    if tokens is None:
        if torch.is_tensor(y):
            tokens = y
        elif isinstance(y, (list, tuple)) and len(y) > 0 and torch.is_tensor(y[0]):
            tokens = y[0]
        else:
            raise RuntimeError("无法从模型输出中提取patch tokens,请告知实际forward返回内容。")

    # 统一到 (B, N, C)，去掉特殊token（CLS/注册token等）
    if tokens.dim() == 4:
        # (B, H, W, C)
        B, H, W, C = tokens.shape
        return tokens.view(B, H * W, C), H

    B, N, C = tokens.shape
    g = int(round(math.sqrt(N)))
    # 如果包含特殊token（通常在前面），尝试剔除到最近平方数
    if g * g != N:
        g = int(math.floor(math.sqrt(N)))
        special = N - g * g
        if special > 0:
            tokens = tokens[:, special:, :]
        else:
            tokens = tokens[:, : g * g, :]
    return tokens, int(math.sqrt(tokens.shape[1]))
def pca_to_rgb(tokens_2d: np.ndarray) -> np.ndarray:

    # tokens_2d: (num_patches, C)
    pca = PCA(n_components=3, random_state=0)
    rgb = pca.fit_transform(tokens_2d)
    for c in range(3):
        m0, m1 = rgb[:, c].min(), rgb[:, c].max()
        rgb[:, c] = (rgb[:, c] - m0) / (m1 - m0 + 1e-6)
    return (rgb * 255).astype(np.uint8)

def pca_topk_maps(tokens_2d: np.ndarray, g: int, k: int = 12, whiten: bool = False):
    """
    计算前 k 个主成分的空间热力图，返回列表 [(pc_idx, map(g,g), explained_ratio), ...]
    map 已归一化到 [0,1]，explained_ratio 为该主成分解释的方差比例。
    """
    from sklearn.decomposition import PCA
    k = min(k, tokens_2d.shape[1])
    pca = PCA(n_components=k, whiten=whiten, random_state=0)
    scores = pca.fit_transform(tokens_2d)  # (N, k)
    evr = pca.explained_variance_ratio_
    outs = []
    for i in range(k):
        m = scores[:, i].reshape(g, g)
        m = (m - m.min()) / (m.max() - m.min() + 1e-6)
        outs.append((i, m, float(evr[i]) if i < len(evr) else 0.0))
    return outs

def pca_rgb_from_triplet(tokens_2d: np.ndarray, triplet=(0, 1, 2), whiten: bool = False) -> np.ndarray:
    """
    生成由任意三个主成分组成的 RGB 伪彩色图（展平为 (N,3) 的 uint8）。
    triplet 为主成分索引元组，例如 (3,4,5) 表示 PC4-6。
    """
    n = int(max(triplet)) + 1
    # 需要至少拟合到最大的那个主成分
    pca = PCA(n_components=n, whiten=whiten, random_state=0)
    scores = pca.fit_transform(tokens_2d)  # (N, n)
    rgb = np.stack([scores[:, i] for i in triplet], axis=1)  # (N, 3)
    # 分通道归一化到 [0,1]
    for c in range(3):
        ch = rgb[:, c]
        ch = (ch - ch.min()) / (ch.max() - ch.min() + 1e-6)
        rgb[:, c] = ch
    return (rgb * 255).astype(np.uint8)
def feature_l2_heatmap(tokens_2d: np.ndarray, g: int) -> np.ndarray:
    """
    tokens_2d: (N, C), g*g=N
    返回归一化到[0,1]的 (g,g) 热力图
    """
    l2 = np.linalg.norm(tokens_2d, axis=1)           # (N,)
    l2 = l2.reshape(g, g)
    l2 = (l2 - l2.min()) / (l2.max() - l2.min() + 1e-6)

    return l2
def topvar_channel_maps(tokens_2d: np.ndarray, g: int, k: int = 4):
    """
    选方差最大的 k 个通道进行可视化，返回 [(ch_idx, map(g,g)), ...]
    """
    # tokens_2d: (N, C) -> 按通道计算方差
    C = tokens_2d.shape[1]
    var = tokens_2d.var(axis=0)                      # (C,)
    order = np.argsort(-var)[:min(k, C)]
    maps = []
    for ch in order:
        fmap = tokens_2d[:, ch].reshape(g, g)
        # 归一化到 [0,1]
        fmap = (fmap - fmap.min()) / (fmap.max() - fmap.min() + 1e-6)
        maps.append((int(ch), fmap))
    return maps
def score_tile(tokens_np, g, count):
    """
    tokens_np: (N, C)  -- patch tokens
    g: grid size
    这里给三种可选分数，按需选一种：
    """
    # 1) patch L2 最大值（对局部异常敏感，简单稳）
    l2 = np.linalg.norm(tokens_np, axis=1)       # (N,)
    # s1 = float(l2.max())
    s1 = float(np.sum(l2))  # 或 patch L2 和

    # 2) patch L2 的上分位数（更抗噪）：比如95分位
    s2 = float(np.quantile(l2, 0.95))

    # 3) 若你有CLS，可把 forward 里也取出 cls，然后用 np.linalg.norm(cls)
    # s3 = float(np.linalg.norm(cls_np))
    print(f"[info]{count} patch scores: s1={s1}, s2={s2}")

    return s1  # 或 s2
def draw_topk_l2_boxes(img, model, save_dir="./candidates",
                       tile=512, stride=384, topk=20):
    """
    在原图上标出 L2 最大的 Top-K tiles,并保存。
    需要你已有的 build_transform / forward_patch_tokens。
    """
    H, W = img.height, img.width
    img_np = np.array(img.convert("RGB"))
    os.makedirs(save_dir, exist_ok=True)

    preprocess = build_transform(tile)
    scores = []   # (score, x0, y0, w, h, idx)
    patches = []  # 与 idx 一一对应

    # 遍历所有切片
    count = 0
    for y0 in range(0, H, stride):
        for x0 in range(0, W, stride):
            h = min(tile, H - y0)
            w = min(tile, W - x0)
            if h <= 0 or w <= 0:
                continue

            patch = np.zeros((tile, tile, 3), dtype=np.uint8)
            patch[:h, :w] = np.array(img)[y0:y0+h, x0:x0+w]

            tens = preprocess(Image.fromarray(patch)).unsqueeze(0).to(device)
            with torch.inference_mode():
                tokens, g = forward_patch_tokens(model, tens)
            tok = tokens[0].detach().cpu().numpy()  # (N, C)

            score = score_tile(tok, g, count)       # 用 numpy 计算分数
            # idx = len(patches)
            scores.append((score, x0, y0, w, h, count))
            patches.append(patch[:h, :w].copy())
            count += 1

    # 取 Top-K
    picks = sorted(scores, key=lambda x: x[0], reverse=True)[:topk]

    # 保存候选小图
    saved = []
    for rank, (score, x0, y0, w, h, count) in enumerate(picks, 1):
        out_path = os.path.join(
            save_dir, f"rank{rank:03d}_score{score:.4f}_x{x0}_y{y0}_w{w}_h{h}_idx{count}.jpg"
        )
        cv2.imwrite(out_path, cv2.cvtColor(patches[count], cv2.COLOR_RGB2BGR))
        print(f"[info] saved: {out_path}")
        saved.append(out_path)

    # 在原图上画框和分数
    for j, (score, x0, y0, w, h, count) in enumerate(picks, 1):
        color = (0, 255, 255)  # BGR: 黄
        cv2.rectangle(img_np, (x0, y0), (x0+w, y0+h), color, 2)
        cv2.putText(img_np, f"{j}:{score:.3f}", (x0+5, y0+20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2, cv2.LINE_AA)

    out_path = os.path.join(save_dir, "boxes.jpg")
    cv2.imwrite(out_path, img_np)
    print(f"[done] saved boxes to {out_path}")
    return picks



def main():

    assert os.path.isdir(REPO_DIR), f"REPO_DIR 不存在: {REPO_DIR}"
    assert os.path.isfile(CKPT_PATH), f"CKPT_PATH 不存在: {CKPT_PATH}"

    # 加载图像并预处理
    img = load_image_any(IMAGE_SOURCE).convert("RGB")
    print("原始图像大小:", img.size)
    disp_img = img.resize((IMG_SIZE, IMG_SIZE))
    tfm = build_transform(IMG_SIZE)
    x = tfm(img).unsqueeze(0).to(device)  # (1,3,H,W)

    # 加载模型与权重
    model = try_load_dinov3_model(REPO_DIR, CKPT_PATH, device)
    # picks = draw_topk_l2_boxes(img, model)
    model.prepare_tokens_with_masks(x)

    print(f"[info] model: {model}")

    # 前向得到 patch tokens
    tokens, g = forward_patch_tokens(model, x)   # tokens: (1, N, C)
    tokens_np = tokens[0].detach().cpu().numpy() # (N, C)
    print(f"[info] tokens shape: {tokens.shape}, grid: {g}x{g}")

    # PCA到伪彩色（默认前3主成分）
    rgb = pca_to_rgb(tokens_np).reshape(g, g, 3)
    rgb_img = Image.fromarray(rgb).resize((IMG_SIZE, IMG_SIZE), resample=Image.BILINEAR)

    # 可选：查看“次主要成分”的 RGB（例如 PC4-6）
    try:
        rgb_4_6 = pca_rgb_from_triplet(tokens_np, triplet=(3, 4, 5), whiten=False).reshape(g, g, 3)
        rgb_img_4_6 = Image.fromarray(rgb_4_6).resize((IMG_SIZE, IMG_SIZE), resample=Image.BILINEAR)
        rgb_img_4_6.save("pca_rgb_pc4_6.png")
        print("[done] saved: pca_rgb_pc4_6.png (PC4-6)")
    except Exception as e:
        print(f"[warn] PCA RGB (PC4-6) failed: {e}")
    try:
        rgb_1_3 = pca_rgb_from_triplet(tokens_np, triplet=(0, 1, 2), whiten=False).reshape(g, g, 3)
        rgb_img_1_3 = Image.fromarray(rgb_1_3).resize((IMG_SIZE, IMG_SIZE), resample=Image.BILINEAR)
        rgb_img_1_3.save("pca_rgb_pc1_3.png")
        print("[done] saved: pca_rgb_pc1_3.png (PC1-3)")
    except Exception as e:
        print(f"[warn] PCA RGB (PC1-3) failed: {e}")
    try:
        rgb_7_9 = pca_rgb_from_triplet(tokens_np, triplet=(6, 7, 8), whiten=False).reshape(g, g, 3)
        rgb_img_7_9 = Image.fromarray(rgb_7_9).resize((IMG_SIZE, IMG_SIZE), resample=Image.BILINEAR)
        rgb_img_7_9.save("pca_rgb_pc7_9.png")
        print("[done] saved: pca_rgb_pc7_9.png (PC7-9)")
    except Exception as e:
        print(f"[warn] PCA RGB (PC7-9) failed: {e}")

    
    # ===  可视化 2：通道范数热力图 ===
    l2map = feature_l2_heatmap(tokens_np, g)
    l2_img = Image.fromarray((l2map * 255).astype(np.uint8)).resize((IMG_SIZE, IMG_SIZE), Image.BILINEAR)

    # ===  可视化 3：方差最大的若干通道激活图 ===
    ch_maps = topvar_channel_maps(tokens_np, g, k=4)  # 你可以调 k 的大小

    # === 统一可视化与保存 ===
    cols = 3 + len(ch_maps)  # 输入、PCA、L2、若干通道
    fig, axes = plt.subplots(1, cols, figsize=(4 * cols, 4))

    axes[0].imshow(disp_img)
    axes[0].set_title("Input")
    axes[0].axis("off")

    axes[1].imshow(rgb_img)
    axes[1].set_title("PCA pseudo-color")
    axes[1].axis("off")

    idx = 2
    axes[idx].imshow(l2_img, cmap="inferno")
    axes[idx].set_title("Token L2 norm")
    axes[idx].axis("off")
    idx += 1

    for ch_idx, fmap in ch_maps:
        axes[idx].imshow(Image.fromarray((fmap * 255).astype(np.uint8)).resize((IMG_SIZE, IMG_SIZE), Image.BILINEAR),
                         cmap="viridis")
        axes[idx].set_title(f"Top-var ch {ch_idx}")
        axes[idx].axis("off")
        idx += 1

    plt.tight_layout()
    out_path = "dinov3_dense_viz_" + os.path.basename(CKPT_PATH) + ".png"
    plt.savefig(out_path, dpi=150)
    plt.show()
    print(f"[done] saved: {os.path.abspath(out_path)}")

    # === 附加可视化：前 K 个 PCA 主成分的灰度图拼图 ===
    try:
        K_PC = 12  # 你可以按需调整
        pc_maps = pca_topk_maps(tokens_np, g, k=K_PC, whiten=False)
        cols = 6
        rows = int(np.ceil(len(pc_maps) / cols)) if pc_maps else 0
        if rows > 0:
            fig2, axes2 = plt.subplots(rows, cols, figsize=(3 * cols, 3 * rows))
            axes2 = np.array(axes2).reshape(rows, cols)
            for i, (pc_idx, m, r) in enumerate(pc_maps):
                r_i, c_i = divmod(i, cols)
                axes2[r_i, c_i].imshow(
                    Image.fromarray((m * 255).astype(np.uint8)).resize((IMG_SIZE, IMG_SIZE), Image.BILINEAR),
                    cmap="viridis",
                )
                axes2[r_i, c_i].set_title(f"PC{pc_idx} ({r*100:.1f}%)")
                axes2[r_i, c_i].axis("off")
            for j in range(len(pc_maps), rows * cols):
                r_i, c_i = divmod(j, cols)
                axes2[r_i, c_i].axis("off")
            plt.tight_layout()
            out_path2 = "pca_topk_maps.png"
            plt.savefig(out_path2, dpi=150)
            plt.show()
            print(f"[done] saved: {os.path.abspath(out_path2)}")
    except Exception as e:
        print(f"[warn] PCA top-K maps visualization failed: {e}")

if __name__ == "__main__":
    main()