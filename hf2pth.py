import os, json, argparse, re
import torch
from collections import OrderedDict

try:
    from safetensors import safe_open
except ImportError:
    raise SystemExit("请先安装: pip install safetensors")

def load_safetensors_dir_to_state_dict(hf_dir: str) -> OrderedDict:
    """
    读取 Hugging Face 目录下的 safetensors（支持多分片）为一个 OrderedDict(state_dict)。
    要求目录中包含：
      - model.safetensors.index.json  (多分片情况)
        或
      - pytorch_model.safetensors     (单文件情况)
        或
      - model.safetensors             (单文件情况，部分模型命名)
    """
    hf_dir = os.path.abspath(hf_dir)
    index_json = os.path.join(hf_dir, "model.safetensors.index.json")
    single1 = os.path.join(hf_dir, "pytorch_model.safetensors")
    single2 = os.path.join(hf_dir, "model.safetensors")

    state = OrderedDict()

    if os.path.isfile(index_json):
        # 多分片合并
        with open(index_json, "r", encoding="utf-8") as f:
            index = json.load(f)
        weight_map = index["weight_map"]  # tensor_name -> shard filename

        # 预打开每个 shard，避免重复 IO
        shard_handles = {}
        for tname, shard in weight_map.items():
            shard_path = os.path.join(hf_dir, shard)
            if shard not in shard_handles:
                shard_handles[shard] = safe_open(shard_path, framework="pt", device="cpu")
            f = shard_handles[shard]
            state[tname] = f.get_tensor(tname)

    elif os.path.isfile(single1) or os.path.isfile(single2):
        # 单文件 safetensors
        path = single1 if os.path.isfile(single1) else single2
        with safe_open(path, framework="pt", device="cpu") as f:
            for key in f.keys():
                state[key] = f.get_tensor(key)
    else:
        raise FileNotFoundError(
            f"未发现 safetensors 文件或索引：\n- {index_json}\n- {single1}\n- {single2}"
        )

    return state

def strip_prefixes(state: OrderedDict, prefixes=("model.", "module.")) -> OrderedDict:
    """
    去除键名中的指定前缀。
    - prefixes: 要去除的前缀元组
    """
    out = OrderedDict()
    for k, v in state.items():
        nk = k
        for p in prefixes:
            if nk.startswith(p):
                nk = nk[len(p):]
        out[nk] = v
    return out

def convert_hf_to_dinov3(sd: OrderedDict) -> OrderedDict:
    """
    将 HF 模型的 state_dict 转换为 dinov3 所需格式。
    - sd: 原始的 state_dict
    """
    out = OrderedDict()
    unused = set(sd.keys())

    def pop(name):
        if name in sd:
            unused.discard(name)
            return sd[name]
        return None

    # embeddings → global tokens + patch_embed
    m = pop("embeddings.cls_token");        assert m is not None, "缺少 embeddings.cls_token"
    out["cls_token"] = m
    m = pop("embeddings.mask_token")
    if m is not None:
        out["mask_token"] = m
    m = pop("embeddings.register_tokens")
    if m is not None:
        out["storage_tokens"] = m

    w = pop("embeddings.patch_embeddings.weight"); b = pop("embeddings.patch_embeddings.bias")
    assert w is not None and b is not None, "缺少 embeddings.patch_embeddings.{weight,bias}"
    out["patch_embed.proj.weight"] = w
    out["patch_embed.proj.bias"] = b

    # 统计层数
    layer_ids = sorted({int(m.group(1)) for k in sd.keys() for m in [re.match(r"layer\.(\d+)\.", k)] if m})

    # 尝试最终 norm
    # 常见名字：'norm.weight/bias' 或 'ln_post.weight/bias'
    for cand_src, cand_dst in [("norm.weight", "norm.weight"),
                               ("norm.bias", "norm.bias"),
                               ("ln_post.weight", "norm.weight"),
                               ("ln_post.bias", "norm.bias")]:
        m = pop(cand_src)
        if m is not None:
            out[cand_dst] = m

    # 每层映射
    for i in layer_ids:
        pre = f"layer.{i}."

        # Norms
        for n_src, n_dst in [("norm1.weight", f"blocks.{i}.norm1.weight"),
                             ("norm1.bias",   f"blocks.{i}.norm1.bias"),
                             ("norm2.weight", f"blocks.{i}.norm2.weight"),
                             ("norm2.bias",   f"blocks.{i}.norm2.bias")]:
            m = pop(pre + n_src)
            if m is not None:
                out[n_dst] = m

        # LayerScale → ls*.gamma
        m = pop(pre + "layer_scale1.lambda1")
        if m is not None: out[f"blocks.{i}.ls1.gamma"] = m
        m = pop(pre + "layer_scale2.lambda1")
        if m is not None: out[f"blocks.{i}.ls2.gamma"] = m

        # Attention qkv 合并
        qw = pop(pre + "attention.q_proj.weight")
        kw = pop(pre + "attention.k_proj.weight")
        vw = pop(pre + "attention.v_proj.weight")
        qb = pop(pre + "attention.q_proj.bias")
        kb = pop(pre + "attention.k_proj.bias")
        vb = pop(pre + "attention.v_proj.bias")

        if qw is not None and kw is not None and vw is not None:
            # [out,in] 级联到 [3*out, in]
            out[f"blocks.{i}.attn.qkv.weight"] = torch.cat([qw, kw, vw], dim=0)
            if qb is not None and kb is not None and vb is not None:
                out[f"blocks.{i}.attn.qkv.bias"] = torch.cat([qb, kb, vb], dim=0)

        ow = pop(pre + "attention.o_proj.weight")
        ob = pop(pre + "attention.o_proj.bias")
        if ow is not None: out[f"blocks.{i}.attn.proj.weight"] = ow
        if ob is not None: out[f"blocks.{i}.attn.proj.bias"] = ob

        # MLP gate/up/down → w1/w3/w2（常见对应：gate=输入→expand，up=expand→expand，down=expand→输入）
        gw = pop(pre + "mlp.gate_proj.weight"); gb = pop(pre + "mlp.gate_proj.bias")
        uw = pop(pre + "mlp.up_proj.weight");   ub = pop(pre + "mlp.up_proj.bias")
        dw = pop(pre + "mlp.down_proj.weight"); db = pop(pre + "mlp.down_proj.bias")

        if gw is not None: out[f"blocks.{i}.mlp.w1.weight"] = gw
        if gb is not None: out[f"blocks.{i}.mlp.w1.bias"]   = gb
        if dw is not None: out[f"blocks.{i}.mlp.w2.weight"] = dw
        if db is not None: out[f"blocks.{i}.mlp.w2.bias"]   = db
        if uw is not None: out[f"blocks.{i}.mlp.w3.weight"] = uw
        if ub is not None: out[f"blocks.{i}.mlp.w3.bias"]   = ub

    # local_cls_norm（没有就用 norm 兜底）
    if "local_cls_norm.weight" not in out and "norm.weight" in out:
        out["local_cls_norm.weight"] = out["norm.weight"].clone()
    if "local_cls_norm.bias" not in out and "norm.bias" in out:
        out["local_cls_norm.bias"] = out["norm.bias"].clone()

    # 提示剩余未用键
    if unused:
        print(f"[warn] 未映射键数量: {len(unused)}（示例）:")
        for k in list(sorted(unused))[:20]:
            print("   ", k)

    # 关键键存在性检查
    need = ["cls_token", "patch_embed.proj.weight", "blocks.0.attn.qkv.weight"]
    miss = [k for k in need if k not in out]
    if miss:
        raise SystemExit(f"[fail] 关键键缺失: {miss}。此 HF 权重可能与 dinov3 结构不匹配。")

    return out

def main():
    ap = argparse.ArgumentParser(description="将 HF safetensors → dinov3 风格 .pth")
    ap.add_argument("--hf_dir", required=False, help="HF 模型目录（包含 safetensors）")
    ap.add_argument("--out_pth", required=False, help="输出 .pth 路径")
    args = ap.parse_args()

    sd_hf = load_safetensors_dir_to_state_dict("C://Users//60105//Desktop//Dinov3_project//model//dinov3-vit7b16-pretrain-lvd1689m")
    sd_hf = strip_prefixes(sd_hf, prefixes=("model.", "module."))
    sd_dino = convert_hf_to_dinov3(sd_hf)

    os.makedirs(os.path.dirname("C://Users//60105//Desktop//Dinov3_project//model//dinov3-vit7b16-pretrain-lvd1689m.pth"), exist_ok=True)
    torch.save(sd_dino, "C://Users//60105//Desktop//Dinov3_project//model//dinov3-vit7b16-pretrain-lvd1689m.pth")
    print(f"[ok] saved: C://Users//60105//Desktop//Dinov3_project//model//dinov3-vit7b16-pretrain-lvd1689m.pth")
    print(f"[info] keys: {len(sd_dino)}")

if __name__ == "__main__":
    main()
