# MedicalNER-Qwen3 训练/推理镜像（昇腾 NPU v3.0，适配 Qwen3.8-27B 4× 910B 分布式训练）
#
# 基于交大昇腾公共基础镜像（已内置 CANN 8.2rc1 / Python 3.10 / torch 2.6.0 / torch_npu 2.6.0 / MindSpeed）。
# 原则：
#   1. 不覆盖基础镜像里的 torch / torchvision / torchaudio / torch_npu / apex / numpy 及任何 Ascend 环境变量；
#   2. 升级至 Python 3.10 兼容的 transformers>=5.3.0,<6.0.0（5.20.x）+ peft>=0.18.0,<0.22.0（0.21.x）
#      + accelerate>=1.10.0,<1.16.0（1.15.x）+ deepspeed>=0.16.0，
#      支持 Qwen3.8-27B（qwen3_5 混合 Gated DeltaNet + Gated Attention 架构）与 4 卡 ZeRO-3/FSDP 纯 BF16 LoRA；
#   3. 禁用 DeepSpeed CUDA 扩展编译（DS_BUILD_OPS=0 等），纯 Python/NPU 模式安装，不引入任何 CUDA 专用依赖；
#   4. 内置独立版 npu_flash_attn.py（自带 NPU SDPA 数学自检与 bool mask/GQA 兼容）；
#   5. 全文不使用 BuildKit heredoc，兼容调试机 legacy docker builder。
#
# 构建方式（在交大调试机 szaic-hpc-debug-0003 仓库根目录执行）：
#   IMAGE_TAG=v3.0 bash scripts/build_medicalner_qwen3_npu_image.sh --push
FROM hub.szaic.com/sjtu-base/sjtu_base-pytorch-for-ascend:cann8.2rc1-torch2.6.0-py3.10

SHELL ["/bin/bash", "-c"]

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONNOUSERSITE=1 \
    PIP_NO_CACHE_DIR=1 \
    HF_ENDPOINT=https://hf-mirror.com

RUN sed -i -r 's@(archive|security|ports)\.ubuntu\.com@mirrors.aliyun.com@g' /etc/apt/sources.list 2>/dev/null || true \
    && apt-get update \
    && apt-get install -y --no-install-recommends \
         git vim wget curl ca-certificates sudo tmux screen jq less \
    && apt-get clean \
    && rm -rf /var/lib/apt/lists/* \
    && git config --system http.version HTTP/1.1

RUN pip config set global.index-url https://pypi.tuna.tsinghua.edu.cn/simple \
    && pip install --upgrade pip setuptools wheel

# 锁定基础镜像里已装好的 Ascend 核心包版本，防止 pip 安装其他依赖时意外覆盖 torch / torch_npu / numpy
RUN python3 -c "import importlib.metadata as md, pathlib; \
    keep = {'torch', 'torchvision', 'torchaudio', 'torch-npu', 'torch_npu', 'apex', 'numpy'}; \
    lines = sorted({d.metadata['Name'] + '==' + d.version for d in md.distributions() if (d.metadata['Name'] or '').lower() in keep}); \
    pathlib.Path('/tmp/base-constraints.txt').write_text('\n'.join(lines) + '\n', encoding='utf-8'); \
    print('[docker] base constraints:\n' + '\n'.join(lines))"

COPY requirements-npu.txt /tmp/requirements-npu.txt
RUN DS_BUILD_OPS=0 DS_BUILD_AIO=0 DS_BUILD_EVOFORMER_ATTN=0 DS_BUILD_SPARSE_ATTN=0 \
    pip install -c /tmp/base-constraints.txt -r /tmp/requirements-npu.txt \
    && rm -f /tmp/requirements-npu.txt /tmp/base-constraints.txt

# 安装独立版昇腾 SDPA/FlashAttention 兼容模块到 site-packages（普通用户只读可用，不依赖 LLaMA-Factory）
# 构建阶段调试机未挂载宿主机 Ascend 驱动库（libascend_hal.so），需设 TORCH_DEVICE_BACKEND_AUTOLOAD=0 仅做静态导入自检，不影响运行时自动加载 torch_npu
COPY npu_flash_attn.py /opt/ascend_patch/npu_flash_attn.py
RUN TORCH_DEVICE_BACKEND_AUTOLOAD=0 python3 -c "import importlib.metadata as md, importlib.util, pathlib, py_compile, shutil, sysconfig; \
    dst = pathlib.Path(sysconfig.get_paths()['purelib']) / 'npu_flash_attn.py'; \
    shutil.copy2('/opt/ascend_patch/npu_flash_attn.py', dst); \
    dst.chmod(0o644); \
    py_compile.compile(str(dst), doraise=True); \
    print('[docker] installed:', dst); \
    from transformers import AutoModelForCausalLM, Qwen3_5ForCausalLM, Trainer, TrainingArguments; \
    from transformers.utils import is_accelerate_available; \
    assert is_accelerate_available(), 'accelerate version incompatible with transformers'; \
    import peft, accelerate; \
    assert importlib.util.find_spec('deepspeed') is not None, 'deepspeed not installed'; \
    print('[docker] verified AutoModelForCausalLM & Qwen3_5ForCausalLM:', Qwen3_5ForCausalLM.__name__); \
    npu_ver = next((d.version for d in md.distributions() if (d.metadata['Name'] or '').lower() in ('torch-npu', 'torch_npu')), 'not-found'); \
    print('[docker] torch_npu == ' + npu_ver); \
    print('\n'.join('[docker] ' + p + ' == ' + md.version(p) for p in ('torch', 'transformers', 'peft', 'accelerate', 'deepspeed', 'safetensors', 'tokenizers')))"

WORKDIR /workspace
