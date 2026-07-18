# VLA Accelerated Inference

## 环境配置

```bash
# 1. 创建 conda 环境
conda create -n lerobot python=3.12 -y
conda activate lerobot

# 2. 克隆 LeRobot（框架依赖，需要源码做 symlink）
git clone https://github.com/huggingface/lerobot.git
cd lerobot
#CMAKE_POLICY_VERSION_MINIMUM=3.5 pip install -e ".[smolvla,libero]"
cd ..

# 3. 克隆本项目（自动安装全部 172 个依赖，版本锁定）
git clone <your-repo-url> VLA_accelerated_inference
cd VLA_accelerated_inference
pip install -e .

# 4. 建立 symlink（让 LeRobot 加载本项目的 SmolVLA 代码）
cd ../lerobot/src/lerobot/policies
mv smolvla smolvla_backup
ln -s ../../../../VLA_accelerated_inference/lerobot/policies/smolvla smolvla
cd ../../../../VLA_accelerated_inference

# 5. 验证
python -c "
from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
import inspect, os
print('OK:', os.path.realpath(inspect.getfile(SmolVLAPolicy)))
"
```

---

## 配置 LIBERO 资产

```bash
conda activate lerobot
export HF_ENDPOINT=https://hf-mirror.com HF_HUB_DISABLE_XET=1

# 下载资产
python -c "
from huggingface_hub import snapshot_download
snapshot_download(repo_id='lerobot/libero-assets', repo_type='dataset',
                  local_dir='~/.libero/assets', max_workers=1)
"

# 建立软链接
LIBERO_PKG=$(python -c "import os, libero; print(os.path.join(os.path.dirname(libero.__file__), 'libero'))")
rm -rf ${LIBERO_PKG}/assets
ln -sf ~/.libero/assets ${LIBERO_PKG}/assets
```

如果遇到 `/tmp/robosuite.log` 权限错误：
```bash
python -c "
import os; os.makedirs(os.path.expanduser('~/.robosuite'), exist_ok=True)
import robosuite.utils.log_utils as m, logging
m.DefaultLogger.__init__.__globals__['logging'].FileHandler = lambda p: logging.FileHandler(os.path.expanduser('~/.robosuite/robosuite.log'))
"
```

---

## 项目结构

```
VLA_accelerated_inference/
│
├── evaluator.py          统一评测框架（所有变体共用）
├── interface/
│   ├── feature_interface.h
│   └── feature_interface.md
│
├── lerobot/policies/smolvla/  symlink 源（修改 SmolVLA 代码的地方）
│
├── b0/                    B0: 全GPU FP16 串行         python b0/run.py
├── b2/                    B2: 全GPU 流水重叠           python b2/run.py
├── b5p/                   B5′: GPU 低比特 Expert       python b5p/run.py --w-bit 4
├── m2/                    M2: GPU→CPU 异构流水         待实现
│
├── output/                实验结果
├── pyproject.toml         172 个依赖全部锁定
└── README.md
```

---

## 运行评测

```bash
conda activate lerobot
export MUJOCO_GL=egl HF_ENDPOINT=https://hf-mirror.com HF_HUB_DISABLE_XET=1

# B0 — 全 GPU FP16 串行
CUDA_VISIBLE_DEVICES=0 python b0/run.py --suite libero_spatial --n_episodes 10

# B2 — 全 GPU 流水重叠 (--switch-step 控制切换时机)
CUDA_VISIBLE_DEVICES=0 python b2/run.py --suite libero_spatial --switch-step 5

# B5′ — GPU 低比特 Expert (--w-bit 控制量化位宽)
CUDA_VISIBLE_DEVICES=0 python b5p/run.py --suite libero_spatial --w-bit 4

# 只输出算子清单
python b0/run.py --inventory_only
```
