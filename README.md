# VLA Accelerated Inference

## 环境配置

```bash
# 1. 安装本项目（自动安装全部依赖，版本锁定）
cd VLA_accelerated_inference
pip install -e .

# 2. 克隆 LeRobot（作为实验框架）
cd ..
git clone https://github.com/huggingface/lerobot.git

# 3. 建立 symlink（让 LeRobot 加载本项目的 SmolVLA 代码）
cd lerobot/src/lerobot/policies
mv smolvla smolvla_backup
ln -s ../../../../VLA_accelerated_inference/lerobot/policies/smolvla smolvla
cd ../../../../VLA_accelerated_inference

# 4. 验证
python -c "
from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
import inspect, os
print('OK:', os.path.realpath(inspect.getfile(SmolVLAPolicy)))
"
```

---

## 项目结构

```
VLA_accelerated_inference/
│
├── pyproject.toml            ← 172 个依赖全部锁定
├── README.md
│
├── interface/                ← VLM ↔ Expert 接口契约
│   ├── feature_interface.h
│   └── feature_interface.md
│
├── lerobot/policies/smolvla/ ← symlink 源（修改 SmolVLA 代码的地方）
│
├── m2/
│   ├── adapter.py            ← KV cache 跨设备传输
│   └── scheduler.py          ← 控制周期状态机
│
├── scripts/
│   └── baseline_profile.py   ← B0 基线评测 + Profiling
│
├── evaluator.py              ← 统一评测
├── profiler.py               ← 耗时分解
├── run.py                    ← 一键入口
│
└── output/
```

---

## 运行

```bash
export MUJOCO_GL=egl HF_ENDPOINT=https://hf-mirror.com HF_HUB_DISABLE_XET=1
CUDA_VISIBLE_DEVICES=0 python run.py --variant b0 --suite libero_spatial --n_episodes 10
```
