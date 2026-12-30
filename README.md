<h1 align="center">
Self-Distilled Agentic Reinforcement Learning
</h1>
<div align='center' style="font-size:18px;">
<p>
    <a href="https://arxiv.org/abs/2605.15155">
      <img src="https://img.shields.io/badge/Paper-arxiv%3A2605.15155-blue" alt="Paper"/>
    </a>
    <a href="https://huggingface.co/papers/2605.15155">
      <img src="https://img.shields.io/badge/Daily%20Paper-SDAR-yellow" alt="HF Paper"/>
    </a>
    <a href="https://arxiv.org/abs/2609.20784">
      <img src="https://img.shields.io/badge/Paper-arxiv%3A2609.20784-blue" alt="Paper"/>
    </a>
    <a href="https://huggingface.co/papers/2609.20784">
      <img src="https://img.shields.io/badge/Daily%20Paper-RetireOPD-yellow" alt="HF Paper"/>
    </a>
  </p>
</div>

## 🔥 Overview
We introduce **SDAR**, a Self-Distilled Agentic Reinforcement learning method with gating mechanism.
<div align="center" style="display:flex; justify-content:center; gap:20px; align-items:flex-start;">
  <img src="docs/sdar/sdar_teaser.png" alt="motivation" style="width:40%;">
  <img src="docs/sdar/sdart_method.png" alt="method" style="width:58%;">
</div>

## 🗞️ Awesome Work Powered by SDAR
SDAR is known as the **first** open-sourced framework that unifies Agentic RL with OP(S)D, providing a codebase that has supported the following works (listed in reverse time order and most recent first):
- **SCOPE**: Selective Critical-Step On-Policy Self-Distillation for Agentic Reinforcement Learning [[Paper]](https://arxiv.org/abs/2610.38391) [[Code]](https://github.com/neuqrui/SCOPE)
- **CORD**: Conflict-Aware Optimization for Joint RL and Distillation in Agents [[Paper]](https://arxiv.org/abs/2610.29965) [[Code]](https://github.com/LvAoAo/CORD-release)
- **More Methods, Better Agents?** A Reality Check on Self-Distillation in Agentic Reinforcement Learning [[Paper]](https://arxiv.org/abs/2610.19789) [[Code]](https://github.com/aim-uofa/Self-Distillation-AgentRL)
- **RELAY**: Selective Self-Distillation with Adaptive Hand-off for Rubric-Based Reinforcement Learning [[Paper]](https://arxiv.org/abs/2610.17623) [[Code]](https://github.com/kunwang392/RELAY)
- **GATS**: Guide, Then Let Go: Gap-Adaptive Teacher Scheduling for Sparse-Reward Agentic RL [[Paper]](https://arxiv.org/abs/2609.37898) [[Code]](https://github.com/Ricardo-H/guide-then-let-go)
- **AlignOPSD**: Beyond Timestamps: Decision-Aligned On-Policy Distillation for Long-Horizon Agents [[Paper]](https://arxiv.org/abs/2609.33391) [[Code]](https://github.com/mingju-c/Align-OPSD)
- **PR-OPD**: Privileged Representation On-policy Self-Distillation for Agentic Reinforcement Learning [[Paper]](https://arxiv.org/abs/2609.36642) [[Code]](https://github.com/balibata/PR-OPD)
- **UniOPSD**: Unifying Outcome and Hindsight Feedback for Agentic Reinforcement Learning [[Paper]](https://arxiv.org/abs/2609.34810) [[Code]](https://github.com/Zenghuang-Fu/Uniopsd)
- **RetireOPD**: Self-Retiring On-Policy Distillation for Agentic Reinforcement Learning [[Paper]](https://arxiv.org/abs/2609.20784) [[Code]](https://github.com/ZJU-REAL/SDAR)
- **TASPO**: Reconciling Process Supervision with Outcome-Based Credit in Agentic Policy Optimization [[Paper]](https://arxiv.org/abs/2608.31077)
- **AHEAD**: Adaptive Hindsight with Environment-Augmented Distillation for Agentic RL [[Paper]](https://arxiv.org/abs/2608.24114) [[Code]](https://jinxiaolong1129.github.io/AHEAD/)
- **ICSD**: Trust Is Not Enough: Influence Calibration for On-Policy Self-Distillation in Agentic RL [[Paper]](https://arxiv.org/abs/2608.14945) [[Code]](https://github.com/lanqz7766/Influence-Calibration-for-On-Policy-Self-Distillation-in-Agentic-RL)
- **BCSD**: Bidirectional Context Self-Distillation for Reinforcement Learning of Skill-Based LLM Agents [[Paper]](https://arxiv.org/abs/2608.09555)
- **AgentOPSD**: Recursive Self-Distillation for Agentic Reinforcement Learning [[Paper]](https://arxiv.org/abs/2608.05987) [[Code]](https://github.com/ZethWang/AgentOPSD)
- **SMRC-SD**: When Privileged Guidance Misaligns: State-Matched Routing and Contextualized Self-Distillation for Multi-Turn Agents [[Paper]](https://arxiv.org/abs/2608.05219) [[Code]](https://github.com/liujunzhuo/SMRC-SD)
- **OCSD**: Agentic Reinforcement Learning with Observation-Calibrated Self-Distillation [[Paper]](https://arxiv.org/pdf/2608.04788) [[Code]](https://github.com/yiy1x/OCSD)
- **ADRS**: Agentic Reinforcement Learning with Self-Distilled Reward Shaping [[Paper]](https://arxiv.org/abs/2608.03223) [[Code]](https://github.com/gitrxh/ADRS-arxiv)
- **PCSD**: Persistent Consistency for Self-Distillation in Agentic Reinforcement Learning [[Paper]](https://arxiv.org/abs/2608.01837)
- **GRSD**: Group-Reflective Self-Distillation for Agentic Reinforcement Learning [[Paper]](https://arxiv.org/abs/2607.28076) [[Code]](https://github.com/BinbZheng1/GRSD)
- **OVCSD**: From Scoring to Acting: Outcome-Verified Comparative Self-Distillation for LLM Agents [[Paper]](https://arxiv.org/abs/2607.27937) [[Code]](https://github.com/shane990928-xia/OVCSD)
- **MAPD**: From Proprietary to Open-Source: Bridging the Distribution Gap via Multi-Agent Protocol Distillation in Agentic Search [[Paper]](https://arxiv.org/abs/2607.24280) [[Code]](https://github.com/AaronLiu0702/MAPD)
- **SEED**: Self-Evolving On-Policy Distillation for Agentic Reinforcement Learning [[Paper]](https://arxiv.org/abs/2607.14777) [[Code]](https://github.com/jinyangwu/SEED)
- **UCOB**: Learning to Utilize and Evolve Agentic Skills via Credit-Aware On-Policy Bidirectional Self-Distillation [[Paper]](https://arxiv.org/abs/2606.29502) [[Code]](https://github.com/TU2021/UCOB)
- **CRAFT**: Counterfactual Credit Assignment from Free Sibling Rollouts for Self-Distilled Agentic Reinforcement Learning [[Paper]](https://arxiv.org/abs/2606.29476)
- **ATOD**: Annealed Turn-Aware On-Policy Distillation for Multi-Turn Agentic Tasks [[Paper]](https://arxiv.org/abs/2606.27814) [[Code]](https://github.com/TanQitai/ATOD)
- **OPID**: On-Policy Skill Distillation for Agentic Reinforcement Learning [[Paper]](https://arxiv.org/abs/2606.26790) [[Code]](https://github.com/jinyangwu/OPID)
- **StepOPSD**: Step-Aware Online Preference Distillation for Agent Reinforcement Learning [[Paper]](https://arxiv.org/abs/2605.27140)



## 📢 News
- **`2026-12-30`**: We fixed both Search-QA validation bugs reported in [#60](https://github.com/ZJU-REAL/SDAR/issues/60). [Success rates](https://github.com/ZJU-REAL/SDAR/pull/62) no longer depend on batch splits, and [`test_score`](https://github.com/ZJU-REAL/SDAR/pull/63) now gives each trajectory equal weight regardless of length.
- **`2026-9-18`**: We released [RetireOPD](https://github.com/ZJU-REAL/SDAR), introducing Self-Retiring OPD for Agentic RL.
- **`2026-8-24`**: 🔥🔥 We released [Agent-G2](https://github.com/ZJU-REAL/Agent-G2), introducing Gaussian hint guidance for Agentic RL.
- **`2026-8-6`**: 🔥 We released [AgentOPSD](https://github.com/ZethWang/AgentOPSD), introducing **recursive credit update** for SDAR. Featured as 🤗 HF Daily Paper #1!
- **`2026-7-29`**: We released [SkillRise](https://github.com/Within-yao/SkillRise), introducing **cross-task skill evolution** via agentic RL.
- **`2026-7-17`**: We released [SEED](https://github.com/jinyangwu/SEED), introducing **self-evolving** opd based on SDAR. Featured as 🤗 HF Daily Paper #3!
- **`2026-6-25`**: We released [OPID](https://github.com/jinyangwu/OPID), introducing **skill evolving** based on SDAR.
- **`2026-6-22`**: We fixed a bug ([issue #35](https://github.com/ZJU-REAL/SDAR/issues/35)) about AlfWorld teacher skill retrieval problem. Please clone the repo again and have a try.
- **`2026-5-15`**: We released our paper and code for SDAR. Featured as 🤗 HF Daily Paper #2!
- **`2026-4`**: Previously, we released [Skill0](https://github.com/ZJU-REAL/SkillZero) and [Skill1](https://github.com/AlphaLab-USTC/Skill1), about lifecycle of agent skills. They are both featured as 🤗 HF Daily Paper #2!

## 📖 Quick Feature Summary

| Feature Category  | Supported Capabilities                                       |
| ----------------- | ------------------------------------------------------------ |
| **Method**        | ✅ OP(S)D<br> ✅ GRPO<br> ✅ GRPO+OP(S)D<br>  ✅ RLSD<br>  ✅ Skill-SD<br> ✅ **SDAR (Ours)**<br> ✅ **RetireOPD (Ours)**<br>|
| **Environment**   | ✅ ALFWorld<br> ✅ WebShop<br> ✅ Search-QA                             |
| **Model Support** | ✅ Qwen3<br> ✅ Qwen2.5                |

## 📖 Results
SDAR achieves substantial improvements over the standard RL baseline on ALFWorld, WebShop, and Search-QA.
<div align="center">
  <img src="docs/sdar/metric.png" alt="Logo" style="width:80%;">
</div>


| Algorithm | Task     | Model                  | Success Rate |
|-----------|----------|------------------------|----------------------|
| RetireOPD | ALFWorld | Qwen2.5-1.5B-Instruct | 89.8%                |
| RetireOPD | ALFWorld | Qwen2.5-3B-Instruct   | 93.8%                |
| RetireOPD | ALFWorld | Qwen2.5-7B-Instruct   | 95.3%                |
| RetireOPD | WebShop  | Qwen2.5-1.5B-Instruct | 75.8%                |
| RetireOPD | WebShop  | Qwen2.5-3B-Instruct   | 77.3%                |
| RetireOPD | WebShop  | Qwen2.5-7B-Instruct   | 84.4%                |

## 🛠️ Installation


### Python environment

```bash
conda create -n sdar python==3.12 -y
conda activate sdar

pip3 install vllm==0.11.0

pip3 install flash-attn==2.7.4.post1 --no-build-isolation --no-cache-dir
pip install -e .
```

Log in to Weights & Biases if you use WandB logging (scripts pass `trainer.logger=['console','wandb']` in many cases):

```bash
export WANDB_API_KEY=your_key_here
```

### Install Supported Environments

#### 1. ALFWorld
Install with pip:
```bash
pip3 install gymnasium==0.29.1
pip3 install stable-baselines3==2.6.0
pip3 install alfworld
```

Download PDDL & Game files and pre-trained MaskRCNN detector (will be stored in `~/.cache/alfworld/`):
```bash
alfworld-download -f
```

#### 2. WebShop
WebShop requires Python <=3.10, so begin by creating a new environment:
```bash
conda create -n verl-webshop python==3.10 -y
conda activate verl-webshop
```

Install WebShop:
```bash
cd ./agent_system/environments/env_package/webshop/webshop
./setup.sh -d all
```

After WebShop is installed, return to the root directory and install the verl package:
```bash
cd repo_root/
pip3 install torch==2.6.0 --index-url https://download.pytorch.org/whl/cu124
pip3 install flash-attn==2.7.4.post1 --no-build-isolation
pip3 install -e .
pip3 install vllm==0.8.2
# spacy 3.7.2 requires typer<0.10.0,>=0.3.0, but you have typer 0.15.2 which is incompatible.
# weasel 0.3.4 requires typer<0.10.0,>=0.3.0, but you have typer 0.15.2 which is incompatible.
```
The warnings can be safely ignored.

#### 3. Search
```bash
cd ./agent_system/environments/env_package/search/third_party
pip install -e .
pip install gym==0.26.2
```

Prepare dataset (data will be saved at `~/data/searchR1_processed_direct`):
```bash
cd repo_root/
python examples/data_preprocess/preprocess_search_r1_dataset.py
```


Since faiss-gpu is not available via pip, we setup a separate conda environment for the local retrieval server. Running this server will use around 6GB of GPU memory per GPU, so make sure to account for this in your training run configuration. Build Retriever environments:
```bash
# Create and activate the retriever environment with Python 3.10
conda create -n retriever python=3.10 -y
conda activate retriever

# Install PyTorch (with GPU support) and related libraries
conda install numpy==1.26.4 # needed to stop incompatible version of numpy from being installed via pip
pip install torch==2.6.0 torchvision==0.21.0 torchaudio==2.6.0 --index-url https://download.pytorch.org/whl/cu124

# Install other Python packages
pip install transformers datasets pyserini huggingface_hub

# Install the GPU version of faiss
conda install faiss-gpu==1.8.0 -c pytorch -c nvidia -y

# Install the API service framework
pip install uvicorn fastapi
```

Download the index:
```bash
conda activate retriever

local_dir=~/data/searchR1
python examples/search/searchr1_download.py --local_dir $local_dir
cat $local_dir/part_* > $local_dir/e5_Flat.index
gzip -d $local_dir/wiki-18.jsonl.gz
```

Start the local flat e5 retrieval server: 
```bash
conda activate retriever

# redirect the output to a file to avoid cluttering the terminal
# we have observed outputting to the terminal causing spikes in server response times
bash examples/search/retriever/retrieval_launch.sh > retrieval_server.log 
```



### Training

#### 1. SDAR
All scripts live under `examples/` and assume the repo root as working directory. You can run e.g.:

```bash
bash examples/sdar_trainer/run_alfworld_3b.sh
bash examples/sdar_trainer/run_search_3b.sh
bash examples/sdar_trainer/run_webshop_3b.sh
```

#### 2. RetireOPD
RetireOPD uses two-stage training (ALFWorld for example):

```bash
# Phase 1: Train the teacher

bash examples/skill_grpo_trainer/run_alfworld_3b.sh

# If Phase 1 produces a sharded FSDP checkpoint, merge the actor checkpoint into Hugging Face format before starting Phase 2.
# Record the teacher's validation score for the selected environment, which is the same metric as Phase 2 (`val/success_rate` by default).
```

```bash
# Phase 2: Train the RetireOPD

TEACHER_MODEL_PATH=/path/to/phase1_teacher_hf \
TEACHER_PERFORMANCE=0.50 \
bash examples/retireopd_trainer/run_alfworld_3b.sh

# Replace 0.50 with the teacher's validation success rate.
```

#### 3. Other Baselines
Our reproduced codes for GRPO, Skill-GRPO, OP(S)D, GRPO+OP(S)D, Skill-SD, and RLSD are also provided in `examples/`.
### Merge checkpoints

See `scripts/model_merger.py` for FSDP/Megatron merge examples using paths under `./checkpoints/...`.

## ⭐️ Citation

If you find this project useful, welcome to cite us.

```bibtex
@article{lu2026sdar,
  title={Self-distilled agentic reinforcement learning},
  author={Lu, Zhengxi and Yao, Zhiyuan and Han, Zhuowen and Wang, Zi-Han and Wu, Jinyang and Gu, Qi and Cai, Xunliang and Lu, Weiming and Xiao, Jun and Zhuang, Yueting and others},
  journal={arXiv preprint arXiv:2605.15155},
  year={2026}
}
@article{lu2026skill0,
  title={Skill0: In-context agentic reinforcement learning for skill internalization},
  author={Lu, Zhengxi and Yao, Zhiyuan and Wu, Jinyang and Han, Chengcheng and Gu, Qi and Cai, Xunliang and Lu, Weiming and Xiao, Jun and Zhuang, Yueting and Shen, Yongliang},
  journal={arXiv preprint arXiv:2604.02268},
  year={2026}
}
@article{wang2026agentopsd,
  title={AgentOPSD: Recursive Self-Distillation for Agentic Reinforcement Learning},
  author={Wang, Zi-Han and Lu, Zhengxi and Yao, Zhiyuan and Wu, Jinyang and Wu, Jie and Cai, Zhengzhou and Sun, Yueqing and Ye, Ziang and Hao, Linji and Gu, Qi and others},
  journal={arXiv preprint arXiv:2608.05987},
  year={2026}
}
@article{wu2026seed,
  title={SEED: Self-Evolving On-Policy Distillation for Agentic Reinforcement Learning},
  author={Wu, Jinyang and Yang, Shuo and Lu, Zhengxi and Zhang, Fan and Shen, Yuhao and Feng, Lang and Luo, Haoran and Lian, Zheng and Zhang, Shuai and Wen, Zhengqi and others},
  journal={arXiv preprint arXiv:2607.14777},
  year={2026}
}
@article{yang2026opid,
  title={Opid: On-policy skill distillation for agentic reinforcement learning},
  author={Yang, Shuo and Wu, Jinyang and Lu, Zhengxi and Shen, Yuhao and Zhang, Fan and Feng, Lang and Zhang, Shuai and Luo, Haoran and Lian, Zheng and Wen, Zhengqi and others},
  journal={arXiv preprint arXiv:2606.26790},
  year={2026}
}
@article{shi2026skill1,
  title={Skill1: Unified evolution of skill-augmented agents via reinforcement learning},
  author={Shi, Yaorui and Chen, Yuxin and Lu, Zhengxi and Miao, Yuchun and Liu, Shugui and Gu, Qi and Cai, Xunliang and Wang, Xiang and Zhang, An},
  journal={arXiv preprint arXiv:2605.06130},
  year={2026}
}
@article{yao2026skillrise,
  title={SkillRise: Agentic Reinforcement Learning for Cross-Task Skill Evolution},
  author={Yao, Zhiyuan and Chen, Yuxin and Lu, Zhengxi and Xu, Zishan and Sun, Yueqing and Guo, Yifu and Lu, Yuquan and Cai, Zhengzhou and Zhang, Kangning and Han, Zhuowen and others},
  journal={arXiv preprint arXiv:2607.26784},
  year={2026}
}
@article{wang2026agentg2,
  title={Agent-G $\^{} 2$: Gaussian Guidance for Agentic Reinforcement Learning},
  author={Wang, Zixuan and Miao, Yanrui and Lu, Zhengxi and Pan, Teng and Qiu, Yiwen and Li, Hongxing and Qiu, Peng and Zhang, Ruiqing and Shen, Yongliang},
  journal={arXiv preprint arXiv:2608.23318},
  year={2026}
}
@article{yu2026retireopd,
  title={RetireOPD: Self-Retiring On-Policy Distillation for Agentic Reinforcement Learning},
  author={Yu, Yan and Lu, Zhengxi and Liu, Yizhou and Pan, Yichen and Wang, Aozhe and Chen, Qipeng and Yang, Hua and Zhang, Wenqi and Lu, Weiming and Chen, Qianglong and others},
  journal={arXiv preprint arXiv:2609.20784},
  year={2026}
}
```

## 🤝 Acknowledgement

This project builds on [verl-agent](https://github.com/langfengQ/verl-agent), [veRL](https://github.com/volcengine/verl), [ALFWorld](https://github.com/alfworld/alfworld), [SkillRL](https://github.com/aiming-lab/SkillRL), and [Search-R1](https://github.com/PeterGriffinJin/Search-R1). We thank the authors of those projects.
