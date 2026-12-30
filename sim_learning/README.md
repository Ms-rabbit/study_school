# MuJoCo 零基础入门实验（`sim_learning`）

本目录按从简到繁的顺序，提供 3 个零基础可运行的小实验，帮助你快速掌握 MuJoCo 核心概念，并顺利过渡到三指灵巧手与虚拟应变片仿真。

## 运行方式（Windows 注意事项）

你的电脑默认 `python` 指向旧版 Python 2.7，**运行本目录脚本请统一使用 `py -3.14`**（已预装 `mujoco`、`numpy`、`matplotlib`）：

```powershell
# 进入本目录
cd D:\study_school\sim_learning

# 实验 1：掉落的小球（理解物理世界、碰撞、3D 视窗）
py -3.14 01_falling_ball.py

# 实验 2：单关节电机控制（理解 joint、actuator、data.ctrl）
py -3.14 02_single_joint_control.py

# 实验 3：模拟指尖按压 + 虚拟应变片（理解 site、touch 传感器、噪声与 ADC 映射）
py -3.14 03_virtual_strain_gauge.py
```

> **提示**：3D 视窗快捷键
> - 左键拖动：旋转视角
> - 右键拖动：平移画面
> - 滚轮：缩放
> - 空格键：暂停 / 继续仿真
> - 双击选中物体后，按住 `Ctrl` + 右键拖动：可以给物体施加外力（在实验 3 里可以手动拉动/按压测试！）
> - 如需无界面快速跑完并只看日志/曲线，可在命令后加 `--headless`，例如：`py -3.14 03_virtual_strain_gauge.py --headless`

## 后续接入深度学习（使用你的 RTX 4060 GPU）

你电脑上已经有一个配置好 GPU 版 PyTorch 的 Conda 环境：`D:\anaconda_envs\envs\pytorch`（Python 3.10 + CUDA 可用）。
等完成这三个入门实验、准备做强化学习/模仿学习时，只需在该环境补装仿真与 RL 库即可实现**仿真 + GPU 训练二合一**：

```powershell
D:\anaconda_envs\envs\pytorch\python.exe -m pip install mujoco scipy gymnasium stable-baselines3
```
