# -*- coding: utf-8 -*-
"""
实验 3：手指按压物体 + 虚拟应变片传感器（直接衔接你的三指灵巧手项目）
学习目标：
  1. 学会用 contype / conaffinity 做碰撞分组（防止自碰撞，只和目标物体碰撞）
  2. 学会在指尖添加 <site> 和 <sensor><touch> 读取真实物理接触力 (N)
  3. 学会搭建 VirtualStrainGauge：复用你固件 sensor_conversion.h 的标定参数，
     把仿真理想力转成带噪声、温漂、12-bit 量化的虚拟 ADC 与还原力
  4. 生成曲线图 03_strain_curve.png，直观对比“真实物理力 vs 虚拟应变片还原力”

运行方式：
  py -3.14 03_virtual_strain_gauge.py
  py -3.14 03_virtual_strain_gauge.py --headless   # 快速跑 4 秒并保存曲线图
"""

import argparse
from pathlib import Path
import time
import numpy as np
import mujoco
import mujoco.viewer

# =============================================================================
# 1. MJCF 模型：单指按压固定在桌面上的弹性物体
#    注意 contype / conaffinity 碰撞掩码设计：
#    - 底座、装饰外壳: contype="0" conaffinity="0"（纯视觉，绝不碰撞）
#    - 指尖碰撞体:     contype="1" conaffinity="2"（只和第 2 组碰撞）
#    - 被按压物体:     contype="2" conaffinity="1"（只和第 1 组碰撞）
# =============================================================================
XML = """
<mujoco model="virtual_strain_gauge_demo">
  <!-- 显式声明角度单位为弧度（radian），避免 range 被当成“度” -->
  <compiler angle="radian"/>
  <option timestep="0.002" gravity="0 0 -9.81"/>

  <worldbody>
    <light pos="0 0 2" dir="0 0 -1"/>
    <geom name="floor" type="plane" size="1 1 0.1" rgba="0.92 0.92 0.92 1"
          contype="0" conaffinity="0"/>

    <!-- 底座（纯视觉，不参与碰撞） -->
    <body name="base" pos="0 0 0.14">
      <geom type="box" size="0.025 0.025 0.025" rgba="0.3 0.3 0.35 1"
            contype="0" conaffinity="0"/>

      <!-- 手指连杆 -->
      <body name="finger" pos="0.025 0 0">
        <!-- 绕 Y 轴向下按压（正角度向下压） -->
        <joint name="bend_joint" type="hinge" axis="0 1 0"
               range="-0.6 0.8" damping="0.08"/>

        <!-- 指杆本体（纯视觉） -->
        <geom name="finger_visual" type="capsule" fromto="0 0 0 0.11 0 0"
              size="0.010" mass="0.04" rgba="0.2 0.55 0.9 1"
              contype="0" conaffinity="0"/>

        <!-- 指尖碰撞体（第 1 组：只与被测物体碰撞） -->
        <geom name="fingertip_collider" type="sphere" pos="0.11 0 0" size="0.013"
              mass="0.01" rgba="0.95 0.5 0.1 0.85"
              contype="1" conaffinity="2"/>

        <!-- 指尖虚拟应变片传感区域（包裹住指尖接触面） -->
        <site name="tip_strain_site" type="sphere" pos="0.11 0 0" size="0.015"
              rgba="1 0 0 0.25"/>
      </body>
    </body>

    <!-- 被按压的测试块（第 2 组：通过 solref 模拟略带弹性的表面） -->
    <body name="target_block" pos="0.135 0 0.05">
      <geom name="block_geom" type="box" size="0.03 0.03 0.05"
            rgba="0.25 0.75 0.45 1"
            contype="2" conaffinity="1"
            solref="0.02 1.0" solimp="0.9 0.95 0.001"/>
    </body>
  </worldbody>

  <!-- 执行器：kp 适中，让按压过程有柔和的力变化 -->
  <actuator>
    <position name="bend_motor" joint="bend_joint"
              kp="3.5" kv="0.25" ctrlrange="-0.6 0.8"/>
  </actuator>

  <!-- 传感器：挂载在指尖 site 上的法向触觉力传感器（输出单位：牛顿 N） -->
  <sensor>
    <touch name="tip_touch_force" site="tip_strain_site"/>
  </sensor>
</mujoco>
"""


# =============================================================================
# 2. 虚拟应变片模型（直接复用你 new_low_3/app/master/sensor_conversion.h 的参数）
# =============================================================================
class VirtualStrainGauge:
    """将 MuJoCo 理想接触力 (N) 映射为接近真实硬件的应变片 ADC 与还原力。"""

    def __init__(
        self,
        baseline_adc: float = 2072.27,   # 对应 STRAIN2_TIP_BASELINE_ADC
        k_gain: float = 0.067127,        # 对应 STRAIN2_TIP_K_GAIN (N/count)
        noise_std_counts: float = 1.5,   # 运放 + ADC 白噪声标准差 (counts)
        drift_step_std: float = 0.03,    # 慢变温漂随机游走步长 (counts/tick)
        deadband_n: float = 0.15,        # 对应 STRAIN_SOFT_DEADBAND_N (N)
        seed: int = 42,
    ):
        self.baseline_adc = baseline_adc
        self.k_gain = k_gain
        self.noise_std_counts = noise_std_counts
        self.drift_step_std = drift_step_std
        self.deadband_n = deadband_n
        self.rng = np.random.default_rng(seed)
        self.drift_counts = 0.0

    def sample(self, true_force_n: float):
        """输入仿真真实力(N)，返回 (虚拟12位ADC码值, 去皮后带噪声的测量力N)。"""
        # 1. 累积慢变温漂
        self.drift_counts += self.rng.normal(0.0, self.drift_step_std)
        # 2. 叠加高斯白噪声
        noise_counts = self.rng.normal(0.0, self.noise_std_counts)
        # 3. 物理力 -> ADC 码值（模拟 12-bit ADC: 0 ~ 4095 量化与饱和）
        ideal_delta_counts = true_force_n / self.k_gain
        adc_float = self.baseline_adc + ideal_delta_counts + self.drift_counts + noise_counts
        adc_code = int(np.clip(round(adc_float), 0, 4095))

        # 4. 模拟上位机/主控端换算回物理力 + 软死区
        raw_force_n = (adc_code - self.baseline_adc) * self.k_gain
        if abs(raw_force_n) < self.deadband_n:
            measured_force_n = 0.0
        else:
            measured_force_n = raw_force_n - np.sign(raw_force_n) * self.deadband_n

        return adc_code, measured_force_n


def save_plot(times, true_forces, meas_forces, adcs, out_path: Path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(8, 6), sharex=True)

    ax1.plot(times, true_forces, label="MuJoCo True Contact Force (N)", linewidth=2)
    ax1.plot(times, meas_forces, label="Virtual Strain Gauge Force (N)", alpha=0.8)
    ax1.set_ylabel("Force (N)")
    ax1.set_title("Virtual Strain Gauge Simulation (Fingertip Pressing Block)")
    ax1.legend()
    ax1.grid(True, linestyle="--", alpha=0.5)

    ax2.plot(times, adcs, color="tab:orange", label="Virtual 12-bit ADC Code")
    ax2.axhline(2072.27, color="gray", linestyle=":", label="Zero Baseline (2072.27)")
    ax2.set_xlabel("Time (s)")
    ax2.set_ylabel("ADC Code (0~4095)")
    ax2.legend()
    ax2.grid(True, linestyle="--", alpha=0.5)

    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    print(f"\n[已保存力曲线图] {out_path}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--headless", action="store_true", help="无界面模式运行 4 秒并保存曲线图")
    args = parser.parse_args()

    model = mujoco.MjModel.from_xml_string(XML)
    data = mujoco.MjData(model)

    act_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, "bend_motor")
    sensor_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SENSOR, "tip_touch_force")
    sensor_adr = model.sensor_adr[sensor_id]

    strain_gauge = VirtualStrainGauge()
    sim_steps_per_ctrl = 5  # 10ms (100Hz) 控制周期

    times, true_forces, meas_forces, adcs = [], [], [], []

    def step_once():
        # 分阶段下压指令：
        # 0.0~0.5s: 保持水平悬空（0N）
        # 0.5~2.0s: 缓慢下压接触方块，力逐渐增大
        # 2.0~3.0s: 保持恒定压入角度
        # 3.0~4.0s: 抬起脱离接触
        t = data.time
        if t < 0.5:
            target_rad = 0.0
        elif t < 2.0:
            target_rad = 0.55 * (t - 0.5) / 1.5
        elif t < 3.0:
            target_rad = 0.55
        else:
            target_rad = max(0.0, 0.55 * (1.0 - (t - 3.0) / 0.8))

        data.ctrl[act_id] = target_rad
        for _ in range(sim_steps_per_ctrl):
            mujoco.mj_step(model, data)

        true_f = float(data.sensordata[sensor_adr])
        adc_code, meas_f = strain_gauge.sample(true_f)

        times.append(data.time)
        true_forces.append(true_f)
        meas_forces.append(meas_f)
        adcs.append(adc_code)
        return true_f, adc_code, meas_f

    if args.headless:
        for tick in range(400):  # 400 * 10ms = 4.0s
            true_f, adc_code, meas_f = step_once()
            if tick % 40 == 0:
                print(
                    f"t = {data.time:4.2f}s | "
                    f"真实接触力 = {true_f:5.2f} N | "
                    f"虚拟 ADC = {adc_code:4d} | "
                    f"虚拟应变片力 = {meas_f:5.2f} N"
                )
        out_png = Path(__file__).parent / "03_strain_curve.png"
        save_plot(times, true_forces, meas_forces, adcs, out_png)
        return

    print("3D 视窗已启动！观察手指下压绿色方块的过程，终端会实时打印虚拟应变片读数。")
    print("4 秒演示结束后可关闭窗口，会自动保存力曲线图 03_strain_curve.png。")
    tick = 0
    with mujoco.viewer.launch_passive(model, data) as viewer:
        while viewer.is_running():
            loop_start = time.time()
            true_f, adc_code, meas_f = step_once()
            if tick % 25 == 0 and data.time <= 4.5:
                print(
                    f"t = {data.time:4.2f}s | "
                    f"真实力 = {true_f:5.2f} N | "
                    f"虚拟 ADC = {adc_code:4d} | "
                    f"虚拟应变片力 = {meas_f:5.2f} N"
                )
            tick += 1
            viewer.sync()
            remain = (sim_steps_per_ctrl * model.opt.timestep) - (time.time() - loop_start)
            if remain > 0:
                time.sleep(remain)

    if times:
        out_png = Path(__file__).parent / "03_strain_curve.png"
        save_plot(times, true_forces, meas_forces, adcs, out_png)


if __name__ == "__main__":
    main()
