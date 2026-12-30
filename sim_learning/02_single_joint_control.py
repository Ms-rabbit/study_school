# -*- coding: utf-8 -*-
"""
实验 2：单关节机械指节控制
学习目标：
  1. 理解 <joint type="hinge">（旋转关节）与限位 range
  2. 理解 <actuator><position>（位置伺服电机，类似你的手指位置闭环）
  3. 学会在 Python 中区分“物理步长 (500Hz)”与“控制频率 (100Hz)”
  4. 学会通过 data.ctrl 下发目标角度，通过 data.qpos 读取实际角度

运行方式：
  py -3.14 02_single_joint_control.py
  py -3.14 02_single_joint_control.py --headless
"""

import argparse
import math
import time
import mujoco
import mujoco.viewer

XML = """
<mujoco model="single_joint_finger">
  <!-- 重要：MuJoCo 默认角度单位是“度”，这里显式设为 radian（与你的 hand_fixed_mjcf.xml 一致） -->
  <compiler angle="radian"/>
  <!-- implicitfast 积分器对位置伺服和阻尼更稳定 -->
  <option timestep="0.002" gravity="0 0 -9.81" integrator="implicitfast"/>

  <worldbody>
    <light pos="0 0 2" dir="0 0 -1"/>
    <geom name="floor" type="plane" size="1 1 0.1" rgba="0.9 0.9 0.9 1"/>

    <!-- 底座（关闭碰撞，避免和连杆根部互相挤压） -->
    <body name="base" pos="0 0 0.25">
      <geom type="box" size="0.03 0.03 0.03" rgba="0.3 0.3 0.35 1"
            contype="0" conaffinity="0"/>

      <!-- 模拟一根单关节手指 -->
      <body name="finger_link" pos="0.03 0 0">
        <!-- 绕 Y 轴旋转的关节，限位 -60° ~ +60°（单位：弧度） -->
        <!-- armature 模拟减速箱折算到关节的等效转子惯量，能极大提升数值稳定性 -->
        <joint name="finger_joint" type="hinge" axis="0 1 0"
               range="-1.05 1.05" damping="0.02" armature="0.01"/>
        <!-- 指节几何体：长 0.12m 的胶囊 -->
        <geom name="finger_geom" type="capsule" fromto="0 0 0 0.12 0 0"
              size="0.012" mass="0.05" rgba="0.2 0.55 0.9 1"/>
      </body>
    </body>
  </worldbody>

  <!-- 执行器：kp 相当于位置环比例增益，kv 相当于阻尼 -->
  <actuator>
    <position name="finger_motor" joint="finger_joint"
              kp="6.0" kv="0.25" ctrlrange="-1.05 1.05"/>
  </actuator>
</mujoco>
"""


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--headless", action="store_true", help="无界面模式运行 3 秒并打印跟踪误差")
    args = parser.parse_args()

    model = mujoco.MjModel.from_xml_string(XML)
    data = mujoco.MjData(model)

    # 通过名称查索引（工程好习惯，不要硬编码 0、1、2）
    joint_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "finger_joint")
    qpos_adr = model.jnt_qposadr[joint_id]
    act_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, "finger_motor")

    # 物理步长 2ms (500Hz)，每 5 步更新一次控制指令 -> 控制频率 100Hz (10ms，与你主控板一致)
    sim_steps_per_ctrl = 5

    def step_control():
        # 目标轨迹：0.5 Hz 的正弦摆动，幅值 ±45° (±0.785 rad)
        target_rad = 0.785 * math.sin(2.0 * math.pi * 0.5 * data.time)
        data.ctrl[act_id] = target_rad
        for _ in range(sim_steps_per_ctrl):
            mujoco.mj_step(model, data)
        actual_rad = data.qpos[qpos_adr]
        return target_rad, actual_rad

    if args.headless:
        for tick in range(300):  # 300 * 10ms = 3.0s
            target_rad, actual_rad = step_control()
            if tick % 30 == 0:
                print(
                    f"t = {data.time:5.2f}s | "
                    f"目标角 = {math.degrees(target_rad):+6.2f}° | "
                    f"实际角 = {math.degrees(actual_rad):+6.2f}° | "
                    f"误差 = {math.degrees(target_rad - actual_rad):+5.2f}°"
                )
        return

    print("3D 视窗已启动！手指将按正弦波做 ±45° 摆动，关闭窗口退出。")
    with mujoco.viewer.launch_passive(model, data) as viewer:
        while viewer.is_running():
            loop_start = time.time()
            step_control()
            viewer.sync()
            remain = (sim_steps_per_ctrl * model.opt.timestep) - (time.time() - loop_start)
            if remain > 0:
                time.sleep(remain)


if __name__ == "__main__":
    main()
