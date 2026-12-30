# -*- coding: utf-8 -*-
"""
实验 1：掉落的小球（MuJoCo 最小入门示例）
学习目标：
  1. 理解 MJCF XML 的基本结构：<worldbody>, <body>, <geom>, <freejoint>
  2. 理解 MjModel（静态模型参数）与 MjData（实时动态状态）的区别
  3. 理解 mujoco.mj_step(model, data) 如何推进物理时间

运行方式：
  py -3.14 01_falling_ball.py
  py -3.14 01_falling_ball.py --headless   # 无弹窗快速测试
"""

import argparse
import time
import mujoco
import mujoco.viewer

# 1. 用字符串定义一个最简单的物理世界（单位：米、千克、秒）
XML = """
<mujoco model="falling_ball">
  <!-- 物理引擎全局选项：步长 2ms (500Hz)，重力沿 -Z 方向 -->
  <option timestep="0.002" gravity="0 0 -9.81"/>

  <worldbody>
    <!-- 顶部光源 -->
    <light pos="0 0 3" dir="0 0 -1"/>

    <!-- 地面：平面几何体，没有 joint 所以固定不动 -->
    <geom name="floor" type="plane" size="2 2 0.1" rgba="0.85 0.85 0.85 1"/>

    <!-- 小球：初始在 z = 0.8 米高处 -->
    <body name="ball" pos="0 0 0.8">
      <!-- freejoint 赋予刚体 6 个自由度（可自由平动和旋转） -->
      <freejoint name="ball_free"/>
      <!-- 球体：半径 0.05m，solref 控制弹性（越小越硬、弹跳越明显） -->
      <geom name="ball_geom" type="sphere" size="0.05" mass="0.2"
            rgba="0.9 0.25 0.2 1" solref="0.015 0.2"/>
    </body>
  </worldbody>
</mujoco>
"""


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--headless", action="store_true", help="无界面模式运行 2 秒并打印高度")
    args = parser.parse_args()

    # 2. 编译 XML 得到 MjModel（静态模型）和 MjData（动态状态）
    model = mujoco.MjModel.from_xml_string(XML)
    data = mujoco.MjData(model)

    print(f"加载成功！自由度 nv={model.nv}, 广义坐标 nq={model.nq}, 步长 dt={model.opt.timestep}s")

    if args.headless:
        # 无界面模式：仿真 2 秒，每 0.2 秒打印一次小球高度
        steps = int(2.0 / model.opt.timestep)
        for i in range(steps):
            mujoco.mj_step(model, data)
            if i % 100 == 0:
                ball_z = data.qpos[2]  # freejoint 的前 3 个数是 (x, y, z)
                print(f"t = {data.time:5.2f}s | 小球高度 z = {ball_z:.4f} m")
        return

    # 3. 启动交互式 3D 视窗（被动模式：由我们自己的 Python 循环控制节奏）
    print("3D 视窗已启动！按空格暂停，关闭窗口退出。")
    with mujoco.viewer.launch_passive(model, data) as viewer:
        while viewer.is_running():
            step_start = time.time()

            # 推进一个物理步长
            mujoco.mj_step(model, data)

            # 同步状态到 3D 渲染窗口
            viewer.sync()

            # 控制循环速度和真实时间一致
            remain = model.opt.timestep - (time.time() - step_start)
            if remain > 0:
                time.sleep(remain)


if __name__ == "__main__":
    main()
