import os
import re
import numpy as np

# ================= 准备工作 =================
folder_path = r'D:\吴湘芮\灵巧手\低自由度灵巧手三指五自由度\相关资料\starins1_value(3)'

force_adc_map = {}

# 1. 遍历文件夹读取文件并提取力值
for filename in os.listdir(folder_path):
    if "N" in filename:
        clean_name = filename.replace('负', '-')
        match = re.search(r'第(\d+)组(-?\d+)N', clean_name)

        if match:
            # 【关键修改】：在这里直接套上 abs() 绝对值！
            # 这样 -15N 和 15N 都会被当作 15，合并入同一个数组求平均
            force_val = abs(int(match.group(2)))
            filepath = os.path.join(folder_path, filename)

            try:
                # 使用底层纯文本读取，绕过缺失换行符的 Bug
                with open(filepath, 'r', encoding='utf-8', errors='ignore') as f:
                    raw_text = f.read()

                elements = raw_text.split(',')

                strain1_values = []
                for i in range(3, len(elements), 2):
                    try:
                        val = float(elements[i].strip())
                        strain1_values.append(val)
                    except ValueError:
                        continue

                if len(strain1_values) > 0:
                    mean_adc_single_file = np.mean(strain1_values)

                    if force_val not in force_adc_map:
                        force_adc_map[force_val] = []
                    force_adc_map[force_val].append(mean_adc_single_file)
                else:
                    print(f"⚠️ 警告: {filename} 中未能提取到任何有效数字。")

            except Exception as e:
                print(f"读取文件 {filename} 时出错: {e}")

# ================= 任务 (1)：将相同的N取总平均 =================
forces = []
adc_averages = []

for f, adc_list in force_adc_map.items():
    forces.append(f)
    adc_averages.append(np.mean(adc_list))

forces = np.array(forces)
adc_averages = np.array(adc_averages)

# 按力值从小到大排序
if len(forces) > 0:
    sort_idx = np.argsort(forces)
    forces = forces[sort_idx]
    adc_averages = adc_averages[sort_idx]
else:
    print("❌ 严重错误：未读取到任何数据！")
    exit()

# ================= 任务 (2)：取0牛数据为基准点 =================
if 0 not in forces:
    raise ValueError(f"未在数据中找到 0N 的基准数据！当前成功解析出的力值有: {forces}")

zero_index = np.where(forces == 0)[0][0]
adc_0_baseline = adc_averages[zero_index]

adc_new = adc_averages - adc_0_baseline

# ================= 任务 (3)：过原点物理最小二乘法 (Zero-Intercept Least Squares) =================
# 物理约束：未受力 (0N) 时必须严格输出 0N，截距 b 严格恒为 0，防止微小底噪被截距放大
k = np.sum(adc_new * forces) / np.sum(adc_new ** 2)
b = 0.0

# ================= 输出结果 =================
print("\n=== 数据处理结果 (strain1_val) ===")
print("Force(N) \t 原始ADC均值 \t 修正后ADC(减0N基准)")
for f, adc_raw, adc_n in zip(forces, adc_averages, adc_new):
    print(f"{f:8d} \t {adc_raw:10.2f} \t {adc_n:10.2f}")

print("\n=== 最小二乘法拟合参数 ===")
print(f"基准点 0N 均值  : {adc_0_baseline:.2f}")
print(f"转换增益系数 (k): {k:.6f}")
print(f"零点偏置 (b)    : {b:.6f}")
print(f"标定拟合方程    : Force = {k:.6f} * ADC_new + {b:.6f}")