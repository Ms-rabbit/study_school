import os
import re
import numpy as np

# ================= 准备工作 =================
folder_path = r'D:\吴湘芮\灵巧手\低自由度灵巧手三指五自由度\相关资料\starins2_value'

force_adc_map = {}
skipped_files = []

# 1. 遍历文件夹读取文件并提取力值
for filename in os.listdir(folder_path):
    filepath = os.path.join(folder_path, filename)
    if not os.path.isfile(filepath):
        continue

    clean_name = filename.replace('负', '-')
    # 【关键修复】：“第”字设为可选，匹配 “1组12N”、“1组-12N”、“第1组12N” 等格式
    match = re.search(r'(?:第\s*)?(\d+)\s*组[_\-\s]*(-?\d+)\s*[Nn]', clean_name)

    if match:
        force_val = abs(int(match.group(2)))

        try:
            with open(filepath, 'r', encoding='utf-8', errors='ignore') as f:
                raw_text = f.read()

            # 还原缺失的换行符（处理重复表头、表头与首行粘连、数据行粘连）
            fixed_text = raw_text.replace('timestamp_strain2_val', '\ntimestamp_strain2_val')
            fixed_text = re.sub(r'(val)(17\d{11})', r'\1\n\2', fixed_text)
            fixed_text = re.sub(r'(\d+)(17\d{11})', r'\1\n\2', fixed_text)

            strain2_values = []
            for line in fixed_text.splitlines():
                line = line.strip()
                if not line or 'timestamp' in line:
                    continue

                parts = line.split(',')
                for col in parts[1:]:
                    try:
                        val = float(col.strip())
                        if 0 <= val <= 10000:
                            strain2_values.append(val)
                    except ValueError:
                        continue

            if len(strain2_values) > 0:
                mean_adc_single_file = np.mean(strain2_values)
                force_adc_map.setdefault(force_val, []).append(mean_adc_single_file)
            else:
                print(f"⚠️ 警告: {filename} 中未能提取到任何有效数字。")

        except Exception as e:
            print(f"读取文件 {filename} 时出错: {e}")
    else:
        skipped_files.append(filename)

# ================= 任务 (1)：将相同的N取总平均 =================
forces = []
adc_averages = []

for f, adc_list in force_adc_map.items():
    forces.append(f)
    adc_averages.append(np.mean(adc_list))

forces = np.array(forces)
adc_averages = np.array(adc_averages)

if len(forces) > 0:
    sort_idx = np.argsort(forces)
    forces = forces[sort_idx]
    adc_averages = adc_averages[sort_idx]
else:
    print("❌ 严重错误：未读取到任何数据！")
    print(f"📁 目录下被跳过的文件名示例（前10个）: {skipped_files[:10]}")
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
print("\n=== 数据处理结果 (strain2_val) ===")
print("Force(N) \t 原始ADC均值 \t 修正后ADC(减0N基准)")
for f, adc_raw, adc_n in zip(forces, adc_averages, adc_new):
    print(f"{f:8d} \t {adc_raw:10.2f} \t {adc_n:10.2f}")

print("\n=== 最小二乘法拟合参数 ===")
print(f"基准点 0N 均值  : {adc_0_baseline:.2f}")
print(f"转换增益系数 (k): {k:.6f}")
print(f"零点偏置 (b)    : {b:.6f}")
print(f"标定拟合方程    : Force = {k:.6f} * ADC_new + {b:.6f}")