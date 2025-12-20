#图方法对比
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np

# 方法和数据集
methods = ["hESC", "hHEP", "mDC", "mESC", "mHSC-E", "mHSC-GM", "mHSC-L"]
models = ["GP-DHT", "HGATLink", "GMFGRN", "ICGRN", "GATCL", "GNN-Link"]

# 示例数据（你需要替换成表格里的完整数据）
# 这里我先放你之前的精简数据（可以直接换成完整矩阵）
data_500acc = [
    [0.88, 0.88, 0.76, 0.87, 0.84, 0.82],
    [0.90, 0.89, 0.84, 0.85, 0.83, 0.83],
    [0.82, 0.80, 0.70, 0.74, 0.69, 0.59],
    [0.94, 0.94, 0.83, 0.89, 0.83, 0.83],
    [0.94, 0.93, 0.90, 0.86, 0.88, 0.82],
    [0.93, 0.93, 0.90, 0.87, 0.89, 0.87],
    [0.88, 0.87, 0.84, 0.82, 0.84, 0.84]
]

data_500ap = [
    [0.62, 0.61, 0.48, 0.56, 0.53, 0.46],
    [0.85, 0.84, 0.75, 0.71, 0.68, 0.69],
    [0.19, 0.12, 0.30, 0.12,  0.11,  0.10],
    [0.89, 0.89,   0.71, 0.76, 0.70, 0.64],
    [0.94, 0.94,   0.92, 0.84,  0.89, 0.81],
    [0.94, 0.94,   0.91, 0.88, 0.90, 0.86],
    [0.88, 0.87,   0.85, 0.85, 0.83, 0.81]
]

data_1000acc = [
    [0.89, 0.88, 0.78, 0.87, 0.85, 0.85],
    [0.90, 0.90, 0.84, 0.84, 0.86, 0.83],
    [0.83, 0.81, 0.74, 0.76, 0.74, 0.70],
    [0.95, 0.94, 0.84, 0.91,  0.89,  0.82],
    [0.94,  0.94, 0.90, 0.90, 0.89, 0.80],
    [0.94, 0.94, 0.91, 0.86, 0.90, 0.85],
    [0.88, 0.88, 0.84, 0.80, 0.81, 0.82]
]

data_1000ap = [
    [0.62, 0.61, 0.46, 0.57, 0.52, 0.49],
    [0.84, 0.84, 0.75, 0.70, 0.73, 0.68],
    [0.19, 0.13, 0.28, 0.13, 0.12, 0.14],
    [0.89, 0.88, 0.70, 0.79, 0.76, 0.62],
    [0.96, 0.95, 0.93, 0.91, 0.90, 0.77],
    [0.95, 0.95, 0.93, 0.84, 0.91, 0.83],
    [0.87, 0.87, 0.83, 0.79, 0.81, 0.76]
]

# 转换为矩阵
datasets = {
    "500acc": np.array(data_500acc),
    "500ap": np.array(data_500ap),
    "1000acc": np.array(data_1000acc),
    "1000ap": np.array(data_1000ap)
}

# 绘制子图
fig, axes = plt.subplots(2, 2, figsize=(14, 10))

heatmap_params = dict(cmap="YlOrBr", annot=True, fmt=".2f", cbar=False,
                      xticklabels=models, yticklabels=methods)

sns.heatmap(datasets["500acc"], ax=axes[0,0], **heatmap_params)
axes[0,0].set_title("TFs with top-varing 500 genes (AUROC)")

sns.heatmap(datasets["500ap"], ax=axes[0,1], **heatmap_params)
axes[0,1].set_title("TFs with top-varing 500 genes (AUPRC)")

sns.heatmap(datasets["1000acc"], ax=axes[1,0], **heatmap_params)
axes[1,0].set_title("TFs with top-varing 1000 genes (AUROC)")

sns.heatmap(datasets["1000ap"], ax=axes[1,1], **heatmap_params)
axes[1,1].set_title("TFs with top-varing 1000 genes (AUPRC)")

# 公共 colorbar
cbar_ax = fig.add_axes([0.92, 0.15, 0.02, 0.7])
sns.heatmap(datasets["500acc"], cbar=True, cbar_ax=cbar_ax,
            cmap="YlOrBr", xticklabels=False, yticklabels=False)

plt.tight_layout(rect=[0, 0, 0.9, 1])
plt.show()









# 图学习率
# import pandas as pd
# import matplotlib.pyplot as plt
# import numpy as np
# from matplotlib.ticker import ScalarFormatter, FuncFormatter
# import os
#
# # 1. 读取Excel文件 - 替换为您的实际文件路径
# excel_path = "combined_results.xlsx"  # 替换为您的Excel文件路径
# df = pd.read_excel(excel_path)
#
# # 2. 从数据框中提取列
# # 假设列名为 "AOC Results", "AP Results", "lr"
# # 如果列名不同，请替换为实际列名
# aoc_values = df["AOC Results"].values
# ap_values = df["AP Results"].values
# lr_values = df["lr"].values
#
# # 3. 创建专业图表
# plt.figure(figsize=(12, 7), dpi=100)
#
# # 使用半对数坐标轴（X轴对数缩放）
# ax = plt.gca()
# ax.set_xscale('log')
#
# # 4. 绘制两条折线
# plt.plot(lr_values, aoc_values, 'b.-', linewidth=2, markersize=8, label='AOC Results')
# plt.plot(lr_values, ap_values, 'r.-', linewidth=2, markersize=8, label='AP Results')
#
# # 5. 自定义X轴格式 - 保持科学计数法缩写
# # 创建自定义格式化函数
# def scientific_formatter(value, pos):
#     """将值格式化为科学计数法缩写 (1E-9形式)"""
#     if value < 0.001:
#         exponent = np.log10(value)
#         # 获取指数的整数部分（去掉负号）
#         exp_int = int(abs(exponent))
#         # 获取系数的整数部分
#         coeff = int(value * (10 ** exp_int))
#         return f"{coeff}E-{exp_int:02d}"
#     else:
#         return f"{value:.6f}"
#
# # 应用自定义格式化器
# ax.xaxis.set_major_formatter(FuncFormatter(scientific_formatter))
#
# plt.figure(figsize=(14, 8), dpi=120)
# ax = plt.gca()
#
# # 使用半对数坐标轴（X轴对数缩放）
# ax.set_xscale('log')
#
# # 绘制两条折线
# plt.plot(lr_values, aoc_values, 'bo-', linewidth=1.5, markersize=6, alpha=0.7, label='AOC Results')
# plt.plot(lr_values, ap_values, 'rs-', linewidth=1.5, markersize=6, alpha=0.7, label='AP Results')
#
# # 1. 查找最高值及其位置
# aoc_max_idx = np.argmax(aoc_values)
# aoc_max_val = aoc_values[aoc_max_idx]
# aoc_max_lr = lr_values[aoc_max_idx]
#
# ap_max_idx = np.argmax(ap_values)
# ap_max_val = ap_values[ap_max_idx]
# ap_max_lr = lr_values[ap_max_idx]
#
# # 2. 标注每个数据点的数值
# for i, (lr, aoc, ap) in enumerate(zip(lr_values, aoc_values, ap_values)):
#     # 对于AOC，只在关键点或最高点标注
#     if i in [aoc_max_idx] or i % 5 == 0 or aoc > 0.7:
#         plt.text(lr, aoc - 0.015, f'{aoc:.3f}',
#                  fontsize=8, color='blue',
#                  ha='center', va='bottom', alpha=0.8)
#
#     # 对于AP，只在关键点或最高点标注
#     if i in [ap_max_idx] or i % 5 == 0 or ap > 0.6:
#         plt.text(lr, ap - 0.015, f'{ap:.3f}',
#                  fontsize=8, color='red',
#                  ha='center', va='top', alpha=0.8)
#
# # 3. 突出显示最高点
# plt.plot(aoc_max_lr, aoc_max_val, 'b*', markersize=15, alpha=0.9)
# plt.plot(ap_max_lr, ap_max_val, 'r*', markersize=15, alpha=0.9)
#
#
#
#
# # 标记最佳学习率位置
# plt.axvline(x=aoc_max_lr, color='blue', linestyle='--', alpha=0.5, linewidth=1.2)
# plt.axvline(x=ap_max_lr, color='red', linestyle='--', alpha=0.5, linewidth=1.2)
#
# # 在X轴上添加标记
# plt.text(aoc_max_lr, plt.ylim()[0] - 0.05, f"Best AOC_lr: {aoc_max_lr:.1e}",
#          color='blue', fontsize=9, ha='center',
#          bbox=dict(boxstyle='round,pad=0.3', fc='lightblue', alpha=0.7))
# plt.text(ap_max_lr, plt.ylim()[0] - 0.09, f"Best AP_lr: {ap_max_lr:.1e}",
#          color='red', fontsize=9, ha='center',
#          bbox=dict(boxstyle='round,pad=0.3', fc='mistyrose', alpha=0.7))
#
# # 设置其他图表元素
# plt.xlabel('Learning Rate (lr)', fontsize=12, fontweight='bold')
# plt.ylabel('Evaluation Metrics', fontsize=12, fontweight='bold')
# plt.title('Model Performance vs Learning Rate with Optimal Points', fontsize=14, fontweight='bold')
# plt.legend(loc='lower right', fontsize=10)
#
# # 设置网格和布局
# plt.grid(True, linestyle='--', alpha=0.7, which='both')
# plt.subplots_adjust(bottom=0.15)  # 为底部标注留出空间
# plt.ylim(0.8, 0.93)  # 调整Y轴范围使标注更清晰
# plt.tight_layout()
#
# # 保存和显示图像
# plt.savefig('learning_rate_performance_with_annotations.png', dpi=300, bbox_inches='tight')
# plt.show()
#
# # 打印最高值信息
# print(f"AOC最高值: {aoc_max_val:.5f} 发生在 lr = {aoc_max_lr:.1e}")
# print(f"AP最高值: {ap_max_val:.5f} 发生在 lr = {ap_max_lr:.1e}")
# print(f"图表已保存为 'learning_rate_performance_with_annotations.png'")


#图n
# import numpy as np
# import matplotlib.pyplot as plt
# import pandas as pd
#
# # 设置全局字体大小
# plt.rcParams.update({'font.size': 12})
# excel_path = "weidu.xlsx"  # 替换为您的Excel文件路径
# df = pd.read_excel(excel_path)
#
# # 2. 从数据框中提取列
# # 假设列名为 "AOC Results", "AP Results", "lr"
# # 如果列名不同，请替换为实际列名
# auroc_128 = df["auroc_128"].values
# auroc_256 = df["auroc_256"].values
# auroc_512 = df["auroc_512"].values
# # 创建带有两个子图的图形
# fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 7), dpi=100)  # 增加宽度以适应额外的柱子
#
# # ================= 图 (a): AUROC =================
# # 数据集标签
# datasets = ['hESC', 'hHEP', 'mDC', 'mESC', 'mHSC-E', 'mHSC-GM', 'mHSC-L','hESC', 'hHEP', 'mDC', 'mESC', 'mHSC-E', 'mHSC-GM', 'mHSC-L']
# print(auroc_128)
# # 柱状图位置设置
# x = np.arange(len(datasets))  # 数据集的位置
# width = 0.25  # 调整宽度以适应三个柱子
#
# # 在第一个子图上绘制柱状图
# bars1 = ax1.bar(x - width, auroc_128, width, color='#2E8B57', label='Embedding 128')  # 新增128维
# bars2 = ax1.bar(x, auroc_256, width, color='#9370DB', label='Embedding 256')
# bars3 = ax1.bar(x + width, auroc_512, width, color='#FFA500', label='Embedding 512')
#
# # 设置第一个子图的标题和标签
# ax1.set_title('(a) AUROC', fontsize=14)
# ax1.set_xlabel('DataSet', fontsize=12)
# ax1.set_ylabel('AUROC', fontsize=12)
# ax1.set_xticks(x)
# ax1.set_xticklabels(datasets, rotation=45, ha='right')
# ax1.set_ylim(0, 1.0)
# ax1.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
# fig.legend(loc='upper center', bbox_to_anchor=(0.5, 0.96), ncol=4, fontsize=10)
# # # 在每个柱子上添加数值标签（调整高度以避免重叠）
# # def add_value_labels(bars, ax, y_offset=0.03):
# #     for bar in bars:
# #         height = bar.get_height()
# #         ax.annotate(f'{height:.2f}',
# #                     xy=(bar.get_x() + bar.get_width() / 2, height),
# #                     xytext=(0, 3 if height < 0.8 else -15),  # 根据柱子高度调整标签位置
# #                     textcoords="offset points",
# #                     ha='center', va='bottom' if height < 0.8 else 'top')
# #
# # add_value_labels(bars1, ax1)
# # add_value_labels(bars2, ax1)
# # add_value_labels(bars3, ax1)
#
# # ================= 图 (b): AUPRC =================
# # 假设数据值 (替换为您的实际数据)
#
# auprc_128 = df["auprc_128"].values
# auprc_256 = df["auprc_256"].values
# auprc_512 = df["auprc_512"].values
# # 在第二个子图上绘制柱状图
# bars4 = ax2.bar(x - width, auprc_128, width, color='#2E8B57', label='Embedding 128')  # 新增128维
# bars5 = ax2.bar(x, auprc_256, width, color='#9370DB', label='Embedding 256')
# bars6 = ax2.bar(x + width, auprc_512, width, color='#FFA500', label='Embedding 512')
#
# # 设置第二个子图的标题和标签
# ax2.set_title('(b) AUPRC', fontsize=14)
# ax2.set_xlabel('DataSet', fontsize=12)
# ax2.set_ylabel('AUPRC', fontsize=12)
# ax2.set_xticks(x)
# ax2.set_xticklabels(datasets, rotation=45, ha='right')
# ax2.set_ylim(0, 1.0)
# ax2.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
#
# # # 在每个柱子上添加数值标签
# # add_value_labels(bars4, ax2)
# # add_value_labels(bars5, ax2)
# # add_value_labels(bars6, ax2)
#
# # 添加图例（仅在一个图表中添加）
# # ax1.legend(loc='upper right', fontsize=10)
# # 或使用外部图例：
#
#
# # 调整布局
# plt.tight_layout(pad=3.0)
#
# # 添加大标题
# fig.suptitle('Performance Comparison with Different Embedding Dimensions', fontsize=16, y=0.98)
#
# # 保存和显示图像
# plt.savefig('auroc_auprc_comparison_with_128.png', dpi=300, bbox_inches='tight')
# plt.show()