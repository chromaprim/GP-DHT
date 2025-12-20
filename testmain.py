import torch
import torch.nn as nn
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, accuracy_score, average_precision_score
from sklearn.model_selection import train_test_split
import random
import os
import re
import argparse
import csv
from scipy.special import expit as sigmoid  # logits -> prob

from utils import ContrastiveLoss
from HGATLink import DualHeadTransformer
from data import GeneData

# === 新版统计与可视化 ===
from eval_pipeline import summarize_with_ci, paired_wilcoxon
from bio_viz import (
    plot_pr_with_band_from_csv,
    plot_network_from_edges,
    plot_heatmap_from_edges
)

# 预测总表
PRED_CSV = "outputs/preds_per_fold.csv"
os.makedirs("outputs", exist_ok=True)
if not os.path.exists(PRED_CSV):
    with open(PRED_CSV, "w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerow(["dataset", "fold", "model", "y_true", "y_score"])


# ========================== 1. 随机种子 ==========================
def set_seed(seed_num):
    torch.manual_seed(seed_num)
    torch.cuda.manual_seed(seed_num)
    torch.cuda.manual_seed_all(seed_num)
    random.seed(seed_num)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    os.environ['PYTHONHASHSEED'] = str(seed_num)

set_seed(114514)


# ========================== 2. 数据集遍历 ==========================
def get_all_dataset_paths(root_dir="../dataset"):
    all_datasets = []
    for main_dir in sorted(os.listdir(root_dir)):
        main_path = os.path.join(root_dir, main_dir)
        if not os.path.isdir(main_path):
            continue
        sub_dirs = [d for d in os.listdir(main_path) if os.path.isdir(os.path.join(main_path, d))]
        if len(sub_dirs) == 0:
            csv_path = os.path.join(main_path, "BL--ExpressionData.csv")
            if os.path.exists(csv_path):
                dataset_name = main_dir
                all_datasets.append((dataset_name, main_path))
        else:
            for sd in sub_dirs:
                sub_path = os.path.join(main_path, sd)
                csv_path = os.path.join(sub_path, "BL--ExpressionData.csv")
                if os.path.exists(csv_path):
                    digits = "".join(filter(str.isdigit, sd))
                    dataset_name = f"{main_dir}{digits}" if digits else f"{main_dir}_{sd}"
                    all_datasets.append((dataset_name, sub_path))
    return all_datasets


# ========================== 3. 安全 ROC ==========================
def safe_roc_auc(y_true, y_score):
    if len(np.unique(y_true)) == 1:
        return 0.5
    return roc_auc_score(y_true, y_score)


# ========================== 4. 模型训练（保存每折预测与edges）==========================
def run_training(args):
    TF_num = args.TF_num
    dataset_name = args.dataset_name

    e = GeneData(args.expression_path,
                 args.label_path,
                 args.divide_path,
                 TF_num=args.TF_num,
                 gene_emb_path=f'./embeddingspool/{dataset_name}/gene_embedding.npy',
                 gene_list_path=args.gene_list_path,
                 data_name=args.dataset_name, TF_random=False)

    acc_memory, auc_memory, ap_memory = [], [], []
    epochs = 50
    contrastive_loss_fn = ContrastiveLoss(margin=1.0)

    # 三折验证
    for fold in range(1, 4):
        test_index = fold
        test_TF = [i for i in range(int(np.ceil((test_index - 1) * 0.3333 * TF_num)),
                                    int(np.ceil(test_index * 0.3333 * TF_num)))]
        train_TF = [j for j in range(TF_num) if j not in test_TF]

        train_emb_datas = np.concatenate([e.datas[j] for j in train_TF], axis=0)
        train_labels = np.concatenate([e.labels[j] for j in train_TF], axis=0)
        test_emb_datas = np.concatenate([e.datas[j] for j in test_TF], axis=0)
        test_labels = np.concatenate([e.labels[j] for j in test_TF], axis=0)

        train_emb_datas, val_emb_datas, train_labels, val_labels = train_test_split(
            train_emb_datas, train_labels, test_size=0.1, random_state=42
        )

        train_loader = torch.utils.data.DataLoader(
            torch.utils.data.TensorDataset(torch.from_numpy(train_emb_datas).float(),
                                           torch.from_numpy(train_labels).float()),
            batch_size=512, shuffle=True)
        val_loader = torch.utils.data.DataLoader(
            torch.utils.data.TensorDataset(torch.from_numpy(val_emb_datas).float(),
                                           torch.from_numpy(val_labels).float()),
            batch_size=512)
        test_loader = torch.utils.data.DataLoader(
            torch.utils.data.TensorDataset(torch.from_numpy(test_emb_datas).float(),
                                           torch.from_numpy(test_labels).float()),
            batch_size=512)

        model = DualHeadTransformer().to(args.device)
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-6)
        criterion = nn.BCEWithLogitsLoss()

        val_metric_best, early_stop, stop_num = -1e9, 0, 5  # 用AUPR做早停更稳

        for epoch in range(epochs):
            model.train()
            train_acc_sum = 0.0
            for emb_data, target in train_loader:
                emb_data, target = emb_data.to(args.device), target.to(args.device)
                optimizer.zero_grad()
                logits = model(emb_data).squeeze()
                loss_bce = criterion(logits, target)
                tf_emb = emb_data[:, 0, :]
                target_emb = emb_data[:, 1, :]
                loss_supcon = contrastive_loss_fn(tf_emb, target_emb, target)
                loss = loss_bce + 0.1 * loss_supcon
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()
                # 用概率计算训练精度
                prob = torch.sigmoid(logits)
                pred = (prob > 0.5).float()
                train_acc_sum += (pred == target).sum().item()
            train_acc = train_acc_sum / len(train_loader.dataset)

            # 验证：用概率 & AUPR 做早停指标
            model.eval()
            val_probs, val_labels_list = [], []
            with torch.no_grad():
                for emb_data, target in val_loader:
                    emb_data, target = emb_data.to(args.device), target.to(args.device)
                    logits = model(emb_data).squeeze()
                    prob = torch.sigmoid(logits)
                    val_probs.extend(prob.cpu().numpy())
                    val_labels_list.extend(target.cpu().numpy())
            val_probs = np.array(val_probs)
            val_labels_arr = np.array(val_labels_list)
            val_ap = average_precision_score(val_labels_arr, val_probs)

            if val_ap > val_metric_best:
                val_metric_best = val_ap
                best_state = model.state_dict()
                early_stop = 0
            else:
                early_stop += 1
            if early_stop > stop_num:
                break

        # ====== Test阶段：收集每折的预测和TF-TG键，落盘 ======
        model.load_state_dict(best_state)
        model.eval()

        pre_logits, label_list = [], []
        with torch.no_grad():
            for emb_data, target in test_loader:
                emb_data, target = emb_data.to(args.device), target.to(args.device)
                logits = model(emb_data).squeeze()
                pre_logits.extend(logits.cpu().numpy())
                label_list.extend(target.cpu().numpy())

        # 概率
        pre_probs = sigmoid(np.array(pre_logits))
        label_arr = np.array(label_list)

        # 指标
        test_acc = accuracy_score(label_arr, (pre_probs > 0.5).astype(int))
        test_auc = safe_roc_auc(label_arr, pre_probs)
        test_ap  = average_precision_score(label_arr, pre_probs)

        acc_memory.append(test_acc)
        auc_memory.append(test_auc)
        ap_memory.append(test_ap)

        # ====== 对齐测试集的TF–Target键，生成edges表 ======
        test_keys = []
        for tf_id in test_TF:
            test_keys.append(e.gene_key_datas[tf_id])  # [[gene1, gene2, label], ...]
        test_keys = np.concatenate(test_keys, axis=0)

        assert len(test_keys) == len(pre_probs) == len(label_arr), \
            f"misaligned lengths: keys={len(test_keys)}, preds={len(pre_probs)}, labels={len(label_arr)}"

        edges_df = pd.DataFrame({
            "tf":  [row[0].upper() for row in test_keys],
            "tg":  [row[1].upper() for row in test_keys],
            "score": pre_probs.astype(float)
        })

        # 保存本折边文件
        fold_out_dir = os.path.join("outputs", args.dataset_name)
        os.makedirs(fold_out_dir, exist_ok=True)
        edges_path = os.path.join(fold_out_dir, f"edges_GP-DHT_{args.dataset_name}_fold{fold}.csv")
        edges_df.to_csv(edges_path, index=False)

        # 保存本折预测到总表（供统计检验/PR曲线）
        with open(PRED_CSV, "a", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow([
                args.dataset_name,
                fold,
                "GP-DHT",
                ",".join(map(lambda x: str(int(x)), label_arr.tolist())),
                ",".join(map(lambda x: f"{x:.6f}", pre_probs.tolist()))
            ])

    return np.mean(acc_memory), np.mean(auc_memory), np.mean(ap_memory)


# ========================== 5. 主程序 ==========================
if __name__ == "__main__":
    root_dir = "../dataset"
    results = []
    all_datasets = get_all_dataset_paths(root_dir)
    print(f"✅ 共检测到 {len(all_datasets)} 个数据集：")

    for dataset_name, sub_path in all_datasets:
        print(f"\n==============================")
        print(f"开始训练数据集: {dataset_name}")
        print(f"路径: {sub_path}")
        print(f"==============================\n")

        expression_path = os.path.join(sub_path, "BL--ExpressionData.csv")
        label_path = os.path.join(sub_path, f"{dataset_name}shuffled_output.txt")
        divide_path = os.path.join(sub_path, f"{dataset_name}_divide.txt")
        gene_list_path = os.path.join(sub_path, f"{dataset_name}_MAP_NAME.txt")

        TF_num = 20
        success = False

        while not success:
            try:
                args = argparse.Namespace()
                args.device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
                args.dataset_name = dataset_name
                args.expression_path = expression_path
                args.label_path = label_path
                args.divide_path = divide_path
                args.gene_list_path = gene_list_path
                args.TF_num = TF_num

                acc, auc, ap = run_training(args)
                print(f"✅ {dataset_name} 训练完成 | TF_num={TF_num} | Acc={acc:.4f}, AUC={auc:.4f}, AP={ap:.4f}")
                results.append([dataset_name, TF_num, acc, auc, ap])
                success = True

                # ========== 本数据集：PR + 网络 + 热图 ==========
                ds_out_dir = os.path.join("outputs", dataset_name)
                os.makedirs(ds_out_dir, exist_ok=True)

                # PR 曲线 + 95% CI （直接从 preds_per_fold.csv 读取）
                pr_png = os.path.join(ds_out_dir, f"PR_{dataset_name}.png")
                plot_pr_with_band_from_csv(PRED_CSV, dataset_name, pr_png, n_boot=200)

                # 网络/热图（取 fold1 的边文件作为代表；你也可以合并多折后再topk）
                edges_fold1 = os.path.join(ds_out_dir, f"edges_GP-DHT_{dataset_name}_fold1.csv")
                if os.path.exists(edges_fold1):
                    net_png = os.path.join(ds_out_dir, f"Network_{dataset_name}_top100.png")
                    plot_network_from_edges(edges_fold1, net_png, topk=100)

                    heat_png = os.path.join(ds_out_dir, f"Heatmap_{dataset_name}.png")
                    plot_heatmap_from_edges(edges_fold1, heat_png, top_tfs=8, top_tgs=12)

            except Exception as e:
                err_msg = str(e)
                print(f"❌ {dataset_name} 使用 TF_num={TF_num} 失败: {err_msg}")
                match = re.search(r"index (\d+) .* size (\d+)", err_msg)
                if match:
                    TF_num = int(match.group(2))
                    print(f"🔁 自动调整 TF_num={TF_num} 重试...")
                else:
                    print(f"⚠️ 无法从错误信息中提取 TF_num，跳过该数据集。")
                    results.append([dataset_name, TF_num, None, None, None])
                    break

    # 保存总体结果
    df = pd.DataFrame(results, columns=["Dataset", "TF_num", "Accuracy", "AUC", "AP"])
    df.to_csv("all_results1.csv", index=False, encoding="utf-8-sig")

    # === 全部跑完后：给论文表格用的 CI 汇总（可选再做配对检验）===
    summary = summarize_with_ci(PRED_CSV, n_boot=1000, alpha=0.05, seed=42)
    summary.to_csv("outputs/summary_with_ci.csv", index=False)

    # 如果你在同一个 preds_per_fold.csv 里也记录了基线模型（model列填“HGATLink”等），再打开以下两行即可：
    # paired = paired_wilcoxon(PRED_CSV, model_a="GP-DHT", model_b="HGATLink", metric="auprc")
    # paired.to_csv("outputs/paired_tests.csv", index=False)

    print("\n🎯 所有数据集完成，结果汇总：")
    print(df)
    print("📊 汇总CI已保存：outputs/summary_with_ci.csv")
