import torch
import torch.nn as nn
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, accuracy_score, average_precision_score
from sklearn.model_selection import train_test_split
import random
import time
import os
import re

import argparse
from utils import ContrastiveLoss
from HGATLink import DualHeadTransformer
from data import GeneData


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


# ========================== 4. 模型训练 ==========================
def run_training(args):
    TF_num = args.TF_num
    dataset_name = args.dataset_name
    save_dir = os.path.join("Demo/results", dataset_name)
    os.makedirs(save_dir, exist_ok=True)

    e = GeneData(args.expression_path,
                 args.label_path,
                 args.divide_path,
                 TF_num=args.TF_num,
                 gene_emb_path=f'./embeddingspool/{dataset_name}3/gene_embedding.npy',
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

        val_acc_best, early_stop, stop_num = 0.0, 0, 5

        for epoch in range(epochs):
            model.train()
            train_loss, train_acc_sum = 0.0, 0.0
            for emb_data, target in train_loader:
                emb_data, target = emb_data.to(args.device), target.to(args.device)
                optimizer.zero_grad()
                # output, contrast_features = model(emb_data)
                output = model(emb_data)
                output = output.squeeze()
                loss_bce = criterion(output, target)
                tf_emb = emb_data[:, 0, :]
                target_emb = emb_data[:, 1, :]
                loss_supcon = contrastive_loss_fn(tf_emb, target_emb, target)
                loss = loss_bce + 0.1 * loss_supcon
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()
                train_loss += loss.item()
                pred = (output > 0.5).float()
                train_acc_sum += (pred == target).sum().item()
            train_acc = train_acc_sum / len(train_loader.dataset)

            # 验证
            model.eval()
            val_acc_sum, pre, label = 0.0, [], []
            with torch.no_grad():
                for emb_data, target in val_loader:
                    emb_data, target = emb_data.to(args.device), target.to(args.device)
                    # output, contrast_features = model(emb_data)
                    output = model(emb_data)
                    output = output.squeeze()
                    pre.extend(output.cpu().numpy())
                    label.extend(target.cpu().numpy())
                    pred = (output > 0.5).float()
                    val_acc_sum += (pred == target).sum().item()
            val_acc = val_acc_sum / len(val_loader.dataset)
            val_auc = safe_roc_auc(label, pre)
            val_ap = average_precision_score(label, pre)
            if val_acc > val_acc_best:
                val_acc_best = val_acc
                best_state = model.state_dict()
                early_stop = 0
            else:
                early_stop += 1
            if early_stop > stop_num:
                break

        model.load_state_dict(best_state)
        model.eval()
        pre, label = [], []
        with torch.no_grad():
            for emb_data, target in test_loader:
                emb_data, target = emb_data.to(args.device), target.to(args.device)
                # output, contrast_features = model(emb_data)
                output = model(emb_data)
                output = output.squeeze()
                pre.extend(output.cpu().numpy())
                label.extend(target.cpu().numpy())
        test_acc = accuracy_score(label, np.where(np.array(pre) > 0.5, 1, 0))
        test_auc = safe_roc_auc(label, pre)
        test_ap = average_precision_score(label, pre)
        acc_memory.append(test_acc)
        auc_memory.append(test_auc)
        ap_memory.append(test_ap)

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

        # 文件路径
        expression_path = os.path.join(sub_path, "BL--ExpressionData.csv")
        label_path = os.path.join(sub_path, f"{dataset_name}shuffled_output.txt")
        divide_path = os.path.join(sub_path, f"{dataset_name}_divide.txt")
        gene_list_path = os.path.join(sub_path, f"{dataset_name}_MAP_NAME.txt")

        # 初始 TF_num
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

            except Exception as e:
                err_msg = str(e)
                print(f"❌ {dataset_name} 使用 TF_num={TF_num} 失败: {err_msg}")
                # 自动从错误信息提取数字
                match = re.search(r"index (\d+) .* size (\d+)", err_msg)
                if match:
                    TF_num = int(match.group(2))
                    print(f"🔁 自动调整 TF_num={TF_num} 重试...")
                else:
                    print(f"⚠️ 无法从错误信息中提取 TF_num，跳过该数据集。")
                    results.append([dataset_name, TF_num, None, None, None])
                    break

    # 保存结果到 CSV
    df = pd.DataFrame(results, columns=["Dataset", "TF_num", "Accuracy", "AUC", "AP"])
    df.to_csv("all_results1.csv", index=False, encoding="utf-8-sig")

    print("\n🎯 所有数据集完成，结果汇总：")
    print(df)
