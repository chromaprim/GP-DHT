import torch
import torch.nn as nn
from sklearn.metrics import roc_auc_score, accuracy_score, average_precision_score, precision_recall_curve, auc
from sklearn.model_selection import train_test_split, KFold
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import ScalarFormatter, FuncFormatter

import random
import time

from utils import ContrastiveLoss, SupConLoss, ImprovedSupCon
from HGATLink import LinearNet, TransformerNet, ModifiedLinearNet, DualHeadTransformer
import os
from data import GeneData
import argparse


def set_seed(seed_num):
    torch.manual_seed(seed_num)
    torch.cuda.manual_seed(seed_num)
    torch.cuda.manual_seed_all(seed_num)
    # np.random.seed(seed_num)
    random.seed(seed_num)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    os.environ['PYTHONHASHSEED'] = str(seed_num)


set_seed(114514)


def config():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--device",
        default="0",
        type=int,
        help="Running device. E.g `--device 0`, if using cpu, set `--device -1`",
    )
    parser.add_argument(
        "--dataset_name",
        default="mHSC-E1000",
        type=str,
        help="The dataset name: mHSC_E, mHSC_GM, mHSC_L, timeData/mHSC-E1...",
    )
    parser.add_argument(
        "--expression_path",
        default="../dataset/mHSC-E/TFs+1000/BL--ExpressionData.csv",
        type=str,
    )
    parser.add_argument(
        "--label_path",
        default="../dataset/mHSC-E/TFs+1000/mHSC-E1000shuffled_output.txt",
        type=str,
    )
    parser.add_argument(
        "--divide_path",
        default="../dataset/mHSC-E/TFs+1000/mHSC-E1000_divide.txt",
        type=str,
        help="Custom Interval",
    )

    parser.add_argument(
        "--TF_num",
        default=12,
        type=int,
    )
    parser.add_argument("--is_time", default=False, action="store_true")
    parser.add_argument("--is_h5", default=False, action="store_true")
    parser.add_argument(
        "--gene_list_path",
        default="../dataset/mHSC-E/TFs+1000/mHSC-E1000_MAP_NAME.txt",
        type=str,
    )
    parser.add_argument("--TF_random", default=False, action="store_true")
    args = parser.parse_args()
    args.device = (
        torch.device(args.device) if args.device >= 0 else torch.device("cpu")
    )

    return args

la=9.0e-04
device = "cuda:0"
# device = "cpu"
def generate_lr_sequence():
    # 计算需要的数量级范围
    exponents = range(-5, -2)  # 从10^-9到10^-3（包含两个端点）

    # 生成基础序列：每个数量级上的1-9
    lr_sequence = []
    for exp in exponents:
        # 生成当前数量级的9个值 [1e-exp, 2e-exp, ..., 9e-exp]
        base_values = np.arange(1, 10)
        lr_sequence.extend(base_values * (10 ** exp))

    # 添加起始点9e-9（10^-9的9倍）
    # 添加结束点1e-3（10^-3的1倍）
    return lr_sequence
def safe_roc_auc(y_true, y_score):
    """处理全负样本或全正样本的特殊情况"""
    if len(np.unique(y_true)) == 1:  # 全正或全负样本
        return 0.5  # 随机猜测水平
    return roc_auc_score(y_true, y_score)
def main():
    every_aoc = []
    every_ap = []
    learning_rates = generate_lr_sequence()
    for lr in learning_rates:
        TF_num = args.TF_num
        dataset_name = args.dataset_name
        save_dir = 'Demo/results/' + dataset_name + '/'

        e = GeneData(args.expression_path,
                     args.label_path,
                     args.divide_path,
                     TF_num=args.TF_num,
                     gene_emb_path='./embeddingspool/' + dataset_name + '/gene_embedding.npy',
                     gene_list_path=args.gene_list_path,
                     data_name=args.dataset_name, TF_random=args.TF_random)



        # three-fold cross validation
        acc_memory = []
        auc_memory = []
        ap_memory = []
        pre_memory = []
        label_memory = []
        y_test_predict = []
        y_test_true = []
        z_memory = []
        epochs = 200
        start_time = time.time()
        contrastive_loss_fn = ContrastiveLoss(margin=1.0)
        supcon = ImprovedSupCon(temperature=0.07)



        for fold in range(1, 4):
            count_set = [0]
            count_setx = 0
            test_index = fold

            test_TF = [i for i in range(int(np.ceil((test_index - 1) * 0.333333 * TF_num)),
                                        int(np.ceil(test_index * 0.333333 * TF_num)))]
            if args.is_time:
                test_TF = cross_index[fold - 1]
            fold_path = save_dir + str(test_TF) + '/'
            if not os.path.exists(fold_path):
                os.makedirs(fold_path)

            train_TF = [j for j in range(TF_num) if j not in test_TF]
            # print("test_TF", test_TF)

            train_emb_datas = []
            train_labels = []
            for j in train_TF:
                train_emb_datas.append(e.datas[j])
                train_labels.append(e.labels[j])
            train_emb_datas = np.concatenate(train_emb_datas, axis=0)
            train_labels = np.concatenate(train_labels, axis=0)

            train_emb_datas, val_emb_datas, train_labels, val_labels = \
                train_test_split(train_emb_datas,
                                 train_labels,
                                 test_size=0.1,
                                 random_state=42)

            test_emb_datas = []
            test_labels = []
            z = [0]
            z_len = 0
            for j in test_TF:
                test_emb_datas.append(e.datas[j])
                test_labels.append(e.labels[j])
                z_len += len(e.datas[j])
                z.append(z_len)
            np.save(fold_path + 'z.npy', z)
            z_memory.append(z)
            test_emb_datas = np.concatenate(test_emb_datas, axis=0)
            test_labels = np.concatenate(test_labels, axis=0)


            train_loader = torch.utils.data.DataLoader(
                torch.utils.data.TensorDataset(torch.from_numpy(train_emb_datas).float(),
                                               torch.from_numpy(train_labels).float()),
                batch_size=512, shuffle=True, num_workers=0, pin_memory=True)

            val_loader = torch.utils.data.DataLoader(
                torch.utils.data.TensorDataset(torch.from_numpy(val_emb_datas).float(),
                                               torch.from_numpy(val_labels).float()),
                batch_size=512, shuffle=False, num_workers=0)

            test_loader = torch.utils.data.DataLoader(
                torch.utils.data.TensorDataset(torch.from_numpy(test_emb_datas).float(),
                                               torch.from_numpy(test_labels).float()),
                batch_size=512, shuffle=False, num_workers=0)

            model = DualHeadTransformer().to(device)
            test_model = DualHeadTransformer().to(device)

            optimizer = torch.optim.Adam(model.parameters(), lr=la, weight_decay=lr)
            criterion = nn.BCEWithLogitsLoss()
            val_acc_best = 0.0
            model_weight_best = None
            early_stop = 0
            stop_num = 10

            for epoch in range(epochs):
                model.train()
                train_acc_sum = 0.0
                train_loss = 0.0

                for batch_idx, (emb_data, target) in enumerate(train_loader):
                    if emb_data.size(0) == 0:  # 空batch处理
                        continue



                    # 添加梯度裁剪防止爆炸
                    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                    emb_data = emb_data.to(device)
                    target = target.to(device)



                    optimizer.zero_grad()

                    output = model(emb_data).squeeze()
                    # output, contrast_features = model(emb_data)

                    loss_bce = criterion(output, target)
                    # print(emb_data.shape, target.shape)
                    # 对比学习部分
                    tf_emb = emb_data[:, 0,:]
                    target_emb = emb_data[:,1, :]
                    # loss_contrast = contrastive_loss_fn(tf_emb, target_emb, target)  # label=1 为正样本
                    # 在对比学习部分添加空batch检查：
                    if tf_emb.size(0) < 2:  # 对比学习需要至少2个样本
                        loss_supcon = 0.0
                    else:
                        loss_supcon = contrastive_loss_fn(tf_emb, target_emb, target)

                    features = torch.stack([tf_emb, target_emb], dim=1)  # shape: [B, 2, D]
                    # print(contrast_features)
                    # features = contrast_features.view(-1, 2, contrast_features.size(-1))
                    # print(features)
                    # loss_supcon = supcon(contrast_features, target)  # labels shape: [B]
                    loss = loss_bce+0.1*loss_supcon

                    loss.backward()
                    optimizer.step()

                    train_loss += loss.item()

                    pred = torch.where(output > 0.5, torch.ones_like(output), torch.zeros_like(output))

                    train_acc_sum += (pred == target).sum().item()
                # scheduler.step()
                train_acc = train_acc_sum / len(train_loader.dataset)
                train_loss = train_loss / len(train_loader)

                model.eval()
                val_acc_sum = 0.0
                val_loss = 0.0
                pre = []
                label = []
                with torch.no_grad():
                    for batch_idx, (emb_data, target) in enumerate(val_loader):
                        emb_data = emb_data.to(device)
                        target = target.to(device).squeeze()

                        output = model(emb_data)
                        output = output.squeeze()
                        loss = criterion(output, target)

                        val_loss += loss.item()
                        pred = torch.where(output > 0.5, torch.ones_like(output), torch.zeros_like(output))

                        pre.extend(output.cpu().numpy())
                        label.extend(target.cpu().numpy())

                        val_acc_sum += (pred == target).sum().item()

                val_acc = val_acc_sum / len(val_loader.dataset)
                val_loss = val_loss / len(val_loader)

                one_hot_label = label
                # val_auc = roc_auc_score(one_hot_label, pre)
                # precision, recall, thresholds = precision_recall_curve(one_hot_label, pre, pos_label=1)
                # val_ap = auc(recall, precision)

                val_auc = safe_roc_auc(one_hot_label, pre)
                val_ap = average_precision_score(one_hot_label, pre)
                if val_acc > val_acc_best:
                    model_weight_best = model.state_dict()
                    val_acc_best = val_acc
                    early_stop = 0
                else:
                    early_stop += 1

                # print('Epoch: {}, Train Loss: {:.4f},Train Acc: {:.4f}, '
                #       'Val Loss: {:.4f}, Val Acc: {:.4f}, Val AUC: {:.4f}, Val AP: {:.4f}'.format(
                #     epoch, train_loss, train_acc, val_loss, val_acc, val_auc, val_ap
                # ))
                if early_stop > stop_num:
                    break

            # test
            # save model weight
            # torch.save(model_weight_best, fold_path + 'model_weight_best.pth')
            test_model.load_state_dict(model_weight_best)
            test_model.eval()
            test_acc_sum = 0.0
            test_loss = 0.0
            pre = []
            label = []
            with torch.no_grad():
                for batch_idx, (emb_data, target) in enumerate(test_loader):
                    emb_data = emb_data.to(device)
                    target = target.to(device).squeeze()

                    output = test_model(emb_data)
                    output = output.squeeze()
                    loss = criterion(output, target)

                    test_loss += loss.item()
                    pred = torch.where(output > 0.5, torch.ones_like(output), torch.zeros_like(output))
                    pre.extend(output.cpu().numpy())
                    label.extend(target.cpu().numpy())

                    test_acc_sum += (pred == target).sum().item()
            test_acc = test_acc_sum / len(test_loader.dataset)
            test_loss = test_loss / len(test_loader)

            one_hot_label = label
            test_auc = roc_auc_score(one_hot_label, pre)
            precision, recall, thresholds = precision_recall_curve(one_hot_label, pre, pos_label=1)
            test_ap = auc(recall, precision)

            pre_memory.extend(pre)
            label_memory.extend(label)
            y_test_predict.append(pre)
            y_test_true.append(label)
            acc_memory.append(test_acc)
            auc_memory.append(test_auc)
            ap_memory.append(test_ap)

            # np.save(fold_path + 'end_y_predict.npy', np.asarray(pre))
            # np.save(fold_path + 'end_y_test.npy', np.asarray(label))
            # print('Test Loss: {:.4f}, Test Acc: {:.4f}, Test AUC: {:.4f}, Test AP: {:.4f}'.format(
            #     test_loss, test_acc, test_auc, test_ap
            # ))
        one_hot_label_all = label_memory
        # final_auc = roc_auc_score(one_hot_label_all, pre_memory)
        #
        # precision, recall, thresholds = precision_recall_curve(one_hot_label_all, pre_memory, pos_label=1)
        # final_ap = auc(recall, precision)

        final_auc = safe_roc_auc(one_hot_label_all, pre_memory)
        final_ap = average_precision_score(one_hot_label_all, pre_memory)
        pre_memory = np.where(np.asarray(pre_memory) > 0.5, 1, 0)

        final_acc = accuracy_score(label_memory, pre_memory)
        auc_index_all = []
        ap_index_all = []
        test_acc_all = []
        test_auc_all = []
        test_ap_all = []
        for fold in range(len(acc_memory)):
            print('=' * 50)
            print('Fold {} Test Acc: {:.4f}, Test AUC: {:.4f}, Test AP: {:.4f}'.format(fold, acc_memory[fold], auc_memory[fold],
                                                                                       ap_memory[fold]))
            test_predict = y_test_predict[fold]
            test_true = y_test_true[fold]
            z = z_memory[fold]
            for i in range(len(z) - 1):
                test_predict_i = test_predict[z[i]:z[i + 1]]
                test_true_i = test_true[z[i]:z[i + 1]]
                # test_auc_i = roc_auc_score(test_true_i, test_predict_i)
                # precision, recall, thresholds = precision_recall_curve(test_true_i, test_predict_i, pos_label=1)
                # test_ap_i = auc(recall, precision)

                test_auc_i = safe_roc_auc(test_true_i, test_predict_i)
                test_ap_i = average_precision_score(test_true_i, test_predict_i)
                test_predict_i = np.where(np.asarray(test_predict_i) > 0.5, 1, 0)
                test_acc_i = accuracy_score(test_true_i, test_predict_i)
                # print('\tindex {} Test Acc: {:.4f}, Test AUC: {:.4f}, Test AP: {:.4f}'.format(i, test_acc_i, test_auc_i,
                #                                                                               test_ap_i))
                auc_index_all.append(test_auc_i)
                ap_index_all.append(test_ap_i)
                test_acc_all.append(test_acc_i)
                test_auc_all.append(test_auc_i)
                test_ap_all.append(test_ap_i)
        print('Final ACC: {:.4f}, AUC: {:.4f}, AP:{:.4f}'.format(final_acc, final_auc, final_ap))
        print('Test Acc: {:.4f}, Test AUC: {:.4f}, Test AP: {:.4f}'.format(np.mean(test_acc_all), np.mean(test_auc_all),
                                                                           np.mean(test_ap_all)))
        # print('Cost Time: {:.4f} s'.format(time.time() - start_time))
        print(dataset_name)
        every_aoc.append(np.mean(test_auc_all))
        every_ap.append(np.mean(test_ap_all))
        # print(every_aoc,every_ap)
    df = pd.DataFrame({
        'AOC Results': every_aoc,
        'AP Results': every_ap,
        'lr':learning_rates
    })

    # 写入Excel文件
    df.to_excel('combined_results.xlsx', index=False)


    # 1. 读取Excel文件 - 替换为您的实际文件路径
    excel_path = "combined_results.xlsx"  # 替换为您的Excel文件路径
    df = pd.read_excel(excel_path)

    # 2. 从数据框中提取列
    # 假设列名为 "AOC Results", "AP Results", "lr"
    # 如果列名不同，请替换为实际列名
    aoc_values = df["AOC Results"].values
    ap_values = df["AP Results"].values
    lr_values = df["lr"].values

    # 3. 创建专业图表
    plt.figure(figsize=(12, 7), dpi=100)

    # 使用半对数坐标轴（X轴对数缩放）
    ax = plt.gca()
    ax.set_xscale('log')

    # 4. 绘制两条折线
    plt.plot(lr_values, aoc_values, 'b.-', linewidth=2, markersize=8, label='AOC Results')
    plt.plot(lr_values, ap_values, 'r.-', linewidth=2, markersize=8, label='AP Results')

    # 5. 自定义X轴格式 - 保持科学计数法缩写
    # 创建自定义格式化函数
    def scientific_formatter(value, pos):
        """将值格式化为科学计数法缩写 (1E-9形式)"""
        if value < 0.001:
            exponent = np.log10(value)
            # 获取指数的整数部分（去掉负号）
            exp_int = int(abs(exponent))
            # 获取系数的整数部分
            coeff = int(value * (10 ** exp_int))
            return f"{coeff}E-{exp_int:02d}"
        else:
            return f"{value:.6f}"

    # 应用自定义格式化器
    ax.xaxis.set_major_formatter(FuncFormatter(scientific_formatter))

    plt.figure(figsize=(14, 8), dpi=120)
    ax = plt.gca()

    # 使用半对数坐标轴（X轴对数缩放）
    ax.set_xscale('log')

    # 绘制两条折线
    plt.plot(lr_values, aoc_values, 'bo-', linewidth=1.5, markersize=6, alpha=0.7, label='AOC Results')
    plt.plot(lr_values, ap_values, 'rs-', linewidth=1.5, markersize=6, alpha=0.7, label='AP Results')

    # 1. 查找最高值及其位置
    aoc_max_idx = np.argmax(aoc_values)
    aoc_max_val = aoc_values[aoc_max_idx]
    aoc_max_lr = lr_values[aoc_max_idx]

    ap_max_idx = np.argmax(ap_values)
    ap_max_val = ap_values[ap_max_idx]
    ap_max_lr = lr_values[ap_max_idx]

    # 2. 标注每个数据点的数值
    for i, (lr, aoc, ap) in enumerate(zip(lr_values, aoc_values, ap_values)):
        # 对于AOC，只在关键点或最高点标注
        if i in [aoc_max_idx] or i % 5 == 0 or aoc > 0.7:
            plt.text(lr, aoc - 0.015, f'{aoc:.3f}',
                     fontsize=8, color='blue',
                     ha='center', va='bottom', alpha=0.8)

        # 对于AP，只在关键点或最高点标注
        if i in [ap_max_idx] or i % 5 == 0 or ap > 0.6:
            plt.text(lr, ap - 0.015, f'{ap:.3f}',
                     fontsize=8, color='red',
                     ha='center', va='top', alpha=0.8)

    # 3. 突出显示最高点
    plt.plot(aoc_max_lr, aoc_max_val, 'b*', markersize=15, alpha=0.9)
    plt.plot(ap_max_lr, ap_max_val, 'r*', markersize=15, alpha=0.9)




    # 标记最佳学习率位置
    plt.axvline(x=aoc_max_lr, color='blue', linestyle='--', alpha=0.5, linewidth=1.2)
    plt.axvline(x=ap_max_lr, color='red', linestyle='--', alpha=0.5, linewidth=1.2)

    # 在X轴上添加标记
    plt.text(aoc_max_lr, plt.ylim()[0] - 0.05, f"Best AOC_lr: {aoc_max_lr:.1e}",
             color='blue', fontsize=9, ha='center',
             bbox=dict(boxstyle='round,pad=0.3', fc='lightblue', alpha=0.7))
    plt.text(ap_max_lr, plt.ylim()[0] - 0.09, f"Best AP_lr: {ap_max_lr:.1e}",
             color='red', fontsize=9, ha='center',
             bbox=dict(boxstyle='round,pad=0.3', fc='mistyrose', alpha=0.7))

    # 设置其他图表元素
    plt.xlabel('Learning Rate (lr)', fontsize=12, fontweight='bold')
    plt.ylabel('Evaluation Metrics', fontsize=12, fontweight='bold')
    plt.title('Model Performance vs Learning Rate with Optimal Points', fontsize=14, fontweight='bold')
    plt.legend(loc='lower right', fontsize=10)

    # 设置网格和布局
    plt.grid(True, linestyle='--', alpha=0.7, which='both')
    plt.subplots_adjust(bottom=0.15)  # 为底部标注留出空间
    plt.ylim(0.8, 0.93)  # 调整Y轴范围使标注更清晰
    plt.tight_layout()

    # 保存和显示图像
    plt.savefig('learning_rate_performance_with_annotations.png', dpi=300, bbox_inches='tight')
    plt.show()

    # 打印最高值信息
    print(f"AOC最高值: {aoc_max_val:.5f} 发生在 lr = {aoc_max_lr:.1e}")
    print(f"AP最高值: {ap_max_val:.5f} 发生在 lr = {ap_max_lr:.1e}")


if __name__ == '__main__':
    args = config()
    print(args)
    main()
