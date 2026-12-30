import pandas as pd
import numpy as np
from sklearn.model_selection import StratifiedGroupKFold, GridSearchCV
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.decomposition import PCA
from sklearn.svm import SVC
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score, confusion_matrix, roc_auc_score
import warnings

warnings.filterwarnings('ignore')


# ============================================================
# 0. 全局参数配置（与 1D-CNN 保持完全一致）
# ============================================================
DATA_FILE = 'raman_data.csv'
TARGET_CELL_LINES = ['LN229']  # 依次跑完两个细胞系；也可只填 ['U87']
SEED = 42
N_SPLITS = 3
N_COMPONENTS = 20                     # PCA 保留主成分数
N_BOOTSTRAPS = 1000                   # AUC 95% CI 的 Bootstrap 次数

# 折内网格搜索范围（仅在每个外层训练折内部搜索，不触碰验证折）
PARAM_GRID = {
    'svm__C': [0.1, 1, 10, 100],
    'svm__gamma': ['scale', 0.01, 0.1]
}


# ============================================================
# 1. 核心工具函数：细胞级聚合 & Bootstrap 95% CI
# ============================================================
def aggregate_to_cell_level(cell_ids, y_true, y_pred, y_proba, num_classes):
    """
    将光谱级预测聚合到细胞级（逻辑与 1D-CNN 完全一致）：
    - 预测类别：同一细胞内多条光谱多数投票 (mode)
    - 预测概率：同一细胞内多条光谱取平均 (mean)，用于 ROC/AUC 计算
    """
    df_tmp = pd.DataFrame({
        'Cell_ID': cell_ids,
        'True_Label': y_true,
        'Pred_Label': y_pred
    })
    for i in range(num_classes):
        df_tmp[f'Prob_{i}'] = y_proba[:, i]

    agg_dict = {
        'True_Label': 'first',
        'Pred_Label': lambda x: x.mode()[0],
        **{f'Prob_{i}': 'mean' for i in range(num_classes)}
    }
    return df_tmp.groupby('Cell_ID', sort=False).agg(agg_dict).reset_index()


def bootstrap_auc_ci(y_true, y_proba, num_classes, n_bootstraps=1000, seed=42):
    """
    基于细胞级概率计算：
    - 各类 One-vs-Rest AUC 及其 95% CI
    - 三类宏平均 Macro-AUC 及其 95% CI
    """
    rng = np.random.RandomState(seed)
    n_cells = len(y_true)

    # 原始点估计
    ovr_aucs = [
        roc_auc_score((y_true == c).astype(int), y_proba[:, c])
        for c in range(num_classes)
    ]
    macro_auc = float(np.mean(ovr_aucs))

    # Bootstrap 有放回重抽样（以细胞为单位抽样）
    boot_ovr = [[] for _ in range(num_classes)]
    boot_macro = []

    for _ in range(n_bootstraps):
        idx = rng.randint(0, n_cells, n_cells)
        y_b = y_true[idx]
        p_b = y_proba[idx]
        if len(np.unique(y_b)) < num_classes:
            continue
        cur_aucs = []
        for c in range(num_classes):
            a = roc_auc_score((y_b == c).astype(int), p_b[:, c])
            boot_ovr[c].append(a)
            cur_aucs.append(a)
        boot_macro.append(np.mean(cur_aucs))

    ovr_cis = [
        (float(np.percentile(boot_ovr[c], 2.5)), float(np.percentile(boot_ovr[c], 97.5)))
        for c in range(num_classes)
    ]
    macro_ci = (
        float(np.percentile(boot_macro, 2.5)),
        float(np.percentile(boot_macro, 97.5))
    )
    return ovr_aucs, ovr_cis, macro_auc, macro_ci


def evaluate_cell_df(cell_df, class_names, scope_name, n_bootstraps=1000, seed=42):
    """计算三分类总体准确率 + 各类 One-vs-Rest 指标（准确率/敏感性/特异性/AUC）"""
    num_classes = len(class_names)
    y_true = cell_df['True_Label'].values
    y_pred = cell_df['Pred_Label'].values
    y_proba = cell_df[[f'Prob_{i}' for i in range(num_classes)]].values

    overall_acc = accuracy_score(y_true, y_pred) * 100
    cm = confusion_matrix(y_true, y_pred, labels=range(num_classes))
    ovr_aucs, ovr_cis, macro_auc, macro_ci = bootstrap_auc_ci(
        y_true, y_proba, num_classes, n_bootstraps=n_bootstraps, seed=seed
    )

    records = []
    for i, cname in enumerate(class_names):
        tp = int(cm[i, i])
        fn = int(np.sum(cm[i, :]) - tp)
        fp = int(np.sum(cm[:, i]) - tp)
        tn = int(np.sum(cm) - tp - fp - fn)

        ovr_acc = (tp + tn) / np.sum(cm) * 100
        sens = (tp / (tp + fn) * 100) if (tp + fn) > 0 else 0.0
        spec = (tn / (tn + fp) * 100) if (tn + fp) > 0 else 0.0

        records.append({
            'Scope': scope_name,
            'Class': cname,
            'N_Cells': len(y_true),
            'TP': tp, 'FN': fn, 'FP': fp, 'TN': tn,
            'Class_Specific_Acc (%)': round(ovr_acc, 2),
            'Sensitivity (%)': round(sens, 2),
            'Specificity (%)': round(spec, 2),
            'AUC': round(ovr_aucs[i], 4),
            'AUC_95CI_Low': round(ovr_cis[i][0], 4),
            'AUC_95CI_High': round(ovr_cis[i][1], 4),
            'Overall_3Class_Acc (%)': round(overall_acc, 2),
            'Macro_AUC': round(macro_auc, 4),
            'Macro_AUC_95CI_Low': round(macro_ci[0], 4),
            'Macro_AUC_95CI_High': round(macro_ci[1], 4)
        })

    return pd.DataFrame(records), overall_acc, macro_auc, macro_ci


# ============================================================
# 2. 主流程：数据读取、同折切分、折内调参、导出纯数据 CSV
# ============================================================
def run_pca_svm():
    print(f"📦 正在加载原始数据: {DATA_FILE}")
    df = pd.read_csv(DATA_FILE)

    # 与 1D-CNN 保持完全一致的列名重命名与清洗，不改动 Cell_ID 原始类型以确保切分顺序完全一致
    df.rename(columns={
        df.columns[0]: 'Cell_Line',
        df.columns[1]: 'Label',
        df.columns[2]: 'Cell_ID'
    }, inplace=True)

    df = df.dropna(subset=['Label'])
    df['Label'] = df['Label'].astype(str).str.strip()

    le = LabelEncoder()
    df['Label_Idx'] = le.fit_transform(df['Label'])
    class_names = list(le.classes_)
    num_classes = len(class_names)
    print(f"✅ 标签映射: {dict(enumerate(class_names))}")

    # 挖除静默区 1800–2800 cm^-1（与 1D-CNN 完全一致）
    kept_cols = []
    for col in df.columns[3:]:
        try:
            wn = float(str(col).strip())
            if 1800 <= wn <= 2800:
                continue
            kept_cols.append(col)
        except ValueError:
            pass
    print(f"✅ 保留拉曼特征数: {len(kept_cols)}（已剔除 1800–2800 cm^-1 静默区）")

    # 分别运行每个细胞系
    for cell_line in TARGET_CELL_LINES:
        print(f"\n{'=' * 65}")
        print(f"🚀 开始运行 PCA-SVM 3折交叉验证: {cell_line}")
        print(f"{'=' * 65}")

        mask = df['Cell_Line'] == cell_line
        X_sub = df.loc[mask, kept_cols].values
        y_sub = df.loc[mask, 'Label_Idx'].values
        groups_sub = df.loc[mask, 'Cell_ID'].values

        # 外层 3 折切分：参数与 1D-CNN 完全一致，保证每一折测试细胞完全相同
        outer_cv = StratifiedGroupKFold(n_splits=N_SPLITS, shuffle=True, random_state=SEED)

        fold_summary_rows = []
        oof_cell_dfs = []
        train_cell_dfs = []
        class_metrics_list = []

        for fold_idx, (train_idx, val_idx) in enumerate(outer_cv.split(X_sub, y_sub, groups_sub), start=1):
            X_train, y_train, groups_train = X_sub[train_idx], y_sub[train_idx], groups_sub[train_idx]
            X_val, y_val, groups_val = X_sub[val_idx], y_sub[val_idx], groups_sub[val_idx]

            # --------------------------------------------------------
            # 核心防泄漏 Pipeline：标准化 + PCA(20) + RBF-SVM 均只在训练折拟合
            # --------------------------------------------------------
            pipe = Pipeline([
                ('scaler', StandardScaler()),
                ('pca', PCA(n_components=N_COMPONENTS, random_state=SEED)),
                ('svm', SVC(kernel='rbf', probability=True, random_state=SEED))
            ])

            # 内层细胞级 3 折交叉验证做网格搜索（避免内层切分发生同细胞泄漏）
            inner_cv = StratifiedGroupKFold(n_splits=3, shuffle=True, random_state=SEED)
            grid_search = GridSearchCV(
                estimator=pipe,
                param_grid=PARAM_GRID,
                cv=inner_cv,
                scoring='accuracy',
                refit=True,   # 找到最优超参数后，自动在整个外层训练折上重新拟合
                n_jobs=-1
            )
            grid_search.fit(X_train, y_train, groups=groups_train)
            best_model = grid_search.best_estimator_

            # 1) 提取该折训练集 PCA 前 20 主成分累计解释方差 (%)
            cum_var = float(best_model.named_steps['pca'].explained_variance_ratio_.sum() * 100)

            # 2) 评估外层训练集（细胞级聚合，用于 Train vs Val 对比）
            train_preds = best_model.predict(X_train)
            train_probs = best_model.predict_proba(X_train)
            train_cell_df = aggregate_to_cell_level(groups_train, y_train, train_preds, train_probs, num_classes)
            train_acc = accuracy_score(train_cell_df['True_Label'], train_cell_df['Pred_Label']) * 100
            train_cell_df.insert(0, 'Fold', fold_idx)
            train_cell_dfs.append(train_cell_df)

            # 3) 评估外层验证集（细胞级聚合）
            val_preds = best_model.predict(X_val)
            val_probs = best_model.predict_proba(X_val)
            val_cell_df = aggregate_to_cell_level(groups_val, y_val, val_preds, val_probs, num_classes)
            val_cell_df.insert(0, 'Fold', fold_idx)
            oof_cell_dfs.append(val_cell_df)

            fold_cls_df, val_acc, val_macro_auc, val_macro_ci = evaluate_cell_df(
                val_cell_df, class_names, scope_name=f'Fold_{fold_idx}',
                n_bootstraps=N_BOOTSTRAPS, seed=SEED
            )
            class_metrics_list.append(fold_cls_df)

            # 打印该折关键信息（方便与 1D-CNN 的 Fold 1 细胞数核对同折一致性）
            val_dist = val_cell_df['True_Label'].map(dict(enumerate(class_names))).value_counts().to_dict()
            print(
                f"  Fold {fold_idx} | Val细胞={len(val_cell_df)} {val_dist} | "
                f"Best={grid_search.best_params_} | PCA累计方差={cum_var:.2f}% | "
                f"Train Acc={train_acc:.2f}% | Val Acc={val_acc:.2f}% | Macro-AUC={val_macro_auc:.4f}"
            )

            fold_summary_rows.append({
                'Fold': f'Fold_{fold_idx}',
                'Best_C': grid_search.best_params_['svm__C'],
                'Best_Gamma': grid_search.best_params_['svm__gamma'],
                'PCA_CumVar (%)': round(cum_var, 2),
                'Train_Cells': len(train_cell_df),
                'Val_Cells': len(val_cell_df),
                'Train_Cell_Acc (%)': round(train_acc, 2),
                'Val_Cell_Acc (%)': round(val_acc, 2),
                'Val_Macro_AUC': round(val_macro_auc, 4),
                'Val_Macro_AUC_95CI': f"{val_macro_ci[0]:.4f}–{val_macro_ci[1]:.4f}"
            })

        # ------------------------------------------------------------
        # 3. 计算 3 折 Mean ± SD 与 Pooled OOF（三折拼接）总体指标
        # ------------------------------------------------------------
        df_folds = pd.DataFrame(fold_summary_rows)

        # 使用样本标准差 (ddof=1)
        mean_var, sd_var = df_folds['PCA_CumVar (%)'].mean(), df_folds['PCA_CumVar (%)'].std(ddof=1)
        mean_tr, sd_tr = df_folds['Train_Cell_Acc (%)'].mean(), df_folds['Train_Cell_Acc (%)'].std(ddof=1)
        mean_va, sd_va = df_folds['Val_Cell_Acc (%)'].mean(), df_folds['Val_Cell_Acc (%)'].std(ddof=1)
        mean_auc, sd_auc = df_folds['Val_Macro_AUC'].mean(), df_folds['Val_Macro_AUC'].std(ddof=1)

        # 合并三折所有验证集细胞 -> Pooled OOF
        oof_all_df = pd.concat(oof_cell_dfs, ignore_index=True)
        oof_cls_df, oof_acc, oof_macro_auc, oof_macro_ci = evaluate_cell_df(
            oof_all_df, class_names, scope_name='Pooled_OOF',
            n_bootstraps=N_BOOTSTRAPS, seed=SEED
        )
        class_metrics_list.append(oof_cls_df)

        # 将 Mean ± SD 和 Pooled OOF 追加到汇总表末尾
        summary_extra = pd.DataFrame([
            {
                'Fold': 'Mean_SD (3-Fold)',
                'Best_C': '-',
                'Best_Gamma': '-',
                'PCA_CumVar (%)': f"{mean_var:.2f} ± {sd_var:.2f}",
                'Train_Cells': '-',
                'Val_Cells': '-',
                'Train_Cell_Acc (%)': f"{mean_tr:.2f} ± {sd_tr:.2f}",
                'Val_Cell_Acc (%)': f"{mean_va:.2f} ± {sd_va:.2f}",
                'Val_Macro_AUC': f"{mean_auc:.4f} ± {sd_auc:.4f}",
                'Val_Macro_AUC_95CI': '-'
            },
            {
                'Fold': 'Pooled_OOF',
                'Best_C': '-',
                'Best_Gamma': '-',
                'PCA_CumVar (%)': '-',
                'Train_Cells': '-',
                'Val_Cells': len(oof_all_df),
                'Train_Cell_Acc (%)': '-',
                'Val_Cell_Acc (%)': round(oof_acc, 2),
                'Val_Macro_AUC': round(oof_macro_auc, 4),
                'Val_Macro_AUC_95CI': f"{oof_macro_ci[0]:.4f}–{oof_macro_ci[1]:.4f}"
            }
        ])
        df_summary_out = pd.concat([df_folds, summary_extra], ignore_index=True)

        # 整理 Pooled OOF 细胞明细表（供下一步单独脚本做 McNemar 检验）
        oof_detail_out = pd.DataFrame({
            'Fold': oof_all_df['Fold'],
            'Cell_ID': oof_all_df['Cell_ID'],
            'True_Class': le.inverse_transform(oof_all_df['True_Label']),
            'Pred_Class': le.inverse_transform(oof_all_df['Pred_Label']),
            'Is_Correct': oof_all_df['True_Label'] == oof_all_df['Pred_Label']
        })
        for i, cname in enumerate(class_names):
            oof_detail_out[f'Prob_{cname}'] = oof_all_df[f'Prob_{i}'].round(6)

        # ------------------------------------------------------------
        # 4. 导出 3 份纯数据 CSV（无图表绘制）
        # ------------------------------------------------------------
        f_summary = f'Data_PCA_SVM_CV_Summary_{cell_line}.csv'
        f_class = f'Data_PCA_SVM_Class_Metrics_{cell_line}.csv'
        f_oof = f'Data_PCA_SVM_OOF_Cell_Predictions_{cell_line}.csv'

        df_summary_out.to_csv(f_summary, index=False, encoding='utf-8-sig')
        pd.concat(class_metrics_list, ignore_index=True).to_csv(f_class, index=False, encoding='utf-8-sig')
        oof_detail_out.to_csv(f_oof, index=False, encoding='utf-8-sig')
        # 👈 新增：整理并导出 3 折训练集细胞明细
        train_all_df = pd.concat(train_cell_dfs, ignore_index=True)
        train_detail_out = pd.DataFrame({
            'Fold': train_all_df['Fold'],
            'Cell_ID': train_all_df['Cell_ID'],
            'True_Class': le.inverse_transform(train_all_df['True_Label']),
            'Pred_Class': le.inverse_transform(train_all_df['Pred_Label']),
            'Is_Correct': train_all_df['True_Label'] == train_all_df['Pred_Label']
        })
        for i, cname in enumerate(class_names):
            train_detail_out[f'Prob_{cname}'] = train_all_df[f'Prob_{i}'].round(6)

        f_train_detail = f'Data_PCA_SVM_Train_Cell_Predictions_{cell_line}.csv'
        train_detail_out.to_csv(f_train_detail, index=False, encoding='utf-8-sig')
        print(f"   4) {f_train_detail}  （训练集细胞错题本）")

        print(f"\n📊 {cell_line} 3折汇总:")
        print(f"   PCA(20) 累计解释方差 : {mean_var:.2f} ± {sd_var:.2f}%")
        print(f"   Train 细胞准确率     : {mean_tr:.2f} ± {sd_tr:.2f}%")
        print(f"   Val   细胞准确率     : {mean_va:.2f} ± {sd_va:.2f}%")
        print(f"   Pooled OOF 总体准确率: {oof_acc:.2f}% ({int(oof_detail_out['Is_Correct'].sum())}/{len(oof_detail_out)})")
        print(f"   Pooled OOF Macro-AUC : {oof_macro_auc:.4f} (95% CI: {oof_macro_ci[0]:.4f}–{oof_macro_ci[1]:.4f})")
        print(f"💾 已导出数据文件:\n   1) {f_summary}\n   2) {f_class}\n   3) {f_oof}")


if __name__ == '__main__':
    run_pca_svm()