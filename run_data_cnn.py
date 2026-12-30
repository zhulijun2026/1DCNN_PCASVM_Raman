import pandas as pd
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import confusion_matrix, accuracy_score
from sklearn.manifold import TSNE
import scipy.stats as stats
import random
import warnings

warnings.filterwarnings('ignore')

# ==========================================
# 0. 核心控制台（跑 U87 改为 'internal_U87'，跑 LN229 改为 'internal_LN229'）
# ==========================================
MODE = 'internal_LN229'
EPOCHS = 20
BATCH_SIZE = 64
LEARNING_RATE = 0.001

SEED = 42
def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True

set_seed(SEED)

# ==========================================
# 1. 数据加载与静默区过滤
# ==========================================
print("📦 正在加载原始数据...")
df = pd.read_csv('raman_data.csv')

df.rename(columns={df.columns[0]: 'Cell_Line',
                   df.columns[1]: 'Label',
                   df.columns[2]: 'Cell_ID'}, inplace=True)

df = df.dropna(subset=['Label'])
df['Label'] = df['Label'].astype(str).str.strip()

le = LabelEncoder()
df['Label_Idx'] = le.fit_transform(df['Label'])
num_classes = len(le.classes_)

print("\n✂️ 正在执行智能过滤（挖除静默区 + 清洗表头）...")
kept_cols = []
plot_wavenumbers = []
removed_count = 0

for col in df.columns[3:]:
    try:
        wn = float(str(col).strip())
        if 1800 <= wn <= 2800:
            removed_count += 1
            continue
        kept_cols.append(col)
        plot_wavenumbers.append(wn)
    except ValueError:
        pass

print(f"🔪 剔除了 {removed_count} 个静默区噪音。")
print(f"✅ 成功锁定 {len(kept_cols)} 个纯净特征点！波数范围：{min(plot_wavenumbers):.1f} - {max(plot_wavenumbers):.1f}")

X_raw = df[kept_cols].values
y = df['Label_Idx'].values
groups = df['Cell_ID'].values
cell_lines = df['Cell_Line'].values
wn_arr = np.array(plot_wavenumbers, dtype=float)

# ==========================================
# 2. 策略切分（保留全部 3 折）
# ==========================================
print(f"\n🚦 当前实验模式: {MODE.upper()}")

if MODE == 'mixed' or MODE.startswith('internal'):
    if MODE == 'internal_U87':
        mask = df['Cell_Line'] == 'U87'
        X_raw, y, groups = X_raw[mask], y[mask], groups[mask]
    elif MODE == 'internal_LN229':
        mask = df['Cell_Line'] == 'LN229'
        X_raw, y, groups = X_raw[mask], y[mask], groups[mask]
    elif MODE == 'internal':
        mask = df['Cell_Line'] == 'U87'
        X_raw, y, groups = X_raw[mask], y[mask], groups[mask]

    sgkf = StratifiedGroupKFold(n_splits=3, shuffle=True, random_state=42)
    splits = list(sgkf.split(X_raw, y, groups))

elif MODE == 'cross':
    train_idx = np.where(cell_lines == 'U87')[0]
    test_idx = np.where(cell_lines == 'LN229')[0]
    splits = [(train_idx, test_idx)]


# ==========================================
# 3. 1D-CNN 模型与波段遮蔽重要性函数
# ==========================================
class RamanDataset(Dataset):
    def __init__(self, X, y):
        self.X = torch.FloatTensor(X).unsqueeze(1)
        self.y = torch.LongTensor(y)

    def __len__(self): return len(self.X)
    def __getitem__(self, idx): return self.X[idx], self.y[idx]


class RamanCNN(nn.Module):
    def __init__(self, num_features, num_classes):
        super(RamanCNN, self).__init__()
        self.features = nn.Sequential(
            nn.Conv1d(1, 16, kernel_size=15, stride=3, padding=7), nn.BatchNorm1d(16), nn.ReLU(), nn.MaxPool1d(2),
            nn.Conv1d(16, 32, kernel_size=9, stride=2, padding=4), nn.BatchNorm1d(32), nn.ReLU(), nn.MaxPool1d(2),
            nn.Conv1d(32, 64, kernel_size=5, stride=2, padding=2), nn.BatchNorm1d(64), nn.ReLU(),
            nn.AdaptiveAvgPool1d(1)
        )
        self.classifier = nn.Sequential(nn.Linear(64, 32), nn.ReLU(), nn.Dropout(0.3), nn.Linear(32, num_classes))

    def forward(self, x):
        x = self.features(x).view(x.size(0), -1)
        return self.classifier(x)

    def extract_features(self, x):
        x = self.features(x).view(x.size(0), -1)
        return self.classifier[0](x)


# 【核心修改】
def compute_band_occlusion(model, X_np, y_np, wn_array, device, half_width=10.0, step=2, batch_size=256):
    model.eval()
    n_samples, n_features = X_np.shape
    y_tensor = torch.LongTensor(y_np)

    def get_logits(arr):
        outs = []
        with torch.no_grad():
            for start in range(0, len(arr), batch_size):
                xb = torch.FloatTensor(arr[start:start + batch_size]).unsqueeze(1).to(device)
                outs.append(model(xb).cpu())
        return torch.cat(outs, dim=0)

    logits_ref = get_logits(X_np)
    loss_ref = nn.functional.cross_entropy(logits_ref, y_tensor, reduction='none').numpy()
    probs_ref = torch.softmax(logits_ref, dim=1).numpy()
    p_true_ref = probs_ref[np.arange(n_samples), y_np]

    region_id = (wn_array > 2000).astype(int)  # 区分指纹区与高波数区，避免跨断轴遮蔽
    delta_loss_mat = np.zeros((n_samples, n_features), dtype=np.float32)
    delta_prob_mat = np.zeros((n_samples, n_features), dtype=np.float32)

    for reg in np.unique(region_id):
        reg_indices = np.where(region_id == reg)[0]
        eval_pos = list(range(0, len(reg_indices), step))
        if eval_pos[-1] != len(reg_indices) - 1:
            eval_pos.append(len(reg_indices) - 1)
        eval_indices = reg_indices[eval_pos]

        sub_dloss = np.zeros((n_samples, len(eval_indices)), dtype=np.float32)
        sub_dprob = np.zeros((n_samples, len(eval_indices)), dtype=np.float32)

        for j, idx_center in enumerate(eval_indices):
            w_center = wn_array[idx_center]
            in_band = (np.abs(wn_array - w_center) <= half_width) & (region_id == reg)
            X_masked = X_np.copy()
            X_masked[:, in_band] = 0.0  # 标准化后的 0 等价于训练集平均强度
            logits_m = get_logits(X_masked)
            loss_m = nn.functional.cross_entropy(logits_m, y_tensor, reduction='none').numpy()
            probs_m = torch.softmax(logits_m, dim=1).numpy()
            p_true_m = probs_m[np.arange(n_samples), y_np]

            sub_dloss[:, j] = loss_m - loss_ref        # 遮蔽后损失增加越多，波段越重要
            sub_dprob[:, j] = p_true_ref - p_true_m    # 遮蔽后正确类置信度下降越多，波段越重要

        for s in range(n_samples):
            delta_loss_mat[s, reg_indices] = np.interp(reg_indices, eval_indices, sub_dloss[s])
            delta_prob_mat[s, reg_indices] = np.interp(reg_indices, eval_indices, sub_dprob[s])

    return delta_loss_mat, delta_prob_mat


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ==========================================
# 4 & 5. 3 折循环训练、验证与波段重要性提取
# ==========================================
all_groups_test, all_y_test, all_preds, all_probs = [], [], [], []
all_features, tsne_y_test = [], None
all_dloss, all_dprob, all_labels_for_occlusion = [], [], []

print("🚀 开始深度学习 3 折交叉验证训练...")
for fold_idx, (train_idx, test_idx) in enumerate(splits, 1):
    set_seed(SEED)

    X_train_raw, y_train, groups_train = X_raw[train_idx], y[train_idx], groups[train_idx]
    X_test_raw, y_test, groups_test = X_raw[test_idx], y[test_idx], groups[test_idx]

    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train_raw)
    X_test = scaler.transform(X_test_raw)

    print(f"\n----- Fold {fold_idx} -----")
    train_loader = DataLoader(RamanDataset(X_train, y_train), batch_size=BATCH_SIZE, shuffle=True)
    test_loader = DataLoader(RamanDataset(X_test, y_test), batch_size=BATCH_SIZE, shuffle=False)

    model = RamanCNN(num_features=X_train.shape[1], num_classes=num_classes).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)

    for epoch in range(EPOCHS):
        model.train()
        for inputs, labels in train_loader:
            inputs, labels = inputs.to(device), labels.to(device)
            optimizer.zero_grad()
            loss = criterion(model(inputs), labels)
            loss.backward()
            optimizer.step()

    model.eval()
    fold_preds, fold_probs, fold_features = [], [], []
    with torch.no_grad():
        for inputs, labels in test_loader:
            inputs = inputs.to(device)
            outputs = model(inputs)
            probs = torch.softmax(outputs, dim=1).cpu().numpy()
            features = model.extract_features(inputs).cpu().numpy()
            fold_preds.extend(np.argmax(probs, axis=1))
            fold_probs.extend(probs)
            fold_features.extend(features)

    all_groups_test.extend(groups_test)
    all_y_test.extend(y_test)
    all_preds.extend(fold_preds)
    all_probs.extend(fold_probs)

    if fold_idx == 1:
        all_features = fold_features
        tsne_y_test = y_test

    print(f"🔎 正在计算 Fold {fold_idx} 的波段遮蔽重要性（20 cm⁻¹ 窗口）...")
    dloss, dprob = compute_band_occlusion(model, X_test, y_test, wn_arr, device, half_width=10.0, step=2)
    all_dloss.append(dloss)
    all_dprob.append(dprob)
    all_labels_for_occlusion.extend(y_test)

results_df = pd.DataFrame({'Cell_ID': all_groups_test, 'True_Label': all_y_test, 'Pred_Label': all_preds})
for i in range(num_classes): results_df[f'Prob_{i}'] = [p[i] for p in all_probs]

cell_voting = results_df.groupby('Cell_ID').agg({
    'True_Label': 'first',
    'Pred_Label': lambda x: x.mode()[0],
    **{f'Prob_{i}': 'mean' for i in range(num_classes)}
}).reset_index()

final_acc = accuracy_score(cell_voting['True_Label'], cell_voting['Pred_Label'])
print(f"\n🎉 细胞级多数投票最终准确率: {final_acc * 100:.2f}%")

# 导出模型性能表与细胞预测明细（与之前一致）
cm_auto = confusion_matrix(cell_voting['True_Label'], cell_voting['Pred_Label'], labels=range(num_classes))
metrics_data = {'Resistance Level': [], 'Sensitivity (%)': [], 'Specificity (%)': []}
for i, class_name in enumerate(le.classes_):
    TP = cm_auto[i, i]
    FN = np.sum(cm_auto[i, :]) - TP
    FP = np.sum(cm_auto[:, i]) - TP
    TN = np.sum(cm_auto) - TP - FP - FN
    metrics_data['Resistance Level'].append(class_name)
    metrics_data['Sensitivity (%)'].append(round((TP / (TP + FN) * 100) if (TP + FN) > 0 else 0, 2))
    metrics_data['Specificity (%)'].append(round((TN / (TN + FP) * 100) if (TN + FP) > 0 else 0, 2))
metrics_data['Resistance Level'].append('Overall Accuracy')
metrics_data['Sensitivity (%)'].append(round(final_acc * 100, 2))
metrics_data['Specificity (%)'].append('-')
pd.DataFrame(metrics_data).to_csv(f'Table_Model_Performance_{MODE}.csv', index=False, encoding='utf-8-sig')

cell_voting['True_Class'] = le.inverse_transform(cell_voting['True_Label'])
cell_voting['Pred_Class'] = le.inverse_transform(cell_voting['Pred_Label'])
detail_cols = ['Cell_ID', 'True_Class', 'Pred_Class'] + [f'Prob_{i}' for i in range(num_classes)]
cell_detail_df = cell_voting[detail_cols]
cell_detail_df['Is_Correct'] = cell_detail_df['True_Class'] == cell_detail_df['Pred_Class']
cell_detail_df.to_csv(f'Table_Cell_Predictions_Detail_{MODE}.csv', index=False, encoding='utf-8-sig')

# 导出 t-SNE
tsne = TSNE(n_components=2, random_state=42, perplexity=min(30, len(all_features) - 1))
features_2d = tsne.fit_transform(np.array(all_features))
pd.DataFrame({
    'Dim1': features_2d[:, 0], 'Dim2': features_2d[:, 1],
    'True_Label_Idx': tsne_y_test, 'True_Class': le.inverse_transform(tsne_y_test)
}).to_csv(f'PlotData_tSNE_{MODE}.csv', index=False, encoding='utf-8-sig')

# ==========================================
# 7. 汇总 3 折波段遮蔽重要性并导出 CSV
# ==========================================
print("\n🔍 正在汇总 3 折波段遮蔽特征重要性...")
all_dloss = np.concatenate(all_dloss, axis=0)
all_dprob = np.concatenate(all_dprob, axis=0)
all_labels_for_occlusion = np.array(all_labels_for_occlusion)

occlusion_data_dict = {'Wavenumber': kept_cols}

res_mapping = {'Sensitive': 0, 'Low': 1, 'High': 2}
res_scores = np.array([res_mapping.get(le.inverse_transform([lbl])[0], 0) for lbl in y])
occlusion_data_dict['Correlation_r (-1 to 1)'] = [stats.pearsonr(X_raw[:, idx], res_scores)[0] for idx in range(X_raw.shape[1])]

# 全局模型重要性（基于全样本平均 Loss 增量）
global_imp = np.maximum(np.mean(all_dloss, axis=0), 0)
if global_imp.max() > 0:
    global_imp = global_imp / global_imp.max()
occlusion_data_dict['Global_Importance'] = global_imp

# 各类别重要性（采用三类统一的全局最大值缩放，杜绝放大弱信号组底噪）
raw_class_imp = {}
global_class_max = 0.0
for i, class_name in enumerate(le.classes_):
    idx = np.where(all_labels_for_occlusion == i)[0]
    if len(idx) > 0:
        mean_dp = np.maximum(np.mean(all_dprob[idx], axis=0), 0)
        raw_class_imp[class_name] = mean_dp
        global_class_max = max(global_class_max, float(mean_dp.max()))
        print(f"   📌 {class_name} 最大遮蔽概率下降 ΔP = {mean_dp.max():.4f}")

for class_name, mean_dp in raw_class_imp.items():
    occlusion_data_dict[f'{class_name}_DeltaProb_Raw'] = mean_dp
    occlusion_data_dict[f'{class_name}_Occlusion_Importance'] = (mean_dp / global_class_max) if global_class_max > 0 else mean_dp

occlusion_csv_name = f'Table_Band_Occlusion_{MODE}.csv'
pd.DataFrame(occlusion_data_dict).to_csv(occlusion_csv_name, index=False, encoding='utf-8-sig')
print(f"✅ 波段特征重要性已导出：{occlusion_csv_name}")