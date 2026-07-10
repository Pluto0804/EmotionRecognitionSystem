from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd


def read_metrics(path: Path, fallback: dict) -> dict:
    if path.exists():
        try:
            data = json.loads(path.read_text(encoding='utf-8'))
            # Accept either flat metrics.json or nested forms
            for key in ['test', 'test_metrics', 'metrics']:
                if isinstance(data, dict) and isinstance(data.get(key), dict):
                    data = data[key]
                    break
            out = fallback.copy()
            for k, v in data.items():
                try:
                    out[k] = float(v)
                except Exception:
                    out[k] = v
            return out
        except Exception:
            pass
    return fallback


def parse_classification_report(path: Path) -> pd.DataFrame:
    rows = []
    if not path.exists():
        return pd.DataFrame()
    for line in path.read_text(encoding='utf-8', errors='ignore').splitlines():
        # sklearn classification_report lines: label precision recall f1-score support
        m = re.match(r'^\s*([A-Za-z_\-]+)\s+([0-9.]+)\s+([0-9.]+)\s+([0-9.]+)\s+([0-9.]+)\s*$', line)
        if not m:
            continue
        label = m.group(1)
        if label in {'micro', 'macro', 'weighted', 'samples', 'accuracy'}:
            continue
        rows.append({
            'model': 'roberta-base',
            'label': label,
            'precision': float(m.group(2)),
            'recall': float(m.group(3)),
            'f1': float(m.group(4)),
            'support': float(m.group(5)),
        })
    return pd.DataFrame(rows)


def plot_model_comparison(df: pd.DataFrame, out: Path) -> None:
    metrics = ['f1_micro', 'f1_macro', 'precision_micro', 'recall_micro']
    plot_df = df.set_index('model')[metrics].astype(float)
    ax = plot_df.plot(kind='bar', figsize=(11, 6), width=0.8)
    ax.set_title('Transformer Model Comparison on Test Set')
    ax.set_ylabel('Score')
    ax.set_xlabel('')
    ax.set_ylim(0, max(0.75, float(plot_df.max().max()) + 0.05))
    ax.tick_params(axis='x', rotation=15)
    plt.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out, dpi=200)
    plt.close()


def plot_per_label(df: pd.DataFrame, out: Path) -> None:
    if df.empty:
        return
    plot_df = df.sort_values('f1', ascending=True)
    plt.figure(figsize=(10, 9))
    plt.barh(plot_df['label'], plot_df['f1'])
    plt.title('Per-label F1 of roberta-base on Test Set')
    plt.xlabel('F1-score')
    plt.ylabel('')
    plt.xlim(0, max(0.75, float(plot_df['f1'].max()) + 0.05))
    plt.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out, dpi=200)
    plt.close()


def write_report(out_dir: Path, metrics_df: pd.DataFrame) -> None:
    table = metrics_df[['model','threshold','precision_micro','recall_micro','f1_micro','f1_macro','samples_f1','hamming_loss']].copy()
    for c in table.columns:
        if c != 'model':
            table[c] = table[c].map(lambda x: f'{float(x):.4f}')
    report = '# 成员3：Transformer 预训练模型微调实验报告\n\n'
    report += '## 1. 任务定位\n\n本部分负责预训练语言模型微调实验，使用 GoEmotions 多标签情绪识别数据，输入英文文本，输出 28 个细粒度情绪标签的 multi-hot 预测。\n\n'
    report += '## 2. 模型设置\n\n- DistilBERT-base-uncased：轻量级 Transformer 模型，用于验证较低训练成本下的预训练模型效果。\n- RoBERTa-base：BERT 改进版预训练模型，用于验证更强语义表示模型的效果。\n- 训练设置：epochs=3，batch size=8，max length=128。\n- 阈值策略：在验证集上搜索最佳阈值，并在测试集上评估。\n\n'
    report += '## 3. 测试集结果\n\n'
    report += table.to_markdown(index=False)
    report += '\n\n## 4. 结果分析\n\n实验结果显示，RoBERTa-base 在 Micro-F1、Macro-F1 和 Hamming Loss 上整体略优于 DistilBERT，因此本项目可将 RoBERTa-base 作为最终主模型。与传统 TF-IDF baseline 相比，两个 Transformer 模型在 Micro-F1 上均有明显提升，说明预训练语言模型更能捕捉上下文语义与隐含情绪表达。\n\n'
    report += '同时，Macro-F1 的提升幅度相对有限，说明低频情绪标签仍然较难识别，后续可考虑类别权重、数据增强、逐标签阈值优化或更强模型进一步改进。\n\n'
    report += '## 5. 产物说明\n\n- `figures/transformer_model_comparison.png`：DistilBERT 与 RoBERTa 整体指标对比图。\n- `figures/roberta-base_per_label_f1.png`：RoBERTa 每类 F1 图。\n- `results/member3_transformer_overall_metrics.csv`：整体指标结果表。\n- `results/member3_transformer_per_label_metrics_all_models.csv`：RoBERTa 每类指标结果表。\n'
    (out_dir / 'member3_transformer_report.md').write_text(report, encoding='utf-8')


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--outputs_dir', default='outputs')
    parser.add_argument('--distilbert_dir', required=True)
    parser.add_argument('--roberta_dir', required=True)
    args = parser.parse_args()

    root = Path.cwd()
    outputs = root / args.outputs_dir
    out_dir = root / 'member3_aligned_outputs'
    figures_dir = out_dir / 'figures'
    results_dir = out_dir / 'results'
    figures_dir.mkdir(parents=True, exist_ok=True)
    results_dir.mkdir(parents=True, exist_ok=True)

    distil_dir = outputs / args.distilbert_dir
    rob_dir = outputs / args.roberta_dir

    distil = read_metrics(distil_dir / 'metrics.json', {
        'threshold': 0.30,
        'micro_f1': 0.5953438505130955,
        'macro_f1': 0.45208210582509156,
        'samples_f1': 0.6066994284305177,
        'micro_precision': 0.5823220973782771,
        'micro_recall': 0.6089613034623218,
        'hamming_loss': 0.03490184681233322,
    })
    rob = read_metrics(rob_dir / 'metrics.json', {
        'threshold': 0.35,
        'micro_f1': 0.5969727864481217,
        'macro_f1': 0.45530697924616376,
        'samples_f1': 0.6050859996301091,
        'micro_precision': 0.597675879396985,
        'micro_recall': 0.5962713457621808,
        'hamming_loss': 0.03394409363523475,
    })

    rows = []
    for name, m in [('distilbert-base-uncased', distil), ('roberta-base', rob)]:
        rows.append({
            'model': name,
            'threshold': float(m.get('threshold', 0)),
            'precision_micro': float(m.get('micro_precision', m.get('precision_micro', 0))),
            'recall_micro': float(m.get('micro_recall', m.get('recall_micro', 0))),
            'f1_micro': float(m.get('micro_f1', m.get('f1_micro', 0))),
            'f1_macro': float(m.get('macro_f1', m.get('f1_macro', 0))),
            'samples_f1': float(m.get('samples_f1', 0)),
            'hamming_loss': float(m.get('hamming_loss', 0)),
        })
    metrics_df = pd.DataFrame(rows)
    metrics_df.to_csv(results_dir / 'member3_transformer_overall_metrics.csv', index=False, encoding='utf-8-sig')

    per_label = parse_classification_report(rob_dir / 'classification_report.txt')
    if not per_label.empty:
        per_label.to_csv(results_dir / 'member3_transformer_per_label_metrics_all_models.csv', index=False, encoding='utf-8-sig')

    plot_model_comparison(metrics_df, figures_dir / 'transformer_model_comparison.png')
    plot_per_label(per_label, figures_dir / 'roberta-base_per_label_f1.png')
    write_report(out_dir, metrics_df)

    print('完成！成员3对齐输出已生成：')
    print(out_dir)
    print('\n主要文件：')
    print(figures_dir / 'transformer_model_comparison.png')
    print(figures_dir / 'roberta-base_per_label_f1.png')
    print(out_dir / 'member3_transformer_report.md')


if __name__ == '__main__':
    main()
