import sys
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix

CLASSES = ['apple', 'cucumber', 'orange', 'potato', 'tomato']

if len(sys.argv) < 2:
    print("Usage: python recompute_metrics.py predictions/resnet18_ft_seed2024.csv")
    sys.exit(1)

df = pd.read_csv(sys.argv[1])
acc = accuracy_score(df['true_label'], df['pred_label'])
macro_f1 = f1_score(df['true_label'], df['pred_label'], average='macro')
cm = confusion_matrix(df['true_label'], df['pred_label'], labels=CLASSES)

print(f"File: {sys.argv[1]} | Samples: {len(df)}")
print(f"Accuracy: {acc:.4f} | Macro-F1: {macro_f1:.4f}")
print("Confusion Matrix (rows=true, cols=pred):")
print(pd.DataFrame(cm, index=CLASSES, columns=CLASSES))
