import numpy as np
import pandas as pd
import torch
import time
from sklearn.datasets import fetch_20newsgroups
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from transformers import pipeline
import matplotlib.pyplot as plt
import seaborn as sns

# ----------------------------
# 1. Load Dataset
# ----------------------------
categories = ['rec.sport.hockey', 'sci.space']
dataset = fetch_20newsgroups(subset='train', categories=categories)

X = dataset.data[:50]   # reduced samples
y = dataset.target[:50]

print("Dataset Loaded Successfully")

# ----------------------------
# 2. Define 5 Smaller Models
# ----------------------------
models = {
    "DistilBERT": "distilbert-base-uncased-finetuned-sst-2-english",
    "MiniLM": "microsoft/MiniLM-L12-H384-uncased",
    "TinyBERT": "huawei-noah/TinyBERT_General_4L_312D",
    "ALBERT": "albert-base-v2",
    "BERT": "bert-base-uncased"
}

results = []

device = 0 if torch.cuda.is_available() else -1

# ----------------------------
# 3. Evaluate Each Model
# ----------------------------
for model_name, model_id in models.items():
    print(f"\nDownloading/Loading {model_name}...")
    
    classifier = pipeline("text-classification", model=model_id, device=device)
    
    print(f"Evaluating {model_name}...")
    
    start_time = time.time()
    predictions = []

    for text in X:
        try:
            result = classifier(text[:256])[0]['label']
            if "POSITIVE" in result.upper():
                predictions.append(1)
            else:
                predictions.append(0)
        except:
            predictions.append(0)

    end_time = time.time()

    accuracy = accuracy_score(y, predictions)
    precision = precision_score(y, predictions, zero_division=0)
    recall = recall_score(y, predictions, zero_division=0)
    f1 = f1_score(y, predictions, zero_division=0)
    inference_time = end_time - start_time

    results.append([
        model_name,
        accuracy,
        precision,
        recall,
        f1,
        inference_time
    ])

# ----------------------------
# 4. Create Comparison Table
# ----------------------------
df = pd.DataFrame(results, columns=[
    "Model", "Accuracy", "Precision", "Recall", "F1 Score", "Inference Time"
])

print("\nModel Comparison Table:")
print(df)

df.to_csv("model_comparison.csv", index=False)

print("\nResults saved to model_comparison.csv")

# ----------------------------
# 5. Apply TOPSIS
# ----------------------------

def topsis(data, weights, impacts):
    # Step 1: Normalize
    norm = data / np.sqrt((data**2).sum(axis=0))
    
    # Step 2: Multiply by weights
    weighted = norm * weights
    
    # Step 3: Determine ideal best and worst
    ideal_best = []
    ideal_worst = []
    
    for i in range(len(impacts)):
        if impacts[i] == '+':
            ideal_best.append(weighted[:, i].max())
            ideal_worst.append(weighted[:, i].min())
        else:
            ideal_best.append(weighted[:, i].min())
            ideal_worst.append(weighted[:, i].max())
    
    ideal_best = np.array(ideal_best)
    ideal_worst = np.array(ideal_worst)
    
    # Step 4: Distance from ideal best and worst
    distance_best = np.sqrt(((weighted - ideal_best)**2).sum(axis=1))
    distance_worst = np.sqrt(((weighted - ideal_worst)**2).sum(axis=1))
    
    # Step 5: Performance score
    score = distance_worst / (distance_best + distance_worst)
    
    return score


# Extract numeric values
data = df.iloc[:, 1:].values

# Equal weights for all criteria
weights = np.array([1, 1, 1, 1, 1])

# Impacts: + for benefit, - for cost
impacts = ['+', '+', '+', '+', '-']

scores = topsis(data, weights, impacts)

df["TOPSIS Score"] = scores
df["Rank"] = df["TOPSIS Score"].rank(ascending=False)

df = df.sort_values(by="Rank")

print("\nTOPSIS Ranking:")
print(df)

df.to_csv("topsis_results.csv", index=False)

print("\nTOPSIS results saved to topsis_results.csv")

# ----------------------------
# 6. Generate Graphs
# ----------------------------

# Bar plot for Accuracy
plt.figure(figsize=(8,5))
sns.barplot(x="Model", y="Accuracy", data=df)
plt.title("Model Accuracy Comparison")
plt.xticks(rotation=45)
plt.tight_layout()
plt.savefig("accuracy_plot.png")
plt.close()

# Bar plot for TOPSIS Score
plt.figure(figsize=(8,5))
sns.barplot(x="Model", y="TOPSIS Score", data=df)
plt.title("TOPSIS Ranking Score")
plt.xticks(rotation=45)
plt.tight_layout()
plt.savefig("topsis_score_plot.png")
plt.close()

print("Graphs saved as accuracy_plot.png and topsis_score_plot.png")

# ----------------------------
# 7. Create Workflow Diagram
# ----------------------------

plt.figure(figsize=(10,6))

steps = [
    "Load Dataset",
    "Load 5 HF Models",
    "Evaluate Models",
    "Generate Metrics",
    "Apply TOPSIS",
    "Rank Models"
]

for i, step in enumerate(steps):
    plt.text(0.5, 0.9 - i*0.12, step, 
             ha='center', 
             bbox=dict(boxstyle="round", facecolor="lightblue"))

plt.axis('off')
plt.title("Project Workflow Diagram")
plt.savefig("workflow.png")
plt.close()

print("Workflow diagram saved as workflow.png")