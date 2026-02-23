# TOPSIS-Based Ranking of Pretrained Models for Text Classification

## Roll Number: 102317217

This project evaluates five HuggingFace pretrained transformer models for binary text classification and ranks them using the TOPSIS (Technique for Order Preference by Similarity to Ideal Solution) method.

---

## Models Compared

1. DistilBERT  
2. MiniLM  
3. TinyBERT  
4. ALBERT  
5. BERT  

---

## Evaluation Metrics

The models were evaluated on:

- Accuracy (Benefit)
- Precision (Benefit)
- Recall (Benefit)
- F1 Score (Benefit)
- Inference Time (Cost)

Inference time is treated as a cost criterion in TOPSIS.

---

## Workflow Diagram

![Workflow](workflow.png)

---

## Accuracy Comparison

![Accuracy Plot](accuracy_plot.png)

---

## TOPSIS Ranking Scores

![TOPSIS Score Plot](topsis_score_plot.png)

---

## Best Performing Model

The best model according to TOPSIS ranking is:

**👉 (Check topsis_results.csv — Rank 1 model)**

This model achieved the highest overall performance considering all criteria.

---

## Methodology

1. Load binary text dataset (20 Newsgroups)
2. Evaluate 5 pretrained transformer models
3. Compute performance metrics
4. Construct comparison table
5. Apply TOPSIS algorithm
6. Rank models based on closeness coefficient

---

## How to Run

```
pip install -r requirements.txt
python topsis_text_classification.py
```

---

## Output Files

- model_comparison.csv  
- topsis_results.csv  
- accuracy_plot.png  
- topsis_score_plot.png  
- workflow.png  

---

## Conclusion

This project demonstrates multi-criteria decision-making using TOPSIS for selecting the best transformer model for text classification tasks.