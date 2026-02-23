# TOPSIS-Based Model Ranking for Text Classification

## Roll Number: 102317217

This project compares 5 HuggingFace pretrained models for text classification using multiple performance metrics and ranks them using the TOPSIS method.

## Models Compared
1. DistilBERT
2. MiniLM
3. TinyBERT
4. ALBERT
5. BERT

## Evaluation Metrics
- Accuracy
- Precision
- Recall
- F1 Score
- Inference Time

Inference Time is treated as a cost criterion in TOPSIS.

## Methodology
1. Load dataset (20 Newsgroups - binary classification)
2. Evaluate all 5 models
3. Create comparison table
4. Apply TOPSIS
5. Rank models based on TOPSIS score

## Output Files
- model_comparison.csv
- topsis_results.csv

## How to Run
"pip install -r requirements.txt"
"python topsis_text_classification.py"