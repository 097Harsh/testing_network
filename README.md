# Network Intrusion Detection System using NSL-KDD

## Project Structure

```
Network-Intrusion-Detection/
│
├── data/
│   ├── KDDTrain+.txt
│   └── KDDTest+.txt
│
├── models/
│   └── random_forest_model.pkl
│
├── Network_Intrusion_Detection.ipynb
├── train.py
├── predict.py
├── requirements.txt
└── README.md
```

## Installation

```bash
pip install -r requirements.txt
```

## Dataset

Download the NSL-KDD dataset and place the files inside the **data** folder.

Required files:

- KDDTrain+.txt
- KDDTest+.txt

## Train the model

```bash
python train.py
```

The trained model will be saved in:

```
models/random_forest_model.pkl
```

## Predict

```bash
python predict.py
```

## Algorithms

- Random Forest
- Logistic Regression
- Gaussian Naive Bayes
- Support Vector Machine

## Evaluation Metrics

- Accuracy
- Precision
- Recall
- F1 Score
- Confusion Matrix
- ROC Curve
