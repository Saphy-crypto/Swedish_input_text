
# Swedish Grammaticality Scoring

This project was developed for the AI Sweden master's thesis selection task. The aim is to predict the grammatical correctness of Swedish text on a scale from 0 to 1.

## Approach

The model is based on Swedish ModernBERT-base, fine-tuned for regression using mean squared error. The training dataset combines the provided training examples with synthetic Swedish sentences containing different grammatical errors.

## Model and Dataset

- Model: https://huggingface.co/saphyTheGoat/swedish-grammar-scorer
- Dataset: https://huggingface.co/datasets/saphyTheGoat/swedish-grammar-dataset

## Installation

pip install -r requirements.txt

## Prediction

python predict.py --input data/test.jsonl --output predictions.jsonl

The input contains one JSON object per line with an id and text. The output contains the corresponding id and predicted grammaticality score.

## Reproducing Training

python prepare_data.py

python train.py

The random seed is set to 42.

## Training Configuration

- Base model: Swedish ModernBERT-base
- Epochs: 2
- Batch size: 16
- Learning rate: 2e-5
- Weight decay: 0.01
- Maximum sequence length: 256
- Optimizer: AdamW
- Loss function: Mean squared error

## Evaluation Results

The model was evaluated using AI Sweden's official
evaluation script on 120 test examples.

| Metric | Result |
|---|---:|
| Spearman correlation | 0.064 |
| ROC-AUC | 0.548 |
| Execution time | 11.2 seconds |
| Samples per minute | 644 |

The execution time includes model loading.
Evaluation was performed in Google Colab.

## Limitations

The synthetic training examples contain repetitive sentence structures and manually assigned grammaticality scores. The evaluation results suggest that the model struggles to generalize to more diverse Swedish sentences.

## Acknowledgements

The original starter code and evaluation dataset were provided by AI Sweden.
