# Named Entity Recognition for Tweets

A BERT-based model that finds named entities in noisy Twitter text. Given a tweet, the model labels each token as the start of an entity (**B**), inside an entity (**I**) or outside any entity (**O**).

Final project for **Natural Language Processing** (CS 378) at UT Austin (May 2021), built with Pranav Eswaran.

## Approach

- **Data:** 2,394 labeled training tweets, 959 development tweets and 2,377 unlabeled test tweets, all pre-tokenized with BIO tags
- **Model:** A pretrained `bert-large-cased` transformer, followed by dropout of 0.2 and a linear layer that produces per-token label probabilities
- **Retokenization:** Tweets are retokenized with the Hugging Face tokenizer, and predictions are mapped back to the original tokens

## Results

| Split | F1 |
|---|---|
| Development | **0.70** |
| Test | 0.65 |

Training on all available labeled data and adding dropout on the final hidden state gave the best scores.

## Report

The [full report](NLP_Final_Project_Report.pdf) covers the task definition, experiments and error analysis.

## Running it

The code in this repository trains the DistilBERT version of the model. The best results in the report came from swapping in `bert-large-cased`.

```
pip install -r requirements.txt
python train_model.py --dropout 0.2 --save-dir checkpoints/
python run_model.py --load-path checkpoints/<model file> --save-out outputs/test.out
```

Run either script with `--help` to see all options.

## Tools

Python, PyTorch, Hugging Face Transformers (BERT, DistilBERT)
