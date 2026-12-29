# Name That LLM: writing style as evidence of authorship

How much does writing style alone reveal which of 18 language models wrote a text, and what is left when the obvious traces are removed?

**Read the full report: [REPORT.md](REPORT.md)**

| | Balanced accuracy |
|---|---|
| Guessing | 0.056 |
| Word, character and style features, cross-validation | 0.365 |
| The same model on the Kaggle public test | 0.346 |

- Removing punctuation keeps 89% of the character model's score, and hiding all content words keeps 85%.
- With only the first 30 words, about half of the score is left.
- The provider is right 70% of the time. Models from the same provider are the hardest to tell apart.

## Files

| File | Contents |
|---|---|
| `REPORT.md` | Method, results and limitations |
| `01_style_tfidf.ipynb` | All experiments in the report. Runs on a Kaggle CPU in about 16 minutes |
| `02_qwen_lora.ipynb` | Next step: fine-tuning Qwen3-4B with LoRA. Tested only with a tiny stand-in model, so there are no results yet |
| `figures/` | Charts produced by the first notebook |

The notes inside the notebooks are in Thai.

## Data

The data comes from the Kaggle competition [Name That LLM](https://www.kaggle.com/competitions/name-that-llm) (CC BY-SA 4.0) and is not included here. To run the notebooks, join the competition and attach its data on Kaggle.

## AI assistance

Claude, an AI assistant, helped write the code, run it on Kaggle and draft the report.
