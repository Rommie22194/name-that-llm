# Name That LLM: writing style as evidence of authorship

How much does writing style alone reveal which of 18 language models wrote a text, and what is left when the obvious traces are removed?

This repository contains my individual part of a four-person Kaggle team project. All models and scores here are from my own experiments, except one public model that is credited where it is used. The team's other models and results are not included.

**Read the full report: [REPORT.md](REPORT.md)**

| | Balanced accuracy |
|---|---|
| Guessing | 0.056 |
| Word, character and style features | 0.365 |
| The same features with outside training data | 0.447 |
| Fine-tuned Qwen3-4B with outside training data | 0.531 |
| **Both combined by weighted averaging** | **0.563** |

These are 5-fold cross-validation scores on prompts the models did not see in training. Two of the models were also scored on the Kaggle public test: 0.346 for the first and **0.516** for the best combination.

**Update, January 2027:** a later run with Qwen3-8B and 100,800 outside texts, averaged with the linear model, reached 0.620 in cross-validation and **0.588** on the Kaggle public test. See [section 5.9 of the report](REPORT.md).

Adding a public 14B model by Siddhant Rajhans raised the Kaggle score to 0.639. I also trained a specialist for the 10 most confused models. It improved the GPT group but did not clearly improve the full system. See sections 5.10 and 5.11.

The points below are from the first study.

- Outside data helped most. On the two folds where both versions were trained, it raised Qwen from 0.368 to 0.523.
- A plain weighted average did better than stacking (0.563 against 0.548), and adding DeBERTa did not help.
- Removing punctuation keeps 89% of the character model's score, and hiding all content words keeps 85%.
- With only the first 30 words, about half of the score is left.
- Short texts cause the most errors: the best combination is right on 43% of texts of up to 60 words and on 71% of texts over 180 words. The type of prompt makes little difference.
- The best combination names the right provider 82% of the time. Models from the same provider are the hardest to tell apart.

## Files

| File | Contents |
|---|---|
| `REPORT.md` | Method, results and limitations |
| `01_style_tfidf.ipynb` | Style features and the trace-removal tests. Runs on a Kaggle CPU in about 16 minutes |
| `02_qwen_lora.ipynb` | Fine-tunes Qwen3-4B with LoRA, first on outside data, then on the competition data. Takes about 5 hours on two T4 GPUs |
| `02b_deberta.ipynb` | Fine-tunes DeBERTa-v3-base on the same data and folds. Balanced accuracy 0.425 in 5-fold cross-validation. On the two folds where both were trained, outside data raised it from 0.284 to 0.431 |
| `03_ensemble.ipynb` | Combines TF-IDF, Qwen and DeBERTa by weighted averaging and by stacking. Takes about 35 minutes on a Kaggle CPU |
| `04_submission.ipynb` | Applies the best combination to the Kaggle test set. Needs two T4 GPUs |
| `05_prompt_errors.ipynb` | Shows which texts and prompts the best combination gets wrong. Runs on a Kaggle CPU in about a minute |
| `figures/` | Charts produced by the first notebook |

The notes inside the notebooks are in Thai.

The same notebooks are public on Kaggle: [01](https://www.kaggle.com/code/rommie29/ntl-1-writing-style-and-tf-idf), [02](https://www.kaggle.com/code/rommie29/ntl-2-fine-tune-qwen3-4b-with-lora-code-only), [02b](https://www.kaggle.com/code/rommie29/ntl-2b-fine-tune-deberta-v3-base-code-only) and [03](https://www.kaggle.com/code/rommie29/ntl-3-ensemble-of-tf-idf-qwen-and-deberta). 01 and 03 include their results. 02 and 02b show the code only, because their output files contain competition data.

## Data

The data comes from the Kaggle competition [Name That LLM](https://www.kaggle.com/competitions/name-that-llm) (CC BY-SA 4.0) and is not included here. To run the notebooks, join the competition and attach its data on Kaggle.

Notebooks 2, 2b, 3 and 4 also use a sample of the [Name That LLM Open Pool](https://www.kaggle.com/datasets/crtproduction/name-that-llm-open-pool) by Carrot Production (CC BY-SA 4.0), which is not included either. Notebook 5 uses the [reconstructed prompts](https://www.kaggle.com/datasets/pjmathematician/ntl-train-prompts-reconstructed) by pjmathematician (CC BY-SA 4.0).

## AI assistance

Claude, an AI assistant, helped write the code, run it on Kaggle and draft the report.

## License

The code is released under the [MIT License](LICENSE). The competition data and the Open Pool keep their own licenses.
