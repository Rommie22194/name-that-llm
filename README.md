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
| `07_qwen8b_100k.ipynb` | Fine-tunes Qwen3-8B (first 24 layers) on 100,800 outside texts, then on the competition data. Takes 9.7 hours on two T4 GPUs |
| `08_blend_8b.ipynb` | Trains the linear model on the same outside texts and averages it with Qwen3-8B. Runs on a Kaggle CPU in about 1.4 hours |
| `09_submission_8b.ipynb` | Applies that combination to the Kaggle test set (0.588). Needs two T4 GPUs |
| `10_blend_14b.ipynb` | Measures what a public 14B model by Siddhant Rajhans adds. Runs on a Kaggle CPU in about a minute |
| `13_specialist.ipynb` | Trains the specialist for the 10 most confused models. Takes 5.2 hours on two T4 GPUs |
| `figures/` | Charts produced by the first notebook |

The notes inside the notebooks are in Thai. Numbers 06, 11 and 12 are missing: 06 and 12 were small tests, and 11, which made the 0.639 submission, contains code adapted from other authors.

The same notebooks are public on Kaggle: [01](https://www.kaggle.com/code/rommie29/ntl-1-writing-style-and-tf-idf), [02](https://www.kaggle.com/code/rommie29/ntl-2-fine-tune-qwen3-4b-with-lora-code-only), [02b](https://www.kaggle.com/code/rommie29/ntl-2b-fine-tune-deberta-v3-base-code-only), [03](https://www.kaggle.com/code/rommie29/ntl-3-ensemble-of-tf-idf-qwen-and-deberta), [04](https://www.kaggle.com/code/rommie29/ntl-4-submission-tf-idf-and-qwen3-4b-code-only), [05](https://www.kaggle.com/code/rommie29/ntl-5-which-texts-and-prompts-fail-code-only), [07](https://www.kaggle.com/code/rommie29/ntl-7-fine-tune-qwen3-8b-with-lora-code-only), [08](https://www.kaggle.com/code/rommie29/ntl-8-blend-qwen3-8b-and-tf-idf-code-only), [09](https://www.kaggle.com/code/rommie29/ntl-9-submission-qwen3-8b-tf-idf-code-only), [10](https://www.kaggle.com/code/rommie29/ntl-10-add-a-public-14b-model-code-only) and [13](https://www.kaggle.com/code/rommie29/ntl-13-specialist-for-similar-llms-code-only). 01 and 03 include their results. The others show the code only, because their output files can contain competition data.

## Data

The data comes from the Kaggle competition [Name That LLM](https://www.kaggle.com/competitions/name-that-llm) (CC BY-SA 4.0) and is not included here. To run the notebooks, join the competition and attach its data on Kaggle.

Notebooks 2, 2b, 3, 4, 7, 8, 9 and 13 also use a sample of the [Name That LLM Open Pool](https://www.kaggle.com/datasets/crtproduction/name-that-llm-open-pool) by Carrot Production (CC BY-SA 4.0), which is not included either. Notebook 5 uses the [reconstructed prompts](https://www.kaggle.com/datasets/pjmathematician/ntl-train-prompts-reconstructed) by pjmathematician (CC BY-SA 4.0). Notebooks 10 and 13 use [predictions of a 14B model](https://www.kaggle.com/datasets/siddhantrajhans/name-that-llm-pipeline-code) by Siddhant Rajhans (Apache-2.0).

## AI assistance

Claude, an AI assistant, helped write the code, run it on Kaggle and draft the report.

## License

The code is released under the [MIT License](LICENSE). The competition data and the Open Pool keep their own licenses.
