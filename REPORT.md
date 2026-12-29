# How much does writing style alone reveal which LLM wrote a text?

A small authorship attribution study on 18 language models, using data from the Kaggle competition [Name That LLM](https://www.kaggle.com/competitions/name-that-llm).

**Author:** Krairawee Buntud

## Summary

- A linear model on word, character and style features identifies the right model out of 18 with a balanced accuracy of **0.365** in cross-validation and **0.346** on the Kaggle public test. Guessing gives 0.056.
- Removing all punctuation lowers the score of the character model from 0.308 to 0.275. Hiding every content word lowers it to 0.263. Most of the signal survives both edits.
- Text length matters more. With only the first 30 words, the score falls to 0.160.
- The model names the right **provider** 70% of the time. When it is wrong, 53% of its errors stay inside the right provider, against 17.5% expected if errors were random. Telling sibling models apart is the hard part.

## 1. Question

Language models are said to have recognizable habits, such as frequent em dashes. This study asks:

1. How well can simple, explainable features identify the model behind a short text?
2. If the obvious traces are removed, how much signal is left?
3. When the classifier is wrong, does it confuse models from the same provider?

## 2. Data

The training set has 2,699 passages written by 18 models in answer to 150 prompts. Each model has 150 passages, except Claude Fable 5, which has 149. The models come from six providers: OpenAI (5), Anthropic (5), Google (4), ZAI (2), Qwen (1) and Moonshot AI (1).

No external data was used.

## 3. Method

**Features**

| Name | What it measures |
|---|---|
| style | 20 numbers, such as words per sentence, em dashes and commas per 100 words, contractions, and the share of function words |
| word | TF-IDF of single words and word pairs |
| char | TF-IDF of groups of 2 to 4 characters, with case and punctuation kept |
| word + char + style | All of the above |

Each feature set is used with logistic regression. The settings were fixed in advance and were not tuned.

**Evaluation**

- **Metric:** balanced accuracy, as in the competition. It is the average of the accuracy on each model.
- **Split:** 5-fold cross-validation grouped by prompt, so a prompt never appears in both training and evaluation. The hidden test also uses new prompts.
- **Uncertainty:** 95% intervals from 1,000 bootstrap samples of prompts, because passages that answer the same prompt are not independent.

## 4. Results

### 4.1 Which features work

| Features | Balanced accuracy | 95% interval |
|---|---|---|
| Guessing | 0.056 | |
| word | 0.271 | 0.257 to 0.285 |
| style (20 numbers) | 0.276 | 0.259 to 0.290 |
| char | 0.308 | 0.291 to 0.325 |
| **word + char + style** | **0.365** | 0.345 to 0.382 |

Twenty style numbers do about as well as tens of thousands of word features. Combining the three sets helps, which suggests that they capture partly different signals.

The combined model scored **0.346** on the Kaggle public test. This is 0.019 below the cross-validation score. One possible reason is that the best of four feature sets was chosen on the same folds that were used to report it.

### 4.2 What is left when traces are removed

The character model was tested on edited text in two ways:

- **Retrained:** trained and tested on edited text. This shows how much signal is still there.
- **Not retrained:** trained on normal text, tested on edited text. This shows how well a finished detector copes with edits.

The score on normal text is 0.308. Brackets show the 95% interval of the change.

| Edit | Retrained | Change | Not retrained | Change |
|---|---|---|---|---|
| Lowercase | 0.312 | +0.004 [-0.005, +0.013] | 0.309 | +0.001 [-0.007, +0.010] |
| No punctuation | 0.275 | -0.033 [-0.047, -0.020] | 0.253 | -0.055 [-0.069, -0.041] |
| Lowercase, no punctuation | 0.267 | -0.040 [-0.053, -0.026] | 0.246 | -0.062 [-0.076, -0.047] |
| Function words and punctuation only | 0.263 | -0.044 [-0.065, -0.024] | 0.112 | -0.196 [-0.214, -0.178] |
| First 60 words | 0.215 | -0.093 [-0.110, -0.075] | 0.250 | -0.057 [-0.073, -0.041] |
| First 30 words | 0.160 | -0.148 [-0.167, -0.129] | 0.196 | -0.111 [-0.131, -0.093] |

In the "function words" edit, words such as *the*, *of* and *may* stay, and every other word becomes `X`.

- **Punctuation is not the main signal.** Without it, 89% of the score remains after retraining.
- **Neither are content words.** With all of them hidden, 85% remains after retraining, so the classifier is not only recognizing topics or favourite words.
- **A detector should be trained on the kind of text it will meet.** Hiding content words drops the score to 0.112 without retraining, but only to 0.263 with it.
- **Short text is hard.** Thirty words keep only about half of the score. In the truncation tests, training on the full passages works better than training on the shortened ones.

### 4.3 Where it goes wrong

| | Result | If random |
|---|---|---|
| Right provider | 70.3% | 22.2% |
| Errors that stay within the right provider | 53.2% | 17.5% |

![Confusion matrix](figures/confusion.png)

| Easiest models | Accuracy | Hardest models | Accuracy |
|---|---|---|---|
| Gemini 3.1 Pro (preview) | 0.720 | Claude Fable 5 | 0.168 |
| GPT-6 Astra | 0.580 | GPT-5.6 Sol | 0.180 |
| Claude Opus 5 | 0.553 | GPT-5.6 Terra | 0.187 |
| Claude Opus 4.6 | 0.507 | GLM-5.3 Flash | 0.207 |
| Qwen3.8 Max | 0.507 | GLM-5.3 | 0.213 |

The confusion matrix shows two patterns:

- **Siblings blend together.** Gemini 3.8 Flash is labelled as 3.7 Flash about as often as it is labelled correctly. The three GPT-5.6 models are spread across the GPT family.
- **GLM-5.3 is often mistaken for Claude Opus 5**, about as often as it is recognized. This is the clearest confusion between providers. The data does not explain why.

### 4.4 Style differences between models

![Style profile](figures/style_profile.png)

Compared with the average of the 18 models:

- All five Claude models and both GLM models use more em dashes.
- The three Gemini Flash models use longer words and fewer function words.
- Claude Opus 5 varies its sentence length the most.
- Claude Sonnet 5 uses the most contractions.
- Qwen3.8 Max uses the most commas.

These are averages. A single passage may not show them.

## 5. Limitations

- The passages are single paragraphs from one data set. Results may differ for chats, social media posts, other languages, or text edited by people.
- The experiments in 4.2 use only the character model, not the combined one.
- Hiding content words still leaves sentence length, word order and punctuation visible, so that edit does not isolate function words alone.
- The intervals cover the choice of prompts, but not the randomness of the fold split.
- A 0.35 score is far too low to accuse anyone of using a certain model.

## 6. Next steps

1. Train a language model classifier and check whether it separates sibling models better than these features do.
2. Add public data and measure how the score grows with its size.
3. Test on short, informal text, closer to social media posts.

## Reproducing the results

Import `01_style_tfidf.ipynb` into a Kaggle notebook, attach the competition data, turn the accelerator and internet off, and choose Save & Run All. The run took 16 minutes on a Kaggle CPU.

## Notes

- **Team:** this submission was made from an account that belongs to a Kaggle team. This report covers only this notebook. Other results of the team are not included.
- **AI assistance:** Claude, an AI assistant, helped write the code, run it on Kaggle and draft this report.
- **Data:** the competition data is licensed under CC BY-SA 4.0 and is not included here.
