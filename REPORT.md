# How much does writing style alone reveal which LLM wrote a text?

A small authorship attribution study on 18 language models, using data from the Kaggle competition [Name That LLM](https://www.kaggle.com/competitions/name-that-llm).

**Author:** Krairawee Buntud

## Summary

- The best result of the first study is a balanced accuracy of **0.563** in cross-validation, from averaging a fine-tuned Qwen3-4B (0.531) with a linear model (0.447). Both used outside training data. It scored **0.516** on the Kaggle public test. Guessing gives 0.056.
- **Update, January 2027:** a later run with Qwen3-8B and 100,800 outside texts reached **0.620** in cross-validation and **0.588** on the Kaggle public test. See section 5.9.
- **Update, January 2027:** adding a public 14B model by Siddhant Rajhans raised the Kaggle score to **0.639** (section 5.10). A specialist trained on the most confused models did not clearly help (section 5.11).
- All results outside sections 5.9 to 5.12 are from the first study.
- Outside data mattered most. On the two folds where both versions were trained, it raised Qwen from 0.368 to 0.523.
- Weighted averaging did better than stacking, and adding DeBERTa did not help.
- Without outside data, a linear model on word, character and style features identifies the right model out of 18 with a balanced accuracy of **0.365** in cross-validation and **0.346** on the Kaggle public test.
- Removing all punctuation lowers the score of the character model from 0.308 to 0.275. Hiding every content word lowers it to 0.263. Most of the signal survives both edits.
- Text length matters more. With only the first 30 words, the score falls to 0.160.
- Short texts cause the most errors. The best combination is right on 43% of texts of up to 60 words and on 71% of texts over 180 words. The type of prompt makes little difference.
- Telling sibling models apart is the hard part. The best combination names the right **provider** 82% of the time, and 59% of its errors stay inside the right provider, against 17.5% expected if errors were random.

## 1. Question

Language models are said to have recognizable habits, such as frequent em dashes. This study asks:

1. How well can simple, explainable features identify the model behind a short text?
2. If the obvious traces are removed, how much signal is left?
3. When the classifier is wrong, does it confuse models from the same provider?
4. How much do fine-tuned language models and outside data add?

Sections 3 and 4 answer the first three with simple features. Section 5 answers the fourth.

## 2. Data

The training set has 2,699 passages written by 18 models in answer to 150 prompts. Each model has 150 passages, except Claude Fable 5, which has 149. The models come from six providers: OpenAI (5), Anthropic (5), Google (4), ZAI (2), Qwen (1) and Moonshot AI (1).

Sections 3 and 4 use only this data. Section 5 adds outside data.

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

## 5. Fine-tuned models and outside data

### 5.1 Outside data

The source is the [Name That LLM Open Pool](https://www.kaggle.com/datasets/crtproduction/name-that-llm-open-pool) by Carrot Production, a public collection of 482,593 texts gathered from many Kaggle data sets.

1. Keep single paragraphs of 40 to 250 words from the 18 models. This leaves 474,756 texts.
2. Draw a weighted sample, using the weights that come with the data set, and drop duplicates.
3. Drop texts that are too close to a competition passage. Some sources may answer the same prompts, which would make the scores look better than they are. "Too close" means more similar than 99% of the competition passages are to their nearest passage from a different prompt. This removed 4,064 of 107,777 sampled texts.
4. Keep 1,500 texts per model, 27,000 in total.

### 5.2 Models

| Model | Setup |
|---|---|
| TF-IDF + outside data | The word + char + style model from section 3, trained on the outside and competition data together |
| Qwen3-4B | 4-bit QLoRA with rank 16 on all layers. One epoch on the outside data, then two epochs on the competition data |
| DeBERTa-v3-base | All weights trained. Three epochs on the outside data, then three on the competition data |

Learning rates and epochs were fixed in advance, and the last epoch was always used. The folds are the same as in section 3, so every prediction comes from a model that never saw the prompt in the competition data.

Two ways of combining the models were compared:

- **Weighted average** of the predicted probabilities.
- **Stacking:** a logistic regression that takes the log-probabilities of every model as input.

The weights and the stacking model were learned on four folds and scored on the fifth.

### 5.3 How much outside data helps

| Model | Competition data only | Outside data only | Outside, then competition data |
|---|---|---|---|
| Qwen, folds 1 and 2 | 0.368 | 0.479 | **0.523** |
| DeBERTa, folds 1 and 2 | 0.284 | 0.431 | **0.431** |
| Qwen, all folds | not run | 0.501 | **0.531** |
| DeBERTa, all folds | not run | 0.421 | **0.425** |

The versions without outside data were trained on two folds only, to save GPU time. The linear model rose from 0.365 to 0.447 with the same outside data.

### 5.4 Combining the models

| Model | Balanced accuracy | 95% interval | Change from Qwen alone |
|---|---|---|---|
| Qwen | 0.531 | 0.511 to 0.550 | |
| TF-IDF + outside data | 0.447 | 0.429 to 0.465 | -0.084 [-0.105, -0.063] |
| DeBERTa | 0.425 | 0.406 to 0.445 | -0.106 [-0.129, -0.085] |
| **Weighted: TF-IDF + outside data, Qwen** | **0.563** | 0.546 to 0.580 | +0.031 [+0.017, +0.045] |
| Weighted: the same two and DeBERTa | 0.560 | 0.543 to 0.578 | +0.029 [+0.015, +0.043] |
| Stacking: TF-IDF + outside data, Qwen | 0.548 | 0.529 to 0.568 | +0.017 [+0.001, +0.034] |
| Stacking: the same two and DeBERTa | 0.541 | 0.522 to 0.563 | +0.010 [-0.006, +0.027] |
| Weighted: TF-IDF without outside data, Qwen | 0.533 | 0.514 to 0.552 | +0.001 [-0.006, +0.010] |

- **The simple features still add something.** The best average gives the linear model and Qwen equal weight, although Qwen is much stronger alone. This only works when the linear model also gets the outside data.
- **Averaging did better than stacking.** Stacking has many more numbers to learn from about 2,160 passages, which may be why.
- **DeBERTa did not help.** It changed the weighted score by -0.003 [-0.006, +0.000] and received a weight of 0.06.

### 5.5 Score on the Kaggle test

| Model | Cross-validation | Kaggle public test | Difference |
|---|---|---|---|
| Word, character and style features | 0.365 | 0.346 | -0.019 |
| Weighted: TF-IDF + outside data, Qwen | 0.563 | **0.516** | -0.047 |

The combination is still far ahead of the simple features, but it lost more than they did, and 0.516 is below the 95% interval from cross-validation (0.546 to 0.580). That interval only covers the choice of prompts, not a change in the data. Two possible reasons are that the test set does not contain the same number of texts from each model, and that the combination was the best of several compared on the same folds. This study does not test either. [Another team](https://www.kaggle.com/competitions/name-that-llm/discussion/767293) reports a similar drop of 0.03 to 0.04.

Two details differ from cross-validation. The submitted models were trained on all the competition data, and Qwen ran in 16-bit instead of 4-bit. On 900 passages, both versions scored 0.512 and gave the same answer 85% of the time.

### 5.6 What is still hard

| | Right provider | Errors within the right provider |
|---|---|---|
| TF-IDF | 70.3% | 53.2% |
| Qwen | 81.5% | 60.6% |
| Best combination | 82.2% | 59.3% |

| Easiest models | Accuracy | Hardest models | Accuracy |
|---|---|---|---|
| Gemini 3.1 Pro (preview) | 0.807 | GLM-5.3 | 0.207 |
| Claude Opus 4.6 | 0.800 | Claude Fable 5 | 0.302 |
| Claude Opus 5 | 0.800 | GLM-5.3 Flash | 0.307 |
| GPT-6 Astra | 0.800 | Gemini 3.7 Flash | 0.353 |
| Qwen3.8 Max | 0.720 | GPT-5.6 Sol | 0.393 |

The fine-tuned model is better at finding the provider, but telling siblings apart remains the main problem. All three models (TF-IDF with outside data, Qwen and DeBERTa) are wrong on the same 735 passages, 27% of the data.

### 5.7 Which texts and prompts go wrong

This section looks at the cross-validation errors of the best combination. Scores here are plain accuracy.

**Short texts are the main problem.** Accuracy rises steadily with length:

| Words | Texts | Accuracy | Right provider |
|---|---|---|---|
| Up to 60 | 581 | 0.427 | 0.738 |
| 61 to 90 | 619 | 0.519 | 0.779 |
| 91 to 120 | 417 | 0.564 | 0.856 |
| 121 to 150 | 331 | 0.616 | 0.837 |
| 151 to 180 | 288 | 0.635 | 0.892 |
| Over 180 | 463 | 0.708 | 0.901 |

Texts of up to 90 words are 44% of the data and about 53% of the errors.

**The prompt itself matters little.** Accuracy per prompt ranges from 0.17 to 0.89, but each prompt has only about 18 texts, so a wide spread is expected by chance. The standard deviation between prompts is 0.109. Shuffling the right and wrong answers among the texts of each model gives 0.108 on average (p = 0.41).

The prompts are not published, so their types come from [labels by pjmathematician](https://www.kaggle.com/datasets/pjmathematician/ntl-train-prompts-reconstructed), where a language model guessed each prompt from its answers. Among topics with at least 10 prompts, accuracy goes from 0.483 for computer science to 0.611 for history. Computer science is lower than the rest (p = 0.018), but about 20 groups were tested, so this is weak evidence.

**Closeness to the outside data may matter.** Prompts whose texts share more words with the outside data were easier (rank correlation 0.31, p < 0.001). Accuracy was 0.524 in the lowest third and 0.602 in the highest. Text length was not separated out, so part of this may be a length effect.

### 5.8 Comparison with other work

A [public solution by kemalhanan](https://github.com/kemalhanan/name-that-llm) reports 0.607 from an SVM with fine-tuned 4B and 8B models trained on 150,000 to 186,000 outside texts, and more with further models. Folds and data differ, so the numbers are not directly comparable, but they suggest that more outside data and larger models would raise the score further.

### 5.9 Update, January 2027: a larger model and more outside data

This run was made after the rest of the report. It changes two things at once: Qwen3-8B, cut to its first 24 of 36 layers, replaces Qwen3-4B, and the outside sample grows from 27,000 to 100,800 texts (5,600 per model). The source, the filter and the folds are the same as before. The linear model was retrained on the same 100,800 texts.

| Model | Balanced accuracy | 95% interval | Kaggle public test |
|---|---|---|---|
| Qwen3-4B, 27,000 outside texts | 0.531 | 0.511 to 0.550 | not submitted alone |
| Qwen3-8B, 100,800 outside texts only | 0.585 | 0.567 to 0.602 | not submitted |
| Qwen3-8B, outside, then competition data | 0.608 | 0.591 to 0.624 | not submitted alone |
| TF-IDF, 100,800 outside texts | 0.484 | 0.464 to 0.503 | not submitted alone |
| **Weighted: Qwen3-8B and TF-IDF** | **0.620** | 0.602 to 0.637 | **0.588** |

- **The new fine-tuned model is better than the old one** by 0.076 [+0.057, +0.096]. Model size, number of layers and amount of data changed together, so this run cannot say which of them helped.
- **The simple features still add something:** +0.012 [+0.002, +0.022] over Qwen3-8B alone. The weight was learned on four folds and scored on the fifth, as before. The submitted version gives TF-IDF a weight of 0.35.
- **The Kaggle score rose from 0.516 to 0.588.** It is 0.032 below cross-validation. The drop was 0.047 for the earlier combination.
- **Averaging the old Qwen3-4B with Qwen3-8B did not help** (0.606).

Training took 9.7 hours on two T4 GPUs. As before, the submitted model ran in 16-bit instead of 4-bit. On 900 passages, the version trained on outside data only scored 0.599 in 16-bit and 0.603 in 4-bit. The notebooks are `07_qwen8b_100k.ipynb`, `08_blend_8b.ipynb` and `09_submission_8b.ipynb`.

### 5.10 Adding a public 14B model

The model in this section is **not mine**. Siddhant Rajhans trained a Qwen3-14B classifier and [released it](https://www.kaggle.com/datasets/siddhantrajhans/name-that-llm-pipeline-code) under Apache-2.0. It reads up to four passages that seem to answer the same prompt at once, while my models read one passage at a time. Its author states that it never saw the competition's training data.

| Model | Balanced accuracy | 95% interval | Kaggle public test |
|---|---|---|---|
| My Qwen3-8B and TF-IDF (5.9) | 0.620 | 0.602 to 0.637 | 0.588 |
| Public 14B alone | 0.649 | 0.631 to 0.668 | not submitted |
| **Stacking: my two models and the public 14B** | **0.678** | 0.661 to 0.695 | **0.639** |

- **The public model adds a lot:** +0.059 [+0.043, +0.074] over my two models.
- **My Qwen3-8B still contributes.** Stacking all three is 0.020 [+0.006, +0.035] better than averaging the 14B with TF-IDF. Part of that may come from stacking itself.

The score that describes my own models is still 0.588. The comparison is in `10_blend_14b.ipynb`. The submission notebook is not in this repository, because it contains code adapted from other authors.

### 5.11 A specialist for the most confused models (mostly a negative result)

**Why.** The three-model combination gets 868 of the 2,699 passages wrong. Nine pairs of models, which fall into three groups, account for 422 of these errors (49%):

| Group | Errors from these pairs |
|---|---|
| Claude Fable 5, GLM-5.3, GLM-5.3 Flash | 173 |
| Gemini 3.6, 3.7 and 3.8 Flash | 127 |
| GPT-5.5, GPT-5.6 Luna, Sol and Terra | 122 |

**Question.** Does a model trained only to choose within these groups do this better than the general model?

**Method.**

1. Start from the Qwen3-8B of 5.9, as it was before it saw any competition text.
2. Train it on 50,000 more outside texts from these 10 models (5,000 each, none of them used in 5.9), then on the competition passages of the same 10 models, with the same five folds.
3. During training, allow only the names in the right group as answers.
4. To combine, keep the total probability that the base system gives to each group and only change how it is shared inside the group. How much to trust the specialist is learned per group on four folds and applied to the fifth.

**Result inside the groups.** Accuracy when the right group is already known:

| Group | Qwen3-8B (5.9) | Specialist | Public 14B |
|---|---|---|---|
| Gemini Flash | 0.620 | 0.613 | 0.611 |
| Fable and GLM | 0.488 | 0.468 | 0.494 |
| GPT | 0.608 | **0.670** | **0.715** |

**Result on all 18 models:**

| Base system | Before | After | Change | Fixed / broken |
|---|---|---|---|---|
| My Qwen3-8B and TF-IDF | 0.622 | 0.628 | +0.006 [-0.001, +0.014] | 80 / 64 |
| With the public 14B | 0.678 | 0.672 | -0.007 [-0.014, +0.001] | 40 / 58 |

The first row starts at 0.622 and not 0.620 because it uses the fixed weight of the submitted version (0.35 for TF-IDF).

- **The specialist did not clearly help either system.** Both intervals include zero. It was not submitted to Kaggle.
- **It improved only the GPT group,** and there the public 14B is better still.
- **More training on the same kind of text did not separate the Gemini Flash models or Fable and GLM.** All three fine-tuned models score about the same on these groups. One possible reason is that single paragraphs hold too little evidence to tell these models apart. This study does not prove that.
- **Others found something similar.** [Siddhant Rajhans](https://www.kaggle.com/competitions/name-that-llm/discussion/767293) reports that a specialist for Gemini 3.7 and 3.8 Flash, trained on pairs of texts, and a model for GPT only also gave no useful gain.

Training took 5.2 hours on two T4 GPUs. The notebook is `13_specialist.ipynb`.

### 5.12 A rule that looks good only in cross-validation

In the training data, each model answers each prompt once. A rule that never gives the same name twice within a prompt therefore raised the three-model score from 0.678 to 0.788 in a simulation with imperfect prompt groups.

I did not use it. The gain depends on that structure: when I simulated prompts where models appear twice, the score went from 0.684 to 0.681. The [same author](https://www.kaggle.com/competitions/name-that-llm/discussion/767293) reports that such a rule, together with another change, lowered the Kaggle score from 0.710 to 0.697.

## 6. Limitations

- The passages are single paragraphs from one data set. Results may differ for chats, social media posts, other languages, or text edited by people.
- The experiments in 4.2 use only the character model, not the combined one.
- Hiding content words still leaves sentence length, word order and punctuation visible, so that edit does not isolate function words alone.
- The intervals cover the choice of prompts, but not the randomness of the fold split.
- The 0.563 combination was the best of several that were compared on the same data, so its score may be slightly high. The Kaggle public test gave 0.516, which is the safer estimate for new texts.
- The filter for outside texts that are close to the competition data compares words. It can miss texts that answer the same prompt in different words.
- The prompt types in 5.7 are guesses by a language model, not the real prompts.
- Each fine-tuned model was trained once, with one random seed.
- The groups in 5.11 were chosen from errors on the same passages that were used to score the specialist.
- Even 0.563 is far too low to accuse anyone of using a certain model.

## 7. Next steps

1. Train on more outside data and measure how the score grows with its size.
2. Train my own model to read several answers to the same prompt together, and measure whether this separates the Gemini Flash models better than reading one passage.
3. Test on short, informal text, closer to social media posts.

## Reproducing the results

Run the notebooks on Kaggle in this order, with the competition data attached:

| Notebook | Also attach | Settings | Time |
|---|---|---|---|
| `01_style_tfidf.ipynb` | | CPU, internet off | 16 minutes |
| `02_qwen_lora.ipynb` | Output of 01, Open Pool | GPU T4 x2, internet on | 4.9 hours |
| `02b_deberta.ipynb` | Output of 01, Open Pool | GPU T4 x2, internet on | 1.4 hours |
| `03_ensemble.ipynb` | Outputs of 01, 02 and 02b | CPU, internet off | 34 minutes |
| `04_submission.ipynb` | Output of 02, Qwen 3 (4b) from Kaggle Models | GPU T4 x2, internet off | 8 minutes on the sample rows, under 30 minutes on the full test |
| `05_prompt_errors.ipynb` | Outputs of 01, 02 and 03, and the [reconstructed prompts](https://www.kaggle.com/datasets/pjmathematician/ntl-train-prompts-reconstructed) | CPU, internet off | 1 minute |
| `07_qwen8b_100k.ipynb` | Outputs of 01 and 02, Open Pool | GPU T4 x2, internet on | 9.7 hours |
| `08_blend_8b.ipynb` | Output of 07 | CPU, internet off | 1.4 hours |
| `09_submission_8b.ipynb` | Output of 07, Qwen 3 (8b) from Kaggle Models | GPU T4 x2, internet off | 31 minutes on the sample rows |
| `10_blend_14b.ipynb` | Outputs of 07 and 08, [14B predictions](https://www.kaggle.com/datasets/siddhantrajhans/name-that-llm-pipeline-code) | CPU, internet off | 1 minute |
| `13_specialist.ipynb` | Outputs of 07 and 08, Open Pool, 14B predictions | GPU T4 x2, internet on | 5.2 hours |

## Notes

- **Team:** this is my individual part of a four-person Kaggle team project. The team's other models and results are not included.
- **AI assistance:** Claude, an AI assistant, helped write the code, run it on Kaggle and draft this report.
- **Data:** the competition data and the Open Pool are licensed under CC BY-SA 4.0 and are not included here.
