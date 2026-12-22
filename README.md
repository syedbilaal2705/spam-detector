# Spam Message Detector

Classifies SMS messages as **spam** or **not spam** using TF-IDF features and scikit-learn.

## Dataset
SMS Spam Collection (Almeida & Gómez Hidalgo), [UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/228/sms+spam+collection), licensed CC BY 4.0. The copy in `data/sms.tsv` came from the [justmarkham/pycon-2016-tutorial](https://github.com/justmarkham/pycon-2016-tutorial) mirror.

It has 5,574 messages. After removing duplicates, 5,171 remain: 4,518 ham (87.4%) and 653 spam (12.6%).

## Method
1. Lowercase the text and remove punctuation; compare the most common words in each class.
2. Make a stratified 80/20 train/test split.
3. Fit `TfidfVectorizer` on the training data only.
4. Train the models, choose one by 5-fold cross-validation on the training data, then evaluate on the test set.

## Results (spam class)
| Model | CV F1 (train) | Precision | Recall | F1 | Accuracy |
|---|---|---|---|---|---|
| Multinomial Naive Bayes | 0.751 | 1.000 | 0.626 | 0.770 | 0.953 |
| Logistic Regression | 0.838 | 0.961 | 0.748 | 0.841 | 0.964 |
| **Logistic Regression (balanced)** | **0.912** | 0.896 | 0.916 | **0.906** | 0.976 |

Balanced Logistic Regression was chosen. Naive Bayes raised no false alarms but missed about 37% of spam.

## Why accuracy alone is misleading
Always predicting "ham" scores 87.3% accuracy on the test set and catches no spam. Precision, recall and F1 for the spam class show how well spam is actually detected.

## Error examples (5 of 25)
| Message | Actual | Predicted (P spam) | Why |
|---|---|---|---|
| Are you free now?can i call now? | ham | spam (0.92) | *free*, *call* and *now* are typical of spam. TF-IDF ignores context, so "are you free" looks like "free offer". |
| I am waiting for your call sir. | ham | spam (0.68) | *call* and *your* are common in spam. The message is short, so the few ham clues (*sir*, *am*) can't outweigh them. |
| Please protect yourself from e-threats. SIB never asks for ... Passwords, ATM/SMS PIN thru email. ... | ham | spam (0.57) | A genuine bank warning uses formal wording (*sms, your, please, information*) much like the spam that imitates banks. It is a borderline score. |
| In The Simpsons Movie ... name the band that died ...? A-Green Day, B-Blue Day, C-Red Day. (Send A, B or C) | spam | ham (0.09) | A quiz scam written like trivia. It has none of the usual prize or price words, and *day*, *in* and *that* are more common in ham. |
| ringtoneking 84484 | spam | ham (0.20) | Only two tokens. The number carries no learned weight and *ringtoneking* very little, so there is almost no evidence. |

## Own test messages
| Message | Prediction | P(spam) |
|---|---|---|
| Congratulations! You have won a free holiday. Reply WIN to claim your prize now | spam | 0.997 |
| Hey, are we still meeting for lunch tomorrow? | not spam | 0.061 |
| Your parcel is waiting. Click the link to pay the small delivery fee today | not spam | 0.492 |

The third is a typical delivery scam that the model narrowly misses.

## Limitations
The data is old and mostly UK and Singapore English, so modern or regional scams may be missed.

## Run it
```
pip install -r requirements.txt
jupyter notebook spam_detector.ipynb
```
