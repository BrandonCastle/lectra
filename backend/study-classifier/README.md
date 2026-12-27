# Study content classifier

Labels a passage of course material as `definition`, `explanation` (including worked examples), `question` or `not_useful` (references, learning objectives, contents pages, links).

The model is TF-IDF plus logistic regression, trained on 14,776 passages from 29 open textbooks: 13 from OpenStax, 14 from BCcampus and two from GitHub. About a fifth of the passages come from real PDF pages, including contents, copyright and index pages. The labels come from the authors' own markup, such as glossary entries, worked examples, exercises and references. Passages are split with the app's `chunk_text()`.

Before training, formulas are replaced by one marker word and plain numbers by another (`text_features.py`).

## Results

The model is tested on one file, `test.csv`: 6,564 passages from 12 textbooks that were not used for training. 2,779 of them come from PDF pages and 3,785 from web text. Passages that appear twice or also appear in the training data were left out.

| | Score |
|---|---|
| **Accuracy** | **85.2%** |
| Always guessing the most common label | 49.5% |

| Label | Found | Right when chosen |
|---|---|---|
| Definition | 83% | 93% |
| Explanation | 92% | 84% |
| Not useful | 80% | 89% |
| Question | 72% | 80% |

The books are anthropology, world history, linear algebra, marketing, finance, philosophy, psychology, astronomy, geology, human security and two chemistry books. Accuracy for each book is in `models/metrics.json`.

`example` used to be a separate label. It was merged into `explanation` because the app treats both the same and the model often confused them.

The marking rules were also corrected after reading mistakes on the marketing, finance and philosophy pages: problems shown with their solutions, and reading excerpts, had been marked as `question`. So those three books are less independent than the others.

Three ideas were tested and dropped: a `key_concept` label (only 20% found), a `formula` label (too few passages), and real-world case boxes as examples (only 14% found).

## How the app uses it

- A passage keeps every label with a chance of 30% or more, so mixed passages can have two.
- A passage is skipped in search, quizzes and summaries when "not useful" has a chance of 50% or more.
- Passages labelled only `question` are also left out of quizzes and summaries.
- If nothing else is left in the page range, the app uses what it has.

On the test, the 50% rule skips 78% of the junk and 101 of 5,315 useful passages.

## Limits

- Trained on English textbooks, so it does not suit Chinese material. Lecture notes and slides are untested.
- Questions are the weakest label. The test finds 72% of them, and most of the rest are called explanations.
- Tables were not labelled in the training data.

## Run

From the project folder:

```
venv/bin/pip install lxml
venv/bin/python backend/study-classifier/collect_data.py
venv/bin/python backend/study-classifier/collect_more.py
venv/bin/python backend/study-classifier/collect_pdf.py
venv/bin/python backend/study-classifier/train.py
venv/bin/python backend/study-classifier/study_classifier.py
```

## Data credit

All passages were split and labelled for this project. They keep the licenses of their books, some of which do not allow commercial use. The `book` column in `data/` shows where each passage comes from.

- **`train.csv`, `train_pdf.csv` and part of `test.csv`:** OpenStax (openstax.org), CC BY-NC-SA 4.0. Biology, Anatomy and Physiology, American Government, Introduction to Sociology, Introductory Statistics, College Physics, University Physics, Principles of Economics, Business Ethics, Chemistry, Psychology, Astronomy, Principles of Accounting, Principles of Data Science, Introduction to Business, Entrepreneurship, Principles of Marketing, Principles of Finance, Introduction to Philosophy, Introduction to Anthropology and World History Volume 1.
- **`train_more.csv` and the rest of `test.csv`:**
  - BCcampus (opentextbc.ca), CC BY: `nursingpharmacology`, `nursingnumeracy`, `foundationsofphysics`, `projectmanagement`, `technicalwritingh5p`, `basickitchenandfoodservicemanagement`, `businesstechnicalmath`, `foundationsdigitalmarketing`, `studentsuccess`, `physicalgeology2ed`
  - BCcampus, CC BY-NC-SA: `researchmethods`, `socialpsychology`, `strategicmanagement`, `introconsumerbehaviour`, `writingforsuccessh5p`, `introductorychemistry`, `humansecurity`
  - Discrete Mathematics: An Open Introduction, by Oscar Levin, CC BY-SA
  - Applied Combinatorics, by Mitchel T. Keller and William T. Trotter, CC BY-SA
  - Understanding Linear Algebra, by David Austin, CC BY 4.0

Each BCcampus book is at `opentextbc.ca/` followed by its name above.
