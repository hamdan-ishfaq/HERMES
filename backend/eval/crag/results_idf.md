# BM25 with IDF: before and after

Made by `report.py idf` from `results/`. "Before" is the index without the
modifier, queried with the document embedding. "With IDF" is a new index with
the modifier, queried with the query embedding. Same questions, reranker and
thresholds. The held-out rows are the result; the tuning rows were used to check
the threshold.

## Held-out split

### heldout, Plain, no score filter

| Measure | Before | With IDF | Paired difference | Questions that changed |
|---|---|---|---|---|
| All gold passages found by search | 89.5% (170/190; 84-93) | 90.0% (171/190; 85-94) | +0.5 points (+0.0 to +1.6) | 1 became true, 0 became false |
| - direct | 98.6% (69/70; 92-100) | 100.0% (70/70; 95-100) | +1.4 points (+0.0 to +4.3) | 1 became true, 0 became false |
| - reworded | 100.0% (70/70; 95-100) | 100.0% (70/70; 95-100) | +0.0 points (+0.0 to +0.0) | 0 became true, 0 became false |
| - multipart | 62.0% (31/50; 48-74) | 62.0% (31/50; 48-74) | +0.0 points (+0.0 to +0.0) | 0 became true, 0 became false |
| All gold passages reached the LLM | 89.5% (170/190; 84-93) | 90.0% (171/190; 85-94) | +0.5 points (+0.0 to +1.6) | 1 became true, 0 became false |
| Wrong refusals (answerable, refused) | 0.0% (0/190; 0-2) | 0.0% (0/190; 0-2) | +0.0 points (+0.0 to +0.0) | 0 became true, 0 became false |
| Correct refusals (unanswerable, refused) | 0.0% (0/110; 0-3) | 0.0% (0/110; 0-3) | +0.0 points (+0.0 to +0.0) | 0 became true, 0 became false |
| Passed to the LLM without full evidence | 43.3% (130/300; 38-49) | 43.0% (129/300; 38-49) | -0.3 points (-1.0 to +0.0) | 0 became true, 1 became false |

### heldout, Plain

| Measure | Before | With IDF | Paired difference | Questions that changed |
|---|---|---|---|---|
| All gold passages found by search | 83.2% (158/190; 77-88) | 83.7% (159/190; 78-88) | +0.5 points (+0.0 to +1.6) | 1 became true, 0 became false |
| - direct | 98.6% (69/70; 92-100) | 100.0% (70/70; 95-100) | +1.4 points (+0.0 to +4.3) | 1 became true, 0 became false |
| - reworded | 92.9% (65/70; 84-97) | 92.9% (65/70; 84-97) | +0.0 points (+0.0 to +0.0) | 0 became true, 0 became false |
| - multipart | 48.0% (24/50; 35-61) | 48.0% (24/50; 35-61) | +0.0 points (+0.0 to +0.0) | 0 became true, 0 became false |
| All gold passages reached the LLM | 83.2% (158/190; 77-88) | 83.7% (159/190; 78-88) | +0.5 points (+0.0 to +1.6) | 1 became true, 0 became false |
| Wrong refusals (answerable, refused) | 1.1% (2/190; 0-4) | 0.5% (1/190; 0-3) | -0.5 points (-1.6 to +0.0) | 0 became true, 1 became false |
| Correct refusals (unanswerable, refused) | 43.6% (48/110; 35-53) | 43.6% (48/110; 35-53) | +0.0 points (+0.0 to +0.0) | 0 became true, 0 became false |
| Passed to the LLM without full evidence | 30.7% (92/300; 26-36) | 30.7% (92/300; 26-36) | +0.0 points (+0.0 to +0.0) | 0 became true, 0 became false |

### heldout, Corrective (score)

| Measure | Before | With IDF | Paired difference | Questions that changed |
|---|---|---|---|---|
| All gold passages found by search | 83.7% (159/190; 78-88) | 84.2% (160/190; 78-89) | +0.5 points (+0.0 to +1.6) | 1 became true, 0 became false |
| - direct | 98.6% (69/70; 92-100) | 100.0% (70/70; 95-100) | +1.4 points (+0.0 to +4.3) | 1 became true, 0 became false |
| - reworded | 94.3% (66/70; 86-98) | 94.3% (66/70; 86-98) | +0.0 points (+0.0 to +0.0) | 0 became true, 0 became false |
| - multipart | 48.0% (24/50; 35-61) | 48.0% (24/50; 35-61) | +0.0 points (+0.0 to +0.0) | 0 became true, 0 became false |
| All gold passages reached the LLM | 83.2% (158/190; 77-88) | 83.7% (159/190; 78-88) | +0.5 points (+0.0 to +1.6) | 1 became true, 0 became false |
| Wrong refusals (answerable, refused) | 1.1% (2/190; 0-4) | 0.5% (1/190; 0-3) | -0.5 points (-1.6 to +0.0) | 0 became true, 1 became false |
| Correct refusals (unanswerable, refused) | 43.6% (48/110; 35-53) | 43.6% (48/110; 35-53) | +0.0 points (+0.0 to +0.0) | 0 became true, 0 became false |
| Passed to the LLM without full evidence | 30.7% (92/300; 26-36) | 30.7% (92/300; 26-36) | +0.0 points (+0.0 to +0.0) | 0 became true, 0 became false |

## Tuning split

### tune, Plain

| Measure | Before | With IDF | Paired difference | Questions that changed |
|---|---|---|---|---|
| All gold passages found by search | 80.0% (76/95; 71-87) | 80.0% (76/95; 71-87) | +0.0 points (+0.0 to +0.0) | 0 became true, 0 became false |
| - direct | 97.1% (34/35; 85-99) | 97.1% (34/35; 85-99) | +0.0 points (+0.0 to +0.0) | 0 became true, 0 became false |
| - reworded | 88.6% (31/35; 74-95) | 88.6% (31/35; 74-95) | +0.0 points (+0.0 to +0.0) | 0 became true, 0 became false |
| - multipart | 44.0% (11/25; 27-63) | 44.0% (11/25; 27-63) | +0.0 points (+0.0 to +0.0) | 0 became true, 0 became false |
| All gold passages reached the LLM | 80.0% (76/95; 71-87) | 80.0% (76/95; 71-87) | +0.0 points (+0.0 to +0.0) | 0 became true, 0 became false |
| Wrong refusals (answerable, refused) | 3.2% (3/95; 1-9) | 3.2% (3/95; 1-9) | +0.0 points (+0.0 to +0.0) | 0 became true, 0 became false |
| Correct refusals (unanswerable, refused) | 43.6% (24/55; 31-57) | 43.6% (24/55; 31-57) | +0.0 points (+0.0 to +0.0) | 0 became true, 0 became false |
| Passed to the LLM without full evidence | 31.3% (47/150; 24-39) | 31.3% (47/150; 24-39) | +0.0 points (+0.0 to +0.0) | 0 became true, 0 became false |

### tune, Corrective (score)

| Measure | Before | With IDF | Paired difference | Questions that changed |
|---|---|---|---|---|
| All gold passages found by search | 83.2% (79/95; 74-89) | 83.2% (79/95; 74-89) | +0.0 points (+0.0 to +0.0) | 0 became true, 0 became false |
| - direct | 97.1% (34/35; 85-99) | 97.1% (34/35; 85-99) | +0.0 points (+0.0 to +0.0) | 0 became true, 0 became false |
| - reworded | 97.1% (34/35; 85-99) | 97.1% (34/35; 85-99) | +0.0 points (+0.0 to +0.0) | 0 became true, 0 became false |
| - multipart | 44.0% (11/25; 27-63) | 44.0% (11/25; 27-63) | +0.0 points (+0.0 to +0.0) | 0 became true, 0 became false |
| All gold passages reached the LLM | 80.0% (76/95; 71-87) | 80.0% (76/95; 71-87) | +0.0 points (+0.0 to +0.0) | 0 became true, 0 became false |
| Wrong refusals (answerable, refused) | 3.2% (3/95; 1-9) | 3.2% (3/95; 1-9) | +0.0 points (+0.0 to +0.0) | 0 became true, 0 became false |
| Correct refusals (unanswerable, refused) | 43.6% (24/55; 31-57) | 43.6% (24/55; 31-57) | +0.0 points (+0.0 to +0.0) | 0 became true, 0 became false |
| Passed to the LLM without full evidence | 31.3% (47/150; 24-39) | 31.3% (47/150; 24-39) | +0.0 points (+0.0 to +0.0) | 0 became true, 0 became false |
