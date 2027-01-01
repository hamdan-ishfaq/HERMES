# Plain versus corrective RAG

Made by `report.py` from `results/`. Method and data: `README.md`.

## Held-out split: retrieval and refusal decisions

| Measure | Plain, no score filter | Plain | Corrective (score) | Corrective (score + LLM grader) |
|---|---|---|---|---|
| Retrieval recall: all gold passages found by search | 89.5% (170/190; 84-93) | 83.2% (158/190; 77-88) | 83.7% (159/190; 78-88) | 83.7% (159/190; 78-88) |
| - direct | 98.6% (69/70; 92-100) | 98.6% (69/70; 92-100) | 98.6% (69/70; 92-100) | 98.6% (69/70; 92-100) |
| - reworded | 100.0% (70/70; 95-100) | 92.9% (65/70; 84-97) | 94.3% (66/70; 86-98) | 94.3% (66/70; 86-98) |
| - multipart | 62.0% (31/50; 48-74) | 48.0% (24/50; 35-61) | 48.0% (24/50; 35-61) | 48.0% (24/50; 35-61) |
| All gold passages reached the LLM (found and not refused) | 89.5% (170/190; 84-93) | 83.2% (158/190; 77-88) | 83.2% (158/190; 77-88) | 61.1% (116/190; 54-68) |
| Wrong refusals (answerable, refused) | 0.0% (0/190; 0-2) | 1.1% (2/190; 0-4) | 1.1% (2/190; 0-4) | 33.2% (63/190; 27-40) |
| - direct | 0.0% (0/70; 0-5) | 1.4% (1/70; 0-8) | 1.4% (1/70; 0-8) | 14.3% (10/70; 8-24) |
| - reworded | 0.0% (0/70; 0-5) | 1.4% (1/70; 0-8) | 1.4% (1/70; 0-8) | 31.4% (22/70; 22-43) |
| - multipart | 0.0% (0/50; 0-7) | 0.0% (0/50; 0-7) | 0.0% (0/50; 0-7) | 62.0% (31/50; 48-74) |
| Correct refusals (unanswerable, refused) | 0.0% (0/110; 0-3) | 43.6% (48/110; 35-53) | 43.6% (48/110; 35-53) | 79.1% (87/110; 71-86) |
| - unanswerable_near | 0.0% (0/70; 0-5) | 12.9% (9/70; 7-23) | 12.9% (9/70; 7-23) | 67.1% (47/70; 56-77) |
| - unanswerable_far | 0.0% (0/40; 0-9) | 97.5% (39/40; 87-100) | 97.5% (39/40; 87-100) | 100.0% (40/40; 91-100) |
| Passed to the LLM without full evidence | 43.3% (130/300; 38-49) | 30.7% (92/300; 26-36) | 30.7% (92/300; 26-36) | 11.3% (34/300; 8-15) |
| Questions retried | 0.0% (0/300; 0-1) | 0.0% (0/300; 0-1) | 16.3% (49/300; 13-21) | 51.3% (154/300; 46-57) |
| Extra LLM calls per question | 0.00 | 0.00 | 0.17 | 1.57 |
| Retrieval seconds, mean | 1.02 | 0.99 | 1.20 | 1.81 |
| Retrieval seconds, median | 1.03 | 0.99 | 1.00 | 1.86 |
| Retrieval seconds, 95th percentile | 1.26 | 1.24 | 2.42 | 2.87 |

Paired difference from plain (95% bootstrap interval):

- Plain, no score filter: recall +6.3 points (+3.2 to +10.0); wrong refusals -1.1 points (-2.6 to +0.0); correct refusals -43.6 points (-52.7 to -34.5); seconds +0.0 s (+0.0 to +0.0)
- Corrective (score): recall +0.5 points (+0.0 to +1.6); wrong refusals +0.0 points (+0.0 to +0.0); correct refusals +0.0 points (+0.0 to +0.0); seconds +0.2 s (+0.2 to +0.3)
- Corrective (score + LLM grader): recall +0.5 points (+0.0 to +1.6); wrong refusals +32.1 points (+25.3 to +38.9); correct refusals +35.5 points (+26.4 to +44.5); seconds +0.8 s (+0.7 to +0.9)

## Held-out sample: generated answers

| Measure | Plain, no score filter | Plain | Corrective (score) | Corrective (score + LLM grader) |
|---|---|---|---|---|
| Answerable: correct | 83.3% (60/72; 73-90) | 76.4% (55/72; 65-85) | 76.4% (55/72; 65-85) | 55.6% (40/72; 44-66) |
| Answerable: wrong answer | 13.9% (10/72; 8-24) | 18.1% (13/72; 11-28) | 18.1% (13/72; 11-28) | 8.3% (6/72; 4-17) |
| Answerable: refused | 2.8% (2/72; 1-10) | 5.6% (4/72; 2-13) | 5.6% (4/72; 2-13) | 36.1% (26/72; 26-48) |
| Unanswerable: refused (correct) | 37.5% (18/48; 25-52) | 70.8% (34/48; 57-82) | 70.8% (34/48; 57-82) | 81.2% (39/48; 68-90) |
| Unanswerable: answered anyway (wrong) | 62.5% (30/48; 48-75) | 29.2% (14/48; 18-43) | 29.2% (14/48; 18-43) | 18.8% (9/48; 10-32) |
| All questions: wrong answers | 33.3% (40/120; 26-42) | 22.5% (27/120; 16-31) | 22.5% (27/120; 16-31) | 12.5% (15/120; 8-20) |
| End-to-end seconds per question, mean | 2.3 | 1.8 | 2.2 | 2.4 |
| LLM calls per question | 1.00 | 0.76 | 1.00 | 2.04 |

Paired difference from plain (95% bootstrap interval):

- Plain, no score filter: correct answers +6.9 points (+0.0 to +15.3); wrong answers (all) +10.8 points (+3.3 to +19.2); correct refusals -33.3 points (-45.8 to -20.8)
- Corrective (score): correct answers +0.0 points (+0.0 to +0.0); wrong answers (all) +0.0 points (+0.0 to +0.0); correct refusals +0.0 points (+0.0 to +0.0)
- Corrective (score + LLM grader): correct answers -20.8 points (-31.9 to -11.1); wrong answers (all) -10.0 points (-15.8 to -4.2); correct refusals +10.4 points (+2.1 to +18.8)

## Tuning split (used to choose the settings; not a test result)

| Measure | Plain | Corrective (score) | Corrective (score + LLM grader) |
|---|---|---|---|
| Retrieval recall: all gold passages found by search | 80.0% (76/95; 71-87) | 83.2% (79/95; 74-89) | 84.2% (80/95; 76-90) |
| - direct | 97.1% (34/35; 85-99) | 97.1% (34/35; 85-99) | 97.1% (34/35; 85-99) |
| - reworded | 88.6% (31/35; 74-95) | 97.1% (34/35; 85-99) | 97.1% (34/35; 85-99) |
| - multipart | 44.0% (11/25; 27-63) | 44.0% (11/25; 27-63) | 48.0% (12/25; 30-67) |
| All gold passages reached the LLM (found and not refused) | 80.0% (76/95; 71-87) | 80.0% (76/95; 71-87) | 65.3% (62/95; 55-74) |
| Wrong refusals (answerable, refused) | 3.2% (3/95; 1-9) | 3.2% (3/95; 1-9) | 28.4% (27/95; 20-38) |
| - direct | 0.0% (0/35; 0-10) | 0.0% (0/35; 0-10) | 8.6% (3/35; 3-22) |
| - reworded | 8.6% (3/35; 3-22) | 8.6% (3/35; 3-22) | 25.7% (9/35; 14-42) |
| - multipart | 0.0% (0/25; 0-13) | 0.0% (0/25; 0-13) | 60.0% (15/25; 41-77) |
| Correct refusals (unanswerable, refused) | 43.6% (24/55; 31-57) | 43.6% (24/55; 31-57) | 76.4% (42/55; 64-86) |
| - unanswerable_near | 11.4% (4/35; 5-26) | 11.4% (4/35; 5-26) | 62.9% (22/35; 46-77) |
| - unanswerable_far | 100.0% (20/20; 84-100) | 100.0% (20/20; 84-100) | 100.0% (20/20; 84-100) |
| Passed to the LLM without full evidence | 31.3% (47/150; 24-39) | 31.3% (47/150; 24-39) | 12.7% (19/150; 8-19) |
| Questions retried | 0.0% (0/150; 0-2) | 18.0% (27/150; 13-25) | 50.0% (75/150; 42-58) |
| Extra LLM calls per question | 0.00 | 0.18 | 1.49 |
| Retrieval seconds, mean | 0.99 | 1.60 | 1.74 |
| Retrieval seconds, median | 0.98 | 1.02 | 1.81 |
| Retrieval seconds, 95th percentile | 1.28 | 2.50 | 2.80 |

Paired difference from plain (95% bootstrap interval):

- Corrective (score): recall +3.2 points (+0.0 to +7.4); wrong refusals +0.0 points (+0.0 to +0.0); correct refusals +0.0 points (+0.0 to +0.0); seconds +0.6 s (+0.2 to +1.3)
- Corrective (score + LLM grader): recall +4.2 points (+1.1 to +8.4); wrong refusals +25.3 points (+16.8 to +33.7); correct refusals +32.7 points (+20.0 to +45.5); seconds +0.8 s (+0.6 to +0.9)
