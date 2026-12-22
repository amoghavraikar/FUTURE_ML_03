# FUTURE_ML_03 — Resume / Candidate Screening System

## Overview
Built an NLP resume screening and candidate ranking pipeline using `Resume.csv` (2,484 rows loaded, 2,483 cleaned resumes across multiple job categories).

## Approach
- Cleaned resume text by stripping HTML tags, URLs, emails, and extra whitespace (`clean_resume`).
- Extracted technical skills using a configurable `SKILL_BANK` and compared candidates against a target Junior Data Scientist / ML Engineer job description.
- Ranked candidates using a composite score: **0.65 × TF-IDF Cosine Similarity + 0.35 × Skill Match Ratio**, and listed matched vs. missing required skills per candidate.
- Trained an optional `LinearSVC` role-classification baseline on `Category` labels (80/20 stratified split).

## Results
- **Resumes Ranked:** 2,483 (max composite `fit_score`: **0.2823**, mean: **0.0104**)
- **Role Classifier Baseline (`LinearSVC`):** **72.43% Accuracy** | **0.6835 Macro F1**

![Task 3: Top 15 Ranked Candidates](task3_top_candidates.png)

## Key Takeaways & Limitations
- Skill coverage is sparse with the starter `SKILL_BANK` (only 194 of 2,483 resumes matched at least one required skill), so expanding synonyms (e.g., `ml`, `sklearn`, `bi`, `data analysis`) would improve recall.
- Off-domain categories (such as `AGRICULTURE`, `AUTOMOBILE`, and `CONSULTANT`) ranked ahead of `INFORMATION-TECHNOLOGY` on the unfiltered corpus; applying a role/category filter helps narrow shortlists.

## Files
- `Task3.ipynb` — Complete preprocessing, ranking, evaluation, and export notebook
- `task3_candidate_rankings.csv` — Ranked candidates with similarity, skill match, and missing skills
- `task3_top_candidates.png` — Bar chart of the top 15 ranked candidates
