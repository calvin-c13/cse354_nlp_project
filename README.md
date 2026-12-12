# Quiz generation from student notes

Naseeha Masub and Calvin Chau · CSE 354

The [Jupyter notebook](NLP_Quiz_Generation_Project.ipynb) turns English notes into four-choice practice questions. It compares four ways of decoding FLAN-T5 output while keeping the passages, intended answers, question prompt and default distractors fixed.

[Example quiz](NLP_Quiz_Project/notes_e2ce5f85d867/run_feed96335b00/quiz_greedy.txt) · [Answer key](NLP_Quiz_Project/notes_e2ce5f85d867/run_feed96335b00/quiz_greedy_answers.txt) · [Saved results](NLP_Quiz_Project/notes_e2ce5f85d867/run_feed96335b00/final_results.csv)

## Source and project files

The [original project repository](https://github.com/calvin-c13/cse354_nlp_project) starts with the team's [initial notebook](https://github.com/calvin-c13/cse354_nlp_project/commit/bb42828f65ccc8b8aeb16120900c78953175bc2a). The Git history shows the implementation developing in this notebook. No separate upstream codebase is identified in the repository.

All project code is in `NLP_Quiz_Generation_Project.ipynb`. The following functions and notebook cells were added or developed during the project.

| Component | Functions and changes |
| --- | --- |
| Input | `split_notes` segments paragraphs and sentences into passages of up to 100 words. The input cell supports a notes file or a text widget. |
| Answer selection | `extract_candidates` filters spaCy entities and noun phrases. `overlapping_keys` checks for overlapping terms. The TF-IDF cell ranks candidates and selects up to two targets per passage. |
| Distractors | `pick_distractors` uses embedding similarity, term type, length and passage membership to choose three alternatives. Its nested `middle_band` helper trims 15% from each end of a similarity ranking, rounded down. `generate_model_distractors` implements the optional model-based mode. |
| Generation | `evidence_for` finds the first sentence containing the target, falling back to the passage. `generate_question` builds the prompt. `generate_text` tokenizes, generates and decodes the output. |
| Screening | `question_status` checks question formatting, answer leakage and answer recovery. Its nested `normalized` helper compares lemmatized answers. The generation loop also checks for missing or duplicate choices and caches attempts. |
| Quiz and review | `shuffled_choices` randomizes options. `save_review_template` creates review sheets. `read_scored_file` joins scores to keys and `numeric_scores` validates ratings. The reporting cells aggregate scores by decoding setting. |

Other files contain data or documentation and have no functions.

- [final_notes.txt](final_notes.txt) contains the evaluation input. The notebook saves the last input in `NLP_Quiz_Project/last_notes.txt`.
- [prompts.txt](prompts.txt) contains the exact question, verification and optional distractor templates. The notebook defines them inline. Edit the notebook to change runtime prompts. For questions, `{passage}` receives the selected evidence.
- [Dataset folder](NLP_Quiz_Project/notes_e2ce5f85d867/) contains the original notes, passages, answer targets and dataset summary.
- [Experiment folder](NLP_Quiz_Project/notes_e2ce5f85d867/run_feed96335b00/) contains generated questions, quiz exports, automatic scores, review sheets, answer keys, completed ratings and summaries.

## Models and training

All four settings use pretrained [FLAN-T5-base](https://huggingface.co/google/flan-t5-base) for generation and answer verification. [spaCy en_core_web_sm](https://spacy.io/models/en#en_core_web_sm) extracts terms. [all-MiniLM-L6-v2](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2) embeds terms for the default distractor pool.

There is no training or fine-tuning step, project-trained checkpoint or training split. TF-IDF is fitted on the input passages. The [evaluation notes](final_notes.txt) are shared across all decoding settings.

## Software and installation

The saved notebook records Python 3.13.5. Its pinned packages are Transformers 4.57.1, spaCy 3.8.11 and Sentence Transformers 5.1.2. Other dependencies are unpinned. The commands below use JupyterLab and a virtual environment on macOS or Linux. Internet access is needed for the initial package and model downloads.

```bash
git clone https://github.com/calvin-c13/cse354_nlp_project.git
cd cse354_nlp_project
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install jupyterlab ipykernel ipywidgets torch pandas scikit-learn sentencepiece click "transformers==4.57.1" "spacy==3.8.11" "sentence-transformers==5.1.2"
python -m spacy download en_core_web_sm
python -m jupyterlab NLP_Quiz_Generation_Project.ipynb
```

Select the virtual environment's Python kernel. The first installation cell can be skipped after running the commands above. FLAN-T5 uses CUDA when PyTorch detects it and otherwise runs on CPU. The embedding encoder runs on CPU. A GPU is optional.

## Run the baseline and comparison systems

From an existing checkout, launch from the repository root so relative paths resolve correctly.

```bash
source .venv/bin/activate
python -m jupyterlab NLP_Quiz_Generation_Project.ipynb
```

1. Run the imports and Sections 1–3 in order. Leave `use_final_dataset = True` and `distractor_mode = "pool"` to reproduce the comparison. For custom notes, run the text widget, paste the notes and set `use_final_dataset = False` before running the input cell.
2. The generation loop runs **all four settings** for every target. It uses base seed 42 plus the target index and a limit of 48 new question tokens. The supplied 40 passages yield 80 targets and 320 attempts.
3. In the quiz cell, set `quiz_setup` to a key below. Set `take_quiz_now = False` for export only. Rerun just this cell to export another setting. This selector changes the quiz, not the experiment.
4. Inspect `all_generated_questions.csv` for individual outputs and rejection reasons, and `automatic_evaluation.csv` for pass counts. Outputs go under `NLP_Quiz_Project/notes_<hash>/run_<hash>/`. Local per-attempt JSON files let interrupted runs resume. The repository includes summary CSVs but omits these caches.

| Setting | Quiz key | Decoding |
| --- | --- | --- |
| Greedy baseline | `greedy` | One beam, sampling off |
| Beam search | `beam_4` | Four beams, sampling off |
| Sampling | `sample_0.7` | Temperature 0.7, top-p 0.9, top-k 0 |
| Sampling | `sample_1.0` | Temperature 1.0, top-p 0.9, top-k 0 |

## Score a new run

1. Run Section 4 to create the blinded review sheets. Keep the key files closed during review. Preserve all IDs.
2. In `review_sheet.csv`, select A–D, NONE or MULTIPLE, score relevance 0 or 1, count plausible distractors from 0 to 3 and add a comment. Save as `review_scored.csv` in the same run folder.
3. If `diversity_review.csv` exists, mark `distinct_facts` as 1 for two different supported facts and 0 otherwise. Save as `diversity_scored.csv`.
4. Run the scoring cell and Section 5 to produce `setup_comparison.csv` and `final_results.csv`. The last diagnostic cell explicitly resets `run_dir` to the archived experiment. For a new run, remove that assignment or update its path before executing the cell.

Use fresh reviews when generated questions or choice order change. Matching review IDs alone cannot establish that an old score applies to a new question.

## Check the saved results without loading models

Run this from the repository root with Python 3. It uses only the standard library and checks the archived review counts and answer matches against the reported figures.

```bash
python3 - <<'PY'
import csv
from pathlib import Path

folder = Path("NLP_Quiz_Project/notes_e2ce5f85d867/run_feed96335b00")
def rows(name):
    with (folder / name).open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))

keys = {r["review_id"]: r for r in rows("review_key.csv")}
reviews = rows("review_scored.csv")
assert len(reviews) == len(keys) == 52
assert {r["review_id"] for r in reviews} == set(keys)
for result in rows("final_results.csv"):
    setup = result["setup"]
    group = [r for r in reviews if keys[r["review_id"]]["setup"] == setup]
    correct = sum(r["reviewer_answer"].strip().upper() == keys[r["review_id"]]["key_letter"] for r in group)
    assert len(group) == int(result["reviewed"]) == int(result["passed"])
    assert round(100 * correct / len(group), 1) == float(result["accuracy_pct"])
    assert round(100 * correct / int(result["total_attempts"]), 2) == float(result["accurate_yield_pct"])
    print(setup, correct, "correct out of", len(group), "reviewed")
PY
```

| Setting | Passed and reviewed / 80 | Answer matches | Accuracy among reviewed | Accurate yield per attempt |
| --- | ---: | ---: | ---: | ---: |
| Greedy | 10 | 4 | 40.0% | 5.00% |
| Beam search | 14 | 11 | 78.6% | 13.75% |
| Sampling 0.7 | 13 | 5 | 38.5% | 6.25% |
| Sampling 1.0 | 15 | 2 | 13.3% | 2.50% |

An answer match means the reviewer selected the intended letter. Accuracy uses reviewed questions as its denominator. Accurate yield uses all attempts, including rejected questions. These figures describe the saved run. Model revisions, software versions and hardware can affect fresh generations.
