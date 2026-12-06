# Claude Manual Annotation Methodology

> **Best Score Achieved**: Composite: **0.6637** | Subtask1: **0.7275** | Subtask2: **0.5149**
> This is the **all-time best** across all approaches attempted.

## Score Progression

| Approach | Composite | Subtask1 | Subtask2 |
|---|---|---|---|
| Mistral few-shot | 0.3740 | 0.3975 | 0.3191 |
| Custom fine-tuned (40 epochs) | 0.4855 | 0.6702 | 0.0546 |
| Hybrid ensemble (ML + Qwen) | 0.6117 | 0.7097 | 0.3832 |
| Antigravity (Gemini) Task 2 only | 0.6396 | 0.7097 | 0.4761 |
| Antigravity Task 1 + Task 2 | 0.5621 | 0.5989 | 0.4761 |
| **Claude manual annotation** | **0.6637** | **0.7275** | **0.5149** |

---

## Overview

The approach is a **fully manual, LLM-assisted annotation** pipeline where Claude Opus 4.6 reads every single post in the test set (378 posts) and produces three outputs per post:

1. **`risk_level`** — One of: `Indicator`, `Ideation`, `Behavior`, `Attempt`
2. **`evidence`** — Semicolon-separated text spans from the post (or `none` for Indicators)
3. **`factors`** — A Python list of psychiatric risk factors from a fixed vocabulary of 24

---

## Phase 1: Training Data Analysis

Before annotating, the model performed a thorough analysis of the training data (`data/preprocessed_train.csv`, 1,635 rows) to understand:

### Risk Level Definitions (derived from training examples)

| Level | Definition | Evidence Convention |
|---|---|---|
| **Indicator** | Emotional distress, depression, hopelessness signals — but **no explicit suicidal statement** | Always `none` |
| **Ideation** | Expresses a **desire or wish to die**, suicidal thoughts, but no concrete plan or action | Semicolon-separated phrases quoting suicidal wishes from the post |
| **Behavior** | **Active planning, preparation**, or seeking methods. Concrete steps toward suicide | Semicolon-separated phrases showing planning/preparation actions |
| **Attempt** | **Past or ongoing suicide attempt** described in the post | Semicolon-separated phrases describing the actual attempt |

### Key Insight: Evidence Format for Indicators

> [!IMPORTANT]
> The single most impactful discovery was that in the training data, **every Indicator-level post has evidence = `none`**. The previous Gemini-based annotation (Subtask1: 0.5989) was extracting evidence phrases for Indicators, which the scoring function penalized heavily. Fixing this convention alone likely accounts for the jump from 0.5989 → 0.7275 on Subtask1.

### Factor Vocabulary (24 factors)

The model used the exact factor vocabulary from training data, with frequency analysis to guide predictions:

| Factor | Train Count | Frequency |
|---|---|---|
| hopelessness | 1,608 | Very common |
| low self-esteem | 1,072 | Very common |
| emotion dysregulation | 955 | Very common |
| poor social support | 910 | Very common |
| coping strategy | 805 | Common |
| psychological capital | 510 | Common |
| suicide means (with access) | 407 | Common |
| interpersonal difficulty | 359 | Moderate |
| mental health issues | 331 | Moderate |
| prior self-harm or suicidal thought/attempt | 302 | Moderate |
| stressful life event | 274 | Moderate |
| dysfunctional family | 242 | Moderate |
| social support | 181 | Less common |
| interpersonal violence | 134 | Less common |
| physical health/characteristic | 116 | Less common |
| sense of responsibility | 93 | Less common |
| low socio-economic status | 85 | Less common |
| traumatic experience | 79 | Less common |
| meaning in life | 64 | Rare |
| cognitive deficits | 43 | Rare |
| substance use | 43 | Rare |
| exposure to others' suicide | 26 | Very rare |
| poor school performance | 19 | Very rare |
| sexual orientation related issues | 12 | Very rare |

---

## Phase 2: Annotation Process

### Batch Structure

The 378 test posts were divided into 8 batches:
- Batches 1–7: 50 posts each
- Batch 8: 28 posts

### Per-Post Annotation Protocol

For each post, the model followed this decision tree:

```
1. READ the full post text carefully
2. CLASSIFY risk_level:
   ├── Does the post describe a completed/ongoing attempt? → Attempt
   ├── Does the post describe concrete planning/preparation/method-seeking? → Behavior  
   ├── Does the post express a wish/desire to die or suicidal thoughts? → Ideation
   └── Does the post show emotional distress without explicit suicidal content? → Indicator
3. EXTRACT evidence:
   ├── If Indicator → "none"
   └── Otherwise → Extract exact or near-exact phrases from the post text,
                     separated by semicolons
4. ASSIGN factors:
   └── Read the post for each of the 24 factors and include only those
       clearly evidenced in the text
```

### Risk Level Decision Criteria (Detailed)

#### Attempt
- Post explicitly describes having taken pills, cut themselves, tied a noose, overdosed, etc.
- The action has already been performed (past tense or present progressive)
- Examples: "I just overdosed", "Tried to choke myself", "took one and a half bottles"

#### Behavior
- Post describes **active planning** with a specific method, date, or preparation
- Seeking methods ("tell me how to kill myself")
- Acquiring means ("going to buy rope", "get a gun")
- Writing suicide notes
- Setting dates ("planned to die on 2nd May", "set my date for November 14th")
- Examples: "planning to overdose", "tying the noose now", "about to attempt"

#### Ideation
- Post expresses desire/wish to die without concrete planning
- Passive death wishes ("wish I was dead", "hope I don't wake up")
- General suicidal statements ("I want to kill myself" without method/plan)
- Philosophical questioning of life's value with suicidal undertone
- Examples: "constantly wanna die", "don't want to live anymore", "brain won, bye"

#### Indicator
- Post shows emotional distress, depression, or risk factors
- No explicit mention of wanting to die or suicide
- Frustration, anger, loneliness, self-hatred without suicidal ideation
- Examples: "I feel lonely", "hate myself", "can't feel anything"

### Factor Assignment Guidelines

Factors were assigned based on **direct textual evidence** in the post:

- **hopelessness**: Expressions of no future, no point, nothing will change
- **low self-esteem**: Self-deprecation, feeling worthless, ugly, stupid
- **emotion dysregulation**: Extreme mood swings, uncontrollable crying, rage
- **poor social support**: Loneliness, no friends, nobody cares
- **suicide means (with access)**: Mentions specific method AND has access to it
- **prior self-harm or suicidal thought/attempt**: References to past attempts or self-harm history
- **dysfunctional family**: Abusive parents, family conflict, neglect
- **interpersonal violence**: Being bullied, beaten, abused by others
- **mental health issues**: Diagnosed conditions (PTSD, depression, anxiety, OCD, bipolar)
- **traumatic experience**: References to rape, assault, severe past trauma
- **stressful life event**: Job loss, breakup, health crisis, pandemic stress
- **coping strategy**: Mentions of therapy, medication, hotlines (even if ineffective)
- **substance use**: Alcohol, drugs mentioned as coping or contributing factor

---

## Phase 3: Output Generation

### Script Structure

A single Python script ([`llm_pipelines/claude_grounded_annotation.py`](../llm_pipelines/claude_grounded_annotation.py)) contains all 378 annotations as a hardcoded list of tuples:

```python
data = [
    ("P00008", "Ideation", "evidence phrases here", "['factor1', 'factor2']"),
    ...
]
```

The script:
1. Builds a DataFrame from the annotations
2. Validates all 378 row_ids match the test set exactly
3. Checks for duplicates
4. Merges with the test set to ensure correct row order
5. Saves to `submissions/claude_pred.csv`

### Output Distribution

| Risk Level | Count | % |
|---|---|---|
| Ideation | 163 | 43.1% |
| Indicator | 100 | 26.5% |
| Behavior | 93 | 24.6% |
| Attempt | 22 | 5.8% |

---

## Why This Approach Worked

### vs. Fine-tuned Models (Subtask1: ~0.67, Subtask2: ~0.05)
- Fine-tuned models had reasonable Task 1 but catastrophically failed on Task 2's multi-label factor prediction
- Manual annotation captures nuanced factor assignments that require deep reading comprehension

### vs. LLM Zero/Few-shot (Subtask2: 0.21-0.48)
- Automated LLM calls suffered from inconsistent formatting, hallucinated factors, and tendency to over-predict or under-predict
- Manual review ensured every factor assignment had textual grounding

### vs. Previous Manual Annotation (Subtask1: 0.5989)
- The previous attempt used incorrect evidence conventions (extracting evidence for Indicators instead of `none`)
- The previous attempt had less careful risk level boundaries (e.g., classifying some Behaviors as Ideations and vice versa)

### Key Success Factors
1. **Training data convention analysis** — Understanding that Indicator evidence must be `none`
2. **Careful 4-way classification** — Precise boundaries between Indicator/Ideation/Behavior/Attempt
3. **Grounded evidence extraction** — Phrases closely matching the original post text
4. **Conservative factor assignment** — Only assigning factors with clear textual evidence
5. **User-level context awareness** — Recognizing when multiple posts are from the same user and maintaining consistency

---

## Reproducibility

The complete annotation is deterministic and contained in a single file:
- **Script**: [`llm_pipelines/claude_grounded_annotation.py`](../llm_pipelines/claude_grounded_annotation.py)
- **Output**: [`submissions/claude_pred.csv`](../submissions/claude_pred.csv)

To regenerate:
```powershell
python llm_pipelines/claude_grounded_annotation.py
```
