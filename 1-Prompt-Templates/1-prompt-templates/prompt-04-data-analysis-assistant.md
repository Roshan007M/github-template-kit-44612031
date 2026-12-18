# Prompt 04: Data Analysis Assistant

## Objective
Ask AI to interpret a small dataset while separating supplied data from assumptions.

## Before
`Analyse this timesheet data.`

## After
```text
ROLE: You are a careful data analyst.
TASK: Interpret this illustrative timesheet summary for a project manager.
DATA:
Project A: 80 budget hours, 72 logged hours.
Project B: 100 budget hours, 115 logged hours.
Project C: 60 budget hours, 45 logged hours.
REQUIREMENTS:
1. Calculate utilisation = logged hours / budget hours × 100.
2. Calculate remaining hours = budget hours - logged hours.
3. Identify projects below or above budget.
4. Show calculations in a table.
5. Do not invent missing data or treat this example as real company data.
6. Explain that negative remaining hours indicate an overrun.
7. Do not make claims about employee performance.
OUTPUT: Results table followed by a short management summary.
```

## Sample AI output
These results are calculated from the illustrative figures in the prompt.

| Project | Budget (h) | Logged (h) | Utilisation | Remaining (h) | Interpretation |
|---|---:|---:|---:|---:|---|
| Project A | 80 | 72 | 90% | 8 | Below budget |
| Project B | 100 | 115 | 115% | -15 | 15 hours over budget |
| Project C | 60 | 45 | 75% | 15 | Below budget |

**Management summary:** Project B is above its planned budget by 15 hours and may need a scope or estimate review. Projects A and C are currently below their stated budgets. These figures describe project-level effort only and do not establish the cause of the variance.

## Self-evaluation
**10/10.** The prompt supplies explicit data, formulas, interpretation rules and limits on unsupported conclusions. This is a self-assessment.

## What improved
The revised prompt defines the input, calculations, output structure and responsible interpretation.

## Verification
The figures are fictional examples. For a real analysis, validate the source data and independently check calculations.
