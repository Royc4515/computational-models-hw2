# oral-exam-prep

A Claude skill that prepares for an oral exam (including an AI-run oral exam) on a submitted assignment. Give it the assignment and the submission. It predicts the examiner's questions, writes a question bank ranked by likelihood and difficulty, with hidden answers and each question tied to a line in the submitted code, and runs a mock exam.

The mock exam copies the AI oral-exam format: 3 questions in a row, about 7 minutes and one typed answer each with no follow-ups, adaptive (the next question gets harder, easier or stays the same depending on the last answer), Hebrew or English with switching, and each question shown next to the code excerpt it refers to. It ends with a score and a weak-spots report.

The instructions are in Hebrew (`SKILL.md`). Exam questions are asked in the exam's language.

## Files

| File | What it holds |
|---|---|
| `SKILL.md` | The procedure: modes, collecting materials, analysis, verification, bank, simulation |
| `reference/question-taxonomy.md` | The 10 question types oral examiners use and how to rank how likely each one is |
| `reference/examiner-protocol.md` | Mock-exam rules: exam format, difficulty levels and adaptivity, rubric for written answers, end report, practice log |
| `reference/bank-template.md` | Output format of the question bank |

## Install once, use for every assignment

**Claude Code (any repo):** copy the folder to your user skills directory:

```bash
mkdir -p ~/.claude/skills
cp -r tools/oral-exam-prep ~/.claude/skills/
```

On Windows: copy it to `%USERPROFILE%\.claude\skills\oral-exam-prep`.

**claude.ai / Claude app:** zip the `oral-exam-prep` folder (the zip's top level must be the folder itself) and upload it under Settings > Capabilities > Skills.

## Use

| Command | Mode |
|---|---|
| `/oral-exam-prep בנק` | Build the ranked question bank and save it next to the submission (`docs/oral_exam_prep.md`) |
| `/oral-exam-prep סימולציה` | Realistic mock exam, feedback only at the end |
| `/oral-exam-prep תרגול` | Mock exam with feedback after every answer |
| `/oral-exam-prep חולשות` | Drill only the topics that came out weak in earlier runs |

Attach or point it to the assignment PDF and the submitted code/notebooks. For a pair submission, include the partner's part too.

Example output: [`docs/oral_exam_prep.md`](../../docs/oral_exam_prep.md) (HW2).
