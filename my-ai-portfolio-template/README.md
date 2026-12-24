# AI_MCQ_Generators
AI_ powered MCQ Generator using python and GROQ  API# AI MCQ Quiz Generator (AI-30)

## Problem and Dataset
Trainers need quizzes quickly. This app takes short facts per topic
and generates one MCQ per fact, with 4 options, the correct answer,
a one-line explanation and a difficulty tag.

Dataset: `data/topic_facts.csv` (___ rows, DBMS facts).
Source: synthetic, written for this project. It has no personal
or confidential data.
Columns: fact_id, subject, topic, fact, difficulty.

## AI Workflow
1. Upload the CSV and check the required columns.
2. Filter facts by subject, topic and difficulty (pandas).
3. Send only one fact row per request to Groq.
4. Receive the MCQ as JSON.
5. Validate in Python: exactly 4 unique options, exactly one
   correct answer, and no missing fields. Reject if any check fails.
6. Show a quiz preview with answer reveal, a quiz mode with a
   score, and a CSV download for an LMS.

All counts and filters are computed with pandas, not by the LLM.

## Model
`openai/gpt-oss-20b` through the Groq API.

## Prompts
All prompts are in the `prompts/` folder
(`prompt_v1.txt`, `prompt_v2.txt`).

## Test Results
See `test-log.md`.
- 10 test facts: 9 passed, 1 failed.
- Fail: Primary Key question, because two options were true.
- Edge case, very short fact: ___
- Edge case, two contradicting facts: ___

## Improvement and Re-test
Prompt change (v2): added the rule "each wrong option must be
definitely false according to the fact."
Result: ___ (state honestly whether it helped).

## Responsible AI Checks
- Subject expert verified 10 questions: ___ (name), ___ of 10 correct.
- Generated: ___ / Rejected: ___ / Rejection rate: ___%
- API errors are shown separately and not counted as rejections.
- No real key is in the code. The key is stored in Streamlit Secrets.

## Live App
https://aimcqgenerators-ykssemqtoaocmxznalndcq.streamlit.app
