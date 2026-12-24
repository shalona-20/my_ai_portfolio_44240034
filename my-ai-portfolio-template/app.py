import os
import json
import pandas as pd
import streamlit as st

from dotenv import load_dotenv
from groq import Groq
load_dotenv()

api_key = os.getenv("GROQ_API_KEY")

if not api_key:
    st.error("Groq API key not found. Check your .env file.")
    st.stop()

client = Groq(api_key=api_key)

# --------------------------------------------------
# 1. PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="AI MCQ Quiz Generator",
    page_icon="🧠",
    layout="wide"
)

load_dotenv()

REQUIRED_COLUMNS = [
    "fact_id",
    "subject",
    "topic",
    "fact",
    "difficulty"
]

MODEL = os.getenv(
    "GROQ_MODEL",
    "llama-3.3-70b-versatile"
)


# --------------------------------------------------
# 2. CUSTOM STREAMLIT UI
# --------------------------------------------------

st.markdown("""
<style>
    .main-title {
        font-size: 34px;
        font-weight: 800;
        color: #3657A7;
    }

    .subtitle {
        color: #777777;
        font-size: 16px;
    }

    .metric-card {
        background-color: #F0F4FF;
        padding: 18px;
        border-radius: 12px;
        text-align: center;
    }

    .question-card {
        background-color: #F5F7FC;
        padding: 18px;
        border-radius: 12px;
        margin-bottom: 12px;
    }

    div.stButton > button[kind="primary"] {
        background-color: #3657A7;
        border-radius: 8px;
    }
</style>
""", unsafe_allow_html=True)


# --------------------------------------------------
# 3. HEADER
# --------------------------------------------------

st.markdown(
    '<div class="main-title">🧠 AI MCQ Quiz Generator</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">Generate intelligent multiple-choice '
    'questions from topic-wise facts using Groq AI.</div>',
    unsafe_allow_html=True
)

st.write("")


# --------------------------------------------------
# 4. SESSION STATE
# --------------------------------------------------

if "generated_questions" not in st.session_state:
    st.session_state.generated_questions = []

if "rejected_questions" not in st.session_state:
    st.session_state.rejected_questions = []

if "quiz_result" not in st.session_state:
    st.session_state.quiz_result = None



# --------------------------------------------------
# 5. GROQ API KEY
# --------------------------------------------------

def get_api_key():

    key = os.getenv("GROQ_API_KEY")

    if not key:
        try:
            key = st.secrets.get("GROQ_API_KEY")
        except Exception:
            key = None

    return key


# --------------------------------------------------
# 6. CSV VALIDATION
# --------------------------------------------------

def validate_dataset(df):

    if df.empty:
        return False, "The uploaded CSV is empty."

    missing_columns = [
        col for col in REQUIRED_COLUMNS
        if col not in df.columns
    ]

    if missing_columns:
        return False, (
            "Missing required columns: "
            + ", ".join(missing_columns)
        )

    if df[REQUIRED_COLUMNS].isnull().any().any():
        return False, (
            "Some required fields contain empty values. "
            "Please correct the CSV and upload again."
        )

    for col in REQUIRED_COLUMNS:
        df[col] = df[col].astype(str).str.strip()

    if (df[REQUIRED_COLUMNS] == "").any().any():
        return False, "Empty values found in required columns."

    if df["fact_id"].duplicated().any():
        return False, "Duplicate fact_id values found."

    allowed_difficulties = ["Easy", "Medium", "Hard"]

    df["difficulty"] = df["difficulty"].str.title()

    invalid_difficulty = ~df["difficulty"].isin(
        allowed_difficulties
    )

    if invalid_difficulty.any():
        return False, (
            "Difficulty must be Easy, Medium or Hard."
        )

    return True, "Dataset validated successfully."


# --------------------------------------------------
# 7. LOAD DEFAULT DATASET
# --------------------------------------------------

def load_default_dataset():

    possible_files = [
        "data/topic_facts.csv",
        "topic_facts.csv",
        "data.csv"
    ]

    for file in possible_files:

        if os.path.exists(file):
            try:
                return pd.read_csv(file), file
            except Exception as e:
                st.error(f"Could not read {file}: {e}")
                return None, None

    return None, None


# --------------------------------------------------
# 8. AI MCQ GENERATION
# --------------------------------------------------

def generate_mcq(client, fact_row):

    prompt = f"""
You are an expert educational MCQ question generator.

Generate exactly ONE multiple-choice question using
the educational fact provided below.

FACT DETAILS:

Subject: {fact_row['subject']}
Topic: {fact_row['topic']}
Difficulty: {fact_row['difficulty']}
Verified Fact: {fact_row['fact']}

STRICT REQUIREMENTS:

1. Generate exactly one clear question.
2. Generate exactly four unique answer options.
3. There must be exactly one correct answer.
4. The correct answer MUST be supported by the given fact.
5. Create three plausible distractors.
6. Distractors must be clearly incorrect when checked
   against the given fact.
7. Do not create silly or unrelated options.
8. Write a one-line explanation for the correct answer.
9. Do not introduce unsupported information.
10. Return valid JSON only.

OUTPUT JSON FORMAT:

{{
    "question": "Question text",
    "options": [
        "Option 1",
        "Option 2",
        "Option 3",
        "Option 4"
    ],
    "correct_answer": "Exact correct option text",
    "explanation": "One-line explanation."
}}

Do not include Markdown or any text outside JSON.
"""

    response = client.chat.completions.create(
        model=MODEL,
        messages=[
            {
                "role": "system",
                "content": (
                    "You generate accurate educational MCQs. "
                    "Follow the required JSON structure exactly."
                )
            },
            {
                "role": "user",
                "content": prompt
            }
        ],
        temperature=0.2,
        max_tokens=600,
        response_format={"type": "json_object"}
    )

    result = response.choices[0].message.content

    return json.loads(result)


# --------------------------------------------------
# 9. VALIDATE AI RESPONSE
# --------------------------------------------------

def validate_mcq(data, fact_row):

    required_keys = [
        "question",
        "options",
        "correct_answer",
        "explanation"
    ]

    if not isinstance(data, dict):
        raise ValueError("AI output is not a JSON object.")

    for key in required_keys:
        if key not in data:
            raise ValueError(f"Missing field: {key}")

    question = data["question"]
    options = data["options"]
    answer = data["correct_answer"]
    explanation = data["explanation"]

    if not isinstance(question, str) or not question.strip():
        raise ValueError("Question is empty.")

    if not isinstance(options, list) or len(options) != 4:
        raise ValueError("Exactly four options are required.")

    if not all(
        isinstance(option, str) and option.strip()
        for option in options
    ):
        raise ValueError("An option is empty or invalid.")

    if len(set(option.strip().casefold() for option in options)) != 4:
        raise ValueError("Duplicate options found.")

    if not isinstance(answer, str) or not answer.strip():
        raise ValueError("Correct answer is missing.")

    if answer.strip().casefold() not in [
        option.strip().casefold() for option in options
    ]:
        raise ValueError(
            "Correct answer is not present in the options."
        )

    if not isinstance(explanation, str) or not explanation.strip():
        raise ValueError("Explanation is missing.")

    if not isinstance(fact_row["fact"], str) or not fact_row["fact"].strip():
        raise ValueError("Source fact is missing.")

    # Store the exact option spelling in the answer field.
    answer = next(
        option for option in options
        if option.strip().casefold() == answer.strip().casefold()
    )

    return {
        "fact_id": fact_row["fact_id"],
        "subject": fact_row["subject"],
        "topic": fact_row["topic"],
        "difficulty": fact_row["difficulty"],
        "question": question.strip(),
        "options": [option.strip() for option in options],
        "correct_answer": answer,
        "explanation": explanation.strip()
    }


# --------------------------------------------------
# 10. DATASET UPLOAD AND PREVIEW
# --------------------------------------------------

st.sidebar.title("⚙️ Dataset Settings")

uploaded_file = st.sidebar.file_uploader(
    "Upload your CSV dataset",
    type=["csv"]
)

if uploaded_file is not None:

    try:
        df = pd.read_csv(uploaded_file)
        source_name = uploaded_file.name
    except Exception as e:
        st.error(f"CSV reading error: {e}")
        st.stop()

else:

    df, source_name = load_default_dataset()

if df is None:
    st.warning(
        "Please upload a CSV file containing the required columns."
    )
    st.stop()
# Clean incomplete rows from the uploaded dataset
before_count = len(df)

df = df.dropna(subset=REQUIRED_COLUMNS).copy()

for col in REQUIRED_COLUMNS:
    df[col] = df[col].astype(str).str.strip()

df = df[
    (df[REQUIRED_COLUMNS] != "").all(axis=1)
].copy()

removed_count = before_count - len(df)

if removed_count > 0:
    st.warning(
        f"{removed_count} incomplete row(s) skipped."
    )
valid, message = validate_dataset(df)


if not valid:
    st.error(message)
    st.stop()

st.success(f"✓ {message} | Source: {source_name}")


# --------------------------------------------------
# 11. DATASET METRICS
# --------------------------------------------------

c1, c2, c3 = st.columns(3)

c1.metric("Total Facts", len(df))
c2.metric("Subjects", df["subject"].nunique())
c3.metric("Topics", df["topic"].nunique())

with st.expander("📂 Preview Uploaded Dataset", expanded=True):

    st.dataframe(
        df,
        use_container_width=True,
        hide_index=True
    )


# --------------------------------------------------
# 12. FILTERS
# --------------------------------------------------

st.divider()

st.header("🔎 Select Facts for MCQ Generation")

col1, col2, col3 = st.columns(3)

with col1:
    subjects = st.multiselect(
        "Select Subject",
        sorted(df["subject"].unique()),
        default=sorted(df["subject"].unique())
    )

filtered = df[df["subject"].isin(subjects)]

with col2:
    topics = st.multiselect(
        "Select Topic",
        sorted(filtered["topic"].unique()),
        default=sorted(filtered["topic"].unique())
    )

filtered = filtered[filtered["topic"].isin(topics)]

with col3:
    difficulties = st.multiselect(
        "Select Difficulty",
        ["Easy", "Medium", "Hard"],
        default=["Easy", "Medium", "Hard"]
    )

filtered = filtered[
    filtered["difficulty"].isin(difficulties)
]

st.info(
    f"📌 {len(filtered)} facts match your selected filters."
)


# --------------------------------------------------
# 13. GENERATE MCQS
# --------------------------------------------------

st.divider()

st.header("✨ Generate AI Questions")

if not filtered.empty:

    max_facts = len(filtered)

    number_of_facts = st.number_input(
        "Number of facts to generate MCQs from",
        min_value=1,
        max_value=max_facts,
        value=min(10, max_facts),
        step=1
    )

    st.caption(
        "One MCQ will be requested for each selected fact."
    )

    if st.button(
        "🚀 Generate MCQs",
        type="primary",
        use_container_width=True
    ):

        api_key = get_api_key()

        if not api_key:
            st.error(
                "GROQ_API_KEY not found. "
                "Please check your .env file."
            )
            st.stop()

        client = Groq(api_key=api_key)

        selected_facts = filtered.head(
            int(number_of_facts)
        )

        generated = []
        rejected = []

        progress = st.progress(0)
        status = st.empty()

        total = len(selected_facts)

        for index, (_, fact_row) in enumerate(
            selected_facts.iterrows()
        ):

            status.write(
                f"Generating MCQ {index + 1} of {total}..."
            )

            try:

                ai_data = generate_mcq(
                    client,
                    fact_row
                )

                validated_data = validate_mcq(
                    ai_data,
                    fact_row
                )

                generated.append(validated_data)

            except Exception as e:

                rejected.append({
                    "fact_id": fact_row["fact_id"],
                    "reason": str(e)
                })

            progress.progress(
                (index + 1) / total
            )

        st.session_state.generated_questions = generated
        st.session_state.rejected_questions = rejected
        st.session_state.quiz_result = None

        status.empty()
        progress.empty()

        st.success(
            f"Generation completed! "
            f"{len(generated)} questions accepted."
        )

        if rejected:
          st.warning(
            f"{len(rejected)} questions rejected."
          )

        st.rerun()

else:
    st.warning("No facts match the selected filters.")

if st.session_state.rejected_questions:
    with st.expander("View rejected questions", expanded=True):
        st.dataframe(
            pd.DataFrame(st.session_state.rejected_questions),
            use_container_width=True
        )
        
# --------------------------------------------------
# 14. QUESTION PREVIEW
# --------------------------------------------------

questions = st.session_state.generated_questions

st.divider()

st.header("📖 Quiz Preview")

if questions:

    st.metric(
        "Successfully Generated MCQs",
        len(questions)
    )

    for index, q in enumerate(questions):

        with st.container(border=True):

            st.markdown(
                f"**Question {index + 1}** "
                f"· {q['subject']} · {q['topic']}"
            )

            st.caption(
                f"Difficulty: {q['difficulty']} "
                f"| Fact ID: {q['fact_id']}"
            )

            st.subheader(q["question"])

            for option_index, option in enumerate(q["options"]):
                st.write(
                    f"**{chr(65 + option_index)}.** {option}"
                )

            with st.expander("👁 Reveal Correct Answer"):

                st.success(
                    f"Correct Answer: {q['correct_answer']}"
                )

                st.info(
                    f"Explanation: {q['explanation']}"
                )

else:
    st.info(
        "Generate questions to see the preview here."
    )


# --------------------------------------------------
# 15. TAKE QUIZ MODE
# --------------------------------------------------

st.divider()

st.header("🎯 Take Quiz")

if questions:

    st.write(
        "Select your answers and submit to calculate your score."
    )

    with st.form("quiz_form"):

        user_answers = {}

        for index, q in enumerate(questions):

            st.markdown("---")

            st.subheader(
                f"Question {index + 1}: {q['question']}"
            )

            st.caption(
                f"{q['subject']} | {q['difficulty']}"
            )

            answer = st.radio(
                "Choose your answer:",
                q["options"],
                index=None,
                key=f"quiz_answer_{index}"
            )

            user_answers[index] = answer

        submitted = st.form_submit_button(
            "Submit Quiz",
            type="primary",
            use_container_width=True
        )

    if submitted:

        score = 0
        results = []

        for index, q in enumerate(questions):

            selected = user_answers[index]

            is_correct = (
                selected is not None
                and selected.strip().casefold()
                == q["correct_answer"].strip().casefold()
            )

            if is_correct:
                score += 1

            results.append({
                "question": q["question"],
                "selected_answer": selected or "Not answered",
                "correct_answer": q["correct_answer"],
                "is_correct": is_correct,
                "explanation": q["explanation"]
            })

        percentage = (score / len(questions)) * 100

        st.session_state.quiz_result = {
            "score": score,
            "total": len(questions),
            "percentage": percentage,
            "results": results
        }

    # Display quiz result
    result = st.session_state.quiz_result

    if result:

        st.divider()

        st.subheader("🏆 Your Quiz Result")

        r1, r2, r3 = st.columns(3)

        r1.metric(
            "Score",
            f"{result['score']} / {result['total']}"
        )

        r2.metric(
            "Percentage",
            f"{result['percentage']:.1f}%"
        )

        r3.metric(
            "Correct Answers",
            result["score"]
        )

        st.progress(
            result["percentage"] / 100
        )

        if result["percentage"] >= 80:
            st.success("Excellent performance! 🎉")
        elif result["percentage"] >= 50:
            st.info("Good effort! Keep practising.")
        else:
            st.warning("Keep learning and try again!")

        for index, item in enumerate(result["results"]):

            with st.expander(
                f"Question {index + 1} - "
                f"{'Correct ✓' if item['is_correct'] else 'Incorrect ✗'}"
            ):

                st.write(
                    f"Your answer: {item['selected_answer']}"
                )

                st.write(
                    f"Correct answer: {item['correct_answer']}"
                )

                st.write(
                    f"Explanation: {item['explanation']}"
                )

else:
    st.info(
        "Generate MCQs first to activate Take Quiz mode."
    )


# --------------------------------------------------
# 16. DOWNLOAD CSV FOR LMS
# --------------------------------------------------

st.divider()

st.header("📥 Download Questions for LMS")

if questions:

    export_rows = []

    for q in questions:

        export_rows.append({
            "fact_id": q["fact_id"],
            "subject": q["subject"],
            "topic": q["topic"],
            "difficulty": q["difficulty"],
            "question": q["question"],
            "option_a": q["options"][0],
            "option_b": q["options"][1],
            "option_c": q["options"][2],
            "option_d": q["options"][3],
            "correct_answer": q["correct_answer"],
            "explanation": q["explanation"]
        })

    export_df = pd.DataFrame(export_rows)

    csv_data = export_df.to_csv(
        index=False
    ).encode("utf-8-sig")

    st.dataframe(
        export_df,
        use_container_width=True,
        hide_index=True
    )

    st.download_button(
        label="⬇ Download MCQ Questions as CSV",
        data=csv_data,
        file_name="generated_mcq_questions.csv",
        mime="text/csv",
        use_container_width=True
    )

else:

    st.info(
        "Generate questions first to enable CSV download."
    )


# --------------------------------------------------
# 17. FOOTER
# --------------------------------------------------

st.divider()

st.caption(
    "AI MCQ Quiz Generator | Streamlit + Groq API + Pandas"
)

st.caption(
    "Questions are AI-generated and should be reviewed "
    "by a subject expert before academic use."
)
