import os
import re
from pathlib import Path

import pandas as pd
import streamlit as st

try:
    from google import genai
except Exception:
    genai = None


DATA_PATH = Path(__file__).with_name("JetsSeasonTicketFeedback.csv")
FILTER_FIELDS = ["Section", "TicketPackage", "MemberSince", "Attendance", "PrimaryReason", "AgeGroup"]
RATING_FIELDS = [
    "ArenaCleanlinessRating",
    "SeatComfortRating",
    "SightlinesRating",
    "ArenaAtmosphereRating",
    "BathroomCleanlinessRating",
    "ParkingRating",
    "JumbotronRating",
    "FoodQualityRating",
    "FoodVarietyRating",
    "FoodValueRating",
    "BeverageSelectionRating",
    "ConcessionWaitRating",
    "TeamPerformanceRating",
    "CoachingRating",
    "PlayerEffortRating",
    "SeasonExpectationsRating",
    "RosterMovesRating",
    "GoaltendingRating",
    "GameEntertainmentRating",
    "StaffFriendlinessRating",
    "MerchandiseRating",
    "DigitalExperienceRating",
    "EntryProcessRating",
    "OverallExperienceRating",
    "WouldRenew",
]


@st.cache_data
def load_data() -> pd.DataFrame:
    return pd.read_csv(DATA_PATH)


def normalize(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", str(text).lower()).strip()


def valid_values(df: pd.DataFrame) -> dict[str, list[str]]:
    return {field: sorted(df[field].dropna().astype(str).unique().tolist()) for field in FILTER_FIELDS}


def extract_filters(question: str, df: pd.DataFrame) -> tuple[dict[str, str], list[str]]:
    q = normalize(question)
    filters: dict[str, str] = {}
    for field, values in valid_values(df).items():
        for value in values:
            if normalize(value) in q:
                filters[field] = value

    unknowns = []
    known_terms = {normalize(v) for values in valid_values(df).values() for v in values}
    for phrase in ["press box", "moon deck", "student section"]:
        if phrase in q and phrase not in known_terms:
            unknowns.append(phrase)
    return filters, unknowns


def is_lookup(question: str) -> bool:
    q = normalize(question)
    return any(word in q for word in ["list", "show", "filter", "how many", "count", "rows"])


def is_off_topic(question: str) -> bool:
    q = normalize(question)
    topic_terms = [
        "jets",
        "ticket",
        "survey",
        "renew",
        "renewal",
        "arena",
        "facility",
        "food",
        "team",
        "member",
        "section",
        "attendance",
        "rating",
        "score",
        "holder",
        "lower bowl",
        "upper bowl",
        "suite",
        "club",
        "loge",
    ]
    lookup_terms = [normalize(v) for values in valid_values(load_data()).values() for v in values]
    return not any(term in q for term in topic_terms + lookup_terms)


def lookup_answer(question: str, df: pd.DataFrame) -> str:
    filters, unknowns = extract_filters(question, df)
    if unknowns:
        options = "\n".join(f"- {field}: {', '.join(values)}" for field, values in valid_values(df).items())
        return f"I could not find that filter value in the dataset. Valid options are:\n{options}"

    result = df.copy()
    for field, value in filters.items():
        result = result[result[field].astype(str) == value]

    count = len(result)
    if "how many" in normalize(question) or "count" in normalize(question):
        label = ", ".join(f"{k} = {v}" for k, v in filters.items()) if filters else "all rows"
        return f"{count} rows match {label}."

    if count > 25:
        label = ", ".join(f"{k} = {v}" for k, v in filters.items()) if filters else "the requested criteria"
        return f"{count} rows match {label}. That is too broad to list safely. Please narrow the request with another filter."
    if count == 0:
        return "No rows match those filters."

    cols = ["ResponseID"] + FILTER_FIELDS + ["OverallExperienceRating", "WouldRenew", "AvgGameSpend"]
    return result[cols].to_markdown(index=False)


def compact_context(df: pd.DataFrame) -> str:
    scores = df[["FacilityScore", "FoodScore", "TeamScore", "FanExperienceScore"]].mean().round(2).to_dict()
    renewal = (df["WouldRenew"] >= 4).mean() * 100
    by_member = df.groupby("MemberSince")["WouldRenew"].mean().round(2).to_dict()
    return (
        f"Rows: {len(df)}\n"
        f"Average OverallExperienceRating: {df['OverallExperienceRating'].mean():.2f}\n"
        f"Renewal percentage where WouldRenew >= 4: {renewal:.1f}%\n"
        f"Average AvgGameSpend: ${df['AvgGameSpend'].mean():.2f}\n"
        f"Composite averages: {scores}\n"
        f"Average WouldRenew by MemberSince: {by_member}\n"
        "Context: The Jets won the Presidents' Trophy in 2024-25, then collapsed to about 82 points in 2025-26."
    )


def insight_answer(question: str, df: pd.DataFrame) -> str:
    api_key = os.getenv("GEMINI_API_KEY", "")
    try:
        api_key = st.secrets.get("GEMINI_API_KEY", api_key)
    except Exception:
        pass
    if not api_key or genai is None:
        return (
            "Gemini is not configured in this environment. Dataset summary for testing:\n\n"
            + compact_context(df)
        )

    client = genai.Client(api_key=api_key)
    prompt = (
        "You are answering questions about a Winnipeg Jets season ticket holder survey. "
        "Stay on this dataset and be concise. Use this compact data context:\n\n"
        f"{compact_context(df)}\n\nQuestion: {question}"
    )
    response = client.models.generate_content(model="gemini-2.5-flash", contents=prompt)
    return response.text


def answer_question(question: str, df: pd.DataFrame) -> str:
    if is_off_topic(question):
        return "I can answer questions about the Winnipeg Jets season ticket holder survey. Please ask about the survey, renewals, ratings, or ticket-holder segments."
    if is_lookup(question):
        return lookup_answer(question, df)
    return insight_answer(question, df)


def render_dashboard(df: pd.DataFrame) -> None:
    st.subheader("Dashboard")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Responses", f"{len(df):,}")
    c2.metric("Avg overall", f"{df['OverallExperienceRating'].mean():.2f}")
    c3.metric("Renewal %", f"{(df['WouldRenew'] >= 4).mean() * 100:.1f}%")
    c4.metric("Avg spend", f"${df['AvgGameSpend'].mean():.2f}")

    st.bar_chart(df[["FacilityScore", "FoodScore", "TeamScore", "FanExperienceScore"]].mean())
    st.bar_chart(df.groupby("MemberSince")["WouldRenew"].mean())


def main() -> None:
    st.set_page_config(page_title="Jets Feedback Insights", layout="wide")
    df = load_data()

    st.title("Jets Feedback Insights")
    tab_chat, tab_dashboard = st.tabs(["Chat", "Dashboard"])

    with tab_chat:
        question = st.text_input("Ask about the Jets survey", value="How many Suite holders have a Full Season package?")
        if st.button("Ask") or question:
            st.markdown(answer_question(question, df))

    with tab_dashboard:
        render_dashboard(df)


if __name__ == "__main__":
    main()
