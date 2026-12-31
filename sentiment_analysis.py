"""Sentiment analysis of an exported WhatsApp chat using VADER.

Usage: python sentiment_analysis.py sample_chat.txt
"""
import argparse
import re
from pathlib import Path

import pandas as pd

# Start of a message, for example: 05/12/2022, 4:21 pm - Asha: Hello
MESSAGE_START = re.compile(
    r"^(\d{1,2}/\d{1,2}/\d{2,4}), (\d{1,2}:\d{2}(?:\s?[APap][Mm])?) - (.*)$"
)


def parse_chat(lines):
    """Return a DataFrame with one row per message. System notices are skipped."""
    rows = []
    current = None
    for line in lines:
        line = line.strip().replace("\u202f", " ")
        match = MESSAGE_START.match(line)
        if match:
            date, time, rest = match.groups()
            author, separator, message = rest.partition(": ")
            current = [date, time, author, message] if separator else None
            if current:
                rows.append(current)
        elif current and line:  # a message that continues on a new line
            current[3] += " " + line
    df = pd.DataFrame(rows, columns=["Date", "Time", "Author", "Message"])
    return df[df["Message"] != "<Media omitted>"].reset_index(drop=True)


def label(compound):
    """VADER's standard thresholds for the compound score."""
    if compound >= 0.05:
        return "Positive"
    if compound <= -0.05:
        return "Negative"
    return "Neutral"


def add_sentiment(df, analyzer):
    scores = pd.DataFrame([analyzer.polarity_scores(m) for m in df["Message"]])
    df = df.assign(Positive=scores["pos"], Negative=scores["neg"],
                   Neutral=scores["neu"], Compound=scores["compound"])
    df["Sentiment"] = df["Compound"].map(label)
    return df


def save_charts(df, folder):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from wordcloud import WordCloud

    counts = df["Sentiment"].value_counts().reindex(
        ["Positive", "Neutral", "Negative"], fill_value=0)
    ax = counts.plot.bar(color=["seagreen", "grey", "firebrick"], rot=0)
    ax.set_xlabel("")
    ax.set_ylabel("Messages")
    ax.figure.savefig(folder / "sentiment_counts.png", bbox_inches="tight")
    plt.close(ax.figure)
    WordCloud(width=800, height=400, background_color="white").generate(
        " ".join(df["Message"])).to_file(folder / "wordcloud.png")


def main():
    from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("chat", type=Path, help="exported chat (.txt)")
    parser.add_argument("--out", type=Path, default=Path("output"))
    args = parser.parse_args()

    with open(args.chat, encoding="utf-8") as file:
        df = parse_chat(file)
    if df.empty:
        parser.error("no messages found; check the export format")

    df = add_sentiment(df, SentimentIntensityAnalyzer())
    args.out.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.out / "messages.csv", index=False)
    save_charts(df, args.out)

    print(df["Sentiment"].value_counts().to_string())
    print("Overall:", label(df["Compound"].mean()))


if __name__ == "__main__":
    main()
