from pathlib import Path
import sys

BASE_DIR = Path(__file__).resolve().parent
sys.path.append(str(BASE_DIR / "src"))

from sentiment_analysis.data import load_data, preprocess_text
from sentiment_analysis.model import train_model
from sentiment_analysis.evaluate import evaluate_model


def main() -> None:
    data_path = BASE_DIR / "data" / "imdb_reviews.csv"

    df = load_data(data_path)
    df = preprocess_text(df)

    model, X_test, y_test, predictions = train_model(df)
    accuracy, confusion_plot = evaluate_model(y_test, predictions)

    print(f"Data loaded from: {data_path}")
    print(f"Accuracy: {accuracy:.4f}")
    print(f"Confusion matrix saved to: {confusion_plot}")


if __name__ == "__main__":
    main()
