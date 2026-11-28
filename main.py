from src import config
from src.classification import train_model
from src.evaluation import plot_confusion_matrix, print_test_results
from src.preprocess import load_data, split_data


def main():
    df, labels = load_data()
    train_df, test_df = split_data(df)

    feats = config.ALL_FEATURES
    y_train = train_df[config.CODE_COL]
    y_test = test_df[config.CODE_COL]

    model = train_model(train_df[feats], y_train)
    y_pred = model.predict(test_df[feats])

    print_test_results(y_test, y_pred, labels)

    path = plot_confusion_matrix(y_test, y_pred, labels)
    print(f"Confusion matrix saved to: {path}")


if __name__ == "__main__":
    main()