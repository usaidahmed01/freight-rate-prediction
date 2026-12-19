import pandas as pd

LOW_RATE = 1.25
HIGH_RATE = 4.0


def load_data(path):
    return pd.read_csv(path, parse_dates=["date"])

def get_weight_medians(train):
    weights = train["weight"].abs()
    return weights.groupby(train["equipment"]).median()

def clean(df, weight_medians, is_training=False):
    df = df.copy()

    # removing negative weights
    df["weight"] = df["weight"].abs()

    # for missing weight using a median of same equipment
    df["weight"] = df["weight"].fillna(df["equipment"].map(weight_medians))

    # for missing market_index using average of same day
    day_mean = df.groupby("date")["market_index"].transform("mean")
    df["market_index"] = df["market_index"].fillna(day_mean)

    # remove suspicious rates
    if is_training:
        rate_per_mile = df["posted_rate"] / df["distance"]
        keep = (rate_per_mile >= LOW_RATE) & (rate_per_mile <= HIGH_RATE)
        print(f"Removing {(~keep).sum()} suspicious rows")
        df = df[keep]

    # quote_signal is unreliable
    df = df.drop(columns=["quote_signal"])

    return df

if __name__ == "__main__":
    train = load_data("data/train_test.csv")
    valid = load_data("data/validation.csv")

    weight_medians = get_weight_medians(train)
    print(weight_medians)

    train_clean = clean(train, weight_medians, is_training=True)
    valid_clean = clean(valid, weight_medians)

    print(train.shape, "->", train_clean.shape)
    print(valid.shape, "->", valid_clean.shape)
    print("Missing values left:", train_clean.isna().sum().sum(), valid_clean.isna().sum().sum())