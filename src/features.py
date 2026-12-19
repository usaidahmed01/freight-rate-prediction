import pandas as pd

FEATURES = [
    "distance",
    "weight",
    "pickup_lat",
    "pickup_lon",
    "delivery_lat",
    "delivery_lon",
    "is_flatbed",
    "is_reefer",
    "day_of_week",
    "market_daily",
]

def get_market_by_day(df):
    return df.groupby("date")["market_index"].mean()

def get_city_coords(train):
    pickups = train[["pickup", "pickup_lat", "pickup_lon"]]
    pickups.columns = ["city", "lat", "lon"]
    deliveries = train[["delivery", "delivery_lat", "delivery_lon"]]
    deliveries.columns = ["city", "lat", "lon"]
    cities = pd.concat([pickups, deliveries])
    return cities.groupby("city")[["lat", "lon"]].mean()


def add_coords(df, city_coords):
    df = df.copy()
    df["pickup_lat"] = df["pickup"].map(city_coords["lat"])
    df["pickup_lon"] = df["pickup"].map(city_coords["lon"])
    df["delivery_lat"] = df["delivery"].map(city_coords["lat"])
    df["delivery_lon"] = df["delivery"].map(city_coords["lon"])
    return df

def build_features(df, market_by_day):
    df = df.copy()
    df["is_flatbed"] = (df["equipment"] == "Flatbed").astype(int)
    df["is_reefer"] = (df["equipment"] == "Reefer").astype(int)
    df["day_of_week"] = df["date"].dt.dayofweek
    df["market_daily"] = df["date"].map(market_by_day)
    return df[FEATURES]

if __name__ == "__main__":
    from clean import load_data, get_weight_medians, clean

    train = load_data("data/train_test.csv")
    valid = load_data("data/validation.csv")
    december = load_data("data/december_chart_inputs.csv")

    weight_medians = get_weight_medians(train)
    train = clean(train, weight_medians, is_training=True)
    valid = clean(valid, weight_medians)

    X_train = build_features(train, get_market_by_day(train))
    X_valid = build_features(valid, get_market_by_day(valid))

    city_coords = get_city_coords(train)
    december = add_coords(december, city_coords)
    X_december = build_features(december, get_market_by_day(valid))

    print(X_train.shape, X_valid.shape, X_december.shape)
    print("Missing:", X_train.isna().sum().sum(), X_valid.isna().sum().sum(), X_december.isna().sum().sum())
    print(X_december.head(3))