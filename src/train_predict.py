import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

from clean import load_data, get_weight_medians, clean
from features import build_features, get_city_coords, add_coords

def main():
    # Load data
    train_raw = load_data("data/train_test.csv")
    valid_raw = load_data("data/validation.csv")
    december_raw = load_data("data/december_chart_inputs.csv")

    # Clean
    weight_medians = get_weight_medians(train_raw)
    train = clean(train_raw, weight_medians, is_training=True)
    valid = clean(valid_raw, weight_medians)

    # Features
    X_train = build_features(train)
    y_train = train["posted_rate"] / train["distance"]
    X_valid = build_features(valid)

    city_coords = get_city_coords(train)
    december = add_coords(december_raw, city_coords)
    X_december = build_features(december)

    # Train model on all months (Jan - Oct)
    model = HistGradientBoostingRegressor(random_state=42)
    model.fit(X_train, y_train)
    print("Model trained on", len(X_train), "loads")

    # Predict: rate per mile x distance = price
    valid_rate = model.predict(X_valid) * valid["distance"]
    december_rate = model.predict(X_december) * december["distance"]

    # Save validation predictions
    template = pd.read_csv("data/validation_predictions_template.csv")
    predictions = pd.DataFrame({"load_id": valid["load_id"], "predicted_rate": valid_rate.round(2)})
    output = template[["load_id"]].merge(predictions, on="load_id", how="left")
    output.to_csv("validation_predictions.csv", index=False)
    print("Saved validation_predictions.csv:", output.shape)

    # Save December predictions
    december_out = december_raw.copy()
    december_out["date"] = december_out["date"].dt.strftime("%Y-%m-%d")
    december_out["predicted_rate"] = december_rate.round(2).values
    december_out.to_csv("december_predictions.csv", index=False)
    print("Saved december_predictions.csv:", december_out.shape)


if __name__ == "__main__":
    main()