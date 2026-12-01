import pandas as pd
from datasets import Dataset, DatasetDict


def load_and_clean_data(csv_path: str = "iot_telemetry_data.csv") -> pd.DataFrame:
    """Загружает сырые данные телеметрии, чистит их и формирует целевой признак fire (0/1)."""
    df_raw = pd.read_csv(csv_path)
    df = df_raw.copy()

    # 1. Время и сортировка
    df["datetime"] = pd.to_datetime(df["ts"], unit="s", utc=True)
    df["hour"] = df["datetime"].dt.hour
    df = df.sort_values(["device", "datetime"]).reset_index(drop=True)

    # 2. Детерминированный перевод MAC-адресов в int (0, 1, 2)
    df["device"] = df["device"].astype(str).str.strip().str.lower()
    mac_to_int = {mac: idx for idx, mac in enumerate(sorted(df["device"].unique()))}
    df["device_int"] = df["device"].map(mac_to_int).astype("int8")

    # 3. Удаление полных дубликатов и технических сбоев сенсоров
    df = df.drop_duplicates().reset_index(drop=True)
    bad_temp = df["temp"] <= 0
    bad_humidity = (df["humidity"] <= 5) | (df["humidity"] > 100)
    bad_gas = (df["co"] < 0) | (df["lpg"] < 0) | (df["smoke"] < 0)
    df_clean = df[~(bad_temp | bad_humidity | bad_gas)].reset_index(drop=True)

    df_clean["light"] = df_clean["light"].astype(int)
    df_clean["motion"] = df_clean["motion"].astype(int)

    # 4. Формирование таргета fire (пожар / критическое задымление):
    # Срабатывает при опасной концентрации дыма/CO/LPG (выше 98-го перцентиля) или высокой температуре + дым
    smoke_thr = df_clean["smoke"].quantile(0.98)
    co_thr = df_clean["co"].quantile(0.98)
    lpg_thr = df_clean["lpg"].quantile(0.98)

    is_fire = (
        (df_clean["smoke"] >= smoke_thr)
        | (df_clean["co"] >= co_thr)
        | (df_clean["lpg"] >= lpg_thr)
        | ((df_clean["temp"] >= 29.0) & (df_clean["smoke"] >= df_clean["smoke"].median()))
    )
    df_clean["label"] = is_fire.astype(int)

    return df_clean


def row_to_text(row: dict) -> str:
    """Преобразует показания датчиков в строку для токенизатора Hugging Face."""
    return (
        f"dev:{row['device_int']} temp:{row['temp']:.2f} hum:{row['humidity']:.2f} "
        f"co:{row['co']:.5f} lpg:{row['lpg']:.5f} smoke:{row['smoke']:.5f} "
        f"light:{row['light']} motion:{row['motion']} hour:{row['hour']}"
    )


def prepare_hf_dataset(
    csv_path: str = "iot_telemetry_data.csv",
    max_samples_per_class: int = 5000,
    test_size: float = 0.2,
    seed: int = 42,
) -> DatasetDict:
    """Формирует сбалансированный DatasetDict для быстрого обучения трансформера."""
    df_clean = load_and_clean_data(csv_path)

    pos_df = df_clean[df_clean["label"] == 1]
    neg_df = df_clean[df_clean["label"] == 0]

    pos_sample = pos_df.sample(n=min(len(pos_df), max_samples_per_class), random_state=seed)
    neg_sample = neg_df.sample(n=min(len(neg_df), max_samples_per_class), random_state=seed)

    balanced_df = (
        pd.concat([pos_sample, neg_sample])
        .sample(frac=1.0, random_state=seed)
        .reset_index(drop=True)
    )
    balanced_df["text"] = balanced_df.apply(row_to_text, axis=1)

    dataset = Dataset.from_pandas(balanced_df[["text", "label"]])
    return dataset.train_test_split(test_size=test_size, seed=seed)
