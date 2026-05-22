import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
import io


class DataProcessor:
    """CSV parsing, cleaning, preprocessing, and feature engineering."""

    def __init__(self):
        self.scaler = StandardScaler()
        self.raw_data = None
        self.cleaned_data = None
        self.X = None
        self.y = None
        self.X_train = None
        self.X_test = None
        self.y_train = None
        self.y_test = None
        self.feature_names = []
        self.target_name = ""

    def parse_csv(self, file_bytes: bytes) -> pd.DataFrame:
        df = pd.read_csv(io.BytesIO(file_bytes))
        self.raw_data = df
        return df

    def load_manual(self, records: list[dict]) -> pd.DataFrame:
        df = pd.DataFrame(records)
        self.raw_data = df
        return df

    def clean(self, df: pd.DataFrame = None) -> pd.DataFrame:
        if df is None:
            df = self.raw_data
        if df is None:
            raise ValueError("No data loaded. Call parse_csv() or load_manual() first.")

        df = df.copy()
        df.drop_duplicates(inplace=True)
        df.dropna(how="all", inplace=True)

        for col in df.columns:
            if df[col].dtype in ("float64", "int64"):
                median_val = df[col].median()
                df[col] = df[col].fillna(median_val)
            else:
                mode_val = df[col].mode()
                if not mode_val.empty:
                    df[col] = df[col].fillna(mode_val[0])

        self.cleaned_data = df
        return df

    def prepare(
        self,
        target_column: str = None,
        test_size: float = 0.2,
        random_state: int = 42,
    ) -> tuple:
        if self.cleaned_data is None:
            self.clean()

        df = self.cleaned_data

        if target_column is None:
            numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
            if len(numeric_cols) < 2:
                raise ValueError("Need at least 2 numeric columns for X → y split.")
            target_column = numeric_cols[-1]

        self.target_name = target_column
        y = df[target_column].values.astype(np.float64)

        feature_df = df.drop(columns=[target_column])
        feature_df = feature_df.select_dtypes(include=[np.number])
        self.feature_names = feature_df.columns.tolist()
        X = feature_df.values.astype(np.float64)

        X = self.scaler.fit_transform(X)
        self.X, self.y = X, y

        self.X_train, self.X_test, self.y_train, self.y_test = train_test_split(
            X, y, test_size=test_size, random_state=random_state
        )
        return self.X_train, self.X_test, self.y_train, self.y_test

    def get_summary(self) -> dict:
        if self.cleaned_data is None:
            return {"status": "no_data"}
        df = self.cleaned_data
        return {
            "rows": int(len(df)),
            "columns": int(len(df.columns)),
            "column_names": df.columns.tolist(),
            "dtypes": {c: str(df[c].dtype) for c in df.columns},
            "missing": int(df.isnull().sum().sum()),
            "feature_names": self.feature_names,
            "target_name": self.target_name,
        }
