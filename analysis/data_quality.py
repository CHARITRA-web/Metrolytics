
def generate_quality_report(df):

    print("\n========== DATA QUALITY REPORT ==========")

    # Dataset dimensions
    print("\nDataset Shape:", df.shape)

    # Missing values
    print("\nMissing Values:")
    print(df.isnull().sum())

    # Duplicate records
    print("\nDuplicate Records:", df.duplicated().sum())

    # Data types
    print("\nData Types:")
    print(df.dtypes)

    # Dataset information
    print("\nTotal Records:", len(df))
    print("Total Columns:", len(df.columns))

    print("\n=========================================")
