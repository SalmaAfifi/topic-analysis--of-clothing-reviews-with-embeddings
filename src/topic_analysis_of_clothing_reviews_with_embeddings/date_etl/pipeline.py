import pandas as pd
import tranform
import load
from extract import extract
from topic_analysis_of_clothing_reviews_with_embeddings.config import Config


def reviews_load_transform_pipeline(config: Config) -> None:
    df = extract(config.row_review_ds)
    df_with_merged_review_columns: pd.DataFrame = tranform.merge_review_title_with_review_body(df)
    load.load_to_cv(config.staging_merged_review_column, df_with_merged_review_columns)
    cleared_items_name: pd.DataFrame = tranform.clear_reviews_from_item_names(df_with_merged_review_columns)
    load.load_to_cv(config.staging_cleaned_reviews, cleared_items_name)
    review_sentences: pd.DataFrame = tranform.chunk_review_into_sentences(cleared_items_name)
    load.load_to_cv(config.staging_review_sentences, review_sentences)



def main():
    reviews_load_transform_pipeline(Config())

if __name__ == "__main__":
    main()