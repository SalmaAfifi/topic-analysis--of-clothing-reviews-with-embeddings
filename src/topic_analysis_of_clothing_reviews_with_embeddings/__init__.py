def main() -> None:
    docs = load_review_chunks()
    topic_model = build_topic_model(docs)

    topic_info = topic_model.get_topic_info()
    print(topic_info[["Topic", "Count", "CustomName", "Representation"]])

    visualize_topic_frequency(topic_model, output_path=TOPIC_FREQUENCY_PLOT_PATH)
    print(f"Saved topic frequency chart to: {TOPIC_FREQUENCY_PLOT_PATH}")

    visualize_documents_datamap(
        topic_model,
        output_path=DATAMAP_PLOT_PATH,
    )
    print(f"Saved DataMapPlot visualization to: {DATAMAP_PLOT_PATH}")
