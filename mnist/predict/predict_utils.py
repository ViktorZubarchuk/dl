def update_rows(rows, probabilities):
    for index, probability in enumerate(probabilities):
        rows[index].set_probability(probability)


def update_predictions(
    rows_mlp,
    rows_cnn,
    probs_mlp,
    probs_cnn
):
    update_rows(rows_mlp, probs_mlp)
    update_rows(rows_cnn, probs_cnn)


def reset_rows(rows_mlp, rows_cnn):
    update_rows(rows_mlp, [0.0] * 10)
    update_rows(rows_cnn, [0.0] * 10)