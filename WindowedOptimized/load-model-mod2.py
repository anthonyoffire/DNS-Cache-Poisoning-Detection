import argparse
import os

import numpy as np
import tensorflow as tf


def perf_measure(y_actual, y_pred):
    TP = 0
    FP = 0
    TN = 0
    FN = 0
    for i in range(len(y_pred)):
        actual_malicious = y_actual[i][1] == 1
        predicted_malicious = y_pred[i][1] >= 0.5
        if actual_malicious and predicted_malicious:
            TP += 1
        elif actual_malicious:
            FN += 1
        elif predicted_malicious:
            FP += 1
        else:
            TN += 1
    return TP, FP, TN, FN


def report_metrics(name, y_actual, y_pred):
    print(name + ":")
    if len(y_actual) == 0:
        print("No samples available.")
        return

    actual_malicious = y_actual[:, 1] == 1
    predicted_malicious = y_pred[:, 1] >= 0.5
    print("Actual benign/malicious: %d / %d" %
          (np.count_nonzero(~actual_malicious),
           np.count_nonzero(actual_malicious)))
    print("Predicted benign/malicious: %d / %d" %
          (np.count_nonzero(~predicted_malicious),
           np.count_nonzero(predicted_malicious)))

    TP, FP, TN, FN = perf_measure(y_actual, y_pred)
    total = len(y_actual)
    f1_denominator = TP + 0.5 * (FP + FN)
    detection_denominator = TP + FN
    fpr_denominator = FP + TN

    print("Model accuracy: %.2f %%" % ((TP + TN) / total * 100))
    if f1_denominator == 0:
        print("Model f1 score: NaN")
    else:
        print("Model f1 score: %.4f" % (TP / f1_denominator))
    if detection_denominator == 0:
        print("Model detection rate: NaN")
    else:
        print("Model detection rate: %.2f %%" %
              (TP / detection_denominator * 100))
    if fpr_denominator == 0:
        print("Model FPR: NaN")
    else:
        print("Model FPR: %.2f %%" % (FP / fpr_denominator * 100))
    print("(TP, FP, TN, FN):" + str((TP, FP, TN, FN)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--n", type=int, required=True,
                        help="Training run ID within the model directory.")
    parser.add_argument("--k", type=int, required=True,
                        help="Model parameter-set ID.")
    parser.add_argument("--window-size", type=int, required=True)
    parser.add_argument("--window-step", type=int, required=True)
    parser.add_argument("--ss", type=int, required=True,
                        help="Dataset sample-set ID.")
    args = parser.parse_args()

    model_dir = os.path.join(
        "model",
        f"ws{args.window_size}-step{args.window_step}-ss{args.ss}")
    test_suffix = "%.3d" % args.ss

    X_test = np.load(os.path.join("data", "X_test-" + test_suffix + ".npy"),
                     allow_pickle=True)
    Y_test = np.load(os.path.join("data", "Y_test-" + test_suffix + ".npy"),
                     allow_pickle=True)

    test_predictions = []
    validation_labels = []
    validation_predictions = []

    for fold in range(4):
        model_path = os.path.join(
            model_dir, f"classifier-{args.n}-{args.k}-{fold}.h5")
        model = tf.keras.models.load_model(model_path, compile=False)
        test_predictions.append(model.predict(X_test, verbose=0))

        fold_suffix = test_suffix + "-%.1d" % fold
        Y_train = np.load(
            os.path.join("data", "Y_train-" + fold_suffix + ".npy"),
            allow_pickle=True)
        X_val = np.load(os.path.join("data", "X_val-" + fold_suffix + ".npy"),
                        allow_pickle=True)
        Y_val = np.load(os.path.join("data", "Y_val-" + fold_suffix + ".npy"),
                        allow_pickle=True)
        print("Fold %d training labels, benign/malicious: %d / %d" %
              (fold,
               np.count_nonzero(Y_train[:, 0] == 1),
               np.count_nonzero(Y_train[:, 1] == 1)))
        validation_labels.append(Y_val)
        if len(X_val):
            validation_predictions.append(model.predict(X_val, verbose=0))
        else:
            validation_predictions.append(np.empty((0, 2)))

    report_metrics(
        "Out-of-fold validation set",
        np.concatenate(validation_labels, axis=0),
        np.concatenate(validation_predictions, axis=0))
    report_metrics(
        "Test set (averaged predictions)", Y_test,
        np.average(test_predictions, axis=0))