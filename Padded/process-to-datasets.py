import gc
import os
import numpy as np
from sklearn.utils import shuffle
from tqdm import tqdm

np.random.seed(3)

PACKET_SIZE = 32
TEST_FRACTION = 0.2

def int2bin(num, padding=False, pad_to=8):
    lst = []
    while num > 1:
        lst.insert(0, num % 2)
        num = num // 2
    lst.insert(0, num)
    if padding:
        while len(lst) < pad_to:
            lst.insert(0, 0)
    return lst

def sample_tuple(padded_rows):
    return tuple(int(v) for row in padded_rows for v in row)

def worker(category, data, pad_to):
    bin_data = []
    N_data = len(data)
    for i in range(N_data):
        tmp = list(data[i].reshape(pad_to * PACKET_SIZE,))
        tmp = [int2bin(ele, padding=True) for ele in tmp]
        bin_data.append(tmp)
        if i % 1000 == 0:
            print("Done " + category + " set: %d/%d" % (i, N_data))
    bin_data = np.array(bin_data, dtype=int)
    bin_data = bin_data.reshape((bin_data.shape[0], pad_to, PACKET_SIZE, 8))
    print(category + " set shape: " + str(bin_data.shape))
    np.save(os.path.join("data", 'X_' + category + '-000.npy'),
            bin_data, allow_pickle=True)

def _split_train_test(sessions):
    sessions = shuffle(sessions, random_state=1)
    n_test = int(len(sessions) * TEST_FRACTION)
    if n_test < 1 and len(sessions) > 1:
        n_test = 1
    return sessions[n_test:], sessions[:n_test]

def _match_by_length(benign, malicious, pad_to):
    mal_keys = []
    mal_by_len = {}
    for session in malicious:
        length = min(len(session), pad_to)
        truncated = [np.asarray(p, dtype=np.uint8) for p in session[:length]]
        padded = truncated + [np.zeros(PACKET_SIZE, dtype=np.uint8)] * (
            pad_to - length)
        key = sample_tuple(padded)
        if key in mal_keys:
            continue
        mal_keys.append(key)
        mal_by_len.setdefault(length, []).append(truncated)

    used = []
    selected_keys = []
    matched_benign = []
    matched_malicious = []
    for length in sorted(mal_by_len, reverse=True):
        mal_group = mal_by_len[length]
        candidates = []
        for index in range(len(benign)):
            if len(candidates) >= len(mal_group):
                break
            if index in used:
                continue
            session = benign[index]
            if len(session) < length:
                continue
            truncated = [np.asarray(p, dtype=np.uint8)
                         for p in session[:length]]
            padded = truncated + [np.zeros(PACKET_SIZE,
                                           dtype=np.uint8)] * (pad_to - length)
            key = sample_tuple(padded)
            if key in mal_keys or key in selected_keys:
                used.append(index)
                continue
            candidates.append(truncated)
            selected_keys.append(key)
            used.append(index)

        n = min(len(candidates), len(mal_group))
        if n:
            matched_benign.extend(shuffle(candidates, random_state=1)[:n])
            matched_malicious.extend(shuffle(mal_group, random_state=1)[:n])

    return matched_benign, matched_malicious


def _build_arrays(benign, malicious, pad_to, deduplicate, balance=False):
    if deduplicate:
        benign_keys = []
        benign_unique = []
        for session in benign:
            length = min(len(session), pad_to)
            rows = [np.asarray(p, dtype=np.uint8) for p in session[:length]]
            key = sample_tuple(rows + [np.zeros(PACKET_SIZE,
                                                dtype=np.uint8)]
                               * (pad_to - length))
            if key in benign_keys:
                continue
            benign_keys.append(key)
            benign_unique.append(session)
        malicious_keys = []
        malicious_unique = []
        for session in malicious:
            length = min(len(session), pad_to)
            rows = [np.asarray(p, dtype=np.uint8) for p in session[:length]]
            key = sample_tuple(rows + [np.zeros(PACKET_SIZE,
                                                dtype=np.uint8)]
                               * (pad_to - length))
            if key in malicious_keys:
                continue
            malicious_keys.append(key)
            malicious_unique.append(session)
        overlap = [k for k in benign_keys if k in set(malicious_keys)]
        if overlap:
            print("Removing %d samples shared by benign and malicious "
                  "data..." % len(overlap))
        overlap = set(overlap)
        benign = [s for s, k in zip(benign_unique, benign_keys)
                  if k not in overlap]
        malicious = [s for s, k in zip(malicious_unique, malicious_keys)
                     if k not in overlap]
        if balance:
            n_samples = min(len(benign), len(malicious))
            if len(benign) > n_samples:
                benign = shuffle(benign, random_state=1)[:n_samples]
            if len(malicious) > n_samples:
                malicious = shuffle(malicious, random_state=1)[:n_samples]

    rows_list = []
    labels = []
    for sessions, label in ((malicious, 1), (benign, 0)):
        for session in tqdm(sessions, ascii=True, desc="Padding "
                            + str(label) + " sessions"):
            length = min(len(session), pad_to)
            canvas = [np.zeros(PACKET_SIZE, dtype=np.uint8)] * pad_to
            for i in range(length):
                canvas[i] = np.asarray(session[i], dtype=np.uint8)
            rows_list.append(canvas)
            labels.append(label)

    X = np.array(rows_list)
    Y = np.zeros((len(rows_list), 2), dtype=float)
    for i, label in enumerate(labels):
        Y[i, label] = 1
    return X, Y

if __name__ == "__main__":
    benign_bytes = np.load(os.path.join('data', 'benign_bytes.npy'), allow_pickle=True)
    malicious_bytes = np.load(os.path.join('data', 'malicious_bytes.npy'), allow_pickle=True)

    benign_train, benign_test = _split_train_test(benign_bytes)
    malicious_train, malicious_test = _split_train_test(malicious_bytes)

    pad_to = max(len(session) for session in malicious_train)

    matched_benign, matched_malicious = _match_by_length(
        benign_train, malicious_train, pad_to)
    max_matched = max([len(s) for s in matched_benign]
                      + [len(s) for s in matched_malicious])
    if max_matched < pad_to:
        pad_to = max_matched
        matched_benign, matched_malicious = _match_by_length(
            benign_train, malicious_train, pad_to)

    print("Padding sessions to %d packets." % pad_to)

    X_train, Y_train = _build_arrays(matched_benign, matched_malicious,
                                     pad_to, deduplicate=False)
    X_test, Y_test = _build_arrays(benign_test, malicious_test,
                                   pad_to, deduplicate=True, balance=True)

    print("number of training benign samples: %d"
          % int(np.sum(Y_train[:, 1] == 0)))
    print("number of training malicious samples: %d"
          % int(np.sum(Y_train[:, 1] == 1)))
    print("number of test benign samples: %d"
          % int(np.sum(Y_test[:, 1] == 0)))
    print("number of test malicious samples: %d"
          % int(np.sum(Y_test[:, 1] == 1)))

    permutation = np.random.RandomState(1).permutation(len(X_train))
    X_train = X_train[permutation]
    Y_train = Y_train[permutation]
    permutation = np.random.RandomState(1).permutation(len(X_test))
    X_test = X_test[permutation]
    Y_test = Y_test[permutation]

    np.save(os.path.join("data", 'Y_train-000.npy'), Y_train,
            allow_pickle=True)
    np.save(os.path.join("data", 'Y_test-000.npy'), Y_test,
            allow_pickle=True)

    worker("train", X_train, pad_to)
    del X_train
    gc.collect()
    worker("test", X_test, pad_to)
    del X_test
    gc.collect()

    print("Data set exported.")
