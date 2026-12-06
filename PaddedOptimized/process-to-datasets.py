import os
import numpy as np
from sklearn.utils import shuffle

np.random.seed(3)
PACKET_SIZE = 32
TEST_FRACTION = 0.2


def _session_key(session):
    return b''.join(bytes(packet) for packet in session)


def _deduplicate_sessions(benign, malicious):
    benign_by_key = {}
    for session in benign:
        benign_by_key.setdefault(_session_key(session), session)

    malicious_by_key = {}
    for session in malicious:
        malicious_by_key.setdefault(_session_key(session), session)

    overlap = benign_by_key.keys() & malicious_by_key.keys()
    if overlap:
        print("Removing %d sessions shared by benign and malicious data "
              "before train/test split..." % len(overlap))

    benign_unique = [
        session for key, session in benign_by_key.items() if key not in overlap]
    malicious_unique = [
        session for key, session in malicious_by_key.items()
        if key not in overlap]
    removed_benign = len(benign) - len(benign_by_key) + len(overlap)
    removed_malicious = len(malicious) - len(malicious_by_key) + len(overlap)
    if removed_benign:
        print("Removed %d duplicate/conflicting benign sessions before "
              "train/test split." % removed_benign)
    if removed_malicious:
        print("Removed %d duplicate/conflicting malicious sessions before "
              "train/test split." % removed_malicious)

    return benign_unique, malicious_unique


def _split_train_test(sessions):
    sessions = shuffle(sessions, random_state=1)
    n_test = int(len(sessions) * TEST_FRACTION)
    if n_test < 1 and len(sessions) > 1:
        n_test = 1
    return sessions[n_test:], sessions[:n_test]


def _padded_key(session, pad_to):
    length = min(len(session), pad_to)
    key = _session_key(session[:length])
    return key + b'\0' * ((pad_to - length) * PACKET_SIZE)


def _match_by_length(benign, malicious, pad_to):
    mal_by_len = {}
    mal_keys = set()

    for session in malicious:
        length = min(len(session), pad_to)
        truncated = session[:length]
        key = _padded_key(truncated, pad_to)
        if key in mal_keys:
            continue
        mal_keys.add(key)
        mal_by_len.setdefault(length, []).append(truncated)

    used = set()
    selected_keys = set()
    matched_benign = []
    matched_malicious = []

    for length in sorted(mal_by_len, reverse=True):
        mal_group = mal_by_len[length]
        candidates = []

        for index, session in enumerate(benign):
            if len(candidates) >= len(mal_group):
                break
            if index in used or len(session) < length:
                continue
            truncated = session[:length]
            key = _padded_key(truncated, pad_to)
            if key in mal_keys or key in selected_keys:
                used.add(index)
                continue
            candidates.append(truncated)
            selected_keys.add(key)
            used.add(index)

        n = min(len(candidates), len(mal_group))
        if n:
            matched_benign.extend(shuffle(candidates, random_state=1)[:n])
            matched_malicious.extend(shuffle(mal_group, random_state=1)[:n])

    return matched_benign, matched_malicious


def _build_arrays(benign, malicious, pad_to, deduplicate, balance=False):
    if deduplicate:
        benign_keys = list(dict.fromkeys(
            _padded_key(session, pad_to) for session in benign))
        malicious_keys = list(dict.fromkeys(
            _padded_key(session, pad_to) for session in malicious))
        malicious_key_set = set(malicious_keys)
        overlap = set(benign_keys) & malicious_key_set
        if overlap:
            print("Removing %d samples shared by benign and malicious data..." %
                  len(overlap))
            benign_keys = [key for key in benign_keys if key not in overlap]
            malicious_keys = [
                key for key in malicious_keys if key not in overlap]
        if balance:
            n_samples = min(len(benign_keys), len(malicious_keys))
            if len(benign_keys) > n_samples:
                benign_keys = shuffle(
                    benign_keys, random_state=1)[:n_samples]
            if len(malicious_keys) > n_samples:
                malicious_keys = shuffle(
                    malicious_keys, random_state=1)[:n_samples]
        samples = [(key, 0) for key in benign_keys]
        samples.extend((key, 1) for key in malicious_keys)
        del benign_keys, malicious_keys
        use_keys = True
    else:
        samples = [(session, 1) for session in malicious]
        samples.extend((session, 0) for session in benign)
        use_keys = False

    n_samples = len(samples)
    X = np.zeros((n_samples, pad_to, PACKET_SIZE), dtype=np.uint8)
    Y = np.zeros((n_samples, 2), dtype=np.float64)
    permutation = np.random.RandomState(1).permutation(n_samples)

    for out_index, source_index in enumerate(permutation):
        sample, label = samples[source_index]
        if use_keys:
            X[out_index] = np.frombuffer(sample, dtype=np.uint8).reshape(
                pad_to, PACKET_SIZE)
        else:
            length = min(len(sample), pad_to)
            if length:
                X[out_index, :length] = sample[:length]
        Y[out_index, label] = 1

    return X, Y


def worker(id, category, data, pad_to):
    n_samples = data.shape[0]
    output_shape = (n_samples, pad_to, PACKET_SIZE, 8)
    output_path = os.path.join(
        "data", 'X_' + category + '-%.3d' % (id) + '.npy')

    bytes_per_sample = pad_to * PACKET_SIZE * 8
    chunk_size = max(1, (64 * 1024 * 1024) // bytes_per_sample)
    output = np.lib.format.open_memmap(
        output_path, mode='w+', dtype=np.uint8, shape=output_shape)

    for start in range(0, n_samples, chunk_size):
        end = min(start + chunk_size, n_samples)
        output[start:end] = np.unpackbits(data[start:end], axis=-1)

    output.flush()
    del output
    print(category + " set shape: " + str(output_shape))


def build_datasets(pad_to, benign_train, malicious_train,
                   benign_test, malicious_test):
    X_train, Y_train = _build_arrays(
        benign_train, malicious_train, pad_to, deduplicate=False)
    X_test, Y_test = _build_arrays(
        benign_test, malicious_test, pad_to, deduplicate=True, balance=True)

    print("number of training benign samples: %d" %
          int(np.sum(Y_train[:, 1] == 0)))
    print("number of training malicious samples: %d" %
          int(np.sum(Y_train[:, 1] == 1)))
    print("number of test benign samples: %d" %
          int(np.sum(Y_test[:, 1] == 0)))
    print("number of test malicious samples: %d" %
          int(np.sum(Y_test[:, 1] == 1)))

    if not len(X_train) or not len(X_test):
        raise ValueError("Training and test data need at least one sample.")

    X_train = X_train.reshape(X_train.shape[0], X_train.shape[1],
                              X_train.shape[2], 1)
    X_test = X_test.reshape(X_test.shape[0], X_test.shape[1],
                            X_test.shape[2], 1)

    np.save(os.path.join("data", 'Y_train-000.npy'), Y_train,
            allow_pickle=True)
    np.save(os.path.join("data", 'Y_test-000.npy'), Y_test,
            allow_pickle=True)

    worker(0, "train", X_train, pad_to)
    worker(0, "test", X_test, pad_to)

    print("Data set exported.")


if __name__ == "__main__":
    benign_bytes = np.load(os.path.join('data', 'benign_bytes.npy'),
                           allow_pickle=True)
    malicious_bytes = np.load(os.path.join('data', 'malicious_bytes.npy'),
                              allow_pickle=True)

    benign_bytes, malicious_bytes = _deduplicate_sessions(
        benign_bytes, malicious_bytes)

    benign_train, benign_test = _split_train_test(benign_bytes)
    malicious_train, malicious_test = _split_train_test(malicious_bytes)

    if not len(malicious_train):
        raise ValueError("Malicious training data is empty.")

    pad_to = max(len(session) for session in malicious_train)

    matched_benign, matched_malicious = _match_by_length(
        benign_train, malicious_train, pad_to)

    if not matched_benign or not matched_malicious:
        raise ValueError("Could not length-match benign and malicious sessions.")

    max_matched = max(
        max((len(session) for session in matched_benign), default=0),
        max((len(session) for session in matched_malicious), default=0),
    )
    if max_matched < pad_to:
        pad_to = max_matched
        matched_benign, matched_malicious = _match_by_length(
            benign_train, malicious_train, pad_to)
        if not matched_benign or not matched_malicious:
            raise ValueError(
                "Could not length-match benign and malicious sessions.")

    max_test = max(
        max((len(session) for session in benign_test), default=0),
        max((len(session) for session in malicious_test), default=0),
    )

    if pad_to < max_test:
        print("Warning: sessions longer than %d packets will be truncated." %
              pad_to)

    print("Padding sessions to %d packets." % pad_to)
    build_datasets(pad_to, matched_benign, matched_malicious,
                   benign_test, malicious_test)
