import argparse
import gc
import multiprocessing
import os
import numpy as np
from sklearn.utils import shuffle
from tqdm import tqdm

np.random.seed(3)
FLAGS = None

_BENIGN = None
_MALICIOUS = None


def _init_worker(benign_bytes, malicious_bytes):
    global _BENIGN, _MALICIOUS
    _BENIGN = benign_bytes
    _MALICIOUS = malicious_bytes


def prep(xList, window_size, window_step):
    X = []
    for i in range(len(xList)):
        line = xList[i]
        n = len(line)
        for j in range(0, n-window_size+1, window_step):
            if j+window_size <= len(line):
                X.append(line[j:j+window_size])
            else:
                X.append(line[n-window_size:n])
    return np.array(X)


def unique_rows(arr):
    keys = {}
    for row in arr:
        key = row.reshape(-1).tobytes()
        if key not in keys:
            keys[key] = row
    out = np.empty((len(keys),) + arr.shape[1:], dtype=np.uint8)
    for i, row in enumerate(keys.values()):
        out[i] = row
    return out, set(keys)


def worker(id, category, data, window_size):
    n_samples = len(data)
    output_shape = (n_samples, window_size, 32, 8)
    output_path = os.path.join(
        "data", 'X_' + category + '-%.3d' % (id) + '.npy')

    if not n_samples:
        np.save(output_path, np.empty(output_shape, dtype=np.uint8))
        print(category + " set shape: " + str(output_shape))
        return

    # Bits are 0/1; uint8 stores each bit in one byte instead of eight.
    bytes_per_sample = window_size * 32 * 8
    chunk_size = max(1, (64 * 1024 * 1024) // bytes_per_sample)
    output = np.lib.format.open_memmap(
        output_path, mode="w+", dtype=np.uint8, shape=output_shape)
    byte_data = np.asarray(data, dtype=np.uint8).reshape(
        n_samples, window_size, 32, 1)

    try:
        for start in range(0, n_samples, chunk_size):
            end = min(start + chunk_size, n_samples)
            output[start:end] = np.unpackbits(byte_data[start:end], axis=-1)
        output.flush()
    finally:
        del output

    print(category + " set shape: " + str(output_shape))


def thread_function(k, window_size, window_step):
    X_ben_tmp = prep(_BENIGN, window_size, window_step)
    X_mal_tmp = prep(_MALICIOUS, window_size, window_step)

    # remove duplicates (within class), now on raw byte keys
    X_mal_u, mal_keys = unique_rows(X_mal_tmp)
    X_ben_u, ben_keys = unique_rows(X_ben_tmp)
    full_set = mal_keys | ben_keys

    print("Original size of dataset for k = %d" % k)
    print("Malicious: %d" % len(X_mal_u))
    print("Benign: %d" % len(X_ben_u))
    print("Merged size: %d" % len(full_set))

    if len(full_set) != (X_ben_u.shape[0] + X_mal_u.shape[0]):
        print("Double dipping exist (%d!=%d)! Remove double dipping..."
              % (len(full_set), X_ben_u.shape[0] + X_mal_u.shape[0]))
        overlap = mal_keys & ben_keys
        X_mal = np.empty(
            (len(mal_keys - overlap), window_size, 32), dtype=np.uint8)
        row = 0
        for sample in X_mal_u:
            if sample.reshape(-1).tobytes() not in overlap:
                X_mal[row] = sample
                row += 1
        X_ben = np.empty(
            (len(ben_keys - overlap), window_size, 32), dtype=np.uint8)
        row = 0
        for sample in X_ben_u:
            if sample.reshape(-1).tobytes() not in overlap:
                X_ben[row] = sample
                row += 1
    else:
        X_mal = X_mal_u
        X_ben = X_ben_u

    del (X_ben_tmp, X_mal_tmp, X_ben_u, X_mal_u, full_set)
    gc.collect()

    print("###########################")
    print("Double dipping removing finished.")
    print("Malicious: %d" % len(X_mal))
    print("Benign: %d" % len(X_ben))

    Y_mal = np.append(np.zeros(shape=(len(X_mal), 1)),
                      np.ones(shape=(len(X_mal), 1)), 1)
    Y_ben = np.append(np.ones(shape=(len(X_ben), 1)),
                      np.zeros(shape=(len(X_ben), 1)), 1)

    print("********************************")
    print("number of benign samples: %d" % len(X_ben))
    print("number of malicious samples: %d" % len(X_mal))

    ratio = len(X_ben)/len(X_mal)
    if ratio > 1.2:
        print("Too many benign data samples!")
        X_ben = shuffle(X_ben, random_state=1)[0:int(len(X_mal))]
        print("Downsample benign data samples to %d" % int(len(X_mal)))
        Y_ben = np.append(np.ones(shape=(len(X_mal), 1)),
                          np.zeros(shape=(len(X_mal), 1)), 1)
    elif (len(X_ben)/len(X_mal)) < 0.8:
        print("Too many malicious data samples!")
        X_mal = shuffle(X_mal, random_state=1)[0:int(len(X_ben))]
        print("Downsample malicious data samples to %d" % int(len(X_ben)))
        Y_mal = np.append(np.zeros(shape=(len(X_mal), 1)),
                          np.ones(shape=(len(X_mal), 1)), 1)

    X = np.append(X_mal, X_ben, 0)
    Y = np.append(Y_mal, Y_ben, 0)
    X, Y = shuffle(X, Y, random_state=1)

    del (X_mal, X_ben)
    gc.collect()

    n_data = len(X)
    X_train, X_test = X[:n_data//5*4], X[n_data//5*4:]
    Y_train, Y_test = Y[:n_data//5*4], Y[n_data//5*4:]
    X_train = X_train.reshape(X_train.shape[0], X_train.shape[1],
                              X_train.shape[2], 1)
    X_test = X_test.reshape(X_test.shape[0], X_test.shape[1],
                            X_test.shape[2], 1)

    del (X, Y)
    gc.collect()

    np.save(os.path.join("data", 'Y_train-' + ('%.3d' % (k)) + '.npy'),
            Y_train, allow_pickle=True)
    np.save(os.path.join("data", 'Y_test-' + ('%.3d' % (k)) + '.npy'),
            Y_test, allow_pickle=True)

    del (Y_train, Y_test)
    gc.collect()

    worker(k, "train", X_train, window_size)

    del X_train
    gc.collect()

    worker(k, "test", X_test, window_size)

    del X_test
    gc.collect()

    print("Data set exported done for k=%d" % k)


def process_job(args):
    return thread_function(*args)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        '--cpu-num',
        type=int,
        default=1,
        help='Number of CPU cores for parallel execution. The book '
             'recommends 1 for machines with 16 GB or less RAM; with '
             'the byte-key deduplication and uint8 storage above, one '
             'worker peaks around 2 GB, so higher values are safe on '
             'ordinary machines.')
    FLAGS, unparsed = parser.parse_known_args()

    gc.enable()
    benign_bytes = np.load(os.path.join('data', 'benign_bytes.npy'),
                           allow_pickle=True)
    malicious_bytes = np.load(os.path.join('data', 'malicious_bytes.npy'),
                              allow_pickle=True)

    window_sizes = [4, 6, 8, 10, 12]
    window_steps = [1, 2, 4, 6, 8]

    job_args = [(k, window_size, window_step)
                for k, (window_size, window_step) in enumerate(
                    [(w, s) for w in window_sizes for s in window_steps])]

    with multiprocessing.Pool(
            processes=FLAGS.cpu_num,
            initializer=_init_worker,
            initargs=(benign_bytes, malicious_bytes)) as pool:
        for _ in tqdm(
                pool.imap_unordered(process_job, job_args),
                total=len(job_args),
                ascii=True,
                desc="Processing window configurations",
                unit="configuration"):
            pass
