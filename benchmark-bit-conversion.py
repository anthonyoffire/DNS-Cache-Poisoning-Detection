import multiprocessing
import os
import tempfile
import time
import numpy as np
import psutil
from iteration_utilities import deepflatten

WINDOW_SIZE = 4
DATA_DIR = 'data'
BYTE_LIMIT = 1_000_000

# -----------------------------------------------------------
# Original int2bin conversion
# -----------------------------------------------------------
def int2bin(num,padding=False,pad_to=8):
    lst=[]
    while num>1:
        lst.insert(0,num%2)
        num=num//2
    lst.insert(0,num)
    if padding:
        while len(lst)<pad_to:
            lst.insert(0,0)
    return lst

def worker(data,window_size):
    bin_data=[]
    N_data=len(data)
    for i in range(N_data):
        x=data[i]
        tmp=list(deepflatten(x))
        tmp=[int2bin(ele,padding=True) for ele in tmp]
        bin_data.append(tmp)
    bin_data=np.array(bin_data,dtype=int)
    bin_data=bin_data.reshape((bin_data.shape[0],window_size,32,8))
    return bin_data

# -----------------------------------------------------------
# NumPy conversion
# -----------------------------------------------------------
def convert_with_unpackbits(samples):
    return np.unpackbits(np.asarray(samples, dtype=np.uint8), axis=-1)

#------------------------------------------------------------
# Util
#------------------------------------------------------------
def read_session_bytes(data_directory, byte_budget):
    byte_blocks = []
    total_bytes = 0
    for category in ('benign', 'malicious'):
        file_path = os.path.join(data_directory, category + '_bytes.npy')
        sessions = np.load(file_path, allow_pickle=True)
        for session in sessions:
            session_bytes = np.asarray(session, dtype=np.uint8).reshape(-1)
            byte_blocks.append(session_bytes)
            total_bytes += session_bytes.size
            if total_bytes >= byte_budget:
                break
        if total_bytes >= byte_budget:
            break
    return np.concatenate(byte_blocks)[:byte_budget]

def make_samples(byte_values, window_size):
    bytes_per_sample = window_size * 32
    usable_bytes = (byte_values.size // bytes_per_sample) * bytes_per_sample
    if usable_bytes == 0:
        raise ValueError('Need at least one complete sample of %d bytes.' % bytes_per_sample)
    return byte_values[:usable_bytes].reshape(-1, window_size, 32, 1)

def run_original_conversion(samples):
    worker(samples, WINDOW_SIZE)

#------------------------------------------------------------
# Streaming
#------------------------------------------------------------
def run_streaming_conversion(samples, output_file):
    sample_count = samples.shape[0]
    output_shape = (sample_count, WINDOW_SIZE, 32, 8)
    chunk_size = 32
    output_array = np.lib.format.open_memmap(
        output_file, mode='w+', dtype=np.uint8, shape=output_shape)
    for start in range(0, sample_count, chunk_size):
        end = min(start + chunk_size, sample_count)
        output_array[start:end] = np.unpackbits(samples[start:end], axis=-1)
    output_array.flush()
    del output_array


def measure_peak_memory_gb(conversion_function, function_args):
    context = multiprocessing.get_context('spawn')
    process = context.Process(target=conversion_function, args=function_args)
    process.start()
    memory_watcher = psutil.Process(process.pid)
    peak_bytes = 0
    while process.is_alive():
        try:
            peak_bytes = max(peak_bytes, memory_watcher.memory_info().rss)
        except psutil.NoSuchProcess:
            break
        time.sleep(0.02)
    process.join()
    return peak_bytes / 1e9 # GB


def main():
    packet_bytes = read_session_bytes(DATA_DIR, BYTE_LIMIT)
    samples = make_samples(packet_bytes, WINDOW_SIZE)
    byte_count = samples.shape[0] * WINDOW_SIZE * 32

    #----------------------------------------------------------------
    # Bit conversion speed test
    #----------------------------------------------------------------
    start = time.perf_counter()
    original_result = worker(samples, WINDOW_SIZE)
    original_seconds = time.perf_counter() - start

    start = time.perf_counter()
    unpackbits_result = convert_with_unpackbits(samples)
    unpackbits_seconds = time.perf_counter() - start

    if not np.array_equal(original_result, unpackbits_result):
        print('Conversion outputs differ.')

    print('\nByte-to-bit conversion on %d samples (%d packet bytes)'
          % (len(samples), byte_count))
    print('-'*65)
    print('  Original int2bin:        %.3f seconds' % original_seconds)
    print('  np.unpackbits:           %.3f seconds' % unpackbits_seconds)
    print('  Speedup:                 %.1fx' % (original_seconds / unpackbits_seconds))

    #------------------------------------------------------------------
    # Streaming + bit conversion memory test
    #------------------------------------------------------------------
    sample_count = 193072
    large_samples = np.resize(
        np.arange(256, dtype=np.uint8),
        sample_count * WINDOW_SIZE * 32).reshape(
            sample_count, WINDOW_SIZE, 32, 1)

    original_peak_gb = measure_peak_memory_gb(
        run_original_conversion, (large_samples,))
    file_descriptor, temporary_path = tempfile.mkstemp(suffix='.npy')
    os.close(file_descriptor)
    try:
        streaming_peak_gb = measure_peak_memory_gb(
            run_streaming_conversion, (large_samples, temporary_path))
    finally:
        if os.path.exists(temporary_path):
            os.remove(temporary_path)

    print('\nPeak memory on the largest configuration (%d samples)' % sample_count)
    print('-'*65)
    print('  Original int2bin:        %.2f GB' % original_peak_gb)
    print('  Streaming np.unpackbits: %.2f GB' % streaming_peak_gb)
    print('  Memory reduction:        %.1fx'
          % (original_peak_gb / streaming_peak_gb))
    print()
    return 0


if __name__ == '__main__':
    main()
