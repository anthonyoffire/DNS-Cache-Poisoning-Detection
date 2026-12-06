import os
import argparse
import multiprocessing
import time

import numpy as np
from tqdm import tqdm

import dpkt

TRIGGERS = {
    'benign': (bytes((192, 168, 100, 128)), bytes((192, 168, 100, 50))),
    'malicious': (bytes((192, 168, 100, 18)), bytes((192, 168, 100, 50))),
}

"""Bytes per kept sample: 12 IPv4 header bytes + 20 UDP-header/DNS-header""" 
SAMPLE_LEN = 32

def process_file(task):
    """The pcapng files are actually big-endian classic pcap."""
    category, path = task
    trigger_src, trigger_dst = TRIGGERS[category]

    frames = bytearray()
    triggers = bytearray()
    with open(path, 'rb') as handle:
        for timestamp, raw in dpkt.pcap.Reader(handle):
            if len(raw) < 54 or raw[12:14] != b'\x08\x00':
                continue
            ip_start = 14
            ihl = (raw[ip_start] & 0x0f) * 4
            if raw[ip_start + 9] != 17:
                continue
            udp_start = ip_start + ihl
            if len(raw) < udp_start + 20:
                continue
            src_port = int.from_bytes(raw[udp_start:udp_start + 2], 'big')
            dst_port = int.from_bytes(raw[udp_start + 2:udp_start + 4], 'big')
            if src_port != 53 and dst_port != 53:
                continue
            udp_len = int.from_bytes(raw[udp_start + 4:udp_start + 6], 'big')
            if udp_len != len(raw) - udp_start:
                continue
            src = raw[ip_start + 12:ip_start + 16]
            dst = raw[ip_start + 16:ip_start + 20]
            frames += raw[ip_start:ip_start + 12]
            frames += raw[udp_start:udp_start + 20]
            triggers.append(1 if src == trigger_src and dst == trigger_dst else 0)

    return (category, np.frombuffer(bytes(frames), dtype=np.uint8),
            bytes(triggers))

def safe_process_file(task):
    """Keep one bad capture from discarding the whole run."""
    try:
        category, packed, triggers = process_file(task)
        return category, packed, triggers, None
    except Exception as error: 
        return task[0], None, None, '%s: %r' % (task[1], error)


def extend_sessions(sessions, packed, triggers):
    samples = packed.reshape(-1, SAMPLE_LEN)
    for index, is_trigger in enumerate(triggers):
        if is_trigger:
            sessions.append([])
        elif not sessions:
            continue
        sessions[-1].append(samples[index])

if __name__ == "__main__":
    multiprocessing.freeze_support()

    parser = argparse.ArgumentParser()
    parser.add_argument(
        '--jobs',
        type=int,
        default=min(8, os.cpu_count() or 1),
        help='Number of pcapng files processed in parallel.'
    )
    FLAGS, unparsed = parser.parse_known_args()

    if FLAGS.jobs < 1:
        parser.error('--jobs must be a positive integer')

    benign = [
        "../data/benign-dns_split" + str(i) + ".pcapng"
        for i in range(1, 56)
    ]
    malicious = [
        "../data/malicious-dns_split" + str(i) + ".pcapng"
        for i in range(1, 6)
    ]

    start_time = time.perf_counter()
    try:
        tasks = [('benign', path) for path in benign]
        tasks.extend(('malicious', path) for path in malicious)

        sessions_by_category = {'benign': [], 'malicious': []}
        skipped = []

        with multiprocessing.Pool(processes=FLAGS.jobs) as pool:
            results = pool.imap(safe_process_file, tasks)
            for category, packed, triggers, error in tqdm(
                    results, total=len(tasks), ascii=True,
                    desc="Processing capture files"):
                if error is not None:
                    skipped.append(error)
                    continue
                extend_sessions(sessions_by_category[category],
                                packed, triggers)

        if skipped:
            print('WARNING: %d capture file(s) were skipped:' % len(skipped))
            for message in skipped:
                print('  %s' % message)

        benign_bytes = sessions_by_category['benign']
        malicious_bytes = sessions_by_category['malicious']

        np.save(os.path.join('data', 'benign_bytes.npy'),
                np.array(benign_bytes, dtype=object), allow_pickle=True)
        np.save(os.path.join('data', 'malicious_bytes.npy'),
                np.array(malicious_bytes, dtype=object), allow_pickle=True)

        print("Benign sessions: %d" % len(benign_bytes))
        print("Malicious sessions: %d" % len(malicious_bytes))
    finally:
        elapsed = time.perf_counter() - start_time
        hours = int(elapsed // 3600)
        minutes = int((elapsed % 3600) // 60)
        seconds = elapsed % 60
        print("Total elapsed time: %02d:%02d:%05.2f" %
              (hours, minutes, seconds))
