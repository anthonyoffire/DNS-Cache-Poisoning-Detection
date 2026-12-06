import shutil
import subprocess
import time
from io import BytesIO
import dpkt
import pyshark
from scapy.layers.dns import DNS
from scapy.layers.inet import IP, UDP
from scapy.utils import PcapReader, RawPcapReader

CAPTURE = 'data/benign-dns_split1.pcapng'
SRC = bytes((192, 168, 100, 128))
DST = bytes((192, 168, 100, 50))

def add_sample(sessions, trigger, sample):
    if trigger:
        sessions.append([])
    elif not sessions:
        return
    sessions[-1].append(bytes(sample))

def tshark_bytes():
    """Return filtered capture bytes in memory"""
    result = subprocess.run(
        ['tshark', '-r', str(CAPTURE), '-Y', 'dns && !tcp',
         '-F', 'pcap', '-w', '-'],
        stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    if result.returncode:
        raise RuntimeError(result.stderr.decode(errors='replace'))
    return result.stdout

def parse_tshark():
    sessions = []
    with RawPcapReader(BytesIO(tshark_bytes())) as capture:
        for raw, _ in capture:
            if len(raw) < 54 or raw[12:14] != b'\x08\x00':
                continue
            ip_start = 14
            ip_header_len = (raw[ip_start] & 0x0f) * 4
            if raw[ip_start + 9] != 17:
                continue
            udp_start = ip_start + ip_header_len
            if len(raw) < udp_start + 20:
                continue
            sample = raw[ip_start:ip_start + 12] + raw[udp_start:udp_start + 20]
            src = raw[ip_start + 12:ip_start + 16]
            dst = raw[ip_start + 16:ip_start + 20]
            add_sample(sessions, src == SRC and dst == DST, sample)
    return sessions

def parse_pyshark():
    sessions = []
    src_text = '.'.join(map(str, SRC))
    dst_text = '.'.join(map(str, DST))
    capture = pyshark.FileCapture(
        str(CAPTURE), display_filter='dns and not tcp',
        use_json=True, include_raw=True)
    try:
        for packet in capture:
            raw = packet.get_raw_packet()
            sample = bytes(raw[14:26] + raw[34:54])
            trigger = (packet.ip.src_host == src_text and
                       packet.ip.dst_host == dst_text)
            add_sample(sessions, trigger, sample)
    finally:
        capture.close()
    return sessions

def parse_scapy():
    sessions = []
    trigger_src = '.'.join(map(str, SRC))
    trigger_dst = '.'.join(map(str, DST))
    with PcapReader(str(CAPTURE)) as capture:
        for packet in capture:
            if packet.haslayer(IP) and packet.haslayer(UDP) and packet.haslayer(DNS):
                raw = packet.original
                ip_start = 14
                udp_start = ip_start + packet[IP].ihl * 4
                udp_len = int.from_bytes(raw[udp_start + 4:udp_start + 6], 'big')
                if udp_len != len(raw) - udp_start:
                    continue
                sample = raw[ip_start:ip_start + 12] + raw[udp_start:udp_start + 20]
                trigger = (packet[IP].src == trigger_src and
                           packet[IP].dst == trigger_dst)
                add_sample(sessions, trigger, sample)
    return sessions

def parse_dpkt():
    sessions = []
    with open(CAPTURE, 'rb') as handle:
        for _, raw in dpkt.pcap.Reader(handle):
            if len(raw) < 54 or raw[12:14] != b'\x08\x00':
                continue
            ip_start = 14
            ip_header_len = (raw[ip_start] & 0x0f) * 4
            if raw[ip_start + 9] != 17:
                continue
            udp_start = ip_start + ip_header_len
            if len(raw) < udp_start + 20:
                continue
            src_port = int.from_bytes(raw[udp_start:udp_start + 2], 'big')
            dst_port = int.from_bytes(raw[udp_start + 2:udp_start + 4], 'big')
            if src_port != 53 and dst_port != 53:
                continue
            udp_len = int.from_bytes(raw[udp_start + 4:udp_start + 6], 'big')
            if udp_len != len(raw) - udp_start:
                continue
            sample = raw[ip_start:ip_start + 12] + raw[udp_start:udp_start + 20]
            src = raw[ip_start + 12:ip_start + 16]
            dst = raw[ip_start + 16:ip_start + 20]
            add_sample(sessions, src == SRC and dst == DST,
                       sample)
    return sessions

def matches(reference, result):
    return (len(reference) == len(result) and
            all(a == b for a, b in zip(reference, result)))

def main():
    if shutil.which('tshark') is None:
        raise SystemExit('tshark must be installed and available on PATH')

    parsers = {
        'pyshark': parse_pyshark,
        'tshark+scapy': parse_tshark,
        'scapy': parse_scapy,
        'dpkt': parse_dpkt,
    }
    reference = None
    print()
    print('-'*65)
    print('PCAP reading benchmarks')
    print('-'*65)
    print("\nEach parser will: \n\tRead all sessions\n\tFilter DNS\n\tExtract 32 bytes\n\tVerify output matches original Pyshark output")
    print('\nCapture:', CAPTURE, '| reading file...\n')
    print('Method       Seconds   Sessions   Packets   Matches PyShark')
    print('-'*60)
    for name, parse in parsers.items():
        start = time.perf_counter()
        result = parse()
        elapsed = time.perf_counter() - start
        if reference is None:
            reference = result
            same = 'baseline'
        else:
            same = 'yes' if matches(reference, result) else 'NO'
        sessions = len(result)
        packets = sum(len(session) for session in result)
        print('%-12s %7.2f   %8d   %7d   %s' %
              (name, elapsed, sessions, packets, same))
    print()
if __name__ == '__main__':
    main()
