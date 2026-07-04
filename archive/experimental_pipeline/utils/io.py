# utils/io.py
import numpy as np
import io
import heapq
from collections import Counter

def save_compressed_npz(path, layer_dict, meta=None):
    # layer_dict: {layername: dict of arrays}
    npz_dict = {}
    for layername, d in layer_dict.items():
        for k,v in d.items():
            npz_dict[f"{layername}__{k}"] = v
    if meta:
        for k,v in meta.items():
            npz_dict[f"_meta__{k}"] = v
    np.savez_compressed(path, **npz_dict)

# ----------------------
# Simple Huffman encoder on bytes
# ----------------------
class HuffmanNode:
    def __init__(self, symbol=None, freq=0, left=None, right=None):
        self.symbol = symbol
        self.freq = freq
        self.left = left
        self.right = right
    def __lt__(self, other):
        return self.freq < other.freq

def build_huffman_tree(freqs):
    heap = [HuffmanNode(sym, f) for sym,f in freqs.items()]
    heapq.heapify(heap)
    while len(heap) > 1:
        a = heapq.heappop(heap)
        b = heapq.heappop(heap)
        heapq.heappush(heap, HuffmanNode(None, a.freq+b.freq, a, b))
    return heap[0] if heap else None

def build_codes(node, prefix='', codebook=None):
    if codebook is None: codebook = {}
    if node is None: return codebook
    if node.symbol is not None:
        codebook[node.symbol] = prefix or '0'
    else:
        build_codes(node.left, prefix + '0', codebook)
        build_codes(node.right, prefix + '1', codebook)
    return codebook

def huffman_encode_bytes(b: bytes):
    freqs = Counter(b)
    tree = build_huffman_tree(freqs)
    codes = build_codes(tree)
    # encode
    bitstr = ''.join(codes[byte] for byte in b)
    # pack bits into bytes
    out = int(bitstr, 2).to_bytes((len(bitstr)+7)//8, byteorder='big') if bitstr else b''
    # need to store header (codebook) to decode
    return out, codes

def huffman_compress_npz(npz_path, out_path):
    # simple approach: read file bytes and huffman encode
    b = open(npz_path, 'rb').read()
    comp_bytes, codes = huffman_encode_bytes(b)
    with open(out_path, 'wb') as f:
        # naive header: store codebook as npz for decoding (here simplified)
        import pickle
        pickle.dump({'codes':codes, 'len_bits': sum(len(codes[byte])*cnt for byte,cnt in Counter(b).items())}, f)
        f.write(comp_bytes)
