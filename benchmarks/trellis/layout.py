"""Enumerate the windows, packed bit positions and predecessor sharing on CPU."""

import numpy as np


def check_history(kin, kout, threads, width, word_bits, bits):
    """Verify the gather used by traceback against the scattering order of each thread."""
    states = 65536 >> kout
    words_per_row = 4096 if word_bits == 8 else threads
    assert words_per_row * word_bits <= 4096 * 8
    pairs = states // (threads * width)
    edges = np.arange(states).reshape(pairs, threads, width).transpose(1, 0, 2).reshape(threads, -1)
    thread, slot = np.indices(edges.shape)
    start = slot * bits
    offset = thread + (start // word_bits) * threads
    assert (offset < words_per_row).all()
    assert (start % word_bits + bits <= word_bits).all()
    locations = offset * word_bits + start % word_bits
    assert np.all(np.diff(np.sort(locations.ravel())) >= bits)

    window = np.arange(65536)
    branch, edge = divmod(window, states)
    rd_thread = (edge // width) % threads
    rd_slot = edge // (width * threads) * width + edge % width
    assert np.array_equal(edges[rd_thread, rd_slot], edge)
    # Fill the neighboring slots with unrelated choices, cycling through all winners per edge.
    packed = np.zeros((1 << kout, words_per_row), dtype=np.int64)
    for i, words in enumerate(packed):
        choices = (edges + i) % (1 << kout)
        np.bitwise_or.at(words, offset, choices << (start % word_bits))
    read_word = rd_thread + (rd_slot * bits // word_bits) * threads
    value = packed[(branch - edge) % (1 << kout), read_word]
    restored = (value >> (rd_slot * bits % word_bits)) & ((1 << kout) - 1)
    encoded = (restored << (16 - kout)) | edge
    assert np.array_equal(encoded, window)
    assert np.array_equal(encoded >> kin, window >> kin)
    assert np.array_equal((((window >> kin) << kin) | edge) & 65535, encoded)
    return len(window)


def check_integer(k):
    """Every branch/edge pair has a single evaluator and one lane writes each output pair."""
    nt = 1024 if k <= 3 else 512 if k == 4 else 256
    width = 2 if k == 1 else 4 if k in (2, 6) else 8
    edges = 65536 >> k
    lanes = max(1, width * nt // edges)
    assert lanes <= 32 and 32 % lanes == 0
    groups = edges * lanes // (width * nt)
    choices = (1 << k) // lanes
    thread, group, choice, state = np.indices((nt, groups, choices, width))
    lane = thread % lanes
    first = width * ((group * nt + thread) // lanes)
    branch = choice * lanes + lane
    window = branch * edges + first + state
    assert np.array_equal(np.sort(window.ravel()), np.arange(65536))
    assert np.array_equal(window >> k, (branch * edges + first) >> k)
    writers = (choice == 0) & (lane == (state // 2) % lanes)
    assert np.array_equal(np.sort((first + state)[writers]), np.arange(edges))
    if k <= 4:
        check_history(k, k, nt, width, 32, k)
    return window.size


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run without -O")
    total = 0
    for k in (1, 2, 3):
        for kin in (k, k + 1):
            for kout in (k, k + 1):
                total += check_history(kin, kout, 512, 2, 8, 4 if kout == 3 else kout)
                if kin != kout:
                    total += check_history(kin, kout, 1024, 2 if k == 1 else 4, 32, kout)
    print("Fractional window checks", total)
    print("Integer window checks", sum(check_integer(k) for k in range(1, 9)))
