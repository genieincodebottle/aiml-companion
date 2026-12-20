def bit_length(x: u32) -> u32:
    n: u32 = 0
    if x >= 65536:
        n = n + 16
        x = x >> 16
    if x >= 256:
        n = n + 8
        x = x >> 8
    if x >= 16:
        n = n + 4
        x = x >> 4
    if x >= 4:
        n = n + 2
        x = x >> 2
    if x >= 2:
        n = n + 1
        x = x >> 1
    return n + 1
