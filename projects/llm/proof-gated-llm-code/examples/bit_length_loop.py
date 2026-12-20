def bit_length(x: u32) -> u32:
    n: u32 = 0
    while x > 0:
        n = n + 1
        x = x >> 1
    return n
