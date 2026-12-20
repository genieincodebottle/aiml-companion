def saturating_add(a: u8, b: u8) -> u8:
    return min(a + b, 255)
