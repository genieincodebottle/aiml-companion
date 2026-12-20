def saturating_add(a: u8, b: u8) -> u8:
    if a > 255 - b:
        return 255
    return a + b
