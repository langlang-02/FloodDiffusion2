"""Epoch-based history corruption curriculum (zero-based fractional epochs)."""
def replacement_probability(epoch, warmup, ramp, maximum):
    if epoch < 0 or warmup < 0 or ramp <= 0 or not 0 <= maximum <= 1:
        raise ValueError("Invalid curriculum")
    return maximum * min(max((epoch - warmup) / ramp, 0.), 1.)
