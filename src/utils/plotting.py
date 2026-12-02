"""
plotting.py — shared matplotlib setup so Hindi (Devanagari) text renders
correctly in every figure (no empty boxes).
"""
import matplotlib

matplotlib.use("Agg")  # draw to files, no window needed (works on Kaggle/servers too)
import matplotlib.pyplot as plt  # noqa: E402

from src.utils.env_check import find_devanagari_font  # noqa: E402


def setup_hindi_font() -> str:
    """Make matplotlib use a Devanagari font, falling back to DejaVu Sans for
    Latin letters/digits. Returns the font name used. Raises if none found."""
    font = find_devanagari_font()
    if font is None:
        raise RuntimeError("No Devanagari font found. Install 'Noto Sans Devanagari'.")
    plt.rcParams["font.family"] = [font, "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    return font
