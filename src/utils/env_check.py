"""
env_check.py — print what hardware/software we are running on.

Run:  python -m src.utils.env_check
Use it at the start of every Kaggle/Colab notebook too, so each run log says
exactly which GPU and library versions produced the numbers.
"""
import platform
import sys


def find_devanagari_font() -> str | None:
    """Return the name of an installed font that can draw Hindi, or None."""
    from matplotlib import font_manager

    preferred = ["Noto Sans Devanagari", "Nirmala UI", "Mangal", "Lohit Devanagari"]
    installed = {f.name for f in font_manager.fontManager.ttflist}
    for name in preferred:
        if name in installed:
            return name
    return None


def main() -> None:
    print(f"Python      : {sys.version.split()[0]}  ({platform.system()} {platform.release()})")
    try:
        import torch
        print(f"PyTorch     : {torch.__version__}")
        print(f"CUDA avail. : {torch.cuda.is_available()}")
        if torch.cuda.is_available():
            free, total = torch.cuda.mem_get_info()
            print(f"GPU         : {torch.cuda.get_device_name(0)}")
            print(f"CUDA (torch): {torch.version.cuda}")
            print(f"VRAM        : {free / 1e9:.2f} GB free / {total / 1e9:.2f} GB total")
    except ImportError:
        print("PyTorch     : NOT INSTALLED")

    for lib in ["numpy", "sentencepiece", "sacrebleu", "transformers", "datasets", "matplotlib"]:
        try:
            module = __import__(lib)
            print(f"{lib:<12}: {getattr(module, '__version__', '?')}")
        except ImportError:
            print(f"{lib:<12}: NOT INSTALLED")

    font = find_devanagari_font()
    print(f"Hindi font  : {font if font else 'NONE FOUND — install Noto Sans Devanagari'}")


if __name__ == "__main__":
    main()
