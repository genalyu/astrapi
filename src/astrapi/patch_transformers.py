"""Apply the bundled openpi inference patch to a dedicated Python environment."""
from importlib import metadata, util
from pathlib import Path
import shutil

def main():
    if metadata.version("transformers") != "4.53.2":
        raise RuntimeError("Install transformers==4.53.2 in the inference environment")
    target = Path(util.find_spec("transformers").origin).parent
    source = Path(__file__).parent / "models_pytorch/transformers_replace"
    for file in source.rglob("*.py"):
        shutil.copyfile(file, target / file.relative_to(source))
    print(f"Patched {target}")

if __name__ == "__main__":
    main()
