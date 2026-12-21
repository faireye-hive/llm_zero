"""V4 entry point: shared V3 loop with opt-in MDL and compression metrics."""
from .train_v3 import main

if __name__ == "__main__":
    main(version=4)
