from typing import Any


class Tqdm:
    def __init__(self):
        self._n_chars = 0

    @staticmethod
    def _format_value(key: str, value: Any, total_batches: int | None = None) -> str:
        if key == "batch" and total_batches is not None and isinstance(value, int):
            return f"{value + 1}/{total_batches}"
        if isinstance(value, float):
            if 0 < abs(value) < 1e-3 or abs(value) >= 1e5:
                return f"{value:.2e}"
            return f"{value:.4f}"
        return str(value)

    def update(self, data: dict[str, Any], total_batches: int | None = None):
        parts = [
            f"{key}:{self._format_value(key, value, total_batches)}"
            for key, value in data.items()
            if value is not None
        ]
        line_content = " | ".join(parts)

        if self._n_chars > len(line_content):
            line_content += " " * (self._n_chars - len(line_content))

        self._n_chars = len(line_content)

        print("\r" + line_content, end="")

    def new_line(self):
        self._n_chars = 0
        print("\n", end="")
