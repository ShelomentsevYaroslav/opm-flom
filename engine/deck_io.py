"""
Eclipse Reservoir Simulation Deck I/O Parser and Serializer.
Handles .DATA master decks and .INC/.GRDECL modular property files.
"""

from pathlib import Path
import re
from typing import Dict, List, Optional, Tuple, Union
import numpy as np


class DeckParser:
    """Robust parser and writer for Eclipse reservoir simulation files."""

    TARGET_PROPERTY_KEYWORDS = ("PORO", "PERMX", "PERMY", "PERMZ", "NTG")
    BLOCK_STOP_KEYWORDS = frozenset(
        {
            "RUNSPEC", "GRID", "EDIT", "PROPS", "REGIONS", "SOLUTION", "SUMMARY",
            "SCHEDULE", "END", "EQUALS", "COPY", "MULTIPLY", "ADD", "BOX", "ENDBOX",
            "INCLUDE", "SWOF", "SGOF", "PVDO", "PVTO", "PVTW", "PVDG", "ROCK",
            "DENSITY", "GRAVITY", "EQUIL", "WELSPECS", "COMPDAT", "WCONPROD",
            "WCONINJE", "DATES", "TSTEP",
        }
    )

    @staticmethod
    def _tokenize_eclipse_records(
        block: str,
        stop_keywords: Optional[frozenset] = None,
    ) -> List[List[str]]:
        """Split an Eclipse keyword block into slash-delimited records of stripped tokens."""
        records: List[List[str]] = []
        cur: List[str] = []
        for raw_tok in re.findall(r"'[^']*'|/|[^\s,/]+", block):
            if raw_tok == "/":
                if cur:
                    records.append(cur)
                    cur = []
                else:
                    break
            elif raw_tok.endswith("/") and len(raw_tok) > 1:
                inner = raw_tok[:-1].strip()
                is_quoted = inner.startswith("'") and inner.endswith("'") and len(inner) >= 2
                if is_quoted:
                    inner = inner[1:-1].strip()
                elif not cur and stop_keywords and inner.upper() in stop_keywords:
                    break
                cur.append(inner)
                records.append(cur)
                cur = []
            else:
                tok = raw_tok
                is_quoted = tok.startswith("'") and tok.endswith("'") and len(tok) >= 2
                if is_quoted:
                    tok = tok[1:-1].strip()
                elif not cur and stop_keywords and tok.upper() in stop_keywords:
                    break
                cur.append(tok)
        return records

    @staticmethod
    def _expand_record_tokens(tokens: List[str], max_total: int = 16) -> List[Optional[str]]:
        """Expand Eclipse n* default repeats inside a single record."""
        expanded: List[Optional[str]] = []
        for t in tokens:
            m = re.match(r"^(\d+)\*(.*)$", t)
            if m:
                cnt = min(int(m.group(1)), max(0, max_total - len(expanded)))
                val = m.group(2).strip()
                expanded.extend([val if val != "" else None] * cnt)
            else:
                if len(expanded) >= max_total:
                    break
                expanded.append(t)
        return expanded

    @staticmethod
    def _parse_box_bounds(
        tokens: List[Optional[str]],
        dimens: Tuple[int, int, int],
    ) -> Tuple[int, int, int, int, int, int, bool]:
        """Parse optional 1-based inclusive box bounds I1..I2, J1..J2, K1..K2."""
        nx, ny, nz = dimens
        limits = (nx, nx, ny, ny, nz, nz)
        defaults = (1, nx, 1, ny, 1, nz)
        parsed: List[int] = []
        explicit_count = 0
        for idx in range(6):
            tok = tokens[idx] if idx < len(tokens) else None
            if tok is None or tok == "":
                parsed.append(defaults[idx])
            else:
                explicit_count += 1
                val = int(float(tok))
                parsed.append(max(1, min(limits[idx], val)))
        i1, i2 = min(parsed[0], parsed[1]), max(parsed[0], parsed[1])
        j1, j2 = min(parsed[2], parsed[3]), max(parsed[2], parsed[3])
        k1, k2 = min(parsed[4], parsed[5]), max(parsed[4], parsed[5])
        is_full_grid = (explicit_count == 0) or (i1 == 1 and i2 == nx and j1 == 1 and j2 == ny and k1 == 1 and k2 == nz)
        return i1, i2, j1, j2, k1, k2, is_full_grid

    @classmethod
    def apply_grid_modifiers(
        cls,
        clean_text: str,
        dimens: Tuple[int, int, int],
        properties: Dict[str, np.ndarray],
        equals_initialized: set,
    ) -> None:
        """Apply EQUALS, COPY, and MULTIPLY blocks in exact order of appearance."""
        nx, ny, nz = dimens
        pattern = re.compile(r"(?im)^\s*(EQUALS|COPY|MULTIPLY)\b[^\n]*\n")
        for match in pattern.finditer(clean_text):
            op = match.group(1).upper()
            tail = clean_text[match.end() : match.end() + 65536]
            records = cls._tokenize_eclipse_records(tail, stop_keywords=cls.BLOCK_STOP_KEYWORDS)

            if op == "EQUALS":
                for rec in records:
                    exp = cls._expand_record_tokens(rec, max_total=10)
                    if len(exp) < 2 or not exp[0] or exp[1] is None:
                        continue
                    kw = exp[0].upper()
                    if kw not in cls.TARGET_PROPERTY_KEYWORDS:
                        continue
                    if kw in properties and kw not in equals_initialized:
                        continue
                    try:
                        val = float(exp[1])
                        i1, i2, j1, j2, k1, k2, is_full = cls._parse_box_bounds(exp[2:8], dimens)
                    except ValueError:
                        continue
                    if kw not in properties:
                        if is_full:
                            properties[kw] = np.full((nz, ny, nx), val, dtype=np.float64)
                        else:
                            arr = np.zeros((nz, ny, nx), dtype=np.float64)
                            arr[k1 - 1 : k2, j1 - 1 : j2, i1 - 1 : i2] = val
                            properties[kw] = arr
                        equals_initialized.add(kw)
                    else:
                        properties[kw][k1 - 1 : k2, j1 - 1 : j2, i1 - 1 : i2] = val

            elif op == "COPY":
                for rec in records:
                    exp = cls._expand_record_tokens(rec, max_total=10)
                    if len(exp) < 2 or not exp[0] or not exp[1]:
                        continue
                    src = exp[0].upper()
                    dst = exp[1].upper()
                    if src not in properties or dst not in cls.TARGET_PROPERTY_KEYWORDS:
                        continue
                    try:
                        i1, i2, j1, j2, k1, k2, is_full = cls._parse_box_bounds(exp[2:8], dimens)
                    except ValueError:
                        continue
                    if dst not in properties:
                        if is_full:
                            properties[dst] = properties[src].copy()
                        else:
                            arr = np.zeros_like(properties[src])
                            arr[k1 - 1 : k2, j1 - 1 : j2, i1 - 1 : i2] = properties[src][
                                k1 - 1 : k2, j1 - 1 : j2, i1 - 1 : i2
                            ]
                            properties[dst] = arr
                    else:
                        properties[dst][k1 - 1 : k2, j1 - 1 : j2, i1 - 1 : i2] = properties[src][
                            k1 - 1 : k2, j1 - 1 : j2, i1 - 1 : i2
                        ]

            elif op == "MULTIPLY":
                for rec in records:
                    exp = cls._expand_record_tokens(rec, max_total=10)
                    if len(exp) < 2 or not exp[0] or exp[1] is None:
                        continue
                    kw = exp[0].upper()
                    if kw not in properties or kw not in cls.TARGET_PROPERTY_KEYWORDS:
                        continue
                    try:
                        factor = float(exp[1])
                        i1, i2, j1, j2, k1, k2, _ = cls._parse_box_bounds(exp[2:8], dimens)
                    except ValueError:
                        continue
                    properties[kw] = properties[kw].copy()
                    properties[kw][k1 - 1 : k2, j1 - 1 : j2, i1 - 1 : i2] *= factor

    @classmethod
    def parse_equals_blocks(
        cls,
        clean_text: str,
        dimens: Tuple[int, int, int],
        properties: Dict[str, np.ndarray],
        equals_initialized: set,
    ) -> None:
        """Populate or update TARGET_PROPERTY_KEYWORDS from Eclipse EQUALS blocks."""
        pattern = re.compile(r"(?im)^\s*EQUALS\b[^\n]*\n")
        nx, ny, nz = dimens
        for match in pattern.finditer(clean_text):
            tail = clean_text[match.end() : match.end() + 65536]
            for rec in cls._tokenize_eclipse_records(tail, stop_keywords=cls.BLOCK_STOP_KEYWORDS):
                exp = cls._expand_record_tokens(rec, max_total=10)
                if len(exp) < 2 or not exp[0] or exp[1] is None:
                    continue
                kw = exp[0].upper()
                if kw not in cls.TARGET_PROPERTY_KEYWORDS:
                    continue
                if kw in properties and kw not in equals_initialized:
                    continue
                try:
                    val = float(exp[1])
                    i1, i2, j1, j2, k1, k2, is_full = cls._parse_box_bounds(exp[2:8], dimens)
                except ValueError:
                    continue

                if kw not in properties:
                    if is_full:
                        properties[kw] = np.full((nz, ny, nx), val, dtype=np.float64)
                    else:
                        arr = np.zeros((nz, ny, nx), dtype=np.float64)
                        arr[k1 - 1 : k2, j1 - 1 : j2, i1 - 1 : i2] = val
                        properties[kw] = arr
                    equals_initialized.add(kw)
                else:
                    properties[kw][k1 - 1 : k2, j1 - 1 : j2, i1 - 1 : i2] = val

    @classmethod
    def parse_copy_blocks(
        cls,
        clean_text: str,
        dimens: Tuple[int, int, int],
        properties: Dict[str, np.ndarray],
    ) -> None:
        """Copy full or box-scoped property arrays between keywords via Eclipse COPY blocks."""
        pattern = re.compile(r"(?im)^\s*COPY\b[^\n]*\n")
        for match in pattern.finditer(clean_text):
            tail = clean_text[match.end() : match.end() + 65536]
            for rec in cls._tokenize_eclipse_records(tail, stop_keywords=cls.BLOCK_STOP_KEYWORDS):
                exp = cls._expand_record_tokens(rec, max_total=10)
                if len(exp) < 2 or not exp[0] or not exp[1]:
                    continue
                src = exp[0].upper()
                dst = exp[1].upper()
                if src not in properties or dst not in cls.TARGET_PROPERTY_KEYWORDS:
                    continue
                try:
                    i1, i2, j1, j2, k1, k2, is_full = cls._parse_box_bounds(exp[2:8], dimens)
                except ValueError:
                    continue
                if dst not in properties:
                    if is_full:
                        properties[dst] = properties[src].copy()
                    else:
                        arr = np.zeros_like(properties[src])
                        arr[k1 - 1 : k2, j1 - 1 : j2, i1 - 1 : i2] = properties[src][
                            k1 - 1 : k2, j1 - 1 : j2, i1 - 1 : i2
                        ]
                        properties[dst] = arr
                else:
                    properties[dst][k1 - 1 : k2, j1 - 1 : j2, i1 - 1 : i2] = properties[src][
                        k1 - 1 : k2, j1 - 1 : j2, i1 - 1 : i2
                    ]

    @staticmethod
    def strip_comments(text: str) -> str:
        """Removes Eclipse comments (-- ...) from lines."""
        lines = []
        for line in text.splitlines():
            if "--" in line:
                line = line.split("--", 1)[0]
            lines.append(line)
        return "\n".join(lines)

    @classmethod
    def parse_include_array(
        cls,
        filepath: Union[str, Path],
        expected_size: Optional[int] = None,
        max_values: Optional[int] = None,
    ) -> Tuple[str, np.ndarray]:
        """
        Parses an Eclipse .INC property file (e.g., PORO, PERMX, NTG).
        Handles repeat notation like '25*0.12' or '1*' with strict memory guard.
        Returns (keyword, numpy_1d_array).
        """
        path = Path(filepath)
        if not path.is_file():
            raise FileNotFoundError(f"Include file not found: {path}")

        raw_text = path.read_text(encoding="utf-8", errors="ignore")
        clean_text = cls.strip_comments(raw_text)

        tokens = clean_text.split()
        if not tokens:
            raise ValueError(f"Empty include file: {path}")

        keyword = tokens[0].upper()
        cap = expected_size if expected_size is not None else (max_values or 250_000)
        values: List[float] = []

        for token in tokens[1:]:
            if token == "/":
                break
            if "/" in token:
                part = token.replace("/", "")
                if part:
                    cls._append_token_values(part, values, max_values=cap)
                break
            cls._append_token_values(token, values, max_values=cap)

        arr = np.array(values, dtype=np.float64)
        if expected_size is not None and arr.size != expected_size:
            raise ValueError(f"Expected {expected_size} values in {path.name}, got {arr.size}")

        return keyword, arr

    @classmethod
    def parse_named_array_from_text(
        cls,
        clean_text: str,
        keyword: str,
        expected_size: int,
    ) -> Optional[np.ndarray]:
        """Extracts a named 1D property array from an inline .DATA or multi-keyword .INC/.GRDECL text."""
        pattern = re.compile(rf"(?im)^\s*{re.escape(keyword)}\b[^\n]*\n(.*?)/", re.DOTALL)
        m = pattern.search(clean_text)
        if not m:
            return None
        values: List[float] = []
        for token in m.group(1).split():
            if token == "/":
                break
            cls._append_token_values(token, values, max_values=expected_size)
        if len(values) != expected_size:
            return None
        return np.array(values, dtype=np.float64)

    @classmethod
    def _append_token_values(
        cls,
        token: str,
        values: List[float],
        max_values: int = 250_000,
    ) -> None:
        """Helper to parse repeat tokens like 10*0.2 or single floats within a strict memory budget."""
        if "*" in token:
            parts = token.split("*", 1)
            if not parts[0]:
                raise ValueError(f"Malformed repeat token in Eclipse array: {token}")
            try:
                count = int(parts[0])
            except ValueError as exc:
                raise ValueError(f"Invalid repeat count in Eclipse array: {token}") from exc
            if count <= 0 or count > 1_000_000 or (len(values) + count) > max_values:
                raise ValueError(f"Invalid or oversized repeat count in Eclipse array: {count}")
            val_str = parts[1]
            try:
                val = float(val_str) if val_str else 0.0
            except ValueError as exc:
                raise ValueError(f"Invalid numeric value in repeat token: {token}") from exc
            values.extend([val] * count)
        else:
            if len(values) + 1 > max_values:
                raise ValueError(f"Array length exceeds maximum allowed size ({max_values})")
            try:
                values.append(float(token))
            except ValueError:
                pass

    @classmethod
    def parse_master_deck(cls, filepath: Union[str, Path]) -> Dict:
        """Parses master .DATA file to extract DIMENS, TITLE, and INCLUDE files."""
        path = Path(filepath).resolve()
        if not path.is_file():
            raise FileNotFoundError(f"Master deck file not found: {path}")

        raw_text = path.read_text(encoding="utf-8", errors="ignore")
        clean_text = cls.strip_comments(raw_text)

        data_info = {
            "path": str(path),
            "dir": str(path.parent),
            "title": "UNTITLED",
            "dimens": None,
            "includes": [],
        }

        title_match = re.search(r"TITLE\s*\n\s*(.*?)(?=\n\s*[A-Z]|\n\s*DIMENS|\Z)", clean_text, re.DOTALL | re.IGNORECASE)
        if title_match:
            data_info["title"] = title_match.group(1).strip()

        dim_match = re.search(r"\b(?:DIMENS|SPECGRID)\s+([0-9]+)\s+([0-9]+)\s+([0-9]+)\b", clean_text, re.IGNORECASE)
        if dim_match:
            nx = int(dim_match.group(1))
            ny = int(dim_match.group(2))
            nz = int(dim_match.group(3))
            data_info["dimens"] = (nx, ny, nz)

        include_matches = re.findall(
            r"INCLUDE\s*(?:['\"]([^'\"]+)['\"]|([^\s/]+))\s*/?",
            clean_text,
            re.IGNORECASE,
        )
        for q_path, u_path in include_matches:
            inc = (q_path or u_path).strip()
            if not inc:
                continue
            resolved = cls.resolve_include_path(path.parent, inc)
            data_info["includes"].append(
                {
                    "raw_path": inc,
                    "resolved_path": str(resolved) if resolved else None,
                    "exists": resolved.is_file() if resolved else False,
                }
            )

        return data_info

    @classmethod
    def resolve_include_path(cls, base_dir: Union[str, Path], include_str: str) -> Optional[Path]:
        """Resolves include path handling slashes, casing, and EX1 SCHEDULE typo inside base_dir."""
        base = Path(base_dir).resolve()
        norm_inc = include_str.replace("\\", "/").strip()
        if not norm_inc or norm_inc.startswith("/") or "\x00" in norm_inc:
            raise ValueError("Invalid include path")
        candidate = (base / norm_inc).resolve()
        if not candidate.is_relative_to(base):
            raise ValueError("Include path escapes deck directory")

        if candidate.is_file():
            return candidate

        target_name = Path(norm_inc).name.lower()
        subdirs = [base] + [d for d in base.rglob("*") if d.is_dir() and d.resolve().is_relative_to(base)]
        for d in subdirs:
            for f in d.iterdir():
                if not f.is_file() or f.is_symlink() or not f.resolve().is_relative_to(base):
                    continue
                if f.name.lower() == target_name:
                    return f
                if target_name == "schedule.sch" and f.name.lower() == "schedulre.sch":
                    return f

        return candidate

    @classmethod
    def load_reservoir_model(cls, master_data_path: Union[str, Path]) -> Dict:
        """
        Loads reservoir dimensions and 3D property arrays (PORO, PERMX, PERMY, PERMZ, NTG)
        from INCLUDE files (including multi-keyword files) and inline .DATA sections.
        """
        meta = cls.parse_master_deck(master_data_path)
        dimens = meta["dimens"]
        if not dimens or len(dimens) != 3 or min(dimens) <= 0:
            raise ValueError("Valid DIMENS / SPECGRID not found in master deck")
        nx, ny, nz = dimens
        total_cells = nx * ny * nz

        model = {
            "meta": meta,
            "dimens": (nx, ny, nz),
            "properties": {},
        }
        loaded_texts: List[str] = []

        # 1. Scan INCLUDE files (single-keyword or multi-keyword)
        for inc_info in meta["includes"]:
            resolved = inc_info["resolved_path"]
            if not resolved or not Path(resolved).is_file():
                continue
            inc_clean: Optional[str] = None
            try:
                inc_clean = cls.strip_comments(Path(resolved).read_text(encoding="utf-8", errors="ignore"))
                loaded_texts.append(inc_clean)
            except Exception:
                inc_clean = None

            try:
                kw, arr = cls.parse_include_array(resolved, expected_size=total_cells)
                if arr.size == total_cells and kw in cls.TARGET_PROPERTY_KEYWORDS:
                    model["properties"][kw] = arr.reshape((nz, ny, nx))
            except Exception:
                pass

            # Multi-keyword include fallback (.GRDECL / combined .INC)
            if inc_clean is not None:
                try:
                    for kw in cls.TARGET_PROPERTY_KEYWORDS:
                        if kw not in model["properties"]:
                            arr = cls.parse_named_array_from_text(inc_clean, kw, expected_size=total_cells)
                            if arr is not None:
                                model["properties"][kw] = arr.reshape((nz, ny, nx))
                except Exception:
                    pass

        # 2. Inline fallback in master .DATA
        master_clean = cls.strip_comments(Path(master_data_path).read_text(encoding="utf-8", errors="ignore"))
        loaded_texts.append(master_clean)
        if len(model["properties"]) < len(cls.TARGET_PROPERTY_KEYWORDS):
            for kw in cls.TARGET_PROPERTY_KEYWORDS:
                if kw not in model["properties"]:
                    try:
                        arr = cls.parse_named_array_from_text(master_clean, kw, expected_size=total_cells)
                        if arr is not None:
                            model["properties"][kw] = arr.reshape((nz, ny, nx))
                    except Exception:
                        pass

        # 3. EQUALS, COPY, and MULTIPLY blocks across INCLUDE files and master .DATA
        equals_initialized = set()
        for txt in loaded_texts:
            cls.apply_grid_modifiers(txt, (nx, ny, nz), model["properties"], equals_initialized)

        return model

    @classmethod
    def write_property_inc(
        cls,
        filepath: Union[str, Path],
        keyword: str,
        array_3d: np.ndarray,
        values_per_line: int = 5,
        fmt: str = "{:12.6f}"
    ) -> Path:
        """
        Writes a 3D numpy array (Nz, Ny, Nx) to an Eclipse .INC file.
        Uses standard Eclipse layout: 5 numbers per line, layer separation, trailing slash.
        """
        out_path = Path(filepath)
        out_path.parent.mkdir(parents=True, exist_ok=True)

        nz, ny, nx = array_3d.shape
        lines = [keyword.upper()]

        for k in range(nz):
            layer = array_3d[k, :, :].flatten()  # I varies fastest, then J
            layer_tokens = []
            for idx, val in enumerate(layer):
                layer_tokens.append(fmt.format(float(val)))
                if (idx + 1) % values_per_line == 0:
                    lines.append("  " + "  ".join(layer_tokens))
                    layer_tokens = []
            if layer_tokens:
                lines.append("  " + "  ".join(layer_tokens))
            # Blank line between layers for clean Eclipse structure
            if k < nz - 1:
                lines.append("")

        lines.append("  /")
        out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        return out_path
