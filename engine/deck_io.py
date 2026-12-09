"""
Eclipse Reservoir Simulation Deck I/O Parser and Serializer.
Handles .DATA master decks, nested INCLUDE expansion, BOX/ENDBOX,
sequential EQUALS/COPY/MULTIPLY/ADD modifiers, and .INC/.GRDECL arrays.
"""

import math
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
            "WCONHIST", "WCONINJE", "DATES", "TSTEP", "SPECGRID", "DIMENS",
            "DX", "DY", "DZ", "DXV", "DYV", "DZV", "TOPS", "ACTNUM", "COORD", "ZCORN",
        }
    )
    MAX_INCLUDE_FILES = 200
    MAX_EXPANDED_CHARS = 30_000_000

    @staticmethod
    def strip_comments(text: str) -> str:
        """Removes Eclipse comments (-- ...) from lines."""
        lines = []
        for line in text.splitlines():
            if "--" in line:
                line = line.split("--", 1)[0]
            lines.append(line)
        return "\n".join(lines)

    @staticmethod
    def _parse_eclipse_float(token: str) -> float:
        s = token.strip().replace("D", "E").replace("d", "e")
        val = float(s)
        if not math.isfinite(val):
            raise ValueError(f"Non-finite numeric value in Eclipse array: {token}")
        return val

    @staticmethod
    def _tokenize_eclipse_records(
        block: str,
        stop_keywords: Optional[frozenset] = None,
    ) -> List[List[str]]:
        """Split an Eclipse keyword block into slash-delimited records of stripped tokens."""
        records: List[List[str]] = []
        cur: List[str] = []
        for m in re.finditer(r"'[^']*'|/|[^\s,/]+", block):
            raw_tok = m.group(0)
            if raw_tok == "/":
                if cur:
                    records.append(cur)
                    cur = []
                else:
                    break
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
    def _scan_block_records_streaming(
        text: str,
        start_pos: int,
        stop_keywords: Optional[frozenset] = None,
        max_records: int = 50_000,
    ) -> Tuple[List[List[str]], int]:
        """Stream records from text[start_pos:] until empty '/' or stop keyword, returning (records, end_pos)."""
        records: List[List[str]] = []
        cur: List[str] = []
        end_pos = start_pos
        for m in re.finditer(r"'[^']*'|/|[^\s,/]+", text[start_pos:]):
            raw_tok = m.group(0)
            tok_end = start_pos + m.end()
            if raw_tok == "/":
                end_pos = tok_end
                if cur:
                    records.append(cur)
                    cur = []
                    if len(records) >= max_records:
                        break
                else:
                    break
            else:
                tok = raw_tok
                is_quoted = tok.startswith("'") and tok.endswith("'") and len(tok) >= 2
                if is_quoted:
                    tok = tok[1:-1].strip()
                elif not cur and stop_keywords and tok.upper() in stop_keywords:
                    end_pos = start_pos + m.start()
                    break
                cur.append(tok)
                end_pos = tok_end
        return records, end_pos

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
        default_box: Optional[Tuple[int, int, int, int, int, int]] = None,
    ) -> Tuple[int, int, int, int, int, int, bool]:
        """Parse optional 1-based inclusive box bounds I1..I2, J1..J2, K1..K2."""
        nx, ny, nz = dimens
        limits = (nx, nx, ny, ny, nz, nz)
        defaults = default_box if default_box is not None else (1, nx, 1, ny, 1, nz)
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
        is_full_grid = (
            (explicit_count == 0 and default_box is None)
            or (i1 == 1 and i2 == nx and j1 == 1 and j2 == ny and k1 == 1 and k2 == nz)
        )
        return i1, i2, j1, j2, k1, k2, is_full_grid

    @classmethod
    def _apply_single_modifier_op(
        cls,
        op: str,
        records: List[List[str]],
        dimens: Tuple[int, int, int],
        properties: Dict[str, np.ndarray],
        active_box: Tuple[int, int, int, int, int, int],
    ) -> None:
        nx, ny, nz = dimens
        if op == "EQUALS":
            for rec in records:
                exp = cls._expand_record_tokens(rec, max_total=10)
                if len(exp) < 2 or not exp[0] or exp[1] is None:
                    continue
                kw = exp[0].upper()
                if kw not in cls.TARGET_PROPERTY_KEYWORDS:
                    continue
                try:
                    val = cls._parse_eclipse_float(exp[1])
                    i1, i2, j1, j2, k1, k2, is_full = cls._parse_box_bounds(exp[2:8], dimens, active_box)
                except ValueError:
                    continue
                if kw not in properties:
                    if is_full:
                        properties[kw] = np.full((nz, ny, nx), val, dtype=np.float64)
                    else:
                        arr = np.zeros((nz, ny, nx), dtype=np.float64)
                        arr[k1 - 1 : k2, j1 - 1 : j2, i1 - 1 : i2] = val
                        properties[kw] = arr
                else:
                    properties[kw] = properties[kw].copy()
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
                    i1, i2, j1, j2, k1, k2, is_full = cls._parse_box_bounds(exp[2:8], dimens, active_box)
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
                    properties[dst] = properties[dst].copy()
                    properties[dst][k1 - 1 : k2, j1 - 1 : j2, i1 - 1 : i2] = properties[src][
                        k1 - 1 : k2, j1 - 1 : j2, i1 - 1 : i2
                    ]

        elif op in {"MULTIPLY", "ADD"}:
            for rec in records:
                exp = cls._expand_record_tokens(rec, max_total=10)
                if len(exp) < 2 or not exp[0] or exp[1] is None:
                    continue
                kw = exp[0].upper()
                if kw not in properties or kw not in cls.TARGET_PROPERTY_KEYWORDS:
                    continue
                try:
                    operand = cls._parse_eclipse_float(exp[1])
                    i1, i2, j1, j2, k1, k2, _ = cls._parse_box_bounds(exp[2:8], dimens, active_box)
                except ValueError:
                    continue
                properties[kw] = properties[kw].copy()
                if op == "MULTIPLY":
                    properties[kw][k1 - 1 : k2, j1 - 1 : j2, i1 - 1 : i2] *= operand
                else:
                    properties[kw][k1 - 1 : k2, j1 - 1 : j2, i1 - 1 : i2] += operand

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
                part = token.split("/", 1)[0]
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
        pattern = re.compile(rf"(?im)^\s*{re.escape(keyword)}\s*\n(.*?)/", re.DOTALL)
        for m in pattern.finditer(clean_text):
            values: List[float] = []
            try:
                for token in m.group(1).split():
                    if token == "/":
                        break
                    cls._append_token_values(token, values, max_values=expected_size)
            except ValueError:
                continue
            if len(values) == expected_size:
                return np.array(values, dtype=np.float64)
        return None

    @classmethod
    def _append_token_values(
        cls,
        token: str,
        values: List[float],
        max_values: int = 250_000,
    ) -> None:
        """Helper to parse repeat tokens like 10*0.2 or single finite floats within a strict memory budget."""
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
            val = cls._parse_eclipse_float(val_str) if val_str else 0.0
            values.extend([val] * count)
        else:
            if len(values) + 1 > max_values:
                raise ValueError(f"Array length exceeds maximum allowed size ({max_values})")
            values.append(cls._parse_eclipse_float(token))

    @classmethod
    def parse_master_deck(cls, filepath: Union[str, Path]) -> Dict:
        """Parses master .DATA file to extract DIMENS, TITLE, and deduplicated INCLUDE files."""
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

        seen_resolved = set()
        include_matches = re.findall(
            r"(?im)^\s*INCLUDE\b\s*(?:['\"]([^'\"]+)['\"]|([^\s]+))(?:\s*/|\s|$)",
            clean_text,
        )
        for q_path, u_path in include_matches:
            inc = (q_path or u_path).strip()
            if not q_path:
                inc = inc.rstrip("/")
            if not inc:
                continue
            resolved = cls.resolve_include_path(path.parent, inc)
            if resolved:
                res_key = resolved.resolve()
                if res_key in seen_resolved:
                    continue
                seen_resolved.add(res_key)
            data_info["includes"].append(
                {
                    "raw_path": inc,
                    "resolved_path": str(resolved) if resolved else None,
                    "exists": resolved.is_file() if resolved else False,
                }
            )
            if len(data_info["includes"]) >= cls.MAX_INCLUDE_FILES:
                break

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
    def _expand_deck_stream(
        cls,
        master_data_path: Path,
        base_dir: Path,
        visited: set,
        all_includes: List[Dict],
        budget: List[int],
    ) -> str:
        """Recursively expand INCLUDE directives in-place with strict deduplication and memory ceiling."""
        resolved = master_data_path.resolve()
        if resolved in visited or len(visited) >= cls.MAX_INCLUDE_FILES:
            return ""
        try:
            if not resolved.is_relative_to(base_dir):
                return ""
        except ValueError:
            return ""
        if not resolved.is_file() or resolved.is_symlink():
            return ""

        visited.add(resolved)
        raw = resolved.read_text(encoding="utf-8", errors="ignore")
        clean = cls.strip_comments(raw)

        inc_pat = re.compile(r"(?im)^\s*INCLUDE\b\s*(?:['\"]([^'\"]+)['\"]|([^\s]+))(?:\s*/[^\n]*|[ \t]*\r?$)")
        out_parts: List[str] = []
        last = 0
        for m in inc_pat.finditer(clean):
            chunk = clean[last : m.start()]
            budget[0] += len(chunk)
            if budget[0] > cls.MAX_EXPANDED_CHARS:
                raise ValueError("Expanded Eclipse deck exceeds maximum allowed character budget")
            out_parts.append(chunk)

            q_path, u_path = m.group(1), m.group(2)
            inc_rel = (q_path or u_path or "").strip()
            if not q_path:
                inc_rel = inc_rel.rstrip("/")
            if inc_rel:
                try:
                    cand = cls.resolve_include_path(resolved.parent, inc_rel)
                    if (not cand or not cand.is_file()) and resolved.parent != base_dir:
                        cand = cls.resolve_include_path(base_dir, inc_rel)
                except ValueError:
                    cand = None
                if cand and cand.is_file():
                    c_res = cand.resolve()
                    if all(item.get("resolved_path") != str(c_res) for item in all_includes):
                        all_includes.append(
                            {
                                "raw_path": inc_rel,
                                "resolved_path": str(c_res),
                                "exists": True,
                            }
                        )
                    expanded = cls._expand_deck_stream(c_res, base_dir, visited, all_includes, budget)
                    out_parts.append(expanded)
            last = m.end()

        tail = clean[last:]
        budget[0] += len(tail)
        if budget[0] > cls.MAX_EXPANDED_CHARS:
            raise ValueError("Expanded Eclipse deck exceeds maximum allowed character budget")
        out_parts.append(tail)
        return "\n".join(out_parts)

    @classmethod
    def load_reservoir_model(cls, master_data_path: Union[str, Path]) -> Dict:
        """
        Loads reservoir dimensions and 3D property arrays (PORO, PERMX, PERMY, PERMZ, NTG)
        following exact Eclipse sequential order across recursive INCLUDEs, BOX/ENDBOX,
        standalone arrays, EQUALS, COPY, MULTIPLY, and ADD blocks.
        """
        master = Path(master_data_path).resolve()
        meta = cls.parse_master_deck(master)
        base_dir = master.parent

        visited: set = set()
        all_includes: List[Dict] = []
        full_clean = cls._expand_deck_stream(master, base_dir, visited, all_includes, [0])

        dimens = meta["dimens"]
        if not dimens:
            dim_match = re.search(r"\b(?:DIMENS|SPECGRID)\s+([0-9]+)\s+([0-9]+)\s+([0-9]+)\b", full_clean, re.IGNORECASE)
            if dim_match:
                dimens = (int(dim_match.group(1)), int(dim_match.group(2)), int(dim_match.group(3)))
                meta["dimens"] = dimens

        if not dimens or len(dimens) != 3 or min(dimens) <= 0:
            raise ValueError("Valid DIMENS / SPECGRID not found in master deck")
        nx, ny, nz = dimens
        if all_includes:
            meta["includes"] = all_includes

        model = {
            "meta": meta,
            "dimens": (nx, ny, nz),
            "properties": {},
        }

        op_pat = re.compile(
            r"(?im)^\s*(SCHEDULE|BOX|ENDBOX|EQUALS|COPY|MULTIPLY|ADD|PORO|PERMX|PERMY|PERMZ|NTG)\b([^\n]*)(?:\n|\Z)"
        )
        active_box = (1, nx, 1, ny, 1, nz)
        pos = 0
        while pos < len(full_clean):
            m = op_pat.search(full_clean, pos)
            if not m:
                break
            kw = m.group(1).upper()
            line_rest = m.group(2).strip()
            pos = m.end()

            if kw == "SCHEDULE":
                break
            if kw == "ENDBOX":
                active_box = (1, nx, 1, ny, 1, nz)
                continue
            if kw == "BOX":
                if line_rest and not line_rest.startswith("/"):
                    records = cls._tokenize_eclipse_records(line_rest)
                else:
                    records, pos = cls._scan_block_records_streaming(full_clean, pos, cls.BLOCK_STOP_KEYWORDS, max_records=4)
                if records:
                    exp = cls._expand_record_tokens(records[0], max_total=8)
                    try:
                        i1, i2, j1, j2, k1, k2, _ = cls._parse_box_bounds(exp[:6], (nx, ny, nz))
                        active_box = (i1, i2, j1, j2, k1, k2)
                    except ValueError:
                        pass
                continue
            if kw in {"EQUALS", "COPY", "MULTIPLY", "ADD"}:
                if line_rest and not line_rest.startswith("/"):
                    continue
                records, pos = cls._scan_block_records_streaming(full_clean, pos, cls.BLOCK_STOP_KEYWORDS)
                cls._apply_single_modifier_op(kw, records, (nx, ny, nz), model["properties"], active_box)
                continue

            # Standalone property array block (PORO, PERMX, PERMY, PERMZ, NTG)
            if line_rest and not re.match(r"^[0-9.*+\-/EeDd\s]+$", line_rest):
                continue

            i1, i2, j1, j2, k1, k2 = active_box
            expected_box_size = (i2 - i1 + 1) * (j2 - j1 + 1) * (k2 - k1 + 1)
            values: List[float] = []
            slash_hit = False

            if line_rest:
                for tok in line_rest.split():
                    if tok == "/":
                        slash_hit = True
                        break
                    if "/" in tok:
                        part = tok.split("/", 1)[0]
                        if part:
                            cls._append_token_values(part, values, max_values=expected_box_size)
                        slash_hit = True
                        break
                    cls._append_token_values(tok, values, max_values=expected_box_size)

            if not slash_hit:
                tok_pat = re.compile(r"\S+")
                for tm in tok_pat.finditer(full_clean, pos):
                    tok = tm.group(0)
                    pos = tm.end()
                    if tok == "/":
                        slash_hit = True
                        break
                    if "/" in tok:
                        part = tok.split("/", 1)[0]
                        if part:
                            cls._append_token_values(part, values, max_values=expected_box_size)
                        slash_hit = True
                        break
                    cls._append_token_values(tok, values, max_values=expected_box_size)

            if len(values) == expected_box_size:
                box_shape = (k2 - k1 + 1, j2 - j1 + 1, i2 - i1 + 1)
                arr_box = np.array(values, dtype=np.float64).reshape(box_shape)
                if active_box == (1, nx, 1, ny, 1, nz):
                    model["properties"][kw] = arr_box
                else:
                    if kw not in model["properties"]:
                        model["properties"][kw] = np.zeros((nz, ny, nx), dtype=np.float64)
                    else:
                        model["properties"][kw] = model["properties"][kw].copy()
                    model["properties"][kw][k1 - 1 : k2, j1 - 1 : j2, i1 - 1 : i2] = arr_box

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
