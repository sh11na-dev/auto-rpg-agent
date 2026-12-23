"""Pure-Python AliceSoft AIN v12 binary parser and HLL table patcher (Rance 10).

Zero external dependencies (stdlib zlib/struct/hashlib only). Supports both
AI2-compressed (standard Rance10.ain) and uncompressed VERS AIN v12 binaries,
auto-detecting GBK (Chinese patches) vs Shift-JIS/CP932 (Japanese original).
"""

from __future__ import annotations

import hashlib
import struct
import zlib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

AI2_MAGIC = b"AI2\x00\x00\x00\x00\x00"

# AliceSoft AIN data type constants (from libsys4 / alice-tools)
AIN_VOID = 0
AIN_INT = 10
AIN_FLOAT = 11
AIN_STRING = 12
AIN_STRUCT = 13
AIN_BOOL = 47
AIN_LONG_INT = 55
AIN_DELEGATE = 63
AIN_ARRAY = 79
AIN_REF_ARRAY = 80
AIN_REF_TYPES = {18, 19, 20, 21, 22, 23, 24, 25, 31, 32, 51, 52, 59, 60, 67, 69, 75, 80, 93}
AIN_NO_INITVAL_TYPES = {AIN_STRUCT, AIN_DELEGATE, AIN_ARRAY, *AIN_REF_TYPES}

DATA_TYPE_NAMES: Dict[int, str] = {
    0: "void",
    10: "int",
    11: "float",
    12: "string",
    13: "struct",
    14: "array<int>",
    15: "array<float>",
    16: "array<string>",
    17: "array<struct>",
    18: "ref int",
    19: "ref float",
    20: "ref string",
    21: "ref struct",
    27: "functype",
    47: "bool",
    55: "lint",
    63: "delegate",
    79: "array",
    80: "ref array",
    82: "wrap",
    86: "option",
    89: "iface",
    92: "enum",
}


@dataclass
class AinType:
    data: int
    struc: int = -1
    rank: int = 0
    array_type: Optional["AinType"] = None

    def format(self, struct_names: Optional[List[str]] = None) -> str:
        base = DATA_TYPE_NAMES.get(self.data, f"type_{self.data}")
        if self.data in (AIN_STRUCT, 21, 89) and self.struc >= 0:
            sname = (
                struct_names[self.struc]
                if struct_names and self.struc < len(struct_names)
                else f"struct#{self.struc}"
            )
            base = f"{base}<{sname}>"
        if self.array_type is not None:
            return f"{base}[{self.array_type.format(struct_names)}]"
        return base


@dataclass
class AinVariable:
    index: int
    name: str
    name2: str
    var_type: AinType
    group_index: int = -1


@dataclass
class AinFunction:
    index: int
    address: int
    name: str
    return_type: AinType
    nr_args: int
    nr_vars: int
    is_lambda: int = 0
    crc: int = 0
    vars: List[AinVariable] = field(default_factory=list)


@dataclass
class AinStruct:
    index: int
    name: str
    constructor: int
    destructor: int
    members: List[AinVariable] = field(default_factory=list)


@dataclass
class AinHllFunction:
    name: str
    return_type: int
    arg_names: List[str] = field(default_factory=list)
    arg_types: List[int] = field(default_factory=list)


@dataclass
class AinHllLibrary:
    index: int
    name: str
    functions: List[AinHllFunction] = field(default_factory=list)


@dataclass
class AinFile:
    version: int
    source_sha256: str
    plain_sha256: str
    was_ai2: bool
    encoding: str
    sections: Dict[str, Tuple[int, int]]
    functions: List[AinFunction] = field(default_factory=list)
    globals: List[AinVariable] = field(default_factory=list)
    structures: List[AinStruct] = field(default_factory=list)
    hll_libraries: List[AinHllLibrary] = field(default_factory=list)
    code_size: int = 0


def decode_ain_bytes(raw: bytes) -> Tuple[bytes, bool]:
    """Decompress AI2 container or accept raw VERS AIN bytes."""
    if raw[:8] == AI2_MAGIC:
        if len(raw) < 16:
            raise ValueError("Truncated AI2 header in AIN file.")
        out_len, in_len = struct.unpack_from("<II", raw, 8)
        payload = raw[16 : 16 + in_len]
        plain = zlib.decompress(payload)
        if len(plain) != out_len:
            raise ValueError(f"AI2 decompressed length mismatch: expected {out_len}, got {len(plain)}")
        return plain, True
    if raw[:4] == b"VERS":
        return raw, False
    raise ValueError(f"Unrecognized AIN header magic: {raw[:8]!r}")


def encode_ain_bytes(plain: bytes, compress_ai2: bool = True) -> bytes:
    """Re-pack plain AIN bytes into an AI2 zlib container."""
    if not compress_ai2:
        return plain
    compressed = zlib.compress(plain, level=6)
    return AI2_MAGIC + struct.pack("<II", len(plain), len(compressed)) + compressed


class _Reader:
    def __init__(self, buf: bytes, encoding: str = "gbk") -> None:
        self.buf = buf
        self.size = len(buf)
        self.pos = 0
        self.encoding = encoding

    def i32(self) -> int:
        val = struct.unpack_from("<i", self.buf, self.pos)[0]
        self.pos += 4
        return val

    def u32(self) -> int:
        val = struct.unpack_from("<I", self.buf, self.pos)[0]
        self.pos += 4
        return val

    def cstr_bytes(self) -> bytes:
        end = self.buf.find(b"\x00", self.pos)
        if end == -1:
            end = self.size
        raw = self.buf[self.pos : end]
        self.pos = min(end + 1, self.size)
        return raw

    def cstr(self) -> str:
        raw = self.cstr_bytes()
        try:
            return raw.decode(self.encoding)
        except UnicodeDecodeError:
            fallback = "cp932" if self.encoding == "gbk" else "gbk"
            return raw.decode(fallback, errors="replace")

    def read_type(self, version: int) -> AinType:
        data = self.i32()
        struc = self.i32()
        rank = self.i32()
        arr_type = None
        if version >= 11 and rank:
            arr_type = self.read_type(version)
        return AinType(data=data, struc=struc, rank=rank, array_type=arr_type)

    def read_variable_initval(self, var_type: AinType) -> None:
        has_initval = self.i32()
        if not has_initval:
            return
        if var_type.data == AIN_STRING:
            self.cstr_bytes()
        elif var_type.data in AIN_NO_INITVAL_TYPES:
            return
        else:
            self.i32()

    def read_variables(self, count: int, version: int, is_global: bool = False) -> List[AinVariable]:
        out: List[AinVariable] = []
        for idx in range(count):
            name = self.cstr()
            name2 = self.cstr() if version >= 12 else ""
            vtype = self.read_type(version)
            group_idx = -1
            if is_global:
                if version >= 5:
                    group_idx = self.i32()
            else:
                if version >= 8:
                    self.read_variable_initval(vtype)
            out.append(AinVariable(index=idx, name=name, name2=name2, var_type=vtype, group_index=group_idx))
        return out


def _detect_encoding(plain: bytes) -> str:
    """Heuristically choose cp932 vs gbk by testing FUNC/STRT/MSG1 decode errors."""
    sample = plain[: min(len(plain), 65536)]
    gbk_err = 0
    sjis_err = 0
    # Sample NUL-terminated tokens from the middle of the file if large enough
    if len(plain) > 200_000:
        sample = plain[len(plain) // 2 : len(plain) // 2 + 65536]
    for token in sample.split(b"\x00")[:500]:
        if len(token) < 2 or all(b < 0x80 for b in token):
            continue
        try:
            token.decode("cp932")
        except UnicodeDecodeError:
            sjis_err += 1
        try:
            token.decode("gbk")
        except UnicodeDecodeError:
            gbk_err += 1
    return "cp932" if sjis_err < gbk_err else "gbk"


def _find_known_sections(plain: bytes) -> Dict[str, Tuple[int, int]]:
    """Scan sequentially across standard AIN v12 sections."""
    # Because CODE/MSG1/STR0/SWI0/DELG have variable structures, we walk sequentially
    # through known section tags starting at offset 0.
    r = _Reader(plain)
    sections: Dict[str, Tuple[int, int]] = {}
    version = 12

    while r.pos + 4 <= r.size:
        tag_bytes = plain[r.pos : r.pos + 4]
        try:
            tag = tag_bytes.decode("ascii")
        except UnicodeDecodeError:
            break
        start = r.pos
        r.pos += 4

        if tag == "VERS":
            version = r.i32()
        elif tag in ("KEYC", "MAIN", "MSGF", "GVER"):
            r.i32()
        elif tag == "CODE":
            code_sz = r.u32()
            r.pos += code_sz
        elif tag == "FUNC":
            count = r.i32()
            for _ in range(count):
                r.i32()  # address
                while r.pos < r.size and plain[r.pos] == 0xFF:
                    r.pos += 1
                r.cstr_bytes()  # name
                if 1 < version < 7:
                    r.i32()
                r.read_type(version) if version >= 11 else (r.i32(), r.i32())
                r.i32()  # nr_args
                nr_vars = r.i32()
                if version >= 11:
                    r.i32()  # is_lambda
                if version > 1:
                    r.i32()  # crc
                if nr_vars > 0:
                    r.read_variables(nr_vars, version, is_global=False)
        elif tag == "GLOB":
            count = r.i32()
            r.read_variables(count, version, is_global=True)
        elif tag == "GSET":
            count = r.i32()
            for _ in range(count):
                r.i32()  # global_index
                dtype = r.i32()
                if dtype == AIN_STRING:
                    r.cstr_bytes()
                else:
                    r.i32()
        elif tag == "STRT":
            count = r.i32()
            for _ in range(count):
                r.cstr_bytes()
                if version >= 11:
                    nr_if = r.i32()
                    r.pos += nr_if * 8
                r.i32()  # ctor
                r.i32()  # dtor
                nr_members = r.i32()
                r.read_variables(nr_members, version, is_global=False)
        elif tag in ("MSG0", "STR0", "OBJG", "FNAM"):
            count = r.i32()
            for _ in range(count):
                r.cstr_bytes()
        elif tag == "MSG1":
            count = r.i32()
            r.i32()  # unknown/flags
            for _ in range(count):
                slen = r.u32()
                r.pos += slen
        elif tag == "HLL0":
            nr_libs = r.i32()
            for _ in range(nr_libs):
                r.cstr_bytes()
                nr_fns = r.i32()
                for _ in range(nr_fns):
                    r.cstr_bytes()
                    r.i32()  # ret type
                    nr_args = r.i32()
                    for _ in range(nr_args):
                        r.cstr_bytes()
                        r.i32()
        elif tag == "SWI0":
            nr_sw = r.i32()
            for _ in range(nr_sw):
                r.i32()  # case_type
                r.i32()  # default_addr
                nr_cases = r.i32()
                r.pos += nr_cases * 8
        elif tag == "DELG":
            delg_sz = r.u32()
            # In AIN v6+, DELG stores its section byte length (including the 4-byte size field itself)
            if delg_sz >= 4 and start + 4 + delg_sz <= r.size:
                r.pos = start + 4 + delg_sz
            else:
                nr_delg = delg_sz
                for _ in range(nr_delg):
                    r.cstr_bytes()
                    r.read_type(version) if version >= 11 else (r.i32(), r.i32())
                    r.i32()  # nr_args
                    nr_vars = r.i32()
                    r.read_variables(nr_vars, version, is_global=False)
        elif tag == "ENUM":
            nr_enums = r.i32()
            for _ in range(nr_enums):
                r.cstr_bytes()
        elif tag == "FNCT":
            fnct_sz = r.u32()
            if fnct_sz >= 4 and start + 4 + fnct_sz <= r.size:
                r.pos = start + 4 + fnct_sz
            else:
                nr_ft = fnct_sz
                for _ in range(nr_ft):
                    r.cstr_bytes()
                    r.read_type(version) if version >= 11 else (r.i32(), r.i32())
                    r.i32()
                    nr_vars = r.i32()
                    r.read_variables(nr_vars, version, is_global=False)
        else:
            # Stop gracefully if an unknown trailing section appears
            break

        sections[tag] = (start, r.pos)

    return sections


def parse_ain_bytes(raw: bytes, encoding: Optional[str] = None) -> AinFile:
    """Parse an AIN v12 binary (compressed AI2 or raw VERS) into structured metadata."""
    source_sha = hashlib.sha256(raw).hexdigest()
    plain, was_ai2 = decode_ain_bytes(raw)
    plain_sha = hashlib.sha256(plain).hexdigest()
    enc = encoding or _detect_encoding(plain)
    sections = _find_known_sections(plain)

    version = 0
    if "VERS" in sections:
        version = struct.unpack_from("<i", plain, sections["VERS"][0] + 4)[0]

    code_size = 0
    if "CODE" in sections:
        code_size = struct.unpack_from("<I", plain, sections["CODE"][0] + 4)[0]

    functions: List[AinFunction] = []
    if "FUNC" in sections:
        r = _Reader(plain, enc)
        r.pos = sections["FUNC"][0] + 4
        count = r.i32()
        for idx in range(count):
            addr = r.i32()
            while r.pos < r.size and plain[r.pos] == 0xFF:
                r.pos += 1
            name = r.cstr()
            if 1 < version < 7:
                r.i32()
            ret_type = r.read_type(version) if version >= 11 else AinType(data=r.i32(), struc=r.i32())
            nr_args = r.i32()
            nr_vars = r.i32()
            is_lambda = r.i32() if version >= 11 else 0
            crc = r.i32() if version > 1 else 0
            fvars = r.read_variables(nr_vars, version, is_global=False) if nr_vars > 0 else []
            functions.append(
                AinFunction(
                    index=idx,
                    address=addr,
                    name=name,
                    return_type=ret_type,
                    nr_args=nr_args,
                    nr_vars=nr_vars,
                    is_lambda=is_lambda,
                    crc=crc,
                    vars=fvars,
                )
            )

    globals_list: List[AinVariable] = []
    if "GLOB" in sections:
        r = _Reader(plain, enc)
        r.pos = sections["GLOB"][0] + 4
        count = r.i32()
        globals_list = r.read_variables(count, version, is_global=True)

    structures: List[AinStruct] = []
    if "STRT" in sections:
        r = _Reader(plain, enc)
        r.pos = sections["STRT"][0] + 4
        count = r.i32()
        for idx in range(count):
            name = r.cstr()
            if version >= 11:
                nr_if = r.i32()
                r.pos += nr_if * 8
            ctor = r.i32()
            dtor = r.i32()
            nr_members = r.i32()
            members = r.read_variables(nr_members, version, is_global=False) if nr_members > 0 else []
            structures.append(AinStruct(index=idx, name=name, constructor=ctor, destructor=dtor, members=members))

    hll_libs: List[AinHllLibrary] = []
    if "HLL0" in sections:
        r = _Reader(plain, enc)
        r.pos = sections["HLL0"][0] + 4
        nr_libs = r.i32()
        for idx in range(nr_libs):
            lib_name = r.cstr()
            nr_fns = r.i32()
            fns: List[AinHllFunction] = []
            for _ in range(nr_fns):
                fn_name = r.cstr()
                ret_t = r.i32()
                nr_args = r.i32()
                arg_names: List[str] = []
                arg_types: List[int] = []
                for _ in range(nr_args):
                    arg_names.append(r.cstr())
                    arg_types.append(r.i32())
                fns.append(AinHllFunction(name=fn_name, return_type=ret_t, arg_names=arg_names, arg_types=arg_types))
            hll_libs.append(AinHllLibrary(index=idx, name=lib_name, functions=fns))

    return AinFile(
        version=version,
        source_sha256=source_sha,
        plain_sha256=plain_sha,
        was_ai2=was_ai2,
        encoding=enc,
        sections=sections,
        functions=functions,
        globals=globals_list,
        structures=structures,
        hll_libraries=hll_libs,
        code_size=code_size,
    )


def parse_ain(path: str | Path, encoding: Optional[str] = None) -> AinFile:
    return parse_ain_bytes(Path(path).read_bytes(), encoding=encoding)


def serialize_hll_library(lib_name: str, functions: List[AinHllFunction]) -> bytes:
    """Serialize one AIN v12 HLL0 library entry."""
    parts = [lib_name.encode("ascii") + b"\x00", struct.pack("<i", len(functions))]
    for fn in functions:
        parts.append(fn.name.encode("ascii") + b"\x00")
        parts.append(struct.pack("<ii", fn.return_type, len(fn.arg_names)))
        for aname, atype in zip(fn.arg_names, fn.arg_types):
            parts.append(aname.encode("ascii") + b"\x00")
            parts.append(struct.pack("<i", atype))
    return b"".join(parts)


def append_hll_library(plain: bytes, lib_name: str, functions: List[AinHllFunction]) -> Tuple[bytes, int]:
    """Append a custom HLL library (e.g. AutoRPG_R10) to the HLL0 section of plain AIN v12 bytes.

    Idempotent: if `lib_name` already exists in HLL0, returns `(plain, existing_index)`.
    """
    ain = parse_ain_bytes(plain)
    for existing in ain.hll_libraries:
        if existing.name == lib_name:
            return plain, existing.index

    if "HLL0" not in ain.sections:
        raise ValueError("AIN file does not contain an HLL0 section.")

    hll_start, hll_end = ain.sections["HLL0"]
    old_count = struct.unpack_from("<i", plain, hll_start + 4)[0]
    new_entry = serialize_hll_library(lib_name, functions)
    patched = (
        plain[: hll_start + 4]
        + struct.pack("<i", old_count + 1)
        + plain[hll_start + 8 : hll_end]
        + new_entry
        + plain[hll_end:]
    )
    return patched, old_count
