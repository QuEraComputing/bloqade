"""JSON snapshots of the physical layout, kernels and readouts of a QEC microarchitecture."""

import json
from inspect import getattr_static, getmembers_static

from kirin import ir
from bloqade.squin import gate
from kirin.serialization import JSONSerializer
from kirin.serialization.base.serializer import Serializer
from kirin.serialization.base.deserializer import Deserializer
from kirin.serialization.core.serializationunit import SerializationUnit
from kirin.serialization.core.serializationmodule import SerializationModule

from bloqade import squin
from bloqade.gemini import logical, physical

from .microarchitecture import Readout, Microarchitecture, _location_rows

_FORMAT = "bloqade.gemini.physical.qec.Microarchitecture"
_VERSION = "1"


def _member_names(code: Microarchitecture) -> set[str]:
    # Include public kernels and readouts and resolve properties for the QEC interface.
    names = {
        name
        for name, value in getmembers_static(code)
        if isinstance(value, (ir.Method, Readout))
        and name.isidentifier()
        and not name.startswith("_")
    }
    names.update(("initialize", "initialize_broadcast"))
    names.update(("detectors", "observable", "terminal_measure"))
    for stmt in gate.dialect.stmts:
        names.update((stmt.name, stmt.name + "_detectors"))
        if issubclass(stmt, gate.stmts.SingleQubitNonHermitianGate):
            names.update((stmt.name + "_adj", stmt.name + "_adj_detectors"))
    if (
        getattr_static(code, "default_post_processing")
        is not Microarchitecture.default_post_processing
    ):
        names.add("default_post_processing")
    return names


def dumps(code: Microarchitecture) -> str:
    """Snapshot the effective layout, public kernels and readouts of a code.

    Version 1 records the subclass name, ordered location rows, named kernels
    and the kernels of each Readout.
    Each kernel is a complete Kirin JSON module with its callees. The locations
    form a separate Kirin module containing tuples of LocationAddress attributes.
    The inherited default readout is rebuilt from detectors and observable.

    Raises ValueError if `native_initialization` is set. The reference
    encoder alone cannot reproduce the native qlue kernel.
    """
    if code.native_initialization:
        raise ValueError(
            f"Cannot serialize {type(code).__name__} with native_initialization=True. "
            "The native qlue kernel cannot be stored in Kirin JSON."
        )

    def encode(kernel: ir.Method) -> dict:
        return json.loads(kernel.dialects.encode_json(kernel))

    rows = _location_rows(code.locations)
    layout = SerializationModule(symbol_table={}, body=Serializer().serialize(rows))
    kernels = {}
    readouts = {}
    for name in sorted(_member_names(code)):
        value = getattr(code, name, None)
        if isinstance(value, ir.Method):
            kernels[name] = encode(value)
        elif isinstance(value, Readout):
            readouts[name] = {
                field: encode(kernel)
                for field, kernel in vars(value).items()
                if kernel is not None
            }
    if "initialize" not in kernels:
        raise ValueError("A microarchitecture requires an initialize kernel")

    return json.dumps(
        {
            "format": _FORMAT,
            "version": _VERSION,
            "name": type(code).__name__,
            "locations": json.loads(JSONSerializer().encode(layout)),
            "kernels": kernels,
            "readouts": readouts,
        },
        separators=(",", ":"),
    )


class _KernelDecoder(Deserializer):
    def __init__(self, groups: tuple[ir.DialectGroup, ...]):
        self.groups = {group.data: group for group in groups}
        super().__init__(ir.DialectGroup(d for group in groups for d in group))

    def deserialize_method(self, serUnit: SerializationUnit) -> ir.Method:
        # Kirin uses the decoder's entire dialect group for each decoded callee.
        # Restore the declared group and its registered compiler passes.
        method = super().deserialize_method(serUnit)
        group = self.deserialize_dialect_group(serUnit.data["dialects"])
        method.dialects = self.groups.get(group.data, group)
        return method


def loads(
    payload: str, *, dialects: ir.DialectGroup | None = None
) -> Microarchitecture:
    """Restore an independent microarchitecture from a trusted JSON snapshot.

    The returned instance has the saved name, layout, kernels and readouts.
    It can be passed to LowerToPhysical without the original Python subclass.
    Gemini physical, logical and SQuIN dialects are available by default. Pass
    an additional dialect group for kernels that use other dialects.
    """
    document = json.loads(payload)
    if not isinstance(document, dict) or document.get("format") != _FORMAT:
        raise ValueError(f"Expected a {_FORMAT} document")
    if document.get("version") != _VERSION:
        raise ValueError(
            f"Unsupported microarchitecture version: {document.get('version')!r}"
        )

    name = document.get("name")
    kernels = document.get("kernels")
    if (
        not isinstance(name, str)
        or not isinstance(kernels, dict)
        or "initialize" not in kernels
    ):
        raise ValueError("A microarchitecture requires a name and an initialize kernel")

    readouts = document.get("readouts", {})
    if not isinstance(readouts, dict) or kernels.keys() & readouts.keys():
        raise ValueError("Expected a separate name for each readout")
    for key in kernels.keys() | readouts.keys():
        if not key.isidentifier() or key.startswith("_") or key == "locations":
            raise ValueError(f"Invalid kernel or readout name: {key!r}")

    groups = (physical.kernel, logical.kernel, squin.kernel)
    if dialects is not None:
        groups += (dialects,)
    decoder = _KernelDecoder(groups)
    codec = JSONSerializer()
    layout = codec.decode(json.dumps(document["locations"]))
    rows = _location_rows(decoder.deserialize(layout.body))

    def decode_kernels(modules: dict) -> dict[str, ir.Method]:
        return {
            key: decoder.decode(codec.decode(json.dumps(module)))
            for key, module in modules.items()
        }

    attributes = {"locations": rows, "__module__": __name__, **decode_kernels(kernels)}
    for key, fields in readouts.items():
        attributes[key] = Readout(**decode_kernels(fields))
    return type(name, (Microarchitecture,), attributes)()
