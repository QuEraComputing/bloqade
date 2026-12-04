"""Flagged logical S from Dasu and Criger, arXiv:2603.24573, Sec. 4, Fig. 14."""

from typing import Any, ClassVar

from bloqade.types import Register, MeasurementResult
from kirin.dialects import ilist
from bloqade.lanes.bytecode.encoding import LocationAddress

from bloqade.gemini import physical
from bloqade.gemini.logical.stdlib import set_detector

from .steane import Steane7


@physical.kernel(verify=False)
def _extract_z(data: Register, anc: Register):
    """Extract the three Z syndromes into a verified encoded |+> target.

    Prepare |0> with Goto's eight-CX encoder and verify its logical Z
    (Sci. Rep. 6, 19578). The last atom retains the verification result.
    Transversal H gives |+>, so the transversal CX reveals only the syndrome.
    """
    physical.broadcast.h([anc[0], anc[5], anc[6]])
    physical.broadcast.cx([anc[0], anc[5], anc[6]], [anc[1], anc[4], anc[3]])
    physical.broadcast.cx([anc[6], anc[5], anc[0]], [anc[4], anc[2], anc[3]])
    physical.broadcast.cx([anc[5], anc[3]], [anc[1], anc[2]])
    for i in (1, 3, 4):
        physical.cx(anc[i], anc[7])
    physical.broadcast.h(anc[:7])
    physical.broadcast.cx(data, anc[:7])


@physical.kernel(verify=False)
def _prepare_cat(cat: Register):
    """Verify a three-atom cat with an endpoint parity on its fourth atom."""
    physical.h(cat[0])
    physical.cx(cat[0], cat[1])
    physical.cx(cat[1], cat[2])
    physical.cx(cat[2], cat[3])
    physical.cx(cat[0], cat[3])


@physical.kernel(verify=False)
def _flagged_s(data: Register, anc: Register):
    az = anc[24:26]
    a = anc[16:20]
    b = anc[20:24]
    # The paper's q0,q1,q2 and q1,q4,q6 are our 0,1,5 and 1,2,6.
    x_support = [data[1], data[2], data[6]]
    physical.broadcast.cx(data[:2], az)
    _prepare_cat(a)
    _prepare_cat(b)
    physical.broadcast.cx(a[:3], x_support)
    physical.broadcast.cx(b[:3], x_support)

    _extract_z(data, anc[:8])
    physical.cx(data[5], data[1])
    physical.cx(data[1], data[0])
    physical.s(data[0])
    physical.cx(data[1], data[0])
    physical.cx(data[5], data[1])
    _extract_z(data, anc[8:16])

    # Close each controlled-X check with S X S† = Y = i X Z.
    # The controlled i on the last spoke is an S on its cat control.
    for cat in (b, a):
        physical.broadcast.cz(cat[:3], x_support)
        physical.s(cat[2])
        physical.broadcast.cx(cat[:3], x_support)
        physical.broadcast.h(cat[:3])
    physical.broadcast.cx(data[:2], az)


class FlaggedSteane7(Steane7):
    """Steane7 with a nontransversal flag-protected S on one block.

    The circuit in Fig. 14 of https://arxiv.org/abs/2603.24573 measures
    how S conjugates logical X using two verified cats. Two verified Steane
    ancillas extract Z syndromes around the phase rotation. Each call uses
    26 fresh atoms. The first 16 hold the two syndrome blocks and their
    verification bits, the next eight hold the two cats and their checks,
    and the last two compare data bits before and after the gadget.

    Two data blocks share space for two S calls per program. All outcomes are
    retained until terminal readout. Each cat has random individual X outcomes
    and even total parity in the ideal circuit. The default returns the final
    Z checks, the gadget detectors, and the raw logical Z observable. Accept
    the zero detector record for postselection. For Z and Y readout,
    test_flagged_steane.py constructs an offline lookup from each single-fault
    detector record to the required correction of the logical measurement.

    The distance-three gate starts at an encoded input, after the ordinary
    Steane7 encoder. It includes single-atom Pauli faults, arbitrary two-atom
    Paulis at native entangling gates, ancilla preparation and readout flips.
    The closing measurement supplies Steane checks in the readout basis.
    """

    locations = Steane7.locations[:2]
    ancilla_locations = tuple(
        LocationAddress(word_id=word, site_id=site)
        for word in range(4, 20, 2)
        for site in range(8)
    )
    ancillas_per_gate: ClassVar[dict[str, int]] = {"s": 26}
    s = _flagged_s

    @physical.kernel(verify=False)
    def detectors(bits: ilist.IList[MeasurementResult, Any]):
        """Record code checks, preparation checks, cat X parities and outer flags."""
        dets = set_detector(bits[:7])
        for start in range(7, len(bits), 26):
            anc = bits[start : start + 26]
            for offset in (0, 8):
                dets = dets + set_detector(anc[offset : offset + 7])
                dets = dets + [physical.set_detector([anc[offset + 7]], [])]
            for offset in (16, 20):
                dets = dets + [physical.set_detector(anc[offset : offset + 3], [])]
                dets = dets + [physical.set_detector([anc[offset + 3]], [])]
            dets = dets + [physical.set_detector([anc[24]], [])]
            dets = dets + [physical.set_detector([anc[25]], [])]
        return dets
