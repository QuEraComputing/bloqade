from typing import Any

from kirin.dialects import ilist
from bloqade.lanes.dialects import steane713 as operations

from bloqade import types
from bloqade.gemini.logical.group import kernel
from bloqade.gemini.steane_defaults import (
    set_detector as set_detector,
    set_observable as set_observable,
)


@kernel(aggressive_unroll=True, verify=False)
def default_post_processing(register: ilist.IList[types.Qubit, Any]):
    measurements = operations.terminal_measure(register)

    detectors = set_detector(measurements[0])
    observables = ilist.IList([set_observable(measurements[0])])
    for i in range(1, len(register)):
        detectors = detectors + set_detector(measurements[i])
        observables = observables + [set_observable(measurements[i])]

    return detectors, observables
